// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/le_codec.hpp"
#include "air_to_nir/mtlb_parser.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <map>
#include <string>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#ifdef __APPLE__
#include <sys/param.h>
#include <sys/mount.h>
#else
#include <sys/statvfs.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kCacheMagic = 0x43414D4Eu; // "NMAC" LE
constexpr size_t kMaxCacheFileBytes = 64u * 1024u * 1024u;
constexpr uint32_t kMaxBindlessSlotCount = 248u; // Matches NM_A740_BINDLESS_SLOT_COUNT
constexpr uint32_t kSemanticCompileFlagsMask =
    NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 |
    NM_AIR_FLAG_RASTER_SAMPLES_2 | NM_AIR_FLAG_RASTER_SAMPLES_4 |
    NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_TIER2_ARGBUF |
    NM_AIR_FLAG_BINNING_PASS;

std::atomic<uint64_t> g_tmp_seq{1};

using nm::le::Reader;
using nm::le::put_bytes;
using nm::le::put_f32;
using nm::le::put_fixed_str;
using nm::le::put_i32;
using nm::le::put_lstr;
using nm::le::put_u16;
using nm::le::put_u32;
using nm::le::put_u64;
using nm::le::put_u8;

std::string strip_vis_suffix(std::string s) {
    static constexpr char kVis[] = ".MTL_VISIBLE_FN_REF";
    static constexpr size_t kVisLen = sizeof(kVis) - 1u;
    if (s.size() > kVisLen && s.compare(s.size() - kVisLen, kVisLen, kVis) == 0) {
        s.resize(s.size() - kVisLen);
    }
    return s;
}

bool append_canon_fcs(std::vector<uint8_t> &buf,
                      const NmAirFuncConstValue *fcs,
                      uint32_t count) {
    if (count > 0 && !fcs) return false;
    std::map<uint32_t, NmAirFuncConstValue> fc_map;
    for (uint32_t i = 0; i < count; ++i) {
        fc_map[fcs[i].index] = fcs[i];
    }
    put_u32(buf, static_cast<uint32_t>(fc_map.size()));
    for (const auto &[fc_idx, fc] : fc_map) {
        (void)fc_idx;
        const uint32_t valid = (fc.size > 0u && fc.size <= sizeof(fc.data)) ? fc.size : static_cast<uint32_t>(sizeof(fc.data));
        uint8_t canon[sizeof(fc.data)]{};
        std::memcpy(canon, fc.data, valid);
        put_u32(buf, fc.index);
        put_u32(buf, fc.type);
        put_bytes(buf, canon, sizeof(canon));
    }
    return true;
}

// Content hash of one MTLB function entry: the HASH tag when the archive carries one, else SHA-256 of
// the bitcode.
void mtlb_entry_fast_hash(const nm::air::MtlbFunctionEntry &fe, uint8_t out_hash[32]) {
    bool has_hdr_hash = false;
    for (size_t i = 0; i < 32u; ++i) {
        if (fe.sha256[i] != 0u) {
            has_hdr_hash = true;
            break;
        }
    }
    if (has_hdr_hash) {
        std::memcpy(out_hash, fe.sha256, 32u);
    } else if (fe.bitcode_ptr && fe.bitcode_size > 0) {
        nm::air::sha256_bytes(fe.bitcode_ptr, fe.bitcode_size, out_hash);
    } else {
        std::memset(out_hash, 0, 32u);
    }
}

void hash_linked_func(const NmAirLinkedFunction &lf, uint8_t out_hash[32], std::string &out_entry) {
    std::memset(out_hash, 0, 32);
    std::string sym = lf.symbol_name ? lf.symbol_name : "";
    out_entry = strip_vis_suffix((lf.entry_name && lf.entry_name[0]) ? std::string(lf.entry_name) : sym);
    if (lf.metallib_bytes && lf.metallib_size > 0) {
        nm::air::MtlbArchive arc;
        std::string err;
        if (nm::air::parse_mtlb(lf.metallib_bytes, lf.metallib_size, false, arc, err)) {
            const nm::air::MtlbFunctionEntry *fe = out_entry.empty() ? nullptr : arc.find_function(out_entry);
            if (!fe && arc.functions.size() == 1) {
                fe = &arc.functions[0];
                out_entry = fe->name;
            }
            if (fe && fe->has_bitcode && fe->bitcode_ptr && fe->bitcode_size > 0) {
                if (arc.functions.size() <= 1u) {
                    nm::air::sha256_bytes(fe->bitcode_ptr, fe->bitcode_size, out_hash);
                    return;
                }
                // nm_air_compile may resolve the linked function's own [[visible]] references against
                // the other functions of this MTLB, so they are part of its identity.
                uint8_t primary_hash[32]{};
                nm::air::sha256_bytes(fe->bitcode_ptr, fe->bitcode_size, primary_hash);
                std::map<std::string, std::array<uint8_t, 32>> sibs;
                for (const auto &sfe : arc.functions) {
                    if (&sfe == fe || !sfe.has_bitcode || !sfe.bitcode_ptr || sfe.bitcode_size == 0) continue;
                    std::array<uint8_t, 32> sh{};
                    mtlb_entry_fast_hash(sfe, sh.data());
                    sibs[strip_vis_suffix(sfe.name)] = sh;
                }
                std::vector<uint8_t> hbuf;
                hbuf.reserve(64u + sibs.size() * 48u);
                put_bytes(hbuf, primary_hash, 32u);
                put_u32(hbuf, static_cast<uint32_t>(sibs.size()));
                for (const auto &[sn, sh] : sibs) {
                    put_lstr(hbuf, sn);
                    put_bytes(hbuf, sh.data(), 32u);
                }
                nm::air::sha256_bytes(hbuf.data(), hbuf.size(), out_hash);
                return;
            }
        }
        nm::air::sha256_bytes(lf.metallib_bytes, lf.metallib_size, out_hash);
    } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
        nm::air::sha256_bytes(lf.bitcode_bytes, lf.bitcode_size, out_hash);
    }
}

bool mkdir_p(const std::string &path, bool allow_chmod = true) {
    if (path.empty()) return false;
    struct stat fast_st{};
    if (::stat(path.c_str(), &fast_st) == 0) {
        return S_ISDIR(fast_st.st_mode);
    }
    std::string cur;
    size_t start = 0;
    if (path[0] == '/') {
        cur = "/";
        start = 1;
    }
    while (start <= path.size()) {
        size_t slash = path.find('/', start);
        if (slash == std::string::npos) slash = path.size();
        if (slash > start) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(path, start, slash - start);
            struct stat st{};
            if (::stat(cur.c_str(), &st) == 0) {
                if (!S_ISDIR(st.st_mode)) return false;
            } else if (::mkdir(cur.c_str(), 0755) == 0) {
                if (allow_chmod) {
                    struct stat dst{};
                    if (::stat(cur.c_str(), &dst) == 0 && (dst.st_mode & 0555) != 0555) {
                        (void)::chmod(cur.c_str(), 0755);
                    }
                }
            } else if (errno != EEXIST) {
                if (::stat(cur.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
            }
        }
        start = slash + 1;
    }
    return true;
}

bool write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

bool fsync_fd(int fd) {
#if defined(F_FULLFSYNC) && (!defined(__APPLE__) || (defined(TARGET_OS_OSX) && TARGET_OS_OSX))
    if (::fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
    if (::fsync(fd) == 0) return true;
#if defined(__APPLE__) && defined(TARGET_OS_OSX) && TARGET_OS_OSX
    // The WebKit GPU sandbox can allow writes and rename but deny sync.
    // Only this disposable cache tolerates that denial. A partial entry
    // after a crash will fail the length or digest check on load.
    return errno == EPERM;
#else
    return false;
#endif
}

bool is_metal_sandbox_cache_dir(const char *cache_dir) {
    return cache_dir &&
           (std::strstr(cache_dir, "/com.apple.metal/") != nullptr ||
            std::strstr(cache_dir, "/com.apple.metalfe/") != nullptr);
}

uint64_t key_prefix_u64(const NmAirCacheKey &key) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(key.bytes[i]) << (i * 8);
    }
    return v;
}

std::string cache_subdir_path(const char *cache_dir, const NmAirCacheKey &key, bool metal_sandbox) {
    std::string dir(cache_dir);
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    if (metal_sandbox) {
        return dir;
    }
    dir.push_back('/');
    dir.append(key.hex, 2);
    dir.push_back('/');
    dir.append(key.hex + 2, 2);
    return dir;
}

std::string cache_entry_path(const char *cache_dir, const NmAirCacheKey &key, bool metal_sandbox) {
    std::string p = cache_subdir_path(cache_dir, key, metal_sandbox);
    if (metal_sandbox) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/functions%llu.data",
                      static_cast<unsigned long long>(key_prefix_u64(key)));
        p.append(fname);
        return p;
    }
    p.push_back('/');
    p.append(key.hex, 64);
    p.append(".nmir3");
    return p;
}

bool valid_hex_key(const NmAirCacheKey *key) {
    if (!key) return false;
    for (int i = 0; i < 64; ++i) {
        const char c = key->hex[i];
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return key->hex[64] == '\0';
}

void serialize_reflection_scalars(std::vector<uint8_t> &b, const NmAirReflection &r) {
    put_u32(b, r.chip_id);
    put_u32(b, r.stage);
    put_u32(b, r.sizedwords);
    put_u32(b, r.binary_bytes);
    put_u32(b, r.constlen_vec4s);
    put_u32(b, r.instrlen_blocks);
    put_i32(b, r.max_full_reg);
    put_i32(b, r.max_half_reg);
    put_u32(b, r.full_reg_footprint);
    put_u32(b, r.half_reg_footprint);
    put_u32(b, r.branchstack);
    put_u32(b, r.shared_size_bytes);
    put_u32(b, r.pvtmem_size_bytes);
    put_u32(b, r.subgroup_size);
    put_u32(b, r.max_waves);
    for (int i = 0; i < 3; ++i) put_u32(b, r.local_size[i]);
    put_u32(b, r.flags);
    put_bytes(b, r.binary_sha256, 32);

    put_u32(b, r.total_in);
    put_u32(b, r.sysval_in);
    put_u32(b, r.varying_in);
    put_u32(b, r.attr_in);
    put_u32(b, r.num_uavs);
    put_u32(b, r.num_samp);
    put_u32(b, r.fb_fetch_mask);

    put_i32(b, r.consts_ubo_idx);
    put_u32(b, r.constant_data_offset);
    put_u32(b, r.constant_data_size);

    put_u32(b, r.cs_local_id_regid);
    put_u32(b, r.cs_wgid_constid);
    put_u32(b, r.cs_wgsize_constid);
    put_u32(b, r.cs_num_workgroups_constid);

    put_u32(b, r.vs_vertex_id_regid);
    put_u32(b, r.vs_instance_id_regid);
    put_u32(b, r.vs_pos_regid);
    put_u32(b, r.vs_psize_regid);
    put_u32(b, r.vs_layer_regid);
    put_u32(b, r.vs_viewport_regid);

    put_u32(b, r.fs_sysval_regs_count);
    put_u32(b, r.fs_fragcoord_compmask);
    put_u32(b, r.fs_face_regid);
    put_u32(b, r.fs_sample_id_regid);
    put_u32(b, r.fs_sample_mask_in_regid);
    put_u32(b, r.fs_coord_xy_regid);
    put_u32(b, r.fs_coord_zw_regid);
    for (int i = 0; i < 7; ++i) put_u32(b, r.fs_ij_regid[i]);
    put_u32(b, r.fs_depth_regid);
    put_u32(b, r.fs_smask_out_regid);
    put_u32(b, r.fs_stencilref_regid);
    for (int i = 0; i < 8; ++i) put_u32(b, r.fs_mrt_regid[i]);
    put_u32(b, r.fs_mrt_half_mask);
    put_u32(b, r.fs_mrt_written_mask);
    for (int i = 0; i < 4; ++i) put_u32(b, r.fs_varmask[i]);
    put_u32(b, r.fs_primid_loc);
    put_u32(b, r.fs_viewid_loc);

    put_u32(b, r.num_sampler_prefetch);
    put_u32(b, r.prefetch_bary_type);
    put_u32(b, r.prefetch_end_of_quad);
    for (uint32_t i = 0; i < NM_AIR_MAX_SAMPLER_PREFETCH; ++i) {
        const auto &sp = r.sampler_prefetch[i];
        put_u8(b, sp.src);
        put_u8(b, sp.bindless);
        put_u8(b, sp.samp_id);
        put_u8(b, sp.tex_id);
        put_u16(b, sp.samp_bindless_id);
        put_u16(b, sp.tex_bindless_id);
        put_u8(b, sp.dst);
        put_u8(b, sp.wrmask);
        put_u8(b, sp.half_precision);
        put_u8(b, sp.tex_opc);
    }
    put_u32(b, r.imm_const_offset_vec4);
    put_u32(b, r.vs_driver_param_offset_vec4);
    put_u32(b, r.vs_driver_param_dwords);
    put_u32(b, r.vs_clip_dist0_regid);
    put_u32(b, r.vs_clip_dist1_regid);
    put_u32(b, r.vs_clip_mask);
    put_u32(b, r.idiv_ubo_count);
    for (uint32_t i = 0; i < NM_AIR_MAX_UBO_DIV_SPECS; ++i) {
        put_u32(b, r.idiv_ubo_slots[i]);
        put_u32(b, r.idiv_ubo_offsets[i]);
    }
    for (uint32_t v : {r.patch_domain, r.tess_coord_regid, r.tess_patch_regid, r.tess_header_regid,
                       r.tess_param_offset_vec4, r.tess_map_offset_vec4, r.tess_map_vec4s,
                       r.tess_output_size, r.tess_output_loc}) {
        put_u32(b, v);
    }
}

bool deserialize_reflection_scalars(Reader &rd, NmAirReflection &r) {
    bool ok = rd.get_u32(r.chip_id) && rd.get_u32(r.stage) && rd.get_u32(r.sizedwords) &&
              rd.get_u32(r.binary_bytes) && rd.get_u32(r.constlen_vec4s) && rd.get_u32(r.instrlen_blocks) &&
              rd.get_i32(r.max_full_reg) && rd.get_i32(r.max_half_reg) &&
              rd.get_u32(r.full_reg_footprint) && rd.get_u32(r.half_reg_footprint) &&
              rd.get_u32(r.branchstack) && rd.get_u32(r.shared_size_bytes) &&
              rd.get_u32(r.pvtmem_size_bytes) && rd.get_u32(r.subgroup_size) &&
              rd.get_u32(r.max_waves);
    for (int i = 0; i < 3 && ok; ++i) ok = rd.get_u32(r.local_size[i]);
    ok = ok && rd.get_u32(r.flags) && rd.get_bytes(r.binary_sha256, 32);

    ok = ok && rd.get_u32(r.total_in) && rd.get_u32(r.sysval_in) && rd.get_u32(r.varying_in) &&
         rd.get_u32(r.attr_in) && rd.get_u32(r.num_uavs) && rd.get_u32(r.num_samp) &&
         rd.get_u32(r.fb_fetch_mask);

    ok = ok && rd.get_i32(r.consts_ubo_idx) && rd.get_u32(r.constant_data_offset) &&
         rd.get_u32(r.constant_data_size);

    ok = ok && rd.get_u32(r.cs_local_id_regid) && rd.get_u32(r.cs_wgid_constid) &&
         rd.get_u32(r.cs_wgsize_constid) && rd.get_u32(r.cs_num_workgroups_constid);

    ok = ok && rd.get_u32(r.vs_vertex_id_regid) && rd.get_u32(r.vs_instance_id_regid) &&
         rd.get_u32(r.vs_pos_regid) && rd.get_u32(r.vs_psize_regid) &&
         rd.get_u32(r.vs_layer_regid) && rd.get_u32(r.vs_viewport_regid);

    ok = ok && rd.get_u32(r.fs_sysval_regs_count) && rd.get_u32(r.fs_fragcoord_compmask) &&
         rd.get_u32(r.fs_face_regid) && rd.get_u32(r.fs_sample_id_regid) &&
         rd.get_u32(r.fs_sample_mask_in_regid) && rd.get_u32(r.fs_coord_xy_regid) &&
         rd.get_u32(r.fs_coord_zw_regid);
    for (int i = 0; i < 7 && ok; ++i) ok = rd.get_u32(r.fs_ij_regid[i]);
    ok = ok && rd.get_u32(r.fs_depth_regid) && rd.get_u32(r.fs_smask_out_regid) &&
         rd.get_u32(r.fs_stencilref_regid);
    for (int i = 0; i < 8 && ok; ++i) ok = rd.get_u32(r.fs_mrt_regid[i]);
    ok = ok && rd.get_u32(r.fs_mrt_half_mask) && rd.get_u32(r.fs_mrt_written_mask);
    for (int i = 0; i < 4 && ok; ++i) ok = rd.get_u32(r.fs_varmask[i]);
    ok = ok && rd.get_u32(r.fs_primid_loc) && rd.get_u32(r.fs_viewid_loc);

    ok = ok && rd.get_u32(r.num_sampler_prefetch) && rd.get_u32(r.prefetch_bary_type) &&
         rd.get_u32(r.prefetch_end_of_quad);
    if (r.num_sampler_prefetch > NM_AIR_MAX_SAMPLER_PREFETCH) return false;
    for (uint32_t i = 0; i < NM_AIR_MAX_SAMPLER_PREFETCH && ok; ++i) {
        auto &sp = r.sampler_prefetch[i];
        ok = rd.get_u8(sp.src) && rd.get_u8(sp.bindless) && rd.get_u8(sp.samp_id) &&
             rd.get_u8(sp.tex_id) && rd.get_u16(sp.samp_bindless_id) && rd.get_u16(sp.tex_bindless_id) &&
             rd.get_u8(sp.dst) && rd.get_u8(sp.wrmask) && rd.get_u8(sp.half_precision) &&
             rd.get_u8(sp.tex_opc);
    }
    ok = ok && rd.get_u32(r.imm_const_offset_vec4) &&
         rd.get_u32(r.vs_driver_param_offset_vec4) && rd.get_u32(r.vs_driver_param_dwords) &&
         rd.get_u32(r.vs_clip_dist0_regid) && rd.get_u32(r.vs_clip_dist1_regid) &&
         rd.get_u32(r.vs_clip_mask);
    ok = ok && rd.get_u32(r.idiv_ubo_count);
    if (!ok || r.idiv_ubo_count > NM_AIR_MAX_UBO_DIV_SPECS) return false;
    for (uint32_t i = 0; i < NM_AIR_MAX_UBO_DIV_SPECS && ok; ++i) {
        ok = rd.get_u32(r.idiv_ubo_slots[i]) && rd.get_u32(r.idiv_ubo_offsets[i]);
    }
    for (uint32_t *v : {&r.patch_domain, &r.tess_coord_regid, &r.tess_patch_regid, &r.tess_header_regid,
                        &r.tess_param_offset_vec4, &r.tess_map_offset_vec4, &r.tess_map_vec4s,
                        &r.tess_output_size, &r.tess_output_loc}) {
        ok = ok && rd.get_u32(*v);
    }
    return ok;
}

} // namespace

extern "C" {

NmAirStatus nm_air_cache_compute_key(uint32_t chip_id,
                                     const NmAirCompileRequest *req,
                                     NmAirCacheKey *out_key) {
    if (!req || !out_key) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_key, 0, sizeof(*out_key));
    if ((req->func_constant_count > 0 && !req->func_constants) ||
        (req->linked_function_count > 0 && !req->linked_functions) ||
        (req->visible_function_table_count > 0 && !req->visible_function_tables) ||
        (req->stitched_function_count > 0 && !req->stitched_functions)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    std::string target_fn = req->function_name ? req->function_name : "";
    uint8_t payload_hash[32]{};
    bool is_standalone_stitch = false;
    nm::air::MtlbArchive primary_arc;
    const nm::air::MtlbFunctionEntry *primary_fe = nullptr;
    if (req->metallib_bytes && req->metallib_size > 0) {
        std::string err;
        if (!nm::air::parse_mtlb(req->metallib_bytes, req->metallib_size, false, primary_arc, err)) {
            return NM_AIR_ERR_INVALID_MTLB;
        }
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (!target_fn.empty()) fe = primary_arc.find_function(target_fn);
        else if (primary_arc.functions.size() == 1) {
            fe = &primary_arc.functions[0];
            target_fn = fe->name;
        }
        if (!fe) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        if ((req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0 && fe->wrapper_ptr && fe->wrapper_size > 0) {
            uint8_t digest[32]{};
            nm::air::sha256_bytes(fe->wrapper_ptr, fe->wrapper_size, digest);
            if (std::memcmp(digest, fe->sha256, 32) != 0) {
                return NM_AIR_ERR_INVALID_MTLB;
            }
        }
        primary_fe = fe;
        nm::air::sha256_bytes(fe->bitcode_ptr, fe->bitcode_size, payload_hash);
    } else if (req->bitcode_bytes && req->bitcode_size > 0) {
        nm::air::sha256_bytes(req->bitcode_bytes, req->bitcode_size, payload_hash);
    } else if (req->stitched_functions && req->stitched_function_count > 0) {
        is_standalone_stitch = true;
        std::string root_sym = strip_vis_suffix(target_fn);
        if (root_sym.empty() && req->stitched_function_count == 1u) {
            if (!req->stitched_functions[0].symbol_name || !req->stitched_functions[0].symbol_name[0]) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            root_sym = strip_vis_suffix(req->stitched_functions[0].symbol_name);
        }
        bool found = false;
        for (uint32_t si = 0; si < req->stitched_function_count; ++si) {
            if (req->stitched_functions[si].symbol_name &&
                strip_vis_suffix(req->stitched_functions[si].symbol_name) == root_sym) {
                found = true;
                break;
            }
        }
        if (!found) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        target_fn = root_sym;
        static constexpr char kStitchTag[] = "NM-STITCHED-ENTRY-V1";
        nm::air::sha256_bytes(reinterpret_cast<const uint8_t *>(kStitchTag), sizeof(kStitchTag) - 1u, payload_hash);
    } else {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    std::vector<uint8_t> buf;
    buf.reserve(512);
    static constexpr char kDomain[] = "NMAIRCACHE-V1";
    put_bytes(buf, kDomain, sizeof(kDomain));
    put_u32(buf, NM_AIR_CACHE_FORMAT_VERSION);
    put_u32(buf, NM_AIR_CABI_VERSION);
    put_u32(buf, chip_id);
    put_lstr(buf, nm_air_compiler_revision());
    const char *ir3_dbg = std::getenv("IR3_SHADER_DEBUG");
    put_lstr(buf, ir3_dbg ? ir3_dbg : "");
    put_u32(buf, req->flags & kSemanticCompileFlagsMask);
    for (int i = 0; i < 3; ++i) put_u32(buf, req->local_size_override[i]);
    put_u32(buf, req->global_addr_buffer_mask);
    if (req->global_addr_buffer_mask != 0u) put_u8(buf, 2u); // v504: RO GlobalAddr ACCESS_CAN_REORDER; 2: ICB buffer descriptors
    if (req->ubo_spec_count > NM_AIR_MAX_UBO_DIV_SPECS) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    put_u32(buf, req->ubo_spec_count);
    if (req->tess) put_bytes(buf, req->tess, sizeof(*req->tess));
    if (req->ubo_spec_count > 0u) {
        struct CanonUbo { uint32_t s, o, v; };
        std::vector<CanonUbo> cu;
        cu.reserve(req->ubo_spec_count);
        for (uint32_t i = 0; i < req->ubo_spec_count; ++i) {
            cu.push_back({req->ubo_spec_slots[i], req->ubo_spec_offsets[i], req->ubo_spec_values[i]});
        }
        std::sort(cu.begin(), cu.end(), [](const CanonUbo &a, const CanonUbo &b) {
            if (a.s != b.s) return a.s < b.s;
            if (a.o != b.o) return a.o < b.o;
            return a.v < b.v;
        });
        for (size_t i = 1; i < cu.size(); ++i) {
            if (cu[i].s == cu[i - 1].s && cu[i].o == cu[i - 1].o) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
        }
        for (const auto &x : cu) {
            put_u32(buf, x.s);
            put_u32(buf, x.o);
            put_u32(buf, x.v);
        }
    }
    put_u8(buf, is_standalone_stitch ? 1u : 0u);
    put_lstr(buf, target_fn);
    put_bytes(buf, payload_hash, 32);

    // Canonicalize top-level function constants (sorted by index; last value wins if duplicated).
    if (!append_canon_fcs(buf, req->func_constants, req->func_constant_count)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    // Canonicalize linked functions by stripped base symbol name (including per-linked-function FCs!).
    struct LinkedCanon {
        std::string entry;
        uint8_t hash[32]{};
        const NmAirFuncConstValue *fcs = nullptr;
        uint32_t fc_count = 0;
    };
    std::map<std::string, LinkedCanon> lf_map;
    if (req->linked_functions && req->linked_function_count > 0) {
        for (uint32_t i = 0; i < req->linked_function_count; ++i) {
            const auto &lf = req->linked_functions[i];
            if (lf.func_constant_count > 0 && !lf.func_constants) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            LinkedCanon lc;
            hash_linked_func(lf, lc.hash, lc.entry);
            lc.fcs = lf.func_constants;
            lc.fc_count = lf.func_constant_count;
            std::string sym = strip_vis_suffix(
                (lf.symbol_name && lf.symbol_name[0]) ? std::string(lf.symbol_name) : lc.entry);
            lf_map[sym] = std::move(lc);
        }
    }
    put_u32(buf, static_cast<uint32_t>(lf_map.size()));
    for (const auto &[sym, lc] : lf_map) {
        put_lstr(buf, sym);
        put_lstr(buf, lc.entry);
        put_bytes(buf, lc.hash, 32);
        if (!append_canon_fcs(buf, lc.fcs, lc.fc_count)) {
            return NM_AIR_ERR_INVALID_ARGUMENT;
        }
    }

    // Canonicalize visible function tables (sorted by location_index; slot order & per-entry FCs preserved!)
    std::vector<uint32_t> vft_order;
    if (req->visible_function_tables && req->visible_function_table_count > 0) {
        vft_order.resize(req->visible_function_table_count);
        for (uint32_t i = 0; i < req->visible_function_table_count; ++i) {
            if (req->visible_function_tables[i].entry_count > 0 && !req->visible_function_tables[i].entries) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            vft_order[i] = i;
        }
        std::sort(vft_order.begin(), vft_order.end(), [&](uint32_t a, uint32_t b) {
            return req->visible_function_tables[a].location_index < req->visible_function_tables[b].location_index;
        });
    }
    put_u32(buf, static_cast<uint32_t>(vft_order.size()));
    for (uint32_t ti : vft_order) {
        const auto &vft = req->visible_function_tables[ti];
        put_u32(buf, vft.location_index);
        put_u32(buf, vft.entry_count);
        for (uint32_t ei = 0; ei < vft.entry_count; ++ei) {
            uint8_t eh[32]{};
            std::string en;
            const NmAirFuncConstValue *efcs = nullptr;
            uint32_t efcc = 0;
            if (vft.entries) {
                if (vft.entries[ei].func_constant_count > 0 && !vft.entries[ei].func_constants) {
                    return NM_AIR_ERR_INVALID_ARGUMENT;
                }
                hash_linked_func(vft.entries[ei], eh, en);
                efcs = vft.entries[ei].func_constants;
                efcc = vft.entries[ei].func_constant_count;
            }
            put_lstr(buf, en);
            put_bytes(buf, eh, 32);
            if (!append_canon_fcs(buf, efcs, efcc)) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
        }
    }

    // Canonicalize stitched function graphs (sorted by stripped symbol_name; last-wins matching nm_air_compile).
    std::map<std::string, const NmAirStitchGraph *> sg_map;
    if (req->stitched_functions && req->stitched_function_count > 0) {
        for (uint32_t si = 0; si < req->stitched_function_count; ++si) {
            const auto &sg = req->stitched_functions[si];
            if (!sg.symbol_name || !sg.symbol_name[0] || sg.node_count == 0 || !sg.nodes ||
                sg.output_node_index >= sg.node_count || (sg.function_count > 0 && !sg.functions)) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            sg_map[strip_vis_suffix(sg.symbol_name)] = &sg;
        }
    }
    put_u32(buf, static_cast<uint32_t>(sg_map.size()));
    for (const auto &[sym, sg_ptr] : sg_map) {
        const NmAirStitchGraph &sg = *sg_ptr;
        put_lstr(buf, sym);
        put_u32(buf, sg.output_node_index);
        put_u32(buf, sg.node_count);
        for (uint32_t ni = 0; ni < sg.node_count; ++ni) {
            const auto &sn = sg.nodes[ni];
            if (!sn.callee_name || !sn.callee_name[0] || (sn.arg_count > 0 && !sn.args)) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            put_lstr(buf, strip_vis_suffix(sn.callee_name));
            put_u32(buf, sn.arg_count);
            for (uint32_t ai = 0; ai < sn.arg_count; ++ai) {
                const auto &sa = sn.args[ai];
                if (sa.is_input == 0 && sa.index >= sg.node_count) {
                    return NM_AIR_ERR_INVALID_ARGUMENT;
                }
                put_u32(buf, sa.is_input ? 1u : 0u);
                put_u32(buf, sa.index);
            }
        }
        std::map<std::string, LinkedCanon> gf_map;
        for (uint32_t fi = 0; fi < sg.function_count; ++fi) {
            const auto &lf = sg.functions[fi];
            if (lf.func_constant_count > 0 && !lf.func_constants) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            LinkedCanon lc;
            hash_linked_func(lf, lc.hash, lc.entry);
            lc.fcs = lf.func_constants;
            lc.fc_count = lf.func_constant_count;
            std::string fsym = strip_vis_suffix(
                (lf.symbol_name && lf.symbol_name[0]) ? std::string(lf.symbol_name) : lc.entry);
            gf_map[fsym] = std::move(lc);
        }
        put_u32(buf, static_cast<uint32_t>(gf_map.size()));
        for (const auto &[fsym, lc] : gf_map) {
            put_lstr(buf, fsym);
            put_lstr(buf, lc.entry);
            put_bytes(buf, lc.hash, 32);
            if (!append_canon_fcs(buf, lc.fcs, lc.fc_count)) {
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
        }
    }

    // The other functions of the caller's MTLB (excluding itself and any symbol explicitly provided by
    // req->linked_functions / req->stitched_functions) can be resolved as [[visible]] functions by
    // nm_air_compile, so they are part of the key, sorted by name.
    std::map<std::string, std::array<uint8_t, 32>> sibling_map;
    if (primary_fe && primary_arc.functions.size() > 1u) {
        for (const auto &sfe : primary_arc.functions) {
            if (&sfe == primary_fe || !sfe.has_bitcode || !sfe.bitcode_ptr || sfe.bitcode_size == 0) {
                continue;
            }
            const std::string sym = strip_vis_suffix(sfe.name);
            if (lf_map.count(sym) || sg_map.count(sym)) continue;
            std::array<uint8_t, 32> sh{};
            mtlb_entry_fast_hash(sfe, sh.data());
            sibling_map[sym] = sh;
        }
    }
    put_u32(buf, static_cast<uint32_t>(sibling_map.size()));
    for (const auto &[sym, sh] : sibling_map) {
        put_lstr(buf, sym);
        put_bytes(buf, sh.data(), 32u);
    }

    nm::air::sha256_bytes(buf.data(), buf.size(), out_key->bytes);
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; ++i) {
        out_key->hex[i * 2] = kHex[(out_key->bytes[i] >> 4) & 0xFu];
        out_key->hex[i * 2 + 1] = kHex[out_key->bytes[i] & 0xFu];
    }
    out_key->hex[64] = '\0';
    return NM_AIR_OK;
}

static NmAirCacheStatus encode_cache_blob(const NmAirCacheKey *key,
                                          const NmAirCompiledShader *shader,
                                          std::vector<uint8_t> &out_file_buf) {
    out_file_buf.clear();
    if (!valid_hex_key(key) || !shader ||
        !shader->ir3_bytes || shader->ir3_byte_count == 0) {
        return NM_AIR_CACHE_ERR_INVALID;
    }

    const NmAirReflection &r = shader->reflection;
    if (r.binary_bytes != shader->ir3_byte_count ||
        r.idiv_ubo_count > NM_AIR_MAX_UBO_DIV_SPECS ||
        r.binding_count > 4096u || r.input_count > 1024u || r.output_count > 1024u ||
        r.func_constant_count > 4096u || r.ubo_range_count > 4096u ||
        r.inline_sampler_count > 256u || r.imm_word_count > 65536u ||
        (r.binding_count > 0 && !r.bindings) ||
        (r.input_count > 0 && !r.inputs) ||
        (r.output_count > 0 && !r.outputs) ||
        (r.func_constant_count > 0 && !r.func_constants) ||
        (r.ubo_range_count > 0 && !r.ubo_ranges) ||
        (r.inline_sampler_count > 0 && !r.inline_samplers) ||
        (r.imm_word_count > 0 && !r.imm_words)) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    const std::string rev = nm_air_compiler_revision();

    // Build payload first so we can SHA-256 checksum it cleanly
    std::vector<uint8_t> payload;
    payload.reserve(shader->ir3_byte_count + 1024);
    put_bytes(payload, rev.data(), rev.size());
    serialize_reflection_scalars(payload, r);
    put_bytes(payload, shader->ir3_bytes, shader->ir3_byte_count);

    for (uint32_t i = 0; i < r.binding_count; ++i) {
        const auto &x = r.bindings[i];
        put_u32(payload, x.kind);
        put_u32(payload, x.metal_index);
        put_u32(payload, x.desc_set);
        put_u32(payload, x.desc_slot);
        put_u32(payload, x.access);
        put_u32(payload, x.address_space);
        put_u32(payload, x.tex_dim);
        put_u32(payload, x.tex_array);
        put_u32(payload, x.type_size);
        put_u32(payload, x.buffer_size);
        put_fixed_str(payload, x.name, sizeof(x.name));
    }
    for (uint32_t i = 0; i < r.input_count; ++i) {
        const auto &x = r.inputs[i];
        put_u32(payload, x.location);
        put_u32(payload, x.slot);
        put_u32(payload, x.regid);
        put_u32(payload, x.inloc);
        put_u32(payload, x.compmask);
        put_u32(payload, x.half);
        put_u32(payload, x.sysval);
        put_u32(payload, x.interp_mode);
        put_u32(payload, x.bary);
        put_u32(payload, x.flat);
        put_u32(payload, x.aliased_components);
        put_u32(payload, x.float_input);
        put_fixed_str(payload, x.name, sizeof(x.name));
    }
    for (uint32_t i = 0; i < r.output_count; ++i) {
        const auto &x = r.outputs[i];
        put_u32(payload, x.location);
        put_u32(payload, x.slot);
        put_u32(payload, x.regid);
        put_u32(payload, x.inloc);
        put_u32(payload, x.compmask);
        put_u32(payload, x.half);
        put_u32(payload, x.sysval);
        put_u32(payload, x.interp_mode);
        put_u32(payload, x.bary);
        put_u32(payload, x.flat);
        put_u32(payload, x.aliased_components);
        put_u32(payload, x.float_input);
        put_fixed_str(payload, x.name, sizeof(x.name));
    }
    for (uint32_t i = 0; i < r.func_constant_count; ++i) {
        const auto &x = r.func_constants[i];
        put_u32(payload, x.index);
        put_u32(payload, x.type);
        put_u32(payload, x.required);
        put_u32(payload, x.specialized);
        put_fixed_str(payload, x.name, sizeof(x.name));
    }
    for (uint32_t i = 0; i < r.ubo_range_count; ++i) {
        const auto &x = r.ubo_ranges[i];
        put_u32(payload, x.binding);
        put_u32(payload, x.desc_set);
        put_u32(payload, x.bindless);
        put_u32(payload, x.start_bytes);
        put_u32(payload, x.end_bytes);
        put_u32(payload, x.dst_offset_bytes);
    }
    for (uint32_t i = 0; i < r.inline_sampler_count; ++i) {
        const auto &x = r.inline_samplers[i];
        put_u32(payload, x.desc_slot);
        put_u32(payload, x.desc_set);
        put_u32(payload, x.address_s);
        put_u32(payload, x.address_t);
        put_u32(payload, x.address_r);
        put_u32(payload, x.mag_filter);
        put_u32(payload, x.min_filter);
        put_u32(payload, x.mip_filter);
        put_u32(payload, x.unnormalized_coords);
        put_u32(payload, x.compare_func);
        put_u32(payload, x.max_anisotropy);
        put_u32(payload, x.border_color);
        put_f32(payload, x.lod_min);
        put_f32(payload, x.lod_max);
        put_u64(payload, x.raw_state[0]);
        put_u64(payload, x.raw_state[1]);
        put_fixed_str(payload, x.global_name, sizeof(x.global_name));
    }
    for (uint32_t i = 0; i < r.imm_word_count; ++i) {
        put_u32(payload, r.imm_words[i]);
    }

    // Build fixed 128-byte header; v3 authenticates header[0..96) || payload under file_sha
    if (payload.size() > kMaxCacheFileBytes - 128u) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    out_file_buf.reserve(128 + payload.size());
    put_u32(out_file_buf, kCacheMagic);
    put_u32(out_file_buf, NM_AIR_CACHE_FORMAT_VERSION);
    put_u32(out_file_buf, NM_AIR_CABI_VERSION);
    put_u32(out_file_buf, r.chip_id);
    put_u32(out_file_buf, static_cast<uint32_t>(payload.size()));
    put_u32(out_file_buf, static_cast<uint32_t>(rev.size()));
    put_u32(out_file_buf, static_cast<uint32_t>(shader->ir3_byte_count));
    put_u32(out_file_buf, r.binding_count);
    put_u32(out_file_buf, r.input_count);
    put_u32(out_file_buf, r.output_count);
    put_u32(out_file_buf, r.func_constant_count);
    put_u32(out_file_buf, r.ubo_range_count);
    put_u32(out_file_buf, r.inline_sampler_count);
    put_u32(out_file_buf, r.imm_word_count);
    put_u32(out_file_buf, 0u); // reserved0
    put_u32(out_file_buf, 0u); // reserved1
    put_bytes(out_file_buf, key->bytes, 32);
    if (out_file_buf.size() != 96) return NM_AIR_CACHE_ERR_INVALID;

    uint8_t file_sha[32]{};
    if (!nm::air::sha256_bytes_two_part(out_file_buf.data(), 96, payload.data(), payload.size(), file_sha)) {
        return NM_AIR_CACHE_ERR_IO;
    }

    put_bytes(out_file_buf, file_sha, 32);
    // Header must be exactly 128 bytes
    if (out_file_buf.size() != 128) return NM_AIR_CACHE_ERR_INVALID;
    put_bytes(out_file_buf, payload.data(), payload.size());
    return NM_AIR_CACHE_STORED;
}

NmAirCacheStatus nm_air_cache_encode_blob(const NmAirCacheKey *key,
                                          const NmAirCompiledShader *shader,
                                          uint8_t **out_bytes,
                                          size_t *out_size) {
    if (!out_bytes || !out_size) return NM_AIR_CACHE_ERR_INVALID;
    *out_bytes = nullptr;
    *out_size = 0;
    std::vector<uint8_t> buf;
    const NmAirCacheStatus st = encode_cache_blob(key, shader, buf);
    if (st != NM_AIR_CACHE_STORED) return st;
    uint8_t *copy = static_cast<uint8_t *>(std::malloc(buf.size()));
    if (!copy) return NM_AIR_CACHE_ERR_OOM;
    std::memcpy(copy, buf.data(), buf.size());
    *out_bytes = copy;
    *out_size = buf.size();
    return NM_AIR_CACHE_STORED;
}

void nm_air_cache_free_blob(uint8_t *bytes) {
    std::free(bytes);
}

NmAirCacheStatus nm_air_cache_store_ex(const char *cache_dir,
                                       const NmAirCacheKey *key,
                                       int metal_sandbox_naming,
                                       const NmAirCompiledShader *shader) {
    if (!cache_dir || !cache_dir[0]) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    std::vector<uint8_t> file_buf;
    const NmAirCacheStatus est = encode_cache_blob(key, shader, file_buf);
    if (est != NM_AIR_CACHE_STORED) {
        return est;
    }

    const bool metal_sandbox = (metal_sandbox_naming != 0);
    const std::string sub = cache_subdir_path(cache_dir, *key, metal_sandbox);
    if (!mkdir_p(sub, !metal_sandbox)) return NM_AIR_CACHE_ERR_IO;

    const std::string final_path = cache_entry_path(cache_dir, *key, metal_sandbox);
    std::string tmp_path;
    if (metal_sandbox) {
        // Must match Apple / Chromium Seatbelt allow-metal-shader-cache regex:
        //   ^<dir>/com\.apple\.metal(fe)?/[^/]+/functions[0-9]*\.data(\.tmp)?$
        tmp_path = final_path + ".tmp";
    } else {
        char suffix[64];
        std::snprintf(suffix, sizeof(suffix), ".%ld.%llu.tmp",
                      static_cast<long>(::getpid()),
                      static_cast<unsigned long long>(g_tmp_seq.fetch_add(1, std::memory_order_relaxed)));
        tmp_path = sub + "/." + std::string(key->hex, 16) + suffix;
    }

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0 && metal_sandbox && errno == EEXIST) {
        struct stat st_tmp{};
        if (::stat(tmp_path.c_str(), &st_tmp) == 0 && (::time(nullptr) - st_tmp.st_mtime) > 30) {
            (void)::unlink(tmp_path.c_str());
            fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        } else {
            return NM_AIR_CACHE_HIT;
        }
    }
    if (fd < 0) return NM_AIR_CACHE_ERR_IO;
    // Ensure shared system cache entries written by _windowserver remain world-readable even under umask 0077.
    if (!metal_sandbox) {
        struct stat fstb{};
        if (::fstat(fd, &fstb) == 0 && (fstb.st_mode & 0444) != 0444) {
            (void)::fchmod(fd, 0644);
        }
    }

    const bool wrote = write_all(fd, file_buf.data(), file_buf.size());
    const bool synced = wrote && fsync_fd(fd);
    const bool closed = (::close(fd) == 0);
    if (!synced || !closed) {
        (void)::unlink(tmp_path.c_str());
        return NM_AIR_CACHE_ERR_IO;
    }

    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        return NM_AIR_CACHE_ERR_IO;
    }

    // Best-effort parent directory fsync for crash durability
    const int dfd = ::open(sub.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        (void)::close(dfd);
    }
    return NM_AIR_CACHE_STORED;
}

NmAirCacheStatus nm_air_cache_store(const char *cache_dir,
                                    const NmAirCacheKey *key,
                                    const NmAirCompiledShader *shader) {
    return nm_air_cache_store_ex(cache_dir, key, is_metal_sandbox_cache_dir(cache_dir) ? 1 : 0, shader);
}

static NmAirCacheStatus decode_cache_blob(const uint8_t *raw_data,
                                          size_t raw_size,
                                          uint32_t chip_id,
                                          const NmAirCacheKey *key,
                                          NmAirCompiledShader *out_shader) {
    if (!raw_data || raw_size < 128 || raw_size > kMaxCacheFileBytes) {
        return NM_AIR_CACHE_ERR_CORRUPT;
    }
    Reader rd{raw_data, raw_size, 0};
    uint32_t magic = 0, fmt_ver = 0, cabi_ver = 0, file_chip = 0;
    uint32_t payload_bytes = 0, rev_len = 0, ir3_len = 0;
    uint32_t n_bind = 0, n_in = 0, n_out = 0, n_fc = 0, n_ubo = 0, n_ismp = 0, n_imm = 0;
    uint32_t rsv0 = 0, rsv1 = 0;
    uint8_t file_key[32]{}, file_sha[32]{};
    const bool hdr_ok =
        rd.get_u32(magic) && rd.get_u32(fmt_ver) && rd.get_u32(cabi_ver) && rd.get_u32(file_chip) &&
        rd.get_u32(payload_bytes) && rd.get_u32(rev_len) && rd.get_u32(ir3_len) &&
        rd.get_u32(n_bind) && rd.get_u32(n_in) && rd.get_u32(n_out) && rd.get_u32(n_fc) &&
        rd.get_u32(n_ubo) && rd.get_u32(n_ismp) && rd.get_u32(n_imm) &&
        rd.get_u32(rsv0) && rd.get_u32(rsv1) &&
        rd.get_bytes(file_key, 32) && rd.get_bytes(file_sha, 32);
    if (!hdr_ok || magic != kCacheMagic || rd.pos != 128) return NM_AIR_CACHE_ERR_CORRUPT;
    if (fmt_ver != NM_AIR_CACHE_FORMAT_VERSION || cabi_ver != NM_AIR_CABI_VERSION || file_chip != chip_id) {
        return NM_AIR_CACHE_ERR_MISMATCH;
    }
    if (std::memcmp(file_key, key->bytes, 32) != 0) return NM_AIR_CACHE_ERR_MISMATCH;
    if (rsv0 != 0u || rsv1 != 0u) return NM_AIR_CACHE_ERR_CORRUPT;
    if (payload_bytes != raw_size - 128u || ir3_len == 0 || ir3_len > payload_bytes || rev_len > 1024u) {
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    uint8_t calc_sha[32]{};
    if (!nm::air::sha256_bytes_two_part(raw_data, 96, raw_data + 128, payload_bytes, calc_sha)) {
        return NM_AIR_CACHE_ERR_IO;
    }
    if (std::memcmp(calc_sha, file_sha, 32) != 0) return NM_AIR_CACHE_ERR_CORRUPT;

    const std::string expected_rev = nm_air_compiler_revision();
    std::string file_rev(rev_len, '\0');
    if (!rd.get_bytes(file_rev.data(), rev_len)) return NM_AIR_CACHE_ERR_CORRUPT;
    if (file_rev != expected_rev) return NM_AIR_CACHE_ERR_MISMATCH;

    NmAirReflection &r = out_shader->reflection;
    if (!deserialize_reflection_scalars(rd, r) || r.binary_bytes != ir3_len || r.chip_id != chip_id) {
        nm_air_shader_free(out_shader);
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    out_shader->ir3_bytes = static_cast<uint8_t *>(std::malloc(ir3_len));
    if (!out_shader->ir3_bytes) {
        nm_air_shader_free(out_shader);
        return NM_AIR_CACHE_ERR_OOM;
    }
    out_shader->ir3_byte_count = ir3_len;
    if (!rd.get_bytes(out_shader->ir3_bytes, ir3_len)) {
        nm_air_shader_free(out_shader);
        return NM_AIR_CACHE_ERR_CORRUPT;
    }

    auto alloc_arr = [&]<typename T>(T *&ptr, uint32_t cnt, uint32_t max_cnt) -> NmAirCacheStatus {
        if (cnt > max_cnt) return NM_AIR_CACHE_ERR_CORRUPT;
        if (cnt == 0) { ptr = nullptr; return NM_AIR_CACHE_HIT; }
        ptr = static_cast<T *>(std::calloc(cnt, sizeof(T)));
        return ptr ? NM_AIR_CACHE_HIT : NM_AIR_CACHE_ERR_OOM;
    };

    auto fail_load = [&](NmAirCacheStatus st_code) -> NmAirCacheStatus {
        nm_air_shader_free(out_shader);
        return st_code;
    };

    NmAirCacheStatus ast = NM_AIR_CACHE_HIT;
    if ((ast = alloc_arr(r.bindings, n_bind, 4096u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.binding_count = n_bind;
    for (uint32_t i = 0; i < n_bind; ++i) {
        auto &x = r.bindings[i];
        if (!(rd.get_u32(x.kind) && rd.get_u32(x.metal_index) && rd.get_u32(x.desc_set) &&
              rd.get_u32(x.desc_slot) && rd.get_u32(x.access) && rd.get_u32(x.address_space) &&
              rd.get_u32(x.tex_dim) && rd.get_u32(x.tex_array) && rd.get_u32(x.type_size) &&
              rd.get_u32(x.buffer_size) && rd.get_fixed_str(x.name, sizeof(x.name)))) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
        if (x.kind == NM_AIR_BIND_TEX_MIP_TABLE &&
            (x.desc_slot >= kMaxBindlessSlotCount ||
             x.buffer_size == 0u ||
             x.buffer_size > kMaxBindlessSlotCount - x.desc_slot)) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
    }

    if ((ast = alloc_arr(r.inputs, n_in, 1024u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.input_count = n_in;
    for (uint32_t i = 0; i < n_in; ++i) {
        auto &x = r.inputs[i];
        if (!(rd.get_u32(x.location) && rd.get_u32(x.slot) && rd.get_u32(x.regid) &&
              rd.get_u32(x.inloc) && rd.get_u32(x.compmask) && rd.get_u32(x.half) &&
              rd.get_u32(x.sysval) && rd.get_u32(x.interp_mode) && rd.get_u32(x.bary) &&
              rd.get_u32(x.flat) && rd.get_u32(x.aliased_components) && rd.get_u32(x.float_input) &&
              rd.get_fixed_str(x.name, sizeof(x.name)))) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
    }

    if ((ast = alloc_arr(r.outputs, n_out, 1024u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.output_count = n_out;
    for (uint32_t i = 0; i < n_out; ++i) {
        auto &x = r.outputs[i];
        if (!(rd.get_u32(x.location) && rd.get_u32(x.slot) && rd.get_u32(x.regid) &&
              rd.get_u32(x.inloc) && rd.get_u32(x.compmask) && rd.get_u32(x.half) &&
              rd.get_u32(x.sysval) && rd.get_u32(x.interp_mode) && rd.get_u32(x.bary) &&
              rd.get_u32(x.flat) && rd.get_u32(x.aliased_components) && rd.get_u32(x.float_input) &&
              rd.get_fixed_str(x.name, sizeof(x.name)))) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
    }

    if ((ast = alloc_arr(r.func_constants, n_fc, 4096u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.func_constant_count = n_fc;
    for (uint32_t i = 0; i < n_fc; ++i) {
        auto &x = r.func_constants[i];
        if (!(rd.get_u32(x.index) && rd.get_u32(x.type) && rd.get_u32(x.required) &&
              rd.get_u32(x.specialized) && rd.get_fixed_str(x.name, sizeof(x.name)))) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
    }

    if ((ast = alloc_arr(r.ubo_ranges, n_ubo, 4096u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.ubo_range_count = n_ubo;
    for (uint32_t i = 0; i < n_ubo; ++i) {
        auto &x = r.ubo_ranges[i];
        if (!(rd.get_u32(x.binding) && rd.get_u32(x.desc_set) && rd.get_u32(x.bindless) &&
              rd.get_u32(x.start_bytes) && rd.get_u32(x.end_bytes) && rd.get_u32(x.dst_offset_bytes))) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
    }

    if ((ast = alloc_arr(r.inline_samplers, n_ismp, 256u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.inline_sampler_count = n_ismp;
    for (uint32_t i = 0; i < n_ismp; ++i) {
        auto &x = r.inline_samplers[i];
        if (!(rd.get_u32(x.desc_slot) && rd.get_u32(x.desc_set) && rd.get_u32(x.address_s) &&
              rd.get_u32(x.address_t) && rd.get_u32(x.address_r) && rd.get_u32(x.mag_filter) &&
              rd.get_u32(x.min_filter) && rd.get_u32(x.mip_filter) &&
              rd.get_u32(x.unnormalized_coords) && rd.get_u32(x.compare_func) &&
              rd.get_u32(x.max_anisotropy) && rd.get_u32(x.border_color) &&
              rd.get_f32(x.lod_min) && rd.get_f32(x.lod_max) &&
              rd.get_u64(x.raw_state[0]) && rd.get_u64(x.raw_state[1]) &&
              rd.get_fixed_str(x.global_name, sizeof(x.global_name)))) {
            return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
        }
    }

    if ((ast = alloc_arr(r.imm_words, n_imm, 65536u)) != NM_AIR_CACHE_HIT) return fail_load(ast);
    r.imm_word_count = n_imm;
    for (uint32_t i = 0; i < n_imm; ++i) {
        if (!rd.get_u32(r.imm_words[i])) return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
    }

    if (rd.pos != raw_size) return fail_load(NM_AIR_CACHE_ERR_CORRUPT);
    return NM_AIR_CACHE_HIT;
}

NmAirCacheStatus nm_air_cache_decode_blob(const uint8_t *raw_data,
                                          size_t raw_size,
                                          uint32_t chip_id,
                                          const NmAirCacheKey *key,
                                          NmAirCompiledShader *out_shader) {
    if (!raw_data || !valid_hex_key(key) || !out_shader) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    std::memset(out_shader, 0, sizeof(*out_shader));
    return decode_cache_blob(raw_data, raw_size, chip_id, key, out_shader);
}

NmAirCacheStatus nm_air_cache_load_ex(const char *cache_dir,
                                      uint32_t chip_id,
                                      const NmAirCacheKey *key,
                                      int metal_sandbox_naming,
                                      NmAirCompiledShader *out_shader) {
    if (!cache_dir || !cache_dir[0] || !valid_hex_key(key) || !out_shader) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    std::memset(out_shader, 0, sizeof(*out_shader));

    const bool metal_sandbox = (metal_sandbox_naming != 0);
    const std::string final_path = cache_entry_path(cache_dir, *key, metal_sandbox);
    const int fd = ::open(final_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return (errno == ENOENT) ? NM_AIR_CACHE_MISS : NM_AIR_CACHE_ERR_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)::close(fd);
        return NM_AIR_CACHE_ERR_IO;
    }
    if (st.st_size < 128 || static_cast<size_t>(st.st_size) > kMaxCacheFileBytes) {
        (void)::close(fd);
        return NM_AIR_CACHE_ERR_CORRUPT;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < raw.size()) {
        ssize_t n = ::read(fd, raw.data() + got, raw.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            return NM_AIR_CACHE_ERR_IO;
        }
        if (n == 0) break;
        got += static_cast<size_t>(n);
    }
    (void)::close(fd);
    if (got != raw.size()) return NM_AIR_CACHE_ERR_CORRUPT;
    return decode_cache_blob(raw.data(), raw.size(), chip_id, key, out_shader);
}

NmAirCacheStatus nm_air_cache_load(const char *cache_dir,
                                   uint32_t chip_id,
                                   const NmAirCacheKey *key,
                                   NmAirCompiledShader *out_shader) {
    return nm_air_cache_load_ex(cache_dir, chip_id, key, is_metal_sandbox_cache_dir(cache_dir) ? 1 : 0, out_shader);
}

namespace {
struct MappedAirPack {
    std::string path;
    // For writable / non-mmap packs, keep ONLY the compact header+index table (~376 KiB for 7,837
    // shaders) in process RAM and pread() individual ~4 KiB shader payloads on hit via `fd`.
    // Avoids allocating a 36+ MiB private anonymous heap copy in every Metal process while staying
    // 100% immune to SIGBUS if the underlying file is modified or truncated.
    std::unique_ptr<std::vector<uint8_t>> index_buf;
    const uint8_t *index_base = nullptr;
    const uint8_t *mapped_base = nullptr; // non-null only for read-only MNT_RDONLY mmap
    int fd = -1;                          // open O_RDONLY|O_CLOEXEC fd when mapped_base == nullptr
    size_t file_size = 0;
    uint32_t count = 0;

    MappedAirPack() = default;
    MappedAirPack(const MappedAirPack &) = delete;
    MappedAirPack &operator=(const MappedAirPack &) = delete;
    ~MappedAirPack() {
        if (fd >= 0) {
            (void)::close(fd);
            fd = -1;
        }
        if (mapped_base != nullptr && file_size > 0) {
            (void)::munmap(const_cast<uint8_t *>(mapped_base), file_size);
            mapped_base = nullptr;
        }
    }
};

constexpr size_t kPackHeaderBytes = 16u;
constexpr size_t kPackEntryBytes = 48u;
constexpr uint32_t kPackMaxEntries = 1u << 20;
constexpr size_t kPackMaxFileBytes = 256u * 1024u * 1024u;

static uint32_t rd_le32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static uint64_t rd_le64(const uint8_t *p) {
    return uint64_t(rd_le32(p)) | (uint64_t(rd_le32(p + 4)) << 32);
}

static NmAirCacheStatus pread_all(int fd, uint8_t *dst, size_t len, uint64_t off) {
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::pread(fd, dst + got, len - got, static_cast<off_t>(off + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return NM_AIR_CACHE_ERR_IO;
        }
        if (n == 0) {
            return NM_AIR_CACHE_ERR_CORRUPT;
        }
        got += static_cast<size_t>(n);
    }
    return NM_AIR_CACHE_HIT;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) (void)::close(fd);
    }
    ScopedFd(const ScopedFd &) = delete;
    ScopedFd &operator=(const ScopedFd &) = delete;
    int release() {
        int r = fd;
        fd = -1;
        return r;
    }
};

static constexpr size_t kMaxCachedPacks = 8u;

static NmAirCacheStatus get_mapped_pack(const char *pack_path,
                                        bool allow_mmap,
                                        std::shared_ptr<const MappedAirPack> &out_pack) {
    static std::mutex s_pack_mu;
    static std::vector<std::shared_ptr<MappedAirPack>> s_packs;
    std::lock_guard<std::mutex> lk(s_pack_mu);
    for (const auto &p : s_packs) {
        if (p->path == pack_path && (allow_mmap || p->fd >= 0)) {
            out_pack = p;
            return NM_AIR_CACHE_HIT;
        }
    }
    ScopedFd fd_guard(::open(pack_path, O_RDONLY | O_CLOEXEC));
    if (fd_guard.fd < 0) {
        return (errno == ENOENT) ? NM_AIR_CACHE_MISS : NM_AIR_CACHE_ERR_IO;
    }
    struct stat st{};
    if (::fstat(fd_guard.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        return NM_AIR_CACHE_ERR_IO;
    }
    if (st.st_size < static_cast<off_t>(kPackHeaderBytes) ||
        static_cast<uint64_t>(st.st_size) > kPackMaxFileBytes) {
        return NM_AIR_CACHE_ERR_CORRUPT;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    // Only mmap when the already-open fd resides on a read-only mount (MNT_RDONLY / ST_RDONLY),
    // avoiding path-based TOCTOU and SIGBUS on mutable/truncatable filesystems.
    bool ro_mount = false;
#ifdef __APPLE__
    struct statfs sfs{};
    if (::fstatfs(fd_guard.fd, &sfs) == 0 && (sfs.f_flags & MNT_RDONLY) != 0u) {
        ro_mount = true;
    }
#else
    struct statvfs svfs{};
    if (::fstatvfs(fd_guard.fd, &svfs) == 0 && (svfs.f_flag & ST_RDONLY) != 0ul) {
        ro_mount = true;
    }
#endif
    const bool use_pread_index = (!allow_mmap || !ro_mount);
    auto entry = std::make_shared<MappedAirPack>();
    entry->path = pack_path;
    entry->file_size = file_size;

    if (use_pread_index) {
#ifdef F_RDAHEAD
        // Disable speculative multi-hundred-KiB kernel read-ahead on random 4 KiB shader preads.
        (void)::fcntl(fd_guard.fd, F_RDAHEAD, 0);
#endif
        uint8_t hdr[kPackHeaderBytes]{};
        const NmAirCacheStatus hst = pread_all(fd_guard.fd, hdr, kPackHeaderBytes, 0u);
        if (hst != NM_AIR_CACHE_HIT) {
            return hst;
        }
        if (std::memcmp(hdr, "NMAIRPK1", 8) != 0) {
            return NM_AIR_CACHE_ERR_CORRUPT;
        }
        const uint32_t count = rd_le32(hdr + 8);
        const uint32_t rsv = rd_le32(hdr + 12);
        if (rsv != 0u || count > kPackMaxEntries ||
            static_cast<uint64_t>(count) * kPackEntryBytes > file_size - kPackHeaderBytes) {
            return NM_AIR_CACHE_ERR_CORRUPT;
        }
        const size_t index_bytes = kPackHeaderBytes + static_cast<size_t>(count) * kPackEntryBytes;
        auto idx_buf = std::make_unique<std::vector<uint8_t>>(index_bytes);
        std::memcpy(idx_buf->data(), hdr, kPackHeaderBytes);
        if (count > 0u) {
            const NmAirCacheStatus ist = pread_all(
                fd_guard.fd, idx_buf->data() + kPackHeaderBytes, index_bytes - kPackHeaderBytes, kPackHeaderBytes);
            if (ist != NM_AIR_CACHE_HIT) {
                return ist;
            }
        }
        entry->index_buf = std::move(idx_buf);
        entry->index_base = entry->index_buf->data();
        entry->mapped_base = nullptr;
        entry->fd = fd_guard.release();
        entry->count = count;
    } else {
        void *mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd_guard.fd, 0);
        if (mapped == MAP_FAILED) {
            return NM_AIR_CACHE_ERR_IO;
        }
        const uint8_t *base = static_cast<const uint8_t *>(mapped);
        if (std::memcmp(base, "NMAIRPK1", 8) != 0) {
            (void)::munmap(mapped, file_size);
            return NM_AIR_CACHE_ERR_CORRUPT;
        }
        const uint32_t count = rd_le32(base + 8);
        const uint32_t rsv = rd_le32(base + 12);
        if (rsv != 0u || count > kPackMaxEntries ||
            static_cast<uint64_t>(count) * kPackEntryBytes > file_size - kPackHeaderBytes) {
            (void)::munmap(mapped, file_size);
            return NM_AIR_CACHE_ERR_CORRUPT;
        }
        entry->index_base = base;
        entry->mapped_base = base;
        entry->fd = -1;
        entry->count = count;
    }
    // Replace any existing entry for the same path and keep s_packs bounded so distinct paths never leak fds.
    s_packs.erase(
        std::remove_if(s_packs.begin(), s_packs.end(),
                       [&](const std::shared_ptr<MappedAirPack> &p) { return p->path == pack_path; }),
        s_packs.end());
    if (s_packs.size() >= kMaxCachedPacks) {
        s_packs.erase(s_packs.begin());
    }
    s_packs.push_back(entry);
    out_pack = std::move(entry);
    return NM_AIR_CACHE_HIT;
}
} // namespace

NmAirCacheStatus nm_air_cache_load_pack_ex(const char *pack_path,
                                           uint32_t chip_id,
                                           const NmAirCacheKey *key,
                                           int allow_mmap,
                                           NmAirCompiledShader *out_shader) {
    if (!pack_path || !pack_path[0] || !valid_hex_key(key) || !out_shader) {
        return NM_AIR_CACHE_ERR_INVALID;
    }
    std::memset(out_shader, 0, sizeof(*out_shader));
    std::shared_ptr<const MappedAirPack> pack;
    NmAirCacheStatus pst = get_mapped_pack(pack_path, allow_mmap != 0, pack);
    if (pst != NM_AIR_CACHE_HIT) return pst;
    if (!pack || pack->count == 0u) return NM_AIR_CACHE_MISS;

    const size_t file_size = pack->file_size;
    const uint32_t count = pack->count;
    const uint64_t table_end = kPackHeaderBytes + static_cast<uint64_t>(count) * kPackEntryBytes;
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        const uint8_t *ent = pack->index_base + kPackHeaderBytes + static_cast<size_t>(mid) * kPackEntryBytes;
        const int cmp = std::memcmp(ent, key->bytes, NM_AIR_CACHE_KEY_BYTES);
        if (cmp < 0) {
            lo = mid + 1u;
        } else if (cmp > 0) {
            hi = mid;
        } else {
            const uint64_t off = rd_le64(ent + 32);
            const uint64_t sz = rd_le64(ent + 40);
            if (off < table_end || sz < 128u || sz > kMaxCacheFileBytes ||
                off > file_size || sz > file_size - off) {
                return NM_AIR_CACHE_ERR_CORRUPT;
            }
            // Read/copy matched blob once into a local snapshot so SHA-256 verification and
            // deserialization operate on immutable bytes with zero TOCTOU or SIGBUS risk.
            std::vector<uint8_t> blob_copy(static_cast<size_t>(sz));
            if (pack->mapped_base != nullptr) {
                std::memcpy(blob_copy.data(), pack->mapped_base + off, static_cast<size_t>(sz));
            } else if (pack->fd >= 0) {
                const NmAirCacheStatus rst = pread_all(pack->fd, blob_copy.data(), static_cast<size_t>(sz), off);
                if (rst != NM_AIR_CACHE_HIT) return rst;
            } else {
                return NM_AIR_CACHE_ERR_IO;
            }
            return decode_cache_blob(blob_copy.data(), blob_copy.size(), chip_id, key, out_shader);
        }
    }
    return NM_AIR_CACHE_MISS;
}

NmAirCacheStatus nm_air_cache_load_pack(const char *pack_path,
                                        uint32_t chip_id,
                                        const NmAirCacheKey *key,
                                        NmAirCompiledShader *out_shader) {
    return nm_air_cache_load_pack_ex(pack_path, chip_id, key, 0, out_shader);
}

NmAirStatus nm_air_compile_cached(NmAirCompiler *compiler,
                                  const char *cache_dir,
                                  const NmAirCompileRequest *req,
                                  NmAirCompiledShader *out_shader,
                                  int *out_cache_hit) {
    if (out_cache_hit) *out_cache_hit = 0;
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;

    const bool can_use_cache = (cache_dir && cache_dir[0] != '\0') &&
                               (req->missing_linked_function_count == 0);
    const bool want_debug_text = (req->flags & (NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR)) != 0;

    extern uint32_t nm_air_compiler_chip_id(const NmAirCompiler *compiler);
    const uint32_t chip_id = nm_air_compiler_chip_id(compiler);
    const uint32_t eff_chip = chip_id ? chip_id : NM_AIR_CHIP_ADRENO_740;

    NmAirCacheKey key{};
    bool have_key = false;
    if (can_use_cache) {
        if (nm_air_cache_compute_key(eff_chip, req, &key) == NM_AIR_OK) {
            have_key = true;
            if (!want_debug_text) {
                if (nm_air_cache_load(cache_dir, eff_chip, &key, out_shader) == NM_AIR_CACHE_HIT) {
                    if (out_cache_hit) *out_cache_hit = 1;
                    return NM_AIR_OK;
                }
            }
        }
    }

    NmAirStatus st = nm_air_compile(compiler, req, out_shader);
    if (st == NM_AIR_OK && have_key) {
        (void)nm_air_cache_store(cache_dir, &key, out_shader);
    }
    return st;
}

} // extern "C"
