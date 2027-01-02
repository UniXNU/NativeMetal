// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir_internal.hpp"
#include "air_to_nir/mtlb_parser.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef NM_AIR_HAS_MESA
extern "C" {
#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/u_ycbcr.h"
/* Weak fallbacks for optional out-of-tree Mesa ir3 tuning hooks so NativeMetal
 * compiles and links cleanly against stock pinned Mesa as well as patched trees.
 * Return type of ir3_nir_cap_icache_loop_unroll matches Mesa ir3_nir.h (`bool`). */
__attribute__((weak)) void ir3_sched_set_tight_sy_cap(int cap) { (void)cap; }
__attribute__((weak)) bool ir3_nir_cap_icache_loop_unroll(nir_shader *nir) {
    (void)nir;
    return false;
}
}
#endif

namespace nm::air {

#ifdef NM_AIR_HAS_MESA
namespace {

std::string nir_to_string(nir_shader *s) {
    char *buf = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) return {};
    nir_print_shader(s, f);
    std::fclose(f);
    std::string out(buf ? buf : "", len);
    std::free(buf);
    return out;
}

uint32_t stage_to_cabi(AirStage st) {
    switch (st) {
        case AirStage::Vertex:   return NM_AIR_STAGE_VERTEX;
        case AirStage::Fragment: return NM_AIR_STAGE_FRAGMENT;
        case AirStage::Compute:  return NM_AIR_STAGE_COMPUTE;
        case AirStage::Visible:  return NM_AIR_STAGE_VISIBLE;
        default:                 return NM_AIR_STAGE_UNKNOWN;
    }
}

void format_io_tag(const std::string &tag, char dst[64]) {
    if (tag.size() < 64u) {
        std::snprintf(dst, 64u, "%s", tag.c_str());
        return;
    }
    uint8_t digest[32]{};
    sha256_bytes(reinterpret_cast<const uint8_t *>(tag.data()), tag.size(), digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::memcpy(dst, tag.data(), 45u);
    dst[45] = '#';
    for (size_t i = 0; i < 8u; ++i) {
        dst[46u + i * 2u] = kHex[(digest[i] >> 4) & 0xFu];
        dst[46u + i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    dst[62] = '\0';
}

bool extract_const_ssbo_slot_and_set(const nir_src &src, uint32_t &out_slot, uint32_t &out_set) {
    if (nir_src_is_const(src)) {
        out_slot = nir_src_as_uint(src);
        out_set = 0u;
        return out_slot < 64u;
    }
    if (src.ssa && nir_def_instr(src.ssa) &&
        nir_def_instr(src.ssa)->type == nir_instr_type_intrinsic) {
        const nir_intrinsic_instr *bi = nir_instr_as_intrinsic(nir_def_instr(src.ssa));
        if (bi->intrinsic == nir_intrinsic_bindless_resource_ir3 && nir_src_is_const(bi->src[0])) {
            out_slot = nir_src_as_uint(bi->src[0]);
            out_set = nir_intrinsic_desc_set(bi);
            return out_slot < 64u;
        }
    }
    return false;
}

bool extract_const_ssbo_slot(const nir_src &src, uint32_t &out_slot) {
    uint32_t set = 0u;
    return extract_const_ssbo_slot_and_set(src, out_slot, set);
}

bool try_extract_va_table_slot_and_set(nir_def *d, uint32_t &out_slot, uint32_t &out_set, int depth = 0) {
    if (!d || depth > 12) return false;
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return false;
    if (ins->type == nir_instr_type_intrinsic) {
        const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
        if (intr->intrinsic == nir_intrinsic_load_ubo &&
            nir_src_is_const(intr->src[1])) {
            uint32_t bslot = 0u;
            uint32_t bset = 0u;
            if (extract_const_ssbo_slot_and_set(intr->src[0], bslot, bset) && bslot == 31u) {
                const uint64_t bo = nir_src_as_uint(intr->src[1]);
                if ((bo & 7ULL) == 0ULL && (bo / 8ULL) < 31ULL) {
                    out_slot = static_cast<uint32_t>(bo / 8ULL);
                    out_set = bset;
                    return true;
                }
            }
        }
        return false;
    }
    if (ins->type != nir_instr_type_alu) return false;
    const nir_alu_instr *alu = nir_instr_as_alu(ins);
    if (alu->op == nir_op_pack_64_2x32 && alu->src[0].src.ssa) {
        return try_extract_va_table_slot_and_set(alu->src[0].src.ssa, out_slot, out_set, depth + 1);
    }
    if (alu->op == nir_op_iadd) {
        if (try_extract_va_table_slot_and_set(alu->src[0].src.ssa, out_slot, out_set, depth + 1)) return true;
        if (try_extract_va_table_slot_and_set(alu->src[1].src.ssa, out_slot, out_set, depth + 1)) return true;
    }
    return false;
}

bool try_extract_va_table_slot(nir_def *d, uint32_t &out_slot, int depth = 0) {
    uint32_t set = 0u;
    return try_extract_va_table_slot_and_set(d, out_slot, set, depth);
}

bool block_is_inside_any_loop(const nir_block *blk) {
    for (const nir_cf_node *p = blk ? blk->cf_node.parent : nullptr; p; p = p->parent) {
        if (p->type == nir_cf_node_loop) return true;
    }
    return false;
}

void mark_readonly_global_loads(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_PREAMBLE_GLOBAL_OPT");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable) return;
    static const bool s_per_slot = []() {
        const char *e = std::getenv("NM_AIR_RO_GLOBAL_PER_SLOT");
        return e && e[0] == '1';
    }();

    bool has_global_write = false;
    bool has_device_barrier = false;
    bool has_unknown_write = false;
    uint64_t written_slots = 0ULL;

    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                    case nir_intrinsic_store_ssbo: {
                        has_global_write = true;
                        uint32_t slot = 0u;
                        if (extract_const_ssbo_slot(intr->src[1], slot)) {
                            written_slots |= (1ULL << slot);
                        } else {
                            has_unknown_write = true;
                        }
                        break;
                    }
                    case nir_intrinsic_ssbo_atomic:
                    case nir_intrinsic_ssbo_atomic_swap: {
                        has_global_write = true;
                        uint32_t slot = 0u;
                        if (extract_const_ssbo_slot(intr->src[0], slot)) {
                            written_slots |= (1ULL << slot);
                        } else {
                            has_unknown_write = true;
                        }
                        break;
                    }
                    case nir_intrinsic_store_global: {
                        has_global_write = true;
                        uint32_t va_slot = 0u;
                        if (try_extract_va_table_slot(intr->src[1].ssa, va_slot)) {
                            written_slots |= (1ULL << va_slot);
                        } else {
                            has_unknown_write = true;
                        }
                        break;
                    }
                    case nir_intrinsic_store_global_ir3:
                    case nir_intrinsic_global_atomic:
                    case nir_intrinsic_global_atomic_swap:
                        has_global_write = true;
                        has_unknown_write = true;
                        break;
                    case nir_intrinsic_barrier: {
                        const uint32_t modes = static_cast<uint32_t>(nir_intrinsic_memory_modes(intr));
                        if (modes & (nir_var_mem_ssbo | nir_var_mem_global)) {
                            has_device_barrier = true;
                        }
                        break;
                    }
                    default:
                        break;
                }
            }
        }
    }

    const bool can_per_slot = s_per_slot && !has_device_barrier && !has_unknown_write;
    nir_foreach_function_impl (impl, nir) {
        nir_block *entry_block = nir_start_block(impl);
        nir_foreach_block (block, impl) {
            const bool is_entry = (block == entry_block);
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_global) {
                    unsigned acc = static_cast<unsigned>(nir_intrinsic_access(intr));
                    bool mark_ro = !has_global_write;
                    if (!mark_ro && can_per_slot) {
                        uint32_t va_slot = 0u;
                        if (try_extract_va_table_slot(intr->src[0].ssa, va_slot) &&
                            va_slot < 31u &&
                            (written_slots & (1ULL << va_slot)) == 0ULL) {
                            mark_ro = true;
                        }
                    }
                    if (mark_ro) {
                        acc |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
                    }
                    if (is_entry &&
                        (acc & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) ==
                            (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) {
                        acc |= ACCESS_CAN_SPECULATE;
                    }
                    nir_intrinsic_set_access(intr, static_cast<enum gl_access_qualifier>(acc));
                }
            }
        }
    }
}

bool legacy_v34_mode() {
    static const bool sLegacy = []() {
        const char *e = std::getenv("NM_AIR_LEGACY_V34");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sLegacy;
}

// Peel small constant 32-bit field offsets out of i2i64/u2u64(iadd/ior(dyn32, imm))
// and i2i64/u2u64(ishl(iadd/ior(dyn32, imm), sh)) in load_global/store_global address
// expressions so Mesa's nir_opt_load_store_vectorize coalesces scalar struct/matrix loads
// into vec4 ldg and lower_global_to_ir3_base_offset uses hardware imm / ldg.a offsets.
void peel_global_const_offset(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_PEEL_GLOBAL_OFF");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable) return;

    auto low_bits_disjoint = [](nir_def *dyn, uint32_t k) -> bool {
        nir_instr *di = nir_def_instr(dyn);
        if (!di || di->type != nir_instr_type_alu) return false;
        nir_alu_instr *dalu = nir_instr_as_alu(di);
        if (dalu->op == nir_op_ishl && nir_src_is_const(dalu->src[1].src)) {
            const uint32_t sh = nir_src_as_uint(dalu->src[1].src) & 31u;
            return (sh < 32u && k < (1u << sh));
        }
        if (dalu->op == nir_op_iand) {
            for (int s = 0; s < 2; ++s) {
                if (nir_src_is_const(dalu->src[s].src)) {
                    const uint32_t mask = nir_src_as_uint(dalu->src[s].src);
                    if ((mask & k) == 0u) return true;
                }
            }
        }
        if (!legacy_v34_mode() && dalu->op == nir_op_imul) {
            for (int s = 0; s < 2; ++s) {
                if (nir_src_is_const(dalu->src[s].src)) {
                    const uint32_t c = nir_src_as_uint(dalu->src[s].src);
                    if (c != 0u) {
                        const uint32_t low_pow2 = c & (~c + 1u);
                        if (k < low_pow2) return true;
                    }
                }
            }
        }
        return false;
    };

    auto extract_peelable_off32 = [&](nir_def *ext_def,
                                      nir_op &out_ext_op,
                                      nir_def *&out_dyn32,
                                      uint32_t &out_shift,
                                      uint64_t &out_k) -> bool {
        if (!ext_def || ext_def->bit_size != 64 || ext_def->num_components != 1) return false;
        nir_instr *ei = nir_def_instr(ext_def);
        if (!ei || ei->type != nir_instr_type_alu) return false;
        nir_alu_instr *ealu = nir_instr_as_alu(ei);
        if (ealu->op != nir_op_i2i64 && ealu->op != nir_op_u2u64) return false;
        nir_def *in32 = ealu->src[0].src.ssa;
        if (!in32 || in32->bit_size != 32 || in32->num_components != 1) return false;
        nir_instr *ii = nir_def_instr(in32);
        if (!ii || ii->type != nir_instr_type_alu) return false;
        nir_alu_instr *ialu = nir_instr_as_alu(ii);

        uint32_t sh = 0u;
        if (!legacy_v34_mode() && ialu->op == nir_op_ishl && nir_src_is_const(ialu->src[1].src)) {
            const uint32_t s = nir_src_as_uint(ialu->src[1].src);
            if (s > 0u && s <= 6u) {
                nir_def *inner = ialu->src[0].src.ssa;
                if (inner && inner->bit_size == 32 && inner->num_components == 1) {
                    nir_instr *inner_i = nir_def_instr(inner);
                    if (inner_i && inner_i->type == nir_instr_type_alu) {
                        nir_alu_instr *inner_alu = nir_instr_as_alu(inner_i);
                        if (inner_alu->op == nir_op_iadd || inner_alu->op == nir_op_ior) {
                            sh = s;
                            ialu = inner_alu;
                        }
                    }
                }
            }
        }

        if (ialu->op != nir_op_iadd && ialu->op != nir_op_ior) return false;

        int const_idx = -1;
        uint32_t k = 0;
        for (int s = 0; s < 2; ++s) {
            if (nir_src_is_const(ialu->src[s].src)) {
                const uint32_t v = nir_src_as_uint(ialu->src[s].src);
                if (v > 0u && (static_cast<uint64_t>(v) << sh) <= 65536u) {
                    const_idx = s;
                    k = v;
                    break;
                }
            }
        }
        if (const_idx < 0) return false;
        nir_def *dyn = ialu->src[1 - const_idx].src.ssa;
        if (!dyn || dyn->bit_size != 32 || dyn->num_components != 1) return false;

        if (ialu->op == nir_op_ior && !low_bits_disjoint(dyn, k)) return false;

        out_ext_op = ealu->op;
        out_dyn32 = dyn;
        out_shift = sh;
        out_k = static_cast<uint64_t>(k) << sh;
        return true;
    };

    bool progress = false;
    nir_foreach_function_impl (impl, nir) {
        bool impl_progress = false;
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                nir_src *addr_src = nullptr;
                if (intr->intrinsic == nir_intrinsic_load_global) {
                    addr_src = &intr->src[0];
                } else if (intr->intrinsic == nir_intrinsic_store_global) {
                    addr_src = &intr->src[1];
                } else {
                    continue;
                }
                nir_def *addr = addr_src->ssa;
                if (!addr || addr->bit_size != 64 || addr->num_components != 1) continue;
                nir_instr *ai = nir_def_instr(addr);
                if (!ai || ai->type != nir_instr_type_alu) continue;
                nir_alu_instr *aalu = nir_instr_as_alu(ai);
                if (aalu->op != nir_op_iadd) continue;

                nir_op ext_op = nir_op_i2i64;
                nir_def *dyn32 = nullptr;
                nir_def *base64 = nullptr;
                uint32_t sh = 0u;
                uint64_t k = 0;
                if (extract_peelable_off32(aalu->src[1].src.ssa, ext_op, dyn32, sh, k)) {
                    base64 = aalu->src[0].src.ssa;
                } else if (extract_peelable_off32(aalu->src[0].src.ssa, ext_op, dyn32, sh, k)) {
                    base64 = aalu->src[1].src.ssa;
                } else {
                    continue;
                }
                if (!base64 || base64->bit_size != 64 || base64->num_components != 1) continue;

                nir_builder b = nir_builder_at(nir_before_instr(instr));
                nir_def *scaled32 = (sh > 0u) ? nir_ishl_imm(&b, dyn32, sh) : dyn32;
                nir_def *ext = (ext_op == nir_op_i2i64) ? nir_i2i64(&b, scaled32) : nir_u2u64(&b, scaled32);
                nir_def *new_base = nir_iadd(&b, base64, ext);
                nir_def *new_addr = nir_iadd_imm(&b, new_base, k);
                nir_src_rewrite(addr_src, new_addr);
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
}

nir_mem_access_size_align nm_global_size_align(nir_intrinsic_op intrin,
                                               uint8_t bytes,
                                               uint8_t bit_size,
                                               uint32_t align_mul,
                                               uint32_t align_offset,
                                               bool offset_is_const,
                                               enum gl_access_qualifier access,
                                               const void *cb_data) {
    (void)intrin;
    (void)offset_is_const;
    (void)access;
    (void)cb_data;
    const uint32_t align = nir_combined_align(align_mul, align_offset);
    if ((bytes & 1u) != 0u || align == 1u) {
        bit_size = 8u;
    } else if ((bytes & 2u) != 0u || align == 2u) {
        bit_size = 16u;
    } else if (bit_size >= 32u) {
        bit_size = 32u;
    }
    const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / (bit_size / 8u), 4u)));
    return nir_mem_access_size_align{nc, bit_size, static_cast<uint16_t>(bit_size / 8u),
                                     nir_mem_access_shift_method_scalar};
}

bool is_known_nonneg_i32(nir_def *d, int depth = 0) {
    if (!d || d->bit_size != 32 || d->num_components != 1 || depth > 5) return false;
    if (nir_src_is_const(nir_src_for_ssa(d))) {
        return static_cast<int32_t>(nir_src_as_uint(nir_src_for_ssa(d))) >= 0;
    }
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return false;
    if (ins->type == nir_instr_type_phi) {
        // Recognize monotonic 0-initialized loop induction counters: phi(nonneg_const, phi + small_pos_const).
        nir_phi_instr *phi = nir_instr_as_phi(ins);
        int src_cnt = 0;
        bool has_nonneg_init = false;
        bool has_self_inc = false;
        nir_foreach_phi_src (psrc, phi) {
            ++src_cnt;
            if (src_cnt > 2) return false;
            nir_def *s = psrc->src.ssa;
            if (!s) return false;
            if (nir_src_is_const(psrc->src)) {
                if (static_cast<int32_t>(nir_src_as_uint(psrc->src)) >= 0) {
                    has_nonneg_init = true;
                }
            } else if (nir_def_instr(s) && nir_def_instr(s)->type == nir_instr_type_alu) {
                nir_alu_instr *salu = nir_instr_as_alu(nir_def_instr(s));
                if (salu->op == nir_op_iadd) {
                    nir_def *s0 = salu->src[0].src.ssa;
                    nir_def *s1 = salu->src[1].src.ssa;
                    if (s0 == d && nir_src_is_const(salu->src[1].src)) {
                        const int32_t step = static_cast<int32_t>(nir_src_as_uint(salu->src[1].src));
                        if (step >= 1 && step <= 4096) has_self_inc = true;
                    } else if (s1 == d && nir_src_is_const(salu->src[0].src)) {
                        const int32_t step = static_cast<int32_t>(nir_src_as_uint(salu->src[0].src));
                        if (step >= 1 && step <= 4096) has_self_inc = true;
                    }
                }
            }
        }
        return src_cnt == 2 && has_nonneg_init && has_self_inc;
    }
    if (ins->type == nir_instr_type_alu) {
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        switch (alu->op) {
            case nir_op_u2u32:
            case nir_op_b2i32:
                return true;
            case nir_op_ushr:
                return nir_src_is_const(alu->src[1].src) && nir_src_as_uint(alu->src[1].src) >= 1u;
            case nir_op_iand:
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src) &&
                        (nir_src_as_uint(alu->src[s].src) & 0x80000000u) == 0u) {
                        return true;
                    }
                }
                return false;
            case nir_op_ior:
                return is_known_nonneg_i32(alu->src[0].src.ssa, depth + 1) &&
                       is_known_nonneg_i32(alu->src[1].src.ssa, depth + 1);
            case nir_op_bcsel:
                return is_known_nonneg_i32(alu->src[1].src.ssa, depth + 1) &&
                       is_known_nonneg_i32(alu->src[2].src.ssa, depth + 1);
            case nir_op_umin:
                return is_known_nonneg_i32(alu->src[0].src.ssa, depth + 1) ||
                       is_known_nonneg_i32(alu->src[1].src.ssa, depth + 1);
            case nir_op_ishl: {
                if (nir_src_is_const(alu->src[1].src)) {
                    const uint32_t sh = nir_src_as_uint(alu->src[1].src);
                    if (sh <= 12u && is_known_nonneg_i32(alu->src[0].src.ssa, depth + 1)) {
                        return true;
                    }
                }
                return false;
            }
            case nir_op_imax: {
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src) &&
                        static_cast<int32_t>(nir_src_as_uint(alu->src[s].src)) >= 0) {
                        return true;
                    }
                }
                return is_known_nonneg_i32(alu->src[0].src.ssa, depth + 1) ||
                       is_known_nonneg_i32(alu->src[1].src.ssa, depth + 1);
            }
            case nir_op_imul: {
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src)) {
                        const int32_t stride = static_cast<int32_t>(nir_src_as_uint(alu->src[s].src));
                        if (stride >= 1 && stride <= 4096 &&
                            is_known_nonneg_i32(alu->src[1 - s].src.ssa, depth + 1)) {
                            return true;
                        }
                    }
                }
                return false;
            }
            case nir_op_iadd: {
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src)) {
                        const int32_t off = static_cast<int32_t>(nir_src_as_uint(alu->src[s].src));
                        if (off >= 0 && off <= 4096 &&
                            is_known_nonneg_i32(alu->src[1 - s].src.ssa, depth + 1)) {
                            return true;
                        }
                    }
                }
                return false;
            }
            default:
                return false;
        }
    }
    if (ins->type == nir_instr_type_intrinsic) {
        switch (nir_instr_as_intrinsic(ins)->intrinsic) {
            case nir_intrinsic_load_local_invocation_id:
            case nir_intrinsic_load_local_invocation_index:
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_subgroup_invocation:
            case nir_intrinsic_load_subgroup_id:
                return true;
            default:
                return false;
        }
    }
    return false;
}

void mark_speculatable_global_const_loads(nir_shader *nir);

// Hoist uniform-if-guarded constant-buffer global loads that are nested inside an
// outer divergent if (e.g. `if (depth < 1.0) { if (num_sun_lights != 0) { ldg(...) } }`)
// into a top-level uniform `if` right before the outer divergent `if`.
// Because the hoisted `if` sits at nonuniform_cf_nesting == 0, Mesa's nir_opt_preamble
// reconstructs the exact uniform guard inside the hardware preamble (shps..shpe) and
// loads all values ONCE per wave into constant RAM c[] with ZERO fault risk when cond==0.
uint32_t hoist_uniform_if_const_loads(nir_shader *nir, bool aggressive, uint32_t max_scalars_override = 0u) {
    if (legacy_v34_mode()) return 0u;
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_NO_UNIFORM_IF_HOIST");
        return !e || !e[0] || e[0] == '0';
    }();
    if (!s_enable) return 0u;

    auto is_u32_ext_simple = [](nir_def *d) -> bool {
        if (!d || d->bit_size != 64u || d->num_components != 1u) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op == nir_op_u2u64) {
            nir_def *src = alu->src[0].src.ssa;
            return src && src->bit_size == 32u && src->num_components == 1u;
        }
        if (alu->op == nir_op_i2i64) {
            nir_def *src = alu->src[0].src.ssa;
            return src && src->bit_size == 32u && src->num_components == 1u &&
                   (is_known_nonneg_i32(src) || !src->divergent);
        }
        return false;
    };

    auto peel_addr = [&](nir_def *addr, nir_def *&out_base, nir_def *&out_dyn,
                         int64_t &out_imm, bool &out_has_bad_dyn) {
        out_base = addr;
        out_dyn = nullptr;
        out_imm = 0;
        out_has_bad_dyn = false;
        nir_def *cur = addr;
        for (int depth = 0; depth < 8; ++depth) {
            nir_instr *ci = nir_def_instr(cur);
            if (ci && ci->type == nir_instr_type_alu &&
                nir_instr_as_alu(ci)->op == nir_op_iadd) {
                nir_alu_instr *alu = nir_instr_as_alu(ci);
                if (nir_src_is_const(alu->src[1].src)) {
                    out_imm += static_cast<int64_t>(nir_src_as_uint(alu->src[1].src));
                    cur = alu->src[0].src.ssa;
                    continue;
                }
                if (nir_src_is_const(alu->src[0].src)) {
                    out_imm += static_cast<int64_t>(nir_src_as_uint(alu->src[0].src));
                    cur = alu->src[1].src.ssa;
                    continue;
                }
                if (is_u32_ext_simple(alu->src[1].src.ssa)) {
                    if (out_dyn) out_has_bad_dyn = true;
                    else out_dyn = alu->src[1].src.ssa;
                    cur = alu->src[0].src.ssa;
                    continue;
                }
                if (is_u32_ext_simple(alu->src[0].src.ssa)) {
                    if (out_dyn) out_has_bad_dyn = true;
                    else out_dyn = alu->src[0].src.ssa;
                    cur = alu->src[1].src.ssa;
                    continue;
                }
            }
            break;
        }
        out_base = cur;
    };

    auto is_uniform_const_ptr = [](auto &self, nir_def *d, int depth) -> bool {
        if (!d || d->divergent || depth > 8) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            switch (intr->intrinsic) {
                case nir_intrinsic_load_ubo:
                case nir_intrinsic_load_ubo_vec4:
                case nir_intrinsic_load_push_constant:
                case nir_intrinsic_load_kernel_input:
                case nir_intrinsic_load_uniform:
                    return true;
                case nir_intrinsic_load_ssbo:
                case nir_intrinsic_load_global:
                case nir_intrinsic_load_global_constant: {
                    enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                    if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                        acc = static_cast<enum gl_access_qualifier>(
                            acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                    }
                    return (acc & ACCESS_NON_WRITEABLE) != 0;
                }
                default:
                    return false;
            }
        }
        if (ins->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(ins);
            if (alu->op == nir_op_iadd) {
                return self(self, alu->src[0].src.ssa, depth + 1) ||
                       self(self, alu->src[1].src.ssa, depth + 1);
            }
            if (alu->op == nir_op_pack_64_2x32 || alu->op == nir_op_pack_64_2x32_split ||
                alu->op == nir_op_mov || alu->op == nir_op_vec2) {
                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                for (unsigned i = 0; i < nsrc; ++i) {
                    if (self(self, alu->src[i].src.ssa, depth + 1)) return true;
                }
            }
        }
        return false;
    };

    auto is_clonable_uniform_intrinsic = [&](nir_intrinsic_instr *intr) -> bool {
        if (!intr || intr->def.divergent) return false;
        switch (intr->intrinsic) {
            case nir_intrinsic_vulkan_resource_index:
            case nir_intrinsic_load_vulkan_descriptor:
            case nir_intrinsic_bindless_resource_ir3:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_kernel_input:
            case nir_intrinsic_load_uniform:
                return true;
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ubo_vec4:
                return nir_src_is_const(intr->src[1]) ||
                       ((nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) != 0);
            case nir_intrinsic_load_ssbo: {
                const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                return (acc & ACCESS_NON_WRITEABLE) && (acc & ACCESS_CAN_REORDER) &&
                       nir_src_is_const(intr->src[1]);
            }
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant: {
                enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                    acc = static_cast<enum gl_access_qualifier>(
                        acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                }
                return (acc & ACCESS_NON_WRITEABLE) && (acc & ACCESS_CAN_REORDER) &&
                       (acc & ACCESS_CAN_SPECULATE);
            }
            default:
                return false;
        }
    };

    auto can_clone_pure_uniform = [&](auto &self, nir_def *d, nir_block *top_blk, int depth) -> bool {
        if (!d || d->divergent || depth > 12) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || !ins->block) return false;
        if (nir_block_dominates(ins->block, top_blk)) return true;
        if (ins->type == nir_instr_type_load_const || ins->type == nir_instr_type_undef) {
            return true;
        }
        if (ins->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(ins);
            const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
            for (unsigned i = 0; i < nsrc; ++i) {
                if (!self(self, alu->src[i].src.ssa, top_blk, depth + 1)) return false;
            }
            return true;
        }
        if (aggressive && ins->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (!is_clonable_uniform_intrinsic(intr)) return false;
            const unsigned nsrc = nir_intrinsic_infos[intr->intrinsic].num_srcs;
            if (nsrc > 8u) return false;
            for (unsigned i = 0; i < nsrc; ++i) {
                if (!self(self, intr->src[i].ssa, top_blk, depth + 1)) return false;
            }
            return true;
        }
        return false;
    };

    auto clone_pure_uniform = [](auto &self, nir_builder &b, nir_def *d, nir_block *top_blk,
                                 std::unordered_map<nir_def *, nir_def *> &memo) -> nir_def * {
        if (!d) return nullptr;
        auto it = memo.find(d);
        if (it != memo.end()) return it->second;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || !ins->block || nir_block_dominates(ins->block, top_blk)) {
            memo[d] = d;
            return d;
        }
        if (ins->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(ins);
            nir_def *nd = nir_build_imm(&b, lc->def.num_components, lc->def.bit_size, lc->value);
            memo[d] = nd;
            return nd;
        }
        if (ins->type == nir_instr_type_undef) {
            nir_def *nd = nir_undef(&b, d->num_components, d->bit_size);
            memo[d] = nd;
            return nd;
        }
        if (ins->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *orig = nir_instr_as_intrinsic(ins);
            const unsigned nsrc = nir_intrinsic_infos[orig->intrinsic].num_srcs;
            if (nsrc > 8u) {
                memo[d] = d;
                return d;
            }
            nir_def *new_srcs[8]{};
            for (unsigned i = 0; i < nsrc; ++i) {
                new_srcs[i] = self(self, b, orig->src[i].ssa, top_blk, memo);
            }
            nir_intrinsic_instr *nintr = nir_intrinsic_instr_create(b.shader, orig->intrinsic);
            nintr->num_components = orig->num_components;
            std::memcpy(nintr->const_index, orig->const_index, sizeof(orig->const_index));
            for (unsigned i = 0; i < nsrc; ++i) {
                nintr->src[i] = nir_src_for_ssa(new_srcs[i]);
            }
            nir_def_init(&nintr->instr, &nintr->def, orig->def.num_components, orig->def.bit_size);
            nir_builder_instr_insert(&b, &nintr->instr);
            memo[d] = &nintr->def;
            return &nintr->def;
        }
        if (ins->type != nir_instr_type_alu) {
            memo[d] = d;
            return d;
        }
        nir_alu_instr *orig = nir_instr_as_alu(ins);
        if (orig->op >= nir_num_opcodes) {
            memo[d] = d;
            return d;
        }
        const unsigned nsrc = nir_op_infos[orig->op].num_inputs;
        if (nsrc > NIR_MAX_VEC_COMPONENTS) {
            memo[d] = d;
            return d;
        }
        nir_def *new_srcs[NIR_MAX_VEC_COMPONENTS]{};
        for (unsigned i = 0; i < nsrc; ++i) {
            new_srcs[i] = self(self, b, orig->src[i].src.ssa, top_blk, memo);
        }
        nir_alu_instr *nalu = nir_alu_instr_create(b.shader, orig->op);
        nalu->fp_math_ctrl = orig->fp_math_ctrl;
        nir_def_init(&nalu->instr, &nalu->def, orig->def.num_components, orig->def.bit_size);
        for (unsigned i = 0; i < nsrc; ++i) {
            nalu->src[i].src = nir_src_for_ssa(new_srcs[i]);
            for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; ++c) {
                nalu->src[i].swizzle[c] = orig->src[i].swizzle[c];
            }
        }
        nir_builder_instr_insert(&b, &nalu->instr);
        memo[d] = &nalu->def;
        return &nalu->def;
    };

    auto all_enclosing_ifs_divergent_nol = [](nir_block *block) -> bool {
        nir_cf_node *node = block ? block->cf_node.parent : nullptr;
        while (node && node->type != nir_cf_node_function) {
            if (node->type == nir_cf_node_loop) return false;
            if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                if (!nif->condition.ssa || !nif->condition.ssa->divergent) return false;
            }
            node = node->parent;
        }
        return node && node->type == nir_cf_node_function;
    };

    // Process at most one CFG-mutating HoistGroup per iteration so nir_push_if /
    // nir_def_rewrite_uses / nir_instr_remove never leave stale block dominance
    // indices, newly-inserted nir_phi_instrs, or dangling nir_def pointers for a
    // subsequent group in the same pass.
    const int max_iters = aggressive ? 16 : 8;
    const uint32_t max_hoisted_scalars = max_scalars_override ? max_scalars_override : (aggressive ? 384u : 256u);
    uint32_t total_hoisted_scalars = 0u;
    for (int iter = 0; iter < max_iters; ++iter) {
        nir_divergence_analysis(nir);
        bool iter_progress = false;

        nir_foreach_function_impl (impl, nir) {
            nir_metadata_require(impl, static_cast<nir_metadata>(nir_metadata_dominance | nir_metadata_block_index));

            std::unordered_set<nir_def *> uncond_bases;
            if (aggressive) {
                nir_foreach_block (block, impl) {
                    const bool blk_top =
                        block->cf_node.parent && block->cf_node.parent->type == nir_cf_node_function;
                    if (!blk_top && !all_enclosing_ifs_divergent_nol(block)) continue;
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_intrinsic) continue;
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic != nir_intrinsic_load_global &&
                            intr->intrinsic != nir_intrinsic_load_global_constant) continue;
                        nir_def *addr = intr->src[0].ssa;
                        if (!addr || addr->bit_size != 64u || addr->num_components != 1u) continue;
                        nir_def *base = nullptr;
                        nir_def *dyn = nullptr;
                        int64_t imm = 0;
                        bool has_bad_dyn = false;
                        peel_addr(addr, base, dyn, imm, has_bad_dyn);
                        if (base && (blk_top || !base->divergent)) {
                            uncond_bases.insert(base);
                        }
                    }
                }
            }

            struct GuardStep {
                nir_def *cond;
                bool in_then;
                bool operator==(const GuardStep &o) const { return cond == o.cond && in_then == o.in_then; }
            };
            struct HoistCand {
                nir_intrinsic_instr *intr;
                nir_def *base;
                nir_def *dyn;
                int64_t imm;
                bool under_inner_div;
            };
            struct HoistGroup {
                nir_if *outer_div_if;
                nir_block *top_blk;
                std::vector<GuardStep> guards;
                std::unordered_set<nir_def *> direct_bases;
                std::vector<HoistCand> cands;
            };
            std::vector<HoistGroup> groups;

            auto find_or_add_group = [&](nir_if *outer_div, nir_block *top_blk,
                                         const std::vector<GuardStep> &guards) -> HoistGroup & {
                for (auto &g : groups) {
                    if (g.outer_div_if == outer_div && g.guards == guards) return g;
                }
                groups.push_back(HoistGroup{outer_div, top_blk, guards, {}, {}});
                return groups.back();
            };

            nir_foreach_block (block, impl) {
                // Walk enclosing CF chain; skip top-level or anything inside a loop.
                struct EncIf {
                    nir_if *nif;
                    bool in_then;
                    bool divergent;
                };
                std::vector<EncIf> chain;
                bool in_loop = false;
                nir_cf_node *node = block->cf_node.parent;
                while (node && node->type != nir_cf_node_function) {
                    if (node->type == nir_cf_node_loop) {
                        in_loop = true;
                        break;
                    }
                    if (node->type == nir_cf_node_if) {
                        nir_if *pif = nir_cf_node_as_if(node);
                        nir_block *ft = nir_if_first_then_block(pif);
                        nir_block *lt = nir_if_last_then_block(pif);
                        const bool in_then = (block->index >= ft->index && block->index <= lt->index);
                        const bool div = !pif->condition.ssa || pif->condition.ssa->divergent;
                        chain.push_back(EncIf{pif, in_then, div});
                    }
                    node = node->parent;
                }
                if (in_loop || chain.size() < 2u) continue;
                std::reverse(chain.begin(), chain.end()); // outermost -> innermost

                int outer_div_idx = -1;
                for (int i = 0; i < static_cast<int>(chain.size()); ++i) {
                    if (chain[i].divergent) {
                        outer_div_idx = i;
                        break;
                    }
                }
                if (outer_div_idx < 0) continue;

                std::vector<GuardStep> guards;
                int last_unif_idx = -1;
                for (int i = outer_div_idx + 1; i < static_cast<int>(chain.size()); ++i) {
                    if (!chain[i].divergent) {
                        guards.push_back(GuardStep{chain[i].nif->condition.ssa, chain[i].in_then});
                        last_unif_idx = i;
                    }
                }
                if (guards.empty() || guards.size() > 3u) continue;

                bool under_inner_div = false;
                for (int i = last_unif_idx + 1; i < static_cast<int>(chain.size()); ++i) {
                    if (chain[i].divergent) {
                        under_inner_div = true;
                        break;
                    }
                }

                nir_if *outer_div = chain[outer_div_idx].nif;
                nir_cf_node *prev_cf = nir_cf_node_prev(&outer_div->cf_node);
                if (!prev_cf || prev_cf->type != nir_cf_node_block) continue;
                nir_block *top_blk = nir_cf_node_as_block(prev_cf);

                bool guards_ok = true;
                for (const auto &gs : guards) {
                    if (!can_clone_pure_uniform(can_clone_pure_uniform, gs.cond, top_blk, 0)) {
                        guards_ok = false;
                        break;
                    }
                }
                if (!guards_ok) continue;

                nir_foreach_instr (instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    if (intr->intrinsic != nir_intrinsic_load_global &&
                        intr->intrinsic != nir_intrinsic_load_global_constant) continue;
                    enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                    if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                        acc = static_cast<enum gl_access_qualifier>(acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                    }
                    if (!((acc & ACCESS_NON_WRITEABLE) && (acc & ACCESS_CAN_REORDER))) continue;
                    if (intr->def.bit_size != 8u && intr->def.bit_size != 16u && intr->def.bit_size != 32u) continue;
                    if (intr->def.num_components < 1u || intr->def.num_components > 4u) continue;
                    nir_def *addr = intr->src[0].ssa;
                    if (!addr || addr->bit_size != 64u || addr->num_components != 1u || addr->divergent) continue;
                    if (!can_clone_pure_uniform(can_clone_pure_uniform, addr, top_blk, 0)) continue;

                    nir_def *base = nullptr;
                    nir_def *dyn = nullptr;
                    int64_t imm = 0;
                    bool has_bad_dyn = false;
                    peel_addr(addr, base, dyn, imm, has_bad_dyn);
                    if (has_bad_dyn || !base || base->divergent || (dyn && dyn->divergent)) continue;
                    if (imm < 0 || imm > 4096LL) continue;

                    HoistGroup &grp = find_or_add_group(outer_div, top_blk, guards);
                    if (!under_inner_div) {
                        grp.direct_bases.insert(base);
                    }
                    grp.cands.push_back(HoistCand{intr, base, dyn, imm, under_inner_div});
                }
            }

            bool impl_progress = false;
            nir_builder b = nir_builder_create(impl);
            struct HoistKey {
                const nir_def *base;
                const nir_def *dyn;
                int64_t imm;
                uint16_t intr_op;
                uint8_t nc;
                uint8_t bs;
                bool guarded;
                bool operator==(const HoistKey &o) const {
                    return base == o.base && dyn == o.dyn && imm == o.imm &&
                           intr_op == o.intr_op && nc == o.nc && bs == o.bs && guarded == o.guarded;
                }
            };
            struct HoistEntry {
                HoistKey key;
                std::vector<nir_intrinsic_instr *> origs;
            };
            std::vector<HoistKey> seen_unguarded_keys;
            auto has_seen_unguarded = [&](const HoistKey &k) -> bool {
                for (const auto &sk : seen_unguarded_keys) {
                    if (sk == k) return true;
                }
                return false;
            };
            for (auto &grp : groups) {
                std::vector<HoistEntry> direct_hoist;
                // Sub-groups for under_inner_div loads whose base needs a runtime >= 0x10000 null guard.
                std::vector<std::pair<nir_def *, std::vector<HoistEntry>>> guarded_hoist;
                auto find_entry = [](std::vector<HoistEntry> &vec, const HoistKey &k) -> HoistEntry * {
                    for (auto &e : vec) {
                        if (e.key == k) return &e;
                    }
                    return nullptr;
                };
                auto add_entry = [&](std::vector<HoistEntry> &vec, const HoistKey &k, nir_intrinsic_instr *intr) -> bool {
                    if (HoistEntry *ex = find_entry(vec, k)) {
                        ex->origs.push_back(intr);
                        return true;
                    }
                    const bool free_dup = grp.guards.empty() && has_seen_unguarded(k);
                    const uint32_t scalars = intr->def.num_components;
                    if (!free_dup && total_hoisted_scalars + scalars > max_hoisted_scalars) {
                        return false;
                    }
                    if (!free_dup) {
                        total_hoisted_scalars += scalars;
                        if (grp.guards.empty()) seen_unguarded_keys.push_back(k);
                    }
                    vec.push_back(HoistEntry{k, {intr}});
                    return true;
                };
                auto add_guarded = [&](nir_def *base, const HoistKey &k, nir_intrinsic_instr *intr) {
                    for (auto &p : guarded_hoist) {
                        if (p.first == base) {
                            add_entry(p.second, k, intr);
                            return;
                        }
                    }
                    std::vector<HoistEntry> tmp;
                    if (add_entry(tmp, k, intr)) {
                        guarded_hoist.push_back({base, std::move(tmp)});
                    }
                };
                for (const auto &c : grp.cands) {
                    const uint8_t nc = static_cast<uint8_t>(c.intr->def.num_components);
                    const uint8_t bs = static_cast<uint8_t>(c.intr->def.bit_size);
                    const uint16_t iop = static_cast<uint16_t>(c.intr->intrinsic);
                    if (!c.under_inner_div || grp.direct_bases.count(c.base) > 0u) {
                        add_entry(direct_hoist, HoistKey{c.base, c.dyn, c.imm, iop, nc, bs, false}, c.intr);
                    } else if (aggressive) {
                        if (uncond_bases.count(c.base) > 0u) {
                            add_entry(direct_hoist, HoistKey{c.base, c.dyn, c.imm, iop, nc, bs, false}, c.intr);
                        } else if (c.imm <= 2048LL &&
                                   is_uniform_const_ptr(is_uniform_const_ptr, c.base, 0)) {
                            add_guarded(c.base, HoistKey{c.base, c.dyn, c.imm, iop, nc, bs, true}, c.intr);
                        }
                    }
                }
                if (direct_hoist.empty() && guarded_hoist.empty()) continue;

                b.cursor = nir_before_cf_node(&grp.outer_div_if->cf_node);
                std::unordered_map<nir_def *, nir_def *> memo;
                std::vector<nir_if *> pushed_ifs;
                pushed_ifs.reserve(grp.guards.size());
                for (const auto &gs : grp.guards) {
                    nir_def *c = clone_pure_uniform(clone_pure_uniform, b, gs.cond, grp.top_blk, memo);
                    if (!gs.in_then) c = nir_inot(&b, c);
                    pushed_ifs.push_back(nir_push_if(&b, c));
                }

                auto emit_merged_load = [&](const HoistEntry &ent,
                                            std::unordered_map<nir_def *, nir_def *> &cur_memo) -> nir_def * {
                    nir_intrinsic_instr *orig = ent.origs[0];
                    uint32_t align_mul = nir_intrinsic_align_mul(orig);
                    uint32_t align_off = nir_intrinsic_align_offset(orig);
                    for (size_t oi = 1; oi < ent.origs.size(); ++oi) {
                        const uint32_t am = nir_intrinsic_align_mul(ent.origs[oi]);
                        const uint32_t ao = nir_intrinsic_align_offset(ent.origs[oi]);
                        if (am < align_mul) {
                            align_mul = am;
                            align_off = (align_mul > 0u) ? (align_off % align_mul) : 0u;
                        }
                        if (align_mul > 0u && (ao % align_mul) != align_off) {
                            align_mul = 1u;
                            align_off = 0u;
                        }
                    }
                    nir_def *naddr = clone_pure_uniform(clone_pure_uniform, b, orig->src[0].ssa, grp.top_blk, cur_memo);
                    nir_intrinsic_instr *nintr = nir_intrinsic_instr_create(b.shader, orig->intrinsic);
                    nintr->num_components = orig->def.num_components;
                    nintr->src[0] = nir_src_for_ssa(naddr);
                    nir_intrinsic_set_access(nintr, nir_intrinsic_access(orig));
                    nir_intrinsic_set_align_mul(nintr, align_mul);
                    nir_intrinsic_set_align_offset(nintr, align_off);
                    nir_def_init(&nintr->instr, &nintr->def, orig->def.num_components, orig->def.bit_size);
                    nir_builder_instr_insert(&b, &nintr->instr);
                    return &nintr->def;
                };

                std::vector<std::vector<nir_intrinsic_instr *>> all_hoisted_groups;
                std::vector<nir_def *> cur_vals;
                for (const auto &ent : direct_hoist) {
                    nir_def *val = emit_merged_load(ent, memo);
                    all_hoisted_groups.push_back(ent.origs);
                    cur_vals.push_back(val);
                }

                for (auto &gp : guarded_hoist) {
                    // Clone base pointer outside the null-guard if, then guard all loads from it
                    // with `base >= 0x10000` (catches both NULL and NULL+offset with zero SMMU risk).
                    nir_def *nbase = clone_pure_uniform(clone_pure_uniform, b, gp.first, grp.top_blk, memo);
                    nir_def *valid_ptr = nir_uge_imm(&b, nbase, 0x10000ULL);
                    nir_if *null_if = nir_push_if(&b, valid_ptr);
                    std::unordered_map<nir_def *, nir_def *> inner_memo = memo;
                    std::vector<nir_def *> gvals;
                    gvals.reserve(gp.second.size());
                    for (const auto &ent : gp.second) {
                        gvals.push_back(emit_merged_load(ent, inner_memo));
                    }
                    nir_pop_if(&b, null_if);
                    for (size_t k = 0; k < gp.second.size(); ++k) {
                        nir_def *u = nir_undef(&b, gvals[k]->num_components, gvals[k]->bit_size);
                        all_hoisted_groups.push_back(gp.second[k].origs);
                        cur_vals.push_back(nir_if_phi(&b, gvals[k], u));
                    }
                }

                for (int gi = static_cast<int>(pushed_ifs.size()) - 1; gi >= 0; --gi) {
                    nir_pop_if(&b, pushed_ifs[gi]);
                    for (size_t k = 0; k < cur_vals.size(); ++k) {
                        nir_def *u = nir_undef(&b, cur_vals[k]->num_components, cur_vals[k]->bit_size);
                        cur_vals[k] = nir_if_phi(&b, cur_vals[k], u);
                    }
                }

                for (size_t k = 0; k < all_hoisted_groups.size(); ++k) {
                    for (nir_intrinsic_instr *orig : all_hoisted_groups[k]) {
                        nir_def_rewrite_uses(&orig->def, cur_vals[k]);
                        nir_instr_remove(&orig->instr);
                    }
                }
                impl_progress = true;
                // CFG & dominance were mutated by nir_push_if / nir_instr_remove above;
                // recompute dominance & re-collect remaining groups on the next iteration.
                break;
            }

            if (impl_progress) {
                nir_progress(true, impl, nir_metadata_none);
                iter_progress = true;
            }
        }

        if (!iter_progress) break;
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return total_hoisted_scalars;
}

// Tag safe uniform constant-buffer load_global intrinsics with ACCESS_CAN_SPECULATE
// BEFORE cloning pre_global_ir3_nir so BOTH lower_global_to_ir3_base_offset AND the
// zero-spill fallback retain full CONST_SPEC=2 preamble hoisting into c[].
void mark_speculatable_global_const_loads(nir_shader *nir) {
    if (legacy_v34_mode()) return;

    auto is_u32_ext = [](nir_def *d) -> bool {
        if (!d || d->bit_size != 64u || d->num_components != 1u) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op == nir_op_u2u64) {
            nir_def *src = alu->src[0].src.ssa;
            return src && src->bit_size == 32u && src->num_components == 1u;
        }
        if (alu->op == nir_op_i2i64) {
            nir_def *src = alu->src[0].src.ssa;
            return src && src->bit_size == 32u && src->num_components == 1u &&
                   (is_known_nonneg_i32(src) || !src->divergent);
        }
        return false;
    };

    auto all_enclosing_ifs_divergent = [](nir_block *block, bool allow_loops) -> bool {
        nir_cf_node *node = block ? block->cf_node.parent : nullptr;
        while (node && node->type != nir_cf_node_function) {
            if (node->type == nir_cf_node_loop) {
                if (!allow_loops) return false;
            } else if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                if (!nif->condition.ssa || !nif->condition.ssa->divergent) return false;
            }
            node = node->parent;
        }
        return node && node->type == nir_cf_node_function;
    };

    auto peel_simple_addr = [&](nir_def *addr, nir_def *&out_base, nir_def *&out_dyn,
                                int64_t &out_imm, bool &out_has_bad_dyn) {
        out_base = addr;
        out_dyn = nullptr;
        out_imm = 0;
        out_has_bad_dyn = false;
        nir_def *cur = addr;
        for (int depth = 0; depth < 8; ++depth) {
            nir_instr *ci = nir_def_instr(cur);
            if (ci && ci->type == nir_instr_type_alu &&
                nir_instr_as_alu(ci)->op == nir_op_iadd) {
                nir_alu_instr *alu = nir_instr_as_alu(ci);
                if (nir_src_is_const(alu->src[1].src)) {
                    out_imm += static_cast<int64_t>(nir_src_as_uint(alu->src[1].src));
                    cur = alu->src[0].src.ssa;
                    continue;
                }
                if (nir_src_is_const(alu->src[0].src)) {
                    out_imm += static_cast<int64_t>(nir_src_as_uint(alu->src[0].src));
                    cur = alu->src[1].src.ssa;
                    continue;
                }
                if (is_u32_ext(alu->src[1].src.ssa)) {
                    if (out_dyn) {
                        out_has_bad_dyn = true;
                    } else {
                        out_dyn = alu->src[1].src.ssa;
                    }
                    cur = alu->src[0].src.ssa;
                    continue;
                }
                if (is_u32_ext(alu->src[0].src.ssa)) {
                    if (out_dyn) {
                        out_has_bad_dyn = true;
                    } else {
                        out_dyn = alu->src[0].src.ssa;
                    }
                    cur = alu->src[1].src.ssa;
                    continue;
                }
            }
            break;
        }
        out_base = cur;
    };

    static const bool s_allow_udyn_spec = []() {
        const char *e = std::getenv("NM_AIR_NO_UNIFORM_DYN_SPEC");
        return !e || !e[0] || e[0] == '0';
    }();

    nir_divergence_analysis(nir);

    struct BaseDynKey {
        nir_def *base;
        nir_def *dyn;
        bool operator==(const BaseDynKey &o) const { return base == o.base && dyn == o.dyn; }
    };
    struct BaseDynHash {
        size_t operator()(const BaseDynKey &k) const {
            return std::hash<void *>{}(k.base) ^ (std::hash<void *>{}(k.dyn) * 0x9e3779b97f4a7c15ULL);
        }
    };

    std::unordered_set<nir_def *> uncond_bases;
    std::unordered_map<BaseDynKey, int64_t, BaseDynHash> seen_max_imm;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            const bool blk_top =
                block->cf_node.parent && block->cf_node.parent->type == nir_cf_node_function;
            const bool blk_div_if =
                !blk_top && all_enclosing_ifs_divergent(block, false);
            if (!blk_top && !blk_div_if) continue;
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_global &&
                    intr->intrinsic != nir_intrinsic_load_global_constant) continue;
                nir_def *addr = intr->src[0].ssa;
                if (!addr || addr->bit_size != 64u || addr->num_components != 1u) continue;
                nir_def *base = nullptr;
                nir_def *dyn = nullptr;
                int64_t imm = 0;
                bool has_bad_dyn = false;
                peel_simple_addr(addr, base, dyn, imm, has_bad_dyn);
                if (base && (blk_top || !base->divergent)) {
                    uncond_bases.insert(base);
                    if (!has_bad_dyn && (!dyn || !dyn->divergent) && imm >= 0 && imm <= 4096LL) {
                        const BaseDynKey key{base, dyn};
                        auto it = seen_max_imm.find(key);
                        if (it == seen_max_imm.end() || imm > it->second) {
                            seen_max_imm[key] = imm;
                        }
                    }
                }
            }
        }
    }

    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            const bool is_top =
                block->cf_node.parent && block->cf_node.parent->type == nir_cf_node_function;
            const bool div_if_only =
                !is_top && all_enclosing_ifs_divergent(block, false);
            const bool div_if_or_loop =
                !is_top && !div_if_only && all_enclosing_ifs_divergent(block, true);
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_global &&
                    intr->intrinsic != nir_intrinsic_load_global_constant) continue;
                enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                    acc = static_cast<enum gl_access_qualifier>(
                        acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                }
                if (!((acc & ACCESS_NON_WRITEABLE) && (acc & ACCESS_CAN_REORDER))) continue;
                nir_def *addr = intr->src[0].ssa;
                if (!addr || addr->bit_size != 64u || addr->num_components != 1u) continue;
                nir_def *base = nullptr;
                nir_def *dyn = nullptr;
                int64_t imm = 0;
                bool has_bad_dyn = false;
                peel_simple_addr(addr, base, dyn, imm, has_bad_dyn);
                const bool small_const_off = (!dyn && !has_bad_dyn && imm >= 0 && imm <= 4096LL);
                // Uniform dynamic-offset constant loads (e.g. ring-buffer UBO base + uniform
                // c4.x + small imm) guarded ONLY by divergent thread/pixel bounds-check ifs
                // (never a uniform null/feature guard) are safe to hoist into preamble c[].
                const bool small_udyn_off =
                    s_allow_udyn_spec && !has_bad_dyn && base && !base->divergent &&
                    dyn && !dyn->divergent && imm >= 0 && imm <= 4096LL;
                bool proven_loop_udyn = false;
                if (s_allow_udyn_spec && div_if_or_loop && (small_const_off || small_udyn_off) &&
                    base && !base->divergent) {
                    auto it = seen_max_imm.find(BaseDynKey{base, dyn});
                    if (it != seen_max_imm.end() && imm <= it->second) {
                        proven_loop_udyn = true;
                    }
                }
                const bool safe_spec =
                    is_top ||
                    (small_const_off && base && uncond_bases.count(base) > 0u) ||
                    (div_if_only && (small_const_off || small_udyn_off) && base && !base->divergent) ||
                    proven_loop_udyn;
                if (safe_spec) {
                    acc = static_cast<enum gl_access_qualifier>(acc | ACCESS_CAN_SPECULATE);
                    nir_intrinsic_set_access(intr, acc);
                }
            }
        }
    }
}

// Lower load_global/load_global_constant/store_global directly to Adreno gen7 load_global_ir3 /
// store_global_ir3 with split (base64, off32, .base=imm) BEFORE ir3_nir_lower_64b_global (which
// hardcodes offset=0 and forces software 64-bit carry propagation for every offset!).
// Unlocks hardware ldg/stg imm13, ldg.a/stg.a g[base + off32 + imm8], and ldg.k bulk copies.
bool lower_global_to_ir3_base_offset(nir_shader *nir) {
    if (legacy_v34_mode()) return false;
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_GLOBAL_IR3_ADDR");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable) return false;

    // First split 64-bit / >vec4 / unaligned global accesses to native 8/16/32-bit <=vec4
    // (identical to Mesa ir3_nir.c:1554 ir3_mem_access_size_align) so 64-bit pointer loads
    // from argument buffers also become vec2 u32 load_global_ir3 with hardware imm/ldg.a!
    nir_lower_mem_access_bit_sizes_options mb_opts{};
    mb_opts.callback = nm_global_size_align;
    mb_opts.modes = nir_var_mem_global;
    if (nir_lower_mem_access_bit_sizes(nir, &mb_opts)) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }

    auto extract_u32_ext = [](nir_def *d) -> nir_def * {
        if (!d || d->bit_size != 64 || d->num_components != 1) return nullptr;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return nullptr;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op == nir_op_u2u64) {
            nir_def *src = alu->src[0].src.ssa;
            if (src && src->bit_size == 32 && src->num_components == 1) return src;
        } else if (alu->op == nir_op_i2i64) {
            nir_def *src = alu->src[0].src.ssa;
            if (src && src->bit_size == 32 && src->num_components == 1 && is_known_nonneg_i32(src)) {
                return src;
            }
        }
        return nullptr;
    };

    // Flatten an iadd64 tree into at most: remaining base64 terms + optional single off32 + imm64.
    auto decompose_addr64 = [&](nir_builder *b,
                                nir_def *addr,
                                nir_def *&out_base64,
                                nir_def *&out_off32,
                                int64_t &out_imm64) {
        std::vector<nir_def *> terms;
        std::vector<nir_def *> work = {addr};
        int64_t imm_sum = 0;
        int steps = 0;
        while (!work.empty() && steps < 12) {
            ++steps;
            nir_def *cur = work.back();
            work.pop_back();
            if (nir_src_is_const(nir_src_for_ssa(cur))) {
                imm_sum += static_cast<int64_t>(nir_src_as_uint(nir_src_for_ssa(cur)));
                continue;
            }
            nir_instr *ci = nir_def_instr(cur);
            if (ci && ci->type == nir_instr_type_alu && nir_instr_as_alu(ci)->op == nir_op_iadd) {
                nir_alu_instr *alu = nir_instr_as_alu(ci);
                work.push_back(alu->src[0].src.ssa);
                work.push_back(alu->src[1].src.ssa);
            } else {
                terms.push_back(cur);
            }
        }
        // Append any remaining unvisited work items safely.
        for (nir_def *rem : work) terms.push_back(rem);

        // Prefer a divergent or loop-varying u32 offset as hardware ldg.a off32 so that
        // top-level uniform buffer offsets stay in base64 (and hoist into preamble c[]).
        auto off32_priority = [](nir_def *u32) -> int {
            int prio = 0;
            if (u32->divergent) prio += 4;
            nir_instr *ui = nir_def_instr(u32);
            if (ui && ui->block) {
                nir_cf_node *n = ui->block->cf_node.parent;
                while (n && n->type != nir_cf_node_function) {
                    if (n->type == nir_cf_node_loop) {
                        prio += 8;
                        break;
                    }
                    prio += 1;
                    n = n->parent;
                }
            }
            return prio;
        };
        int best_idx = -1;
        int best_prio = -1;
        nir_def *best_u32 = nullptr;
        for (size_t ti = 0; ti < terms.size(); ++ti) {
            if (nir_def *u32 = extract_u32_ext(terms[ti])) {
                const int p = off32_priority(u32);
                if (best_idx < 0 || p > best_prio) {
                    best_idx = static_cast<int>(ti);
                    best_prio = p;
                    best_u32 = u32;
                }
            }
        }
        out_off32 = best_u32;
        std::vector<nir_def *> base_terms;
        base_terms.reserve(terms.size());
        for (size_t ti = 0; ti < terms.size(); ++ti) {
            if (static_cast<int>(ti) == best_idx) continue;
            base_terms.push_back(terms[ti]);
        }
        if (base_terms.empty()) {
            // Degenerate address with no 64-bit base; don't rewrite.
            out_base64 = nullptr;
            out_off32 = nullptr;
            out_imm64 = 0;
            return;
        }
        nir_def *base = base_terms[0];
        for (size_t i = 1; i < base_terms.size(); ++i) {
            base = nir_iadd(b, base, base_terms[i]);
        }
        out_base64 = base;
        out_imm64 = imm_sum;
    };

    nir_divergence_analysis(nir);
    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        bool impl_progress = false;
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                const bool is_load = (intr->intrinsic == nir_intrinsic_load_global ||
                                      intr->intrinsic == nir_intrinsic_load_global_constant);
                const bool is_store = (intr->intrinsic == nir_intrinsic_store_global);
                if (!is_load && !is_store) continue;

                const unsigned bs = is_load ? intr->def.bit_size : intr->src[0].ssa->bit_size;
                const unsigned nc = is_load ? intr->def.num_components : intr->num_components;
                if (bs != 8u && bs != 16u && bs != 32u) continue;
                if (nc < 1u || nc > 4u) continue;
                if (is_store && nir_intrinsic_write_mask(intr) != ((1u << nc) - 1u)) continue;

                nir_def *addr = is_load ? intr->src[0].ssa : intr->src[1].ssa;
                if (!addr || addr->bit_size != 64u || addr->num_components != 1u) continue;

                b.cursor = nir_before_instr(instr);
                nir_def *base64 = nullptr;
                nir_def *off32 = nullptr;
                int64_t imm64 = 0;
                decompose_addr64(&b, addr, base64, off32, imm64);
                if (!base64) continue;

                // Determine (eff_base64, eff_off32, eff_imm_base) for gen7 ldg/stg(.a):
                // - off32 == nullptr && -4096 <= imm64 <= 0x7fffffff -> src1 = imm32(imm64), base = 0
                //   (ir3_a6xx emits single `ldg/stg g[base+imm]` for [-4096,4095], `ldg.a` for larger,
                //    and `ir3_nir_lower_const_global_loads` emits `ldg.k` when aligned!)
                // - off32 != nullptr -> split imm64 = hi + rem (0 <= rem <= 255),
                //   eff_base64 = (hi == 0) ? base64 : base64 + hi, src1 = off32, base = rem
                //   (ir3_a6xx emits single `ldg.a/stg.a g[eff_base + off32 + rem]`!)
                nir_def *eff_base = base64;
                nir_def *eff_off = nullptr;
                int32_t eff_base_imm = 0;

                if (!off32) {
                    if (imm64 >= -4096LL && imm64 <= 0x7fffffffLL) {
                        eff_off = nir_imm_int(&b, static_cast<int32_t>(imm64));
                        eff_base_imm = 0;
                    } else {
                        eff_base = addr;
                        eff_off = nir_imm_int(&b, 0);
                        eff_base_imm = 0;
                    }
                } else {
                    const int64_t rem = imm64 & 255LL;
                    const int64_t hi = imm64 - rem;
                    if (hi != 0) {
                        eff_base = nir_iadd_imm(&b, base64, hi);
                    }
                    eff_off = off32;
                    eff_base_imm = static_cast<int32_t>(rem);
                }

                const uint32_t orig_align = nir_combined_align(
                    nir_intrinsic_align_mul(intr), nir_intrinsic_align_offset(intr));
                enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                if (intr->intrinsic == nir_intrinsic_load_global_constant) {
                    acc = static_cast<enum gl_access_qualifier>(
                        acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                }

                if (is_load) {
                    struct _nir_load_global_ir3_indices idx{};
                    idx.access = acc;
                    // Cap align_mul <= 8 so Mesa's ir3_nir_lower_const_global_loads never
                    // emits hardware ldg.k (which requires strict 16B base+offset alignment
                    // and caused GPU hangs on tier-2 argument-buffer constant pointers);
                    // ir3_nir_opt_preamble hoists all safe uniform loads cleanly into c[].
                    idx.align_mul = std::min<uint32_t>(orig_align, 8u);
                    idx.align_offset = 0u;
                    idx.offset_shift = 0u;
                    idx.base = eff_base_imm;
                    nir_def *rep = _nir_build_load_global_ir3(&b, nc, bs, eff_base, eff_off, idx);
                    nir_def_rewrite_uses(&intr->def, rep);
                    nir_instr_remove(instr);
                } else {
                    struct _nir_store_global_ir3_indices idx{};
                    idx.access = acc;
                    idx.align_mul = orig_align;
                    idx.align_offset = 0u;
                    idx.offset_shift = 0u;
                    idx.base = eff_base_imm;
                    _nir_build_store_global_ir3(&b, intr->src[0].ssa, eff_base, eff_off, idx);
                    nir_instr_remove(instr);
                }
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }
    if (any_progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return any_progress;
}

// Eliminate redundant loop-carried keyed-cache selects (v322, e.g. WLE_CS240 volumetric
// shadow-cascade cache): when a loop header has
//   prev_key = phi(entry: sentinel < 0, backedge: key_val)    (where key_val is provably >= 0)
//   cached   = phi(entry: init,         backedge: res)        (used ONLY inside `res`)
//   res      = bcsel(key_val == prev_key, cached, fresh)      (or != with swapped arms)
// and `fresh` is a pure ALU function of `key_val` and loop-invariant values only, then by
// induction `res == fresh` on every iteration k >= 0. Rewriting `res -> fresh` drops the dead
// loop-carried cache registers, comparison, and selects.
void opt_loop_redundant_keyed_cache(nir_shader *nir) {
    if (legacy_v34_mode()) return;
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_OPT_KEYED_CACHE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;

    auto is_finite_nonneg_float = [](auto &self, nir_def *d, int depth) -> bool {
        if (!d || d->num_components != 1 || depth > 8) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) {
            nir_const_value cv = nir_instr_as_load_const(ins)->value[0];
            double fv = (d->bit_size == 16) ? static_cast<double>(_mesa_half_to_float(cv.u16))
                                            : ((d->bit_size == 64) ? cv.f64 : static_cast<double>(cv.f32));
            return std::isfinite(fv) && fv >= 0.0;
        }
        if (ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        switch (alu->op) {
            case nir_op_b2f16:
            case nir_op_b2f32:
            case nir_op_u2f16:
            case nir_op_u2f32:
                return true;
            case nir_op_f2f16:
            case nir_op_f2f32:
                return self(self, alu->src[0].src.ssa, depth + 1);
            case nir_op_fadd:
            case nir_op_fmul:
                return self(self, alu->src[0].src.ssa, depth + 1) &&
                       self(self, alu->src[1].src.ssa, depth + 1);
            default:
                return false;
        }
    };

    auto is_provably_nonneg_i32 = [&](auto &self, nir_def *d, int depth) -> bool {
        if (!d || d->num_components != 1 || d->bit_size != 32 || depth > 8) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) {
            return nir_instr_as_load_const(ins)->value[0].i32 >= 0;
        }
        if (ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        switch (alu->op) {
            case nir_op_b2i32:
                return true;
            case nir_op_u2u32:
                return alu->src[0].src.ssa && alu->src[0].src.ssa->bit_size < 32u;
            case nir_op_ushr: {
                nir_def *sh = alu->src[1].src.ssa;
                if (sh && nir_def_instr(sh)->type == nir_instr_type_load_const) {
                    return (nir_instr_as_load_const(nir_def_instr(sh))->value[0].u32 & 31u) >= 1u;
                }
                return false;
            }
            case nir_op_iand: {
                for (unsigned s = 0; s < 2; ++s) {
                    nir_def *op = alu->src[s].src.ssa;
                    if (op && nir_def_instr(op)->type == nir_instr_type_load_const &&
                        (nir_instr_as_load_const(nir_def_instr(op))->value[0].u32 & 0x80000000u) == 0u) {
                        return true;
                    }
                }
                return false;
            }
            case nir_op_imax:
                return self(self, alu->src[0].src.ssa, depth + 1) ||
                       self(self, alu->src[1].src.ssa, depth + 1);
            case nir_op_imin:
                return self(self, alu->src[0].src.ssa, depth + 1) &&
                       self(self, alu->src[1].src.ssa, depth + 1);
            case nir_op_f2i32:
                return is_finite_nonneg_float(is_finite_nonneg_float, alu->src[0].src.ssa, depth + 1);
            case nir_op_iadd:
                return self(self, alu->src[0].src.ssa, depth + 1) &&
                       self(self, alu->src[1].src.ssa, depth + 1);
            default:
                return false;
        }
    };

    auto is_pure_fn_of_key = [](auto &self, nir_def *d, nir_def *key_def,
                                const std::unordered_set<nir_block *> &loop_blocks,
                                int depth) -> bool {
        if (!d || depth > 14) return false;
        if (d == key_def) return true;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const || ins->type == nir_instr_type_undef) return true;
        if (loop_blocks.count(ins->block) == 0u) return true;
        if (ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
        for (unsigned i = 0; i < nsrc; ++i) {
            if (!self(self, alu->src[i].src.ssa, key_def, loop_blocks, depth + 1)) return false;
        }
        return true;
    };

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        auto visit_cf_list = [&](auto &self, struct exec_list *cf_list) -> void {
            foreach_list_typed (nir_cf_node, node, node, cf_list) {
                if (node->type == nir_cf_node_if) {
                    nir_if *nif = nir_cf_node_as_if(node);
                    self(self, &nif->then_list);
                    self(self, &nif->else_list);
                } else if (node->type == nir_cf_node_loop) {
                    nir_loop *loop = nir_cf_node_as_loop(node);
                    self(self, &loop->body);
                    nir_block *hdr = nir_loop_first_block(loop);
                    if (!hdr) continue;
                    std::unordered_set<nir_block *> loop_blocks;
                    nir_foreach_block_in_cf_node (lb, &loop->cf_node) {
                        loop_blocks.insert(lb);
                    }
                    // Step 1: Collect candidate prev_key phis in loop header.
                    std::vector<std::pair<nir_phi_instr *, nir_def *>> key_phis;
                    nir_foreach_phi (phi, hdr) {
                        if (phi->def.num_components != 1 || phi->def.bit_size != 32) continue;
                        nir_def *entry_d = nullptr;
                        nir_def *back_d = nullptr;
                        unsigned nsrc = 0;
                        nir_foreach_phi_src (ps, phi) {
                            ++nsrc;
                            if (loop_blocks.count(ps->pred)) back_d = ps->src.ssa;
                            else entry_d = ps->src.ssa;
                        }
                        if (nsrc != 2 || !entry_d || !back_d) continue;
                        nir_instr *eins = nir_def_instr(entry_d);
                        if (!eins || eins->type != nir_instr_type_load_const) continue;
                        const int32_t sentinel = nir_instr_as_load_const(eins)->value[0].i32;
                        if (sentinel >= 0) continue;
                        if (is_provably_nonneg_i32(is_provably_nonneg_i32, back_d, 0)) {
                            key_phis.push_back({phi, back_d});
                        }
                    }
                    if (key_phis.empty()) continue;

                    // Step 2: Find cached phis whose sole use is bcsel(key == prev_key, cached, fresh).
                    for (const auto &[pk_phi, key_def] : key_phis) {
                        nir_foreach_phi (cphi, hdr) {
                            if (cphi == pk_phi || cphi->def.num_components != 1) continue;
                            nir_def *entry_d = nullptr;
                            nir_def *back_d = nullptr;
                            unsigned nsrc = 0;
                            nir_foreach_phi_src (ps, cphi) {
                                ++nsrc;
                                if (loop_blocks.count(ps->pred)) back_d = ps->src.ssa;
                                else entry_d = ps->src.ssa;
                            }
                            if (nsrc != 2 || !entry_d || !back_d) continue;
                            nir_instr *bins = nir_def_instr(back_d);
                            if (!bins || bins->type != nir_instr_type_alu) continue;
                            nir_alu_instr *bsel = nir_instr_as_alu(bins);
                            if (bsel->op != nir_op_bcsel) continue;
                            // Verify cphi->def has ONLY ONE use (inside bsel).
                            unsigned cphi_uses = 0;
                            bool only_in_bsel = true;
                            nir_foreach_use_including_if (u, &cphi->def) {
                                ++cphi_uses;
                                if (nir_src_is_if(u) || nir_src_use_instr(u) != &bsel->instr) {
                                    only_in_bsel = false;
                                }
                            }
                            if (cphi_uses != 1u || !only_in_bsel) continue;

                            nir_def *cond = bsel->src[0].src.ssa;
                            nir_def *tv = bsel->src[1].src.ssa;
                            nir_def *fv = bsel->src[2].src.ssa;
                            if (!cond || nir_def_instr(cond)->type != nir_instr_type_alu) continue;
                            nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(cond));
                            if (cmp->op != nir_op_ieq && cmp->op != nir_op_ine) continue;
                            nir_def *c0 = cmp->src[0].src.ssa;
                            nir_def *c1 = cmp->src[1].src.ssa;
                            const bool matches_pair =
                                (c0 == key_def && c1 == &pk_phi->def) ||
                                (c1 == key_def && c0 == &pk_phi->def);
                            if (!matches_pair) continue;

                            nir_def *fresh = nullptr;
                            if (cmp->op == nir_op_ieq && tv == &cphi->def && fv != &cphi->def) {
                                fresh = fv;
                            } else if (cmp->op == nir_op_ine && fv == &cphi->def && tv != &cphi->def) {
                                fresh = tv;
                            }
                            if (!fresh) continue;
                            if (!is_pure_fn_of_key(is_pure_fn_of_key, fresh, key_def, loop_blocks, 0)) continue;

                            nir_def_rewrite_uses(&bsel->def, fresh);
                            any_progress = true;
                        }
                    }
                }
            }
        };
        visit_cf_list(visit_cf_list, &impl->body);
    }
    if (any_progress) {
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
        nir_opt_remove_phis(nir);
        nir_opt_dce(nir);
    }
}

// Bit-exact 16/32-bit pack/unpack algebraic cleanup (v319): eliminates redundant
// `andg(old, 0xffff0000, zext16(lo)) & 0x0000ffff` masks and `u2u16(pack(hi, lo))` /
// `ushr(pack(hi, lo), 16)` roundtrips from half2 struct/vector element updates (e.g.
// SNL 1x64 radix FFT compute shaders).
void opt_bitpack_peepholes(nir_shader *nir) {
    if (legacy_v34_mode()) return;
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_BITPACK_OPT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;

    auto alu_src_scalar = [](nir_alu_instr *alu, unsigned idx) -> nir_def * {
        nir_def *s = alu->src[idx].src.ssa;
        if (!s || s->num_components != 1) return nullptr;
        return s;
    };
    auto get_const_u32 = [](nir_def *d, uint32_t &out) -> bool {
        if (!d || d->bit_size != 32 || d->num_components != 1) return false;
        nir_src src = nir_src_for_ssa(d);
        if (!nir_src_is_const(src)) return false;
        out = static_cast<uint32_t>(nir_src_as_uint(src));
        return true;
    };
    auto known_upper16_zero = [&](auto &&self, nir_def *d, int depth) -> bool {
        if (!d || d->bit_size != 32 || d->num_components != 1 || depth > 6) return false;
        uint32_t c = 0;
        if (get_const_u32(d, c)) return (c & 0xffff0000u) == 0u;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        switch (a->op) {
            case nir_op_u2u32: {
                nir_def *s0 = alu_src_scalar(a, 0);
                return s0 && s0->bit_size <= 16;
            }
            case nir_op_iand: {
                nir_def *s0 = alu_src_scalar(a, 0);
                nir_def *s1 = alu_src_scalar(a, 1);
                return self(self, s0, depth + 1) || self(self, s1, depth + 1);
            }
            case nir_op_ushr: {
                nir_def *s1 = alu_src_scalar(a, 1);
                uint32_t k = 0;
                return get_const_u32(s1, k) && (k & 31u) >= 16u;
            }
            case nir_op_ior:
            case nir_op_ixor: {
                nir_def *s0 = alu_src_scalar(a, 0);
                nir_def *s1 = alu_src_scalar(a, 1);
                return self(self, s0, depth + 1) && self(self, s1, depth + 1);
            }
            case nir_op_bcsel: {
                nir_def *s1 = alu_src_scalar(a, 1);
                nir_def *s2 = alu_src_scalar(a, 2);
                return self(self, s1, depth + 1) && self(self, s2, depth + 1);
            }
            default:
                return false;
        }
    };
    auto known_lower16_zero = [&](auto &&self, nir_def *d, int depth) -> bool {
        if (!d || d->bit_size != 32 || d->num_components != 1 || depth > 6) return false;
        uint32_t c = 0;
        if (get_const_u32(d, c)) return (c & 0x0000ffffu) == 0u;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        switch (a->op) {
            case nir_op_ishl: {
                nir_def *s1 = alu_src_scalar(a, 1);
                uint32_t k = 0;
                return get_const_u32(s1, k) && (k & 31u) >= 16u;
            }
            case nir_op_iand: {
                nir_def *s0 = alu_src_scalar(a, 0);
                nir_def *s1 = alu_src_scalar(a, 1);
                return self(self, s0, depth + 1) || self(self, s1, depth + 1);
            }
            case nir_op_ior:
            case nir_op_ixor: {
                nir_def *s0 = alu_src_scalar(a, 0);
                nir_def *s1 = alu_src_scalar(a, 1);
                return self(self, s0, depth + 1) && self(self, s1, depth + 1);
            }
            case nir_op_bcsel: {
                nir_def *s1 = alu_src_scalar(a, 1);
                nir_def *s2 = alu_src_scalar(a, 2);
                return self(self, s1, depth + 1) && self(self, s2, depth + 1);
            }
            default:
                return false;
        }
    };

    for (int iter = 0; iter < 6; ++iter) {
        bool any_progress = false;
        nir_foreach_function_impl (impl, nir) {
            nir_builder b = nir_builder_create(impl);
            bool impl_progress = false;
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.num_components != 1) continue;
                    nir_def *rep = nullptr;
                    b.cursor = nir_before_instr(instr);

                    if (alu->op == nir_op_iand && alu->def.bit_size == 32) {
                        nir_def *s0 = alu_src_scalar(alu, 0);
                        nir_def *s1 = alu_src_scalar(alu, 1);
                        if (s0 && s1) {
                            uint32_t c0 = 0, c1 = 0;
                            const bool k0 = get_const_u32(s0, c0);
                            const bool k1 = get_const_u32(s1, c1);
                            nir_def *x = k1 ? s0 : (k0 ? s1 : nullptr);
                            const uint32_t mask = k1 ? c1 : (k0 ? c0 : 0u);
                            if (x && mask == 0x0000ffffu) {
                                if (known_upper16_zero(known_upper16_zero, x, 0)) {
                                    rep = x;
                                } else if (nir_def_instr(x)->type == nir_instr_type_alu) {
                                    nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(x));
                                    if (xa->op == nir_op_ior || xa->op == nir_op_ixor) {
                                        nir_def *a = alu_src_scalar(xa, 0);
                                        nir_def *bv = alu_src_scalar(xa, 1);
                                        if (a && bv) {
                                            if (known_lower16_zero(known_lower16_zero, a, 0)) {
                                                rep = known_upper16_zero(known_upper16_zero, bv, 0)
                                                          ? bv
                                                          : nir_iand_imm(&b, bv, 0x0000ffffu);
                                            } else if (known_lower16_zero(known_lower16_zero, bv, 0)) {
                                                rep = known_upper16_zero(known_upper16_zero, a, 0)
                                                          ? a
                                                          : nir_iand_imm(&b, a, 0x0000ffffu);
                                            }
                                        }
                                    }
                                }
                            } else if (x && mask == 0xffff0000u) {
                                if (known_lower16_zero(known_lower16_zero, x, 0)) {
                                    rep = x;
                                } else if (nir_def_instr(x)->type == nir_instr_type_alu) {
                                    nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(x));
                                    if (xa->op == nir_op_ior || xa->op == nir_op_ixor) {
                                        nir_def *a = alu_src_scalar(xa, 0);
                                        nir_def *bv = alu_src_scalar(xa, 1);
                                        if (a && bv) {
                                            if (known_upper16_zero(known_upper16_zero, a, 0)) {
                                                rep = known_lower16_zero(known_lower16_zero, bv, 0)
                                                          ? bv
                                                          : nir_iand_imm(&b, bv, 0xffff0000u);
                                            } else if (known_upper16_zero(known_upper16_zero, bv, 0)) {
                                                rep = known_lower16_zero(known_lower16_zero, a, 0)
                                                          ? a
                                                          : nir_iand_imm(&b, a, 0xffff0000u);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if (alu->op == nir_op_u2u16 && alu->def.bit_size == 16) {
                        nir_def *s0 = alu_src_scalar(alu, 0);
                        if (s0 && s0->bit_size == 32 && nir_def_instr(s0)->type == nir_instr_type_alu) {
                            nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(s0));
                            if (xa->op == nir_op_u2u32) {
                                nir_def *y = alu_src_scalar(xa, 0);
                                if (y && y->bit_size == 16) rep = y;
                            } else if (xa->op == nir_op_iand) {
                                nir_def *a = alu_src_scalar(xa, 0);
                                nir_def *bv = alu_src_scalar(xa, 1);
                                uint32_t c0 = 0, c1 = 0;
                                if (a && bv && get_const_u32(bv, c1) && (c1 & 0xffffu) == 0xffffu) {
                                    rep = nir_u2u16(&b, a);
                                } else if (a && bv && get_const_u32(a, c0) && (c0 & 0xffffu) == 0xffffu) {
                                    rep = nir_u2u16(&b, bv);
                                }
                            } else if (xa->op == nir_op_ior || xa->op == nir_op_ixor) {
                                nir_def *a = alu_src_scalar(xa, 0);
                                nir_def *bv = alu_src_scalar(xa, 1);
                                if (a && bv) {
                                    if (known_lower16_zero(known_lower16_zero, a, 0)) {
                                        rep = nir_u2u16(&b, bv);
                                    } else if (known_lower16_zero(known_lower16_zero, bv, 0)) {
                                        rep = nir_u2u16(&b, a);
                                    }
                                }
                            }
                        }
                    } else if (alu->op == nir_op_ushr && alu->def.bit_size == 32) {
                        nir_def *s0 = alu_src_scalar(alu, 0);
                        nir_def *s1 = alu_src_scalar(alu, 1);
                        uint32_t sh = 0;
                        if (s0 && s1 && get_const_u32(s1, sh) && (sh & 31u) == 16u &&
                            nir_def_instr(s0)->type == nir_instr_type_alu) {
                            nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(s0));
                            if (xa->op == nir_op_ishl) {
                                nir_def *y = alu_src_scalar(xa, 0);
                                nir_def *k = alu_src_scalar(xa, 1);
                                uint32_t kv = 0;
                                if (y && k && get_const_u32(k, kv) && (kv & 31u) == 16u &&
                                    known_upper16_zero(known_upper16_zero, y, 0)) {
                                    rep = y;
                                }
                            } else if (xa->op == nir_op_iand) {
                                nir_def *a = alu_src_scalar(xa, 0);
                                nir_def *bv = alu_src_scalar(xa, 1);
                                uint32_t c0 = 0, c1 = 0;
                                if (a && bv && get_const_u32(bv, c1) && (c1 & 0xffff0000u) == 0xffff0000u) {
                                    rep = nir_ushr_imm(&b, a, 16);
                                } else if (a && bv && get_const_u32(a, c0) && (c0 & 0xffff0000u) == 0xffff0000u) {
                                    rep = nir_ushr_imm(&b, bv, 16);
                                }
                            } else if (xa->op == nir_op_ior || xa->op == nir_op_ixor) {
                                nir_def *a = alu_src_scalar(xa, 0);
                                nir_def *bv = alu_src_scalar(xa, 1);
                                if (a && bv) {
                                    if (known_upper16_zero(known_upper16_zero, a, 0)) {
                                        rep = nir_ushr_imm(&b, bv, 16);
                                    } else if (known_upper16_zero(known_upper16_zero, bv, 0)) {
                                        rep = nir_ushr_imm(&b, a, 16);
                                    }
                                }
                            }
                        } else if (s0 && s1 && get_const_u32(s1, sh) && (sh & 31u) >= 1u && (sh & 31u) <= 30u &&
                                   nir_def_instr(s0)->type == nir_instr_type_alu) {
                            // ((x << k) + c) >> k == ((x << k) + (c & ~((1<<k)-1))) >> k (exact bit-for-bit:
                            // adding the low k bits of c to a multiple of 2^k can never carry into bit k).
                            const uint32_t k = sh & 31u;
                            const uint32_t low_mask = (1u << k) - 1u;
                            nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(s0));
                            if (xa->op == nir_op_iadd) {
                                nir_def *a = alu_src_scalar(xa, 0);
                                nir_def *bv = alu_src_scalar(xa, 1);
                                nir_def *shl_d = nullptr;
                                uint32_t cval = 0;
                                if (a && bv && get_const_u32(bv, cval)) shl_d = a;
                                else if (a && bv && get_const_u32(a, cval)) shl_d = bv;
                                if (shl_d && (cval & low_mask) != 0u &&
                                    nir_def_instr(shl_d)->type == nir_instr_type_alu) {
                                    nir_alu_instr *sa = nir_instr_as_alu(nir_def_instr(shl_d));
                                    uint32_t sk = 0;
                                    if (sa->op == nir_op_ishl && alu_src_scalar(sa, 1) &&
                                        get_const_u32(alu_src_scalar(sa, 1), sk) && (sk & 31u) >= k) {
                                        const uint32_t hi_c = cval & ~low_mask;
                                        nir_def *base = hi_c ? nir_iadd_imm(&b, shl_d, static_cast<int32_t>(hi_c)) : shl_d;
                                        rep = nir_ushr_imm(&b, base, k);
                                    }
                                }
                            }
                        }
                    } else if (alu->op == nir_op_iadd && alu->def.bit_size == 32) {
                        // (x << k) + c -> (x << k) | c when 0 < c < 2^k (disjoint bits, exact for all 32-bit x).
                        nir_def *a = alu_src_scalar(alu, 0);
                        nir_def *bv = alu_src_scalar(alu, 1);
                        nir_def *shl_d = nullptr;
                        uint32_t cval = 0;
                        if (a && bv && get_const_u32(bv, cval)) shl_d = a;
                        else if (a && bv && get_const_u32(a, cval)) shl_d = bv;
                        if (shl_d && cval != 0u && nir_def_instr(shl_d)->type == nir_instr_type_alu) {
                            nir_alu_instr *sa = nir_instr_as_alu(nir_def_instr(shl_d));
                            uint32_t sk = 0;
                            if (sa->op == nir_op_ishl && alu_src_scalar(sa, 1) &&
                                get_const_u32(alu_src_scalar(sa, 1), sk)) {
                                sk &= 31u;
                                if (sk >= 1u && sk <= 31u && cval < (1u << sk)) {
                                    rep = nir_ior_imm(&b, shl_d, static_cast<int32_t>(cval));
                                }
                            }
                        }
                    } else if (alu->op == nir_op_iand && alu->def.bit_size == 32) {
                        // ((x << k) + c) & m -> (c & m) when all bits of m lie below bit k.
                        nir_def *a = alu_src_scalar(alu, 0);
                        nir_def *bv = alu_src_scalar(alu, 1);
                        nir_def *expr = nullptr;
                        uint32_t mask = 0;
                        if (a && bv && get_const_u32(bv, mask)) expr = a;
                        else if (a && bv && get_const_u32(a, mask)) expr = bv;
                        if (expr && mask != 0u && nir_def_instr(expr)->type == nir_instr_type_alu) {
                            nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(expr));
                            if (xa->op == nir_op_iadd) {
                                nir_def *xa0 = alu_src_scalar(xa, 0);
                                nir_def *xa1 = alu_src_scalar(xa, 1);
                                nir_def *shl_d = nullptr;
                                uint32_t cval = 0;
                                if (xa0 && xa1 && get_const_u32(xa1, cval)) shl_d = xa0;
                                else if (xa0 && xa1 && get_const_u32(xa0, cval)) shl_d = xa1;
                                if (shl_d && nir_def_instr(shl_d)->type == nir_instr_type_alu) {
                                    nir_alu_instr *sa = nir_instr_as_alu(nir_def_instr(shl_d));
                                    uint32_t sk = 0;
                                    if (sa->op == nir_op_ishl && alu_src_scalar(sa, 1) &&
                                        get_const_u32(alu_src_scalar(sa, 1), sk)) {
                                        sk &= 31u;
                                        if (sk >= 1u && sk <= 31u && (mask & ~((1u << sk) - 1u)) == 0u) {
                                            rep = nir_imm_int(&b, static_cast<int32_t>(cval & mask));
                                        }
                                    }
                                }
                            } else if (xa->op == nir_op_ishl) {
                                uint32_t sk = 0;
                                if (alu_src_scalar(xa, 1) && get_const_u32(alu_src_scalar(xa, 1), sk)) {
                                    sk &= 31u;
                                    if (sk >= 1u && sk <= 31u && (mask & ~((1u << sk) - 1u)) == 0u) {
                                        rep = nir_imm_int(&b, 0);
                                    }
                                }
                            }
                        }
                    }

                    if (rep && rep != &alu->def) {
                        nir_def_rewrite_uses(&alu->def, rep);
                        nir_instr_remove(instr);
                        impl_progress = true;
                    }
                }
            }
            if (impl_progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
                any_progress = true;
            }
        }
        if (!any_progress) break;
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_dce(nir);
    }
}

// Promote aligned 32-bit / 16-bit load_ssbo and store_ssbo byte-offset expressions to
// element-indexed `offset_shift = 2` (or `1`) BEFORE ir3_shader_from_nir (v319).
// Matches Mesa Turnip's nir_lower_explicit_io(max_offset_shift=2) so ir3_nir_lower_io_offsets
// emits zero `shr.b 2` instructions and nir_opt_offsets folds struct field displacements
// (up to 255 dwords for `isam.v`, 127 dwords for `ldib`/`stib`) directly into hardware
// immediate offsets (e.g. WLE m6 point/spot light loops, SNL/WLE VS vertex pulls, FFT CS).
void lower_ssbo_aligned_offset_shift(nir_shader *nir) {
    if (legacy_v34_mode()) return;
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_SSBO_OFFSET_SHIFT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;

    auto alu_src_scalar = [](nir_alu_instr *alu, unsigned idx) -> nir_def * {
        nir_def *s = alu->src[idx].src.ssa;
        if (!s || s->num_components != 1) return nullptr;
        return s;
    };
    auto get_const_u32 = [](nir_def *d, uint32_t &out) -> bool {
        if (!d || d->bit_size != 32 || d->num_components != 1) return false;
        nir_src src = nir_src_for_ssa(d);
        if (!nir_src_is_const(src)) return false;
        out = static_cast<uint32_t>(nir_src_as_uint(src));
        return true;
    };
    // Sub-expression byte displacements / multipliers / alignment masks (e.g. `-4` in
    // `(i << 2) + 0xFFFF_FFFC`, `-stride*4` in `imul`, `~15u` in `iand`) are signed in
    // two's-complement mod-2^32 offset arithmetic and MUST use arithmetic right shift so
    // `-4 >> 2 == -1` instead of `+0x3FFF_FFFF` (which broke Geekbench 6 Feature Matching
    // stencil offsets). Reject ambiguous constants outside [-256 MiB, +256 MiB].
    auto is_sane_signed_const = [](uint32_t cv) -> bool {
        const int32_t sv = static_cast<int32_t>(cv);
        return sv >= -(1 << 28) && sv <= (1 << 28);
    };
    auto ashr_u32 = [](uint32_t x, unsigned s) -> int32_t {
        if (s == 0u) return static_cast<int32_t>(x);
        const int32_t sx = static_cast<int32_t>(x);
        if (sx >= 0) return static_cast<int32_t>(x >> s);
        return static_cast<int32_t>((x >> s) | (~0u << (32u - s)));
    };

    auto is_scalar_ubo_load = [](nir_def *v) -> bool {
        if (!v || v->bit_size != 32 || v->num_components != 1) return false;
        nir_instr *ins = nir_def_instr(v);
        if (!ins || ins->type != nir_instr_type_intrinsic) return false;
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
        return intr->intrinsic == nir_intrinsic_load_ubo ||
               intr->intrinsic == nir_intrinsic_load_ubo_vec4;
    };

    auto can_div_pow2 = [&](auto &&self, nir_def *v, unsigned shift, bool allow_1ubo, int depth) -> bool {
        if (shift == 0u) return true;
        if (!v || v->bit_size != 32 || v->num_components != 1 || depth > 10) return false;
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t cv = 0;
        if (get_const_u32(v, cv)) {
            if ((cv & mask) != 0u) return false;
            return (depth == 0) || is_sane_signed_const(cv);
        }
        if (allow_1ubo && is_scalar_ubo_load(v)) return true;
        nir_instr *ins = nir_def_instr(v);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        switch (alu->op) {
            case nir_op_ishl: {
                nir_def *s0 = alu_src_scalar(alu, 0);
                nir_def *s1 = alu_src_scalar(alu, 1);
                uint32_t k = 0;
                if (!s0 || !s1 || !get_const_u32(s1, k)) return false;
                k &= 31u;
                if (k == 0u || k > 20u) return false;
                if (k >= shift) return true;
                return self(self, s0, shift - k, false, depth + 1);
            }
            case nir_op_imul: {
                nir_def *s0 = alu_src_scalar(alu, 0);
                nir_def *s1 = alu_src_scalar(alu, 1);
                if (!s0 || !s1) return false;
                uint32_t c0 = 0, c1 = 0;
                if (get_const_u32(s1, c1) && is_sane_signed_const(c1)) {
                    if ((c1 & mask) == 0u) return true;
                    if (shift == 2u && (c1 & 1u) == 0u) return self(self, s0, 1u, false, depth + 1);
                }
                if (get_const_u32(s0, c0) && is_sane_signed_const(c0)) {
                    if ((c0 & mask) == 0u) return true;
                    if (shift == 2u && (c0 & 1u) == 0u) return self(self, s1, 1u, false, depth + 1);
                }
                return false;
            }
            case nir_op_iadd:
            case nir_op_isub: {
                nir_def *s0 = alu_src_scalar(alu, 0);
                nir_def *s1 = alu_src_scalar(alu, 1);
                if (!s0 || !s1) return false;
                const bool p0 = self(self, s0, shift, false, depth + 1);
                const bool p1 = self(self, s1, shift, false, depth + 1);
                if (p0 && p1) return true;
                // Because the root load/store_ssbo has align_mul >= 2^shift & align_offset == 0,
                // (a +/- b) == 0 (mod 2^shift) with one addend provably == 0 guarantees the other
                // addend (a uniform UBO dynamic offset, e.g. spvDynamicOffsets) is also == 0 (mod 2^shift).
                if (allow_1ubo) {
                    if (p0 && self(self, s1, shift, true, depth + 1)) return true;
                    if (p1 && self(self, s0, shift, true, depth + 1)) return true;
                }
                return false;
            }
            case nir_op_ior:
            case nir_op_iand: {
                nir_def *s0 = alu_src_scalar(alu, 0);
                nir_def *s1 = alu_src_scalar(alu, 1);
                return s0 && s1 && self(self, s0, shift, false, depth + 1) &&
                       self(self, s1, shift, false, depth + 1);
            }
            case nir_op_bcsel: {
                nir_def *s0 = alu_src_scalar(alu, 0);
                nir_def *s1 = alu_src_scalar(alu, 1);
                nir_def *s2 = alu_src_scalar(alu, 2);
                return s0 && s1 && s2 && self(self, s1, shift, false, depth + 1) &&
                       self(self, s2, shift, false, depth + 1);
            }
            default:
                return false;
        }
    };

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        std::unordered_map<nir_def *, nir_def *> memo[3];
        bool impl_progress = false;

        auto emit_div_pow2 = [&](auto &&self, nir_def *v, unsigned shift) -> nir_def * {
            if (shift == 0u) return v;
            auto &m = memo[shift];
            auto it = m.find(v);
            if (it != m.end()) return it->second;

            uint32_t cv = 0;
            if (get_const_u32(v, cv)) {
                b.cursor = nir_after_instr(nir_def_instr(v));
                nir_def *res = nir_imm_int(&b, ashr_u32(cv, shift));
                m.emplace(v, res);
                return res;
            }
            nir_instr *ins = nir_def_instr(v);
            if (is_scalar_ubo_load(v)) {
                b.cursor = nir_after_instr(ins);
                // Arithmetic right shift preserves both positive [0, 2 GiB) and negative
                // [-2 GiB, 0) uniform UBO byte displacements inside iadd/isub offset trees.
                nir_def *res = nir_ishr_imm(&b, v, shift);
                m.emplace(v, res);
                return res;
            }
            nir_alu_instr *alu = nir_instr_as_alu(ins);
            nir_def *res = nullptr;
            switch (alu->op) {
                case nir_op_ishl: {
                    nir_def *s0 = alu_src_scalar(alu, 0);
                    uint32_t k = 0;
                    get_const_u32(alu_src_scalar(alu, 1), k);
                    k &= 31u;
                    if (k == shift) {
                        res = s0;
                    } else if (k > shift) {
                        b.cursor = nir_after_instr(ins);
                        res = nir_ishl_imm(&b, s0, k - shift);
                    } else {
                        res = self(self, s0, shift - k);
                    }
                    break;
                }
                case nir_op_imul: {
                    nir_def *s0 = alu_src_scalar(alu, 0);
                    nir_def *s1 = alu_src_scalar(alu, 1);
                    const uint32_t mask = (1u << shift) - 1u;
                    uint32_t c0 = 0, c1 = 0;
                    if (get_const_u32(s1, c1) && is_sane_signed_const(c1) && (c1 & mask) == 0u) {
                        b.cursor = nir_after_instr(ins);
                        res = nir_imul_imm(&b, s0, ashr_u32(c1, shift));
                    } else if (get_const_u32(s0, c0) && is_sane_signed_const(c0) && (c0 & mask) == 0u) {
                        b.cursor = nir_after_instr(ins);
                        res = nir_imul_imm(&b, s1, ashr_u32(c0, shift));
                    } else if (get_const_u32(s1, c1) && is_sane_signed_const(c1) && shift == 2u && (c1 & 1u) == 0u) {
                        nir_def *d0 = self(self, s0, 1u);
                        b.cursor = nir_after_instr(ins);
                        res = nir_imul_imm(&b, d0, ashr_u32(c1, 1u));
                    } else {
                        get_const_u32(s0, c0);
                        nir_def *d1 = self(self, s1, 1u);
                        b.cursor = nir_after_instr(ins);
                        res = nir_imul_imm(&b, d1, ashr_u32(c0, 1u));
                    }
                    break;
                }
                case nir_op_iadd:
                case nir_op_isub:
                case nir_op_ior:
                case nir_op_iand: {
                    nir_def *d0 = self(self, alu_src_scalar(alu, 0), shift);
                    nir_def *d1 = self(self, alu_src_scalar(alu, 1), shift);
                    b.cursor = nir_after_instr(ins);
                    if (alu->op == nir_op_iadd) res = nir_iadd(&b, d0, d1);
                    else if (alu->op == nir_op_isub) res = nir_isub(&b, d0, d1);
                    else if (alu->op == nir_op_ior) res = nir_ior(&b, d0, d1);
                    else res = nir_iand(&b, d0, d1);
                    break;
                }
                case nir_op_bcsel: {
                    nir_def *c = alu_src_scalar(alu, 0);
                    nir_def *d1 = self(self, alu_src_scalar(alu, 1), shift);
                    nir_def *d2 = self(self, alu_src_scalar(alu, 2), shift);
                    b.cursor = nir_after_instr(ins);
                    res = nir_bcsel(&b, c, d1, d2);
                    break;
                }
                default:
                    res = v;
                    break;
            }
            m.emplace(v, res);
            return res;
        };

        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                const bool is_load = (intr->intrinsic == nir_intrinsic_load_ssbo);
                const bool is_store = (intr->intrinsic == nir_intrinsic_store_ssbo);
                if (!is_load && !is_store) continue;
                if (nir_intrinsic_offset_shift(intr) != 0u) continue;
                const unsigned nc = intr->num_components;
                if (nc < 1u || nc > 4u) continue;
                if (is_store && nir_intrinsic_write_mask(intr) != ((1u << nc) - 1u)) continue;
                const unsigned bs = is_load ? intr->def.bit_size : intr->src[0].ssa->bit_size;
                if (bs != 32u && bs != 16u) continue;
                const unsigned target_shift = (bs == 32u) ? 2u : 1u;
                const uint32_t align_req = 1u << target_shift;
                if (nir_intrinsic_align_mul(intr) < align_req ||
                    (nir_intrinsic_align_offset(intr) % align_req) != 0u) {
                    continue;
                }
                const unsigned off_idx = is_load ? 1u : 2u;
                nir_def *off = intr->src[off_idx].ssa;
                nir_def *div_off = nullptr;
                uint32_t root_cv = 0u;
                if (get_const_u32(off, root_cv)) {
                    if ((root_cv & (align_req - 1u)) != 0u) continue;
                    b.cursor = nir_after_instr(nir_def_instr(off));
                    div_off = nir_imm_int(&b, static_cast<int32_t>(root_cv >> target_shift));
                } else if (is_scalar_ubo_load(off)) {
                    b.cursor = nir_after_instr(nir_def_instr(off));
                    div_off = nir_ushr_imm(&b, off, target_shift);
                } else {
                    if (!can_div_pow2(can_div_pow2, off, target_shift, true, 0)) continue;
                    div_off = emit_div_pow2(emit_div_pow2, off, target_shift);
                }
                nir_src_rewrite(&intr->src[off_idx], div_off);
                nir_intrinsic_set_offset_shift(intr, target_shift);
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }
    if (any_progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
}

// A read-only buffer load may be reordered when nothing in the shader writes memory
// (a write through another binding could alias it). Optional opt-in NM_AIR_RO_SSBO_ISAM=1
// allows per-slot promotion of explicitly ACCESS_NON_WRITEABLE loads on unwritten slots
// when there are no device barriers or unknown/global writes (default OFF for alias soundness).
void promote_readonly_ssbo_can_reorder(nir_shader *nir) {
    static const bool s_optin_per_slot = []() {
        const char *e = std::getenv("NM_AIR_RO_SSBO_ISAM");
        return e && e[0] == '1';
    }();
    bool has_any_write = false;
    bool has_device_barrier = false;
    bool has_unknown_write = false;
    uint64_t written_ssbo_slots = 0ULL;

    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                    case nir_intrinsic_store_ssbo: {
                        has_any_write = true;
                        uint32_t slot = 0u;
                        if (extract_const_ssbo_slot(intr->src[1], slot)) {
                            written_ssbo_slots |= (1ULL << slot);
                        } else {
                            has_unknown_write = true;
                        }
                        break;
                    }
                    case nir_intrinsic_ssbo_atomic:
                    case nir_intrinsic_ssbo_atomic_swap: {
                        has_any_write = true;
                        uint32_t slot = 0u;
                        if (extract_const_ssbo_slot(intr->src[0], slot)) {
                            written_ssbo_slots |= (1ULL << slot);
                        } else {
                            has_unknown_write = true;
                        }
                        break;
                    }
                    case nir_intrinsic_store_global: {
                        has_any_write = true;
                        uint32_t va_slot = 0u;
                        if (try_extract_va_table_slot(intr->src[1].ssa, va_slot)) {
                            written_ssbo_slots |= (1ULL << va_slot);
                        } else {
                            has_unknown_write = true;
                        }
                        break;
                    }
                    case nir_intrinsic_store_global_ir3:
                    case nir_intrinsic_global_atomic:
                    case nir_intrinsic_global_atomic_swap:
                        has_any_write = true;
                        has_unknown_write = true;
                        break;
                    case nir_intrinsic_image_store:
                    case nir_intrinsic_image_atomic:
                    case nir_intrinsic_image_atomic_swap:
                    case nir_intrinsic_bindless_image_store:
                    case nir_intrinsic_bindless_image_atomic:
                    case nir_intrinsic_bindless_image_atomic_swap:
                        has_any_write = true;
                        break;
                    case nir_intrinsic_barrier: {
                        const uint32_t modes = static_cast<uint32_t>(nir_intrinsic_memory_modes(intr));
                        if (modes & (nir_var_mem_ssbo | nir_var_mem_global)) {
                            has_device_barrier = true;
                        }
                        break;
                    }
                    default:
                        break;
                }
            }
        }
    }
    if (has_any_write && (!s_optin_per_slot || has_device_barrier || has_unknown_write)) {
        return;
    }
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_ssbo) continue;
                const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                // Respect explicit LSU-routed SSBO loads (ssbo_mode=3 for TP-saturated Fragment shaders
                // tagged ACCESS_COHERENT without ACCESS_CAN_REORDER so Mesa ir3 emits hardware-bounds-checked
                // LSU `ldib.b.untyped.1d.*` instead of TP `isam.v`).
                if (acc & ACCESS_COHERENT) continue;
                if (has_any_write) {
                    if (!(acc & ACCESS_NON_WRITEABLE)) continue;
                    uint32_t slot = 0u;
                    if (!extract_const_ssbo_slot(intr->src[0], slot) ||
                        (written_ssbo_slots & (1ULL << slot)) != 0ULL) {
                        continue;
                    }
                }
                if (!(acc & ACCESS_CAN_REORDER) || !(acc & ACCESS_NON_WRITEABLE)) {
                    nir_intrinsic_set_access(
                        intr,
                        static_cast<enum gl_access_qualifier>(acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
                }
            }
        }
    }
}

bool count_ssa_def_cb(nir_def *def, void *state) {
    (void)def;
    (*static_cast<uint64_t *>(state))++;
    return true;
}

bool exceeds_ir3_spill_matrix_budget(const nir_shader *nir,
                                     uint64_t limit,
                                     const char *phase,
                                     std::string &detail) {
    nir_foreach_function_impl(impl, nir) {
        uint64_t nblocks = 0u;
        uint64_t ndefs = 0u;
        nir_foreach_block(block, impl) {
            ++nblocks;
            nir_foreach_instr(instr, block) {
                nir_foreach_def(instr, count_ssa_def_cb, &ndefs);
            }
        }
        if (ir3_spill_matrix_exceeds_budget(nblocks, ndefs, limit)) {
            detail = std::string("IR3 spill-matrix complexity budget exceeded (") + phase +
                     ", blocks=" + std::to_string(nblocks) +
                     ", defs=" + std::to_string(ndefs) +
                     ", limit=" + std::to_string(limit) + ")";
            return true;
        }
    }
    return false;
}

// Greatest-fixed-point pass that collapses closed SSA cycles of `phi`, `csel`, `mov`, `vec`,
// and `pack`/`unpack` instructions whose only external inputs are `nir_undef`.
// Mesa's `nir_opt_remove_phis` only inspects one phi at a time and `nir_opt_undef` refuses to
// replace `nir_undef` when any user is a `phi`. In shaders with structured-CFG state machines
// (e.g., VideoToolbox's `VTMTSComputeFunction` 3-plane `v0a8` path), mutually-recursive loop
// phis seeded solely by `nir_undef` survive all the way into `ir3` as uninitialized hardware
// registers reading stale Adreno SP register-file state from prior dispatches.
// Collapsing provably pure-undef cycles to `nir_undef` lets `nir_opt_undef` + `nir_opt_algebraic`
// fold dead FP comparisons (matching LLVM's `InstSimplify` / `SCCP`) and eliminates the dead CF.
bool is_undef_forwarding_alu(nir_op op) {
    if (nir_op_is_selection(op) || nir_op_is_vec_or_mov(op)) return true;
    switch (op) {
        case nir_op_pack_32_2x16:
        case nir_op_pack_32_2x16_split:
        case nir_op_pack_32_4x8:
        case nir_op_pack_32_4x8_split:
        case nir_op_pack_64_2x32:
        case nir_op_pack_64_2x32_split:
        case nir_op_pack_64_4x16:
        case nir_op_unpack_32_2x16:
        case nir_op_unpack_32_2x16_split_x:
        case nir_op_unpack_32_2x16_split_y:
        case nir_op_unpack_32_4x8:
        case nir_op_unpack_64_2x32:
        case nir_op_unpack_64_2x32_split_x:
        case nir_op_unpack_64_2x32_split_y:
        case nir_op_unpack_64_4x16:
            return true;
        default:
            return false;
    }
}

bool opt_undef_phi_cycles(nir_shader *nir) {
    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        nir_index_ssa_defs(impl);
        const uint32_t num_defs = impl->ssa_alloc;
        if (num_defs == 0u) continue;

        std::vector<uint8_t> is_undef(num_defs, 0u);
        std::vector<nir_instr *> candidates;
        candidates.reserve(64u);

        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type == nir_instr_type_undef) {
                    nir_undef_instr *u = nir_instr_as_undef(instr);
                    if (u->def.index < num_defs) is_undef[u->def.index] = 1u;
                } else if (instr->type == nir_instr_type_phi) {
                    nir_phi_instr *phi = nir_instr_as_phi(instr);
                    if (phi->def.index < num_defs && !exec_list_is_empty(&phi->srcs)) {
                        is_undef[phi->def.index] = 1u;
                        candidates.push_back(instr);
                    }
                } else if (instr->type == nir_instr_type_alu) {
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.index < num_defs && is_undef_forwarding_alu(alu->op)) {
                        is_undef[alu->def.index] = 1u;
                        candidates.push_back(instr);
                    }
                }
            }
        }

        if (candidates.empty()) continue;

        bool changed = true;
        while (changed) {
            changed = false;
            for (nir_instr *instr : candidates) {
                if (instr->type == nir_instr_type_phi) {
                    nir_phi_instr *phi = nir_instr_as_phi(instr);
                    if (!is_undef[phi->def.index]) continue;
                    nir_foreach_phi_src (src, phi) {
                        if (!src->src.ssa || src->src.ssa->index >= num_defs ||
                            !is_undef[src->src.ssa->index]) {
                            is_undef[phi->def.index] = 0u;
                            changed = true;
                            break;
                        }
                    }
                } else {
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (!is_undef[alu->def.index]) continue;
                    const unsigned n = nir_op_infos[alu->op].num_inputs;
                    const unsigned start = nir_op_is_selection(alu->op) ? 1u : 0u;
                    for (unsigned i = start; i < n; ++i) {
                        nir_def *s = alu->src[i].src.ssa;
                        if (!s || s->index >= num_defs || !is_undef[s->index]) {
                            is_undef[alu->def.index] = 0u;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }

        bool impl_progress = false;
        nir_builder b = nir_builder_at(nir_before_impl(impl));
        for (nir_instr *instr : candidates) {
            nir_def *def = (instr->type == nir_instr_type_phi)
                               ? &nir_instr_as_phi(instr)->def
                               : &nir_instr_as_alu(instr)->def;
            if (!is_undef[def->index]) continue;
            b.cursor = nir_before_impl(impl);
            nir_def *u = nir_undef(&b, def->num_components, def->bit_size);
            nir_def_rewrite_uses(def, u);
            nir_instr_remove(instr);
            impl_progress = true;
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }
    return any_progress;
}

// v327: Canonicalize Apple LLVM's 2-iteration constant-toggle phi loops so Mesa
// nir_loop_analyze / nir_opt_loop_unroll can prove exact_trip_count = 1 (2 iterations)
// and unroll them (plus enclosing 4/8-iter FFT loops) BEFORE nir_lower_indirect_derefs_to_if_else_trees.
//
// Pattern emitted by Apple AIR LLVM for 2-iteration loops (e.g. SNL/WLE ButterflySLM_FFT_CS):
//   header(pre_blk, latch_blk):
//     p_ctrl = phi(C0, C1)        // both load_const, C0 != C1 (e.g. 1/0 or true/false)
//     q_idx  = phi(K0, K1)        // companion toggle phis (e.g. 0/8 or 0/1)
//     ... body ...
//     if (!p_ctrl) { break; }     // continues on iter 0 (C0), breaks unconditionally on iter 1 (C1)
//
// Because p_ctrl is not an ALU induction variable, Mesa nir_loop_analyze.c:1134 sets
// trip_count_known = false, stranding ~16-element local array accesses as 16-way cmps+sel trees
// (~5,200-6,000 insns, thrashing the 16 KiB SP I-Cache). Replacing header toggle phis with
// `iv = phi(0, iv + 1)`, `is_iter0 = (iv == 0)`, `ine_zero = (iv != 0)` and rewriting the proven
// 2-iter terminator to `iv != 0` / `iv == 0` is 100% bit-exact (iv only ever takes values 0 and 1).
bool canonicalize_toggle_phi_loops(nir_shader *nir) {
    struct TogglePhiInfo {
        nir_phi_instr *phi = nullptr;
        nir_const_value c0{};
        nir_const_value c1{};
        unsigned bit_size = 0u;
    };

    auto eval_toggle_cond = [](auto &self,
                               nir_def *def,
                               const std::unordered_map<nir_def *, const TogglePhiInfo *> &tmap,
                               bool &out_v0,
                               bool &out_v1,
                               int depth) -> bool {
        if (!def || def->num_components != 1u || depth > 4) return false;
        auto it = tmap.find(def);
        if (it != tmap.end()) {
            if (it->second->bit_size != 1u) return false;
            out_v0 = it->second->c0.b;
            out_v1 = it->second->c1.b;
            return true;
        }
        nir_instr *ins = nir_def_instr(def);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op == nir_op_inot) {
            if (alu->src[0].swizzle[0] != 0u) return false;
            if (!self(self, alu->src[0].src.ssa, tmap, out_v0, out_v1, depth + 1)) return false;
            out_v0 = !out_v0;
            out_v1 = !out_v1;
            return true;
        }
        if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
            if (alu->src[0].swizzle[0] != 0u || alu->src[1].swizzle[0] != 0u) return false;
            nir_def *s0 = alu->src[0].src.ssa;
            nir_def *s1 = alu->src[1].src.ssa;
            const TogglePhiInfo *tp = nullptr;
            nir_def *other = nullptr;
            auto it0 = tmap.find(s0);
            auto it1 = tmap.find(s1);
            if (it0 != tmap.end() && it1 == tmap.end()) {
                tp = it0->second;
                other = s1;
            } else if (it1 != tmap.end() && it0 == tmap.end()) {
                tp = it1->second;
                other = s0;
            } else {
                return false;
            }
            nir_instr *oi = other ? nir_def_instr(other) : nullptr;
            if (!other || other->num_components != 1u || other->bit_size != tp->bit_size ||
                !oi || oi->type != nir_instr_type_load_const) {
                return false;
            }
            nir_load_const_instr *lc = nir_instr_as_load_const(oi);
            const uint64_t kv = nir_const_value_as_uint(lc->value[0], tp->bit_size);
            const uint64_t u0 = nir_const_value_as_uint(tp->c0, tp->bit_size);
            const uint64_t u1 = nir_const_value_as_uint(tp->c1, tp->bit_size);
            const bool eq0 = (u0 == kv);
            const bool eq1 = (u1 == kv);
            out_v0 = (alu->op == nir_op_ieq) ? eq0 : !eq0;
            out_v1 = (alu->op == nir_op_ieq) ? eq1 : !eq1;
            return true;
        }
        return false;
    };

    static const bool sLogTogglePhi = []() {
        const char *e = std::getenv("NM_AIR_LOG_TOGGLE_PHI");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        bool impl_progress = false;
        nir_builder b = nir_builder_create(impl);

        auto process_loop = [&](nir_loop *loop) {
            if (nir_loop_has_continue_construct(loop)) return;
            nir_cf_node *prev_node = nir_cf_node_prev(&loop->cf_node);
            if (!prev_node || prev_node->type != nir_cf_node_block) return;
            nir_block *pre_blk = nir_cf_node_as_block(prev_node);
            nir_block *header = nir_loop_first_block(loop);
            if (!header || nir_block_num_preds(header) != 2u) return;

            bool saw_pre = false;
            nir_block *latch_blk = nullptr;
            nir_foreach_pred (pred, header) {
                if (pred == pre_blk) {
                    saw_pre = true;
                } else {
                    latch_blk = pred;
                }
            }
            if (!saw_pre || !latch_blk || latch_blk == pre_blk) return;

            std::vector<TogglePhiInfo> toggles;
            nir_foreach_phi (phi, header) {
                if (phi->def.num_components != 1u) continue;
                const unsigned bs = phi->def.bit_size;
                if (bs != 1u && bs != 8u && bs != 16u && bs != 32u && bs != 64u) continue;
                nir_def *d_pre = nullptr;
                nir_def *d_latch = nullptr;
                unsigned src_cnt = 0u;
                nir_foreach_phi_src (psrc, phi) {
                    ++src_cnt;
                    if (psrc->pred == pre_blk) d_pre = psrc->src.ssa;
                    else if (psrc->pred == latch_blk) d_latch = psrc->src.ssa;
                }
                if (src_cnt != 2u || !d_pre || !d_latch) continue;
                nir_instr *i_pre = nir_def_instr(d_pre);
                nir_instr *i_latch = nir_def_instr(d_latch);
                if (!i_pre || i_pre->type != nir_instr_type_load_const ||
                    !i_latch || i_latch->type != nir_instr_type_load_const) {
                    continue;
                }
                nir_load_const_instr *lc0 = nir_instr_as_load_const(i_pre);
                nir_load_const_instr *lc1 = nir_instr_as_load_const(i_latch);
                if (lc0->def.num_components != 1u || lc1->def.num_components != 1u) continue;
                const uint64_t u0 = nir_const_value_as_uint(lc0->value[0], bs);
                const uint64_t u1 = nir_const_value_as_uint(lc1->value[0], bs);
                if (u0 == u1) continue;
                TogglePhiInfo info{};
                info.phi = phi;
                info.c0 = lc0->value[0];
                info.c1 = lc1->value[0];
                info.bit_size = bs;
                toggles.push_back(info);
            }
            if (toggles.empty()) return;

            std::unordered_map<nir_def *, const TogglePhiInfo *> tmap;
            tmap.reserve(toggles.size() * 2u);
            for (const auto &t : toggles) {
                tmap[&t.phi->def] = &t;
            }

            // Find an unconditional-in-body break terminator proven to continue on iter 0 and break on iter 1.
            nir_if *proven_term = nullptr;
            bool proven_break_on_true = false;
            foreach_list_typed (nir_cf_node, cf, node, &loop->body) {
                if (cf->type != nir_cf_node_if) continue;
                nir_if *nif = nir_cf_node_as_if(cf);
                nir_block *tf = nir_if_first_then_block(nif);
                nir_block *ef = nir_if_first_else_block(nif);
                const bool then_breaks =
                    nir_cf_node_is_last(&tf->cf_node) && nir_block_ends_in_break(tf);
                const bool else_breaks =
                    nir_cf_node_is_last(&ef->cf_node) && nir_block_ends_in_break(ef);
                if (then_breaks == else_breaks) continue;
                bool v0 = false, v1 = false;
                if (!eval_toggle_cond(eval_toggle_cond, nif->condition.ssa, tmap, v0, v1, 0)) {
                    continue;
                }
                const bool break_on_true = then_breaks;
                const bool breaks_iter0 = break_on_true ? v0 : !v0;
                const bool breaks_iter1 = break_on_true ? v1 : !v1;
                if (!breaks_iter0 && breaks_iter1) {
                    proven_term = nif;
                    proven_break_on_true = break_on_true;
                    break;
                }
            }
            if (!proven_term) return;

            // Insert iv = phi(0 from pre_blk, iv + 1 from latch_blk) and replace all toggle phis.
            // Add both phi sources BEFORE nir_builder_instr_insert so Mesa add_defs_uses() links
            // every phi_src->src.use_link into zero->uses and iv_next->uses!
            b.cursor = nir_before_block(nir_start_block(impl));
            nir_def *zero = nir_imm_int(&b, 0);

            nir_phi_instr *iv = nir_phi_instr_create(nir);
            nir_def_init(&iv->instr, &iv->def, 1, 32);

            b.cursor = nir_after_block_before_jump(latch_blk);
            nir_def *iv_next = nir_iadd_imm(&b, &iv->def, 1);

            nir_phi_instr_add_src(iv, pre_blk, zero);
            nir_phi_instr_add_src(iv, latch_blk, iv_next);

            b.cursor = nir_before_block(header);
            nir_builder_instr_insert(&b, &iv->instr);

            b.cursor = nir_after_phis(header);
            nir_def *is_iter0 = nir_ieq_imm(&b, &iv->def, 0);
            nir_def *ine_zero = nir_ine_imm(&b, &iv->def, 0);

            nir_src_rewrite(&proven_term->condition, proven_break_on_true ? ine_zero : is_iter0);

            for (const auto &t : toggles) {
                nir_def *repl = nullptr;
                if (t.bit_size == 1u) {
                    repl = (t.c0.b && !t.c1.b) ? is_iter0 : ine_zero;
                } else {
                    nir_def *k0 = nir_build_imm(&b, 1, t.bit_size, &t.c0);
                    nir_def *k1 = nir_build_imm(&b, 1, t.bit_size, &t.c1);
                    repl = nir_bcsel(&b, is_iter0, k0, k1);
                }
                nir_def_rewrite_uses(&t.phi->def, repl);
                nir_instr_remove(&t.phi->instr);
            }
            impl_progress = true;
            if (sLogTogglePhi) {
                std::fprintf(stderr, "[NM-AIR] TOGGLE-PHI canonicalized %zu phis in fn=%s\n",
                             toggles.size(), nir->info.name ? nir->info.name : "?");
            }
        };

        auto walk_cf = [&](auto &self, struct exec_list *list) -> void {
            foreach_list_typed (nir_cf_node, cf, node, list) {
                if (cf->type == nir_cf_node_if) {
                    nir_if *nif = nir_cf_node_as_if(cf);
                    self(self, &nif->then_list);
                    self(self, &nif->else_list);
                } else if (cf->type == nir_cf_node_loop) {
                    nir_loop *loop = nir_cf_node_as_loop(cf);
                    self(self, &loop->body);
                    process_loop(loop);
                }
            }
        };
        walk_cf(walk_cf, &impl->body);
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }
    return any_progress;
}

// Rewrite provably-disjoint 32-bit `ior(x, const k)` into `iadd(x, const k)` so
// nir_opt_algebraic distributes byte-shift scales (`(row + (ly<<2 | c)) << 1`)
// and exposes contiguous offsets to Mesa nir_opt_load_store_vectorize / lower_ssbo_aligned_offset_shift.
uint32_t known_zero_bits_32(nir_def *d, int depth = 0) {
    if (!d || d->bit_size != 32u || d->num_components != 1u || depth > 8) return 0u;
    nir_instr *ins = nir_def_instr(d);
    if (!ins) return 0u;
    if (ins->type == nir_instr_type_load_const) {
        const nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        return ~lc->value[0].u32;
    }
    if (ins->type != nir_instr_type_alu) return 0u;
    const nir_alu_instr *alu = nir_instr_as_alu(ins);
    switch (alu->op) {
        case nir_op_mov:
            return known_zero_bits_32(alu->src[0].src.ssa, depth + 1);
        case nir_op_ishl: {
            if (!nir_src_is_const(alu->src[1].src)) return 0u;
            const uint32_t sh = nir_src_as_uint(alu->src[1].src) & 31u;
            if (sh == 0u) return known_zero_bits_32(alu->src[0].src.ssa, depth + 1);
            const uint32_t low = (sh >= 32u) ? 0xFFFFFFFFu : ((1u << sh) - 1u);
            return low | (known_zero_bits_32(alu->src[0].src.ssa, depth + 1) << sh);
        }
        case nir_op_ushr: {
            if (!nir_src_is_const(alu->src[1].src)) return 0u;
            const uint32_t sh = nir_src_as_uint(alu->src[1].src) & 31u;
            const uint32_t high = (sh == 0u) ? 0u : (~0u << (32u - sh));
            return high | (known_zero_bits_32(alu->src[0].src.ssa, depth + 1) >> sh);
        }
        case nir_op_iand:
            return known_zero_bits_32(alu->src[0].src.ssa, depth + 1) |
                   known_zero_bits_32(alu->src[1].src.ssa, depth + 1);
        case nir_op_ior:
            return known_zero_bits_32(alu->src[0].src.ssa, depth + 1) &
                   known_zero_bits_32(alu->src[1].src.ssa, depth + 1);
        case nir_op_imul: {
            uint32_t zc = 0u;
            uint32_t other_z = 0u;
            for (int s = 0; s < 2; ++s) {
                if (nir_src_is_const(alu->src[s].src)) {
                    const uint32_t c = nir_src_as_uint(alu->src[s].src);
                    if (c == 0u) return 0xFFFFFFFFu;
                    zc = static_cast<uint32_t>(__builtin_ctz(c));
                    other_z = known_zero_bits_32(alu->src[1 - s].src.ssa, depth + 1);
                    break;
                }
            }
            const uint32_t z0 = known_zero_bits_32(alu->src[0].src.ssa, depth + 1);
            const uint32_t z1 = known_zero_bits_32(alu->src[1].src.ssa, depth + 1);
            const uint32_t tz0 = (~z0 == 0u) ? 32u : static_cast<uint32_t>(__builtin_ctz(~z0));
            const uint32_t tz1 = (~z1 == 0u) ? 32u : static_cast<uint32_t>(__builtin_ctz(~z1));
            const uint32_t tot = std::min(32u, std::max(zc + ((~other_z == 0u) ? 32u : static_cast<uint32_t>(__builtin_ctz(~other_z))), tz0 + tz1));
            return (tot >= 32u) ? 0xFFFFFFFFu : ((tot > 0u) ? ((1u << tot) - 1u) : 0u);
        }
        case nir_op_iadd: {
            const uint32_t z0 = known_zero_bits_32(alu->src[0].src.ssa, depth + 1);
            const uint32_t z1 = known_zero_bits_32(alu->src[1].src.ssa, depth + 1);
            const uint32_t tz0 = (~z0 == 0u) ? 32u : static_cast<uint32_t>(__builtin_ctz(~z0));
            const uint32_t tz1 = (~z1 == 0u) ? 32u : static_cast<uint32_t>(__builtin_ctz(~z1));
            const uint32_t tot = std::min(tz0, tz1);
            return (tot >= 32u) ? 0xFFFFFFFFu : ((tot > 0u) ? ((1u << tot) - 1u) : 0u);
        }
        default:
            return 0u;
    }
}

void rewrite_disjoint_ior_to_iadd(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_IOR_TO_IADD");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable || !nir) return;

    bool progress = false;
    nir_foreach_function_impl (impl, nir) {
        bool impl_prog = false;
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_ior || alu->def.bit_size != 32u || alu->def.num_components != 1u) {
                    continue;
                }
                int c_idx = -1;
                uint32_t k = 0u;
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src)) {
                        const uint32_t v = nir_src_as_uint(alu->src[s].src);
                        if (v != 0u) {
                            c_idx = s;
                            k = v;
                            break;
                        }
                    }
                }
                if (c_idx < 0) continue;
                nir_def *dyn = alu->src[1 - c_idx].src.ssa;
                if ((known_zero_bits_32(dyn) & k) != k) continue;
                nir_builder b = nir_builder_at(nir_before_instr(instr));
                nir_def *rep = nir_iadd_imm(&b, dyn, static_cast<int64_t>(static_cast<int32_t>(k)));
                nir_def_rewrite_uses(&alu->def, rep);
                nir_instr_remove(instr);
                impl_prog = true;
            }
        }
        if (impl_prog) {
            nir_progress(true, impl, nir_metadata_control_flow);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
}

void apply_and_reflect_ubo_div_specs(nir_shader *nir,
                                     const LoweringOptions &opts,
                                     NmAirReflection &refl) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_UBO_DIV_SPEC");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable || !nir) return;

    static constexpr unsigned kRoReorderMask = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
    auto is_spec_eligible_load = [](const nir_intrinsic_instr *intr) -> bool {
        if (intr->intrinsic == nir_intrinsic_load_ubo) return true;
        if (intr->intrinsic == nir_intrinsic_load_ssbo) {
            return (static_cast<unsigned>(nir_intrinsic_access(intr)) & kRoReorderMask) == kRoReorderMask;
        }
        return false;
    };

    auto find_spec_val = [&](uint32_t slot, uint32_t byte_off, uint32_t &out_val) -> bool {
        for (const auto &sp : opts.ubo_specs) {
            if (sp.slot == slot && sp.byte_offset == byte_off) {
                out_val = sp.value;
                return true;
            }
        }
        return false;
    };

    if (!opts.ubo_specs.empty()) {
        bool progress = false;
        nir_foreach_function_impl (impl, nir) {
            bool impl_prog = false;
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    if (!is_spec_eligible_load(intr)) continue;
                    if (intr->def.bit_size != 32u || intr->def.num_components > 4u) continue;
                    uint32_t slot = 0u;
                    if (!extract_const_ssbo_slot(intr->src[0], slot) || slot >= 31u) continue;
                    if (!nir_src_is_const(intr->src[1])) continue;
                    const uint64_t base_off = nir_src_as_uint(intr->src[1]);
                    if (base_off > 4096ULL) continue;
                    const uint32_t nc = intr->def.num_components;
                    bool any_hit = false;
                    uint32_t vals[4]{};
                    bool hit[4]{};
                    for (uint32_t c = 0; c < nc; ++c) {
                        if (find_spec_val(slot, static_cast<uint32_t>(base_off + c * 4ULL), vals[c])) {
                            hit[c] = true;
                            any_hit = true;
                        }
                    }
                    if (!any_hit) continue;
                    nir_builder b = nir_builder_at(nir_before_instr(instr));
                    if (nc == 1u) {
                        nir_def *imm = nir_imm_int(&b, static_cast<int>(vals[0]));
                        nir_def_rewrite_uses(&intr->def, imm);
                        nir_instr_remove(instr);
                    } else {
                        b.cursor = nir_after_instr(instr);
                        nir_def *lanes[4];
                        bool all_hit = true;
                        for (uint32_t c = 0; c < nc; ++c) {
                            if (hit[c]) {
                                lanes[c] = nir_imm_int(&b, static_cast<int>(vals[c]));
                            } else {
                                lanes[c] = nir_channel(&b, &intr->def, c);
                                all_hit = false;
                            }
                        }
                        nir_def *rep = nir_vec(&b, lanes, nc);
                        nir_def_rewrite_uses_after(&intr->def, rep);
                        if (all_hit) nir_instr_remove(instr);
                    }
                    impl_prog = true;
                }
            }
            if (impl_prog) {
                nir_progress(true, impl, nir_metadata_control_flow);
                progress = true;
            }
        }
        if (progress) {
            for (int iter = 0; iter < 3; ++iter) {
                bool p = false;
                p |= nir_opt_idiv_const(nir, 32);
                p |= nir_opt_copy_prop(nir);
                p |= nir_opt_constant_folding(nir);
                p |= nir_opt_algebraic(nir);
                p |= nir_opt_cse(nir);
                p |= nir_opt_dead_cf(nir);
                p |= nir_opt_dce(nir);
                if (!p) break;
            }
        }
        return;
    }

    if (nir->info.stage != MESA_SHADER_COMPUTE) return;

    struct SlotOff {
        uint32_t slot;
        uint32_t off;
        bool operator<(const SlotOff &o) const {
            return (slot != o.slot) ? (slot < o.slot) : (off < o.off);
        }
        bool operator==(const SlotOff &o) const { return slot == o.slot && off == o.off; }
    };
    std::vector<SlotOff> found;
    auto collect_ubo_srcs = [&](nir_def *root) {
        struct Node { nir_def *d; uint32_t comp; int depth; };
        std::vector<Node> q;
        std::unordered_set<const nir_def *> vis;
        q.push_back({root, 0u, 0});
        for (size_t qi = 0; qi < q.size() && qi < 64u; ++qi) {
            Node cur = q[qi];
            if (!cur.d || cur.depth > 8 || cur.d->bit_size != 32u) continue;
            if (!vis.insert(cur.d).second) continue;
            nir_instr *ins = nir_def_instr(cur.d);
            if (!ins) continue;
            if (ins->type == nir_instr_type_intrinsic) {
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                if (is_spec_eligible_load(intr)) {
                    uint32_t slot = 0u;
                    if (extract_const_ssbo_slot(intr->src[0], slot) && slot < 31u &&
                        nir_src_is_const(intr->src[1])) {
                        const uint64_t off = nir_src_as_uint(intr->src[1]) + static_cast<uint64_t>(cur.comp) * 4ULL;
                        if (off <= 4092ULL) {
                            found.push_back({slot, static_cast<uint32_t>(off)});
                        }
                    }
                }
            } else if (ins->type == nir_instr_type_alu) {
                const nir_alu_instr *alu = nir_instr_as_alu(ins);
                switch (alu->op) {
                    case nir_op_mov:
                    case nir_op_iabs:
                    case nir_op_ineg:
                    case nir_op_iadd:
                    case nir_op_isub:
                    case nir_op_imul:
                    case nir_op_ishl:
                    case nir_op_ishr:
                    case nir_op_ushr:
                    case nir_op_iand:
                    case nir_op_ior:
                    case nir_op_ixor:
                    case nir_op_u2u32:
                    case nir_op_i2i32:
                    case nir_op_imul24:
                    case nir_op_umul24:
                    case nir_op_b2i32:
                    case nir_op_vec2:
                    case nir_op_vec3:
                    case nir_op_vec4:
                    case nir_op_umin:
                    case nir_op_umax:
                    case nir_op_imin:
                    case nir_op_imax:
                    case nir_op_idiv:
                    case nir_op_udiv:
                    case nir_op_irem:
                    case nir_op_imod:
                    case nir_op_umod:
                    case nir_op_bcsel: {
                        const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                        for (unsigned s = 0; s < nsrc; ++s) {
                            const uint32_t sc = (alu->src[s].swizzle[cur.comp] < 4u)
                                ? alu->src[s].swizzle[cur.comp] : 0u;
                            q.push_back({alu->src[s].src.ssa, sc, cur.depth + 1});
                        }
                        break;
                    }
                    default:
                        break;
                }
            } else if (ins->type == nir_instr_type_phi) {
                const nir_phi_instr *phi = nir_instr_as_phi(ins);
                nir_foreach_phi_src (psrc, phi) {
                    q.push_back({psrc->src.ssa, cur.comp, cur.depth + 1});
                }
            }
        }
    };

    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                const nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_idiv && alu->op != nir_op_irem && alu->op != nir_op_imod &&
                    alu->op != nir_op_udiv && alu->op != nir_op_umod) {
                    continue;
                }
                if (alu->def.bit_size != 32u || nir_src_is_const(alu->src[1].src)) continue;
                collect_ubo_srcs(alu->src[1].src.ssa);
            }
        }
    }

    if (!found.empty()) {
        std::sort(found.begin(), found.end());
        struct SlotOffCount {
            uint32_t slot;
            uint32_t off;
            uint32_t hits;
        };
        std::vector<SlotOffCount> ranked;
        for (const auto &item : found) {
            if (!ranked.empty() && ranked.back().slot == item.slot && ranked.back().off == item.off) {
                ranked.back().hits++;
            } else {
                ranked.push_back({item.slot, item.off, 1u});
            }
        }
        if (ranked.size() > NM_AIR_MAX_UBO_DIV_SPECS) {
            std::sort(ranked.begin(), ranked.end(), [](const SlotOffCount &a, const SlotOffCount &b) {
                if (a.hits != b.hits) return a.hits > b.hits;
                return (a.slot != b.slot) ? (a.slot < b.slot) : (a.off < b.off);
            });
            ranked.resize(NM_AIR_MAX_UBO_DIV_SPECS);
            std::sort(ranked.begin(), ranked.end(), [](const SlotOffCount &a, const SlotOffCount &b) {
                return (a.slot != b.slot) ? (a.slot < b.slot) : (a.off < b.off);
            });
        }
        refl.idiv_ubo_count = static_cast<uint32_t>(ranked.size());
        for (uint32_t i = 0; i < refl.idiv_ubo_count; ++i) {
            refl.idiv_ubo_slots[i] = ranked[i].slot;
            refl.idiv_ubo_offsets[i] = ranked[i].off;
        }
    }

    if (nir->info.stage == MESA_SHADER_COMPUTE && opts.local_size_override[0] == 0u) {
        std::unordered_set<const nir_def *> wgs_defs;
        nir_foreach_function_impl (impl, nir) {
            for (int pass = 0; pass < 3; ++pass) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type == nir_instr_type_intrinsic) {
                            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                            if (intr->intrinsic == nir_intrinsic_load_workgroup_size) {
                                wgs_defs.insert(&intr->def);
                            }
                        } else if (instr->type == nir_instr_type_alu) {
                            const nir_alu_instr *alu = nir_instr_as_alu(instr);
                            if (alu->def.bit_size == 32u || alu->def.bit_size == 16u || alu->def.bit_size == 1u) {
                                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                                bool tainted = false;
                                for (unsigned s = 0; s < nsrc; ++s) {
                                    if (wgs_defs.count(alu->src[s].src.ssa)) {
                                        tainted = true;
                                        break;
                                    }
                                }
                                if (tainted && wgs_defs.size() < 256u) {
                                    wgs_defs.insert(&alu->def);
                                }
                            }
                        } else if (instr->type == nir_instr_type_phi) {
                            const nir_phi_instr *phi = nir_instr_as_phi(instr);
                            nir_foreach_phi_src (psrc, phi) {
                                if (wgs_defs.count(psrc->src.ssa) && wgs_defs.size() < 256u) {
                                    wgs_defs.insert(&phi->def);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!wgs_defs.empty()) {
                nir_foreach_block (block, impl) {
                    nir_foreach_instr (instr, block) {
                        if (instr->type != nir_instr_type_alu) continue;
                        const nir_alu_instr *alu = nir_instr_as_alu(instr);
                        if ((alu->op == nir_op_idiv || alu->op == nir_op_irem || alu->op == nir_op_imod ||
                             alu->op == nir_op_udiv || alu->op == nir_op_umod) &&
                            alu->def.bit_size == 32u && !nir_src_is_const(alu->src[1].src) &&
                            wgs_defs.count(alu->src[1].src.ssa)) {
                            refl.flags |= NM_AIR_REFL_CS_WGS_IDIV;
                        }
                    }
                }
                std::function<void(struct exec_list *)> scan_wgs_loops = [&](struct exec_list *lst) {
                    foreach_list_typed (nir_cf_node, node, node, lst) {
                        if (node->type == nir_cf_node_if) {
                            nir_if *nif = nir_cf_node_as_if(node);
                            scan_wgs_loops(&nif->then_list);
                            scan_wgs_loops(&nif->else_list);
                        } else if (node->type == nir_cf_node_loop) {
                            nir_loop *loop = nir_cf_node_as_loop(node);
                            nir_block *hdr = nir_loop_first_block(loop);
                            if (hdr) {
                                nir_foreach_phi (phi, hdr) {
                                    nir_foreach_phi_src (ps, phi) {
                                        if (wgs_defs.count(ps->src.ssa)) {
                                            refl.flags |= NM_AIR_REFL_CS_WGS_LOOP;
                                        }
                                    }
                                }
                            }
                            foreach_list_typed (nir_cf_node, lnode, node, &loop->body) {
                                if (lnode->type == nir_cf_node_if) {
                                    nir_if *lnif = nir_cf_node_as_if(lnode);
                                    if (wgs_defs.count(lnif->condition.ssa)) {
                                        refl.flags |= NM_AIR_REFL_CS_WGS_LOOP;
                                    }
                                }
                            }
                            scan_wgs_loops(&loop->body);
                        }
                    }
                };
                scan_wgs_loops(&impl->body);
            }
        }
    }
}

bool is_block_in_loop(const nir_block *blk, const nir_loop *loop) {
    for (const nir_cf_node *p = blk ? blk->cf_node.parent : nullptr; p; p = p->parent) {
        if (p == &loop->cf_node) return true;
    }
    return false;
}

bool def_strictly_dominates_block(nir_def *d, nir_block *target) {
    if (!d || !target) return false;
    nir_instr *ins = nir_def_instr(d);
    if (!ins || !ins->block) return false;
    return nir_block_dominates(ins->block, target);
}

void collect_loops_in_cf_list(struct exec_list *cf_list, std::vector<nir_loop *> &out, bool innermost_only) {
    foreach_list_typed (nir_cf_node, node, node, cf_list) {
        if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            collect_loops_in_cf_list(&nif->then_list, out, innermost_only);
            collect_loops_in_cf_list(&nif->else_list, out, innermost_only);
        } else if (node->type == nir_cf_node_loop) {
            nir_loop *lp = nir_cf_node_as_loop(node);
            const size_t before = out.size();
            collect_loops_in_cf_list(&lp->body, out, innermost_only);
            if (!innermost_only || out.size() == before) {
                out.push_back(lp);
            }
        }
    }
}

bool all_uses_inside_loop(nir_def *d, nir_loop *loop) {
    nir_foreach_use_including_if (src, d) {
        if (nir_src_is_if(src)) {
            nir_if *nif = nir_src_use_if(src);
            bool in = false;
            for (const nir_cf_node *p = nif->cf_node.parent; p; p = p->parent) {
                if (p == &loop->cf_node) { in = true; break; }
            }
            if (!in) return false;
        } else {
            nir_instr *u = nir_src_use_instr(src);
            if (!u || !is_block_in_loop(u->block, loop)) return false;
        }
    }
    return true;
}

bool def_feeds_load_ubo(nir_def *d, int depth = 0) {
    if (!d || depth > 6) return false;
    nir_foreach_use (u, d) {
        nir_instr *uins = nir_src_use_instr(u);
        if (!uins) continue;
        if (uins->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_op op = nir_instr_as_intrinsic(uins)->intrinsic;
            if (op == nir_intrinsic_load_ubo || op == nir_intrinsic_load_ubo_vec4) {
                return true;
            }
        } else if (uins->type == nir_instr_type_alu) {
            nir_alu_instr *ualu = nir_instr_as_alu(uins);
            switch (ualu->op) {
                case nir_op_mov:
                case nir_op_iadd:
                case nir_op_isub:
                case nir_op_ishl:
                case nir_op_ior:
                case nir_op_u2u32:
                case nir_op_i2i32:
                    if (def_feeds_load_ubo(&ualu->def, depth + 1)) return true;
                    break;
                default:
                    break;
            }
        }
    }
    return false;
}

bool opt_loop_strength_reduction(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_OPT_LSR");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable || !nir) return false;

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        for (int pass = 0; pass < 2; ++pass) {
            nir_metadata_require(impl, nir_metadata_dominance);
            std::vector<nir_loop *> loops;
            collect_loops_in_cf_list(&impl->body, loops, false);
            bool pass_progress = false;

            for (nir_loop *loop : loops) {
                nir_cf_node *prev_cf = nir_cf_node_prev(&loop->cf_node);
                if (!prev_cf || prev_cf->type != nir_cf_node_block) continue;
                nir_block *pre_blk = nir_cf_node_as_block(prev_cf);
                nir_block *header = nir_loop_first_block(loop);
                if (!header) continue;

                struct CandMul {
                    nir_phi_instr *iv_phi;
                    nir_def *init_def;
                    nir_def *step_def;
                    nir_def *back_def;
                    nir_block *back_blk;
                    nir_def *off_def;
                    nir_def *stride_def;
                    nir_alu_instr *mul_alu;
                };
                std::vector<CandMul> cands;

                nir_foreach_phi (phi, header) {
                    if (phi->def.bit_size != 32 || phi->def.num_components != 1) continue;
                    if (exec_list_length(&phi->srcs) != 2) continue;

                    nir_phi_src *init_src = nullptr;
                    nir_phi_src *back_src = nullptr;
                    nir_foreach_phi_src (ps, phi) {
                        if (ps->pred == pre_blk) init_src = ps;
                        else if (is_block_in_loop(ps->pred, loop)) back_src = ps;
                    }
                    if (!init_src || !back_src || !init_src->src.ssa || !back_src->src.ssa) continue;
                    nir_def *back_def = back_src->src.ssa;
                    nir_instr *back_ins = nir_def_instr(back_def);
                    if (!back_ins || back_ins->type != nir_instr_type_alu) continue;
                    if (!nir_block_dominates(back_ins->block, back_src->pred)) continue;
                    nir_alu_instr *back_alu = nir_instr_as_alu(back_ins);
                    if (back_alu->op != nir_op_iadd) continue;
                    if (back_alu->src[0].swizzle[0] != 0 || back_alu->src[1].swizzle[0] != 0) continue;

                    nir_def *step_def = nullptr;
                    if (back_alu->src[0].src.ssa == &phi->def) step_def = back_alu->src[1].src.ssa;
                    else if (back_alu->src[1].src.ssa == &phi->def) step_def = back_alu->src[0].src.ssa;
                    if (!step_def || !def_strictly_dominates_block(step_def, pre_blk)) continue;
                    if (!def_strictly_dominates_block(init_src->src.ssa, pre_blk)) continue;

                    auto try_collect_mul = [&](nir_alu_instr *mul_alu, nir_def *iv_or_add, nir_def *off_def) {
                        if (mul_alu->op != nir_op_imul || mul_alu->def.bit_size != 32 ||
                            mul_alu->def.num_components != 1) return;
                        if (mul_alu->src[0].swizzle[0] != 0 || mul_alu->src[1].swizzle[0] != 0) return;
                        if (!is_block_in_loop(mul_alu->instr.block, loop)) return;
                        nir_def *stride = nullptr;
                        if (mul_alu->src[0].src.ssa == iv_or_add) stride = mul_alu->src[1].src.ssa;
                        else if (mul_alu->src[1].src.ssa == iv_or_add) stride = mul_alu->src[0].src.ssa;
                        if (!stride || !def_strictly_dominates_block(stride, pre_blk)) return;
                        // Skip tiny power-of-two/zero constant strides already lowered to cheap shifts.
                        if (nir_def_instr(stride)->type == nir_instr_type_load_const) {
                            uint32_t sc = nir_instr_as_load_const(nir_def_instr(stride))->value[0].u32;
                            if (sc == 0u || (sc & (sc - 1u)) == 0u) return;
                        }
                        if (!all_uses_inside_loop(&mul_alu->def, loop)) return;
                        if (def_feeds_load_ubo(&mul_alu->def)) return;
                        cands.push_back(CandMul{phi, init_src->src.ssa, step_def, back_def,
                                               back_src->pred, off_def, stride, mul_alu});
                    };

                    nir_foreach_use (u, &phi->def) {
                        if (nir_src_is_if(u)) continue;
                        nir_instr *uins = nir_src_use_instr(u);
                        if (!uins || uins->type != nir_instr_type_alu) continue;
                        nir_alu_instr *ualu = nir_instr_as_alu(uins);
                        if (ualu->op == nir_op_imul) {
                            try_collect_mul(ualu, &phi->def, nullptr);
                        } else if (ualu->op == nir_op_iadd && ualu != back_alu &&
                                   ualu->def.bit_size == 32 && ualu->def.num_components == 1 &&
                                   ualu->src[0].swizzle[0] == 0 && ualu->src[1].swizzle[0] == 0 &&
                                   is_block_in_loop(ualu->instr.block, loop)) {
                            nir_def *off = (ualu->src[0].src.ssa == &phi->def) ? ualu->src[1].src.ssa : ualu->src[0].src.ssa;
                            if (off && def_strictly_dominates_block(off, pre_blk)) {
                                nir_foreach_use (u2, &ualu->def) {
                                    if (nir_src_is_if(u2)) continue;
                                    nir_instr *u2ins = nir_src_use_instr(u2);
                                    if (u2ins && u2ins->type == nir_instr_type_alu) {
                                        try_collect_mul(nir_instr_as_alu(u2ins), &ualu->def, off);
                                    }
                                }
                            }
                        }
                    }
                }

                if (cands.empty()) continue;
                struct LsrKey {
                    nir_phi_instr *iv_phi;
                    nir_def *off_def;
                    nir_def *stride_def;
                    bool operator==(const LsrKey &o) const {
                        return iv_phi == o.iv_phi && off_def == o.off_def && stride_def == o.stride_def;
                    }
                };
                struct LsrKeyHash {
                    size_t operator()(const LsrKey &k) const {
                        const size_t h1 = std::hash<const void *>{}(k.iv_phi);
                        const size_t h2 = std::hash<const void *>{}(k.off_def);
                        const size_t h3 = std::hash<const void *>{}(k.stride_def);
                        return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2)) ^ (h3 << 1);
                    }
                };
                std::unordered_map<LsrKey, nir_def *, LsrKeyHash> created_phis;
                uint32_t new_phi_count = 0u;

                nir_builder b = nir_builder_create(impl);
                for (const CandMul &c : cands) {
                    if (list_is_empty(&c.mul_alu->def.uses)) continue;
                    const LsrKey key{c.iv_phi, c.off_def, c.stride_def};
                    auto it = created_phis.find(key);
                    nir_def *acc_def = nullptr;
                    if (it != created_phis.end()) {
                        acc_def = it->second;
                    } else {
                        if (new_phi_count >= 2u) continue;
                        b.cursor = nir_after_block_before_jump(pre_blk);
                        // The candidates read component 0 of these, which may be vectors: a phi of one component
                        // cannot take the sum of a vector.
                        nir_def *stride = nir_channel(&b, c.stride_def, 0);
                        nir_def *base = c.off_def ? nir_iadd(&b, c.init_def, nir_channel(&b, c.off_def, 0)) : c.init_def;
                        nir_def *acc_init = nir_imul(&b, base, stride);
                        nir_def *acc_step = nir_imul(&b, nir_channel(&b, c.step_def, 0), stride);

                        nir_phi_instr *acc_phi = nir_phi_instr_create(nir);
                        nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
                        nir_phi_instr_add_src(acc_phi, pre_blk, acc_init);
                        b.cursor = nir_after_instr(nir_def_instr(c.back_def));
                        nir_def *acc_next = nir_iadd(&b, &acc_phi->def, acc_step);
                        nir_phi_instr_add_src(acc_phi, c.back_blk, acc_next);
                        b.cursor = nir_before_block(header);
                        nir_builder_instr_insert(&b, &acc_phi->instr);
                        acc_def = &acc_phi->def;
                        created_phis.emplace(key, acc_def);
                        ++new_phi_count;
                    }
                    nir_def_rewrite_uses(&c.mul_alu->def, acc_def);
                    pass_progress = true;
                }
            }
            if (!pass_progress) break;
            (void)nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
            nir_opt_copy_prop(nir);
            nir_opt_constant_folding(nir);
            nir_opt_algebraic(nir);
            nir_opt_dce(nir);
            nir_opt_cse(nir);
        }
    }
    return any_progress;
}

bool cf_list_has_only_simple_alu_or_const(nir_block *blk) {
    nir_foreach_instr (instr, blk) {
        if (instr->type == nir_instr_type_phi ||
            instr->type == nir_instr_type_load_const ||
            instr->type == nir_instr_type_undef ||
            instr->type == nir_instr_type_alu) {
            continue;
        }
        return false;
    }
    return true;
}

bool check_unroll_loop_safety(nir_loop *loop, nir_if *&out_exit_if,
                              bool &out_break_in_then, bool &out_bottom_tested,
                              bool ro_only, unsigned max_inner_ifs, unsigned max_loads) {
    out_exit_if = nullptr;
    out_break_in_then = false;
    out_bottom_tested = false;

    unsigned instr_cnt = 0;
    unsigned load_cnt = 0;
    unsigned inner_if_cnt = 0;
    std::vector<nir_if *> top_exits;

    std::function<bool(struct exec_list *, bool)> inspect = [&](struct exec_list *lst, bool top_level) -> bool {
        foreach_list_typed (nir_cf_node, node, node, lst) {
            if (node->type == nir_cf_node_loop) return false;
            if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                auto is_single_break_list = [](struct exec_list *bl) -> bool {
                    if (exec_list_length(bl) != 1) return false;
                    nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(bl), node);
                    if (n->type != nir_cf_node_block) return false;
                    nir_block *b = nir_cf_node_as_block(n);
                    nir_instr *first = nir_block_first_instr(b);
                    nir_instr *last = nir_block_last_instr(b);
                    return first && first == last && first->type == nir_instr_type_jump &&
                           nir_instr_as_jump(first)->type == nir_jump_break;
                };
                auto is_completely_empty_list = [](struct exec_list *el) -> bool {
                    if (exec_list_length(el) != 1) return false;
                    nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(el), node);
                    if (n->type != nir_cf_node_block) return false;
                    nir_block *b = nir_cf_node_as_block(n);
                    return exec_list_is_empty(&b->instr_list);
                };
                if (top_level && is_single_break_list(&nif->then_list) && is_completely_empty_list(&nif->else_list)) {
                    top_exits.push_back(nif);
                    out_break_in_then = true;
                    continue;
                }
                if (top_level && is_single_break_list(&nif->else_list) && is_completely_empty_list(&nif->then_list)) {
                    top_exits.push_back(nif);
                    out_break_in_then = false;
                    continue;
                }
                inner_if_cnt++;
                if (inner_if_cnt > max_inner_ifs) return false;
                if (!inspect(&nif->then_list, false) || !inspect(&nif->else_list, false)) return false;
                continue;
            }
            nir_block *b = nir_cf_node_as_block(node);
            nir_foreach_instr (ins, b) {
                if (ins->type == nir_instr_type_jump) return false;
                if (ins->type == nir_instr_type_call) return false;
                if (ins->type == nir_instr_type_tex) ++load_cnt;
                if (ins->type == nir_instr_type_intrinsic) {
                    const nir_intrinsic_op op = nir_instr_as_intrinsic(ins)->intrinsic;
                    if (op == nir_intrinsic_barrier ||
                        op == nir_intrinsic_demote ||
                        op == nir_intrinsic_demote_if ||
                        op == nir_intrinsic_terminate ||
                        op == nir_intrinsic_terminate_if ||
                        op == nir_intrinsic_ssbo_atomic ||
                        op == nir_intrinsic_ssbo_atomic_swap ||
                        op == nir_intrinsic_global_atomic ||
                        op == nir_intrinsic_global_atomic_swap ||
                        op == nir_intrinsic_shared_atomic ||
                        op == nir_intrinsic_shared_atomic_swap ||
                        op == nir_intrinsic_image_atomic ||
                        op == nir_intrinsic_image_atomic_swap ||
                        op == nir_intrinsic_bindless_image_atomic ||
                        op == nir_intrinsic_bindless_image_atomic_swap) {
                        return false;
                    }
                    if (ro_only &&
                        (op == nir_intrinsic_store_ssbo ||
                         op == nir_intrinsic_store_global ||
                         op == nir_intrinsic_store_shared ||
                         op == nir_intrinsic_image_store ||
                         op == nir_intrinsic_bindless_image_store ||
                         op == nir_intrinsic_store_output ||
                         op == nir_intrinsic_store_deref)) {
                        return false;
                    }
                    if (op == nir_intrinsic_load_ssbo ||
                        op == nir_intrinsic_load_global ||
                        op == nir_intrinsic_load_shared ||
                        op == nir_intrinsic_image_load ||
                        op == nir_intrinsic_bindless_image_load) {
                        ++load_cnt;
                    }
                }
                if (ins->type != nir_instr_type_phi &&
                    ins->type != nir_instr_type_load_const &&
                    ins->type != nir_instr_type_undef) {
                    ++instr_cnt;
                }
            }
        }
        return true;
    };

    if (!inspect(&loop->body, true)) return false;
    const unsigned max_instr = ro_only ? 36u : 48u;
    const bool allow_pure_alu = (max_loads == 0u);
    if (top_exits.size() != 1 || (!allow_pure_alu && load_cnt == 0u) || load_cnt > max_loads ||
        instr_cnt < 3u || instr_cnt > max_instr) return false;
    if (allow_pure_alu) {
        // Fragment pure-ALU loops: allow up to 3 SFUs per iteration so raymarch/FBM/PBR
        // loops unroll cleanly while heavy transcendental loops stay compact.
        unsigned sfu_cnt = 0u;
        nir_foreach_block_in_cf_node (blk, &loop->cf_node) {
            nir_foreach_instr (ins, blk) {
                if (ins->type != nir_instr_type_alu) continue;
                switch (nir_instr_as_alu(ins)->op) {
                    case nir_op_frcp:
                    case nir_op_frsq:
                    case nir_op_fsqrt:
                    case nir_op_flog2:
                    case nir_op_fexp2:
                    case nir_op_fsin:
                    case nir_op_fcos:
                        ++sfu_cnt;
                        break;
                    default:
                        break;
                }
            }
        }
        if (sfu_cnt > 3u) return false;
    }
    out_exit_if = top_exits[0];

    nir_cf_node *next_after_if = nir_cf_node_next(&out_exit_if->cf_node);
    bool empty_after = (next_after_if && next_after_if->type == nir_cf_node_block &&
                        nir_cf_node_is_last(next_after_if) &&
                        exec_list_is_empty(&nir_cf_node_as_block(next_after_if)->instr_list));
    if (empty_after) {
        nir_cf_node *prev_if = nir_cf_node_prev(&out_exit_if->cf_node);
        if (!prev_if || prev_if->type != nir_cf_node_block) return false;
        out_bottom_tested = true;
        return true;
    }

    nir_cf_node *prev_if = nir_cf_node_prev(&out_exit_if->cf_node);
    if (!prev_if || prev_if != &nir_loop_first_block(loop)->cf_node) return false;
    if (!cf_list_has_only_simple_alu_or_const(nir_cf_node_as_block(prev_if))) return false;
    out_bottom_tested = false;
    return true;
}

bool opt_partial_unroll_4x(nir_shader *nir) {
    static const bool s_enable_all = []() {
        const char *e = std::getenv("NM_AIR_OPT_UNROLL4");
        return e && e[0] == '1';
    }();
    static const bool s_enable_ro = []() {
        const char *e = std::getenv("NM_AIR_OPT_UNROLL4_RO");
        return e && e[0] == '1';
    }();
    static const bool s_enable_ro_noif = []() {
        const char *e = std::getenv("NM_AIR_OPT_UNROLL4_RO_NOIF");
        return !e || !e[0] || e[0] != '0';
    }();
    static const unsigned s_max_inner_ifs = []() -> unsigned {
        const char *e = std::getenv("NM_AIR_UNROLL4_ALLOW_INNER_IF");
        if (e && e[0]) return static_cast<unsigned>(std::strtoul(e, nullptr, 10));
        return 1u;
    }();
    static const bool s_allow_strided = []() {
        const char *e = std::getenv("NM_AIR_UNROLL4_ALLOW_STRIDED");
        return e && e[0] == '1';
    }();
    static const unsigned s_contig_max_loads = []() -> unsigned {
        const char *e = std::getenv("NM_AIR_UNROLL4_CONTIG_MAX_LOADS");
        if (e && e[0]) {
            const unsigned long v = std::strtoul(e, nullptr, 10);
            if (v >= 1ul && v <= 8ul) return static_cast<unsigned>(v);
        }
        return 3u;
    }();
    static const bool s_allow_ro_tex = []() {
        const char *e = std::getenv("NM_AIR_UNROLL4_RO_TEX");
        return !e || !e[0] || e[0] != '0';
    }();
    if ((!s_enable_all && !s_enable_ro && !s_enable_ro_noif) || !nir ||
        (nir->info.stage != MESA_SHADER_COMPUTE && nir->info.stage != MESA_SHADER_FRAGMENT)) {
        return false;
    }
    const bool is_frag_alu = (nir->info.stage == MESA_SHADER_FRAGMENT);
    const bool ro_only = !s_enable_all;
    const unsigned max_inner_ifs = is_frag_alu ? 0u : (s_enable_all ? 8u : (s_enable_ro ? s_max_inner_ifs : 0u));
    const bool gate_ro_noif = !is_frag_alu && (ro_only && !s_enable_ro && !s_allow_strided);
    const unsigned max_loads = is_frag_alu ? 0u : (s_enable_all ? 32u : (gate_ro_noif ? std::max(s_contig_max_loads, s_allow_ro_tex ? 3u : 2u) : 2u));

    auto loop_eligible_for_ro_noif_unroll = [&](nir_loop *loop, nir_phi_instr *iv_phi) -> bool {
        nir_block *header_blk = nir_loop_first_block(loop);
        auto is_header_iv_phi = [&](nir_def *d) -> bool {
            if (!d) return false;
            if (d == &iv_phi->def) return true;
            nir_instr *di = nir_def_instr(d);
            return di && di->type == nir_instr_type_phi && di->block == header_blk;
        };
        struct AddrCheck {
            bool uses_iv;
            bool bad_mul;
        };
        auto is_small_const = [](nir_def *d) -> bool {
            if (!d) return false;
            nir_instr *di = nir_def_instr(d);
            if (!di || di->type != nir_instr_type_load_const) return false;
            const nir_load_const_instr *lc = nir_instr_as_load_const(di);
            return lc->def.bit_size <= 32u &&
                   nir_const_value_as_uint(lc->value[0], lc->def.bit_size) <= 16ULL;
        };
        std::unordered_map<nir_def *, AddrCheck> memo;
        std::function<AddrCheck(nir_def *, int)> check_addr = [&](nir_def *d, int depth) -> AddrCheck {
            if (!d || depth > 24) return {false, false};
            if (is_header_iv_phi(d)) return {true, false};
            auto it = memo.find(d);
            if (it != memo.end()) return it->second;
            memo[d] = {false, false};
            nir_instr *di = nir_def_instr(d);
            if (!di || !di->block || !is_block_in_loop(di->block, loop) ||
                di->type != nir_instr_type_alu) {
                return {false, false};
            }
            const nir_alu_instr *alu = nir_instr_as_alu(di);
            const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
            bool any_iv = false;
            bool any_bad = false;
            if (alu->op == nir_op_imul || alu->op == nir_op_umul24 || alu->op == nir_op_imul24 ||
                alu->op == nir_op_imul_2x32_64 || alu->op == nir_op_umul_2x32_64) {
                AddrCheck c0 = check_addr(alu->src[0].src.ssa, depth + 1);
                AddrCheck c1 = check_addr(alu->src[1].src.ssa, depth + 1);
                any_iv = c0.uses_iv || c1.uses_iv;
                any_bad = c0.bad_mul || c1.bad_mul;
                if ((c0.uses_iv && !is_small_const(alu->src[1].src.ssa)) ||
                    (c1.uses_iv && !is_small_const(alu->src[0].src.ssa))) {
                    any_bad = true;
                }
            } else {
                for (unsigned i = 0; i < nsrc; ++i) {
                    AddrCheck ci = check_addr(alu->src[i].src.ssa, depth + 1);
                    any_iv |= ci.uses_iv;
                    any_bad |= ci.bad_mul;
                }
            }
            AddrCheck res{any_iv, any_bad};
            memo[d] = res;
            return res;
        };

        bool has_buf_load = false;
        bool bad = false;
        std::function<void(struct exec_list *)> scan = [&](struct exec_list *lst) {
            if (bad) return;
            foreach_list_typed (nir_cf_node, node, node, lst) {
                if (bad) return;
                if (node->type == nir_cf_node_if) {
                    nir_if *nif = nir_cf_node_as_if(node);
                    scan(&nif->then_list);
                    scan(&nif->else_list);
                    continue;
                }
                if (node->type != nir_cf_node_block) continue;
                nir_block *blk = nir_cf_node_as_block(node);
                nir_foreach_instr (ins, blk) {
                    if (ins->type == nir_instr_type_tex) {
                        if (!s_allow_ro_tex) {
                            bad = true;
                            return;
                        }
                        nir_tex_instr *tex = nir_instr_as_tex(ins);
                        if (tex->op != nir_texop_txf && tex->op != nir_texop_tex && tex->op != nir_texop_txl) {
                            bad = true;
                            return;
                        }
                        has_buf_load = true;
                        for (unsigned si = 0; si < tex->num_srcs; ++si) {
                            AddrCheck ac = check_addr(tex->src[si].src.ssa, 0);
                            if (ac.bad_mul) {
                                bad = true;
                                return;
                            }
                        }
                        continue;
                    }
                    if (ins->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                    const nir_intrinsic_op op = intr->intrinsic;
                    if (op == nir_intrinsic_image_load ||
                        op == nir_intrinsic_bindless_image_load ||
                        op == nir_intrinsic_load_shared ||
                        op == nir_intrinsic_store_shared) {
                        bad = true;
                        return;
                    }
                    if (op == nir_intrinsic_load_ssbo || op == nir_intrinsic_load_global) {
                        has_buf_load = true;
                        nir_def *addr = (op == nir_intrinsic_load_ssbo) ? intr->src[1].ssa : intr->src[0].ssa;
                        AddrCheck ac = check_addr(addr, 0);
                        if (ac.bad_mul) {
                            bad = true;
                            return;
                        }
                    }
                }
            }
        };
        scan(&loop->body);
        return !bad && has_buf_load;
    };

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        nir_metadata_require(impl, nir_metadata_dominance);
        std::vector<nir_loop *> loops;
        collect_loops_in_cf_list(&impl->body, loops, true);
        if (loops.empty()) continue;

        nir_builder b = nir_builder_create(impl);
        bool impl_changed = false;
        bool dom_dirty = false;

        for (nir_loop *loop : loops) {
            if (dom_dirty) {
                (void)nir_progress(true, impl, nir_metadata_none);
                nir_metadata_require(impl, nir_metadata_dominance);
                dom_dirty = false;
            }
            nir_cf_node *prev_cf = nir_cf_node_prev(&loop->cf_node);
            nir_cf_node *next_cf = nir_cf_node_next(&loop->cf_node);
            if (!prev_cf || prev_cf->type != nir_cf_node_block ||
                !next_cf || next_cf->type != nir_cf_node_block) continue;
            nir_block *pre_blk = nir_cf_node_as_block(prev_cf);
            nir_block *after_blk = nir_cf_node_as_block(next_cf);
            nir_block *header_blk = nir_loop_first_block(loop);

            nir_if *exit_if = nullptr;
            bool break_in_then = false;
            bool bottom_tested = false;
            if (!check_unroll_loop_safety(loop, exit_if, break_in_then, bottom_tested,
                                          ro_only, max_inner_ifs, max_loads)) continue;

            nir_def *cond_def = exit_if->condition.ssa;
            bool has_inot = false;
            nir_instr *cins = nir_def_instr(cond_def);
            if (cins && cins->type == nir_instr_type_alu &&
                nir_instr_as_alu(cins)->op == nir_op_inot &&
                nir_instr_as_alu(cins)->src[0].swizzle[0] == 0) {
                has_inot = true;
                cond_def = nir_instr_as_alu(cins)->src[0].src.ssa;
                cins = nir_def_instr(cond_def);
            }
            if (!cins || cins->type != nir_instr_type_alu) continue;
            nir_alu_instr *cmp_alu = nir_instr_as_alu(cins);
            if (cmp_alu->src[0].swizzle[0] != 0 || cmp_alu->src[1].swizzle[0] != 0) continue;
            const nir_op cmp_op = cmp_alu->op;
            if (cmp_op != nir_op_ieq && cmp_op != nir_op_ine &&
                cmp_op != nir_op_ult && cmp_op != nir_op_uge &&
                cmp_op != nir_op_ilt && cmp_op != nir_op_ige) continue;
            if (cmp_alu->src[0].src.ssa->bit_size != 32 ||
                cmp_alu->src[1].src.ssa->bit_size != 32) continue;

            const bool break_when_true = (break_in_then != has_inot);
            nir_def *lhs = cmp_alu->src[0].src.ssa;
            nir_def *rhs = cmp_alu->src[1].src.ssa;
            if (!def_strictly_dominates_block(rhs, pre_blk)) continue;

            nir_phi_instr *matched_phi = nullptr;
            nir_def *init_def = nullptr;
            uint32_t step_val = 0;
            uint32_t step_shift = 0;
            bool cmp_pre_inc = false;
            bool is_countdown = false;
            nir_foreach_phi (phi, header_blk) {
                if (phi->def.bit_size != 32 || phi->def.num_components != 1) continue;
                if (exec_list_length(&phi->srcs) != 2) continue;
                nir_phi_src *init_src = nullptr, *back_src = nullptr;
                nir_foreach_phi_src (ps, phi) {
                    if (ps->pred == pre_blk) init_src = ps;
                    else if (is_block_in_loop(ps->pred, loop)) back_src = ps;
                }
                if (!init_src || !back_src || !init_src->src.ssa || !back_src->src.ssa) continue;
                if (!def_strictly_dominates_block(init_src->src.ssa, pre_blk)) continue;
                nir_instr *bins = nir_def_instr(back_src->src.ssa);
                if (!bins || bins->type != nir_instr_type_alu) continue;
                nir_alu_instr *balu = nir_instr_as_alu(bins);
                if (balu->op != nir_op_iadd) continue;
                if (balu->src[0].swizzle[0] != 0 || balu->src[1].swizzle[0] != 0) continue;
                nir_def *sdef = nullptr;
                if (balu->src[0].src.ssa == &phi->def) sdef = balu->src[1].src.ssa;
                else if (balu->src[1].src.ssa == &phi->def) sdef = balu->src[0].src.ssa;
                if (!sdef || nir_def_instr(sdef)->type != nir_instr_type_load_const) continue;
                uint32_t sv = nir_instr_as_load_const(nir_def_instr(sdef))->value[0].u32;
                bool countdown = false;
                if (sv == 0xFFFFFFFFu) {
                    // LLVM-canonicalized countdown loop: iv_next = iadd(iv, -1)
                    countdown = true;
                    sv = 1u;
                } else if (sv == 0 || sv > 1024 || (sv & (sv - 1u)) != 0u) {
                    continue;
                }

                bool is_pre_inc = false;
                if (bottom_tested) {
                    if (lhs == back_src->src.ssa) {
                        is_pre_inc = false;
                    } else if (lhs == &phi->def) {
                        is_pre_inc = true;
                    } else {
                        continue;
                    }
                } else {
                    if (lhs != &phi->def) continue;
                }

                matched_phi = phi;
                init_def = init_src->src.ssa;
                step_val = sv;
                step_shift = static_cast<uint32_t>(__builtin_ctz(sv));
                cmp_pre_inc = is_pre_inc;
                is_countdown = countdown;
                break;
            }
            if (!matched_phi) continue;
            if (gate_ro_noif && !loop_eligible_for_ro_noif_unroll(loop, matched_phi)) continue;

            uint32_t unroll_k = 4u;
            if (gate_ro_noif) {
                static const uint32_t s_wide_factor = []() -> uint32_t {
                    const char *e = std::getenv("NM_AIR_UNROLL_RO_WIDE_FACTOR");
                    if (e && e[0] == '4') return 4u;
                    return 2u;
                }();
                bool has_wide_ro_load = false;
                unsigned loop_nonconst_cnt = 0u;
                std::function<void(struct exec_list *)> count_wide = [&](struct exec_list *lst) {
                    foreach_list_typed (nir_cf_node, node, node, lst) {
                        if (node->type == nir_cf_node_if) {
                            nir_if *nif = nir_cf_node_as_if(node);
                            count_wide(&nif->then_list);
                            count_wide(&nif->else_list);
                        } else if (node->type == nir_cf_node_block) {
                            nir_block *blk = nir_cf_node_as_block(node);
                            nir_foreach_instr (ins, blk) {
                                if (ins->type != nir_instr_type_phi &&
                                    ins->type != nir_instr_type_load_const &&
                                    ins->type != nir_instr_type_undef) {
                                    ++loop_nonconst_cnt;
                                }
                                if (ins->type == nir_instr_type_intrinsic) {
                                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                                    if ((intr->intrinsic == nir_intrinsic_load_ssbo ||
                                         intr->intrinsic == nir_intrinsic_load_global) &&
                                        intr->def.num_components >= 2u) {
                                        has_wide_ro_load = true;
                                    }
                                }
                            }
                        }
                    }
                };
                count_wide(&loop->body);
                if (has_wide_ro_load && loop_nonconst_cnt >= 14u && s_wide_factor == 2u) {
                    unroll_k = 2u;
                }
            }

            // Build dynamic trip count in pre_blk with 64-bit overflow guard when step_val > 1
            // and reject ieq/ine on bottom-tested post-increment loops (wraparound hazard).
            b.cursor = nir_after_block_before_jump(pre_blk);
            auto ceil_div_pow2_step = [&](nir_def *span32) -> nir_def * {
                if (step_shift == 0u) return span32;
                nir_def *num64 = nir_iadd_imm(&b, nir_u2u64(&b, span32), static_cast<int64_t>(step_val - 1u));
                return nir_u2u32(&b, nir_ushr_imm(&b, num64, step_shift));
            };
            nir_def *trips = nullptr;
            if (is_countdown) {
                // Countdown by -1: safe when rhs is constant 0 (standard LLVM IndVarSimplify form).
                nir_instr *rhs_ins = nir_def_instr(rhs);
                const bool rhs_is_zero = rhs_ins && rhs_ins->type == nir_instr_type_load_const &&
                                         nir_instr_as_load_const(rhs_ins)->value[0].u32 == 0u;
                if (rhs_is_zero && step_val == 1u) {
                    const bool break_on_zero =
                        (cmp_op == nir_op_ieq && break_when_true) ||
                        (cmp_op == nir_op_ine && !break_when_true);
                    if (break_on_zero && !bottom_tested) {
                        trips = init_def;
                    } else if (break_on_zero && bottom_tested && !cmp_pre_inc) {
                        // Executes at least once; if init_def == 0 wraps, guard with init_def > 0.
                        nir_def *pos = nir_ine_imm(&b, init_def, 0);
                        trips = nir_bcsel(&b, pos, init_def, nir_imm_int(&b, 1));
                        if (!pos) trips = nullptr;
                        // Only accept if init_def is provably non-zero constant to avoid wraparound mismatch.
                        nir_instr *init_ins = nir_def_instr(init_def);
                        if (!(init_ins && init_ins->type == nir_instr_type_load_const &&
                              nir_instr_as_load_const(init_ins)->value[0].u32 >= 4u)) {
                            trips = nullptr;
                        }
                    }
                }
            } else if (bottom_tested && !cmp_pre_inc) {
                if ((cmp_op == nir_op_ult && !break_when_true) ||
                    (cmp_op == nir_op_uge && break_when_true)) {
                    nir_def *more = nir_ult(&b, init_def, rhs);
                    nir_def *diff = nir_iadd_imm(&b, nir_isub(&b, rhs, init_def), -1);
                    nir_def *extra = (step_shift > 0u) ? nir_ushr_imm(&b, diff, step_shift) : diff;
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                } else if ((cmp_op == nir_op_ilt && !break_when_true) ||
                           (cmp_op == nir_op_ige && break_when_true)) {
                    nir_def *more = nir_ilt(&b, init_def, rhs);
                    nir_def *diff = nir_iadd_imm(&b, nir_isub(&b, rhs, init_def), -1);
                    nir_def *extra = (step_shift > 0u) ? nir_ushr_imm(&b, diff, step_shift) : diff;
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                }
            } else if (bottom_tested && cmp_pre_inc) {
                if ((cmp_op == nir_op_ieq && break_when_true && step_val == 1u) ||
                    (cmp_op == nir_op_ine && !break_when_true && step_val == 1u)) {
                    trips = nir_iadd_imm(&b, nir_isub(&b, rhs, init_def), 1);
                } else if ((cmp_op == nir_op_ult && !break_when_true) ||
                           (cmp_op == nir_op_uge && break_when_true)) {
                    nir_def *more = nir_ult(&b, init_def, rhs);
                    nir_def *extra = ceil_div_pow2_step(nir_isub(&b, rhs, init_def));
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                } else if ((cmp_op == nir_op_ilt && !break_when_true) ||
                           (cmp_op == nir_op_ige && break_when_true)) {
                    nir_def *more = nir_ilt(&b, init_def, rhs);
                    nir_def *extra = ceil_div_pow2_step(nir_isub(&b, rhs, init_def));
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                }
            } else {
                if ((cmp_op == nir_op_ult && !break_when_true) ||
                    (cmp_op == nir_op_uge && break_when_true)) {
                    nir_def *enter = nir_ult(&b, init_def, rhs);
                    nir_def *q = ceil_div_pow2_step(nir_isub(&b, rhs, init_def));
                    trips = nir_bcsel(&b, enter, q, nir_imm_int(&b, 0));
                } else if ((cmp_op == nir_op_ilt && !break_when_true) ||
                           (cmp_op == nir_op_ige && break_when_true)) {
                    nir_def *enter = nir_ilt(&b, init_def, rhs);
                    nir_def *q = ceil_div_pow2_step(nir_isub(&b, rhs, init_def));
                    trips = nir_bcsel(&b, enter, q, nir_imm_int(&b, 0));
                }
            }
            if (!trips) continue;

            const uint32_t unroll_shift = (unroll_k == 8u) ? 3u : ((unroll_k == 4u) ? 2u : 1u);
            nir_def *rem_quads = nir_ushr_imm(&b, trips, unroll_shift);
            nir_def *rem_tail = nir_iand_imm(&b, trips, unroll_k - 1u);

            nir_convert_loop_to_lcssa(loop);
            nir_block *hdr_last_blk = nir_cf_node_as_block(nir_cf_node_prev(&exit_if->cf_node));
            nir_block *brk_blk = break_in_then ? nir_if_first_then_block(exit_if) : nir_if_first_else_block(exit_if);

            bool exit_phis_ok = true;
            nir_foreach_phi (ephi, after_blk) {
                if (exec_list_length(&ephi->srcs) != 1) { exit_phis_ok = false; break; }
                nir_phi_src *es = exec_node_data(nir_phi_src, exec_list_get_head(&ephi->srcs), node);
                if (es->pred != brk_blk) { exit_phis_ok = false; break; }
            }
            if (!exit_phis_ok) continue;

            nir_foreach_phi_safe (ephi, after_blk) {
                nir_phi_src *es = exec_node_data(nir_phi_src, exec_list_get_head(&ephi->srcs), node);
                nir_def *eval = es->src.ssa;
                b.cursor = nir_before_impl(impl);
                nir_def *ereg = nir_decl_reg(&b, ephi->def.num_components, ephi->def.bit_size, 0);
                b.cursor = nir_after_block(hdr_last_blk);
                nir_store_reg(&b, eval, ereg);
                b.cursor = nir_before_block_after_phis(after_blk);
                nir_def_rewrite_uses(&ephi->def, nir_load_reg(&b, ereg));
                nir_instr_remove(&ephi->instr);
            }

            nir_lower_phis_to_regs_block(header_blk, true);
            nir_instr *last_j = nir_block_last_instr(nir_loop_last_block(loop));
            if (last_j && last_j->type == nir_instr_type_jump) {
                nir_instr_remove(last_j);
            }

            nir_cf_list lp_header, lp_body;
            nir_cf_extract(&lp_header, nir_before_block(header_blk), nir_before_cf_node(&exit_if->cf_node));
            nir_cf_extract(&lp_body, nir_after_cf_node(&exit_if->cf_node), nir_after_block(nir_loop_last_block(loop)));

            b.cursor = nir_before_impl(impl);
            nir_def *q_reg = nir_decl_reg(&b, 1, 32, 0);
            b.cursor = nir_before_cf_node(&loop->cf_node);
            nir_store_reg(&b, rem_quads, q_reg);
            nir_if *qguard = nir_push_if(&b, nir_ine_imm(&b, rem_quads, 0));
            nir_loop *fast_loop = nir_push_loop(&b);
            for (int k = 0; k < static_cast<int>(unroll_k); ++k) {
                struct hash_table *remap = _mesa_pointer_hash_table_create(nullptr);
                nir_cf_list_clone_and_reinsert(&lp_header, &fast_loop->cf_node,
                                               nir_after_block(nir_loop_last_block(fast_loop)), remap);
                if (!bottom_tested || !exec_list_is_empty(&lp_body.list)) {
                    nir_cf_list_clone_and_reinsert(&lp_body, &fast_loop->cf_node,
                                                   nir_after_block(nir_loop_last_block(fast_loop)), remap);
                }
                _mesa_hash_table_destroy(remap, nullptr);
            }
            b.cursor = nir_after_block(nir_loop_last_block(fast_loop));
            nir_def *qv = nir_load_reg(&b, q_reg);
            nir_def *qn = nir_iadd_imm(&b, qv, -1);
            nir_store_reg(&b, qn, q_reg);
            nir_if *qexit = nir_push_if(&b, nir_ieq_imm(&b, qn, 0));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, qexit);
            nir_pop_loop(&b, fast_loop);
            nir_pop_if(&b, qguard);

            nir_cf_reinsert(&lp_header, nir_before_cf_node(&exit_if->cf_node));
            nir_cf_reinsert(&lp_body, nir_after_cf_node(&exit_if->cf_node));

            if (bottom_tested) {
                nir_cf_list tail_wrap;
                nir_cf_extract(&tail_wrap, nir_before_cf_node(&loop->cf_node), nir_after_cf_node(&loop->cf_node));
                b.cursor = nir_after_cf_node(&qguard->cf_node);
                nir_if *tguard = nir_push_if(&b, nir_ine_imm(&b, rem_tail, 0));
                nir_cf_reinsert(&tail_wrap, nir_before_block(nir_if_first_then_block(tguard)));
                nir_pop_if(&b, tguard);
            }

            impl_changed = true;
            dom_dirty = true;
            any_progress = true;
        }
        if (impl_changed) {
            nir_lower_reg_intrinsics_to_ssa_impl(impl);
            (void)nir_progress(true, impl, nir_metadata_none);
        }
    }
    if (any_progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_dce(nir);
        nir_opt_cse(nir);
        nir_opt_dead_cf(nir);
        nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
        nir_opt_remove_phis(nir);
    }
    return any_progress;
}

// Strict provable-24bit integer multiplication lowering:
// ONLY rewrites 32-bit scalar `imul(s0, s1)` -> `umul24` when BOTH operands are strictly
// proven in [0, 0xFFFFFF], or -> `imul24` when BOTH are strictly proven in [-8388608, 8388607].
bool opt_lower_addr_imul_to_24bit(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_ADDR_IMUL24");
        return !e || !e[0] || e[0] != '0';
    }();
    static const bool s_debug = []() {
        const char *e = std::getenv("NM_AIR_DEBUG_IMUL24");
        return e && e[0] == '1';
    }();
    if (!s_enable || !nir || nir->info.stage != MESA_SHADER_COMPUTE) return false;

    auto get_const_u32_comp = [](nir_def *d, unsigned comp, uint32_t &out) -> bool {
        if (!d) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return false;
        const nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        if (lc->def.bit_size > 32u || comp >= lc->def.num_components) return false;
        out = static_cast<uint32_t>(nir_const_value_as_uint(lc->value[comp], lc->def.bit_size));
        return true;
    };

    std::function<bool(nir_def *, unsigned, uint32_t, int)> is_provably_u24_bounded =
        [&](nir_def *d, unsigned comp, uint32_t max_val, int depth) -> bool {
        if (!d || depth > 8 || comp >= d->num_components) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) {
            uint32_t uv = 0u;
            return get_const_u32_comp(d, comp, uv) && uv <= max_val;
        }
        if (ins->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(ins)->intrinsic) {
                case nir_intrinsic_load_local_invocation_id:
                case nir_intrinsic_load_local_invocation_index:
                case nir_intrinsic_load_workgroup_size:
                case nir_intrinsic_load_subgroup_invocation:
                case nir_intrinsic_load_subgroup_size:
                case nir_intrinsic_load_subgroup_id:
                case nir_intrinsic_load_num_subgroups:
                    return max_val >= 1024u;
                default:
                    return false;
            }
        }
        if (ins->type == nir_instr_type_alu) {
            const nir_alu_instr *alu = nir_instr_as_alu(ins);
            switch (alu->op) {
                case nir_op_mov:
                    return is_provably_u24_bounded(alu->src[0].src.ssa, alu->src[0].swizzle[comp], max_val, depth + 1);
                case nir_op_ushr: {
                    uint32_t raw_sh = 0u;
                    if (d->bit_size == 32u &&
                        get_const_u32_comp(alu->src[1].src.ssa, alu->src[1].swizzle[comp], raw_sh)) {
                        const uint32_t sh = raw_sh & 31u;
                        const uint32_t hi = (sh == 0u) ? 0xFFFFFFFFu : (0xFFFFFFFFu >> sh);
                        return hi <= max_val;
                    }
                    return false;
                }
                case nir_op_iand:
                    for (unsigned i = 0; i < 2; ++i) {
                        uint32_t mask_v = 0u;
                        if (get_const_u32_comp(alu->src[i].src.ssa, alu->src[i].swizzle[comp], mask_v) &&
                            mask_v <= max_val) {
                            return true;
                        }
                    }
                    return false;
                case nir_op_umin:
                    return is_provably_u24_bounded(alu->src[0].src.ssa, alu->src[0].swizzle[comp], max_val, depth + 1) ||
                           is_provably_u24_bounded(alu->src[1].src.ssa, alu->src[1].swizzle[comp], max_val, depth + 1);
                case nir_op_umax:
                    return is_provably_u24_bounded(alu->src[0].src.ssa, alu->src[0].swizzle[comp], max_val, depth + 1) &&
                           is_provably_u24_bounded(alu->src[1].src.ssa, alu->src[1].swizzle[comp], max_val, depth + 1);
                case nir_op_u2u32: {
                    const uint32_t sb = alu->src[0].src.ssa ? alu->src[0].src.ssa->bit_size : 32u;
                    return (sb <= 8u && max_val >= 0xFFu) || (sb <= 16u && max_val >= 0xFFFFu);
                }
                case nir_op_b2i32:
                    return max_val >= 1u;
                case nir_op_bcsel:
                    return is_provably_u24_bounded(alu->src[1].src.ssa, alu->src[1].swizzle[comp], max_val, depth + 1) &&
                           is_provably_u24_bounded(alu->src[2].src.ssa, alu->src[2].swizzle[comp], max_val, depth + 1);
                default:
                    return false;
            }
        }
        return false;
    };

    std::function<bool(nir_def *, unsigned, int)> is_provably_s24 = [&](nir_def *d, unsigned comp, int depth) -> bool {
        if (!d || depth > 8 || comp >= d->num_components) return false;
        if (is_provably_u24_bounded(d, comp, 0x007FFFFFu, depth)) return true;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) {
            const nir_load_const_instr *lc = nir_instr_as_load_const(ins);
            if (lc->def.bit_size > 32u || comp >= lc->def.num_components) return false;
            const int64_t sv = nir_const_value_as_int(lc->value[comp], lc->def.bit_size);
            return sv >= -8388608 && sv <= 8388607;
        }
        if (ins->type == nir_instr_type_alu) {
            const nir_alu_instr *alu = nir_instr_as_alu(ins);
            switch (alu->op) {
                case nir_op_mov:
                    return is_provably_s24(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
                case nir_op_ishr: {
                    uint32_t raw_sh = 0u;
                    if (d->bit_size == 32u &&
                        get_const_u32_comp(alu->src[1].src.ssa, alu->src[1].swizzle[comp], raw_sh)) {
                        const uint32_t sh = raw_sh & 31u;
                        return sh >= 8u;
                    }
                    return false;
                }
                case nir_op_i2i32: {
                    const uint32_t sb = alu->src[0].src.ssa ? alu->src[0].src.ssa->bit_size : 32u;
                    return sb <= 16u;
                }
                case nir_op_imin:
                case nir_op_imax:
                    return is_provably_s24(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1) &&
                           is_provably_s24(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
                case nir_op_bcsel:
                    return is_provably_s24(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1) &&
                           is_provably_s24(alu->src[2].src.ssa, alu->src[2].swizzle[comp], depth + 1);
                default:
                    return false;
            }
        }
        return false;
    };

    auto is_cheap_const_mul = [&](nir_def *d, unsigned comp) -> bool {
        uint32_t uv = 0u;
        if (!get_const_u32_comp(d, comp, uv)) return false;
        return (uv != 0u && (uv & (uv - 1u)) == 0u) ||
               (uv != 0u && (uv & 3u) == 0u && uv <= 64u);
    };

    bool any_progress = false;
    unsigned cnt_umul24 = 0u;
    unsigned cnt_imul24 = 0u;

    nir_foreach_function_impl (impl, nir) {
        bool impl_changed = false;
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_imul ||
                    alu->def.bit_size != 32u ||
                    alu->def.num_components != 1u) {
                    continue;
                }
                nir_def *s0 = alu->src[0].src.ssa;
                nir_def *s1 = alu->src[1].src.ssa;
                const unsigned c0 = alu->src[0].swizzle[0];
                const unsigned c1 = alu->src[1].swizzle[0];
                if (!s0 || !s1) continue;
                if (is_cheap_const_mul(s0, c0) || is_cheap_const_mul(s1, c1)) continue;

                if (is_provably_u24_bounded(s0, c0, 0x00FFFFFFu, 0) &&
                    is_provably_u24_bounded(s1, c1, 0x00FFFFFFu, 0)) {
                    alu->op = nir_op_umul24;
                    ++cnt_umul24;
                    impl_changed = true;
                    any_progress = true;
                } else if (is_provably_s24(s0, c0, 0) && is_provably_s24(s1, c1, 0)) {
                    alu->op = nir_op_imul24;
                    ++cnt_imul24;
                    impl_changed = true;
                    any_progress = true;
                }
            }
        }
        if (impl_changed) {
            (void)nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (s_debug && any_progress) {
        std::fprintf(stderr, "[NM_AIR_IMUL24] shader=%s umul24=%u imul24=%u\n",
                     (nir->info.name && nir->info.name[0]) ? nir->info.name : "<anon>",
                     cnt_umul24, cnt_imul24);
    }
    return any_progress;
}

bool opt_sink_loop_sfu_into_if(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_SINK_LOOP_SFU");
        return !e || !e[0] || e[0] != '0';
    }();
    static const bool s_debug = []() {
        const char *e = std::getenv("NM_AIR_DEBUG_SINK_SFU");
        return e && e[0] == '1';
    }();
    if (!s_enable || !nir || nir->info.stage != MESA_SHADER_COMPUTE) return false;

    bool any_progress = false;
    uint32_t sunk_count = 0u;

    nir_foreach_function_impl (impl, nir) {
        for (int iter = 0; iter < 16; ++iter) {
            bool iter_changed = false;
            nir_foreach_block (blk, impl) {
                if (!block_is_inside_any_loop(blk)) continue;

                std::vector<nir_instr *> blk_instrs;
                std::unordered_map<nir_instr *, size_t> order_of;
                nir_foreach_instr (ins, blk) {
                    order_of[ins] = blk_instrs.size();
                    blk_instrs.push_back(ins);
                }

                for (size_t i = 0; i < blk_instrs.size(); ++i) {
                    nir_instr *ins = blk_instrs[i];
                    if (ins->type != nir_instr_type_alu) continue;
                    nir_alu_instr *sfu = nir_instr_as_alu(ins);
                    if (sfu->op != nir_op_frsq &&
                        sfu->op != nir_op_frcp &&
                        sfu->op != nir_op_fsqrt) {
                        continue;
                    }
                    if (sfu->def.num_components != 1u) continue;

                    std::unordered_set<nir_instr *> cone_set;
                    std::unordered_set<nir_instr *> bcsel_set;
                    std::vector<nir_alu_instr *> bcsels;
                    std::queue<nir_alu_instr *> q;

                    cone_set.insert(&sfu->instr);
                    q.push(sfu);

                    nir_def *cond_ssa = nullptr;
                    uint8_t cond_swiz = 0u;
                    bool in_true_arm = true;
                    bool ok = true;

                    while (!q.empty() && ok) {
                        nir_alu_instr *cur = q.front();
                        q.pop();
                        nir_foreach_use_including_if (u, &cur->def) {
                            if (nir_src_is_if(u)) {
                                ok = false;
                                break;
                            }
                            nir_instr *uins = nir_src_use_instr(u);
                            if (!uins || uins->block != blk || uins->type != nir_instr_type_alu) {
                                ok = false;
                                break;
                            }
                            nir_alu_instr *ualu = nir_instr_as_alu(uins);
                            if (ualu->op == nir_op_bcsel) {
                                if (ualu->def.num_components != 1u || u == &ualu->src[0].src) {
                                    ok = false;
                                    break;
                                }
                                const bool arm_true = (u == &ualu->src[1].src);
                                if (!arm_true && u != &ualu->src[2].src) {
                                    ok = false;
                                    break;
                                }
                                nir_def *c = ualu->src[0].src.ssa;
                                const uint8_t csw = ualu->src[0].swizzle[0];
                                if (!c || c->bit_size != 1u || c->num_components != 1u) {
                                    ok = false;
                                    break;
                                }
                                if (bcsels.empty()) {
                                    cond_ssa = c;
                                    cond_swiz = csw;
                                    in_true_arm = arm_true;
                                } else if (c != cond_ssa || csw != cond_swiz || arm_true != in_true_arm) {
                                    ok = false;
                                    break;
                                }
                                if (bcsel_set.insert(&ualu->instr).second) {
                                    if (bcsels.size() >= 8u) {
                                        ok = false;
                                        break;
                                    }
                                    bcsels.push_back(ualu);
                                }
                            } else {
                                if (cone_set.insert(&ualu->instr).second) {
                                    if (cone_set.size() > 24u) {
                                        ok = false;
                                        break;
                                    }
                                    q.push(ualu);
                                }
                            }
                        }
                    }

                    if (!ok || bcsels.empty() || !cond_ssa) continue;
                    nir_instr *cond_ins = nir_def_instr(cond_ssa);
                    if (!cond_ins || cone_set.count(cond_ins) || bcsel_set.count(cond_ins)) continue;

                    size_t first_bcsel_idx = blk_instrs.size();
                    size_t last_bcsel_idx = 0u;
                    for (nir_alu_instr *bcs : bcsels) {
                        const size_t bidx = order_of[&bcs->instr];
                        if (bidx < first_bcsel_idx) first_bcsel_idx = bidx;
                        if (bidx > last_bcsel_idx) last_bcsel_idx = bidx;
                    }
                    nir_alu_instr *first_bcsel = nir_instr_as_alu(blk_instrs[first_bcsel_idx]);

                    if (cond_ins->block == blk && order_of[cond_ins] >= first_bcsel_idx) {
                        continue;
                    }

                    std::vector<nir_instr *> hoist_list;
                    std::unordered_set<nir_instr *> hoist_set;
                    bool valid_deps = true;
                    for (size_t k = first_bcsel_idx + 1u; k < last_bcsel_idx && valid_deps; ++k) {
                        nir_instr *mid = blk_instrs[k];
                        if (cone_set.count(mid) || bcsel_set.count(mid)) continue;
                        if (mid->type == nir_instr_type_load_const) {
                            hoist_list.push_back(mid);
                            hoist_set.insert(mid);
                            continue;
                        }
                        if (mid->type != nir_instr_type_alu) {
                            valid_deps = false;
                            break;
                        }
                        nir_alu_instr *malu = nir_instr_as_alu(mid);
                        const unsigned nsrc = nir_op_infos[malu->op].num_inputs;
                        for (unsigned si = 0u; si < nsrc; ++si) {
                            nir_def *sd = malu->src[si].src.ssa;
                            nir_instr *sins = nir_def_instr(sd);
                            if (!sins || cone_set.count(sins) || bcsel_set.count(sins)) {
                                valid_deps = false;
                                break;
                            }
                            if (sins->block == blk &&
                                order_of[sins] >= first_bcsel_idx &&
                                !hoist_set.count(sins)) {
                                valid_deps = false;
                                break;
                            }
                        }
                        if (valid_deps) {
                            hoist_list.push_back(mid);
                            hoist_set.insert(mid);
                        }
                    }
                    if (!valid_deps) continue;

                    for (nir_instr *cins : cone_set) {
                        nir_alu_instr *calu = nir_instr_as_alu(cins);
                        const unsigned nsrc = nir_op_infos[calu->op].num_inputs;
                        for (unsigned si = 0u; si < nsrc; ++si) {
                            nir_instr *sins = nir_def_instr(calu->src[si].src.ssa);
                            if (!sins) { valid_deps = false; break; }
                            if (cone_set.count(sins)) continue;
                            if (bcsel_set.count(sins)) { valid_deps = false; break; }
                            if (sins->block == blk &&
                                order_of[sins] >= first_bcsel_idx &&
                                !hoist_set.count(sins)) {
                                valid_deps = false;
                                break;
                            }
                        }
                        if (!valid_deps) break;
                    }
                    if (!valid_deps) continue;

                    for (nir_alu_instr *bcs : bcsels) {
                        const nir_alu_src &skip_asrc = in_true_arm ? bcs->src[2] : bcs->src[1];
                        const nir_alu_src &taken_asrc = in_true_arm ? bcs->src[1] : bcs->src[2];
                        nir_instr *skip_ins = nir_def_instr(skip_asrc.src.ssa);
                        nir_instr *taken_ins = nir_def_instr(taken_asrc.src.ssa);
                        if (!skip_ins || cone_set.count(skip_ins) || bcsel_set.count(skip_ins)) {
                            valid_deps = false;
                            break;
                        }
                        if (!taken_ins || !cone_set.count(taken_ins)) {
                            valid_deps = false;
                            break;
                        }
                        if (skip_ins->block == blk &&
                            order_of[skip_ins] >= first_bcsel_idx &&
                            !hoist_set.count(skip_ins)) {
                            valid_deps = false;
                            break;
                        }
                    }
                    if (!valid_deps) continue;

                    std::vector<nir_instr *> ordered_cone;
                    ordered_cone.reserve(cone_set.size());
                    for (nir_instr *bi : blk_instrs) {
                        if (cone_set.count(bi)) ordered_cone.push_back(bi);
                    }

                    for (nir_instr *hi : hoist_list) {
                        nir_instr_move(nir_before_instr(&first_bcsel->instr), hi);
                    }

                    nir_builder b = nir_builder_at(nir_before_instr(&first_bcsel->instr));
                    nir_def *cond_val = (cond_ssa->num_components == 1u && cond_swiz == 0u)
                                            ? cond_ssa
                                            : nir_channel(&b, cond_ssa, cond_swiz);
                    if (!in_true_arm) {
                        cond_val = nir_inot(&b, cond_val);
                    }
                    nir_if *nif = nir_push_if(&b, cond_val);
                    nir_block *then_blk = nir_if_first_then_block(nif);
                    nir_block *else_blk = nir_if_first_else_block(nif);

                    for (nir_instr *ci : ordered_cone) {
                        nir_instr_move(nir_after_block(then_blk), ci);
                    }
                    nir_pop_if(&b, nif);

                    nir_block *after_blk = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
                    auto materialize_src = [&](nir_block *target_blk, const nir_alu_src &asrc, unsigned nc) -> nir_def * {
                        bool identity_swiz = (asrc.src.ssa->num_components == nc);
                        if (identity_swiz) {
                            for (unsigned c = 0u; c < nc; ++c) {
                                if (asrc.swizzle[c] != c) {
                                    identity_swiz = false;
                                    break;
                                }
                            }
                        }
                        if (identity_swiz) return asrc.src.ssa;
                        b.cursor = nir_after_block(target_blk);
                        unsigned swiz[16]{};
                        for (unsigned c = 0u; c < nc; ++c) swiz[c] = asrc.swizzle[c];
                        return nir_swizzle(&b, asrc.src.ssa, swiz, nc);
                    };

                    for (nir_alu_instr *bcs : bcsels) {
                        const unsigned nc = bcs->def.num_components;
                        const unsigned bs = bcs->def.bit_size;
                        const nir_alu_src &taken_src = in_true_arm ? bcs->src[1] : bcs->src[2];
                        const nir_alu_src &skip_src = in_true_arm ? bcs->src[2] : bcs->src[1];
                        nir_def *v_taken = materialize_src(then_blk, taken_src, nc);
                        nir_def *v_skip = materialize_src(else_blk, skip_src, nc);

                        nir_phi_instr *phi = nir_phi_instr_create(nir);
                        nir_def_init(&phi->instr, &phi->def, nc, bs);
                        nir_phi_instr_add_src(phi, then_blk, v_taken);
                        nir_phi_instr_add_src(phi, else_blk, v_skip);
                        b.cursor = nir_before_block(after_blk);
                        nir_builder_instr_insert(&b, &phi->instr);

                        nir_def_rewrite_uses(&bcs->def, &phi->def);
                        nir_instr_remove(&bcs->instr);
                    }

                    ++sunk_count;
                    any_progress = true;
                    iter_changed = true;
                    (void)nir_progress(true, impl, nir_metadata_none);
                    break;
                }
                if (iter_changed) break;
            }
            if (!iter_changed) break;
        }
    }

    if (s_debug && sunk_count > 0u) {
        std::fprintf(stderr, "[NM_AIR_SINK_SFU] shader=%s sunk=%u\n",
                     (nir->info.name && nir->info.name[0]) ? nir->info.name : "?",
                     sunk_count);
    }
    return any_progress;
}

void narrow_readonly_buffer_bindings(nir_shader *nir, LoweredReflectionMeta &meta) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_NARROW_RW_BINDINGS");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable || !nir) return;

    // Conservative bailout if argument buffers, promoted TP argbuf ptrs, or remapped device slots exist.
    for (const auto &b : meta.bindings) {
        if (b.kind == NM_AIR_BIND_ARGUMENT_BUFFER || b.kind == NM_AIR_BIND_ARGBUF_TP_PTR) return;
        if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.metal_index != b.desc_slot) return;
    }

    uint64_t written_slots_by_set[2] = {0ULL, 0ULL};

    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                    case nir_intrinsic_store_ssbo: {
                        uint32_t slot = 0u, set = 0u;
                        if (!extract_const_ssbo_slot_and_set(intr->src[1], slot, set) || set >= 2u) return;
                        written_slots_by_set[set] |= (1ULL << slot);
                        break;
                    }
                    case nir_intrinsic_ssbo_atomic:
                    case nir_intrinsic_ssbo_atomic_swap: {
                        uint32_t slot = 0u, set = 0u;
                        if (!extract_const_ssbo_slot_and_set(intr->src[0], slot, set) || set >= 2u) return;
                        written_slots_by_set[set] |= (1ULL << slot);
                        break;
                    }
                    case nir_intrinsic_store_global: {
                        uint32_t va_slot = 0u, va_set = 0u;
                        if (!try_extract_va_table_slot_and_set(intr->src[1].ssa, va_slot, va_set) || va_set >= 2u) return;
                        written_slots_by_set[va_set] |= (1ULL << va_slot);
                        break;
                    }
                    case nir_intrinsic_store_global_ir3:
                    case nir_intrinsic_global_atomic:
                    case nir_intrinsic_global_atomic_swap:
                        return;
                    default:
                        break;
                }
            }
        }
    }

    for (auto &b : meta.bindings) {
        if (b.kind == NM_AIR_BIND_BUFFER_DEVICE &&
            (b.access & NM_AIR_ACCESS_WRITE) != 0u &&
            b.desc_set < 2u &&
            b.desc_slot < 64u &&
            (written_slots_by_set[b.desc_set] & (1ULL << b.desc_slot)) == 0ULL) {
            b.access &= ~static_cast<uint32_t>(NM_AIR_ACCESS_WRITE);
        }
    }
}

void promote_const_offset_ro_ssbo_to_ubo(nir_shader *nir, LoweredReflectionMeta &meta) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_PROMOTE_RO_SSBO_TO_UBO");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable || !nir || nir->info.stage != MESA_SHADER_COMPUTE) return;

    uint64_t seen_slots = 0ULL;
    uint64_t candidate_slots = 0ULL;
    uint64_t disqualified_slots = 0ULL;

    for (const auto &b : meta.bindings) {
        if (b.kind == NM_AIR_BIND_ARGBUF_TP_PTR) return;
        if (b.kind == NM_AIR_BIND_ARGUMENT_BUFFER) {
            if (b.metal_index < 31u) {
                disqualified_slots |= (1ULL << b.metal_index);
                continue;
            }
            return;
        }
        const bool is_buf = (b.kind == NM_AIR_BIND_BUFFER_DEVICE ||
                             b.kind == NM_AIR_BIND_BUFFER_CONSTANT ||
                             b.kind == NM_AIR_BIND_VISIBLE_FN_TABLE);
        if (!is_buf) continue;
        if (b.metal_index < 31u) {
            const uint64_t bit = (1ULL << b.metal_index);
            if (seen_slots & bit) {
                disqualified_slots |= bit;
                candidate_slots &= ~bit;
                continue;
            }
            seen_slots |= bit;
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE &&
                b.desc_set == 0u &&
                b.metal_index == b.desc_slot &&
                (b.access & NM_AIR_ACCESS_WRITE) == 0u) {
                candidate_slots |= bit;
            } else {
                disqualified_slots |= bit;
            }
        }
    }
    if (candidate_slots == 0ULL) return;

    uint32_t load_count[31]{};
    uint32_t max_end[31]{};
    bool has_any_write = false;
    uint64_t needs_no_writes_mask = 0ULL;

    static constexpr unsigned kRoReorderMask = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

    nir_foreach_function_impl (impl, nir) {
        nir_block *entry_blk = nir_start_block(impl);
        bool entry_seen_write_or_barrier = false;
        nir_foreach_block (block, impl) {
            const bool is_entry = (block == entry_blk);
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                    case nir_intrinsic_store_ssbo: {
                        has_any_write = true;
                        if (is_entry) entry_seen_write_or_barrier = true;
                        uint32_t slot = 0u, set = 0u;
                        if (!extract_const_ssbo_slot_and_set(intr->src[1], slot, set)) return;
                        if (set == 0u && slot < 31u) disqualified_slots |= (1ULL << slot);
                        break;
                    }
                    case nir_intrinsic_ssbo_atomic:
                    case nir_intrinsic_ssbo_atomic_swap: {
                        has_any_write = true;
                        if (is_entry) entry_seen_write_or_barrier = true;
                        uint32_t slot = 0u, set = 0u;
                        if (!extract_const_ssbo_slot_and_set(intr->src[0], slot, set)) return;
                        if (set == 0u && slot < 31u) disqualified_slots |= (1ULL << slot);
                        break;
                    }
                    case nir_intrinsic_get_ssbo_size: {
                        uint32_t slot = 0u, set = 0u;
                        if (!extract_const_ssbo_slot_and_set(intr->src[0], slot, set)) return;
                        if (set == 0u && slot < 31u) disqualified_slots |= (1ULL << slot);
                        break;
                    }
                    case nir_intrinsic_store_global: {
                        has_any_write = true;
                        if (is_entry) entry_seen_write_or_barrier = true;
                        uint32_t va_slot = 0u, va_set = 0u;
                        if (!try_extract_va_table_slot_and_set(intr->src[1].ssa, va_slot, va_set)) return;
                        if (va_set == 0u && va_slot < 31u) disqualified_slots |= (1ULL << va_slot);
                        break;
                    }
                    case nir_intrinsic_store_global_ir3:
                    case nir_intrinsic_global_atomic:
                    case nir_intrinsic_global_atomic_swap:
                        return;
                    case nir_intrinsic_image_store:
                    case nir_intrinsic_bindless_image_store:
                    case nir_intrinsic_image_atomic:
                    case nir_intrinsic_image_atomic_swap:
                    case nir_intrinsic_bindless_image_atomic:
                    case nir_intrinsic_bindless_image_atomic_swap:
                        has_any_write = true;
                        if (is_entry) entry_seen_write_or_barrier = true;
                        break;
                    case nir_intrinsic_barrier: {
                        const uint32_t modes = static_cast<uint32_t>(nir_intrinsic_memory_modes(intr));
                        if (is_entry && (modes & (nir_var_mem_ssbo | nir_var_mem_global))) {
                            entry_seen_write_or_barrier = true;
                        }
                        break;
                    }
                    case nir_intrinsic_load_ubo: {
                        uint32_t slot = 0u, set = 0u;
                        if (extract_const_ssbo_slot_and_set(intr->src[0], slot, set) && set == 0u && slot == 31u) {
                            if (!nir_src_is_const(intr->src[1])) return;
                            const uint64_t bo = nir_src_as_uint(intr->src[1]);
                            if ((bo & 7ULL) != 0ULL || (bo / 8ULL) >= 31ULL) return;
                            disqualified_slots |= (1ULL << (bo / 8ULL));
                        }
                        break;
                    }
                    case nir_intrinsic_load_ssbo: {
                        uint32_t slot = 0u, set = 0u;
                        if (!extract_const_ssbo_slot_and_set(intr->src[0], slot, set)) return;
                        if (set != 0u || slot >= 31u) break;
                        if (!nir_src_is_const(intr->src[1])) {
                            disqualified_slots |= (1ULL << slot);
                            break;
                        }
                        const uint64_t off = nir_src_as_uint(intr->src[1]);
                        const uint64_t nc = static_cast<uint64_t>(intr->def.num_components);
                        const uint64_t end = off + nc * 4ULL;
                        if ((off & 3ULL) != 0ULL ||
                            intr->def.bit_size != 32u ||
                            nc < 1ULL || nc > 4ULL ||
                            end > 4096ULL) {
                            disqualified_slots |= (1ULL << slot);
                            break;
                        }
                        // Aliasing guard: if shader has any write, every promoted load_ssbo must be
                        // either in the entry block before any write/barrier OR proven CFG-unreached
                        // by writes (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER from cfg_ro_direct_dev_mask_).
                        const bool cfg_ro_safe =
                            (is_entry && !entry_seen_write_or_barrier) ||
                            ((static_cast<unsigned>(nir_intrinsic_access(intr)) & kRoReorderMask) == kRoReorderMask);
                        if (!cfg_ro_safe) {
                            needs_no_writes_mask |= (1ULL << slot);
                        }
                        load_count[slot]++;
                        if (static_cast<uint32_t>(end) > max_end[slot]) {
                            max_end[slot] = static_cast<uint32_t>(end);
                        }
                        break;
                    }
                    default:
                        break;
                }
            }
        }
    }

    if (has_any_write) {
        disqualified_slots |= needs_no_writes_mask;
    }

    uint64_t promote_mask = candidate_slots & ~disqualified_slots;
    for (uint32_t s = 0u; s < 31u; ++s) {
        if ((promote_mask & (1ULL << s)) != 0ULL && load_count[s] == 0u) {
            promote_mask &= ~(1ULL << s);
        }
    }
    if (promote_mask == 0ULL) return;

    bool changed = false;
    nir_foreach_function_impl (impl, nir) {
        bool impl_changed = false;
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_ssbo) continue;
                uint32_t slot = 0u, set = 0u;
                if (!extract_const_ssbo_slot_and_set(intr->src[0], slot, set) || set != 0u || slot >= 31u) continue;
                if ((promote_mask & (1ULL << slot)) == 0ULL) continue;

                uint32_t range = (max_end[slot] + 15u) & ~15u;
                if (range < 16u) range = 16u;
                if (range > 4096u) range = 4096u;

                nir_intrinsic_instr *ubo = nir_intrinsic_instr_create(nir, nir_intrinsic_load_ubo);
                ubo->num_components = intr->def.num_components;
                nir_def_init(&ubo->instr, &ubo->def, intr->def.num_components, 32);
                ubo->src[0] = nir_src_for_ssa(intr->src[0].ssa);
                ubo->src[1] = nir_src_for_ssa(intr->src[1].ssa);
                nir_intrinsic_set_align_mul(ubo, 4u);
                nir_intrinsic_set_align_offset(ubo, 0u);
                nir_intrinsic_set_range_base(ubo, 0u);
                nir_intrinsic_set_range(ubo, range);
                nir_instr_insert_before(&intr->instr, &ubo->instr);
                nir_def_rewrite_uses(&intr->def, &ubo->def);
                nir_instr_remove(&intr->instr);
                changed = true;
                impl_changed = true;
            }
        }
        if (impl_changed) {
            (void)nir_progress(true, impl, nir_metadata_control_flow);
        }
    }

    if (changed) {
        for (auto &b : meta.bindings) {
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE &&
                b.desc_set == 0u &&
                b.metal_index < 31u &&
                (promote_mask & (1ULL << b.metal_index)) != 0ULL) {
                uint32_t range = (max_end[b.metal_index] + 15u) & ~15u;
                if (range < 16u) range = 16u;
                if (range > 4096u) range = 4096u;
                b.kind = NM_AIR_BIND_BUFFER_CONSTANT;
                b.access &= ~static_cast<uint32_t>(NM_AIR_ACCESS_WRITE);
                if (b.buffer_size < range) {
                    b.buffer_size = range;
                }
            }
        }
        nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    }
}

// v445: Parallelize single-lane compute imageblock slice writes (`if (tid == 0) { write_imageblock_slice(...) }`).
// Apple Silicon QuartzCore `Apple4` compute shaders invoke `texture.write(imgblk.slice(...))` from a
// single thread (`tid == 0` / `lid.y * K + lid.x == 0` / `(lid.x | lid.y) == 0`) after a workgroup
// barrier because AGX executes it via tile-DMA. Lowering it naively leaves 399..1023 threads idle
// while lane 0 serially runs up to 1024 `ldl -> stib` iterations (~2.41 ms/f in WindowServer CB_2!).
// When the enclosing `if` is at workgroup-uniform control flow, has an empty opposite arm, no exit
// PHIs, no other side effects, and all loop bounds/addresses are workgroup-uniform, rewrite each
// canonical `(y_loop, x_loop)` pair to 2D workgroup-strided `(lid.y += wgs.y, lid.x += wgs.x)`!
bool parallelize_single_lane_imageblock_writes(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_PAR_IMGBLK");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable || !nir || nir->info.stage != MESA_SHADER_COMPUTE) return false;

    auto is_const_u64 = [](nir_def *d, uint64_t &out) -> bool {
        if (!d || nir_def_instr(d)->type != nir_instr_type_load_const) return false;
        const nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(d));
        if (lc->def.num_components < 1) return false;
        out = nir_const_value_as_uint(lc->value[0], lc->def.bit_size);
        return true;
    };

    auto is_pos_wgs_or_const = [&](nir_def *d, unsigned comp) -> bool {
        if (!d) return false;
        nir_instr *di = nir_def_instr(d);
        if (di->type == nir_instr_type_load_const) {
            const nir_load_const_instr *lc = nir_instr_as_load_const(di);
            return comp < lc->def.num_components &&
                   nir_const_value_as_uint(lc->value[comp], lc->def.bit_size) > 0u;
        }
        if (di->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(di);
            return intr->intrinsic == nir_intrinsic_load_workgroup_size;
        }
        if (di->type == nir_instr_type_alu) {
            const nir_alu_instr *alu = nir_instr_as_alu(di);
            if (alu->op == nir_op_mov || alu->op == nir_op_u2u16 || alu->op == nir_op_u2u32 ||
                alu->op == nir_op_u2u64 || alu->op == nir_op_i2i16 || alu->op == nir_op_i2i32) {
                nir_def *s = alu->src[0].src.ssa;
                unsigned sc = alu->src[0].swizzle[comp];
                if (s && nir_def_instr(s)->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(nir_def_instr(s))->intrinsic == nir_intrinsic_load_workgroup_size) {
                    return true;
                }
                if (s && nir_def_instr(s)->type == nir_instr_type_load_const) {
                    const nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(s));
                    return sc < lc->def.num_components &&
                           nir_const_value_as_uint(lc->value[sc], lc->def.bit_size) > 0u;
                }
            }
        }
        return false;
    };

    // Returns true if `def[comp] == 0` iff all covered local_invocation_id axes in `axes` are 0.
    std::function<bool(nir_def *, unsigned, uint32_t &, int)> trace_lid_zero =
        [&](nir_def *d, unsigned comp, uint32_t &axes, int depth) -> bool {
        if (!d || depth > 12) return false;
        nir_instr *di = nir_def_instr(d);
        if (di->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(di);
            if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
                axes |= 0x7u;
                return true;
            }
            if (intr->intrinsic == nir_intrinsic_load_local_invocation_id && comp < 3u) {
                axes |= (1u << comp);
                return true;
            }
            return false;
        }
        if (di->type != nir_instr_type_alu) return false;
        const nir_alu_instr *alu = nir_instr_as_alu(di);
        switch (alu->op) {
        case nir_op_mov:
        case nir_op_u2u8:
        case nir_op_u2u16:
        case nir_op_u2u32:
        case nir_op_u2u64:
        case nir_op_i2i8:
        case nir_op_i2i16:
        case nir_op_i2i32:
        case nir_op_i2i64:
            return trace_lid_zero(alu->src[0].src.ssa, alu->src[0].swizzle[comp], axes, depth + 1);
        case nir_op_ior:
        case nir_op_iadd: {
            uint32_t a0 = 0, a1 = 0;
            const bool ok0 = trace_lid_zero(alu->src[0].src.ssa, alu->src[0].swizzle[comp], a0, depth + 1);
            const bool ok1 = trace_lid_zero(alu->src[1].src.ssa, alu->src[1].swizzle[comp], a1, depth + 1);
            if (ok0 && ok1) {
                axes |= (a0 | a1);
                return true;
            }
            return false;
        }
        case nir_op_imul:
        case nir_op_imul24:
        case nir_op_umul24:
            if (is_pos_wgs_or_const(alu->src[1].src.ssa, alu->src[1].swizzle[comp])) {
                return trace_lid_zero(alu->src[0].src.ssa, alu->src[0].swizzle[comp], axes, depth + 1);
            }
            if (is_pos_wgs_or_const(alu->src[0].src.ssa, alu->src[0].swizzle[comp])) {
                return trace_lid_zero(alu->src[1].src.ssa, alu->src[1].swizzle[comp], axes, depth + 1);
            }
            return false;
        case nir_op_ishl: {
            uint64_t sh = 0;
            if (is_const_u64(alu->src[1].src.ssa, sh) && sh < 16u) {
                return trace_lid_zero(alu->src[0].src.ssa, alu->src[0].swizzle[comp], axes, depth + 1);
            }
            return false;
        }
        default:
            return false;
        }
    };

    std::function<bool(nir_def *, unsigned, bool, uint32_t &, int)> match_lid_pred =
        [&](nir_def *d, unsigned comp, bool want_zero, uint32_t &axes, int depth) -> bool {
        if (!d || depth > 12 || nir_def_instr(d)->type != nir_instr_type_alu) return false;
        const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
        switch (alu->op) {
        case nir_op_mov:
        case nir_op_b2i8:
        case nir_op_b2i16:
        case nir_op_b2i32:
        case nir_op_u2u8:
        case nir_op_u2u16:
        case nir_op_u2u32:
            return match_lid_pred(alu->src[0].src.ssa, alu->src[0].swizzle[comp], want_zero, axes, depth + 1);
        case nir_op_inot:
            return match_lid_pred(alu->src[0].src.ssa, alu->src[0].swizzle[comp], !want_zero, axes, depth + 1);
        case nir_op_ieq:
        case nir_op_ine: {
            const bool is_eq = (alu->op == nir_op_ieq);
            if (is_eq != want_zero) return false;
            uint64_t cv = 1;
            if (is_const_u64(alu->src[1].src.ssa, cv) && cv == 0u) {
                return trace_lid_zero(alu->src[0].src.ssa, alu->src[0].swizzle[comp], axes, depth + 1);
            }
            if (is_const_u64(alu->src[0].src.ssa, cv) && cv == 0u) {
                return trace_lid_zero(alu->src[1].src.ssa, alu->src[1].swizzle[comp], axes, depth + 1);
            }
            return false;
        }
        case nir_op_iand:
            if (!want_zero) return false;
            {
                uint32_t a0 = 0, a1 = 0;
                if (match_lid_pred(alu->src[0].src.ssa, alu->src[0].swizzle[comp], true, a0, depth + 1) &&
                    match_lid_pred(alu->src[1].src.ssa, alu->src[1].swizzle[comp], true, a1, depth + 1)) {
                    axes |= (a0 | a1);
                    return true;
                }
                return false;
            }
        case nir_op_ior:
            if (want_zero) return false;
            {
                uint32_t a0 = 0, a1 = 0;
                if (match_lid_pred(alu->src[0].src.ssa, alu->src[0].swizzle[comp], false, a0, depth + 1) &&
                    match_lid_pred(alu->src[1].src.ssa, alu->src[1].swizzle[comp], false, a1, depth + 1)) {
                    axes |= (a0 | a1);
                    return true;
                }
                return false;
            }
        default:
            return false;
        }
    };

    std::unordered_map<nir_def *, bool> unif_memo;
    std::function<bool(nir_def *, int)> is_wg_uniform = [&](nir_def *d, int depth) -> bool {
        if (!d || depth > 32) return false;
        auto it = unif_memo.find(d);
        if (it != unif_memo.end()) return it->second;
        unif_memo[d] = false; // cycle guard
        bool ok = false;
        nir_instr *di = nir_def_instr(d);
        switch (di->type) {
        case nir_instr_type_load_const:
        case nir_instr_type_undef:
            ok = true;
            break;
        case nir_instr_type_alu: {
            const nir_alu_instr *alu = nir_instr_as_alu(di);
            ok = true;
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
                if (!is_wg_uniform(alu->src[i].src.ssa, depth + 1)) {
                    ok = false;
                    break;
                }
            }
            break;
        }
        case nir_instr_type_intrinsic: {
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(di);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_num_workgroups:
            case nir_intrinsic_load_workgroup_size:
            case nir_intrinsic_load_base_workgroup_id:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ubo_vec4:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_bindless_resource_ir3:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_levels:
            case nir_intrinsic_bindless_image_samples:
                ok = true;
                for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i) {
                    if (!is_wg_uniform(intr->src[i].ssa, depth + 1)) {
                        ok = false;
                        break;
                    }
                }
                break;
            case nir_intrinsic_load_ssbo:
                if ((nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) != 0) {
                    ok = true;
                    for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i) {
                        if (!is_wg_uniform(intr->src[i].ssa, depth + 1)) {
                            ok = false;
                            break;
                        }
                    }
                }
                break;
            default:
                ok = false;
                break;
            }
            break;
        }
        case nir_instr_type_tex: {
            const nir_tex_instr *tex = nir_instr_as_tex(di);
            if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms ||
                tex->op == nir_texop_txs || tex->op == nir_texop_texture_samples ||
                tex->op == nir_texop_query_levels) {
                ok = true;
                for (unsigned i = 0; i < tex->num_srcs; ++i) {
                    if (!is_wg_uniform(tex->src[i].src.ssa, depth + 1)) {
                        ok = false;
                        break;
                    }
                }
            }
            break;
        }
        default:
            ok = false;
            break;
        }
        unif_memo[d] = ok;
        return ok;
    };

    auto list_is_empty_block = [](struct exec_list *cf_list) -> bool {
        if (!exec_list_is_singular(cf_list)) return false;
        nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(cf_list), node);
        if (node->type != nir_cf_node_block) return false;
        return exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list);
    };

    struct CanonicalAxisLoop {
        nir_loop *loop = nullptr;
        nir_phi_instr *iv_phi = nullptr;
        nir_phi_src *init_src = nullptr;
        nir_alu_instr *step_add = nullptr;
        unsigned step_const_idx = 0;
    };

    auto match_canonical_axis_loop = [&](nir_loop *loop, CanonicalAxisLoop &out) -> bool {
        if (!loop) return false;
        nir_block *hdr = nir_loop_first_block(loop);
        nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
        if (!hdr || !pre) return false;
        nir_phi_instr *found_phi = nullptr;
        nir_phi_src *found_init = nullptr;
        nir_alu_instr *found_step = nullptr;
        unsigned found_step_cidx = 0;
        nir_foreach_phi(phi, hdr) {
            if (found_phi) return false; // expect single induction PHI
            unsigned nsrc = 0;
            nir_phi_src *init_s = nullptr;
            nir_phi_src *latch_s = nullptr;
            nir_foreach_phi_src(ps, phi) {
                ++nsrc;
                if (ps->pred == pre) init_s = ps;
                else latch_s = ps;
            }
            if (nsrc != 2u || !init_s || !latch_s) return false;
            uint64_t init_v = 1;
            if (!is_const_u64(init_s->src.ssa, init_v) || init_v != 0u) return false;
            nir_def *ld = latch_s->src.ssa;
            if (!ld || nir_def_instr(ld)->type != nir_instr_type_alu) return false;
            nir_alu_instr *add = nir_instr_as_alu(nir_def_instr(ld));
            if (add->op != nir_op_iadd) return false;
            uint64_t step_v = 0;
            unsigned cidx = 0;
            if (add->src[0].src.ssa == &phi->def && is_const_u64(add->src[1].src.ssa, step_v) && step_v == 1u) {
                cidx = 1u;
            } else if (add->src[1].src.ssa == &phi->def && is_const_u64(add->src[0].src.ssa, step_v) && step_v == 1u) {
                cidx = 0u;
            } else {
                return false;
            }
            found_phi = phi;
            found_init = init_s;
            found_step = add;
            found_step_cidx = cidx;
        }
        if (!found_phi) return false;
        out.loop = loop;
        out.iv_phi = found_phi;
        out.init_src = found_init;
        out.step_add = found_step;
        out.step_const_idx = found_step_cidx;
        return true;
    };

    struct MatchedImgblkWrite {
        CanonicalAxisLoop y_axis;
        CanonicalAxisLoop x_axis;
    };

    bool any_progress = false;
    nir_foreach_function_impl(impl, nir) {
        bool impl_progress = false;

        // Collect candidate top-level / uniform-guarded single-lane `if` blocks.
        struct Candidate {
            nir_if *nif = nullptr;
            bool in_else = false;
            std::vector<MatchedImgblkWrite> writes;
        };
        std::vector<Candidate> candidates;

        std::function<void(struct exec_list *)> scan_uniform_cf = [&](struct exec_list *cf_list) {
            foreach_list_typed(nir_cf_node, cf, node, cf_list) {
                if (cf->type != nir_cf_node_if) continue;
                nir_if *nif = nir_cf_node_as_if(cf);

                // If condition is workgroup-uniform, recurse into both arms.
                if (is_wg_uniform(nif->condition.ssa, 0)) {
                    scan_uniform_cf(&nif->then_list);
                    scan_uniform_cf(&nif->else_list);
                    continue;
                }

                // Check single-lane-zero predicate with empty opposite arm and no exit PHIs.
                nir_block *after_blk = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
                if (!after_blk) continue;
                bool has_exit_phi = false;
                nir_foreach_phi(phi, after_blk) {
                    (void)phi;
                    has_exit_phi = true;
                    break;
                }
                if (has_exit_phi) continue;

                bool in_else = false;
                uint32_t axes = 0;
                if (list_is_empty_block(&nif->else_list) &&
                    match_lid_pred(nif->condition.ssa, 0, true, axes, 0) &&
                    (axes & 0x3u) == 0x3u) {
                    in_else = false;
                } else if (list_is_empty_block(&nif->then_list) &&
                           match_lid_pred(nif->condition.ssa, 0, false, axes, 0) &&
                           (axes & 0x3u) == 0x3u) {
                    in_else = true;
                } else {
                    continue;
                }

                struct exec_list *arm = in_else ? &nif->else_list : &nif->then_list;
                std::vector<MatchedImgblkWrite> writes;
                std::unordered_set<nir_def *> loop_local_defs;
                bool arm_ok = true;

                // Verify every instruction & CF node inside the single-lane arm.
                std::function<void(struct exec_list *, int)> check_arm =
                    [&](struct exec_list *list, int loop_depth) {
                    foreach_list_typed(nir_cf_node, n, node, list) {
                        if (!arm_ok) return;
                        if (n->type == nir_cf_node_block) {
                            nir_block *blk = nir_cf_node_as_block(n);
                            nir_foreach_instr(ins, blk) {
                                if (ins->type == nir_instr_type_jump) {
                                    nir_jump_instr *ji = nir_instr_as_jump(ins);
                                    if (ji->type != nir_jump_break || loop_depth == 0) {
                                        arm_ok = false;
                                        return;
                                    }
                                    continue;
                                }
                                if (ins->type == nir_instr_type_phi) {
                                    if (loop_depth == 0) {
                                        arm_ok = false;
                                        return;
                                    }
                                    loop_local_defs.insert(&nir_instr_as_phi(ins)->def);
                                    continue;
                                }
                                if (ins->type == nir_instr_type_load_const || ins->type == nir_instr_type_undef) {
                                    continue;
                                }
                                if (ins->type == nir_instr_type_alu) {
                                    nir_alu_instr *alu = nir_instr_as_alu(ins);
                                    bool uses_local = false;
                                    for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
                                        nir_def *s = alu->src[i].src.ssa;
                                        if (loop_local_defs.count(s)) {
                                            uses_local = true;
                                        } else if (!is_wg_uniform(s, 0)) {
                                            arm_ok = false;
                                            return;
                                        }
                                    }
                                    if (uses_local) loop_local_defs.insert(&alu->def);
                                    continue;
                                }
                                if (ins->type == nir_instr_type_intrinsic) {
                                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                                    if (intr->intrinsic == nir_intrinsic_load_shared) {
                                        if (loop_depth != 2) {
                                            arm_ok = false;
                                            return;
                                        }
                                        nir_def *addr = intr->src[0].ssa;
                                        if (!loop_local_defs.count(addr) && !is_wg_uniform(addr, 0)) {
                                            arm_ok = false;
                                            return;
                                        }
                                        loop_local_defs.insert(&intr->def);
                                        continue;
                                    }
                                    if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
                                        if (loop_depth != 2) {
                                            arm_ok = false;
                                            return;
                                        }
                                        for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i) {
                                            nir_def *s = intr->src[i].ssa;
                                            if (!loop_local_defs.count(s) && !is_wg_uniform(s, 0)) {
                                                arm_ok = false;
                                                return;
                                            }
                                        }
                                        continue;
                                    }
                                    if (intr->intrinsic == nir_intrinsic_load_ubo ||
                                        intr->intrinsic == nir_intrinsic_load_ubo_vec4 ||
                                        intr->intrinsic == nir_intrinsic_load_global_constant ||
                                        (intr->intrinsic == nir_intrinsic_load_ssbo &&
                                         (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) != 0) ||
                                        intr->intrinsic == nir_intrinsic_bindless_resource_ir3 ||
                                        intr->intrinsic == nir_intrinsic_load_workgroup_id ||
                                        intr->intrinsic == nir_intrinsic_load_workgroup_size ||
                                        intr->intrinsic == nir_intrinsic_load_num_workgroups ||
                                        intr->intrinsic == nir_intrinsic_bindless_image_size) {
                                        if (!is_wg_uniform(&intr->def, 0)) {
                                            arm_ok = false;
                                            return;
                                        }
                                        continue;
                                    }
                                    // Any other intrinsic (store_shared, atomic, barrier, etc.) -> bail safely.
                                    arm_ok = false;
                                    return;
                                }
                                if (ins->type == nir_instr_type_tex) {
                                    if (!is_wg_uniform(&nir_instr_as_tex(ins)->def, 0)) {
                                        arm_ok = false;
                                        return;
                                    }
                                    continue;
                                }
                                arm_ok = false;
                                return;
                            }
                        } else if (n->type == nir_cf_node_if) {
                            nir_if *sub_if = nir_cf_node_as_if(n);
                            nir_def *c = sub_if->condition.ssa;
                            if (!loop_local_defs.count(c) && !is_wg_uniform(c, 0)) {
                                arm_ok = false;
                                return;
                            }
                            check_arm(&sub_if->then_list, loop_depth);
                            check_arm(&sub_if->else_list, loop_depth);
                        } else if (n->type == nir_cf_node_loop) {
                            if (loop_depth != 0) {
                                arm_ok = false;
                                return;
                            }
                            nir_loop *yloop = nir_cf_node_as_loop(n);
                            CanonicalAxisLoop y_ax{};
                            if (!match_canonical_axis_loop(yloop, y_ax)) {
                                arm_ok = false;
                                return;
                            }
                            loop_local_defs.insert(&y_ax.iv_phi->def);
                            // Find the single nested x_loop inside yloop.
                            nir_loop *xloop = nullptr;
                            foreach_list_typed(nir_cf_node, yn, node, &yloop->body) {
                                if (yn->type == nir_cf_node_loop) {
                                    if (xloop) {
                                        arm_ok = false;
                                        return;
                                    }
                                    xloop = nir_cf_node_as_loop(yn);
                                }
                            }
                            CanonicalAxisLoop x_ax{};
                            if (!xloop || !match_canonical_axis_loop(xloop, x_ax)) {
                                arm_ok = false;
                                return;
                            }
                            loop_local_defs.insert(&x_ax.iv_phi->def);
                            // Validate yloop (non-xloop nodes) at depth 1 and xloop body at depth 2.
                            foreach_list_typed(nir_cf_node, yn, node, &yloop->body) {
                                if (!arm_ok) return;
                                if (yn == &xloop->cf_node) {
                                    check_arm(&xloop->body, 2);
                                } else if (yn->type == nir_cf_node_block) {
                                    struct exec_list tmp;
                                    (void)tmp;
                                    // Validate block directly via single-node check:
                                    nir_block *blk = nir_cf_node_as_block(yn);
                                    nir_foreach_instr(ins, blk) {
                                        if (ins->type == nir_instr_type_phi) {
                                            loop_local_defs.insert(&nir_instr_as_phi(ins)->def);
                                        } else if (ins->type == nir_instr_type_alu) {
                                            nir_alu_instr *alu = nir_instr_as_alu(ins);
                                            bool ul = false;
                                            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
                                                nir_def *s = alu->src[i].src.ssa;
                                                if (loop_local_defs.count(s)) ul = true;
                                                else if (!is_wg_uniform(s, 0)) { arm_ok = false; return; }
                                            }
                                            if (ul) loop_local_defs.insert(&alu->def);
                                        } else if (ins->type == nir_instr_type_load_const ||
                                                   ins->type == nir_instr_type_undef) {
                                        } else if (ins->type == nir_instr_type_intrinsic) {
                                            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                                            if (!is_wg_uniform(&intr->def, 0)) { arm_ok = false; return; }
                                        } else if (ins->type == nir_instr_type_tex) {
                                            if (!is_wg_uniform(&nir_instr_as_tex(ins)->def, 0)) { arm_ok = false; return; }
                                        } else {
                                            arm_ok = false;
                                            return;
                                        }
                                    }
                                } else if (yn->type == nir_cf_node_if) {
                                    nir_if *sub_if = nir_cf_node_as_if(yn);
                                    nir_def *c = sub_if->condition.ssa;
                                    if (!loop_local_defs.count(c) && !is_wg_uniform(c, 0)) {
                                        arm_ok = false;
                                        return;
                                    }
                                    check_arm(&sub_if->then_list, 1);
                                    check_arm(&sub_if->else_list, 1);
                                } else {
                                    arm_ok = false;
                                    return;
                                }
                            }
                            // Verify xloop actually contains a bindless_image_store + load_shared.
                            bool has_stib = false, has_ldl = false;
                            std::function<void(struct exec_list *)> find_ops = [&](struct exec_list *xl) {
                                foreach_list_typed(nir_cf_node, xn, node, xl) {
                                    if (xn->type == nir_cf_node_block) {
                                        nir_foreach_instr(ins, nir_cf_node_as_block(xn)) {
                                            if (ins->type != nir_instr_type_intrinsic) continue;
                                            auto op = nir_instr_as_intrinsic(ins)->intrinsic;
                                            if (op == nir_intrinsic_bindless_image_store) has_stib = true;
                                            if (op == nir_intrinsic_load_shared) has_ldl = true;
                                        }
                                    } else if (xn->type == nir_cf_node_if) {
                                        find_ops(&nir_cf_node_as_if(xn)->then_list);
                                        find_ops(&nir_cf_node_as_if(xn)->else_list);
                                    }
                                }
                            };
                            find_ops(&xloop->body);
                            if (!has_stib || !has_ldl) {
                                arm_ok = false;
                                return;
                            }
                            writes.push_back({y_ax, x_ax});
                        }
                    }
                };
                check_arm(arm, 0);
                if (arm_ok && !writes.empty()) {
                    candidates.push_back({nif, in_else, std::move(writes)});
                }
            }
        };
        scan_uniform_cf(&impl->body);

        for (auto &cand : candidates) {
            nir_builder b = nir_builder_create(impl);
            b.cursor = nir_before_cf_node(&cand.nif->cf_node);
            nir_def *lid = nir_load_local_invocation_id(&b);
            nir_def *wgs = nir_load_workgroup_size(&b);
            nir_def *lid_x = nir_channel(&b, lid, 0);
            nir_def *lid_y = nir_channel(&b, lid, 1);
            nir_def *lid_z = nir_channel(&b, lid, 2);
            nir_def *wgs_x = nir_channel(&b, wgs, 0);
            nir_def *wgs_y = nir_channel(&b, wgs, 1);

            // Rewrite single-lane guard to `lid.z == 0` (or `!= 0` for else-arm) so every
            // (lid.x, lid.y) thread in slice z=0 participates in parallel!
            nir_def *new_cond = cand.in_else ? nir_ine_imm(&b, lid_z, 0) : nir_ieq_imm(&b, lid_z, 0);
            nir_src_rewrite(&cand.nif->condition, new_cond);

            for (auto &w : cand.writes) {
                nir_src_rewrite(&w.y_axis.init_src->src, lid_y);
                nir_src_rewrite(&w.y_axis.step_add->src[w.y_axis.step_const_idx].src, wgs_y);
                w.y_axis.step_add->src[w.y_axis.step_const_idx].swizzle[0] = 0;

                nir_src_rewrite(&w.x_axis.init_src->src, lid_x);
                nir_src_rewrite(&w.x_axis.step_add->src[w.x_axis.step_const_idx].src, wgs_x);
                w.x_axis.step_add->src[w.x_axis.step_const_idx].swizzle[0] = 0;
            }

            // If any code follows this `if`, emit a workgroup shared+execution barrier after it
            // so slower threads finish reading imageblock shared memory before subsequent writes.
            bool has_code_after = false;
            for (nir_cf_node *nxt = nir_cf_node_next(&cand.nif->cf_node);
                 nxt != nullptr; nxt = nir_cf_node_next(nxt)) {
                if (nxt->type == nir_cf_node_block) {
                    if (!exec_list_is_empty(&nir_cf_node_as_block(nxt)->instr_list)) {
                        has_code_after = true;
                        break;
                    }
                } else {
                    has_code_after = true;
                    break;
                }
            }
            if (has_code_after) {
                b.cursor = nir_after_cf_node(&cand.nif->cf_node);
                struct _nir_barrier_indices bidx{};
                bidx.execution_scope = SCOPE_WORKGROUP;
                bidx.memory_scope = SCOPE_WORKGROUP;
                bidx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
                bidx.memory_modes = static_cast<nir_variable_mode>(nir_var_mem_shared);
                _nir_build_barrier(&b, bidx);
            }
            impl_progress = true;
        }

        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_none);
            any_progress = true;
        }
    }
    return any_progress;
}

// v445: On Adreno 750+ (`has_shfl = true`), replace pure-ALU fragment shaders' 2x2 quad derivatives
// (`ddx`/`ddy`/`fwidth`, which execute as `cat5` TP instructions and cause 76% TP stall in WindowServer
// Liquid Glass rounded-rect SDF pass `#50`) with SP-internal `shfl.xor` (`cat6` short-sync `(ss)`) +
// `fsub` (+ sign bit xor from `getfiberid`, which `nir_opt_algebraic` eliminates completely under `fabs`
// for `fwidth`!). Scoped strictly to fragment shaders with >= 2 derivatives and zero implicit-LOD
// texture ops / discards / quad intrinsics so `ir3_legalize` never emits an early `(eq)` before `shfl`.
bool lower_fs_deriv_to_shfl_xor(nir_shader *nir, uint32_t chip_id) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_SHFL_DERIV");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_force_fine = []() {
        const char *e = std::getenv("NM_AIR_FORCE_FINE_DERIV");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable || s_force_fine || !nir || nir->info.stage != MESA_SHADER_FRAGMENT ||
        chip_id < 0x43050000u) {
        return false;
    }

    unsigned deriv_cnt = 0;
    bool eligible = true;
    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(blk, impl) {
            nir_foreach_instr(ins, blk) {
                if (ins->type == nir_instr_type_tex) {
                    const nir_tex_instr *tex = nir_instr_as_tex(ins);
                    if (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                        tex->op == nir_texop_lod || tex->op == nir_texop_tg4) {
                        eligible = false;
                        break;
                    }
                } else if (ins->type == nir_instr_type_intrinsic) {
                    const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                    switch (intr->intrinsic) {
                    case nir_intrinsic_ddx:
                    case nir_intrinsic_ddy:
                    case nir_intrinsic_ddx_coarse:
                    case nir_intrinsic_ddy_coarse:
                        if (intr->def.bit_size != 32u || intr->src[0].ssa->bit_size != 32u) {
                            eligible = false;
                            break;
                        }
                        ++deriv_cnt;
                        break;
                    case nir_intrinsic_ddx_fine:
                    case nir_intrinsic_ddy_fine:
                    case nir_intrinsic_demote:
                    case nir_intrinsic_demote_if:
                    case nir_intrinsic_terminate:
                    case nir_intrinsic_terminate_if:
                    case nir_intrinsic_quad_broadcast:
                    case nir_intrinsic_quad_swap_horizontal:
                    case nir_intrinsic_quad_swap_vertical:
                    case nir_intrinsic_quad_swap_diagonal:
                        eligible = false;
                        break;
                    default:
                        break;
                    }
                }
            }
            if (!eligible) break;
        }
        if (!eligible) break;
    }
    if (!eligible || deriv_cnt < 2u) return false;

    bool changed = false;
    nir_foreach_function_impl(impl, nir) {
        nir_builder b = nir_builder_create(impl);
        b.cursor = nir_before_impl(impl);
        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *sign_x = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1), 31);
        nir_def *sign_y = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 2), 30);

        nir_foreach_block(blk, impl) {
            nir_foreach_instr_safe(ins, blk) {
                if (ins->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                const bool is_x = (intr->intrinsic == nir_intrinsic_ddx ||
                                   intr->intrinsic == nir_intrinsic_ddx_coarse);
                const bool is_y = (intr->intrinsic == nir_intrinsic_ddy ||
                                   intr->intrinsic == nir_intrinsic_ddy_coarse);
                if (!is_x && !is_y) continue;

                b.cursor = nir_before_instr(ins);
                nir_def *src = intr->src[0].ssa;
                const unsigned ncomp = src->num_components;
                nir_def *mask = nir_imm_int(&b, is_y ? 2 : 1);
                nir_def *sign = is_y ? sign_y : sign_x;
                nir_def *comps[NIR_MAX_VEC_COMPONENTS]{};
                for (unsigned c = 0; c < ncomp; ++c) {
                    nir_def *sc = (ncomp == 1u) ? src : nir_channel(&b, src, c);
                    nir_def *peer = _nir_build_shuffle_xor(&b, sc, mask);
                    nir_def *diff = nir_fsub(&b, peer, sc);
                    comps[c] = nir_ixor(&b, diff, sign);
                }
                nir_def *res = (ncomp == 1u) ? comps[0] : nir_vec(&b, comps, ncomp);
                nir_def_replace(&intr->def, res);
                changed = true;
            }
        }
        if (changed) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (changed) {
        nir->info.fs.require_full_quads = true;
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return changed;
}

bool run_frontend_nir_passes(nir_shader *nir, std::string &budget_err,
                             bool has_imageblock_write = false,
                             uint32_t chip_id = 0u,
                             bool *out_used_shfl_deriv = nullptr) {
    nir_lower_continue_constructs(nir);
    promote_readonly_ssbo_can_reorder(nir);
    mark_readonly_global_loads(nir);
    nir_lower_global_vars_to_local(nir);
    nir_opt_deref(nir);
    nir_opt_find_array_copies(nir);
    nir_opt_copy_prop_vars(nir);
    nir_opt_dead_write_vars(nir);
    nir_split_var_copies(nir);
    nir_lower_var_copies(nir);
    nir_opt_copy_prop_vars(nir);
    nir_opt_combine_stores(nir, nir_var_all);
    nir_lower_vars_to_ssa(nir);
    nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);

    if (has_imageblock_write && nir->info.stage == MESA_SHADER_COMPUTE) {
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
        if (parallelize_single_lane_imageblock_writes(nir)) {
            nir_opt_copy_prop(nir);
            nir_opt_dce(nir);
        }
    }

    nir_lower_system_values(nir);
    if (nir->info.stage == MESA_SHADER_COMPUTE) {
        nir_lower_compute_system_values_options cs_opts{};
        // Preserve nir_intrinsic_load_base_workgroup_id (IR3_DP_CS(base_group_x..z) = c1.xyz),
        // which NativeMetal uses to pass exact non-uniform dispatchThreads (W,H,D) for [[threads_per_grid]].
        // Note: AirArgKind::ThreadPosInGrid lowers directly to wgid * wgs + lid so gid never adds base_group!
        cs_opts.has_base_workgroup_id = true;
        nir_lower_compute_system_values(nir, &cs_opts);
    }

    static const bool s_no_early_discard = []() {
        const char *e = std::getenv("NM_AIR_NO_EARLY_DISCARD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log_early_discard = []() {
        const char *e = std::getenv("NM_AIR_LOG_EARLY_DISCARD");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    nir_opt_peephole_select_options peephole_opts{};
    peephole_opts.limit = 16;
    peephole_opts.indirect_load_ok = true;
    static const bool s_peephole_exp_alu = []() {
        const char *e = std::getenv("NM_AIR_PEEPHOLE_EXPENSIVE_ALU");
        return !e || !e[0] || e[0] != '0';
    }();
    peephole_opts.expensive_alu_ok = s_peephole_exp_alu;
    peephole_opts.discard_ok = (nir->info.stage == MESA_SHADER_FRAGMENT) && !s_no_early_discard;

    // Force unrolling of loops with indirect accesses to function-local arrays (avoiding
    // Adreno 740/750 MERGEDREGS half-register `r<a0.x + K>` hazards and FP32 array spilling).
    if (nir->options && (nir->options->force_indirect_unrolling & nir_var_function_temp) == 0) {
        nir_shader_compiler_options *custom_opts = ralloc(nir, nir_shader_compiler_options);
        if (custom_opts) {
            *custom_opts = *nir->options;
            custom_opts->force_indirect_unrolling = static_cast<nir_variable_mode>(
                custom_opts->force_indirect_unrolling | nir_var_function_temp);
            nir->options = custom_opts;
        }
    }

    static const bool s_no_dont_flatten = []() {
        const char *e = std::getenv("NM_AIR_NO_DONT_FLATTEN");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log_loop_opt = []() {
        const char *e = std::getenv("NM_AIR_LOG_LOOP_OPT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    // Surgical loop-carried cache-update `dont_flatten` (v306, fixed in v333): preserve a
    // loop-interior one-sided `if (key != prev_key)` OR `if (key == prev_key) {} else { ... }`
    // that updates >= 5 scalar loop-carried/exit phi components with one empty arm (e.g. WLE
    // 240x135 64-step raymarch shadow-cascade cache updating 6 fp16 values, taken only ~2/64
    // steps, ~95% wave-coherent). Deliberately avoids marking divergent per-pixel `if/else`
    // light-type branches (e.g. WLE m6, SNL 160x90) which regressed in v305 under W128.
    auto mark_loop_cache_update_ifs_dont_flatten = [&](nir_shader *sh) {
        if (s_no_dont_flatten || !sh) return;
        auto is_empty_cf_list = [](struct exec_list *blist) -> bool {
            uint32_t nodes = 0u;
            foreach_list_typed (nir_cf_node, bn, node, blist) {
                ++nodes;
                if (nodes > 1u || bn->type != nir_cf_node_block) return false;
                nir_block *blk = nir_cf_node_as_block(bn);
                if (!exec_list_is_empty(&blk->instr_list)) return false;
            }
            return true;
        };
        auto scan_cf = [&](auto &&self, struct exec_list *list, uint32_t loop_depth) -> void {
            foreach_list_typed (nir_cf_node, node, node, list) {
                if (node->type == nir_cf_node_loop) {
                    nir_loop *lp = nir_cf_node_as_loop(node);
                    self(self, &lp->body, loop_depth + 1u);
                } else if (node->type == nir_cf_node_if) {
                    nir_if *nif = nir_cf_node_as_if(node);
                    const bool then_empty = is_empty_cf_list(&nif->then_list);
                    const bool else_empty = is_empty_cf_list(&nif->else_list);
                    if (loop_depth > 0u && nif->control == nir_selection_control_none &&
                        (then_empty != else_empty)) {
                        uint32_t phi_scalars = 0u;
                        nir_block *after_blk = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
                        if (after_blk) {
                            nir_foreach_phi (phi, after_blk) {
                                phi_scalars += phi->def.num_components;
                            }
                        }
                        if (phi_scalars >= 5u) {
                            bool safe = true;
                            bool has_nested_if = false;
                            uint32_t alu_ops = 0u;
                            struct exec_list *work_list = then_empty ? &nif->else_list : &nif->then_list;
                            auto inspect_arm = [&](auto &&iself, struct exec_list *blist) -> void {
                                foreach_list_typed (nir_cf_node, bn, node, blist) {
                                    if (!safe) return;
                                    if (bn->type == nir_cf_node_loop) {
                                        safe = false;
                                        return;
                                    }
                                    if (bn->type == nir_cf_node_if) {
                                        has_nested_if = true;
                                        nir_if *inner = nir_cf_node_as_if(bn);
                                        iself(iself, &inner->then_list);
                                        iself(iself, &inner->else_list);
                                        continue;
                                    }
                                    nir_block *blk = nir_cf_node_as_block(bn);
                                    nir_foreach_instr (ins, blk) {
                                        if (ins->type == nir_instr_type_jump ||
                                            ins->type == nir_instr_type_call) {
                                            safe = false;
                                            return;
                                        }
                                        if (ins->type == nir_instr_type_alu) {
                                            ++alu_ops;
                                        } else if (ins->type == nir_instr_type_intrinsic) {
                                            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                                            if (!nir_intrinsic_can_reorder(intr)) {
                                                safe = false;
                                                return;
                                            }
                                        }
                                    }
                                }
                            };
                            inspect_arm(inspect_arm, work_list);
                            if (safe && (has_nested_if || alu_ops >= 4u || phi_scalars >= 6u)) {
                                nif->control = nir_selection_control_dont_flatten;
                                if (s_log_loop_opt) {
                                    std::fprintf(stderr,
                                                 "[NM-AIR] LOOP-CACHE-DONT-FLATTEN fn=%s empty=%s phis=%u nested=%u alu=%u\n",
                                                 sh->info.name ? sh->info.name : "?",
                                                 then_empty ? "then" : "else",
                                                 phi_scalars, has_nested_if ? 1u : 0u, alu_ops);
                                }
                            }
                        }
                    }
                    self(self, &nif->then_list, loop_depth);
                    self(self, &nif->else_list, loop_depth);
                }
            }
        };
        nir_foreach_function_impl (impl, sh) {
            scan_cf(scan_cf, &impl->body, 0u);
        }
    };

    static const bool sDisableTogglePhiLoop = []() {
        const char *e = std::getenv("NM_AIR_NO_TOGGLE_PHI_LOOP");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    // v327: Allow up to 32 unroll/opt iterations (normal shaders converge and break in 2-4 iters)
    // because nir_opt_loop_unroll unrolls at most one sibling loop per block per call, so shaders
    // with 10-16 sequential/nested small loops (e.g. ButterflySLM_FFT_CS) previously ran out at 8!
    const int max_opt_iters = sDisableTogglePhiLoop ? 8 : 32;
    nir_opt_idiv_const(nir, 32);
    for (int iter = 0; iter < max_opt_iters; ++iter) {
        mark_loop_cache_update_ifs_dont_flatten(nir);
        bool progress = false;
        progress |= nir_opt_idiv_const(nir, 32);
        if (!sDisableTogglePhiLoop) {
            progress |= canonicalize_toggle_phi_loops(nir);
        }
        progress |= nir_opt_copy_prop(nir);
        progress |= nir_opt_constant_folding(nir);
        progress |= nir_opt_algebraic(nir);
        progress |= nir_opt_peephole_select(nir, &peephole_opts);
        progress |= nir_opt_intrinsics(nir);
        progress |= nir_opt_shrink_vectors(nir, false);
        progress |= nir_opt_dce(nir);
        progress |= nir_opt_cse(nir);
        progress |= nir_opt_dead_cf(nir);
        progress |= nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
        if (nir_opt_loop(nir)) {
            progress = true;
            nir_opt_copy_prop(nir);
            nir_opt_dce(nir);
        }
        ir3_nir_cap_icache_loop_unroll(nir);
        if (nir_opt_loop_unroll(nir)) {
            progress = true;
            nir_opt_constant_folding(nir);
            nir_opt_deref(nir);
            nir_opt_copy_prop_vars(nir);
            nir_opt_dead_write_vars(nir);
            nir_split_var_copies(nir);
            nir_lower_var_copies(nir);
            nir_opt_combine_stores(nir, nir_var_function_temp);
            nir_lower_vars_to_ssa(nir);
            nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
            const uint64_t pre_limit = ir3_spill_matrix_limit_for_stage(
                nir->info.stage == MESA_SHADER_COMPUTE, false);
            if (exceeds_ir3_spill_matrix_budget(nir, pre_limit, "post-unroll", budget_err)) {
                return false;
            }
        }
        progress |= nir_opt_remove_phis(nir);
        progress |= opt_undef_phi_cycles(nir);
        progress |= nir_opt_undef(nir);
        if (!progress) break;
    }

    // Lower runtime-indexed local arrays up to 128 elements to if-else trees (eliminates
    // MERGEDREGS half-reg `r<a0.x + K>` hazards and avoids private-memory spilling on FP32 arrays).
    if (!exec_list_is_empty(&nir_shader_get_entrypoint(nir)->locals)) {
        if (nir_lower_indirect_derefs_to_if_else_trees(nir, nir_var_function_temp, 128)) {
            nir_opt_deref(nir);
            nir_opt_copy_prop_vars(nir);
            nir_opt_dead_write_vars(nir);
            nir_split_var_copies(nir);
            nir_lower_var_copies(nir);
            nir_opt_combine_stores(nir, nir_var_function_temp);
            nir_lower_vars_to_ssa(nir);
            nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
            for (int iter = 0; iter < 8; ++iter) {
                mark_loop_cache_update_ifs_dont_flatten(nir);
                bool progress = false;
                progress |= nir_opt_copy_prop(nir);
                progress |= nir_opt_constant_folding(nir);
                progress |= nir_opt_algebraic(nir);
                progress |= nir_opt_peephole_select(nir, &peephole_opts);
                progress |= nir_opt_intrinsics(nir);
                progress |= nir_opt_shrink_vectors(nir, false);
                progress |= nir_opt_dce(nir);
                progress |= nir_opt_cse(nir);
                progress |= nir_opt_dead_cf(nir);
                progress |= nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
                progress |= nir_opt_remove_phis(nir);
                progress |= opt_undef_phi_cycles(nir);
                progress |= nir_opt_undef(nir);
                if (!progress) break;
            }
        }
    }

    opt_bitpack_peepholes(nir);
    opt_loop_redundant_keyed_cache(nir);
    mark_readonly_global_loads(nir);
    peel_global_const_offset(nir);

    // v306: Early-Discard Hoisting for Fragment shaders (e.g. SNL #71 m3 particle shader
    // 470366408a0df23a which previously ran 654 shadow+MurmurHash3 insns before checking alpha
    // & soft-particle depth kill, plus 32 alpha-tested foliage shaders in WLE & SNL).
    // 1) Convert top-level `if (cond) { demote; [return;] } [else { <pure ALU + output tail> }]`
    //    into `demote_if(cond); <tail>` when the tail has strictly zero memory loads/stores/atomics
    //    (other than shader output writes and immutable UBO/input reads).
    // 2) Run Mesa `nir_opt_move_discards_to_top(nir)` after `mark_readonly_global_loads` so
    //    `demote_if` and its read-only/texture/depth-read dependencies hoist to shader entry.
    if (nir->info.stage == MESA_SHADER_FRAGMENT && !s_no_early_discard) {
        auto shader_has_side_effect_writes = [](const nir_shader *sh) -> bool {
            nir_foreach_function_impl (impl, sh) {
                nir_foreach_block (blk, impl) {
                    nir_foreach_instr (ins, blk) {
                        if (ins->type == nir_instr_type_call) return true;
                        if (ins->type != nir_instr_type_intrinsic) continue;
                        const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                        switch (intr->intrinsic) {
                            case nir_intrinsic_store_ssbo:
                            case nir_intrinsic_store_global:
                            case nir_intrinsic_store_global_ir3:
                            case nir_intrinsic_store_shared:
                            case nir_intrinsic_image_store:
                            case nir_intrinsic_image_deref_store:
                            case nir_intrinsic_bindless_image_store:
                            case nir_intrinsic_ssbo_atomic:
                            case nir_intrinsic_ssbo_atomic_swap:
                            case nir_intrinsic_global_atomic:
                            case nir_intrinsic_global_atomic_swap:
                            case nir_intrinsic_image_atomic:
                            case nir_intrinsic_image_atomic_swap:
                            case nir_intrinsic_bindless_image_atomic:
                            case nir_intrinsic_bindless_image_atomic_swap:
                            case nir_intrinsic_shared_atomic:
                            case nir_intrinsic_shared_atomic_swap:
                            case nir_intrinsic_barrier:
                                return true;
                            default:
                                break;
                        }
                    }
                }
            }
            return false;
        };

        auto is_demote_only_branch = [](struct exec_list *blist) -> bool {
            uint32_t nodes = 0u;
            bool saw_demote = false;
            foreach_list_typed (nir_cf_node, bn, node, blist) {
                ++nodes;
                if (nodes > 1u || bn->type != nir_cf_node_block) return false;
                nir_block *blk = nir_cf_node_as_block(bn);
                nir_foreach_instr (ins, blk) {
                    if (ins->type == nir_instr_type_intrinsic) {
                        const nir_intrinsic_op op = nir_instr_as_intrinsic(ins)->intrinsic;
                        if (op == nir_intrinsic_demote || op == nir_intrinsic_terminate) {
                            saw_demote = true;
                            continue;
                        }
                        return false;
                    }
                    if (ins->type == nir_instr_type_jump) {
                        if (nir_instr_as_jump(ins)->type == nir_jump_return) continue;
                        return false;
                    }
                    return false;
                }
            }
            return saw_demote;
        };

        auto is_pure_output_tail_block = [](nir_block *blk) -> bool {
            nir_foreach_instr (ins, blk) {
                switch (ins->type) {
                    case nir_instr_type_alu:
                    case nir_instr_type_load_const:
                    case nir_instr_type_undef:
                    case nir_instr_type_deref:
                        break;
                    case nir_instr_type_intrinsic: {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                        switch (intr->intrinsic) {
                            case nir_intrinsic_store_output:
                            case nir_intrinsic_load_ubo:
                            case nir_intrinsic_load_ubo_vec4:
                            case nir_intrinsic_load_uniform:
                            case nir_intrinsic_load_input:
                            case nir_intrinsic_load_interpolated_input:
                            case nir_intrinsic_load_frag_coord:
                            case nir_intrinsic_load_front_face:
                            case nir_intrinsic_load_sample_id:
                            case nir_intrinsic_load_barycentric_pixel:
                            case nir_intrinsic_load_barycentric_centroid:
                            case nir_intrinsic_load_barycentric_sample:
                                break;
                            case nir_intrinsic_store_deref: {
                                nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
                                if (!d || !nir_deref_mode_is_in_set(d, nir_var_shader_out | nir_var_function_temp)) {
                                    return false;
                                }
                                break;
                            }
                            case nir_intrinsic_load_deref: {
                                nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
                                if (!d || !nir_deref_mode_is_in_set(
                                              d, nir_var_shader_in | nir_var_uniform | nir_var_mem_ubo |
                                                     nir_var_function_temp)) {
                                    return false;
                                }
                                break;
                            }
                            default:
                                return false;
                        }
                        break;
                    }
                    default:
                        return false;
                }
            }
            return true;
        };

        if (!shader_has_side_effect_writes(nir)) {
            nir_foreach_function_impl (impl, nir) {
                bool lowered_any = false;
                for (int pass = 0; pass < 8; ++pass) {
                    bool changed = false;
                    foreach_list_typed (nir_cf_node, node, node, &impl->body) {
                        if (node->type != nir_cf_node_if) continue;
                        nir_if *nif = nir_cf_node_as_if(node);
                        const bool then_demote = is_demote_only_branch(&nif->then_list);
                        const bool else_demote = !then_demote && is_demote_only_branch(&nif->else_list);
                        if (!then_demote && !else_demote) continue;

                        // All following CF nodes in impl->body must be a single pure-tail block with 0 phis.
                        bool tail_ok = true;
                        for (nir_cf_node *nxt = nir_cf_node_next(&nif->cf_node); nxt != nullptr;
                             nxt = nir_cf_node_next(nxt)) {
                            if (nxt->type != nir_cf_node_block) {
                                tail_ok = false;
                                break;
                            }
                            nir_block *nb = nir_cf_node_as_block(nxt);
                            if (!exec_list_is_empty(&nb->instr_list) &&
                                nir_block_first_instr(nb)->type == nir_instr_type_phi) {
                                tail_ok = false;
                                break;
                            }
                            if (!is_pure_output_tail_block(nb)) {
                                tail_ok = false;
                                break;
                            }
                        }
                        if (!tail_ok) continue;

                        struct exec_list *other_list = then_demote ? &nif->else_list : &nif->then_list;
                        nir_block *other_blk = nullptr;
                        uint32_t other_nodes = 0u;
                        foreach_list_typed (nir_cf_node, bn, node, other_list) {
                            ++other_nodes;
                            if (other_nodes > 1u || bn->type != nir_cf_node_block) {
                                tail_ok = false;
                                break;
                            }
                            other_blk = nir_cf_node_as_block(bn);
                            if (!is_pure_output_tail_block(other_blk)) {
                                tail_ok = false;
                                break;
                            }
                        }
                        if (!tail_ok || !other_blk) continue;

                        nir_builder b = nir_builder_at(nir_before_cf_node(&nif->cf_node));
                        nir_def *cond = nif->condition.ssa;
                        if (else_demote) cond = nir_inot(&b, cond);
                        nir_demote_if(&b, cond);

                        nir_cursor dst_cur = nir_before_cf_node(&nif->cf_node);
                        nir_foreach_instr_safe (ins, other_blk) {
                            nir_instr_move(dst_cur, ins);
                            dst_cur = nir_after_instr(ins);
                        }
                        nir_cf_node_remove(&nif->cf_node);
                        changed = true;
                        lowered_any = true;
                        break; // nir_cf_node_remove stitches & frees after_blk; restart scan cleanly.
                    }
                    if (!changed) break;
                }
                if (lowered_any) {
                    nir_progress(true, impl, nir_metadata_none);
                }
            }
        }

        nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
        if (nir->info.fs.uses_discard) {
            if (nir_opt_move_discards_to_top(nir)) {
                nir_opt_dce(nir);
                nir_opt_cse(nir);
                if (s_log_early_discard) {
                    std::fprintf(stderr, "[NM-AIR] EARLY-DISCARD hoisted fn=%s\n",
                                 nir->info.name ? nir->info.name : "?");
                }
            }
        }
    }

    if (lower_fs_deriv_to_shfl_xor(nir, chip_id)) {
        if (out_used_shfl_deriv) *out_used_shfl_deriv = true;
    }

    // Sink constants, copies, UBO loads, and single-operand ALU (e.g. cold-branch rcp /
    // address offsets) into their consuming basic blocks to shorten live ranges and skip
    // cold-branch work before SSBO sub-16 lowering and ir3_finalize_nir.
    static const bool s_no_sink_alu = []() {
        const char *e = std::getenv("NM_AIR_NO_SINK_ALU");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    nir_opt_sink(nir, static_cast<nir_move_options>(
                          nir_move_const_undef | nir_move_copies | nir_move_load_ubo |
                          (s_no_sink_alu ? 0 : nir_move_alu)));

    const uint64_t pre_limit = ir3_spill_matrix_limit_for_stage(
        nir->info.stage == MESA_SHADER_COMPUTE, false);
    if (exceeds_ir3_spill_matrix_budget(nir, pre_limit, "pre-finalize", budget_err)) {
        return false;
    }
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return true;
}

// NativeMetal packs a single FMT6_16_UINT SSBO descriptor (kElemSize=2, 2B-aligned gpu_va,
// no dedicated FMT6_8_UINT slot+1 descriptor). Mesa ir3_a6xx.c emits ldib/stib.b.typed.1d.u16
// (shift=0) for any 8-bit SSBO, which indexes 2-byte elements by byte offset (2x wrong offset,
// OOB zero for the second half of the buffer). Lower all 8-bit and sub-2B-aligned SSBO accesses
// before ir3_finalize_nir so every SSBO intrinsic reaching ir3 has bit_size >= 16 and align >= 2.
nir_mem_access_size_align nm_ssbo_no8bit_size_align(nir_intrinsic_op intrin,
                                                    uint8_t bytes,
                                                    uint8_t bit_size,
                                                    uint32_t align_mul,
                                                    uint32_t align_offset,
                                                    bool offset_is_const,
                                                    enum gl_access_qualifier access,
                                                    const void *cb_data) {
    (void)offset_is_const;
    (void)access;
    (void)cb_data;
    const uint32_t combined = nir_combined_align(align_mul, align_offset);

    if (bit_size == 16u && combined >= 2u && (bytes & 1u) == 0u) {
        const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / 2u, 4u)));
        return nir_mem_access_size_align{nc, 16u, 2u, nir_mem_access_shift_method_scalar};
    }

    if (bytes >= 4u && combined >= 4u) {
        const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / 4u, 4u)));
        return nir_mem_access_size_align{nc, 32u, 4u, nir_mem_access_shift_method_scalar};
    }

    if (bytes >= 2u && combined >= 2u) {
        const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / 2u, 4u)));
        return nir_mem_access_size_align{nc, 16u, 2u, nir_mem_access_shift_method_scalar};
    }

    if (intrin == nir_intrinsic_load_ssbo) {
        // Odd/1B or align==1 load: align down to 2B (FMT6_16_UINT elem) and extract byte(s).
        // Because descriptors_a740.cpp uses elements=(size_bytes+1)/2, (byte_off>>1) < elements
        // is guaranteed in-bounds for every valid byte of any buffer with size_bytes >= 1.
        return nir_mem_access_size_align{1u, 16u, 2u, nir_mem_access_shift_method_scalar};
    }

    // Sub-16-bit (1B) or align==1 store: lower via 32-bit ssbo_atomic AND+OR so adjacent bytes
    // are preserved atomically and no stib.b.typed.1d.u16 is ever emitted.
    return nir_mem_access_size_align{1u, 32u, 4u, nir_mem_access_shift_method_scalar};
}

// Sound scalar known-zero / known-one bitmask simplifier (v338).
// Eliminates redundant alignment masks, constant bit-offsets, and zero-shift / mask bloat
// produced by nir_lower_mem_access_bit_sizes on 8-bit SSBO loads (e.g. `((idx << 2) | 1) & -2`
// -> `idx << 2`, `((idx << 2) & 1) << 3` -> `0`, `((x << 1) | 1) & -2` -> `x << 1`,
// `u2u32(u2u8(val16 >> 8))` -> `u2u32(val16 >> 8)`), enabling nir_opt_cse to merge
// adjacent byte loads from the same 16-bit element and lower_ssbo_aligned_offset_shift
// to fold element shifts cleanly.
bool simplify_known_bits(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_KNOWN_BITS_SSBO");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return false;

    auto valid_int_bs = [](unsigned bs) -> bool {
        return bs == 8u || bs == 16u || bs == 32u || bs == 64u;
    };
    auto bs_mask = [](unsigned bs) -> uint64_t {
        return (bs == 64u) ? ~0ULL : ((1ULL << bs) - 1ULL);
    };
    auto is_scalar_alu_src = [&](const nir_alu_instr *alu, unsigned i) -> bool {
        nir_def *d = alu->src[i].src.ssa;
        return d && d->num_components == 1u && alu->src[i].swizzle[0] == 0u &&
               valid_int_bs(d->bit_size);
    };

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        std::unordered_map<const nir_def *, std::pair<uint64_t, uint64_t>> kb;
        bool impl_progress = false;

        auto get_kb = [&](nir_def *d) -> std::pair<uint64_t, uint64_t> {
            if (!d || d->num_components != 1u || !valid_int_bs(d->bit_size)) {
                return {0ULL, 0ULL};
            }
            auto it = kb.find(d);
            if (it != kb.end()) return it->second;
            nir_instr *ins = nir_def_instr(d);
            if (ins && ins->type == nir_instr_type_load_const) {
                const uint64_t m = bs_mask(d->bit_size);
                const uint64_t v =
                    nir_const_value_as_uint(nir_instr_as_load_const(ins)->value[0], d->bit_size) & m;
                const std::pair<uint64_t, uint64_t> res{(~v) & m, v};
                kb.emplace(d, res);
                return res;
            }
            return {0ULL, 0ULL};
        };

        auto get_const_u64 = [&](nir_def *d, uint64_t &out) -> bool {
            if (!d || d->num_components != 1u || !valid_int_bs(d->bit_size)) return false;
            const auto [kz, ko] = get_kb(d);
            const uint64_t m = bs_mask(d->bit_size);
            if (((kz | ko) & m) != m) return false;
            out = ko & m;
            return true;
        };

        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type == nir_instr_type_load_const) {
                    nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                    if (lc->def.num_components == 1u && valid_int_bs(lc->def.bit_size)) {
                        const uint64_t m = bs_mask(lc->def.bit_size);
                        const uint64_t v =
                            nir_const_value_as_uint(lc->value[0], lc->def.bit_size) & m;
                        kb[&lc->def] = {(~v) & m, v};
                    }
                    continue;
                }
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                const unsigned bs = alu->def.bit_size;
                if (alu->def.num_components != 1u || !valid_int_bs(bs)) continue;
                const uint64_t m = bs_mask(bs);
                uint64_t kz = 0ULL;
                uint64_t ko = 0ULL;

                switch (alu->op) {
                    case nir_op_mov:
                        if (is_scalar_alu_src(alu, 0)) {
                            std::tie(kz, ko) = get_kb(alu->src[0].src.ssa);
                        }
                        break;
                    case nir_op_inot:
                        if (is_scalar_alu_src(alu, 0)) {
                            const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                            kz = o0 & m;
                            ko = z0 & m;
                        }
                        break;
                    case nir_op_iand:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                            const auto [z1, o1] = get_kb(alu->src[1].src.ssa);
                            kz = (z0 | z1) & m;
                            ko = (o0 & o1) & m;
                        }
                        break;
                    case nir_op_ior:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                            const auto [z1, o1] = get_kb(alu->src[1].src.ssa);
                            kz = (z0 & z1) & m;
                            ko = (o0 | o1) & m;
                        }
                        break;
                    case nir_op_ixor:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                            const auto [z1, o1] = get_kb(alu->src[1].src.ssa);
                            kz = ((z0 & z1) | (o0 & o1)) & m;
                            ko = ((z0 & o1) | (o0 & z1)) & m;
                        }
                        break;
                    case nir_op_ishl:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            uint64_t sh = 0ULL;
                            if (get_const_u64(alu->src[1].src.ssa, sh)) {
                                const unsigned k = static_cast<unsigned>(sh) & (bs - 1u);
                                const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                                const uint64_t low = (k == 0u) ? 0ULL : ((1ULL << k) - 1ULL);
                                kz = ((z0 << k) | low) & m;
                                ko = (o0 << k) & m;
                            }
                        }
                        break;
                    case nir_op_ushr:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            uint64_t sh = 0ULL;
                            if (get_const_u64(alu->src[1].src.ssa, sh)) {
                                const unsigned k = static_cast<unsigned>(sh) & (bs - 1u);
                                const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                                const uint64_t hi =
                                    (k == 0u) ? 0ULL : (m & ~((1ULL << (bs - k)) - 1ULL));
                                kz = ((z0 >> k) | hi) & m;
                                ko = (o0 >> k) & m;
                            }
                        }
                        break;
                    case nir_op_imul:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            uint64_t c = 0ULL;
                            bool have_c = get_const_u64(alu->src[1].src.ssa, c) ||
                                          get_const_u64(alu->src[0].src.ssa, c);
                            if (have_c) {
                                c &= m;
                                if (c == 0ULL) {
                                    kz = m;
                                    ko = 0ULL;
                                } else {
                                    const unsigned tz = static_cast<unsigned>(__builtin_ctzll(c));
                                    if (tz > 0u && tz < bs) {
                                        kz = ((1ULL << tz) - 1ULL) & m;
                                    }
                                }
                            }
                        }
                        break;
                    case nir_op_iadd:
                        if (is_scalar_alu_src(alu, 0) && is_scalar_alu_src(alu, 1)) {
                            const auto [z0, o0] = get_kb(alu->src[0].src.ssa);
                            const auto [z1, o1] = get_kb(alu->src[1].src.ssa);
                            const uint64_t no_carry = (z0 | z1) & m;
                            unsigned k = 0u;
                            while (k < bs && ((no_carry >> k) & 1ULL) != 0ULL) ++k;
                            const uint64_t low = (k >= 64u) ? ~0ULL : ((1ULL << k) - 1ULL);
                            kz = (z0 & z1) & low & m;
                            ko = (o0 | o1) & low & m;
                        }
                        break;
                    case nir_op_bcsel:
                        if (is_scalar_alu_src(alu, 1) && is_scalar_alu_src(alu, 2)) {
                            const auto [z1, o1] = get_kb(alu->src[1].src.ssa);
                            const auto [z2, o2] = get_kb(alu->src[2].src.ssa);
                            kz = (z1 & z2) & m;
                            ko = (o1 & o2) & m;
                        }
                        break;
                    case nir_op_u2u8:
                    case nir_op_u2u16:
                    case nir_op_u2u32:
                    case nir_op_u2u64:
                        if (is_scalar_alu_src(alu, 0)) {
                            nir_def *s0 = alu->src[0].src.ssa;
                            const unsigned sbs = s0->bit_size;
                            const uint64_t sm = bs_mask(sbs);
                            const auto [z0, o0] = get_kb(s0);
                            if (bs > sbs) {
                                kz = (z0 | (m & ~sm)) & m;
                                ko = o0 & sm;
                            } else {
                                kz = z0 & m;
                                ko = o0 & m;
                            }
                        }
                        break;
                    default:
                        break;
                }

                kb[&alu->def] = {kz, ko};

                // 1) All bits statically known -> fold directly to constant.
                if (((kz | ko) & m) == m) {
                    b.cursor = nir_before_instr(&alu->instr);
                    nir_def *c = nir_imm_intN_t(&b, ko & m, bs);
                    kb[c] = {kz, ko};
                    nir_def_replace(&alu->def, c);
                    impl_progress = true;
                    continue;
                }

                // 2) Simplify redundant masks and masked OR/ADD bit-offsets.
                if (alu->op == nir_op_iand && is_scalar_alu_src(alu, 0) &&
                    is_scalar_alu_src(alu, 1)) {
                    nir_def *s0 = alu->src[0].src.ssa;
                    nir_def *s1 = alu->src[1].src.ssa;
                    const auto [z0, o0] = get_kb(s0);
                    const auto [z1, o1] = get_kb(s1);
                    if ((((~z0) & (~o1)) & m) == 0ULL) {
                        nir_def_replace(&alu->def, s0);
                        impl_progress = true;
                        continue;
                    }
                    if ((((~z1) & (~o0)) & m) == 0ULL) {
                        nir_def_replace(&alu->def, s1);
                        impl_progress = true;
                        continue;
                    }
                    uint64_t cmask = 0ULL;
                    nir_def *arg = nullptr;
                    if (get_const_u64(s1, cmask)) {
                        arg = s0;
                    } else if (get_const_u64(s0, cmask)) {
                        arg = s1;
                    }
                    if (arg) {
                        nir_instr *ains = nir_def_instr(arg);
                        if (ains && ains->type == nir_instr_type_alu) {
                            nir_alu_instr *inner = nir_instr_as_alu(ains);
                            if (inner->op == nir_op_ior && inner->def.num_components == 1u &&
                                is_scalar_alu_src(inner, 0) && is_scalar_alu_src(inner, 1)) {
                                nir_def *x = inner->src[0].src.ssa;
                                nir_def *y = inner->src[1].src.ssa;
                                const auto [zx, ox] = get_kb(x);
                                const auto [zy, oy] = get_kb(y);
                                (void)ox;
                                (void)oy;
                                nir_def *keep = nullptr;
                                uint64_t zkeep = 0ULL;
                                if (((~zy) & cmask & m) == 0ULL) {
                                    keep = x;
                                    zkeep = zx;
                                } else if (((~zx) & cmask & m) == 0ULL) {
                                    keep = y;
                                    zkeep = zy;
                                }
                                if (keep) {
                                    nir_def *repl = keep;
                                    if ((((~zkeep) & (~cmask)) & m) != 0ULL) {
                                        b.cursor = nir_before_instr(&alu->instr);
                                        repl = nir_iand_imm(&b, keep, cmask);
                                        kb[repl] = {kz, ko};
                                    }
                                    nir_def_replace(&alu->def, repl);
                                    impl_progress = true;
                                    continue;
                                }
                            } else if (inner->op == nir_op_iadd &&
                                       inner->def.num_components == 1u &&
                                       is_scalar_alu_src(inner, 0) &&
                                       is_scalar_alu_src(inner, 1)) {
                                const uint64_t cleared = (~cmask) & m;
                                if (cleared != 0ULL && ((cleared & (cleared + 1ULL)) == 0ULL)) {
                                    nir_def *x = inner->src[0].src.ssa;
                                    nir_def *y = inner->src[1].src.ssa;
                                    const auto [zx, ox] = get_kb(x);
                                    const auto [zy, oy] = get_kb(y);
                                    (void)ox;
                                    (void)oy;
                                    if (((zx | zy) & cleared) == cleared) {
                                        nir_def *repl = nullptr;
                                        uint64_t cval = 0ULL;
                                        if (((~zy) & cmask & m) == 0ULL) {
                                            if ((((~zx) & cleared) & m) == 0ULL) {
                                                repl = x;
                                            } else {
                                                b.cursor = nir_before_instr(&alu->instr);
                                                repl = nir_iand_imm(&b, x, cmask);
                                            }
                                        } else if (((~zx) & cmask & m) == 0ULL) {
                                            if ((((~zy) & cleared) & m) == 0ULL) {
                                                repl = y;
                                            } else {
                                                b.cursor = nir_before_instr(&alu->instr);
                                                repl = nir_iand_imm(&b, y, cmask);
                                            }
                                        } else if (get_const_u64(y, cval) &&
                                                   (cval & cleared) != 0ULL &&
                                                   (zx & cleared) == cleared) {
                                            b.cursor = nir_before_instr(&alu->instr);
                                            repl = nir_iadd_imm(
                                                &b, x, static_cast<int64_t>(cval & cmask));
                                        } else if (get_const_u64(x, cval) &&
                                                   (cval & cleared) != 0ULL &&
                                                   (zy & cleared) == cleared) {
                                            b.cursor = nir_before_instr(&alu->instr);
                                            repl = nir_iadd_imm(
                                                &b, y, static_cast<int64_t>(cval & cmask));
                                        }
                                        if (repl) {
                                            if (kb.find(repl) == kb.end()) kb[repl] = {kz, ko};
                                            nir_def_replace(&alu->def, repl);
                                            impl_progress = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 3) Bypass redundant narrow-to-u8 before widening when high bits are already 0
                // (e.g. `u2u32(u2u8(val16 >> 8))` -> `u2u32(val16 >> 8)`, saving `and.b h(255)`).
                if ((alu->op == nir_op_u2u16 || alu->op == nir_op_u2u32 ||
                     alu->op == nir_op_u2u64) &&
                    is_scalar_alu_src(alu, 0)) {
                    nir_def *s0 = alu->src[0].src.ssa;
                    if (s0->bit_size == 8u) {
                        nir_instr *sins = nir_def_instr(s0);
                        if (sins && sins->type == nir_instr_type_alu) {
                            nir_alu_instr *narrow = nir_instr_as_alu(sins);
                            if (narrow->op == nir_op_u2u8 && narrow->def.num_components == 1u &&
                                is_scalar_alu_src(narrow, 0)) {
                                nir_def *x = narrow->src[0].src.ssa;
                                const uint64_t xm = bs_mask(x->bit_size);
                                const auto [zx, ox] = get_kb(x);
                                (void)ox;
                                if ((((~zx) & (~0xffULL)) & xm) == 0ULL) {
                                    nir_def *repl = nullptr;
                                    if (x->bit_size == bs) {
                                        repl = x;
                                    } else {
                                        b.cursor = nir_before_instr(&alu->instr);
                                        if (bs == 16u) repl = nir_u2u16(&b, x);
                                        else if (bs == 32u) repl = nir_u2u32(&b, x);
                                        else repl = nir_u2u64(&b, x);
                                        kb[repl] = {kz, ko};
                                    }
                                    nir_def_replace(&alu->def, repl);
                                    impl_progress = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }
    return any_progress;
}

void lower_ssbo_sub16_and_unaligned(nir_shader *nir) {
    nir_lower_mem_access_bit_sizes_options opts{};
    opts.callback = nm_ssbo_no8bit_size_align;
    opts.modes = nir_var_mem_ssbo;
    opts.may_lower_unaligned_stores_to_atomics = true;
    opts.cb_data = nullptr;
    const bool lowered = nir_lower_mem_access_bit_sizes(nir, &opts);
    // v339: air_to_nir.cpp's load_tp_u8 ALREADY emits 16-bit load_ssbo with
    // `(boff & ~1)` and `((boff & 1) << 3)` before reaching here, so
    // nir_lower_mem_access_bit_sizes returns false on SNL #05/#59/#65!
    // Always run scalarization + simplify_known_bits + CSE whenever ANY
    // load_ssbo is present so duplicate 16-bit loads merge and bit-shift
    // bloat (`shlm`/`shlg`/`and -2`/`shr 1`/`shl 3`) vanishes completely.
    bool has_ssbo_load = false;
    if (!lowered) {
        nir_foreach_function_impl (impl, nir) {
            nir_foreach_block (blk, impl) {
                nir_foreach_instr (ins, blk) {
                    if (ins->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(ins)->intrinsic == nir_intrinsic_load_ssbo) {
                        has_ssbo_load = true;
                        break;
                    }
                }
                if (has_ssbo_load) break;
            }
            if (has_ssbo_load) break;
        }
    }
    if (lowered || has_ssbo_load) {
        nir_lower_alu_to_scalar(nir, nullptr, nullptr);
        bool any = lowered;
        for (int iter = 0; iter < 4; ++iter) {
            bool prog = false;
            prog |= nir_opt_copy_prop(nir);
            prog |= nir_opt_constant_folding(nir);
            prog |= nir_opt_algebraic(nir);
            prog |= simplify_known_bits(nir);
            prog |= nir_opt_cse(nir);
            prog |= nir_opt_dce(nir);
            any |= prog;
            if (!prog) break;
        }
        if (any) {
            nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
        }
    }
}

bool has_illegal_8bit_or_unaligned_ssbo(const nir_shader *nir, std::string &detail) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                    const uint32_t bs = intr->def.bit_size;
                    const uint32_t bytes = intr->def.num_components * (bs / 8u);
                    const uint32_t al = nir_intrinsic_align(intr);
                    if (bs < 16u || (bytes & 1u) != 0u || al < 2u) {
                        detail = "internal compiler error: illegal sub-16-bit or align-1 load_ssbo survived lowering (bs=" +
                                 std::to_string(bs) + ", bytes=" + std::to_string(bytes) +
                                 ", align=" + std::to_string(al) + ")";
                        return true;
                    }
                } else if (intr->intrinsic == nir_intrinsic_store_ssbo) {
                    const uint32_t bs = intr->src[0].ssa->bit_size;
                    const uint32_t bytes = intr->num_components * (bs / 8u);
                    const uint32_t al = nir_intrinsic_align(intr);
                    if (bs < 16u || (bytes & 1u) != 0u || al < 2u) {
                        detail = "internal compiler error: illegal sub-16-bit or align-1 store_ssbo survived lowering (bs=" +
                                 std::to_string(bs) + ", bytes=" + std::to_string(bytes) +
                                 ", align=" + std::to_string(al) + ")";
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Metal (MSL / AIR) allows divergent indexing into bindless texture/sampler/image/buffer arrays
// without an explicit NonUniform annotation (unlike SPIR-V). Mesa ir3 only emits the hardware
// `.nonuniform` flag (IR3_INSTR_NONUNIF) when `tex->texture_non_uniform`, `tex->sampler_non_uniform`,
// or `ACCESS_NON_UNIFORM` is set in NIR. Without it, Adreno A7xx executes `.uniform.base2`
// fetches using a single lane's descriptor index (including stale GPR contents from inactive lanes
// inside divergent control flow), causing out-of-bounds descriptor table reads / SMMU faults.
void mark_nonuniform_bindless_accesses(nir_shader *nir) {
    for (int iter = 0; iter < 4; ++iter) {
        nir_divergence_analysis(nir);
        bool changed = false;

        nir_foreach_function_impl (impl, nir) {
            bool impl_changed = false;
            nir_foreach_block (block, impl) {
                nir_foreach_instr (instr, block) {
                    if (instr->type == nir_instr_type_tex) {
                        nir_tex_instr *tex = nir_instr_as_tex(instr);
                        for (unsigned i = 0; i < tex->num_srcs; ++i) {
                            const nir_tex_src &s = tex->src[i];
                            if (!s.src.ssa || !s.src.ssa->divergent) continue;
                            if ((s.src_type == nir_tex_src_texture_handle ||
                                 s.src_type == nir_tex_src_texture_2_handle ||
                                 s.src_type == nir_tex_src_texture_offset) &&
                                !tex->texture_non_uniform) {
                                tex->texture_non_uniform = true;
                                impl_changed = true;
                            } else if ((s.src_type == nir_tex_src_sampler_handle ||
                                        s.src_type == nir_tex_src_sampler_2_handle ||
                                        s.src_type == nir_tex_src_sampler_offset) &&
                                       !tex->sampler_non_uniform) {
                                tex->sampler_non_uniform = true;
                                impl_changed = true;
                            }
                        }
                    } else if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (!nir_intrinsic_has_access(intr)) continue;
                        const unsigned acc = static_cast<unsigned>(nir_intrinsic_access(intr));
                        if (acc & ACCESS_NON_UNIFORM) continue;

                        int rsrc_src = -1;
                        switch (intr->intrinsic) {
                            case nir_intrinsic_store_ssbo:
                                rsrc_src = 1;
                                break;
                            case nir_intrinsic_load_ubo:
                            case nir_intrinsic_load_ubo_vec4:
                            case nir_intrinsic_load_ssbo:
                            case nir_intrinsic_load_ssbo_ir3:
                            case nir_intrinsic_ssbo_atomic:
                            case nir_intrinsic_ssbo_atomic_swap:
                            case nir_intrinsic_get_ssbo_size:
                            case nir_intrinsic_bindless_image_load:
                            case nir_intrinsic_bindless_image_store:
                            case nir_intrinsic_bindless_image_atomic:
                            case nir_intrinsic_bindless_image_atomic_swap:
                            case nir_intrinsic_bindless_image_size:
                            case nir_intrinsic_bindless_image_samples:
                            case nir_intrinsic_bindless_image_samples_identical:
                            case nir_intrinsic_bindless_image_texel_address:
                                rsrc_src = 0;
                                break;
                            default:
                                break;
                        }
                        if (rsrc_src >= 0 && intr->src[rsrc_src].ssa &&
                            intr->src[rsrc_src].ssa->divergent) {
                            nir_intrinsic_set_access(
                                intr,
                                static_cast<enum gl_access_qualifier>(acc | ACCESS_NON_UNIFORM));
                            impl_changed = true;
                        }
                    }
                }
            }
            // What such an access returns differs between the lanes, which the analysis above did not know, and it runs
            // again only if its result is given up. A texture that is chosen by the content of another needs this.
            if (impl_changed) nir_progress(true, impl, nir_metadata_control_flow);
            changed |= impl_changed;
        }
        if (!changed) break;
    }
}

// Detect Adreno cat1 relative GPR mov (`mov-relgpr`: `r<a0.x+k>` src or DST_REL dst) in
// encoded 64-bit IR3 machine code (exact bit layout from Mesa ir3-cat1.xml:125-400).
bool ir3_bin_uses_relgpr_a0(const uint32_t *bin, uint32_t sizedwords) {
    if (!bin || sizedwords < 2u) return false;
    const uint32_t n_insns = sizedwords / 2u;
    for (uint32_t i = 0u; i < n_insns; ++i) {
        const uint64_t w = static_cast<uint64_t>(bin[i * 2u]) |
                           (static_cast<uint64_t>(bin[i * 2u + 1u]) << 32u);
        if (((w >> 61u) & 7u) != 1u) continue; // cat1 only
        if (((w >> 57u) & 3u) != 0u) continue; // mov/cov/mova only
        // mov-relgpr: bits[54:53]==00, bit 11==1, bit 10==0, bits[31:12]==0
        if (((w >> 53u) & 3u) == 0u && ((w >> 10u) & 0x3FFFFFu) == 2u) return true;
        // DST_REL (bit 49): relative dest r<a0.x+k>
        if (((w >> 49u) & 1u) != 0u) return true;
    }
    return false;
}

bool cf_list_has_loop(const struct exec_list *list) {
    foreach_list_typed (const nir_cf_node, node, node, list) {
        if (node->type == nir_cf_node_loop) {
            return true;
        }
        if (node->type == nir_cf_node_if) {
            const nir_if *nif = nir_cf_node_as_if(node);
            if (cf_list_has_loop(&nif->then_list) || cf_list_has_loop(&nif->else_list)) {
                return true;
            }
        }
    }
    return false;
}

bool shader_has_loop(const nir_shader *nir) {
    nir_foreach_function_impl (impl, nir) {
        if (cf_list_has_loop(&impl->body)) return true;
    }
    return false;
}

enum class NmLicmMode : uint8_t {
    None = 0,
    DomOnly = 1,
    EfuSpec = 2,
    FullSpec = 3,
};

bool is_nm_licm_safe_spec_scalar_alu(const nir_alu_instr *alu) {
    if (!alu || alu->def.num_components != 1u) return false;
    switch (alu->op) {
        case nir_op_idiv:
        case nir_op_udiv:
        case nir_op_imod:
        case nir_op_umod:
        case nir_op_irem:
        case nir_op_vec2:
        case nir_op_vec3:
        case nir_op_vec4:
        case nir_op_vec5:
        case nir_op_vec8:
        case nir_op_vec16:
            return false;
        default:
            return true;
    }
}

bool is_nm_licm_efu_op(nir_op op) {
    switch (op) {
        case nir_op_frcp:
        case nir_op_frsq:
        case nir_op_fsqrt:
        case nir_op_flog2:
        case nir_op_fexp2:
        case nir_op_fpow:
        case nir_op_fdiv:
        case nir_op_fsin:
        case nir_op_fcos:
            return true;
        default:
            return false;
    }
}

bool nm_licm_def_is_loop_inv_tree(nir_def *def, uint32_t pred_idx, uint32_t depth) {
    if (!def) return false;
    nir_instr *ins = nir_def_instr(def);
    if (!ins || !ins->block) return false;
    if (ins->block->index <= pred_idx) return true;
    if (ins->type == nir_instr_type_load_const || ins->type == nir_instr_type_undef) return true;
    if (depth >= 6u || ins->type != nir_instr_type_alu) return false;
    nir_alu_instr *alu = nir_instr_as_alu(ins);
    if (!is_nm_licm_safe_spec_scalar_alu(alu)) return false;
    const unsigned n = nir_op_infos[alu->op].num_inputs;
    for (unsigned i = 0u; i < n; ++i) {
        if (!nm_licm_def_is_loop_inv_tree(alu->src[i].src.ssa, pred_idx, depth + 1u)) {
            return false;
        }
    }
    return true;
}

bool nm_licm_feeds_inv_efu(nir_def *def, uint32_t pred_idx, uint32_t last_idx, uint32_t depth) {
    if (!def) return false;
    nir_instr *ins = nir_def_instr(def);
    if (ins && ins->type == nir_instr_type_alu && is_nm_licm_efu_op(nir_instr_as_alu(ins)->op)) {
        return true;
    }
    if (depth >= 6u) return false;
    nir_foreach_use (use_src, def) {
        if (nir_src_is_if(use_src)) continue;
        nir_instr *u_ins = nir_src_use_instr(use_src);
        if (!u_ins || !u_ins->block) continue;
        if (u_ins->block->index <= pred_idx || u_ins->block->index > last_idx) continue;
        if (u_ins->type != nir_instr_type_alu) continue;
        nir_alu_instr *u_alu = nir_instr_as_alu(u_ins);
        if (!is_nm_licm_safe_spec_scalar_alu(u_alu)) continue;
        const unsigned n = nir_op_infos[u_alu->op].num_inputs;
        bool all_inv = true;
        for (unsigned i = 0u; i < n; ++i) {
            if (!nm_licm_def_is_loop_inv_tree(u_alu->src[i].src.ssa, pred_idx, 0u)) {
                all_inv = false;
                break;
            }
        }
        if (!all_inv) continue;
        if (is_nm_licm_efu_op(u_alu->op) ||
            nm_licm_feeds_inv_efu(&u_alu->def, pred_idx, last_idx, depth + 1u)) {
            return true;
        }
    }
    return false;
}

bool nm_licm_filter_common(nir_instr *instr, nir_loop *loop, bool dominates_exit, NmLicmMode mode) {
    // Allow hoisting dominating static-offset UBO loads from constant descriptors (read-only,
    // bounds-checked by hardware) so uniform trig/math ops (e.g. ANGLE-Metal u_t in raymarch loops)
    // become loop-invariant and lift into the shader preamble. Never hoist SSBO/global/tex loads.
    if (instr->type == nir_instr_type_intrinsic) {
        if (!dominates_exit) return false;
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
        if (intr->intrinsic == nir_intrinsic_load_ubo ||
            intr->intrinsic == nir_intrinsic_load_ubo_vec4) {
            uint32_t slot = 0u;
            return extract_const_ssbo_slot(intr->src[0], slot) && nir_src_is_const(intr->src[1]);
        }
        return false;
    }
    if (instr->type != nir_instr_type_alu) return false;
    nir_alu_instr *alu = nir_instr_as_alu(instr);
    if (!dominates_exit) {
        if (mode == NmLicmMode::DomOnly || mode == NmLicmMode::None) return false;
        if (!is_nm_licm_safe_spec_scalar_alu(alu)) return false;
        if (mode == NmLicmMode::EfuSpec) {
            nir_block *pred_blk = nir_loop_predecessor_block(loop);
            nir_block *last_blk = nir_loop_last_block(loop);
            if (!pred_blk || !last_blk) return false;
            return nm_licm_feeds_inv_efu(&alu->def, pred_blk->index, last_blk->index, 0u);
        }
        return true;
    }
    return true;
}

bool nm_licm_filter_spec(nir_instr *instr, nir_loop *loop, bool dominates_exit) {
    return nm_licm_filter_common(instr, loop, dominates_exit, NmLicmMode::FullSpec);
}

bool nm_licm_filter_efu_spec(nir_instr *instr, nir_loop *loop, bool dominates_exit) {
    return nm_licm_filter_common(instr, loop, dominates_exit, NmLicmMode::EfuSpec);
}

bool nm_licm_filter_dom(nir_instr *instr, nir_loop *loop, bool dominates_exit) {
    return nm_licm_filter_common(instr, loop, dominates_exit, NmLicmMode::DomOnly);
}

bool run_nm_licm(nir_shader *nir, NmLicmMode mode) {
    if (!nir || mode == NmLicmMode::None || !shader_has_loop(nir)) return false;
    nir_opt_licm_filter_cb cb = nm_licm_filter_dom;
    if (mode == NmLicmMode::FullSpec) cb = nm_licm_filter_spec;
    else if (mode == NmLicmMode::EfuSpec) cb = nm_licm_filter_efu_spec;
    const bool progress = nir_opt_licm(nir, cb);
    if (progress) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
    return progress;
}

// v325: Prevent Mesa's ir3_nir_analyze_ubo_ranges from promoting dynamically-indexed
// load_ubo intrinsics into constant RAM (`c<a0.x + k>`), which emits `mova a0.x` +
// `(rpt4)nop` stalls and wave-wide constant-port replay on divergent indices (e.g.
// all 16 WLE GMEM6 PBR shaders had 14x mova a0.x + 26..42x (rpt)nop). Leaving dynamic
// load_ubo with range=~0u keeps static-offset loads in constant RAM via ldc.k while
// lowering truly dynamic UBO loads to pipelined `ldc` / `ldc.u` instructions.
void disable_dynamic_ubo_push(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_ENABLE_DYN_UBO_LDC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_DYN_UBO");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (!s_enable || !nir) return;

    auto infer_16b_align = [](auto &self, nir_def *d, uint32_t &out_off, int depth) -> bool {
        if (!d || depth > 6) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(ins);
            if (lc->def.bit_size == 32u) {
                out_off = static_cast<uint32_t>(lc->value[0].u32) & 15u;
                return true;
            }
            return false;
        }
        if (ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        switch (alu->op) {
            case nir_op_ishl:
                if (nir_src_is_const(alu->src[1].src) && nir_src_as_uint(alu->src[1].src) >= 4u) {
                    out_off = 0u;
                    return true;
                }
                return false;
            case nir_op_imul:
            case nir_op_imul24:
                for (unsigned k = 0; k < 2u; ++k) {
                    if (nir_src_is_const(alu->src[k].src) &&
                        (nir_src_as_uint(alu->src[k].src) & 15u) == 0u) {
                        out_off = 0u;
                        return true;
                    }
                }
                return false;
            case nir_op_iadd:
            case nir_op_ior: {
                uint32_t o0 = 0u, o1 = 0u;
                if (self(self, alu->src[0].src.ssa, o0, depth + 1) &&
                    self(self, alu->src[1].src.ssa, o1, depth + 1)) {
                    out_off = (alu->op == nir_op_iadd) ? ((o0 + o1) & 15u) : ((o0 | o1) & 15u);
                    return true;
                }
                return false;
            }
            case nir_op_imad24_ir3: {
                uint32_t c_off = 0u;
                bool mul16 = false;
                for (unsigned k = 0; k < 2u; ++k) {
                    if (nir_src_is_const(alu->src[k].src) &&
                        (nir_src_as_uint(alu->src[k].src) & 15u) == 0u) {
                        mul16 = true;
                    }
                }
                if (mul16 && self(self, alu->src[2].src.ssa, c_off, depth + 1)) {
                    out_off = c_off & 15u;
                    return true;
                }
                return false;
            }
            default:
                return false;
        }
    };

    uint32_t count = 0u;
    uint32_t tightened = 0u;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_ubo) continue;
                if (nir_src_is_const(intr->src[1])) continue;
                if (intr->def.bit_size != 32u) continue;
                const uint32_t cur_mul = nir_intrinsic_align_mul(intr);
                const uint32_t cur_off = nir_intrinsic_align_offset(intr);
                if ((cur_off & 3u) != 0u) continue;
                if (cur_mul < 16u) {
                    uint32_t inferred_off = 0u;
                    if (infer_16b_align(infer_16b_align, intr->src[1].ssa, inferred_off, 0) &&
                        (inferred_off & 3u) == 0u) {
                        nir_intrinsic_set_align(intr, 16u, inferred_off);
                        ++tightened;
                    }
                }
                if (nir_intrinsic_range(intr) != ~0u) {
                    nir_intrinsic_set_range(intr, ~0u);
                    ++count;
                }
            }
        }
    }
    if (s_log && count > 0u) {
        std::fprintf(stderr, "[NM-AIR] DYN-UBO-LDC stg=%u dyn_ubos=%u aligned16=%u\n",
                     static_cast<unsigned>(nir->info.stage), count, tightened);
    }
}

// v325: Fold duplicate EFU pairs computing both `sqrt(x)` and `rsq(x)` on the exact same
// SSA value `x` into `rsq(x)` + `x * rsq(x)` (guarded against `x == 0` unless `x > 0` is
// statically proven), trading a slow 1/4-rate EFU instruction for full-rate ALU.
void fold_sqrt_with_rsq(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_SQRT_RSQ_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_EFU_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable || !nir) return;

    auto is_const_pos = [](nir_def *d, bool strictly_pos) -> bool {
        if (!d) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return false;
        nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        double v = 0.0;
        if (lc->def.bit_size == 32u) v = lc->value[0].f32;
        else if (lc->def.bit_size == 16u) v = _mesa_half_to_float(lc->value[0].u16);
        else return false;
        return std::isfinite(v) && (strictly_pos ? (v > 0.0) : (v >= 0.0));
    };
    auto is_nonneg_float = [&](auto &self, nir_def *d, int depth) -> bool {
        if (!d || depth > 4) return false;
        if (is_const_pos(d, false)) return true;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        switch (a->op) {
            case nir_op_fabs:
                return true;
            case nir_op_fmul:
                return a->src[0].src.ssa == a->src[1].src.ssa &&
                       a->src[0].swizzle[0] == a->src[1].swizzle[0];
            case nir_op_fmax:
                return is_const_pos(a->src[0].src.ssa, false) || is_const_pos(a->src[1].src.ssa, false);
            case nir_op_fadd:
                return self(self, a->src[0].src.ssa, depth + 1) && self(self, a->src[1].src.ssa, depth + 1);
            case nir_op_ffma:
                return (a->src[0].src.ssa == a->src[1].src.ssa &&
                        a->src[0].swizzle[0] == a->src[1].swizzle[0]) &&
                       self(self, a->src[2].src.ssa, depth + 1);
            default:
                return false;
        }
    };
    auto is_strictly_pos_float = [&](nir_def *d) -> bool {
        if (!d) return false;
        if (is_const_pos(d, true)) return true;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (a->op == nir_op_fmax) {
            return is_const_pos(a->src[0].src.ssa, true) || is_const_pos(a->src[1].src.ssa, true);
        }
        if (a->op == nir_op_fadd) {
            return (is_const_pos(a->src[0].src.ssa, true) &&
                    is_nonneg_float(is_nonneg_float, a->src[1].src.ssa, 0)) ||
                   (is_const_pos(a->src[1].src.ssa, true) &&
                    is_nonneg_float(is_nonneg_float, a->src[0].src.ssa, 0));
        }
        if (a->op == nir_op_ffma) {
            return (a->src[0].src.ssa == a->src[1].src.ssa &&
                    a->src[0].swizzle[0] == a->src[1].swizzle[0]) &&
                   is_const_pos(a->src[2].src.ssa, true);
        }
        return false;
    };

    uint32_t folded_fast = 0u;
    uint32_t folded_guarded = 0u;
    nir_foreach_function_impl (impl, nir) {
        nir_metadata_require(impl, nir_metadata_dominance);
        // Key: (src_ssa, swizzle_comp, bit_size) -> list of scalar frsq instructions.
        struct RsqKey {
            nir_def *ssa;
            uint8_t comp;
            uint8_t bs;
            bool operator==(const RsqKey &o) const {
                return ssa == o.ssa && comp == o.comp && bs == o.bs;
            }
        };
        struct RsqKeyHash {
            size_t operator()(const RsqKey &k) const {
                return std::hash<const void *>()(k.ssa) ^ (static_cast<size_t>(k.comp) << 1) ^
                       (static_cast<size_t>(k.bs) << 5);
            }
        };
        std::unordered_map<RsqKey, std::vector<nir_alu_instr *>, RsqKeyHash> rsq_map;
        std::unordered_map<const nir_instr *, uint32_t> instr_ord;
        uint32_t ord = 0u;
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                instr_ord[instr] = ord++;
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_frsq) continue;
                if (alu->def.num_components != 1u ||
                    (alu->def.bit_size != 32u && alu->def.bit_size != 16u)) continue;
                RsqKey key{alu->src[0].src.ssa, alu->src[0].swizzle[0], static_cast<uint8_t>(alu->def.bit_size)};
                rsq_map[key].push_back(alu);
            }
        }
        if (rsq_map.empty()) continue;

        bool impl_progress = false;
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *sq = nir_instr_as_alu(instr);
                if (sq->op != nir_op_fsqrt || nir_alu_instr_is_exact(sq)) continue;
                if (sq->def.num_components != 1u ||
                    (sq->def.bit_size != 32u && sq->def.bit_size != 16u)) continue;
                RsqKey key{sq->src[0].src.ssa, sq->src[0].swizzle[0], static_cast<uint8_t>(sq->def.bit_size)};
                auto it = rsq_map.find(key);
                if (it == rsq_map.end()) continue;

                nir_alu_instr *best_rsq = nullptr;
                bool needs_move = false;
                for (nir_alu_instr *cand : it->second) {
                    if (cand->instr.block == block) {
                        best_rsq = cand;
                        needs_move = (instr_ord[&cand->instr] > instr_ord[&sq->instr]);
                        break;
                    }
                    if (nir_block_dominates(cand->instr.block, block)) {
                        best_rsq = cand;
                        needs_move = false;
                    }
                }
                if (!best_rsq) continue;

                if (needs_move) {
                    nir_instr_move(nir_before_instr(&sq->instr), &best_rsq->instr);
                    instr_ord[&best_rsq->instr] = instr_ord[&sq->instr] - 1u;
                }
                b.cursor = nir_before_instr(&sq->instr);
                nir_def *x = nir_channel(&b, sq->src[0].src.ssa, sq->src[0].swizzle[0]);
                nir_def *prod = nir_fmul(&b, x, &best_rsq->def);
                nir_def *rep = prod;
                if (sq->src[0].src.ssa->num_components == 1u && is_strictly_pos_float(sq->src[0].src.ssa)) {
                    ++folded_fast;
                } else {
                    nir_def *zero = nir_imm_floatN_t(&b, 0.0, sq->def.bit_size);
                    nir_def *pos = nir_flt(&b, zero, x);
                    rep = nir_bcsel(&b, pos, prod, zero);
                    ++folded_guarded;
                }
                nir_def_rewrite_uses(&sq->def, rep);
                nir_instr_remove(&sq->instr);
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (folded_fast + folded_guarded > 0u) {
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] SQRT-RSQ-FOLD stg=%u fast=%u guarded=%u\n",
                         static_cast<unsigned>(nir->info.stage), folded_fast, folded_guarded);
        }
    }
}

// v332: Fold duplicate EFU pairs computing both `rcp(x)` and `rcp(x * x)` on the same
// SSA value `x` into `inv_x = rcp(x)` + `inv_x * inv_x` (eliminating a slow 1/8-rate EFU
// instruction plus the dead `x * x` mul inside WLE GMEM6 point/spot light loops).
void fold_rcp_square(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_RCP_SQ_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_EFU_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable || !nir) return;

    uint32_t folded = 0u;
    nir_foreach_function_impl (impl, nir) {
        nir_metadata_require(impl, nir_metadata_dominance);
        struct RcpKey {
            nir_def *ssa;
            uint8_t comp;
            uint8_t bs;
            bool operator==(const RcpKey &o) const {
                return ssa == o.ssa && comp == o.comp && bs == o.bs;
            }
        };
        struct RcpKeyHash {
            size_t operator()(const RcpKey &k) const {
                return std::hash<const void *>()(k.ssa) ^ (static_cast<size_t>(k.comp) << 1) ^
                       (static_cast<size_t>(k.bs) << 5);
            }
        };
        std::unordered_map<RcpKey, std::vector<nir_alu_instr *>, RcpKeyHash> rcp_map;
        std::unordered_map<const nir_instr *, uint32_t> instr_ord;
        uint32_t ord = 0u;
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                instr_ord[instr] = ord++;
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_frcp) continue;
                if (alu->def.num_components != 1u ||
                    (alu->def.bit_size != 32u && alu->def.bit_size != 16u)) continue;
                RcpKey key{alu->src[0].src.ssa, alu->src[0].swizzle[0], static_cast<uint8_t>(alu->def.bit_size)};
                rcp_map[key].push_back(alu);
            }
        }
        if (rcp_map.empty()) continue;

        bool impl_progress = false;
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *rcp_sq = nir_instr_as_alu(instr);
                if (rcp_sq->op != nir_op_frcp || nir_alu_instr_is_exact(rcp_sq)) continue;
                if (rcp_sq->def.num_components != 1u ||
                    (rcp_sq->def.bit_size != 32u && rcp_sq->def.bit_size != 16u)) continue;

                nir_def *sq_def = rcp_sq->src[0].src.ssa;
                const uint8_t sq_comp = rcp_sq->src[0].swizzle[0];
                nir_instr *sq_ins = nir_def_instr(sq_def);
                if (!sq_ins || sq_ins->type != nir_instr_type_alu) continue;
                nir_alu_instr *mul = nir_instr_as_alu(sq_ins);
                if (mul->op != nir_op_fmul || mul->def.bit_size != rcp_sq->def.bit_size) continue;
                if (mul->src[0].src.ssa != mul->src[1].src.ssa ||
                    mul->src[0].swizzle[sq_comp] != mul->src[1].swizzle[sq_comp]) continue;

                RcpKey key{mul->src[0].src.ssa, mul->src[0].swizzle[sq_comp],
                           static_cast<uint8_t>(rcp_sq->def.bit_size)};
                auto it = rcp_map.find(key);
                if (it == rcp_map.end()) continue;

                nir_alu_instr *best_rcp = nullptr;
                bool needs_move = false;
                for (nir_alu_instr *cand : it->second) {
                    if (cand == rcp_sq) continue;
                    if (cand->instr.block == block) {
                        best_rcp = cand;
                        needs_move = (instr_ord[&cand->instr] > instr_ord[&rcp_sq->instr]);
                        break;
                    }
                    if (nir_block_dominates(cand->instr.block, block)) {
                        best_rcp = cand;
                        needs_move = false;
                    }
                }
                if (!best_rcp) continue;

                if (needs_move) {
                    nir_instr_move(nir_before_instr(&rcp_sq->instr), &best_rcp->instr);
                    instr_ord[&best_rcp->instr] = instr_ord[&rcp_sq->instr] - 1u;
                }
                b.cursor = nir_before_instr(&rcp_sq->instr);
                nir_def *rep = nir_fmul(&b, &best_rcp->def, &best_rcp->def);
                nir_def_rewrite_uses(&rcp_sq->def, rep);
                nir_instr_remove(&rcp_sq->instr);
                ++folded;
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (folded > 0u) {
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] RCP-SQ-FOLD stg=%u folded=%u\n",
                         static_cast<unsigned>(nir->info.stage), folded);
        }
    }
}

// Fold adjacent 1/8-rate SFU `exp2` products & quotients into a single `exp2`:
//   - `fmul(fexp2(a), fexp2(b))` -> `fexp2(fadd(a, b))` (saves 1 SFU exp2 + 1 fmul)
//   - `fdiv(fexp2(a), fexp2(b))` / `fmul(fexp2(a), frcp(fexp2(b)))` -> `fexp2(fsub(a, b))`
//     (saves 1 SFU exp2 + 1 SFU rcp + 1 fmul)
// Restricted to scalar FP16/FP32 non-exact ALU ops where the consumed `fexp2` (and optional `frcp`)
// have single uses, so we never increase SFU count or break exact IEEE semantics.
void fold_efu_exp_mul(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_EXP_MUL_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_EFU_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable || !nir) return;

    auto as_single_use_exp2 = [](nir_def *d, uint8_t swiz, uint8_t bs, bool allow_same) -> nir_alu_instr * {
        if (!d || d->num_components != 1u || d->bit_size != bs || swiz != 0u) return nullptr;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return nullptr;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op != nir_op_fexp2 || nir_alu_instr_is_exact(alu)) return nullptr;
        unsigned uses = 0u;
        nir_foreach_use_including_if (u, &alu->def) {
            (void)u;
            if (++uses > (allow_same ? 2u : 1u)) return nullptr;
        }
        return alu;
    };

    uint32_t folded_mul = 0u;
    uint32_t folded_div = 0u;
    uint32_t folded_log = 0u;
    uint32_t folded_rsq = 0u;
    auto as_single_use_log2 = [](nir_def *d, uint8_t swiz, uint8_t bs, bool allow_same) -> nir_alu_instr * {
        if (!d || d->num_components != 1u || d->bit_size != bs || swiz != 0u) return nullptr;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return nullptr;
        nir_alu_instr *alu = nir_instr_as_alu(ins);
        if (alu->op != nir_op_flog2 || nir_alu_instr_is_exact(alu)) return nullptr;
        unsigned uses = 0u;
        nir_foreach_use_including_if (u, &alu->def) {
            (void)u;
            if (++uses > (allow_same ? 2u : 1u)) return nullptr;
        }
        return alu;
    };
    nir_foreach_function_impl (impl, nir) {
        bool impl_progress = false;
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (nir_alu_instr_is_exact(alu) || alu->def.num_components != 1u) continue;
                const uint8_t bs = static_cast<uint8_t>(alu->def.bit_size);
                if (bs != 32u && bs != 16u) continue;

                if (alu->op == nir_op_frcp && alu->src[0].swizzle[0] == 0u) {
                    // SFU-pair elimination on frcp:
                    //   frcp(fsqrt(x)) -> frsq(x)         (2 SFUs -> 1 SFU)
                    //   frcp(frsq(x))  -> fsqrt(x)        (2 SFUs -> 1 SFU)
                    //   frcp(fexp2(x)) -> fexp2(fneg(x))  (2 SFUs -> 1 SFU)
                    nir_instr *ains = nir_def_instr(alu->src[0].src.ssa);
                    if (ains && ains->type == nir_instr_type_alu) {
                        nir_alu_instr *src_alu = nir_instr_as_alu(ains);
                        if (!nir_alu_instr_is_exact(src_alu) && src_alu->def.num_components == 1u &&
                            src_alu->def.bit_size == bs) {
                            nir_def *rep = nullptr;
                            b.cursor = nir_before_instr(&alu->instr);
                            if (src_alu->op == nir_op_fsqrt) {
                                nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                                rep = nir_frsq(&b, x);
                            } else if (src_alu->op == nir_op_frsq) {
                                nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                                rep = nir_fsqrt(&b, x);
                            } else if (src_alu->op == nir_op_fexp2) {
                                nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                                rep = nir_fexp2(&b, nir_fneg(&b, x));
                            }
                            if (rep) {
                                nir_def_rewrite_uses(&alu->def, rep);
                                nir_instr_remove(&alu->instr);
                                ++folded_div;
                                impl_progress = true;
                                continue;
                            }
                        }
                    }
                } else if (alu->op == nir_op_flog2 && alu->src[0].swizzle[0] == 0u) {
                    // SFU-pair elimination on flog2:
                    //   flog2(fexp2(x)) -> x                  (2 SFUs -> 0 SFUs)
                    //   flog2(frcp(x))  -> fneg(flog2(x))     (2 SFUs -> 1 SFU)
                    //   flog2(fsqrt(x)) -> fmul(flog2(x), 0.5)  (2 SFUs -> 1 SFU)
                    //   flog2(frsq(x))  -> fmul(flog2(x), -0.5) (2 SFUs -> 1 SFU)
                    nir_instr *ains = nir_def_instr(alu->src[0].src.ssa);
                    if (ains && ains->type == nir_instr_type_alu) {
                        nir_alu_instr *src_alu = nir_instr_as_alu(ains);
                        if (!nir_alu_instr_is_exact(src_alu) && src_alu->def.num_components == 1u &&
                            src_alu->def.bit_size == bs) {
                            nir_def *rep = nullptr;
                            b.cursor = nir_before_instr(&alu->instr);
                            if (src_alu->op == nir_op_fexp2) {
                                rep = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                            } else if (src_alu->op == nir_op_frcp) {
                                nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                                rep = nir_fneg(&b, nir_flog2(&b, x));
                            } else if (src_alu->op == nir_op_fsqrt) {
                                nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                                rep = nir_fmul(&b, nir_flog2(&b, x), nir_imm_floatN_t(&b, 0.5, bs));
                            } else if (src_alu->op == nir_op_frsq) {
                                nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                                rep = nir_fmul(&b, nir_flog2(&b, x), nir_imm_floatN_t(&b, -0.5, bs));
                            }
                            if (rep) {
                                nir_def_rewrite_uses(&alu->def, rep);
                                nir_instr_remove(&alu->instr);
                                ++folded_log;
                                impl_progress = true;
                                continue;
                            }
                        }
                    }
                } else if (alu->op == nir_op_fexp2 && alu->src[0].swizzle[0] == 0u) {
                    // fexp2(flog2(x)) -> x (2 SFUs -> 0 SFUs)
                    nir_instr *ains = nir_def_instr(alu->src[0].src.ssa);
                    if (ains && ains->type == nir_instr_type_alu) {
                        nir_alu_instr *src_alu = nir_instr_as_alu(ains);
                        if (src_alu->op == nir_op_flog2 && !nir_alu_instr_is_exact(src_alu) &&
                            src_alu->def.num_components == 1u && src_alu->def.bit_size == bs) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *x = nir_channel(&b, src_alu->src[0].src.ssa, src_alu->src[0].swizzle[0]);
                            nir_def_rewrite_uses(&alu->def, x);
                            nir_instr_remove(&alu->instr);
                            ++folded_mul;
                            impl_progress = true;
                            continue;
                        }
                    }
                } else if (alu->op == nir_op_fsqrt && alu->src[0].swizzle[0] == 0u) {
                    // fsqrt(fmul(x, x)) -> fabs(x) (1 SFU + 1 FMUL -> 0 SFUs)
                    nir_instr *ains = nir_def_instr(alu->src[0].src.ssa);
                    if (ains && ains->type == nir_instr_type_alu) {
                        nir_alu_instr *malu = nir_instr_as_alu(ains);
                        if (malu->op == nir_op_fmul && !nir_alu_instr_is_exact(malu) &&
                            malu->def.num_components == 1u && malu->def.bit_size == bs &&
                            malu->src[0].src.ssa == malu->src[1].src.ssa &&
                            malu->src[0].swizzle[0] == malu->src[1].swizzle[0]) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *x = nir_channel(&b, malu->src[0].src.ssa, malu->src[0].swizzle[0]);
                            nir_def_rewrite_uses(&alu->def, nir_fabs(&b, x));
                            nir_instr_remove(&alu->instr);
                            ++folded_rsq;
                            impl_progress = true;
                            continue;
                        }
                    }
                } else if (alu->op == nir_op_fadd) {
                    // fadd(flog2(a), flog2(b)) -> flog2(fmul(a, b)) (saves 1 SFU log2)
                    nir_def *s0 = alu->src[0].src.ssa;
                    nir_def *s1 = alu->src[1].src.ssa;
                    const uint8_t sw0 = alu->src[0].swizzle[0];
                    const uint8_t sw1 = alu->src[1].swizzle[0];
                    const bool same = (s0 == s1 && sw0 == sw1);
                    nir_alu_instr *l0 = as_single_use_log2(s0, sw0, bs, same);
                    nir_alu_instr *l1 = same ? l0 : as_single_use_log2(s1, sw1, bs, false);
                    if (l0 && l1) {
                        b.cursor = nir_before_instr(&alu->instr);
                        nir_def *a = nir_channel(&b, l0->src[0].src.ssa, l0->src[0].swizzle[0]);
                        nir_def *bb = nir_channel(&b, l1->src[0].src.ssa, l1->src[0].swizzle[0]);
                        nir_def *rep = nir_flog2(&b, nir_fmul(&b, a, bb));
                        nir_def_rewrite_uses(&alu->def, rep);
                        nir_instr_remove(&alu->instr);
                        ++folded_log;
                        impl_progress = true;
                        continue;
                    }
                } else if (alu->op == nir_op_frsq && alu->src[0].swizzle[0] == 0u) {
                    // frsq(fmul(x, x)) -> frcp(fabs(x)) (saves 1 fmul)
                    nir_def *arg = alu->src[0].src.ssa;
                    nir_instr *ains = nir_def_instr(arg);
                    if (ains && ains->type == nir_instr_type_alu) {
                        nir_alu_instr *malu = nir_instr_as_alu(ains);
                        if (malu->op == nir_op_fmul && !nir_alu_instr_is_exact(malu) &&
                            malu->def.num_components == 1u && malu->def.bit_size == bs &&
                            malu->src[0].src.ssa == malu->src[1].src.ssa &&
                            malu->src[0].swizzle[0] == malu->src[1].swizzle[0]) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *x = nir_channel(&b, malu->src[0].src.ssa, malu->src[0].swizzle[0]);
                            nir_def *rep = nir_frcp(&b, nir_fabs(&b, x));
                            nir_def_rewrite_uses(&alu->def, rep);
                            nir_instr_remove(&alu->instr);
                            ++folded_rsq;
                            impl_progress = true;
                            continue;
                        }
                    }
                } else if (alu->op == nir_op_fmul) {
                    nir_def *s0 = alu->src[0].src.ssa;
                    nir_def *s1 = alu->src[1].src.ssa;
                    const uint8_t sw0 = alu->src[0].swizzle[0];
                    const uint8_t sw1 = alu->src[1].swizzle[0];
                    const bool same = (s0 == s1 && sw0 == sw1);

                    // Case 1: fmul(fexp2(a), fexp2(b)) -> fexp2(fadd(a, b))
                    nir_alu_instr *e0 = as_single_use_exp2(s0, sw0, bs, same);
                    nir_alu_instr *e1 = same ? e0 : as_single_use_exp2(s1, sw1, bs, false);
                    if (e0 && e1) {
                        b.cursor = nir_before_instr(&alu->instr);
                        nir_def *a = nir_channel(&b, e0->src[0].src.ssa, e0->src[0].swizzle[0]);
                        nir_def *bb = nir_channel(&b, e1->src[0].src.ssa, e1->src[0].swizzle[0]);
                        nir_def *rep = nir_fexp2(&b, nir_fadd(&b, a, bb));
                        nir_def_rewrite_uses(&alu->def, rep);
                        nir_instr_remove(&alu->instr);
                        ++folded_mul;
                        impl_progress = true;
                        continue;
                    }

                    // Helper for single-use non-exact scalar SFU op matching (IR3-R2/R3/R4).
                    auto as_single_use_sfu = [](nir_def *d, uint8_t swiz, uint8_t bsz, nir_op want_op,
                                                bool allow_same) -> nir_alu_instr * {
                        if (!d || d->num_components != 1u || d->bit_size != bsz || swiz != 0u) return nullptr;
                        nir_instr *ins = nir_def_instr(d);
                        if (!ins || ins->type != nir_instr_type_alu) return nullptr;
                        nir_alu_instr *sa = nir_instr_as_alu(ins);
                        if (sa->op != want_op || nir_alu_instr_is_exact(sa)) return nullptr;
                        unsigned uses = 0u;
                        nir_foreach_use_including_if (u, &sa->def) {
                            (void)u;
                            if (++uses > (allow_same ? 2u : 1u)) return nullptr;
                        }
                        return sa;
                    };

                    // IR3-R2: fmul(frcp(a), frcp(b)) -> frcp(fmul(a, b)) (2 SFUs -> 1 SFU, distinct a != b)
                    if (!same) {
                        nir_alu_instr *r0 = as_single_use_sfu(s0, sw0, bs, nir_op_frcp, false);
                        nir_alu_instr *r1 = as_single_use_sfu(s1, sw1, bs, nir_op_frcp, false);
                        if (r0 && r1) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *a = nir_channel(&b, r0->src[0].src.ssa, r0->src[0].swizzle[0]);
                            nir_def *bb = nir_channel(&b, r1->src[0].src.ssa, r1->src[0].swizzle[0]);
                            nir_def *rep = nir_frcp(&b, nir_fmul(&b, a, bb));
                            nir_def_rewrite_uses(&alu->def, rep);
                            nir_instr_remove(&alu->instr);
                            ++folded_div;
                            impl_progress = true;
                            continue;
                        }
                    }

                    // IR3-R3 & IR3-R4: fsqrt/frsq product & self-square folding:
                    //   fmul(fsqrt(x), fsqrt(x)) -> x (1 SFU + 1 FMUL -> 0 ops, when single-use)
                    //   fmul(fsqrt(a), fsqrt(b)) -> fsqrt(fmul(a, b)) (2 SFUs -> 1 SFU)
                    //   fmul(frsq(x),  frsq(x))  -> frcp(x) (saves 1 FMUL when single-use)
                    //   fmul(frsq(a),  frsq(b))  -> frsq(fmul(a, b)) (2 SFUs -> 1 SFU)
                    {
                        nir_alu_instr *sq0 = as_single_use_sfu(s0, sw0, bs, nir_op_fsqrt, same);
                        nir_alu_instr *sq1 = same ? sq0 : as_single_use_sfu(s1, sw1, bs, nir_op_fsqrt, false);
                        if (sq0 && sq1) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *a = nir_channel(&b, sq0->src[0].src.ssa, sq0->src[0].swizzle[0]);
                            nir_def *rep = same
                                ? a
                                : nir_fsqrt(&b, nir_fmul(&b, a,
                                    nir_channel(&b, sq1->src[0].src.ssa, sq1->src[0].swizzle[0])));
                            nir_def_rewrite_uses(&alu->def, rep);
                            nir_instr_remove(&alu->instr);
                            ++folded_rsq;
                            impl_progress = true;
                            continue;
                        }
                        nir_alu_instr *rs0 = as_single_use_sfu(s0, sw0, bs, nir_op_frsq, same);
                        nir_alu_instr *rs1 = same ? rs0 : as_single_use_sfu(s1, sw1, bs, nir_op_frsq, false);
                        if (rs0 && rs1) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *a = nir_channel(&b, rs0->src[0].src.ssa, rs0->src[0].swizzle[0]);
                            nir_def *rep = same
                                ? nir_frcp(&b, a)
                                : nir_frsq(&b, nir_fmul(&b, a,
                                    nir_channel(&b, rs1->src[0].src.ssa, rs1->src[0].swizzle[0])));
                            nir_def_rewrite_uses(&alu->def, rep);
                            nir_instr_remove(&alu->instr);
                            ++folded_rsq;
                            impl_progress = true;
                            continue;
                        }
                    }

                    // Case 2: fmul(fexp2(a), frcp(fexp2(b))) -> fexp2(fsub(a, b))
                    for (int side = 0; side < 2; ++side) {
                        nir_def *num_def = (side == 0) ? s0 : s1;
                        uint8_t num_sw = (side == 0) ? sw0 : sw1;
                        nir_def *rcp_def = (side == 0) ? s1 : s0;
                        uint8_t rcp_sw = (side == 0) ? sw1 : sw0;
                        if (rcp_sw != 0u || rcp_def->num_components != 1u || rcp_def->bit_size != bs) continue;
                        nir_instr *rins = nir_def_instr(rcp_def);
                        if (!rins || rins->type != nir_instr_type_alu) continue;
                        nir_alu_instr *ralu = nir_instr_as_alu(rins);
                        if (ralu->op != nir_op_frcp || nir_alu_instr_is_exact(ralu)) continue;
                        unsigned ruses = 0u;
                        nir_foreach_use_including_if (u, &ralu->def) {
                            (void)u;
                            if (++ruses > 1u) break;
                        }
                        if (ruses != 1u) continue;
                        nir_alu_instr *ea = as_single_use_exp2(num_def, num_sw, bs, false);
                        nir_alu_instr *eb = as_single_use_exp2(ralu->src[0].src.ssa, ralu->src[0].swizzle[0], bs, false);
                        if (ea && eb && ea != eb) {
                            b.cursor = nir_before_instr(&alu->instr);
                            nir_def *a = nir_channel(&b, ea->src[0].src.ssa, ea->src[0].swizzle[0]);
                            nir_def *bb = nir_channel(&b, eb->src[0].src.ssa, eb->src[0].swizzle[0]);
                            nir_def *rep = nir_fexp2(&b, nir_fsub(&b, a, bb));
                            nir_def_rewrite_uses(&alu->def, rep);
                            nir_instr_remove(&alu->instr);
                            ++folded_div;
                            impl_progress = true;
                            break;
                        }
                    }
                } else if (alu->op == nir_op_fdiv) {
                    nir_alu_instr *ea = as_single_use_exp2(alu->src[0].src.ssa, alu->src[0].swizzle[0], bs, false);
                    nir_alu_instr *eb = as_single_use_exp2(alu->src[1].src.ssa, alu->src[1].swizzle[0], bs, false);
                    if (ea && eb && ea != eb) {
                        b.cursor = nir_before_instr(&alu->instr);
                        nir_def *a = nir_channel(&b, ea->src[0].src.ssa, ea->src[0].swizzle[0]);
                        nir_def *bb = nir_channel(&b, eb->src[0].src.ssa, eb->src[0].swizzle[0]);
                        nir_def *rep = nir_fexp2(&b, nir_fsub(&b, a, bb));
                        nir_def_rewrite_uses(&alu->def, rep);
                        nir_instr_remove(&alu->instr);
                        ++folded_div;
                        impl_progress = true;
                    }
                }
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (folded_mul + folded_div + folded_log + folded_rsq > 0u) {
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] EXP-MUL-FOLD stg=%u mul=%u div=%u log=%u rsq=%u\n",
                         static_cast<unsigned>(nir->info.stage), folded_mul, folded_div, folded_log, folded_rsq);
        }
    }
}

// v339: Exact 32-bit symbolic bit-permutation fold into hardware `bfrev.b` (`nir_op_bitfield_reverse`).
// WLE #05 (DeferredLighting, 12.56 ms/f = 36% of WLE) computes 8-tap Hammersley PCF shadows across
// 2 cascades using manual bit-swap trees (`shlm`/`shrm`/`andg`/`shlg`/`shrg`) whenever LLVM
// constant-folded an ORed tap index (`idx | 16..112`) and broke bitreverse recognition (~200 wasted
// ALU insns per pixel). Tracking exact per-bit symbolic origin {Zero, One, Def(src,k), NotDef(src,k)}
// collapses any single-root bit-reversal DAG into `(bfrev(src) [shift] ^ xor) & and | or` (100%
// bit-exact for all 2^32 inputs), then CSE merges shared `bfrev(src)` across shadow taps.
void fold_bit_permutations_to_bfrev(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_BITREV_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    enum class SymKind : uint8_t { Zero, One, Def, NotDef, Unknown };
    struct SymBit {
        SymKind kind = SymKind::Unknown;
        nir_def *def = nullptr;
        uint8_t bit = 0u;
    };
    struct SymWord {
        uint8_t bs = 0u;
        SymBit b[32]{};
    };

    auto is_scalar_src = [](const nir_alu_instr *alu, unsigned idx) -> bool {
        return alu->src[idx].src.ssa->num_components == 1u && alu->src[idx].swizzle[0] == 0u;
    };
    auto get_const_u32 = [](nir_def *d, uint32_t &out) -> bool {
        if (!d || d->num_components != 1u || d->bit_size > 32u) return false;
        nir_src s = nir_src_for_ssa(d);
        if (!nir_src_is_const(s)) return false;
        out = static_cast<uint32_t>(nir_src_as_uint(s));
        return true;
    };
    auto invert_bit = [](const SymBit &x) -> SymBit {
        SymBit r = x;
        if (x.kind == SymKind::Zero) r.kind = SymKind::One;
        else if (x.kind == SymKind::One) r.kind = SymKind::Zero;
        else if (x.kind == SymKind::Def) r.kind = SymKind::NotDef;
        else if (x.kind == SymKind::NotDef) r.kind = SymKind::Def;
        return r;
    };
    auto same_bit = [](const SymBit &a, const SymBit &b) -> bool {
        return a.kind == b.kind && a.def == b.def && a.bit == b.bit;
    };
    auto comp_bit = [](const SymBit &a, const SymBit &b) -> bool {
        return a.def != nullptr && a.def == b.def && a.bit == b.bit &&
               ((a.kind == SymKind::Def && b.kind == SymKind::NotDef) ||
                (a.kind == SymKind::NotDef && b.kind == SymKind::Def));
    };

    uint32_t folded = 0u;

    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        std::unordered_map<nir_def *, SymWord> sym;
        bool impl_progress = false;

        auto get_sym = [&](nir_def *d) -> SymWord {
            auto it = sym.find(d);
            if (it != sym.end()) return it->second;
            SymWord w{};
            w.bs = static_cast<uint8_t>(d->bit_size);
            uint32_t cval = 0u;
            if (get_const_u32(d, cval)) {
                for (unsigned i = 0u; i < w.bs; ++i) {
                    w.b[i].kind = ((cval >> i) & 1u) ? SymKind::One : SymKind::Zero;
                }
            } else {
                for (unsigned i = 0u; i < w.bs; ++i) {
                    w.b[i] = {SymKind::Def, d, static_cast<uint8_t>(i)};
                }
            }
            return w;
        };

        auto count_ops_to_root = [&](nir_def *start, nir_def *root, bool &reached) -> unsigned {
            reached = false;
            nir_def *vis[64];
            nir_def *stk[64];
            unsigned nvis = 0u;
            unsigned nstk = 0u;
            unsigned ops = 0u;
            stk[nstk++] = start;
            while (nstk > 0u) {
                nir_def *cur = stk[--nstk];
                if (!cur) continue;
                if (cur == root) {
                    reached = true;
                    continue;
                }
                bool seen = false;
                for (unsigned i = 0u; i < nvis; ++i) {
                    if (vis[i] == cur) {
                        seen = true;
                        break;
                    }
                }
                if (seen) continue;
                if (nvis >= 64u) return 64u;
                vis[nvis++] = cur;
                nir_instr *ins = nir_def_instr(cur);
                if (!ins || ins->type != nir_instr_type_alu) continue;
                if (sym.find(cur) == sym.end()) continue;
                ++ops;
                nir_alu_instr *a = nir_instr_as_alu(ins);
                const unsigned nsrc = nir_op_infos[a->op].num_inputs;
                for (unsigned i = 0u; i < nsrc; ++i) {
                    nir_def *sd = a->src[i].src.ssa;
                    if (!sd) continue;
                    nir_instr *sins = nir_def_instr(sd);
                    if (sins && sins->type == nir_instr_type_load_const) continue;
                    if (nstk < 64u) stk[nstk++] = sd;
                }
            }
            return ops;
        };

        struct RevCand {
            nir_alu_instr *alu = nullptr;
            nir_def *root = nullptr;
            int sum_s = 0;
            uint32_t xor_mask = 0u;
            uint32_t and_mask = 0xFFFFFFFFu;
            uint32_t or_mask = 0u;
        };
        std::vector<nir_alu_instr *> all_sym_alus;
        std::vector<RevCand> cands;
        std::unordered_set<nir_def *> is_cand;

        // Pass 1: compute symbolic bit maps across the entire function and collect valid
        // candidates without mutating NIR (prevents early folding of intermediate nodes like
        // WLE #05's sum_s=3 before the final shl 24!).
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                const unsigned bs = alu->def.bit_size;
                if (alu->def.num_components != 1u || (bs != 8u && bs != 16u && bs != 32u)) continue;

                SymWord out{};
                out.bs = static_cast<uint8_t>(bs);
                bool handled = true;

                switch (alu->op) {
                    case nir_op_mov:
                        if (is_scalar_src(alu, 0)) {
                            out = get_sym(alu->src[0].src.ssa);
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_inot:
                        if (is_scalar_src(alu, 0)) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) out.b[i] = invert_bit(s0.b[i]);
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_iand:
                        if (is_scalar_src(alu, 0) && is_scalar_src(alu, 1)) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            const SymWord s1 = get_sym(alu->src[1].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                const SymBit &a = s0.b[i];
                                const SymBit &c = s1.b[i];
                                if (a.kind == SymKind::Zero || c.kind == SymKind::Zero) {
                                    out.b[i].kind = SymKind::Zero;
                                } else if (a.kind == SymKind::One) {
                                    out.b[i] = c;
                                } else if (c.kind == SymKind::One) {
                                    out.b[i] = a;
                                } else if (same_bit(a, c)) {
                                    out.b[i] = a;
                                } else if (comp_bit(a, c)) {
                                    out.b[i].kind = SymKind::Zero;
                                } else {
                                    out.b[i].kind = SymKind::Unknown;
                                }
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_ior:
                        if (is_scalar_src(alu, 0) && is_scalar_src(alu, 1)) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            const SymWord s1 = get_sym(alu->src[1].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                const SymBit &a = s0.b[i];
                                const SymBit &c = s1.b[i];
                                if (a.kind == SymKind::One || c.kind == SymKind::One) {
                                    out.b[i].kind = SymKind::One;
                                } else if (a.kind == SymKind::Zero) {
                                    out.b[i] = c;
                                } else if (c.kind == SymKind::Zero) {
                                    out.b[i] = a;
                                } else if (same_bit(a, c)) {
                                    out.b[i] = a;
                                } else if (comp_bit(a, c)) {
                                    out.b[i].kind = SymKind::One;
                                } else {
                                    out.b[i].kind = SymKind::Unknown;
                                }
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_ixor:
                        if (is_scalar_src(alu, 0) && is_scalar_src(alu, 1)) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            const SymWord s1 = get_sym(alu->src[1].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                const SymBit &a = s0.b[i];
                                const SymBit &c = s1.b[i];
                                if (a.kind == SymKind::Zero) {
                                    out.b[i] = c;
                                } else if (c.kind == SymKind::Zero) {
                                    out.b[i] = a;
                                } else if (a.kind == SymKind::One) {
                                    out.b[i] = invert_bit(c);
                                } else if (c.kind == SymKind::One) {
                                    out.b[i] = invert_bit(a);
                                } else if (same_bit(a, c)) {
                                    out.b[i].kind = SymKind::Zero;
                                } else if (comp_bit(a, c)) {
                                    out.b[i].kind = SymKind::One;
                                } else {
                                    out.b[i].kind = SymKind::Unknown;
                                }
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_ishl:
                    case nir_op_ushr:
                    case nir_op_ishr: {
                        uint32_t sh = 0u;
                        if (is_scalar_src(alu, 0) && is_scalar_src(alu, 1) &&
                            get_const_u32(alu->src[1].src.ssa, sh)) {
                            sh &= (bs - 1u);
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                if (alu->op == nir_op_ishl) {
                                    out.b[i] = (i >= sh) ? s0.b[i - sh] : SymBit{SymKind::Zero, nullptr, 0u};
                                } else if (alu->op == nir_op_ushr) {
                                    out.b[i] = (i + sh < bs) ? s0.b[i + sh] : SymBit{SymKind::Zero, nullptr, 0u};
                                } else {
                                    out.b[i] = (i + sh < bs) ? s0.b[i + sh] : s0.b[bs - 1u];
                                }
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    }
                    case nir_op_bitfield_reverse:
                        if (is_scalar_src(alu, 0)) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) out.b[i] = s0.b[bs - 1u - i];
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_u2u8:
                    case nir_op_u2u16:
                    case nir_op_u2u32:
                        if (is_scalar_src(alu, 0) && alu->src[0].src.ssa->bit_size <= 32u) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                out.b[i] = (i < s0.bs) ? s0.b[i] : SymBit{SymKind::Zero, nullptr, 0u};
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_i2i8:
                    case nir_op_i2i16:
                    case nir_op_i2i32:
                        if (is_scalar_src(alu, 0) && alu->src[0].src.ssa->bit_size <= 32u) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                out.b[i] = (i < s0.bs) ? s0.b[i] : s0.b[s0.bs - 1u];
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    case nir_op_ubitfield_extract: {
                        uint32_t off = 0u, bits = 0u;
                        if (is_scalar_src(alu, 0) && is_scalar_src(alu, 1) && is_scalar_src(alu, 2) &&
                            get_const_u32(alu->src[1].src.ssa, off) &&
                            get_const_u32(alu->src[2].src.ssa, bits)) {
                            const SymWord s0 = get_sym(alu->src[0].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                out.b[i] = (i < bits && i + off < bs)
                                    ? s0.b[i + off]
                                    : SymBit{SymKind::Zero, nullptr, 0u};
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    }
                    case nir_op_bfi: {
                        uint32_t mask = 0u;
                        if (is_scalar_src(alu, 0) && is_scalar_src(alu, 1) && is_scalar_src(alu, 2) &&
                            get_const_u32(alu->src[0].src.ssa, mask)) {
                            const SymWord s1 = get_sym(alu->src[1].src.ssa);
                            const SymWord s2 = get_sym(alu->src[2].src.ssa);
                            for (unsigned i = 0u; i < bs; ++i) {
                                out.b[i] = ((mask >> i) & 1u) ? s1.b[i] : s2.b[i];
                            }
                        } else {
                            handled = false;
                        }
                        break;
                    }
                    default:
                        handled = false;
                        break;
                }
                if (!handled) continue;

                // If bits originate from >1 distinct SSA root (e.g. `((y<<2)&12) | (x&3)`),
                // normalize this def into a fresh single-root leaf while preserving known Zero/One bits!
                nir_def *root = nullptr;
                bool multi_root = false;
                bool has_unknown = false;
                for (unsigned i = 0u; i < bs; ++i) {
                    if (out.b[i].kind == SymKind::Unknown) {
                        has_unknown = true;
                    } else if (out.b[i].kind == SymKind::Def || out.b[i].kind == SymKind::NotDef) {
                        if (!root) root = out.b[i].def;
                        else if (root != out.b[i].def) multi_root = true;
                    }
                }
                if (multi_root) {
                    for (unsigned i = 0u; i < bs; ++i) {
                        if (out.b[i].kind != SymKind::Zero && out.b[i].kind != SymKind::One) {
                            out.b[i] = {SymKind::Def, &alu->def, static_cast<uint8_t>(i)};
                        }
                    }
                    sym[&alu->def] = out;
                    all_sym_alus.push_back(alu);
                    continue;
                }

                sym[&alu->def] = out;
                all_sym_alus.push_back(alu);

                // Candidate check: 32-bit exact bit-reversal of a single 32-bit root `root`.
                if (bs != 32u || has_unknown || !root || root == &alu->def || root->bit_size != 32u) {
                    continue;
                }
                int sum_s = -1;
                unsigned rev_bits = 0u;
                bool ok_rev = true;
                for (unsigned j = 0u; j < 32u; ++j) {
                    if (out.b[j].kind == SymKind::Def || out.b[j].kind == SymKind::NotDef) {
                        const int s = static_cast<int>(j) + static_cast<int>(out.b[j].bit);
                        if (sum_s < 0) sum_s = s;
                        else if (sum_s != s) {
                            ok_rev = false;
                            break;
                        }
                        ++rev_bits;
                    }
                }
                if (!ok_rev || rev_bits < 2u || sum_s < 0 || sum_s > 62) continue;

                // Verify exact match against `bfrev(root)` (+ optional shift) + disjoint xor/and/or masks.
                const SymWord root_w = get_sym(root);
                SymWord cur_w{};
                cur_w.bs = 32u;
                for (unsigned j = 0u; j < 32u; ++j) {
                    const int src_bit = sum_s - static_cast<int>(j);
                    if (src_bit < 0 || src_bit >= 32) {
                        cur_w.b[j] = {SymKind::Zero, nullptr, 0u};
                    } else {
                        cur_w.b[j] = root_w.b[src_bit];
                    }
                }

                uint32_t xor_mask = 0u;
                uint32_t and_mask = 0xFFFFFFFFu;
                uint32_t or_mask = 0u;
                bool exact_ok = true;
                for (unsigned j = 0u; j < 32u; ++j) {
                    const SymBit &tgt = out.b[j];
                    const SymBit &cur = cur_w.b[j];
                    if (tgt.kind == SymKind::Def) {
                        if (cur.kind != SymKind::Def || cur.def != root || cur.bit != tgt.bit) {
                            exact_ok = false;
                            break;
                        }
                    } else if (tgt.kind == SymKind::NotDef) {
                        if (cur.kind != SymKind::Def || cur.def != root || cur.bit != tgt.bit) {
                            exact_ok = false;
                            break;
                        }
                        xor_mask |= (1u << j);
                    } else if (tgt.kind == SymKind::Zero) {
                        if (cur.kind != SymKind::Zero) {
                            and_mask &= ~(1u << j);
                        }
                    } else if (tgt.kind == SymKind::One) {
                        if (cur.kind != SymKind::One) {
                            or_mask |= (1u << j);
                        }
                    } else {
                        exact_ok = false;
                        break;
                    }
                }
                if (!exact_ok) continue;

                const unsigned synth_ops =
                    1u + (sum_s != 31 ? 1u : 0u) + (xor_mask != 0u ? 1u : 0u) +
                    (and_mask != 0xFFFFFFFFu ? 1u : 0u) + (or_mask != 0u ? 1u : 0u);
                bool reached_root = false;
                const unsigned orig_ops = count_ops_to_root(&alu->def, root, reached_root);
                if (!reached_root || orig_ops < synth_ops + 2u) continue;

                cands.push_back(RevCand{alu, root, sum_s, xor_mask, and_mask, or_mask});
                is_cand.insert(&alu->def);
            }
        }

        // Bottom-up coverage check: skip any intermediate candidate whose EVERY user
        // transitively feeds only valid outer RevCandidates, so we fold only maximal roots.
        std::unordered_set<nir_def *> covered;
        for (size_t idx = all_sym_alus.size(); idx > 0u; --idx) {
            nir_def *d = &all_sym_alus[idx - 1u]->def;
            bool has_use = false;
            bool all_outer = true;
            nir_foreach_use_including_if (u, d) {
                has_use = true;
                if (nir_src_is_if(u)) {
                    all_outer = false;
                    break;
                }
                nir_instr *parent = nir_src_use_instr(u);
                if (!parent || parent->type != nir_instr_type_alu) {
                    all_outer = false;
                    break;
                }
                nir_def *pdef = &nir_instr_as_alu(parent)->def;
                if (!is_cand.count(pdef) && !covered.count(pdef)) {
                    all_outer = false;
                    break;
                }
            }
            if (has_use && all_outer) {
                covered.insert(d);
            }
        }

        // Pass 2: fold only maximal (uncovered) candidates.
        for (const RevCand &c : cands) {
            if (covered.count(&c.alu->def)) continue;
            b.cursor = nir_before_instr(&c.alu->instr);
            nir_def *r = nir_bitfield_reverse(&b, c.root);
            if (c.sum_s < 31) {
                r = nir_ushr_imm(&b, r, static_cast<unsigned>(31 - c.sum_s));
            } else if (c.sum_s > 31) {
                r = nir_ishl_imm(&b, r, static_cast<unsigned>(c.sum_s - 31));
            }
            if (c.xor_mask != 0u) {
                r = nir_ixor(&b, r, nir_imm_int(&b, static_cast<int>(c.xor_mask)));
            }
            if (c.and_mask != 0xFFFFFFFFu) {
                r = nir_iand_imm(&b, r, c.and_mask);
            }
            if (c.or_mask != 0u) {
                r = nir_ior_imm(&b, r, c.or_mask);
            }
            nir_def_replace(&c.alu->def, r);
            ++folded;
            impl_progress = true;
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }

    if (folded > 0u) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] BITREV-FOLD stg=%u folded=%u\n",
                         static_cast<unsigned>(nir->info.stage), folded);
        }
    }
}

// v339: Fold exact half-integer / small-integer `exp2(e * log2(x))` pow patterns into
// native sqrt/rsq/mul sequences, collapse `1 / (K * x * sqrt(x))` (including through
// single-use constant-fallback bcsel, e.g. SNL #09 VolSkyCS Henyey-Greenstein phase
// function `1 / (4*pi * (1+g^2-2g*cos)^1.5)`) into a single `rsq` + 2 muls (3 EFU -> 1 EFU!),
// and normalize `fmul(fneg(a), a)` -> `fneg(fmul(a, a))` for CSE.
void fold_half_integer_pow(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_HALF_INT_POW");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_scalar_fp = [](const nir_def *d) -> bool {
        return d && d->num_components == 1u && (d->bit_size == 16u || d->bit_size == 32u);
    };
    auto get_fp_const = [&](nir_def *d, double &out) -> bool {
        if (!is_scalar_fp(d)) return false;
        nir_src s = nir_src_for_ssa(d);
        if (!nir_src_is_const(s)) return false;
        out = nir_src_as_float(s);
        return std::isfinite(out);
    };
    auto get_fp_const_any = [&](nir_def *d, double &out) -> bool {
        if (!is_scalar_fp(d)) return false;
        nir_src s = nir_src_for_ssa(d);
        if (!nir_src_is_const(s)) return false;
        out = nir_src_as_float(s);
        return true;
    };
    auto same_val_or_fabs = [](nir_def *a, nir_def *b) -> bool {
        if (a == b) return true;
        if (!a || !b || a->bit_size != b->bit_size) return false;
        nir_instr *ia = nir_def_instr(a);
        nir_instr *ib = nir_def_instr(b);
        if (ia && ib && ia->type == nir_instr_type_alu && ib->type == nir_instr_type_alu) {
            nir_alu_instr *aa = nir_instr_as_alu(ia);
            nir_alu_instr *ab = nir_instr_as_alu(ib);
            if (aa->op == nir_op_fabs && ab->op == nir_op_fabs &&
                aa->src[0].swizzle[0] == 0u && ab->src[0].swizzle[0] == 0u &&
                aa->src[0].src.ssa == ab->src[0].src.ssa) {
                return true;
            }
        }
        return false;
    };
    auto has_single_use = [](const nir_def *d) -> bool {
        unsigned cnt = 0u;
        nir_foreach_use_including_if (u, d) {
            (void)u;
            if (++cnt > 1u) return false;
        }
        return cnt == 1u;
    };

    uint32_t pow_folded = 0u;
    uint32_t rcp_pow_folded = 0u;
    uint32_t neg_sq_folded = 0u;

    // Pass 1 across all impls: fold `fexp2(fmul(flog2(x), const_e))` and `fmul(fneg(a), a)`.
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        bool impl_progress = false;

        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                const unsigned bs = alu->def.bit_size;
                if (!is_scalar_fp(&alu->def) || nir_alu_instr_is_exact(alu)) continue;

                if (alu->op == nir_op_fmul &&
                    is_scalar_fp(alu->src[0].src.ssa) && is_scalar_fp(alu->src[1].src.ssa) &&
                    alu->src[0].swizzle[0] == 0u && alu->src[1].swizzle[0] == 0u) {
                    nir_def *s0 = alu->src[0].src.ssa;
                    nir_def *s1 = alu->src[1].src.ssa;
                    nir_instr *i0 = nir_def_instr(s0);
                    nir_instr *i1 = nir_def_instr(s1);
                    nir_def *base = nullptr;
                    if (i0 && i0->type == nir_instr_type_alu &&
                        nir_instr_as_alu(i0)->op == nir_op_fneg &&
                        nir_instr_as_alu(i0)->src[0].src.ssa == s1 &&
                        nir_instr_as_alu(i0)->src[0].swizzle[0] == 0u) {
                        base = s1;
                    } else if (i1 && i1->type == nir_instr_type_alu &&
                               nir_instr_as_alu(i1)->op == nir_op_fneg &&
                               nir_instr_as_alu(i1)->src[0].src.ssa == s0 &&
                               nir_instr_as_alu(i1)->src[0].swizzle[0] == 0u) {
                        base = s0;
                    }
                    if (base) {
                        b.cursor = nir_before_instr(&alu->instr);
                        nir_def *rep = nir_fneg(&b, nir_fmul(&b, base, base));
                        nir_def_replace(&alu->def, rep);
                        ++neg_sq_folded;
                        impl_progress = true;
                        continue;
                    }
                }

                if (alu->op != nir_op_fexp2 || alu->src[0].swizzle[0] != 0u) continue;
                nir_def *arg = alu->src[0].src.ssa;
                if (!is_scalar_fp(arg) || arg->bit_size != bs) continue;
                nir_instr *ains = nir_def_instr(arg);
                if (!ains || ains->type != nir_instr_type_alu) continue;
                nir_alu_instr *mul = nir_instr_as_alu(ains);
                if (mul->op != nir_op_fmul || mul->def.num_components != 1u ||
                    mul->src[0].swizzle[0] != 0u || mul->src[1].swizzle[0] != 0u) continue;

                double exp_c = 0.0;
                nir_def *log_def = nullptr;
                if (get_fp_const(mul->src[0].src.ssa, exp_c)) {
                    log_def = mul->src[1].src.ssa;
                } else if (get_fp_const(mul->src[1].src.ssa, exp_c)) {
                    log_def = mul->src[0].src.ssa;
                }
                if (!log_def || !is_scalar_fp(log_def) || log_def->bit_size != bs) continue;
                nir_instr *lins = nir_def_instr(log_def);
                if (!lins || lins->type != nir_instr_type_alu) continue;
                nir_alu_instr *log2_alu = nir_instr_as_alu(lins);
                if (log2_alu->op != nir_op_flog2 || log2_alu->def.num_components != 1u ||
                    log2_alu->src[0].swizzle[0] != 0u) continue;
                nir_def *x = log2_alu->src[0].src.ssa;
                if (!is_scalar_fp(x) || x->bit_size != bs) continue;

                nir_def *rep = nullptr;
                b.cursor = nir_before_instr(&alu->instr);
                if (exp_c == 0.0) {
                    rep = nir_imm_floatN_t(&b, 1.0, bs);
                } else if (exp_c == 1.0) {
                    rep = x;
                } else if (exp_c == -1.0) {
                    rep = nir_frcp(&b, x);
                } else if (exp_c == 0.5) {
                    rep = nir_fsqrt(&b, x);
                } else if (exp_c == -0.5) {
                    rep = nir_frsq(&b, x);
                } else if (exp_c == 1.5) {
                    rep = nir_fmul(&b, x, nir_fsqrt(&b, x));
                } else if (exp_c == -1.5) {
                    nir_def *r = nir_frsq(&b, x);
                    rep = nir_fmul(&b, nir_fmul(&b, r, r), r);
                } else if (exp_c == 2.0) {
                    rep = nir_fmul(&b, x, x);
                } else if (exp_c == -2.0) {
                    nir_def *r = nir_frcp(&b, x);
                    rep = nir_fmul(&b, r, r);
                } else if (exp_c == 2.5) {
                    rep = nir_fmul(&b, nir_fmul(&b, x, x), nir_fsqrt(&b, x));
                } else if (exp_c == -2.5) {
                    nir_def *r = nir_frsq(&b, x);
                    nir_def *r2 = nir_fmul(&b, r, r);
                    rep = nir_fmul(&b, nir_fmul(&b, r2, r2), r);
                } else if (exp_c == 3.0) {
                    rep = nir_fmul(&b, nir_fmul(&b, x, x), x);
                } else if (exp_c == -3.0) {
                    nir_def *r = nir_frcp(&b, x);
                    rep = nir_fmul(&b, nir_fmul(&b, r, r), r);
                } else if (exp_c == 3.5) {
                    nir_def *x2 = nir_fmul(&b, x, x);
                    rep = nir_fmul(&b, nir_fmul(&b, x2, x), nir_fsqrt(&b, x));
                } else if (exp_c == 4.0) {
                    nir_def *x2 = nir_fmul(&b, x, x);
                    rep = nir_fmul(&b, x2, x2);
                } else if (exp_c == -4.0) {
                    nir_def *r = nir_frcp(&b, x);
                    nir_def *r2 = nir_fmul(&b, r, r);
                    rep = nir_fmul(&b, r2, r2);
                } else if ((exp_c >= 5.0 && exp_c <= 128.0 && exp_c == std::floor(exp_c)) ||
                           (exp_c <= -5.0 && exp_c >= -128.0 && exp_c == std::ceil(exp_c))) {
                    const bool is_neg = (exp_c < 0.0);
                    const uint32_t n = static_cast<uint32_t>(is_neg ? -exp_c : exp_c);
                    const uint32_t muls = (31u - static_cast<uint32_t>(__builtin_clz(n))) +
                                          static_cast<uint32_t>(__builtin_popcount(n)) - 1u;
                    if (muls <= 7u) {
                        nir_def *base = is_neg ? nir_frcp(&b, x) : x;
                        nir_def *acc = nullptr;
                        uint32_t rem = n;
                        while (rem > 0u) {
                            if (rem & 1u) {
                                acc = acc ? nir_fmul(&b, acc, base) : base;
                            }
                            rem >>= 1u;
                            if (rem > 0u) {
                                base = nir_fmul(&b, base, base);
                            }
                        }
                        rep = acc;
                    }
                }
                if (rep) {
                    nir_def_replace(&alu->def, rep);
                    ++pow_folded;
                    impl_progress = true;
                }
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }

    // CSE between Pass 1 and Pass 2 so duplicate `fabs(x)` / `fmul(a, a)` merge cleanly.
    if (pow_folded + neg_sq_folded > 0u) {
        nir_opt_cse(nir);
    }

    // Pass 2: fold `frcp`/`fdiv` over `K * x * sqrt(x)` (all 4 parenthesizations, including
    // `(K * x) * sqrt(x)` and through single-use `bcsel(cond, c0, ...)` even when `c0` is NaN!)
    // directly into `(1/K) * rsq(x)^3` (1 EFU instead of sqrt + rcp!).
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        bool impl_progress = false;

        auto match_fsqrt = [&](nir_def *d, nir_def *&x_out) -> bool {
            if (!is_scalar_fp(d) || !has_single_use(d)) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *a = nir_instr_as_alu(ins);
            if (a->op != nir_op_fsqrt || a->def.num_components != 1u ||
                a->src[0].swizzle[0] != 0u) return false;
            x_out = a->src[0].src.ssa;
            return is_scalar_fp(x_out);
        };

        auto match_k_val = [&](nir_def *d, double &k_out, nir_def *&v_out) -> bool {
            if (!is_scalar_fp(d) || !has_single_use(d)) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *m = nir_instr_as_alu(ins);
            if (m->op != nir_op_fmul || m->def.num_components != 1u ||
                m->src[0].swizzle[0] != 0u || m->src[1].swizzle[0] != 0u) return false;
            double kc = 0.0;
            if (get_fp_const(m->src[0].src.ssa, kc) && kc != 0.0 && std::isfinite(1.0 / kc)) {
                k_out = kc;
                v_out = m->src[1].src.ssa;
                return is_scalar_fp(v_out);
            }
            if (get_fp_const(m->src[1].src.ssa, kc) && kc != 0.0 && std::isfinite(1.0 / kc)) {
                k_out = kc;
                v_out = m->src[0].src.ssa;
                return is_scalar_fp(v_out);
            }
            return false;
        };

        auto match_k_x_sqrt_x = [&](nir_def *d, double &out_k, bool &has_k, nir_def *&out_x) -> bool {
            has_k = false;
            out_k = 1.0;
            out_x = nullptr;
            if (!is_scalar_fp(d) || !has_single_use(d)) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *m = nir_instr_as_alu(ins);
            if (m->op != nir_op_fmul || m->def.num_components != 1u ||
                m->src[0].swizzle[0] != 0u || m->src[1].swizzle[0] != 0u) return false;

            auto match_x_sqrt_x = [&](nir_alu_instr *xm, nir_def *&x_out) -> bool {
                nir_def *a = xm->src[0].src.ssa;
                nir_def *c = xm->src[1].src.ssa;
                nir_def *sx = nullptr;
                if (match_fsqrt(a, sx) && same_val_or_fabs(sx, c)) {
                    x_out = sx;
                    return true;
                }
                if (match_fsqrt(c, sx) && same_val_or_fabs(sx, a)) {
                    x_out = sx;
                    return true;
                }
                return false;
            };

            // Case 1: x * sqrt(x)
            if (match_x_sqrt_x(m, out_x)) return true;

            // Case 2: K * (x * sqrt(x))
            double kc = 0.0;
            nir_def *inner = nullptr;
            if (get_fp_const(m->src[0].src.ssa, kc)) {
                inner = m->src[1].src.ssa;
            } else if (get_fp_const(m->src[1].src.ssa, kc)) {
                inner = m->src[0].src.ssa;
            }
            if (inner && kc != 0.0 && std::isfinite(1.0 / kc) && has_single_use(inner)) {
                nir_instr *iins = nir_def_instr(inner);
                if (iins && iins->type == nir_instr_type_alu) {
                    nir_alu_instr *im = nir_instr_as_alu(iins);
                    if (im->op == nir_op_fmul && im->def.num_components == 1u &&
                        im->src[0].swizzle[0] == 0u && im->src[1].swizzle[0] == 0u &&
                        match_x_sqrt_x(im, out_x)) {
                        has_k = true;
                        out_k = kc;
                        return true;
                    }
                }
            }

            // Case 3 & 4: (K * x) * sqrt(x)  OR  (K * sqrt(x)) * x
            for (int side = 0; side < 2; ++side) {
                nir_def *s_a = m->src[side].src.ssa;
                nir_def *s_b = m->src[1 - side].src.ssa;
                double k2 = 0.0;
                nir_def *v2 = nullptr;
                if (!match_k_val(s_a, k2, v2)) continue;
                nir_def *sx = nullptr;
                // (K * x) * sqrt(x)
                if (match_fsqrt(s_b, sx) && same_val_or_fabs(sx, v2)) {
                    has_k = true;
                    out_k = k2;
                    out_x = sx;
                    return true;
                }
                // (K * sqrt(x)) * x
                if (match_fsqrt(v2, sx) && same_val_or_fabs(sx, s_b)) {
                    has_k = true;
                    out_k = k2;
                    out_x = sx;
                    return true;
                }
            }
            return false;
        };

        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *rcp = nir_instr_as_alu(instr);
                const unsigned bs = rcp->def.bit_size;
                const bool is_fdiv = (rcp->op == nir_op_fdiv);
                if ((rcp->op != nir_op_frcp && !is_fdiv) || !is_scalar_fp(&rcp->def) ||
                    nir_alu_instr_is_exact(rcp)) continue;
                const unsigned d_idx = is_fdiv ? 1u : 0u;
                if (rcp->src[d_idx].swizzle[0] != 0u ||
                    (is_fdiv && rcp->src[0].swizzle[0] != 0u)) continue;
                nir_def *arg = rcp->src[d_idx].src.ssa;
                if (!is_scalar_fp(arg) || arg->bit_size != bs) continue;

                auto finish_rep = [&](nir_def *inv_val) {
                    nir_def *rep = is_fdiv ? nir_fmul(&b, rcp->src[0].src.ssa, inv_val) : inv_val;
                    nir_def_replace(&rcp->def, rep);
                    ++rcp_pow_folded;
                    impl_progress = true;
                };

                double kc = 1.0;
                bool has_k = false;
                nir_def *x = nullptr;
                if (match_k_x_sqrt_x(arg, kc, has_k, x)) {
                    b.cursor = nir_before_instr(&rcp->instr);
                    nir_def *r = nir_frsq(&b, x);
                    nir_def *r3 = nir_fmul(&b, nir_fmul(&b, r, r), r);
                    nir_def *inv = has_k ? nir_fmul(&b, nir_imm_floatN_t(&b, 1.0 / kc, bs), r3) : r3;
                    finish_rep(inv);
                    continue;
                }

                // Also look through single-use `bcsel(cond, const_c0, K * x * sqrt(x))`
                // (including `c0 == NaN`, e.g. SNL #09/#15 VolSkyCS Henyey-Greenstein phase!).
                nir_instr *ains = nir_def_instr(arg);
                if (ains && ains->type == nir_instr_type_alu && has_single_use(arg)) {
                    nir_alu_instr *sel = nir_instr_as_alu(ains);
                    if (sel->op == nir_op_bcsel && sel->def.num_components == 1u &&
                        sel->src[0].swizzle[0] == 0u && sel->src[1].swizzle[0] == 0u &&
                        sel->src[2].swizzle[0] == 0u) {
                        double c0 = 0.0;
                        nir_def *c0_ssa = nullptr;
                        bool matched_t = false, matched_f = false;
                        if (get_fp_const_any(sel->src[1].src.ssa, c0) &&
                            match_k_x_sqrt_x(sel->src[2].src.ssa, kc, has_k, x)) {
                            matched_f = true;
                            c0_ssa = sel->src[1].src.ssa;
                        } else if (get_fp_const_any(sel->src[2].src.ssa, c0) &&
                                   match_k_x_sqrt_x(sel->src[1].src.ssa, kc, has_k, x)) {
                            matched_t = true;
                            c0_ssa = sel->src[2].src.ssa;
                        }
                        if (matched_t || matched_f) {
                            b.cursor = nir_before_instr(&rcp->instr);
                            nir_def *r = nir_frsq(&b, x);
                            nir_def *r3 = nir_fmul(&b, nir_fmul(&b, r, r), r);
                            nir_def *inv = has_k
                                ? nir_fmul(&b, nir_imm_floatN_t(&b, 1.0 / kc, bs), r3)
                                : r3;
                            nir_def *c_def = nullptr;
                            if (std::isnan(c0)) {
                                c_def = c0_ssa;
                            } else {
                                const double c0_inv =
                                    (c0 == 0.0) ? std::copysign(INFINITY, c0) : (1.0 / c0);
                                c_def = nir_imm_floatN_t(&b, c0_inv, bs);
                            }
                            nir_def *sel_inv = matched_f
                                ? nir_bcsel(&b, sel->src[0].src.ssa, c_def, inv)
                                : nir_bcsel(&b, sel->src[0].src.ssa, inv, c_def);
                            finish_rep(sel_inv);
                        }
                    }
                }
            }
        }

        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }

    if (pow_folded + rcp_pow_folded + neg_sq_folded > 0u) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] HALF-INT-POW stg=%u pow=%u rcp_pow=%u neg_sq=%u\n",
                         static_cast<unsigned>(nir->info.stage),
                         pow_folded, rcp_pow_folded, neg_sq_folded);
        }
    }
}

// v340: (A) Simplify 8/16-bit Owen/Sobol unpack & integer->float conversions (e.g. SNL #05
// 25ms shadow loop and SNL #17 DoF): avoid widening u16->u32 before `ushr(_, 8)` or `iand(_, 255)`,
// promote 8-bit `ixor(u2u8(a16), u2u8(b16))` feeding u2u32/u2u16 into 16-bit half-ALU, and fold
// `i2f32(u2u32(x16))` / `u2f32(u2u32(x16))` directly to `u2f32(x16)` (`cov.u16f32`).
// (B) Collapse double-`frcp` ratio `(X * ((b/a) + c)) / (b/a)` -> `X * (1 + c * a / b)` and
// `frcp(b * frcp(a))` -> `a * frcp(b)` (SNL #05 Disney diffuse BRDF: eliminates 1 dependent rcp +
// 2 (ss) stalls + 8 nops per light loop iteration!).
void simplify_sub16_unpack_and_rcp_chain(nir_shader *nir) {
    static const bool s_no_sub16 = []() {
        const char *e = std::getenv("NM_AIR_NO_SUB16_UNPACK");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_no_rcp_ratio = []() {
        const char *e = std::getenv("NM_AIR_NO_RCP_RATIO_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_scalar = [](const nir_def *d) -> bool {
        return d && d->num_components == 1u;
    };
    auto get_u32_const = [&](nir_def *d, uint32_t &out) -> bool {
        if (!is_scalar(d)) return false;
        nir_src s = nir_src_for_ssa(d);
        if (!nir_src_is_const(s)) return false;
        out = static_cast<uint32_t>(nir_src_as_uint(s));
        return true;
    };
    auto count_uses = [](const nir_def *d) -> unsigned {
        unsigned cnt = 0u;
        nir_foreach_use_including_if (u, d) {
            (void)u;
            if (++cnt > 3u) return cnt;
        }
        return cnt;
    };
    auto is_u16_known_u8 = [&](nir_def *d) -> bool {
        if (!is_scalar(d) || d->bit_size != 16u) return false;
        uint32_t c = 0u;
        if (get_u32_const(d, c)) return c <= 255u;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (a->op == nir_op_ushr && a->src[1].swizzle[0] == 0u) {
            uint32_t sh = 0u;
            if (get_u32_const(a->src[1].src.ssa, sh) && sh >= 8u) return true;
        } else if (a->op == nir_op_iand) {
            uint32_t m = 0u;
            if ((a->src[0].swizzle[0] == 0u && get_u32_const(a->src[0].src.ssa, m) && m <= 255u) ||
                (a->src[1].swizzle[0] == 0u && get_u32_const(a->src[1].src.ssa, m) && m <= 255u)) {
                return true;
            }
        } else if (a->op == nir_op_u2u16 && a->src[0].src.ssa->bit_size == 8u) {
            return true;
        }
        return false;
    };
    auto unwrap_u2u32_from_16 = [&](nir_def *d) -> nir_def * {
        if (!is_scalar(d) || d->bit_size != 32u) return nullptr;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return nullptr;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (a->op == nir_op_u2u32 && a->src[0].swizzle[0] == 0u &&
            is_scalar(a->src[0].src.ssa) && a->src[0].src.ssa->bit_size == 16u) {
            return a->src[0].src.ssa;
        }
        return nullptr;
    };
    auto unwrap_u8_to_u16_src = [&](nir_builder *b, nir_def *d) -> nir_def * {
        if (!is_scalar(d) || d->bit_size != 8u) return nullptr;
        uint32_t c = 0u;
        if (get_u32_const(d, c)) return nir_imm_intN_t(b, static_cast<int64_t>(c & 0xFFu), 16u);
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return nullptr;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (a->op == nir_op_u2u8 && a->src[0].swizzle[0] == 0u && is_scalar(a->src[0].src.ssa)) {
            nir_def *s = a->src[0].src.ssa;
            if (s->bit_size == 16u) return s;
            if (nir_def *s16 = unwrap_u2u32_from_16(s)) return s16;
        }
        return nullptr;
    };

    uint32_t sub16_folded = 0u;
    uint32_t rcp_ratio_folded = 0u;

    if (!s_no_sub16) {
        for (int iter = 0; iter < 2; ++iter) {
            uint32_t iter_hits = 0u;
            nir_foreach_function_impl (impl, nir) {
                nir_builder b = nir_builder_create(impl);
                bool impl_progress = false;
                nir_foreach_block (block, impl) {
                    nir_foreach_instr_safe (instr, block) {
                        if (instr->type != nir_instr_type_alu) continue;
                        nir_alu_instr *alu = nir_instr_as_alu(instr);
                        if (!is_scalar(&alu->def)) continue;
                        const unsigned bs = alu->def.bit_size;

                        // 1. ushr(u2u32(x16), k) (0 < k < 16) -> u2u32(ushr(x16, k))
                        if (alu->op == nir_op_ushr && bs == 32u &&
                            alu->src[0].swizzle[0] == 0u && alu->src[1].swizzle[0] == 0u) {
                            uint32_t sh = 0u;
                            if (nir_def *x16 = unwrap_u2u32_from_16(alu->src[0].src.ssa)) {
                                if (get_u32_const(alu->src[1].src.ssa, sh) && sh > 0u && sh < 16u) {
                                    b.cursor = nir_before_instr(&alu->instr);
                                    nir_def *rep = nir_u2u32(&b, nir_ushr_imm(&b, x16, sh));
                                    nir_def_replace(&alu->def, rep);
                                    ++iter_hits;
                                    impl_progress = true;
                                    continue;
                                }
                            }
                        }

                        // 2. iand(u2u32(x16), m) (m <= 0xFFFF) -> u2u32(iand(x16, m))
                        if (alu->op == nir_op_iand && bs == 32u &&
                            alu->src[0].swizzle[0] == 0u && alu->src[1].swizzle[0] == 0u) {
                            uint32_t m = 0u;
                            nir_def *x16 = nullptr;
                            if (get_u32_const(alu->src[1].src.ssa, m) && m <= 0xFFFFu) {
                                x16 = unwrap_u2u32_from_16(alu->src[0].src.ssa);
                            } else if (get_u32_const(alu->src[0].src.ssa, m) && m <= 0xFFFFu) {
                                x16 = unwrap_u2u32_from_16(alu->src[1].src.ssa);
                            }
                            if (x16) {
                                b.cursor = nir_before_instr(&alu->instr);
                                nir_def *v16 = (m == 0xFFu && is_u16_known_u8(x16))
                                    ? x16
                                    : nir_iand_imm(&b, x16, m);
                                nir_def *rep = nir_u2u32(&b, v16);
                                nir_def_replace(&alu->def, rep);
                                ++iter_hits;
                                impl_progress = true;
                                continue;
                            }
                        }

                        // 3. u2u8(u2u32(x16)) -> u2u8(x16), u2u16(u2u32(x16)) -> x16
                        if ((alu->op == nir_op_u2u8 || alu->op == nir_op_u2u16) &&
                            alu->src[0].swizzle[0] == 0u) {
                            if (nir_def *x16 = unwrap_u2u32_from_16(alu->src[0].src.ssa)) {
                                b.cursor = nir_before_instr(&alu->instr);
                                nir_def *rep = (alu->op == nir_op_u2u16) ? x16 : nir_u2u8(&b, x16);
                                nir_def_replace(&alu->def, rep);
                                ++iter_hits;
                                impl_progress = true;
                                continue;
                            }
                        }

                        // 4. u2u32/u2u16(ixor(u2u8(a16), u2u8(b16))) -> 16-bit ixor (+ & 255 only if needed)
                        if ((alu->op == nir_op_u2u32 || alu->op == nir_op_u2u16) &&
                            alu->src[0].swizzle[0] == 0u &&
                            is_scalar(alu->src[0].src.ssa) && alu->src[0].src.ssa->bit_size == 8u) {
                            nir_instr *sins = nir_def_instr(alu->src[0].src.ssa);
                            if (sins && sins->type == nir_instr_type_alu) {
                                nir_alu_instr *x8 = nir_instr_as_alu(sins);
                                if (x8->op == nir_op_ixor && x8->def.num_components == 1u &&
                                    x8->src[0].swizzle[0] == 0u && x8->src[1].swizzle[0] == 0u) {
                                    b.cursor = nir_before_instr(&alu->instr);
                                    nir_def *a16 = unwrap_u8_to_u16_src(&b, x8->src[0].src.ssa);
                                    nir_def *b16 = unwrap_u8_to_u16_src(&b, x8->src[1].src.ssa);
                                    if (a16 && b16) {
                                        nir_def *v16 = nir_ixor(&b, a16, b16);
                                        if (!is_u16_known_u8(a16) || !is_u16_known_u8(b16)) {
                                            v16 = nir_iand_imm(&b, v16, 0xFFu);
                                        }
                                        nir_def *rep = (alu->op == nir_op_u2u32) ? nir_u2u32(&b, v16) : v16;
                                        nir_def_replace(&alu->def, rep);
                                        ++iter_hits;
                                        impl_progress = true;
                                        continue;
                                    }
                                }
                            }
                        }

                        // 5. i2f32(u2u32(x16)) / u2f32(u2u32(x16)) -> u2f32(x16) (`cov.u16f32` directly!)
                        if ((alu->op == nir_op_i2f32 || alu->op == nir_op_u2f32) && bs == 32u &&
                            alu->src[0].swizzle[0] == 0u) {
                            if (nir_def *x16 = unwrap_u2u32_from_16(alu->src[0].src.ssa)) {
                                b.cursor = nir_before_instr(&alu->instr);
                                nir_def *rep = nir_u2f32(&b, x16);
                                nir_def_replace(&alu->def, rep);
                                ++iter_hits;
                                impl_progress = true;
                                continue;
                            }
                        }
                    }
                }
                if (impl_progress) {
                    nir_progress(true, impl, nir_metadata_control_flow);
                }
            }
            sub16_folded += iter_hits;
            if (iter_hits == 0u) break;
            nir_opt_cse(nir);
            nir_opt_dce(nir);
        }
    }

    if (!s_no_rcp_ratio) {
        auto match_b_mul_rcp_a = [&](nir_def *t, nir_def *&a_out, nir_def *&b_out, nir_def *&rcp_a_out) -> bool {
            if (!is_scalar(t) || (t->bit_size != 16u && t->bit_size != 32u)) return false;
            nir_instr *tins = nir_def_instr(t);
            if (!tins || tins->type != nir_instr_type_alu) return false;
            nir_alu_instr *tm = nir_instr_as_alu(tins);
            if (tm->op != nir_op_fmul || nir_alu_instr_is_exact(tm) ||
                tm->src[0].swizzle[0] != 0u || tm->src[1].swizzle[0] != 0u) return false;
            for (int side = 0; side < 2; ++side) {
                nir_def *s = tm->src[side].src.ssa;
                nir_instr *sins = nir_def_instr(s);
                if (sins && sins->type == nir_instr_type_alu) {
                    nir_alu_instr *ra = nir_instr_as_alu(sins);
                    if (ra->op == nir_op_frcp && !nir_alu_instr_is_exact(ra) &&
                        ra->def.num_components == 1u && ra->src[0].swizzle[0] == 0u &&
                        count_uses(s) == 1u) {
                        a_out = ra->src[0].src.ssa;
                        b_out = tm->src[1 - side].src.ssa;
                        rcp_a_out = s;
                        return true;
                    }
                }
            }
            return false;
        };

        uint32_t b1_hits = 0u;
        nir_foreach_function_impl (impl, nir) {
            nir_builder b = nir_builder_create(impl);
            bool impl_progress = false;

            // Step B1: rewrite `(X * (t + c)) * frcp(t) [+ Z]` -> `X * (1 + c * frcp(t)) [+ Z]`
            // when `t = b * frcp(a)` has ONLY two uses (`t + c` and `frcp(t)`).
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    const unsigned bs = alu->def.bit_size;
                    if (!is_scalar(&alu->def) || (bs != 16u && bs != 32u) || nir_alu_instr_is_exact(alu)) continue;
                    const bool is_fma = (alu->op == nir_op_fmad || alu->op == nir_op_ffma);
                    if (alu->op != nir_op_fmul && !is_fma) continue;
                    if (alu->src[0].swizzle[0] != 0u || alu->src[1].swizzle[0] != 0u) continue;
                    if (is_fma && alu->src[2].swizzle[0] != 0u) continue;

                    for (int side = 0; side < 2; ++side) {
                        nir_def *inv_t = alu->src[side].src.ssa;
                        nir_def *other = alu->src[1 - side].src.ssa;
                        nir_instr *iins = nir_def_instr(inv_t);
                        if (!iins || iins->type != nir_instr_type_alu) continue;
                        nir_alu_instr *rcp_t = nir_instr_as_alu(iins);
                        if (rcp_t->op != nir_op_frcp || nir_alu_instr_is_exact(rcp_t) ||
                            rcp_t->def.num_components != 1u || rcp_t->src[0].swizzle[0] != 0u) continue;
                        nir_def *t = rcp_t->src[0].src.ssa;
                        nir_def *a_def = nullptr, *b_def = nullptr, *ra_def = nullptr;
                        if (count_uses(t) != 2u || !match_b_mul_rcp_a(t, a_def, b_def, ra_def)) continue;

                        auto match_t_plus_c = [&](nir_def *u, nir_def *&c_out) -> bool {
                            if (!is_scalar(u) || count_uses(u) != 1u) return false;
                            nir_instr *uins = nir_def_instr(u);
                            if (!uins || uins->type != nir_instr_type_alu) return false;
                            nir_alu_instr *ua = nir_instr_as_alu(uins);
                            if (ua->op != nir_op_fadd || nir_alu_instr_is_exact(ua) ||
                                ua->src[0].swizzle[0] != 0u || ua->src[1].swizzle[0] != 0u) return false;
                            if (ua->src[0].src.ssa == t) {
                                c_out = ua->src[1].src.ssa;
                                return true;
                            }
                            if (ua->src[1].src.ssa == t) {
                                c_out = ua->src[0].src.ssa;
                                return true;
                            }
                            return false;
                        };

                        nir_def *c_def = nullptr;
                        nir_def *x_def = nullptr;
                        bool matched = false;
                        if (match_t_plus_c(other, c_def)) {
                            matched = true;
                        } else if (count_uses(other) == 1u) {
                            nir_instr *oins = nir_def_instr(other);
                            if (oins && oins->type == nir_instr_type_alu) {
                                nir_alu_instr *om = nir_instr_as_alu(oins);
                                if (om->op == nir_op_fmul && !nir_alu_instr_is_exact(om) &&
                                    om->def.num_components == 1u &&
                                    om->src[0].swizzle[0] == 0u && om->src[1].swizzle[0] == 0u) {
                                    if (match_t_plus_c(om->src[0].src.ssa, c_def)) {
                                        x_def = om->src[1].src.ssa;
                                        matched = true;
                                    } else if (match_t_plus_c(om->src[1].src.ssa, c_def)) {
                                        x_def = om->src[0].src.ssa;
                                        matched = true;
                                    }
                                }
                            }
                        }
                        if (!matched) continue;

                        b.cursor = nir_before_instr(&alu->instr);
                        nir_def *one_plus = nir_fmad(&b, c_def, inv_t, nir_imm_floatN_t(&b, 1.0, bs));
                        nir_def *rep = nullptr;
                        if (x_def) {
                            rep = is_fma
                                ? nir_fmad(&b, x_def, one_plus, alu->src[2].src.ssa)
                                : nir_fmul(&b, x_def, one_plus);
                        } else {
                            rep = is_fma
                                ? nir_fadd(&b, one_plus, alu->src[2].src.ssa)
                                : one_plus;
                        }
                        nir_def_replace(&alu->def, rep);
                        ++b1_hits;
                        ++rcp_ratio_folded;
                        impl_progress = true;
                        break;
                    }
                }
            }
            if (impl_progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
            }
        }

        // Remove dead `fadd(t, c)` / `fmul(X, u)` so Step B2 sees `count_uses(t) == 1`!
        if (b1_hits > 0u) {
            nir_opt_dce(nir);
        }

        // Step B2: collapse `frcp(b * frcp(a))` -> `a * frcp(b)` when single-use.
        nir_foreach_function_impl (impl, nir) {
            nir_builder b = nir_builder_create(impl);
            bool impl_progress = false;
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *rcp = nir_instr_as_alu(instr);
                    const unsigned bs = rcp->def.bit_size;
                    if (rcp->op != nir_op_frcp || !is_scalar(&rcp->def) ||
                        (bs != 16u && bs != 32u) || nir_alu_instr_is_exact(rcp) ||
                        rcp->src[0].swizzle[0] != 0u) continue;
                    nir_def *t = rcp->src[0].src.ssa;
                    nir_def *a_def = nullptr, *b_def = nullptr, *ra_def = nullptr;
                    if (count_uses(t) == 1u && match_b_mul_rcp_a(t, a_def, b_def, ra_def)) {
                        b.cursor = nir_before_instr(&rcp->instr);
                        nir_def *rep = nir_fmul(&b, a_def, nir_frcp(&b, b_def));
                        nir_def_replace(&rcp->def, rep);
                        ++rcp_ratio_folded;
                        impl_progress = true;
                    }
                }
            }
            if (impl_progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
            }
        }
    }

    if (sub16_folded + rcp_ratio_folded > 0u) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] SUB16-RCP-OPT stg=%u sub16=%u rcp_ratio=%u\n",
                         static_cast<unsigned>(nir->info.stage), sub16_folded, rcp_ratio_folded);
        }
    }
}

// v341:
// (A) Fold boolean float-sum trees `float(b0) + float(b1) [+ ... + float(bk)]` (2..7 terms, e.g.
//     Futuremark CSM cascade selection in WLE #59 VolFogCS and SNL #09 VolSkyCS) into 16-bit
//     integer additions `iadd(b2i16(b0), b2i16(b1))` (b2i16 is zero-cost on Adreno gen7!),
//     emitting `u2f` at most once and rewriting integer/comparison consumers (`f2i`, `f2u`, `f2f16`,
//     `flt`/`fge`/`feq`/`fneu` against integer constants) directly onto the integer sum.
//     Bit-exact for sums in [0, 7].
// (B) Inside loops, split `flog2(fabs(fmul(a, frcp(b))))` -> `fadd(flog2(fabs(a)), fneg(flog2(fabs(b))))`
//     when `a` is loop-invariant and `b` is loop-variant (e.g. WLE #59 `pow(max_t / prev_t, p)`),
//     allowing `nir_opt_licm` to hoist `log2(|a|)` (and `p * log2(|a|)`) out of the loop and
//     eliminating per-iteration `rcp + mul + (ss) + 5 nops`.
void fold_bool_float_sum_and_loop_log2_ratio(nir_shader *nir) {
    static const bool s_no_bool_sum = []() {
        const char *e = std::getenv("NM_AIR_NO_BOOL_FLOAT_SUM");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_no_log2_ratio = []() {
        const char *e = std::getenv("NM_AIR_NO_LOG2_RATIO_FOLD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_scalar = [](const nir_def *d) -> bool {
        return d && d->num_components == 1u;
    };
    auto count_uses = [](const nir_def *d) -> uint32_t {
        uint32_t cnt = 0u;
        nir_foreach_use_including_if (u, d) {
            (void)u;
            ++cnt;
        }
        return cnt;
    };
    auto match_const_f = [&](nir_def *d, double &val) -> bool {
        if (!is_scalar(d)) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return false;
        nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        if (d->bit_size == 32u) {
            val = static_cast<double>(lc->value[0].f32);
            return true;
        }
        if (d->bit_size == 16u) {
            val = static_cast<double>(_mesa_half_to_float(lc->value[0].u16));
            return true;
        }
        return false;
    };

    uint32_t bool_sum_folded = 0u;
    uint32_t bool_sum_consumers = 0u;
    uint32_t log2_ratio_folded = 0u;

    if (!s_no_bool_sum) {
        auto extract_bool_as_float = [&](nir_def *d, nir_def *&bool_out) -> bool {
            if (!is_scalar(d) || (d->bit_size != 16u && d->bit_size != 32u)) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *a = nir_instr_as_alu(ins);
            if (nir_alu_instr_is_exact(a)) return false;
            if ((a->op == nir_op_b2f16 || a->op == nir_op_b2f32) &&
                a->src[0].swizzle[0] == 0u && a->src[0].src.ssa->bit_size == 1u &&
                a->src[0].src.ssa->num_components == 1u) {
                bool_out = a->src[0].src.ssa;
                return true;
            }
            if ((a->op == nir_op_u2f16 || a->op == nir_op_u2f32 ||
                 a->op == nir_op_i2f16 || a->op == nir_op_i2f32) &&
                a->src[0].swizzle[0] == 0u && is_scalar(a->src[0].src.ssa)) {
                nir_instr *inner = nir_def_instr(a->src[0].src.ssa);
                if (inner && inner->type == nir_instr_type_alu) {
                    nir_alu_instr *ia = nir_instr_as_alu(inner);
                    if ((ia->op == nir_op_b2i8 || ia->op == nir_op_b2i16 || ia->op == nir_op_b2i32) &&
                        ia->src[0].swizzle[0] == 0u && ia->src[0].src.ssa->bit_size == 1u &&
                        ia->src[0].src.ssa->num_components == 1u) {
                        bool_out = ia->src[0].src.ssa;
                        return true;
                    }
                }
            }
            if (a->op == nir_op_bcsel &&
                a->src[0].swizzle[0] == 0u && a->src[1].swizzle[0] == 0u && a->src[2].swizzle[0] == 0u &&
                a->src[0].src.ssa->bit_size == 1u && a->src[0].src.ssa->num_components == 1u) {
                double c1 = 0.0, c2 = 0.0;
                if (match_const_f(a->src[1].src.ssa, c1) && match_const_f(a->src[2].src.ssa, c2) &&
                    c1 == 1.0 && c2 == 0.0) {
                    bool_out = a->src[0].src.ssa;
                    return true;
                }
            }
            return false;
        };

        auto is_bool_sum_fadd = [&](nir_def *d) -> bool {
            if (!is_scalar(d) || (d->bit_size != 16u && d->bit_size != 32u)) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *a = nir_instr_as_alu(ins);
            return a->op == nir_op_fadd && !nir_alu_instr_is_exact(a) &&
                   a->src[0].swizzle[0] == 0u && a->src[1].swizzle[0] == 0u;
        };

        std::function<bool(nir_def *, nir_block *, std::vector<nir_def *> &, bool)> collect_leaves;
        collect_leaves = [&](nir_def *d, nir_block *blk, std::vector<nir_def *> &out, bool is_root) -> bool {
            if (out.size() > 7u) return false;
            nir_def *bdef = nullptr;
            if (extract_bool_as_float(d, bdef)) {
                out.push_back(bdef);
                return out.size() <= 7u;
            }
            if (!is_bool_sum_fadd(d)) return false;
            nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(d));
            if (!is_root && (a->instr.block != blk || count_uses(d) != 1u)) return false;
            return collect_leaves(a->src[0].src.ssa, blk, out, false) &&
                   collect_leaves(a->src[1].src.ssa, blk, out, false);
        };

        auto match_const_i32 = [&](nir_def *d, int32_t &val) -> bool {
            if (!is_scalar(d) || d->bit_size != 32u) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_load_const) return false;
            val = nir_instr_as_load_const(ins)->value[0].i32;
            return true;
        };

        std::function<void(nir_builder &, nir_function_impl *, nir_def *, nir_def *, uint32_t)> rewrite_small_u32_consumers;
        rewrite_small_u32_consumers = [&](nir_builder &b, nir_function_impl *impl,
                                          nir_def *u32_def, nir_def *v16, uint32_t max_val) {
            if (!u32_def || !v16 || max_val > 32767u) return;
            std::vector<nir_alu_instr *> alu_users;
            std::vector<nir_phi_instr *> phi_users;
            nir_foreach_use (u, u32_def) {
                nir_instr *ui = nir_src_use_instr(u);
                if (!ui) continue;
                if (ui->type == nir_instr_type_alu) {
                    alu_users.push_back(nir_instr_as_alu(ui));
                } else if (ui->type == nir_instr_type_phi) {
                    phi_users.push_back(nir_instr_as_phi(ui));
                }
            }
            for (nir_alu_instr *ua : alu_users) {
                if (!is_scalar(&ua->def) || nir_alu_instr_is_exact(ua)) continue;
                b.cursor = nir_before_instr(&ua->instr);
                if ((ua->op == nir_op_imin || ua->op == nir_op_umin ||
                     ua->op == nir_op_imax || ua->op == nir_op_umax) &&
                    ua->def.bit_size == 32u &&
                    ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                    const bool lhs_is_u = (ua->src[0].src.ssa == u32_def);
                    const bool rhs_is_u = (ua->src[1].src.ssa == u32_def);
                    if (lhs_is_u == rhs_is_u) continue;
                    nir_def *other = lhs_is_u ? ua->src[1].src.ssa : ua->src[0].src.ssa;
                    int32_t k = 0;
                    if (!match_const_i32(other, k) || k < 0 || k > 32767) continue;
                    nir_def *k16 = nir_imm_intN_t(&b, k, 16u);
                    const bool is_min = (ua->op == nir_op_imin || ua->op == nir_op_umin);
                    nir_def *nv16 = is_min ? nir_umin(&b, v16, k16) : nir_umax(&b, v16, k16);
                    nir_def *nu32 = nir_u2u32(&b, nv16);
                    nir_def_replace(&ua->def, nu32);
                    ++bool_sum_consumers;
                    const uint32_t nmax = is_min
                        ? std::min<uint32_t>(max_val, static_cast<uint32_t>(k))
                        : std::max<uint32_t>(max_val, static_cast<uint32_t>(k));
                    rewrite_small_u32_consumers(b, impl, nu32, nv16, nmax);
                } else if ((ua->op == nir_op_ieq || ua->op == nir_op_ine ||
                            ua->op == nir_op_ilt || ua->op == nir_op_ige ||
                            ua->op == nir_op_ult || ua->op == nir_op_uge) &&
                           ua->def.bit_size == 1u &&
                           ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                    const bool lhs_is_u = (ua->src[0].src.ssa == u32_def);
                    const bool rhs_is_u = (ua->src[1].src.ssa == u32_def);
                    if (lhs_is_u == rhs_is_u) continue;
                    nir_def *other = lhs_is_u ? ua->src[1].src.ssa : ua->src[0].src.ssa;
                    int32_t k = 0;
                    if (!match_const_i32(other, k)) continue;
                    const bool is_eq = (ua->op == nir_op_ieq || ua->op == nir_op_ine);
                    if (is_eq ? (k < -32768 || k > 32767) : (k < 0 || k > 32767)) continue;
                    nir_def *k16 = nir_imm_intN_t(&b, k, 16u);
                    nir_def *lhs = lhs_is_u ? v16 : k16;
                    nir_def *rhs = lhs_is_u ? k16 : v16;
                    nir_def *rep = nullptr;
                    if (ua->op == nir_op_ieq) rep = nir_ieq(&b, lhs, rhs);
                    else if (ua->op == nir_op_ine) rep = nir_ine(&b, lhs, rhs);
                    else if (ua->op == nir_op_ilt || ua->op == nir_op_ult) rep = nir_ult(&b, lhs, rhs);
                    else if (ua->op == nir_op_ige || ua->op == nir_op_uge) rep = nir_uge(&b, lhs, rhs);
                    if (rep) {
                        nir_def_replace(&ua->def, rep);
                        ++bool_sum_consumers;
                    }
                } else if ((ua->op == nir_op_i2f32 || ua->op == nir_op_u2f32) &&
                           ua->def.bit_size == 32u &&
                           ua->src[0].src.ssa == u32_def && ua->src[0].swizzle[0] == 0u) {
                    nir_def_replace(&ua->def, nir_u2f32(&b, v16));
                    ++bool_sum_consumers;
                }
            }
            for (nir_phi_instr *phi : phi_users) {
                if (phi->def.num_components != 1u || phi->def.bit_size != 32u) continue;
                bool srcs_ok = true;
                nir_foreach_phi_src (psrc, phi) {
                    if (psrc->src.ssa == u32_def) continue;
                    int32_t c = 0;
                    if (!match_const_i32(psrc->src.ssa, c) || c < -32768 || c > 32767) {
                        srcs_ok = false;
                        break;
                    }
                }
                if (!srcs_ok) continue;
                std::vector<nir_alu_instr *> phi_cmps;
                bool uses_ok = true;
                nir_foreach_use_including_if (pu, &phi->def) {
                    if (nir_src_is_if(pu)) {
                        uses_ok = false;
                        break;
                    }
                    nir_instr *pui = nir_src_use_instr(pu);
                    if (!pui || pui->type != nir_instr_type_alu) {
                        uses_ok = false;
                        break;
                    }
                    nir_alu_instr *pa = nir_instr_as_alu(pui);
                    if ((pa->op != nir_op_ieq && pa->op != nir_op_ine) ||
                        !is_scalar(&pa->def) || pa->def.bit_size != 1u ||
                        pa->src[0].swizzle[0] != 0u || pa->src[1].swizzle[0] != 0u) {
                        uses_ok = false;
                        break;
                    }
                    const bool lhs_is_p = (pa->src[0].src.ssa == &phi->def);
                    const bool rhs_is_p = (pa->src[1].src.ssa == &phi->def);
                    if (lhs_is_p == rhs_is_p) {
                        uses_ok = false;
                        break;
                    }
                    nir_def *other = lhs_is_p ? pa->src[1].src.ssa : pa->src[0].src.ssa;
                    int32_t c = 0;
                    if (other != u32_def && (!match_const_i32(other, c) || c < -32768 || c > 32767)) {
                        uses_ok = false;
                        break;
                    }
                    phi_cmps.push_back(pa);
                }
                if (!uses_ok || phi_cmps.empty()) continue;

                phi->def.bit_size = 16u;
                nir_foreach_phi_src (psrc, phi) {
                    if (psrc->src.ssa == u32_def) {
                        nir_src_rewrite(&psrc->src, v16);
                    } else {
                        int32_t c = 0;
                        match_const_i32(psrc->src.ssa, c);
                        b.cursor = nir_before_impl(impl);
                        nir_src_rewrite(&psrc->src, nir_imm_intN_t(&b, c, 16u));
                    }
                }
                for (nir_alu_instr *pa : phi_cmps) {
                    const unsigned other_idx = (pa->src[0].src.ssa == &phi->def) ? 1u : 0u;
                    nir_def *other = pa->src[other_idx].src.ssa;
                    if (other == u32_def) {
                        nir_src_rewrite(&pa->src[other_idx].src, v16);
                    } else {
                        int32_t c = 0;
                        match_const_i32(other, c);
                        b.cursor = nir_before_instr(&pa->instr);
                        nir_src_rewrite(&pa->src[other_idx].src, nir_imm_intN_t(&b, c, 16u));
                    }
                }
                ++bool_sum_consumers;
            }
        };

        auto rewrite_small_u16_float_consumers = [&](nir_builder &b, nir_function_impl *impl,
                                                     nir_def *fdef, nir_def *isum16,
                                                     uint32_t max_val) {
            std::function<void(nir_def *)> rewrite_for_fdef;
            rewrite_for_fdef = [&](nir_def *cur_f) {
                std::vector<nir_alu_instr *> users;
                nir_foreach_use (u, cur_f) {
                    nir_instr *ui = nir_src_use_instr(u);
                    if (ui && ui->type == nir_instr_type_alu) {
                        users.push_back(nir_instr_as_alu(ui));
                    }
                }
                for (nir_alu_instr *ua : users) {
                    if (!is_scalar(&ua->def) || nir_alu_instr_is_exact(ua)) continue;
                    b.cursor = nir_before_instr(&ua->instr);
                    if ((ua->op == nir_op_f2i32 || ua->op == nir_op_f2u32) &&
                        ua->src[0].src.ssa == cur_f && ua->src[0].swizzle[0] == 0u) {
                        nir_def *u32_sum = nir_u2u32(&b, isum16);
                        nir_def_replace(&ua->def, u32_sum);
                        ++bool_sum_consumers;
                        rewrite_small_u32_consumers(b, impl, u32_sum, isum16, max_val);
                    } else if ((ua->op == nir_op_f2i16 || ua->op == nir_op_f2u16) &&
                               ua->src[0].src.ssa == cur_f && ua->src[0].swizzle[0] == 0u) {
                        nir_def_replace(&ua->def, isum16);
                        ++bool_sum_consumers;
                    } else if ((ua->op == nir_op_f2f16 || ua->op == nir_op_f2f16_rtne ||
                                ua->op == nir_op_f2f16_rtz) &&
                               cur_f->bit_size == 32u &&
                               ua->src[0].src.ssa == cur_f && ua->src[0].swizzle[0] == 0u) {
                        nir_def *f16 = nir_u2f16(&b, isum16);
                        nir_def_replace(&ua->def, f16);
                        ++bool_sum_consumers;
                        rewrite_for_fdef(f16);
                    } else if ((ua->op == nir_op_flt || ua->op == nir_op_fge ||
                                ua->op == nir_op_feq || ua->op == nir_op_fneu) &&
                               ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                        const bool lhs_is_f = (ua->src[0].src.ssa == cur_f);
                        const bool rhs_is_f = (ua->src[1].src.ssa == cur_f);
                        if (lhs_is_f == rhs_is_f) continue;
                        nir_def *other = lhs_is_f ? ua->src[1].src.ssa : ua->src[0].src.ssa;
                        double cv = 0.0;
                        if (!match_const_f(other, cv) || !std::isfinite(cv) ||
                            cv < 0.0 || cv > static_cast<double>(max_val + 1u) ||
                            std::floor(cv) != cv) {
                            continue;
                        }
                        nir_def *k16 = nir_imm_intN_t(&b, static_cast<int64_t>(cv), 16u);
                        nir_def *lhs = lhs_is_f ? isum16 : k16;
                        nir_def *rhs = lhs_is_f ? k16 : isum16;
                        nir_def *rep = nullptr;
                        if (ua->op == nir_op_flt) rep = nir_ult(&b, lhs, rhs);
                        else if (ua->op == nir_op_fge) rep = nir_uge(&b, lhs, rhs);
                        else if (ua->op == nir_op_feq) rep = nir_ieq(&b, lhs, rhs);
                        else if (ua->op == nir_op_fneu) rep = nir_ine(&b, lhs, rhs);
                        if (rep) {
                            nir_def_replace(&ua->def, rep);
                            ++bool_sum_consumers;
                        }
                    }
                }
            };
            rewrite_for_fdef(fdef);
        };

        nir_foreach_function_impl (impl, nir) {
            nir_builder b = nir_builder_create(impl);
            bool impl_progress = false;
            nir_foreach_block (block, impl) {
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *root = nir_instr_as_alu(instr);
                    if (!is_bool_sum_fadd(&root->def)) continue;
                    // Skip non-root internal fadds whose single user is an enclosing bool-sum fadd in the same block.
                    bool has_parent_fadd = false;
                    if (count_uses(&root->def) == 1u) {
                        nir_foreach_use (u, &root->def) {
                            nir_instr *pi = nir_src_use_instr(u);
                            if (pi && pi->block == block && pi->type == nir_instr_type_alu) {
                                nir_alu_instr *pa = nir_instr_as_alu(pi);
                                if (pa->op == nir_op_fadd && !nir_alu_instr_is_exact(pa) &&
                                    pa->def.num_components == 1u &&
                                    pa->src[0].swizzle[0] == 0u && pa->src[1].swizzle[0] == 0u) {
                                    nir_def *sibling = (pa->src[0].src.ssa == &root->def)
                                        ? pa->src[1].src.ssa
                                        : pa->src[0].src.ssa;
                                    nir_def *tmp_b = nullptr;
                                    if (extract_bool_as_float(sibling, tmp_b) || is_bool_sum_fadd(sibling)) {
                                        has_parent_fadd = true;
                                    }
                                }
                            }
                        }
                    }
                    if (has_parent_fadd) continue;

                    std::vector<nir_def *> leaves;
                    if (!collect_leaves(&root->def, block, leaves, true) || leaves.size() < 2u) {
                        continue;
                    }
                    // For 2-leaf sums, only rewrite if at least one consumer avoids float conversion.
                    if (leaves.size() == 2u) {
                        bool has_int_or_cmp_use = false;
                        nir_foreach_use (u, &root->def) {
                            nir_instr *ui = nir_src_use_instr(u);
                            if (ui && ui->type == nir_instr_type_alu) {
                                nir_op uop = nir_instr_as_alu(ui)->op;
                                if (uop == nir_op_f2i32 || uop == nir_op_f2u32 ||
                                    uop == nir_op_f2i16 || uop == nir_op_f2u16 ||
                                    uop == nir_op_flt || uop == nir_op_fge ||
                                    uop == nir_op_feq || uop == nir_op_fneu) {
                                    has_int_or_cmp_use = true;
                                    break;
                                }
                            }
                        }
                        if (!has_int_or_cmp_use) continue;
                    }

                    const unsigned bs = root->def.bit_size;
                    b.cursor = nir_before_instr(&root->instr);
                    nir_def *isum16 = nir_b2i16(&b, leaves[0]);
                    for (size_t i = 1u; i < leaves.size(); ++i) {
                        isum16 = nir_iadd(&b, isum16, nir_b2i16(&b, leaves[i]));
                    }
                    nir_def *fsum = (bs == 16u) ? nir_u2f16(&b, isum16) : nir_u2f32(&b, isum16);
                    nir_def_replace(&root->def, fsum);
                    rewrite_small_u16_float_consumers(b, impl, fsum, isum16, static_cast<uint32_t>(leaves.size()));
                    ++bool_sum_folded;
                    impl_progress = true;
                }
            }
            if (impl_progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
            }
        }
    }

    if (!s_no_log2_ratio) {
        auto enclosing_loop = [](nir_block *blk) -> nir_loop * {
            for (nir_cf_node *cf = blk ? blk->cf_node.parent : nullptr; cf; cf = cf->parent) {
                if (cf->type == nir_cf_node_loop) return nir_cf_node_as_loop(cf);
            }
            return nullptr;
        };
        auto is_def_outside_loop = [](nir_def *d, nir_loop *lp) -> bool {
            nir_instr *ins = nir_def_instr(d);
            if (!ins) return false;
            if (ins->type == nir_instr_type_load_const) return true;
            for (nir_cf_node *cf = ins->block ? &ins->block->cf_node : nullptr; cf; cf = cf->parent) {
                if (cf == &lp->cf_node) return false;
            }
            return true;
        };
        nir_foreach_function_impl (impl, nir) {
            nir_builder b = nir_builder_create(impl);
            bool impl_progress = false;
            nir_foreach_block (block, impl) {
                nir_loop *lp = enclosing_loop(block);
                if (!lp) continue;
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *lg = nir_instr_as_alu(instr);
                    const unsigned bs = lg->def.bit_size;
                    if (lg->op != nir_op_flog2 || !is_scalar(&lg->def) ||
                        (bs != 16u && bs != 32u) || nir_alu_instr_is_exact(lg) ||
                        lg->src[0].swizzle[0] != 0u) {
                        continue;
                    }
                    // Require fabs wrapper around ratio so log2(|a/b|) == log2(|a|) - log2(|b|) is sign-exact.
                    nir_def *arg = lg->src[0].src.ssa;
                    nir_instr *ains = nir_def_instr(arg);
                    if (!ains || ains->type != nir_instr_type_alu) continue;
                    nir_alu_instr *aa = nir_instr_as_alu(ains);
                    if (aa->op != nir_op_fabs || nir_alu_instr_is_exact(aa) ||
                        aa->src[0].swizzle[0] != 0u || count_uses(arg) != 1u) {
                        continue;
                    }
                    nir_def *prod = aa->src[0].src.ssa;
                    nir_instr *pins = nir_def_instr(prod);
                    if (!pins || pins->type != nir_instr_type_alu) continue;
                    nir_alu_instr *pa = nir_instr_as_alu(pins);
                    if (pa->op != nir_op_fmul || nir_alu_instr_is_exact(pa) ||
                        pa->src[0].swizzle[0] != 0u || pa->src[1].swizzle[0] != 0u ||
                        count_uses(prod) != 1u) {
                        continue;
                    }
                    nir_def *num_def = nullptr;
                    nir_def *den_def = nullptr;
                    for (int side = 0; side < 2; ++side) {
                        nir_def *s_rcp = pa->src[side].src.ssa;
                        nir_def *s_num = pa->src[1 - side].src.ssa;
                        nir_instr *rins = nir_def_instr(s_rcp);
                        if (!rins || rins->type != nir_instr_type_alu) continue;
                        nir_alu_instr *ra = nir_instr_as_alu(rins);
                        if (ra->op != nir_op_frcp || nir_alu_instr_is_exact(ra) ||
                            ra->src[0].swizzle[0] != 0u) {
                            continue;
                        }
                        if (is_def_outside_loop(s_num, lp) && !is_def_outside_loop(ra->src[0].src.ssa, lp)) {
                            num_def = s_num;
                            den_def = ra->src[0].src.ssa;
                            break;
                        }
                    }
                    if (!num_def || !den_def) continue;

                    b.cursor = nir_before_instr(&lg->instr);
                    nir_def *log_num = nir_flog2(&b, nir_fabs(&b, num_def));
                    nir_def *log_den = nir_flog2(&b, nir_fabs(&b, den_def));
                    // If the sole consumer is `p * log2(|a/b|)` with loop-invariant `p`, rewrite directly
                    // to `fmad(-p, log2(|b|), p * log2(|a|))` so LICM hoists `p * log2(|a|)` out of the loop!
                    nir_alu_instr *sole_mul = nullptr;
                    nir_def *p_def = nullptr;
                    if (count_uses(&lg->def) == 1u) {
                        nir_foreach_use (u, &lg->def) {
                            nir_instr *ui = nir_src_use_instr(u);
                            if (ui && ui->block == block && ui->type == nir_instr_type_alu) {
                                nir_alu_instr *ua = nir_instr_as_alu(ui);
                                if (ua->op == nir_op_fmul && !nir_alu_instr_is_exact(ua) &&
                                    is_scalar(&ua->def) &&
                                    ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                                    nir_def *cand_p = (ua->src[0].src.ssa == &lg->def)
                                        ? ua->src[1].src.ssa
                                        : ua->src[0].src.ssa;
                                    if (is_def_outside_loop(cand_p, lp)) {
                                        sole_mul = ua;
                                        p_def = cand_p;
                                    }
                                }
                            }
                        }
                    }
                    if (sole_mul && p_def) {
                        b.cursor = nir_before_instr(&sole_mul->instr);
                        nir_def *rep = nir_fmad(&b, nir_fneg(&b, p_def), log_den, nir_fmul(&b, p_def, log_num));
                        nir_def_replace(&sole_mul->def, rep);
                    } else {
                        nir_def *rep = nir_fadd(&b, log_num, nir_fneg(&b, log_den));
                        nir_def_replace(&lg->def, rep);
                    }
                    ++log2_ratio_folded;
                    impl_progress = true;
                }
            }
            if (impl_progress) {
                nir_progress(true, impl, nir_metadata_control_flow);
            }
        }
    }

    if (bool_sum_folded + log2_ratio_folded > 0u) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] BOOLSUM-LOG2-OPT stg=%u bool_sum=%u(cons=%u) log2_ratio=%u\n",
                         static_cast<unsigned>(nir->info.stage),
                         bool_sum_folded, bool_sum_consumers, log2_ratio_folded);
        }
    }
}

// v346: Exact inner-loop ALU cleanups (targets SNL #08 ScreenSpaceShadowsPS 4.56-8.76 ms/f):
// (A) Fold `f2u32(fadd(ffloor(x), c))` -> `f2u32(ffloor(x))` for 0 <= c < 1 when the f2u32
//     result feeds a `txf` / `txf_ms` texel-fetch coordinate (valid hardware tex coords are <=16384,
//     far below 2^23 where +0.5 could round an odd integer; negative floors remain negative so
//     f2u32 clamps both to 0 identically). Eliminates 2x `add.f` per raymarch step!
// (B) Guarded-increment select & comparison collapse (from flattened `if (hit) { n++; if (n>=K) break; }`):
//     1. `bcsel(iand(A, hit), T, next)` -> `next` whenever `next` equals `T` for `hit == true`
//        (i.e. `next == bcsel(hit, T, F)` or `next == iadd(base, b2i(hit))` with `T == iadd(base, 1)`).
//        100% bit-exact for all bit patterns; eliminates duplicate `and.b` + `sel.b32`.
//     2. `iand(cmp(iadd(base, 1), Y), hit)` -> `iand(cmp(iadd(base, b2i(hit)), Y), hit)` when
//        `iadd(base, b2i(hit))` already exists in the same block and `iadd(base, 1)` has no other uses.
//        100% bit-exact; CSE merges `iadd(base, b2i(hit))` and DCE deletes speculative `add.u base, 1`.
void opt_txf_floor_half_and_guarded_inc_select(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_TXF_FLOOR_INC_OPT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_scalar = [](const nir_def *d) -> bool {
        return d && d->num_components == 1u;
    };
    auto count_uses = [](const nir_def *d) -> uint32_t {
        uint32_t cnt = 0u;
        nir_foreach_use_including_if (u, d) {
            (void)u;
            ++cnt;
        }
        return cnt;
    };
    auto match_const_f32_comp = [](nir_def *d, uint8_t comp, float &out) -> bool {
        if (!d || d->bit_size != 32u || comp >= d->num_components) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return false;
        out = nir_instr_as_load_const(ins)->value[comp].f32;
        return true;
    };
    auto match_const_i = [&](nir_def *d, int64_t &out) -> bool {
        if (!is_scalar(d) || (d->bit_size != 16u && d->bit_size != 32u)) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return false;
        nir_load_const_instr *lc = nir_instr_as_load_const(ins);
        out = (d->bit_size == 32u) ? static_cast<int64_t>(lc->value[0].i32)
                                   : static_cast<int64_t>(lc->value[0].i16);
        return true;
    };
    auto match_b2i_one = [&](nir_def *d, nir_def *&bool_out) -> bool {
        if (!is_scalar(d) || (d->bit_size != 16u && d->bit_size != 32u)) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if ((a->op == nir_op_b2i16 || a->op == nir_op_b2i32) &&
            a->src[0].swizzle[0] == 0u && a->src[0].src.ssa->bit_size == 1u &&
            is_scalar(a->src[0].src.ssa)) {
            bool_out = a->src[0].src.ssa;
            return true;
        }
        if ((a->op == nir_op_u2u32 || a->op == nir_op_i2i32) &&
            a->src[0].swizzle[0] == 0u && is_scalar(a->src[0].src.ssa)) {
            nir_instr *inner = nir_def_instr(a->src[0].src.ssa);
            if (inner && inner->type == nir_instr_type_alu) {
                nir_alu_instr *ia = nir_instr_as_alu(inner);
                if ((ia->op == nir_op_b2i8 || ia->op == nir_op_b2i16 || ia->op == nir_op_b2i32) &&
                    ia->src[0].swizzle[0] == 0u && ia->src[0].src.ssa->bit_size == 1u &&
                    is_scalar(ia->src[0].src.ssa)) {
                    bool_out = ia->src[0].src.ssa;
                    return true;
                }
            }
        }
        if (a->op == nir_op_bcsel &&
            a->src[0].swizzle[0] == 0u && a->src[1].swizzle[0] == 0u && a->src[2].swizzle[0] == 0u &&
            a->src[0].src.ssa->bit_size == 1u && is_scalar(a->src[0].src.ssa)) {
            int64_t c1 = 0, c2 = 0;
            if (match_const_i(a->src[1].src.ssa, c1) && match_const_i(a->src[2].src.ssa, c2) &&
                c1 == 1 && c2 == 0) {
                bool_out = a->src[0].src.ssa;
                return true;
            }
        }
        return false;
    };
    auto match_iadd_const1 = [&](nir_def *d, nir_def *&base_out) -> bool {
        if (!is_scalar(d) || (d->bit_size != 16u && d->bit_size != 32u)) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (a->op != nir_op_iadd || a->src[0].swizzle[0] != 0u || a->src[1].swizzle[0] != 0u) return false;
        int64_t c = 0;
        if (match_const_i(a->src[1].src.ssa, c) && c == 1) {
            base_out = a->src[0].src.ssa;
            return true;
        }
        if (match_const_i(a->src[0].src.ssa, c) && c == 1) {
            base_out = a->src[1].src.ssa;
            return true;
        }
        return false;
    };
    auto match_iadd_b2i = [&](nir_def *d, nir_def *&base_out, nir_def *&bool_out) -> bool {
        if (!is_scalar(d) || (d->bit_size != 16u && d->bit_size != 32u)) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (a->op != nir_op_iadd || a->src[0].swizzle[0] != 0u || a->src[1].swizzle[0] != 0u) return false;
        nir_def *b = nullptr;
        if (match_b2i_one(a->src[1].src.ssa, b)) {
            base_out = a->src[0].src.ssa;
            bool_out = b;
            return true;
        }
        if (match_b2i_one(a->src[0].src.ssa, b)) {
            base_out = a->src[1].src.ssa;
            bool_out = b;
            return true;
        }
        return false;
    };
    auto next_equals_t_when_hit = [&](nir_def *next_def, nir_def *t_def, nir_def *hit_bool) -> bool {
        if (!next_def || !t_def || !hit_bool || next_def->bit_size != t_def->bit_size) return false;
        if (next_def == t_def) return true;
        nir_instr *ni = nir_def_instr(next_def);
        if (!ni || ni->type != nir_instr_type_alu) return false;
        nir_alu_instr *na = nir_instr_as_alu(ni);
        if (na->op == nir_op_bcsel &&
            na->src[0].swizzle[0] == 0u && na->src[1].swizzle[0] == 0u && na->src[2].swizzle[0] == 0u) {
            if (na->src[0].src.ssa == hit_bool && na->src[1].src.ssa == t_def) return true;
            nir_instr *ci = nir_def_instr(na->src[0].src.ssa);
            if (ci && ci->type == nir_instr_type_alu) {
                nir_alu_instr *ca = nir_instr_as_alu(ci);
                if (ca->op == nir_op_inot && ca->src[0].swizzle[0] == 0u &&
                    ca->src[0].src.ssa == hit_bool && na->src[2].src.ssa == t_def) {
                    return true;
                }
            }
        }
        nir_def *nb = nullptr, *nhit = nullptr, *tb = nullptr;
        if (match_iadd_b2i(next_def, nb, nhit) && nhit == hit_bool &&
            match_iadd_const1(t_def, tb) && nb == tb) {
            return true;
        }
        return false;
    };

    uint32_t txf_floor_folded = 0u;
    uint32_t sel_folded = 0u;
    uint32_t cmp_folded = 0u;

    // Pass A: Fold `f2u32(fadd(ffloor(x), c))` -> `f2u32(ffloor(x))` on `txf`/`txf_ms` coords.
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        bool impl_progress = false;

        auto try_fold_f2u_comp = [&](nir_def *d, uint8_t comp, nir_instr *user_instr,
                                     nir_def *&out_rep) -> bool {
            if (!d || d->bit_size != 32u || comp >= d->num_components) return false;
            nir_instr *ins = nir_def_instr(d);
            if (!ins || ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *f2u = nir_instr_as_alu(ins);
            if (f2u->op != nir_op_f2u32 || nir_alu_instr_is_exact(f2u)) return false;
            nir_def *add_def = f2u->src[0].src.ssa;
            const uint8_t add_comp = f2u->src[0].swizzle[comp];
            if (!add_def || add_def->bit_size != 32u || add_comp >= add_def->num_components) return false;
            nir_instr *add_ins = nir_def_instr(add_def);
            if (!add_ins || add_ins->type != nir_instr_type_alu) return false;
            nir_alu_instr *add = nir_instr_as_alu(add_ins);
            if (add->op != nir_op_fadd || nir_alu_instr_is_exact(add)) return false;

            nir_def *floor_src = nullptr;
            uint8_t floor_comp = 0u;
            for (int side = 0; side < 2; ++side) {
                float c = 0.0f;
                if (match_const_f32_comp(add->src[side].src.ssa, add->src[side].swizzle[add_comp], c) &&
                    c >= 0.0f && c < 1.0f) {
                    nir_def *other = add->src[1 - side].src.ssa;
                    const uint8_t ocomp = add->src[1 - side].swizzle[add_comp];
                    if (other && other->bit_size == 32u && ocomp < other->num_components) {
                        nir_instr *oi = nir_def_instr(other);
                        if (oi && oi->type == nir_instr_type_alu &&
                            nir_instr_as_alu(oi)->op == nir_op_ffloor) {
                            floor_src = other;
                            floor_comp = ocomp;
                            break;
                        }
                    }
                }
            }
            if (!floor_src) return false;
            b.cursor = nir_before_instr(user_instr);
            nir_def *fl_scalar = (floor_src->num_components == 1u && floor_comp == 0u)
                ? floor_src
                : nir_channel(&b, floor_src, floor_comp);
            out_rep = nir_f2u32(&b, fl_scalar);
            ++txf_floor_folded;
            impl_progress = true;
            return true;
        };

        nir_foreach_block (blk, impl) {
            nir_foreach_instr_safe (instr, blk) {
                if (instr->type != nir_instr_type_tex) continue;
                nir_tex_instr *tex = nir_instr_as_tex(instr);
                if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms) continue;
                const int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
                if (cidx < 0) continue;
                nir_def *coord = tex->src[cidx].src.ssa;
                if (!coord || coord->bit_size != 32u) continue;
                nir_instr *cins = nir_def_instr(coord);
                if (!cins || cins->type != nir_instr_type_alu) continue;
                nir_alu_instr *calu = nir_instr_as_alu(cins);
                if (calu->op == nir_op_vec2 || calu->op == nir_op_vec3 || calu->op == nir_op_vec4) {
                    const unsigned n = coord->num_components;
                    nir_def *comps[4] = {};
                    bool changed = false;
                    for (unsigned i = 0u; i < n && i < 4u; ++i) {
                        nir_def *rep = nullptr;
                        if (try_fold_f2u_comp(calu->src[i].src.ssa, calu->src[i].swizzle[0],
                                              &tex->instr, rep)) {
                            comps[i] = rep;
                            changed = true;
                        } else {
                            b.cursor = nir_before_instr(&tex->instr);
                            comps[i] = nir_channel(&b, calu->src[i].src.ssa, calu->src[i].swizzle[0]);
                        }
                    }
                    if (changed) {
                        b.cursor = nir_before_instr(&tex->instr);
                        nir_def *new_coord = nir_vec(&b, comps, n);
                        nir_src_rewrite(&tex->src[cidx].src, new_coord);
                    }
                } else if (calu->op == nir_op_f2u32) {
                    const unsigned n = coord->num_components;
                    nir_def *comps[4] = {};
                    bool changed = false;
                    for (unsigned i = 0u; i < n && i < 4u; ++i) {
                        nir_def *rep = nullptr;
                        if (try_fold_f2u_comp(coord, static_cast<uint8_t>(i), &tex->instr, rep)) {
                            comps[i] = rep;
                            changed = true;
                        } else {
                            b.cursor = nir_before_instr(&tex->instr);
                            comps[i] = nir_channel(&b, coord, i);
                        }
                    }
                    if (changed) {
                        b.cursor = nir_before_instr(&tex->instr);
                        nir_def *new_coord = (n == 1u) ? comps[0] : nir_vec(&b, comps, n);
                        nir_src_rewrite(&tex->src[cidx].src, new_coord);
                    }
                }
            }
        }

        // Pass B1: Collapse `bcsel(iand(A, hit), T, next)` -> `next`.
        nir_foreach_block (blk, impl) {
            nir_foreach_instr_safe (instr, blk) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *sel = nir_instr_as_alu(instr);
                if (sel->op != nir_op_bcsel || !is_scalar(&sel->def)) continue;
                if (sel->src[0].swizzle[0] != 0u || sel->src[1].swizzle[0] != 0u || sel->src[2].swizzle[0] != 0u)
                    continue;
                nir_def *cond = sel->src[0].src.ssa;
                nir_def *vt = sel->src[1].src.ssa;
                nir_def *vf = sel->src[2].src.ssa;
                if (!cond || cond->bit_size != 1u || !is_scalar(cond)) continue;
                nir_instr *ci = nir_def_instr(cond);
                if (!ci || ci->type != nir_instr_type_alu) continue;
                nir_alu_instr *ca = nir_instr_as_alu(ci);
                if (ca->op == nir_op_inot && ca->src[0].swizzle[0] == 0u) {
                    std::swap(vt, vf);
                    nir_instr *ci2 = nir_def_instr(ca->src[0].src.ssa);
                    if (!ci2 || ci2->type != nir_instr_type_alu) continue;
                    ca = nir_instr_as_alu(ci2);
                }
                if (ca->op != nir_op_iand || ca->src[0].swizzle[0] != 0u || ca->src[1].swizzle[0] != 0u)
                    continue;
                nir_def *a0 = ca->src[0].src.ssa;
                nir_def *a1 = ca->src[1].src.ssa;
                if (next_equals_t_when_hit(vf, vt, a0) || next_equals_t_when_hit(vf, vt, a1)) {
                    nir_def_replace(&sel->def, vf);
                    ++sel_folded;
                    impl_progress = true;
                }
            }
        }

        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }

    if (sel_folded > 0u) {
        nir_opt_dce(nir);
    }

    // Pass B2: Rewrite `iand(cmp(iadd(base, 1), Y), hit)` -> `iand(cmp(iadd(base, b2i(hit)), Y), hit)`
    // when `iadd(base, b2i(hit))` already exists in the same block and `iadd(base, 1)` has no other use.
    struct IncB2iEntry {
        nir_def *base;
        nir_def *hit;
        nir_def *def;
    };
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        bool impl_progress = false;
        nir_foreach_block (blk, impl) {
            std::vector<IncB2iEntry> blk_inc_b2i;
            nir_foreach_instr (ins, blk) {
                if (ins->type != nir_instr_type_alu) continue;
                nir_alu_instr *a = nir_instr_as_alu(ins);
                nir_def *base = nullptr, *hit = nullptr;
                if (match_iadd_b2i(&a->def, base, hit)) {
                    blk_inc_b2i.push_back({base, hit, &a->def});
                }
            }
            if (blk_inc_b2i.empty()) continue;

            nir_foreach_instr_safe (instr, blk) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *andi = nir_instr_as_alu(instr);
                if (andi->op != nir_op_iand || !is_scalar(&andi->def) || andi->def.bit_size != 1u ||
                    andi->src[0].swizzle[0] != 0u || andi->src[1].swizzle[0] != 0u) {
                    continue;
                }
                for (int cside = 0; cside < 2; ++cside) {
                    nir_def *cmp_def = andi->src[cside].src.ssa;
                    nir_def *hit = andi->src[1 - cside].src.ssa;
                    if (!cmp_def || !hit || cmp_def->bit_size != 1u || hit->bit_size != 1u) continue;
                    nir_instr *cmp_ins = nir_def_instr(cmp_def);
                    if (!cmp_ins || cmp_ins->type != nir_instr_type_alu) continue;
                    nir_alu_instr *cmp = nir_instr_as_alu(cmp_ins);
                    if (cmp->op != nir_op_ige && cmp->op != nir_op_ilt &&
                        cmp->op != nir_op_uge && cmp->op != nir_op_ult &&
                        cmp->op != nir_op_ieq && cmp->op != nir_op_ine) {
                        continue;
                    }
                    if (cmp->src[0].swizzle[0] != 0u || cmp->src[1].swizzle[0] != 0u) continue;
                    if (count_uses(cmp_def) != 1u) continue;

                    bool matched = false;
                    for (int tside = 0; tside < 2 && !matched; ++tside) {
                        nir_def *t_def = cmp->src[tside].src.ssa;
                        nir_def *other = cmp->src[1 - tside].src.ssa;
                        nir_def *base = nullptr;
                        if (!match_iadd_const1(t_def, base)) continue;
                        if (count_uses(t_def) != 1u) continue;
                        bool has_sibling = false;
                        for (const auto &ent : blk_inc_b2i) {
                            if (ent.base == base && ent.hit == hit) {
                                has_sibling = true;
                                break;
                            }
                        }
                        if (!has_sibling) continue;

                        b.cursor = nir_before_instr(&andi->instr);
                        nir_def *b2i = (base->bit_size == 32u) ? nir_b2i32(&b, hit) : nir_b2i16(&b, hit);
                        nir_def *hn = nir_iadd(&b, base, b2i);
                        nir_def *lhs = (tside == 0) ? hn : other;
                        nir_def *rhs = (tside == 0) ? other : hn;
                        nir_def *new_cmp = nir_build_alu2(&b, cmp->op, lhs, rhs);
                        nir_src_rewrite(&andi->src[cside].src, new_cmp);
                        ++cmp_folded;
                        impl_progress = true;
                        matched = true;
                    }
                    if (matched) break;
                }
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }

    if (txf_floor_folded + sel_folded + cmp_folded > 0u) {
        nir_opt_cse(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] TXF-FLOOR-INC-OPT stg=%u txf_floor=%u sel=%u cmp=%u\n",
                         static_cast<unsigned>(nir->info.stage),
                         txf_floor_folded, sel_folded, cmp_folded);
        }
    }
}

// v342: Strength-reduce simple 32-bit loop counter PHIs `(init, phi + 1)` whose ONLY non-exit
// loop uses are `(phi + base) << k` / `(phi + base) * stride` / `phi << k` / `phi * stride`
// (e.g. WLE #06 cluster light loops `<< 3` & `* 52`, SNL #05/#59 light loops `<< 1` & `* 19`).
// Eliminates per-iteration `add.u + shl.b / mull.u + madsh.m16 + 7-8 NOPs` and frees `base`.
void loop_iv_strength_reduce(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_LOOP_IV_SR");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_inside_loop = [](nir_block *blk, nir_loop *lp) -> bool {
        if (!blk || !lp) return false;
        for (nir_cf_node *n = blk->cf_node.parent; n != nullptr; n = n->parent) {
            if (n == &lp->cf_node) return true;
        }
        return false;
    };
    auto match_const_u32 = [](nir_def *d, uint32_t &out) -> bool {
        if (!d || d->num_components != 1u || d->bit_size != 32u) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return false;
        out = nir_instr_as_load_const(ins)->value[0].u32;
        return true;
    };
    auto is_def_outside_loop = [&](nir_def *d, nir_loop *lp) -> bool {
        if (!d) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins || !ins->block) return false;
        if (!is_inside_loop(ins->block, lp)) return true;
        // An in-loop scalar u32 load_const is value-invariant, but MUST be
        // re-materialized at `preheader` in `emit_scaled()` instead of being
        // referenced directly from `preheader` (which violates SSA dominance
        // and causes reverse-order nir_opt_dce / ir3 compile_assert crashes).
        uint32_t dummy = 0u;
        return match_const_u32(d, dummy);
    };
    auto match_scale = [&](nir_alu_instr *a, nir_def *expected_x, uint32_t &stride_out) -> bool {
        if (!a || a->def.num_components != 1u || a->def.bit_size != 32u) return false;
        if (a->src[0].swizzle[0] != 0u || a->src[1].swizzle[0] != 0u) return false;
        if (a->op == nir_op_ishl) {
            if (a->src[0].src.ssa != expected_x) return false;
            uint32_t k = 0u;
            if (!match_const_u32(a->src[1].src.ssa, k) || k < 1u || k > 6u) return false;
            stride_out = 1u << k;
            return true;
        }
        if (a->op == nir_op_imul || a->op == nir_op_umul24 || a->op == nir_op_imul24) {
            nir_def *s0 = a->src[0].src.ssa;
            nir_def *s1 = a->src[1].src.ssa;
            uint32_t s = 0u;
            if (s0 == expected_x && match_const_u32(s1, s)) {
                // ok
            } else if (s1 == expected_x && match_const_u32(s0, s)) {
                // ok
            } else {
                return false;
            }
            if (s < 2u || s > 256u || static_cast<unsigned>(__builtin_ctz(s)) > 6u) return false;
            stride_out = s;
            return true;
        }
        return false;
    };

    struct ExitCmp {
        nir_alu_instr *alu;
        bool is_step;
        unsigned bound_idx;
        nir_def *bound;
    };

    uint32_t total_reduced = 0u;
    nir_foreach_function_impl (impl, nir) {
        std::vector<nir_loop *> loops;
        std::function<void(exec_list *)> collect_loops = [&](exec_list *cf_list) {
            foreach_list_typed (nir_cf_node, cf, node, cf_list) {
                if (cf->type == nir_cf_node_if) {
                    nir_if *nif = nir_cf_node_as_if(cf);
                    collect_loops(&nif->then_list);
                    collect_loops(&nif->else_list);
                } else if (cf->type == nir_cf_node_loop) {
                    nir_loop *lp = nir_cf_node_as_loop(cf);
                    loops.push_back(lp);
                    collect_loops(&lp->body);
                }
            }
        };
        collect_loops(&impl->body);
        if (loops.empty()) continue;

        nir_builder b = nir_builder_create(impl);
        bool impl_progress = false;

        for (nir_loop *loop : loops) {
            nir_cf_node *prev_cf = nir_cf_node_prev(&loop->cf_node);
            if (!prev_cf || prev_cf->type != nir_cf_node_block) continue;
            nir_block *preheader = nir_cf_node_as_block(prev_cf);
            nir_block *header = nir_loop_first_block(loop);
            if (!header) continue;

            std::vector<nir_phi_instr *> cand_phis;
            nir_foreach_phi (phi, header) {
                if (phi->def.num_components == 1u && phi->def.bit_size == 32u) {
                    cand_phis.push_back(phi);
                }
            }

            for (nir_phi_instr *phi : cand_phis) {
                nir_def *init_def = nullptr;
                nir_def *back_def = nullptr;
                nir_block *back_pred = nullptr;
                unsigned src_count = 0u;
                nir_foreach_phi_src (psrc, phi) {
                    ++src_count;
                    if (psrc->pred == preheader) {
                        init_def = psrc->src.ssa;
                    } else if (is_inside_loop(psrc->pred, loop)) {
                        back_def = psrc->src.ssa;
                        back_pred = psrc->pred;
                    }
                }
                if (src_count != 2u || !init_def || !back_def || !back_pred) continue;
                if (init_def->num_components != 1u || init_def->bit_size != 32u) continue;
                if (back_def->num_components != 1u || back_def->bit_size != 32u) continue;

                nir_instr *step_ins = nir_def_instr(back_def);
                if (!step_ins || step_ins->type != nir_instr_type_alu ||
                    !is_inside_loop(step_ins->block, loop)) continue;
                nir_alu_instr *step_alu = nir_instr_as_alu(step_ins);
                if (step_alu->op != nir_op_iadd ||
                    step_alu->src[0].swizzle[0] != 0u || step_alu->src[1].swizzle[0] != 0u) {
                    continue;
                }
                uint32_t step_k = 0u;
                const bool step_ok =
                    (step_alu->src[0].src.ssa == &phi->def && match_const_u32(step_alu->src[1].src.ssa, step_k) && step_k == 1u) ||
                    (step_alu->src[1].src.ssa == &phi->def && match_const_u32(step_alu->src[0].src.ssa, step_k) && step_k == 1u);
                if (!step_ok) continue;

                std::vector<ExitCmp> exit_cmps;
                bool step_uses_ok = true;
                nir_foreach_use_including_if (u, back_def) {
                    if (nir_src_is_if(u)) {
                        step_uses_ok = false;
                        break;
                    }
                    nir_instr *ui = nir_src_use_instr(u);
                    if (!ui) {
                        step_uses_ok = false;
                        break;
                    }
                    if (ui == &phi->instr) continue;
                    if (ui->type == nir_instr_type_alu && is_inside_loop(ui->block, loop)) {
                        nir_alu_instr *ua = nir_instr_as_alu(ui);
                        if ((ua->op == nir_op_ieq || ua->op == nir_op_ine) &&
                            ua->def.num_components == 1u && ua->def.bit_size == 1u &&
                            ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                            const bool lhs_is_s = (ua->src[0].src.ssa == back_def);
                            const bool rhs_is_s = (ua->src[1].src.ssa == back_def);
                            if (lhs_is_s != rhs_is_s) {
                                const unsigned bidx = lhs_is_s ? 1u : 0u;
                                nir_def *bound = ua->src[bidx].src.ssa;
                                if (bound && bound->num_components == 1u && bound->bit_size == 32u &&
                                    is_def_outside_loop(bound, loop)) {
                                    exit_cmps.push_back({ua, true, bidx, bound});
                                    continue;
                                }
                            }
                        }
                    }
                    step_uses_ok = false;
                    break;
                }
                if (!step_uses_ok) continue;

                bool have_form = false;
                nir_def *common_base = nullptr;
                uint32_t common_stride = 0u;
                std::vector<nir_alu_instr *> scale_alus;
                bool phi_uses_ok = true;
                nir_foreach_use_including_if (u, &phi->def) {
                    if (nir_src_is_if(u)) {
                        phi_uses_ok = false;
                        break;
                    }
                    nir_instr *ui = nir_src_use_instr(u);
                    if (!ui) {
                        phi_uses_ok = false;
                        break;
                    }
                    if (ui == &step_alu->instr) continue;
                    if (ui->type != nir_instr_type_alu || !is_inside_loop(ui->block, loop)) {
                        phi_uses_ok = false;
                        break;
                    }
                    nir_alu_instr *ua = nir_instr_as_alu(ui);
                    if ((ua->op == nir_op_ieq || ua->op == nir_op_ine) &&
                        ua->def.num_components == 1u && ua->def.bit_size == 1u &&
                        ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                        const bool lhs_is_p = (ua->src[0].src.ssa == &phi->def);
                        const bool rhs_is_p = (ua->src[1].src.ssa == &phi->def);
                        if (lhs_is_p != rhs_is_p) {
                            const unsigned bidx = lhs_is_p ? 1u : 0u;
                            nir_def *bound = ua->src[bidx].src.ssa;
                            if (bound && bound->num_components == 1u && bound->bit_size == 32u &&
                                is_def_outside_loop(bound, loop)) {
                                exit_cmps.push_back({ua, false, bidx, bound});
                                continue;
                            }
                        }
                        phi_uses_ok = false;
                        break;
                    }
                    uint32_t s = 0u;
                    if (match_scale(ua, &phi->def, s)) {
                        if (!have_form) {
                            have_form = true;
                            common_base = nullptr;
                            common_stride = s;
                        } else if (common_base != nullptr || common_stride != s) {
                            phi_uses_ok = false;
                            break;
                        }
                        scale_alus.push_back(ua);
                        continue;
                    }
                    if (ua->op == nir_op_iadd &&
                        ua->def.num_components == 1u && ua->def.bit_size == 32u &&
                        ua->src[0].swizzle[0] == 0u && ua->src[1].swizzle[0] == 0u) {
                        const bool lhs_is_p = (ua->src[0].src.ssa == &phi->def);
                        const bool rhs_is_p = (ua->src[1].src.ssa == &phi->def);
                        if (lhs_is_p == rhs_is_p) {
                            phi_uses_ok = false;
                            break;
                        }
                        nir_def *cand_base = lhs_is_p ? ua->src[1].src.ssa : ua->src[0].src.ssa;
                        if (!cand_base || cand_base->num_components != 1u || cand_base->bit_size != 32u ||
                            !is_def_outside_loop(cand_base, loop)) {
                            phi_uses_ok = false;
                            break;
                        }
                        // Ensure `cand_base` has no uses outside `loop` so replacing it with
                        // `addr_phi` cannot extend its live range or add register pressure.
                        bool base_used_outside = false;
                        nir_foreach_use_including_if (bu, cand_base) {
                            if (nir_src_is_if(bu)) {
                                base_used_outside = true;
                                break;
                            }
                            nir_instr *bui = nir_src_use_instr(bu);
                            if (!bui || !is_inside_loop(bui->block, loop)) {
                                base_used_outside = true;
                                break;
                            }
                        }
                        if (base_used_outside) {
                            phi_uses_ok = false;
                            break;
                        }
                        bool add_uses_ok = true;
                        uint32_t add_scale_cnt = 0u;
                        nir_foreach_use_including_if (au, &ua->def) {
                            if (nir_src_is_if(au)) {
                                add_uses_ok = false;
                                break;
                            }
                            nir_instr *aui = nir_src_use_instr(au);
                            if (!aui || aui->type != nir_instr_type_alu ||
                                !is_inside_loop(aui->block, loop)) {
                                add_uses_ok = false;
                                break;
                            }
                            nir_alu_instr *sua = nir_instr_as_alu(aui);
                            uint32_t ss = 0u;
                            if (!match_scale(sua, &ua->def, ss)) {
                                add_uses_ok = false;
                                break;
                            }
                            if (!have_form) {
                                have_form = true;
                                common_base = cand_base;
                                common_stride = ss;
                            } else if (common_base != cand_base || common_stride != ss) {
                                add_uses_ok = false;
                                break;
                            }
                            scale_alus.push_back(sua);
                            ++add_scale_cnt;
                        }
                        if (!add_uses_ok || add_scale_cnt == 0u) {
                            phi_uses_ok = false;
                            break;
                        }
                        continue;
                    }
                    phi_uses_ok = false;
                    break;
                }
                if (!phi_uses_ok || !have_form || scale_alus.empty() || common_stride < 2u) continue;

                // Skip byte-offset expressions feeding `load_ubo`: Mesa's `ir3_nir_lower_ubo_vec4`
                // later divides 16-byte-aligned UBO offsets by 16 (`>> 4`) and folds `(i * 16*S) >> 4`
                // into `umul24(i, S)` / `i << k`; replacing `i * 16*S` with a byte-stepping PHI here
                // would hide 16-byte alignment from `ubo_off_is_aligned16` and emit extra `shr.b 4` ops.
                auto feeds_load_ubo = [](nir_def *root) -> bool {
                    std::vector<std::pair<nir_def *, int>> work;
                    work.push_back({root, 0});
                    while (!work.empty()) {
                        auto [cur, depth] = work.back();
                        work.pop_back();
                        bool hit = false;
                        nir_foreach_use (u, cur) {
                            nir_instr *ui = nir_src_use_instr(u);
                            if (!ui) continue;
                            if (ui->type == nir_instr_type_intrinsic) {
                                nir_intrinsic_op iop = nir_instr_as_intrinsic(ui)->intrinsic;
                                if (iop == nir_intrinsic_load_ubo || iop == nir_intrinsic_load_ubo_vec4) {
                                    hit = true;
                                    break;
                                }
                            } else if (ui->type == nir_instr_type_alu && depth < 4) {
                                nir_alu_instr *ua = nir_instr_as_alu(ui);
                                if (ua->op == nir_op_iadd || ua->op == nir_op_ior ||
                                    ua->op == nir_op_mov || ua->op == nir_op_vec2 ||
                                    ua->op == nir_op_vec3 || ua->op == nir_op_vec4) {
                                    work.push_back({&ua->def, depth + 1});
                                }
                            }
                        }
                        if (hit) return true;
                    }
                    return false;
                };
                bool any_ubo_user = false;
                for (nir_alu_instr *sua : scale_alus) {
                    if (feeds_load_ubo(&sua->def)) {
                        any_ubo_user = true;
                        break;
                    }
                }
                if (any_ubo_user) continue;

                auto emit_scaled = [&](nir_def *x) -> nir_def * {
                    uint32_t xc = 0u;
                    const bool x_is_const = match_const_u32(x, xc);
                    uint32_t bc = 0u;
                    const bool base_is_const = common_base && match_const_u32(common_base, bc);

                    // Always fold or re-materialize constants at `preheader` (`b.cursor`)
                    // so an in-loop `load_const` SSA def is never referenced before its def.
                    if (x_is_const && (!common_base || base_is_const)) {
                        const uint32_t val = (xc + (base_is_const ? bc : 0u)) * common_stride;
                        return nir_imm_int(&b, static_cast<int>(val));
                    }

                    nir_def *sum = nullptr;
                    if (!common_base) {
                        sum = x;
                    } else if (x_is_const) {
                        sum = (xc == 0u) ? common_base : nir_iadd_imm(&b, common_base, xc);
                    } else if (base_is_const) {
                        sum = (bc == 0u) ? x : nir_iadd_imm(&b, x, bc);
                    } else {
                        sum = nir_iadd(&b, x, common_base);
                    }
                    if ((common_stride & (common_stride - 1u)) == 0u) {
                        return nir_ishl_imm(&b, sum, static_cast<unsigned>(__builtin_ctz(common_stride)));
                    }
                    return nir_imul_imm(&b, sum, common_stride);
                };

                b.cursor = nir_after_block_before_jump(preheader);
                nir_def *addr_init = emit_scaled(init_def);
                std::unordered_map<nir_def *, nir_def *> bound_to_end;
                for (const ExitCmp &ec : exit_cmps) {
                    if (bound_to_end.find(ec.bound) == bound_to_end.end()) {
                        bound_to_end.emplace(ec.bound, emit_scaled(ec.bound));
                    }
                }

                nir_phi_instr *addr_phi = nir_phi_instr_create(nir);
                nir_def_init(&addr_phi->instr, &addr_phi->def, 1, 32);

                b.cursor = nir_before_instr(&step_alu->instr);
                nir_def *addr_next = nir_iadd_imm(&b, &addr_phi->def, common_stride);

                // Add all phi srcs BEFORE inserting `addr_phi` so `nir_instr_insert_before`
                // registers every `phi_src` into its source def's `uses` list (otherwise DCE
                // would delete `addr_init`).
                nir_phi_instr_add_src(addr_phi, preheader, addr_init);
                nir_phi_instr_add_src(addr_phi, back_pred, addr_next);
                nir_instr_insert_before(&phi->instr, &addr_phi->instr);

                for (nir_alu_instr *sua : scale_alus) {
                    nir_def_replace(&sua->def, &addr_phi->def);
                }
                for (const ExitCmp &ec : exit_cmps) {
                    nir_src_rewrite(&ec.alu->src[1u - ec.bound_idx].src,
                                    ec.is_step ? addr_next : &addr_phi->def);
                    nir_src_rewrite(&ec.alu->src[ec.bound_idx].src, bound_to_end[ec.bound]);
                }

                ++total_reduced;
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (total_reduced > 0u) {
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] LOOP-IV-SR stg=%u reduced=%u\n",
                         static_cast<unsigned>(nir->info.stage), total_reduced);
        }
    }
}

// v342: Loop-invariant FP32 affine reassociation right before `run_nm_licm` (guarded by
// `pre_licm_nir` occupancy/spill fallback). On direct loop-body blocks (`cf_node.parent == loop`):
//   (A) `fmad(inv_a, inv_b, var_c)` -> `fadd(fmul(inv_a, inv_b), var_c)`
//   (B) `fadd(inv1, fadd(inv2, var_x))` -> `fadd(fadd(inv1, inv2), var_x)`
//   (C1) `fmul(inv_c, fadd(inv_b, var_x))` -> `fmad(var_x, inv_c, fmul(inv_b, inv_c))`
//   (C2) `fmul(inv_c, fmad(var_x, inv_a, inv_b))` -> `fmad(var_x, fmul(inv_a, inv_c), fmul(inv_b, inv_c))`
// Lets `run_nm_licm` hoist all invariant subexpressions (e.g. SNL #75 `l117`/`l184`: collapses
// 4 ALU ops + 9 NOPs -> 1 `mad.f32` and folds post-cos/sin `mul c0.x`/`c0.y` into `mad.f32`).
bool reassociate_loop_invariant_affine(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_LOOP_AFFINE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return false;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_inv = [](auto &&self, nir_def *d, nir_loop *lp, int depth) -> bool {
        if (!d) return false;
        nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) return true;
        bool inside = false;
        for (nir_cf_node *cf = ins->block ? &ins->block->cf_node : nullptr; cf; cf = cf->parent) {
            if (cf == &lp->cf_node) {
                inside = true;
                break;
            }
        }
        if (!inside) return true;
        if (depth >= 4 || ins->type != nir_instr_type_alu) return false;
        nir_alu_instr *a = nir_instr_as_alu(ins);
        if (nir_alu_instr_is_exact(a)) return false;
        switch (a->op) {
            case nir_op_fadd:
            case nir_op_fmul:
            case nir_op_fmad:
            case nir_op_ffma:
            case nir_op_fneg:
            case nir_op_fabs: {
                const unsigned nsrc = nir_op_infos[a->op].num_inputs;
                for (unsigned i = 0; i < nsrc; ++i) {
                    if (!self(self, a->src[i].src.ssa, lp, depth + 1)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    };
    auto check_inv = [&](nir_def *d, nir_loop *lp) -> bool {
        return is_inv(is_inv, d, lp, 0);
    };
    auto count_uses = [](const nir_def *d) -> uint32_t {
        uint32_t cnt = 0u;
        nir_foreach_use_including_if (u, d) {
            (void)u;
            ++cnt;
        }
        return cnt;
    };

    uint32_t total_rewrites = 0u;
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        for (int pass = 0; pass < 3; ++pass) {
            bool pass_progress = false;
            nir_foreach_block (block, impl) {
                if (!block->cf_node.parent || block->cf_node.parent->type != nir_cf_node_loop) continue;
                nir_loop *lp = nir_cf_node_as_loop(block->cf_node.parent);
                nir_foreach_instr_safe (instr, block) {
                    if (instr->type != nir_instr_type_alu) continue;
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.num_components != 1u || alu->def.bit_size != 32u ||
                        nir_alu_instr_is_exact(alu)) {
                        continue;
                    }
                    b.cursor = nir_before_instr(instr);

                    if ((alu->op == nir_op_fmad || alu->op == nir_op_ffma) &&
                        alu->src[0].swizzle[0] == 0u && alu->src[1].swizzle[0] == 0u &&
                        alu->src[2].swizzle[0] == 0u) {
                        nir_def *s0 = alu->src[0].src.ssa;
                        nir_def *s1 = alu->src[1].src.ssa;
                        nir_def *s2 = alu->src[2].src.ssa;
                        if (check_inv(s0, lp) && check_inv(s1, lp) && !check_inv(s2, lp)) {
                            nir_def *rep = nir_fadd(&b, nir_fmul(&b, s0, s1), s2);
                            nir_def_replace(&alu->def, rep);
                            ++total_rewrites;
                            pass_progress = true;
                            continue;
                        }
                    } else if (alu->op == nir_op_fadd &&
                               alu->src[0].swizzle[0] == 0u && alu->src[1].swizzle[0] == 0u) {
                        nir_def *s0 = alu->src[0].src.ssa;
                        nir_def *s1 = alu->src[1].src.ssa;
                        const bool i0 = check_inv(s0, lp);
                        const bool i1 = check_inv(s1, lp);
                        if (i0 != i1) {
                            nir_def *inv1 = i0 ? s0 : s1;
                            nir_def *inner = i0 ? s1 : s0;
                            if (count_uses(inner) == 1u) {
                                nir_instr *iins = nir_def_instr(inner);
                                if (iins && iins->type == nir_instr_type_alu && iins->block == block) {
                                    nir_alu_instr *ia = nir_instr_as_alu(iins);
                                    if (ia->op == nir_op_fadd && !nir_alu_instr_is_exact(ia) &&
                                        ia->def.num_components == 1u && ia->def.bit_size == 32u &&
                                        ia->src[0].swizzle[0] == 0u && ia->src[1].swizzle[0] == 0u) {
                                        nir_def *a0 = ia->src[0].src.ssa;
                                        nir_def *a1 = ia->src[1].src.ssa;
                                        const bool ai0 = check_inv(a0, lp);
                                        const bool ai1 = check_inv(a1, lp);
                                        if (ai0 != ai1) {
                                            nir_def *inv2 = ai0 ? a0 : a1;
                                            nir_def *var_x = ai0 ? a1 : a0;
                                            nir_def *rep = nir_fadd(&b, nir_fadd(&b, inv1, inv2), var_x);
                                            nir_def_replace(&alu->def, rep);
                                            ++total_rewrites;
                                            pass_progress = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    } else if (alu->op == nir_op_fmul &&
                               alu->src[0].swizzle[0] == 0u && alu->src[1].swizzle[0] == 0u) {
                        nir_def *s0 = alu->src[0].src.ssa;
                        nir_def *s1 = alu->src[1].src.ssa;
                        const bool i0 = check_inv(s0, lp);
                        const bool i1 = check_inv(s1, lp);
                        if (i0 != i1) {
                            nir_def *inv_c = i0 ? s0 : s1;
                            nir_def *inner = i0 ? s1 : s0;
                            if (count_uses(inner) == 1u) {
                                nir_instr *iins = nir_def_instr(inner);
                                if (iins && iins->type == nir_instr_type_alu && iins->block == block) {
                                    nir_alu_instr *ia = nir_instr_as_alu(iins);
                                    if (ia->def.num_components == 1u && ia->def.bit_size == 32u &&
                                        !nir_alu_instr_is_exact(ia)) {
                                        if (ia->op == nir_op_fadd &&
                                            ia->src[0].swizzle[0] == 0u && ia->src[1].swizzle[0] == 0u) {
                                            nir_def *a0 = ia->src[0].src.ssa;
                                            nir_def *a1 = ia->src[1].src.ssa;
                                            const bool ai0 = check_inv(a0, lp);
                                            const bool ai1 = check_inv(a1, lp);
                                            if (ai0 != ai1) {
                                                nir_def *inv_b = ai0 ? a0 : a1;
                                                nir_def *var_x = ai0 ? a1 : a0;
                                                // Also check if `var_x` is a single-use `fmul(var_y, inv_a)`
                                                // (pre-late-algebraic `fadd(fmul(var_y, inv_a), inv_b)` before
                                                // `fmad` fusion): distribute `inv_c` into BOTH `inv_a` and `inv_b`!
                                                nir_def *var_y = nullptr;
                                                nir_def *inv_a = nullptr;
                                                if (count_uses(var_x) == 1u) {
                                                    nir_instr *mins = nir_def_instr(var_x);
                                                    if (mins && mins->type == nir_instr_type_alu && mins->block == block) {
                                                        nir_alu_instr *ma = nir_instr_as_alu(mins);
                                                        if (ma->op == nir_op_fmul && !nir_alu_instr_is_exact(ma) &&
                                                            ma->def.num_components == 1u && ma->def.bit_size == 32u &&
                                                            ma->src[0].swizzle[0] == 0u && ma->src[1].swizzle[0] == 0u) {
                                                            nir_def *x0 = ma->src[0].src.ssa;
                                                            nir_def *x1 = ma->src[1].src.ssa;
                                                            const bool xi0 = check_inv(x0, lp);
                                                            const bool xi1 = check_inv(x1, lp);
                                                            if (xi0 != xi1) {
                                                                inv_a = xi0 ? x0 : x1;
                                                                var_y = xi0 ? x1 : x0;
                                                            }
                                                        }
                                                    }
                                                }
                                                nir_def *rep = (var_y && inv_a)
                                                    ? nir_fmad(&b, var_y,
                                                               nir_fmul(&b, inv_a, inv_c),
                                                               nir_fmul(&b, inv_b, inv_c))
                                                    : nir_fmad(&b, var_x, inv_c, nir_fmul(&b, inv_b, inv_c));
                                                nir_def_replace(&alu->def, rep);
                                                ++total_rewrites;
                                                pass_progress = true;
                                                continue;
                                            }
                                        } else if ((ia->op == nir_op_fmad || ia->op == nir_op_ffma) &&
                                                   ia->src[0].swizzle[0] == 0u && ia->src[1].swizzle[0] == 0u &&
                                                   ia->src[2].swizzle[0] == 0u) {
                                            nir_def *m0 = ia->src[0].src.ssa;
                                            nir_def *m1 = ia->src[1].src.ssa;
                                            nir_def *m2 = ia->src[2].src.ssa;
                                            const bool mi0 = check_inv(m0, lp);
                                            const bool mi1 = check_inv(m1, lp);
                                            if (mi0 != mi1 && check_inv(m2, lp)) {
                                                nir_def *inv_a = mi0 ? m0 : m1;
                                                nir_def *var_x = mi0 ? m1 : m0;
                                                nir_def *rep = nir_fmad(&b, var_x,
                                                                        nir_fmul(&b, inv_a, inv_c),
                                                                        nir_fmul(&b, m2, inv_c));
                                                nir_def_replace(&alu->def, rep);
                                                ++total_rewrites;
                                                pass_progress = true;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!pass_progress) break;
            nir_progress(true, impl, nir_metadata_control_flow);
        }
    }
    if (total_rewrites > 0u) {
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] LOOP-AFFINE stg=%u rewrites=%u\n",
                         static_cast<unsigned>(nir->info.stage), total_rewrites);
        }
        return true;
    }
    return false;
}

// Promote 16-bit loop-carried float PHI components whose ONLY external uses are `f2f32`
// (and whose external incoming definitions are preheader/constant/conditional-if) to 32-bit
// (v338, e.g. WLE #67 MediumLightRenderer's 6 cascade matrix-row PHIs: moves 6x `cov.f16f32`
// out of the unconditional 24-step raymarch body into the rare `cascade != prev_cascade` branch).
// Bit-exact IEEE-754 identity: `f2f32(phi(v1, v2)) === phi(f2f32(v1), f2f32(v2))`.
bool promote_f2f32_loop_phis(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_PROMOTE_F2F32_PHI");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return false;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_inside_loop = [](nir_block *blk, nir_loop *loop) -> bool {
        if (!blk || !loop) return false;
        for (nir_cf_node *n = blk->cf_node.parent; n != nullptr; n = n->parent) {
            if (n == &loop->cf_node) return true;
        }
        return false;
    };
    auto is_under_if_in_loop = [](nir_block *blk, nir_loop *loop) -> bool {
        if (!blk || !loop) return false;
        bool saw_if = false;
        for (nir_cf_node *n = blk->cf_node.parent; n != nullptr; n = n->parent) {
            if (n == &loop->cf_node) return saw_if;
            if (n->type == nir_cf_node_if) saw_if = true;
        }
        return false;
    };

    bool any_progress = false;
    uint32_t total_promoted = 0u;
    nir_foreach_function_impl (impl, nir) {
        std::vector<nir_phi_instr *> phis16;
        std::unordered_map<nir_phi_instr *, size_t> phi_idx;
        nir_foreach_block (block, impl) {
            nir_foreach_phi (phi, block) {
                if (phi->def.num_components == 1u && phi->def.bit_size == 16u) {
                    phi_idx.emplace(phi, phis16.size());
                    phis16.push_back(phi);
                }
            }
        }
        if (phis16.empty()) continue;

        // Build undirected adjacency among 16-bit scalar PHIs connected by def->use.
        std::vector<std::vector<size_t>> adj(phis16.size());
        for (size_t i = 0; i < phis16.size(); ++i) {
            nir_phi_instr *p = phis16[i];
            nir_foreach_phi_src (psrc, p) {
                if (!psrc->src.ssa) continue;
                nir_instr *dins = nir_def_instr(psrc->src.ssa);
                if (dins && dins->type == nir_instr_type_phi) {
                    auto it = phi_idx.find(nir_instr_as_phi(dins));
                    if (it != phi_idx.end() && it->second != i) {
                        adj[i].push_back(it->second);
                        adj[it->second].push_back(i);
                    }
                }
            }
        }

        std::vector<uint8_t> visited(phis16.size(), 0u);
        std::unordered_map<nir_loop *, uint32_t> promoted_per_loop;
        nir_builder b = nir_builder_create(impl);
        bool impl_progress = false;

        for (size_t start = 0; start < phis16.size(); ++start) {
            if (visited[start]) continue;
            std::vector<nir_phi_instr *> comp;
            std::unordered_set<nir_phi_instr *> comp_set;
            std::vector<size_t> q;
            q.push_back(start);
            visited[start] = 1u;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                size_t cur = q[qi];
                comp.push_back(phis16[cur]);
                comp_set.insert(phis16[cur]);
                for (size_t nxt : adj[cur]) {
                    if (!visited[nxt]) {
                        visited[nxt] = 1u;
                        q.push_back(nxt);
                    }
                }
            }

            // Require exactly one loop-header PHI loop and all component PHIs inside that loop.
            nir_loop *target_loop = nullptr;
            bool multi_loop = false;
            for (nir_phi_instr *p : comp) {
                nir_block *blk = p->instr.block;
                if (blk && blk->cf_node.parent &&
                    blk->cf_node.parent->type == nir_cf_node_loop) {
                    nir_loop *lp = nir_cf_node_as_loop(blk->cf_node.parent);
                    if (blk == nir_loop_first_block(lp)) {
                        if (!target_loop) {
                            target_loop = lp;
                        } else if (target_loop != lp) {
                            multi_loop = true;
                            break;
                        }
                    }
                }
            }
            if (!target_loop || multi_loop) continue;
            if (promoted_per_loop[target_loop] >= 8u) continue;

            bool ok = true;
            for (nir_phi_instr *p : comp) {
                if (!is_inside_loop(p->instr.block, target_loop)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            // Every external use of every PHI in `comp` must be a scalar `f2f32`,
            // with at least one `f2f32` running unconditionally inside `target_loop`.
            std::vector<nir_alu_instr *> f2f32_uses;
            std::unordered_set<nir_alu_instr *> f2f32_seen;
            uint32_t uncond_loop_uses = 0u;
            for (nir_phi_instr *p : comp) {
                nir_foreach_use_including_if (u, &p->def) {
                    if (nir_src_is_if(u)) {
                        ok = false;
                        break;
                    }
                    nir_instr *ui = nir_src_use_instr(u);
                    if (!ui) {
                        ok = false;
                        break;
                    }
                    if (ui->type == nir_instr_type_phi &&
                        comp_set.count(nir_instr_as_phi(ui))) {
                        continue;
                    }
                    if (ui->type != nir_instr_type_alu) {
                        ok = false;
                        break;
                    }
                    nir_alu_instr *ualu = nir_instr_as_alu(ui);
                    if (ualu->op != nir_op_f2f32 || ualu->def.num_components != 1u ||
                        ualu->def.bit_size != 32u || ualu->src[0].swizzle[0] != 0u) {
                        ok = false;
                        break;
                    }
                    if (f2f32_seen.insert(ualu).second) {
                        f2f32_uses.push_back(ualu);
                        if (ualu->instr.block &&
                            ualu->instr.block->cf_node.parent == &target_loop->cf_node) {
                            ++uncond_loop_uses;
                        }
                    }
                }
                if (!ok) break;
            }
            if (!ok || uncond_loop_uses == 0u || f2f32_uses.empty()) continue;

            // Every external incoming edge must be outside the loop, constant, or under a
            // nested `nir_if` inside the loop so dynamic `cov.f16f32` count strictly drops.
            for (nir_phi_instr *p : comp) {
                nir_foreach_phi_src (psrc, p) {
                    nir_def *sv = psrc->src.ssa;
                    if (!sv || sv->num_components != 1u || sv->bit_size != 16u) {
                        ok = false;
                        break;
                    }
                    nir_instr *dins = nir_def_instr(sv);
                    if (dins && dins->type == nir_instr_type_phi &&
                        comp_set.count(nir_instr_as_phi(dins))) {
                        continue;
                    }
                    const bool ext_ok =
                        !is_inside_loop(psrc->pred, target_loop) ||
                        is_under_if_in_loop(psrc->pred, target_loop) ||
                        nir_src_is_const(psrc->src);
                    if (!ext_ok) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            if (!ok) continue;

            // Promote every PHI in `comp` to 32-bit and hoist `f2f32` onto external incoming edges.
            for (nir_phi_instr *p : comp) {
                p->def.bit_size = 32u;
            }
            std::unordered_map<uint64_t, nir_def *> edge_memo;
            for (nir_phi_instr *p : comp) {
                nir_foreach_phi_src (psrc, p) {
                    nir_def *sv = psrc->src.ssa;
                    nir_instr *dins = nir_def_instr(sv);
                    if (dins && dins->type == nir_instr_type_phi &&
                        comp_set.count(nir_instr_as_phi(dins))) {
                        continue;
                    }
                    const uint64_t ekey =
                        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(psrc->pred)) *
                         1315423911ULL) ^
                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sv));
                    nir_def *conv = nullptr;
                    auto mit = edge_memo.find(ekey);
                    if (mit != edge_memo.end()) {
                        conv = mit->second;
                    } else {
                        b.cursor = nir_after_block_before_jump(psrc->pred);
                        if (dins && dins->type == nir_instr_type_undef) {
                            conv = nir_undef(&b, 1u, 32u);
                        } else {
                            conv = nir_f2f32(&b, sv);
                        }
                        edge_memo.emplace(ekey, conv);
                    }
                    nir_src_rewrite(&psrc->src, conv);
                }
            }
            for (nir_alu_instr *ualu : f2f32_uses) {
                nir_def_replace(&ualu->def, ualu->src[0].src.ssa);
            }
            ++promoted_per_loop[target_loop];
            ++total_promoted;
            impl_progress = true;
        }

        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }

    if (any_progress) {
        nir_opt_constant_folding(nir);
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] F2F32-PHI-PROMOTE stg=%u promoted=%u\n",
                         static_cast<unsigned>(nir->info.stage), total_promoted);
        }
    }
    return any_progress;
}

// Adreno A6xx/A7xx (< A8xx) hardware FP16 ALU strictly flushes subnormals to zero
// (shaderDenormFlushToZeroFloat16 = true, shaderDenormPreserveFloat16 = false),
// whereas Apple Silicon GPUs preserve FP16 subnormals even when air.compile.denorms_disable
// is set. When a Metal `half` expression computes a small divisor via products/differences
// (e.g. WeatherUI RainDropsNotMoving smoothstep((R+0.08h)*0.0001h, (R+0.04h)*0.0001h, d)),
// FP16 FTZ flushes both edges to +0.0h, turning denom = -4e-6h into +0.0h and rcp(-4e-6h) = -inf
// into rcp(+0.0h) = +inf, which saturates smoothstep to 1.0 across the entire grid cell.
// Widen runtime 16-bit frcp/fdiv (and their bounded pure-FP arithmetic producer chains and
// immediate fmul/ffma/fsat consumers) to FP32 on gen < 8 while leaving constant-divisor
// folds (already turned into fmul by nir_opt_algebraic) in native FP16.
bool widen_fp16_div_for_ftz(nir_shader *nir) {
    if (!nir) return false;
    const char *no_env = std::getenv("NM_AIR_NO_WIDEN_F16_DIV");
    if (no_env && no_env[0] != '\0' && no_env[0] != '0') return false;

    auto swiz_def = [](nir_builder *b, nir_def *v, const nir_alu_src &src, unsigned ncomp) -> nir_def * {
        bool identity = (v->num_components == ncomp);
        for (unsigned i = 0u; identity && i < ncomp; ++i) {
            if (src.swizzle[i] != i) identity = false;
        }
        if (identity) return v;
        unsigned sw[NIR_MAX_VEC_COMPONENTS]{};
        for (unsigned i = 0u; i < ncomp; ++i) sw[i] = src.swizzle[i];
        return nir_swizzle(b, v, sw, ncomp);
    };

    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        nir_builder b = nir_builder_create(impl);
        std::unordered_map<nir_def *, nir_def *> rcp_f32_map;
        std::unordered_map<nir_def *, nir_def *> narrowed_f32_map;
        bool impl_progress = false;

        nir_foreach_block (blk, impl) {
            std::unordered_map<nir_def *, nir_def *> blk_cache;

            std::function<nir_def *(nir_def *, int, int &)> widen_def =
                [&](nir_def *def, int depth, int &budget) -> nir_def * {
                if (def->bit_size == 32u) return def;
                if (def->bit_size != 16u || def->num_components > 4u) return nir_f2f32(&b, def);
                if (auto it = rcp_f32_map.find(def); it != rcp_f32_map.end()) return it->second;
                if (auto it = narrowed_f32_map.find(def); it != narrowed_f32_map.end()) return it->second;
                if (auto it = blk_cache.find(def); it != blk_cache.end()) return it->second;

                nir_instr *def_ins = nir_def_instr(def);
                if (def_ins && def_ins->type == nir_instr_type_load_const) {
                    const nir_load_const_instr *lc = nir_instr_as_load_const(def_ins);
                    nir_const_value vals[4]{};
                    for (unsigned i = 0u; i < def->num_components; ++i) {
                        vals[i].f32 = _mesa_half_to_float(lc->value[i].u16);
                    }
                    const uint32_t saved = b.fp_math_ctrl;
                    b.fp_math_ctrl = nir_fp_fast_math;
                    nir_def *r = nir_build_imm(&b, def->num_components, 32u, vals);
                    b.fp_math_ctrl = saved;
                    blk_cache[def] = r;
                    return r;
                }

                if (depth > 0 && budget > 0 && def_ins && def_ins->type == nir_instr_type_alu) {
                    const nir_alu_instr *a = nir_instr_as_alu(def_ins);
                    const unsigned nc = a->def.num_components;
                    if (a->op == nir_op_f2f16 || a->op == nir_op_f2f16_rtne || a->op == nir_op_f2f16_rtz) {
                        if (a->src[0].src.ssa->bit_size == 32u) {
                            const uint32_t saved = b.fp_math_ctrl;
                            b.fp_math_ctrl = nir_fp_fast_math;
                            nir_def *r = swiz_def(&b, a->src[0].src.ssa, a->src[0], nc);
                            b.fp_math_ctrl = saved;
                            blk_cache[def] = r;
                            return r;
                        }
                    }

                    auto wsrc = [&](unsigned idx) -> nir_def * {
                        const unsigned sc = nir_ssa_alu_instr_src_components(a, idx);
                        nir_def *wd = widen_def(a->src[idx].src.ssa, depth - 1, budget);
                        return swiz_def(&b, wd, a->src[idx], sc);
                    };

                    const bool is_bcsel_bool =
                        (a->op == nir_op_bcsel && a->src[0].src.ssa->bit_size == 1u);
                    bool supported = is_bcsel_bool;
                    switch (a->op) {
                        case nir_op_mov:
                        case nir_op_fneg:
                        case nir_op_fabs:
                        case nir_op_fsat:
                        case nir_op_fsqrt:
                        case nir_op_frcp:
                        case nir_op_fadd:
                        case nir_op_fsub:
                        case nir_op_fmul:
                        case nir_op_fdiv:
                        case nir_op_fmin:
                        case nir_op_fmax:
                        case nir_op_ffma:
                        case nir_op_fdot2:
                        case nir_op_fdot3:
                        case nir_op_fdot4:
                        case nir_op_vec2:
                        case nir_op_vec3:
                        case nir_op_vec4:
                            supported = true;
                            break;
                        default:
                            break;
                    }

                    if (supported) {
                        --budget;
                        const uint32_t saved = b.fp_math_ctrl;
                        nir_def *r = nullptr;
                        if (is_bcsel_bool) {
                            const unsigned sc0 = nir_ssa_alu_instr_src_components(a, 0u);
                            nir_def *c = swiz_def(&b, a->src[0].src.ssa, a->src[0], sc0);
                            nir_def *t = wsrc(1u);
                            nir_def *f = wsrc(2u);
                            b.fp_math_ctrl = nir_fp_fast_math;
                            r = nir_bcsel(&b, c, t, f);
                        } else if (a->op == nir_op_vec2 || a->op == nir_op_vec3 || a->op == nir_op_vec4) {
                            nir_def *elems[4]{};
                            for (unsigned i = 0u; i < nc; ++i) elems[i] = wsrc(i);
                            b.fp_math_ctrl = nir_fp_fast_math;
                            r = nir_vec(&b, elems, nc);
                        } else if (a->op == nir_op_mov) {
                            b.fp_math_ctrl = nir_fp_fast_math;
                            r = wsrc(0u);
                        } else {
                            nir_def *s0 = wsrc(0u);
                            nir_def *s1 = (nir_op_infos[a->op].num_inputs >= 2u) ? wsrc(1u) : nullptr;
                            nir_def *s2 = (nir_op_infos[a->op].num_inputs >= 3u) ? wsrc(2u) : nullptr;
                            b.fp_math_ctrl = nir_op_valid_fp_math_ctrl(a->op, a->fp_math_ctrl);
                            switch (a->op) {
                                case nir_op_fneg:  r = nir_fneg(&b, s0); break;
                                case nir_op_fabs:  r = nir_fabs(&b, s0); break;
                                case nir_op_fsat:  r = nir_fsat(&b, s0); break;
                                case nir_op_fsqrt: r = nir_fsqrt(&b, s0); break;
                                case nir_op_frcp:  r = nir_frcp(&b, s0); break;
                                case nir_op_fadd:  r = nir_fadd(&b, s0, s1); break;
                                case nir_op_fsub:  r = nir_fsub(&b, s0, s1); break;
                                case nir_op_fmul:  r = nir_fmul(&b, s0, s1); break;
                                case nir_op_fdiv:  r = nir_fdiv(&b, s0, s1); break;
                                case nir_op_fmin:  r = nir_fmin(&b, s0, s1); break;
                                case nir_op_fmax:  r = nir_fmax(&b, s0, s1); break;
                                case nir_op_ffma:  r = nir_ffma(&b, s0, s1, s2); break;
                                case nir_op_fdot2:
                                case nir_op_fdot3:
                                case nir_op_fdot4: r = nir_fdot(&b, s0, s1); break;
                                default: break;
                            }
                        }
                        b.fp_math_ctrl = saved;
                        if (r) {
                            blk_cache[def] = r;
                            return r;
                        }
                    }
                }

                const uint32_t saved = b.fp_math_ctrl;
                b.fp_math_ctrl = nir_fp_fast_math;
                nir_def *r = nir_f2f32(&b, def);
                b.fp_math_ctrl = saved;
                blk_cache[def] = r;
                return r;
            };

            nir_foreach_instr_safe (instr, blk) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (alu->def.bit_size != 16u || alu->def.num_components > 4u) continue;
                const unsigned nc = alu->def.num_components;
                b.cursor = nir_before_instr(instr);
                int budget = 32;

                auto widen_src = [&](unsigned idx) -> nir_def * {
                    const unsigned sc = nir_ssa_alu_instr_src_components(alu, idx);
                    nir_def *wd = widen_def(alu->src[idx].src.ssa, 5, budget);
                    return swiz_def(&b, wd, alu->src[idx], sc);
                };

                if (alu->op == nir_op_frcp) {
                    nir_def *d32 = widen_src(0u);
                    b.fp_math_ctrl = nir_op_valid_fp_math_ctrl(nir_op_frcp, alu->fp_math_ctrl);
                    nir_def *inv32 = nir_frcp(&b, d32);
                    b.fp_math_ctrl = nir_fp_fast_math;
                    nir_def *inv16 = nir_f2f16(&b, inv32);
                    nir_def_replace(&alu->def, inv16);
                    rcp_f32_map[inv16] = inv32;
                    blk_cache[inv16] = inv32;
                    impl_progress = true;
                } else if (alu->op == nir_op_fdiv) {
                    nir_def *s0 = widen_src(0u);
                    nir_def *s1 = widen_src(1u);
                    b.fp_math_ctrl = nir_op_valid_fp_math_ctrl(nir_op_fdiv, alu->fp_math_ctrl);
                    nir_def *r32 = nir_fdiv(&b, s0, s1);
                    b.fp_math_ctrl = nir_fp_fast_math;
                    nir_def *r16 = nir_f2f16(&b, r32);
                    nir_def_replace(&alu->def, r16);
                    narrowed_f32_map[r16] = r32;
                    blk_cache[r16] = r32;
                    impl_progress = true;
                } else if (alu->op == nir_op_fmul &&
                           (rcp_f32_map.count(alu->src[0].src.ssa) ||
                            rcp_f32_map.count(alu->src[1].src.ssa))) {
                    nir_def *s0 = widen_src(0u);
                    nir_def *s1 = widen_src(1u);
                    b.fp_math_ctrl = nir_op_valid_fp_math_ctrl(nir_op_fmul, alu->fp_math_ctrl);
                    nir_def *r32 = nir_fmul(&b, s0, s1);
                    b.fp_math_ctrl = nir_fp_fast_math;
                    nir_def *r16 = nir_f2f16(&b, r32);
                    nir_def_replace(&alu->def, r16);
                    narrowed_f32_map[r16] = r32;
                    blk_cache[r16] = r32;
                    impl_progress = true;
                } else if (alu->op == nir_op_ffma &&
                           (rcp_f32_map.count(alu->src[0].src.ssa) ||
                            rcp_f32_map.count(alu->src[1].src.ssa))) {
                    nir_def *s0 = widen_src(0u);
                    nir_def *s1 = widen_src(1u);
                    nir_def *s2 = widen_src(2u);
                    b.fp_math_ctrl = nir_op_valid_fp_math_ctrl(nir_op_ffma, alu->fp_math_ctrl);
                    nir_def *r32 = nir_ffma(&b, s0, s1, s2);
                    b.fp_math_ctrl = nir_fp_fast_math;
                    nir_def *r16 = nir_f2f16(&b, r32);
                    nir_def_replace(&alu->def, r16);
                    narrowed_f32_map[r16] = r32;
                    blk_cache[r16] = r32;
                    impl_progress = true;
                } else if (alu->op == nir_op_fsat &&
                           (narrowed_f32_map.count(alu->src[0].src.ssa) ||
                            rcp_f32_map.count(alu->src[0].src.ssa))) {
                    auto it = narrowed_f32_map.find(alu->src[0].src.ssa);
                    nir_def *src32 = (it != narrowed_f32_map.end())
                                         ? it->second
                                         : rcp_f32_map.at(alu->src[0].src.ssa);
                    nir_def *s0 = swiz_def(&b, src32, alu->src[0], nc);
                    b.fp_math_ctrl = nir_op_valid_fp_math_ctrl(nir_op_fsat, alu->fp_math_ctrl);
                    nir_def *r32 = nir_fsat(&b, s0);
                    b.fp_math_ctrl = nir_fp_fast_math;
                    nir_def *r16 = nir_f2f16(&b, r32);
                    nir_def_replace(&alu->def, r16);
                    narrowed_f32_map[r16] = r32;
                    blk_cache[r16] = r32;
                    impl_progress = true;
                }
            }
        }

        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }

    if (any_progress) {
        nir->info.bit_sizes_float |= 32u;
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    return any_progress;
}

// v440: Promote FP16 ALU chains seeded by subnormal or near-subnormal FP16 float constants
// (0 < |c| < 2^-11 ≈ 4.88e-4, raw magnitude < 0x1000) to FP32 on Adreno A7xx.
// Apple Silicon GPUs preserve IEEE-754 FP16 subnormals in hardware even under fast-math,
// whereas Adreno A740/A750 (< A8XX) unconditionally flushes FP16 subnormals to +0.0 (FTZ).
// Apple system shaders rely on FP16 subnormal precision, e.g.:
//   - WeatherUI `droplets_fragment` (`RainDropsNotMoving`): `(r + 0.08h) * 0.0001h` (0x068E)
//     and `(r + 0.04h) * 0.0001h` both underflow to FP16 subnormals (1.35e-5, 9.48e-6); FTZ
//     turns `e1 - e0` from -4.05e-6 into +0.0, flipping `(d - e0) / (e1 - e0)` from -INF
//     (clamp -> 0.0) to +INF (clamp -> 1.0) and turning entire droplet grid cells opaque.
//   - VFX `particle_quad_frag`: `fmax(alpha, 0xH0100)` (1.53e-5, FP16 subnormal) as a
//     divide-by-zero guard before `fdiv`, which FTZ flushes to 0.0.
// Only instructions in the forward float-ALU cone of such constants (stopping at fsat /
// upper-bound clamps >= 0.5) are promoted to FP32; normal FP16 shaders are untouched.
bool promote_fp16_subnormal_chains(nir_shader *nir) {
    static const bool s_disable = []() {
        const char *e = std::getenv("NM_AIR_NO_FP16_SUBNORMAL_PROMOTE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    if (s_disable) return false;
    static const bool s_log = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();

    auto is_fp16_alu_op = [](nir_op op) -> bool {
        switch (op) {
        case nir_op_mov:
        case nir_op_vec2:
        case nir_op_vec3:
        case nir_op_vec4:
        case nir_op_bcsel:
        case nir_op_fneg:
        case nir_op_fabs:
        case nir_op_fadd:
        case nir_op_fsub:
        case nir_op_fmul:
        case nir_op_ffma:
        case nir_op_fdiv:
        case nir_op_frcp:
        case nir_op_fsqrt:
        case nir_op_frsq:
        case nir_op_fmin:
        case nir_op_fmax:
        case nir_op_fsat:
            return true;
        default:
            return false;
        }
    };
    auto is_fp16_cmp_op = [](nir_op op) -> bool {
        switch (op) {
        case nir_op_flt:
        case nir_op_fge:
        case nir_op_feq:
        case nir_op_fneu:
            return true;
        default:
            return false;
        }
    };
    auto is_passthrough_op = [](nir_op op) -> bool {
        return op == nir_op_mov || op == nir_op_vec2 || op == nir_op_vec3 ||
               op == nir_op_vec4 || op == nir_op_bcsel;
    };
    auto reaches_float_use = [&](auto &&self, nir_def *def,
                                 std::unordered_set<nir_def *> &vis, int depth) -> bool {
        if (!def || depth > 8 || !vis.insert(def).second) return false;
        nir_foreach_use (use, def) {
            nir_instr *ins = nir_src_use_instr(use);
            if (!ins) continue;
            if (ins->type == nir_instr_type_alu) {
                nir_alu_instr *alu = nir_instr_as_alu(ins);
                if (alu->op >= nir_num_opcodes) continue;
                const nir_op_info &info = nir_op_infos[alu->op];
                for (unsigned i = 0; i < info.num_inputs; ++i) {
                    if (&alu->src[i].src != use) continue;
                    if (alu->op == nir_op_bcsel && i == 0u) continue;
                    if (nir_alu_type_get_base_type(info.input_types[i]) == nir_type_float) {
                        return true;
                    }
                    if (is_passthrough_op(alu->op) && alu->def.bit_size == 16u) {
                        if (self(self, &alu->def, vis, depth + 1)) return true;
                    }
                }
            } else if (ins->type == nir_instr_type_phi) {
                nir_phi_instr *phi = nir_instr_as_phi(ins);
                if (phi->def.bit_size == 16u && self(self, &phi->def, vis, depth + 1)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto is_upper_clamp_fmin = [](nir_alu_instr *alu) -> bool {
        if (alu->op != nir_op_fmin) return false;
        for (unsigned i = 0; i < 2u; ++i) {
            nir_instr *sins = nir_def_instr(alu->src[i].src.ssa);
            if (!sins || sins->type != nir_instr_type_load_const) continue;
            nir_load_const_instr *lc = nir_instr_as_load_const(sins);
            if (lc->def.bit_size != 16u) continue;
            bool all_ge_half = true;
            for (unsigned c = 0; c < alu->def.num_components; ++c) {
                const uint8_t sw = alu->src[i].swizzle[c];
                const float fv = _mesa_half_to_float(lc->value[sw].u16);
                if (!(fv >= 0.5f)) {
                    all_ge_half = false;
                    break;
                }
            }
            if (all_ge_half) return true;
        }
        return false;
    };

    bool any_progress = false;
    uint32_t total_promoted = 0u;

    nir_foreach_function_impl (impl, nir) {
        std::unordered_set<nir_def *> promoted;
        std::vector<nir_def *> worklist;

        // 1. Seed from 16-bit load_const defs having subnormal or near-subnormal FP16 lanes
        //    (0 < |mag| < 0x1000 => 0 < |val| < 2^-11) that reach a floating-point consumer.
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_load_const) continue;
                nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                if (lc->def.bit_size != 16u) continue;
                bool has_tiny = false;
                for (unsigned c = 0; c < lc->def.num_components; ++c) {
                    const uint16_t mag = lc->value[c].u16 & 0x7FFFu;
                    if (mag > 0u && mag < 0x1000u) {
                        has_tiny = true;
                        break;
                    }
                }
                if (!has_tiny) continue;
                std::unordered_set<nir_def *> vis;
                if (reaches_float_use(reaches_float_use, &lc->def, vis, 0)) {
                    if (promoted.insert(&lc->def).second) {
                        worklist.push_back(&lc->def);
                    }
                }
            }
        }
        if (worklist.empty()) continue;

        // 2. Forward propagate through FP16 float arithmetic up to saturation / upper clamps.
        for (size_t wi = 0; wi < worklist.size(); ++wi) {
            nir_def *d = worklist[wi];
            nir_foreach_use (use, d) {
                nir_instr *ins = nir_src_use_instr(use);
                if (!ins) continue;
                if (ins->type == nir_instr_type_alu) {
                    nir_alu_instr *alu = nir_instr_as_alu(ins);
                    if (alu->def.bit_size != 16u || !is_fp16_alu_op(alu->op)) continue;
                    if (alu->op == nir_op_bcsel && &alu->src[0].src == use) continue;
                    if (is_passthrough_op(alu->op)) {
                        std::unordered_set<nir_def *> vis;
                        if (!reaches_float_use(reaches_float_use, &alu->def, vis, 0)) continue;
                    }
                    if (promoted.insert(&alu->def).second) {
                        // Stop propagating past fsat or fmin(..., >=0.5) clamps.
                        if (alu->op != nir_op_fsat && !is_upper_clamp_fmin(alu)) {
                            worklist.push_back(&alu->def);
                        }
                    }
                } else if (ins->type == nir_instr_type_phi) {
                    nir_phi_instr *phi = nir_instr_as_phi(ins);
                    if (phi->def.bit_size != 16u) continue;
                    std::unordered_set<nir_def *> vis;
                    if (!reaches_float_use(reaches_float_use, &phi->def, vis, 0)) continue;
                    if (promoted.insert(&phi->def).second) {
                        worklist.push_back(&phi->def);
                    }
                }
            }
        }

        // Only proceed if at least one non-load_const instruction was promoted.
        uint32_t non_const_cnt = 0u;
        for (nir_def *d : promoted) {
            if (nir_def_instr(d)->type != nir_instr_type_load_const) ++non_const_cnt;
        }
        if (non_const_cnt == 0u) continue;

        nir_builder b = nir_builder_create(impl);
        std::unordered_map<nir_def *, nir_def *> f32_map;
        std::vector<nir_phi_instr *> promoted_phis;

        auto convert_to_f32 = [&](nir_builder &cb, nir_def *src) -> nir_def * {
            auto it = f32_map.find(src);
            if (it != f32_map.end()) return it->second;
            nir_instr *sins = nir_def_instr(src);
            if (sins && sins->type == nir_instr_type_load_const) {
                nir_load_const_instr *lc = nir_instr_as_load_const(sins);
                nir_load_const_instr *nlc =
                    nir_load_const_instr_create(cb.shader, lc->def.num_components, 32u);
                for (unsigned c = 0; c < lc->def.num_components; ++c) {
                    nlc->value[c].f32 = _mesa_half_to_float(lc->value[c].u16);
                }
                nir_builder_instr_insert(&cb, &nlc->instr);
                return &nlc->def;
            }
            if (sins && sins->type == nir_instr_type_undef) {
                return nir_undef(&cb, src->num_components, 32u);
            }
            return nir_f2f32(&cb, src);
        };

        // 3a. Pre-create 32-bit PHI stubs and 32-bit load_const mirrors.
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type == nir_instr_type_phi) {
                    nir_phi_instr *phi = nir_instr_as_phi(instr);
                    if (!promoted.count(&phi->def)) continue;
                    nir_phi_instr *nphi = nir_phi_instr_create(nir);
                    nir_def_init(&nphi->instr, &nphi->def, phi->def.num_components, 32u);
                    f32_map[&phi->def] = &nphi->def;
                    promoted_phis.push_back(phi);
                } else if (instr->type == nir_instr_type_load_const) {
                    nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                    if (!promoted.count(&lc->def)) continue;
                    b.cursor = nir_after_instr(&lc->instr);
                    nir_load_const_instr *nlc =
                        nir_load_const_instr_create(nir, lc->def.num_components, 32u);
                    for (unsigned c = 0; c < lc->def.num_components; ++c) {
                        nlc->value[c].f32 = _mesa_half_to_float(lc->value[c].u16);
                    }
                    nir_builder_instr_insert(&b, &nlc->instr);
                    f32_map[&lc->def] = &nlc->def;
                }
            }
        }

        // 3b. Emit 32-bit ALU clones in dominance order.
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (!promoted.count(&alu->def)) continue;
                b.cursor = nir_before_instr(&alu->instr);
                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                nir_def *new_srcs[NIR_MAX_VEC_COMPONENTS]{};
                for (unsigned i = 0; i < nsrc; ++i) {
                    if (alu->op == nir_op_bcsel && i == 0u) {
                        new_srcs[i] = alu->src[i].src.ssa;
                    } else {
                        new_srcs[i] = convert_to_f32(b, alu->src[i].src.ssa);
                    }
                }
                nir_alu_instr *nalu = nir_alu_instr_create(nir, alu->op);
                nalu->fp_math_ctrl = alu->fp_math_ctrl;
                nir_def_init(&nalu->instr, &nalu->def, alu->def.num_components, 32u);
                for (unsigned i = 0; i < nsrc; ++i) {
                    nalu->src[i].src = nir_src_for_ssa(new_srcs[i]);
                    for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; ++c) {
                        nalu->src[i].swizzle[c] = alu->src[i].swizzle[c];
                    }
                }
                nir_builder_instr_insert(&b, &nalu->instr);
                f32_map[&alu->def] = &nalu->def;
            }
        }

        // 3c. Populate 32-bit PHI predecessor sources, THEN insert nphi so Mesa registers
        //     all phi_src->src use_links cleanly!
        for (nir_phi_instr *phi : promoted_phis) {
            nir_phi_instr *nphi = nir_instr_as_phi(nir_def_instr(f32_map[&phi->def]));
            nir_foreach_phi_src (psrc, phi) {
                nir_def *sv = psrc->src.ssa;
                nir_def *f32v = nullptr;
                auto it = f32_map.find(sv);
                if (it != f32_map.end()) {
                    f32v = it->second;
                } else {
                    b.cursor = nir_after_block_before_jump(psrc->pred);
                    f32v = convert_to_f32(b, sv);
                }
                nir_phi_instr_add_src(nphi, psrc->pred, f32v);
            }
            nir_instr_insert_after(&phi->instr, &nphi->instr);
        }

        // 4a. Upgrade f2f32 and 16-bit float comparisons consuming promoted defs directly to FP32.
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                nir_alu_instr *alu = nir_instr_as_alu(instr);
                if (promoted.count(&alu->def)) continue;
                if (alu->op == nir_op_f2f32 && alu->src[0].src.ssa->bit_size == 16u) {
                    auto it = f32_map.find(alu->src[0].src.ssa);
                    if (it != f32_map.end()) {
                        b.cursor = nir_before_instr(&alu->instr);
                        unsigned swiz[NIR_MAX_VEC_COMPONENTS]{};
                        for (unsigned c = 0; c < alu->def.num_components; ++c) {
                            swiz[c] = alu->src[0].swizzle[c];
                        }
                        nir_def *sw = nir_swizzle(&b, it->second, swiz, alu->def.num_components);
                        nir_def_replace(&alu->def, sw);
                    }
                } else if (is_fp16_cmp_op(alu->op) && alu->src[0].src.ssa->bit_size == 16u) {
                    if (f32_map.count(alu->src[0].src.ssa) || f32_map.count(alu->src[1].src.ssa)) {
                        b.cursor = nir_before_instr(&alu->instr);
                        nir_def *s0 = convert_to_f32(b, alu->src[0].src.ssa);
                        nir_def *s1 = convert_to_f32(b, alu->src[1].src.ssa);
                        nir_alu_instr *ncmp = nir_alu_instr_create(nir, alu->op);
                        ncmp->fp_math_ctrl = alu->fp_math_ctrl;
                        nir_def_init(&ncmp->instr, &ncmp->def, alu->def.num_components,
                                     alu->def.bit_size);
                        ncmp->src[0].src = nir_src_for_ssa(s0);
                        ncmp->src[1].src = nir_src_for_ssa(s1);
                        for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; ++c) {
                            ncmp->src[0].swizzle[c] = alu->src[0].swizzle[c];
                            ncmp->src[1].swizzle[c] = alu->src[1].swizzle[c];
                        }
                        nir_builder_instr_insert(&b, &ncmp->instr);
                        nir_def_replace(&alu->def, &ncmp->def);
                    }
                }
            }
        }

        // 4b. Convert remaining external consumers of promoted ALU/PHI defs back to FP16 at the
        //     boundary, leaving original load_const defs untouched for non-promoted consumers,
        //     and remove the replaced original ALU/PHI instructions (avoiding dead phi cycles).
        for (nir_def *old_def : promoted) {
            nir_instr *oins = nir_def_instr(old_def);
            if (oins->type == nir_instr_type_load_const) continue;
            nir_def *f32_def = f32_map[old_def];
            nir_def *back = nullptr;
            auto get_back = [&]() -> nir_def * {
                if (!back) {
                    nir_instr *fins = nir_def_instr(f32_def);
                    b.cursor = (fins->type == nir_instr_type_phi)
                                   ? nir_after_phis(fins->block)
                                   : nir_after_instr(fins);
                    back = nir_f2f16(&b, f32_def);
                }
                return back;
            };
            nir_foreach_use_safe (use, old_def) {
                nir_instr *uins = nir_src_use_instr(use);
                if (!uins) continue;
                if (uins->type == nir_instr_type_alu &&
                    promoted.count(&nir_instr_as_alu(uins)->def)) {
                    continue;
                }
                if (uins->type == nir_instr_type_phi &&
                    promoted.count(&nir_instr_as_phi(uins)->def)) {
                    continue;
                }
                nir_src_rewrite(use, get_back());
            }
            nir_foreach_if_use_safe (use, old_def) {
                nir_src_rewrite(use, get_back());
            }
        }
        // Remove the replaced original promoted ALU/PHI instructions cleanly.
        nir_foreach_block (block, impl) {
            nir_foreach_instr_safe (instr, block) {
                if (instr->type == nir_instr_type_alu &&
                    promoted.count(&nir_instr_as_alu(instr)->def)) {
                    nir_instr_remove(instr);
                } else if (instr->type == nir_instr_type_phi &&
                           promoted.count(&nir_instr_as_phi(instr)->def)) {
                    nir_instr_remove(instr);
                }
            }
        }

        total_promoted += non_const_cnt;
        nir_progress(true, impl, nir_metadata_control_flow);
        any_progress = true;
    }

    if (any_progress) {
        nir_opt_constant_folding(nir);
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
        if (s_log) {
            std::fprintf(stderr, "[NM-AIR] FP16-SUBNORMAL-PROMOTE stg=%u promoted=%u\n",
                         static_cast<unsigned>(nir->info.stage), total_promoted);
        }
    }
    return any_progress;
}

} // namespace
#endif

LoweringResult compile_air_entry_to_ir3(void *mesa_ir3_compiler,
                                        uint32_t chip_id,
                                        const AirModule &mod,
                                        const AirEntryPointMeta &entry,
                                        const LoweringOptions &opts,
                                        void *mesa_ir3_safe_compiler) {
    LoweringResult res;
#ifndef NM_AIR_HAS_MESA
    (void)mesa_ir3_compiler;
    (void)mesa_ir3_safe_compiler;
    (void)chip_id;
    (void)mod;
    (void)entry;
    (void)opts;
    res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    res.error_detail = "air-to-nir compiled without NM_AIR_HAS_MESA backend";
    return res;
#else
    auto *compiler = static_cast<struct ir3_compiler *>(mesa_ir3_compiler);
    auto *safe_compiler = static_cast<struct ir3_compiler *>(mesa_ir3_safe_compiler);
    if (!compiler) {
        res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
        res.error_detail = "null Mesa ir3_compiler handle";
        return res;
    }

    NirBuildOutput built = lower_air_to_nir(compiler, mod, entry, opts);
    if (built.status != NM_AIR_OK || !built.nir) {
        res.status = built.status != NM_AIR_OK ? built.status : NM_AIR_ERR_NIR_LOWERING_FAILED;
        res.error_detail = built.error_detail;
        if (built.nir) ralloc_free(built.nir);
        return res;
    }

    nir_shader *nir = built.nir;
    res.meta = std::move(built.meta);

#ifndef NDEBUG
    nir_validate_shader(nir, "air-to-nir raw");
#endif
    std::string budget_err;
    bool used_shfl_deriv = false;
    if (!run_frontend_nir_passes(nir, budget_err, res.meta.has_imageblock_write,
                                 chip_id, &used_shfl_deriv)) {
        ralloc_free(nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = std::move(budget_err);
        return res;
    }
    // Lower floating-point atomics (fadd/fmin/fmax on SSBO/global/shared/bindless image) via
    // Mesa's standard IEEE-754 CAS loop (`nir_lower_atomics`), since Adreno A6xx/A7xx IR3 only
    // provides native integer atomics + cmpxchg.
    {
        auto adreno_supports_atomic = [](const nir_instr *instr, const void *) -> bool {
            if (instr->type != nir_instr_type_intrinsic) return true;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
                case nir_intrinsic_ssbo_atomic:
                case nir_intrinsic_global_atomic:
                case nir_intrinsic_shared_atomic:
                case nir_intrinsic_bindless_image_atomic: {
                    const nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
                    return aop != nir_atomic_op_fadd &&
                           aop != nir_atomic_op_fmin &&
                           aop != nir_atomic_op_fmax;
                }
                default:
                    return true;
            }
        };
        if (nir_lower_atomics(nir, adreno_supports_atomic)) {
            nir_opt_copy_prop(nir);
            nir_opt_dce(nir);
        }
    }

    // AIR lowering has resolved overrides and required sizes per dimension.
    // All three dimensions are zero for a variable workgroup.
    const auto &ls = res.meta.local_size;
    const uint64_t cs_wg_size = static_cast<uint64_t>(ls[0]) * ls[1] * ls[2];

    // Mesa 85fda3b3's ir3_get_reg_independent_max_waves calls exit(1) if a
    // fixed workgroup cannot reach a barrier together. System values have
    // already been lowered with the requested size. For groups that might
    // not fit, use IR3's variable-size path before cloning any retry NIR;
    // keep the actual dimensions in res.meta for validation and reflection.
    if (entry.stage == AirStage::Compute && nir->info.uses_control_barrier &&
        !nir->info.workgroup_size_variable) {
        const auto *info = compiler->info;
        const unsigned stack_waves = compiler->branchstack_size / compiler->max_branchstack;
        const unsigned min_waves = std::min<unsigned>(info->max_waves, stack_waves);
        const unsigned guaranteed = (min_waves - min_waves % info->wave_granularity) * info->threadsize_base;
        if (cs_wg_size > guaranteed || nir->info.shared_size > info->cs_shared_mem_size) {
            nir->info.workgroup_size_variable = true;
            std::memset(nir->info.workgroup_size, 0, sizeof(nir->info.workgroup_size));
        }
    }
    narrow_readonly_buffer_bindings(nir, res.meta);
    promote_const_offset_ro_ssbo_to_ubo(nir, res.meta);
    NmAirReflection ubo_div_refl{};
    apply_and_reflect_ubo_div_specs(nir, opts, ubo_div_refl);

    nir_shader *pre_lsr_unroll_nir =
        (!legacy_v34_mode() && shader_has_loop(nir)) ? nir_shader_clone(nullptr, nir) : nullptr;
    bool lsr_or_unroll_changed = false;
    if (!legacy_v34_mode()) {
        if (opt_loop_strength_reduction(nir)) {
            lsr_or_unroll_changed = true;
            opt_loop_strength_reduction(nir);
        }
        if (opt_partial_unroll_4x(nir)) {
            lsr_or_unroll_changed = true;
            opt_loop_strength_reduction(nir);
            nir_opt_peephole_select_options unroll_peep{};
            unroll_peep.limit = 16;
            unroll_peep.indirect_load_ok = true;
            static const bool s_peep_exp = []() {
                const char *e = std::getenv("NM_AIR_PEEPHOLE_EXPENSIVE_ALU");
                return !e || !e[0] || e[0] != '0';
            }();
            unroll_peep.expensive_alu_ok = s_peep_exp;
            for (int iter = 0; iter < 3; ++iter) {
                bool p = false;
                p |= nir_opt_copy_prop(nir);
                p |= nir_opt_constant_folding(nir);
                p |= nir_opt_algebraic(nir);
                p |= nir_opt_peephole_select(nir, &unroll_peep);
                p |= nir_opt_dce(nir);
                p |= nir_opt_cse(nir);
                p |= nir_opt_dead_cf(nir);
                p |= nir_opt_remove_phis(nir);
                if (!p) break;
            }
        }
    }
    if (!lsr_or_unroll_changed && pre_lsr_unroll_nir) {
        ralloc_free(pre_lsr_unroll_nir);
        pre_lsr_unroll_nir = nullptr;
    }

    auto run_post_unroll_frontend_tail = [compiler](nir_shader *s) {
        promote_readonly_ssbo_can_reorder(s);
        mark_readonly_global_loads(s);
        peel_global_const_offset(s);
        rewrite_disjoint_ior_to_iadd(s);
        if (opt_lower_addr_imul_to_24bit(s)) {
            nir_opt_algebraic(s);
            nir_opt_cse(s);
            nir_opt_copy_prop(s);
            nir_opt_dce(s);
        } else if (nir_opt_cse(s)) {
            nir_opt_copy_prop(s);
            nir_opt_dce(s);
        }
        opt_sink_loop_sfu_into_if(s);
        lower_ssbo_sub16_and_unaligned(s);
        mark_nonuniform_bindless_accesses(s);
        if (!legacy_v34_mode() && compiler->gen < 8u) {
            widen_fp16_div_for_ftz(s);
            promote_fp16_subnormal_chains(s);
        }
    };
    run_post_unroll_frontend_tail(nir);
#ifndef NDEBUG
    nir_validate_shader(nir, "air-to-nir post-frontend");
#endif

    struct ir3_shader_nir_options ir3_nir_opts{};
    ir3_finalize_nir(compiler, &ir3_nir_opts, nir);
    if (!legacy_v34_mode()) {
        disable_dynamic_ubo_push(nir);
        fold_bit_permutations_to_bfrev(nir);
        fold_half_integer_pow(nir);
        fold_sqrt_with_rsq(nir);
        fold_rcp_square(nir);
        fold_efu_exp_mul(nir);
        simplify_sub16_unpack_and_rcp_chain(nir);
        fold_bool_float_sum_and_loop_log2_ratio(nir);
        opt_txf_floor_half_and_guarded_inc_select(nir);
        // IR3-50-R7..R9: Late algebraic fmad fusion + CSE/DCE + live-range sinking/moving
        // to cut register pressure and nop stalls before IR3 scheduling.
        if (nir_opt_algebraic_late(nir)) {
            nir_opt_cse(nir);
            nir_opt_dce(nir);
        }
        const nir_move_options sink_opts = static_cast<nir_move_options>(
            nir_move_load_ubo | nir_move_load_input | nir_move_comparisons);
        nir_opt_sink(nir, sink_opts);
        const nir_move_options move_opts = static_cast<nir_move_options>(
            nir_move_load_ubo | nir_move_load_input | nir_move_comparisons | nir_move_copies);
        nir_opt_move(nir, move_opts);
    }
    // v302: Loop-Invariant Code Motion (nir_opt_licm) AFTER ir3_finalize_nir (so fdiv -> fmul+frcp
    // is already split, exposing loop-invariant frcp(ray_dir) in raymarch loops!) and BEFORE
    // ir3_nir_opt_preamble (so uniform hoisted values also move into the shader preamble!).
    // Guarded by pre_licm_nir fallback against spills, W128->W64 drops, or >=2 wave drops.
    static const bool s_disable_licm = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_licm_spec = []() {
        const char *e = std::getenv("NM_AIR_LICM_SPEC");
        return !e || !e[0] || e[0] != '0';
    }();
    static const bool s_log_licm = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_LICM");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    nir_shader *pre_licm_nir = nullptr;
    bool licm_changed = false;
    if (!legacy_v34_mode() && !s_disable_licm && shader_has_loop(nir)) {
        pre_licm_nir = nir_shader_clone(nullptr, nir);
        const NmLicmMode lmode = s_licm_spec ? NmLicmMode::FullSpec : NmLicmMode::DomOnly;
        licm_changed = run_nm_licm(nir, lmode);
        if (reassociate_loop_invariant_affine(nir)) {
            licm_changed = true;
            run_nm_licm(nir, lmode);
        }
        if (!licm_changed) {
            ralloc_free(pre_licm_nir);
            pre_licm_nir = nullptr;
        }
    }
    // v338: Promote loop-carried f16 PHIs whose only uses are f2f32 (e.g. WLE #67) with a
    // zero-spill / zero-occupancy-drop fallback clone.
    nir_shader *pre_f2f32_phi_nir = nullptr;
    if (!legacy_v34_mode() && shader_has_loop(nir)) {
        bool has_f16_phi = false;
        nir_foreach_function_impl (impl, nir) {
            nir_foreach_block (blk, impl) {
                nir_foreach_phi (phi, blk) {
                    if (phi->def.num_components == 1u && phi->def.bit_size == 16u) {
                        has_f16_phi = true;
                        break;
                    }
                }
                if (has_f16_phi) break;
            }
            if (has_f16_phi) break;
        }
        if (has_f16_phi) {
            pre_f2f32_phi_nir = nir_shader_clone(nullptr, nir);
            if (!promote_f2f32_loop_phis(nir)) {
                ralloc_free(pre_f2f32_phi_nir);
                pre_f2f32_phi_nir = nullptr;
            }
        }
    }
    // Keep a pre-hoist clone for Compute/Fragment shaders so if aggressive uniform-if hoisting
    // introduces private-memory spilling (pvtmem_size > 0) or drops double_threadsize (W128->W64),
    // we cleanly fall back to conservative v47 hoisting with zero regressions.
    nir_shader *pre_hoist_nir =
        (!legacy_v34_mode() &&
         (entry.stage == AirStage::Compute || entry.stage == AirStage::Fragment))
            ? nir_shader_clone(nullptr, nir)
            : nullptr;
    mark_speculatable_global_const_loads(nir);
    const uint32_t initial_hoisted_scalars =
        hoist_uniform_if_const_loads(nir, /*aggressive=*/true);
    if (initial_hoisted_scalars == 0u && pre_hoist_nir) {
        ralloc_free(pre_hoist_nir);
        pre_hoist_nir = nullptr;
    }
    mark_speculatable_global_const_loads(nir);
    // Keep a pre-lower_global_to_ir3_base_offset clone for Compute/Fragment shaders so if
    // sharing 64-bit base pointers across long live ranges pushes a borderline 48-GPR shader
    // into private-memory spilling (pvtmem_size > 0), we fall back cleanly without spilling.
    nir_shader *pre_global_ir3_nir =
        (!legacy_v34_mode() &&
         (entry.stage == AirStage::Compute || entry.stage == AirStage::Fragment))
            ? nir_shader_clone(nullptr, nir)
            : nullptr;
    const bool initial_global_ir3_changed = lower_global_to_ir3_base_offset(nir);
    if (!initial_global_ir3_changed && pre_global_ir3_nir) {
        ralloc_free(pre_global_ir3_nir);
        pre_global_ir3_nir = nullptr;
    }
    lower_ssbo_aligned_offset_shift(nir);
    if (!legacy_v34_mode()) loop_iv_strength_reduce(nir);
    mark_nonuniform_bindless_accesses(nir);

    // Hard compile-time safety invariant (v9): ensure no 8-bit or align-1 SSBO intrinsic reaches
    // ir3_shader_from_nir / ir3_mem_access_size_align (which would emit ldib/stib.b.typed.1d.u16
    // expecting a dedicated FMT6_8_UINT descriptor that NativeMetal does not pack).
    std::string ssbo_err;
    if (has_illegal_8bit_or_unaligned_ssbo(nir, ssbo_err)) {
        ralloc_free(nir);
        if (pre_lsr_unroll_nir) ralloc_free(pre_lsr_unroll_nir);
        if (pre_licm_nir) ralloc_free(pre_licm_nir);
        if (pre_f2f32_phi_nir) ralloc_free(pre_f2f32_phi_nir);
        if (pre_hoist_nir) ralloc_free(pre_hoist_nir);
        if (pre_global_ir3_nir) ralloc_free(pre_global_ir3_nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = std::move(ssbo_err);
        return res;
    }

    // Hard compile-time safety invariant (R5): Adreno a6xx/a7xx ir3_a6xx.c:emit_atomic() only
    // supports integer atomic ops; float atomics (fadd/fmin/fmax) hit UNREACHABLE("boo").
    // Reject unsupported atomic ops cleanly before calling ir3_shader_from_nir().
    {
        bool unsupported_atomic = false;
        nir_atomic_op bad_op = nir_atomic_op_iadd;
        nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    switch (intr->intrinsic) {
                        case nir_intrinsic_ssbo_atomic:
                        case nir_intrinsic_ssbo_atomic_swap:
                        case nir_intrinsic_global_atomic:
                        case nir_intrinsic_global_atomic_swap:
                        case nir_intrinsic_image_atomic:
                        case nir_intrinsic_image_atomic_swap:
                        case nir_intrinsic_bindless_image_atomic:
                        case nir_intrinsic_bindless_image_atomic_swap:
                        case nir_intrinsic_shared_atomic:
                        case nir_intrinsic_shared_atomic_swap: {
                            const nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
                            switch (aop) {
                                case nir_atomic_op_iadd:
                                case nir_atomic_op_imin:
                                case nir_atomic_op_umin:
                                case nir_atomic_op_imax:
                                case nir_atomic_op_umax:
                                case nir_atomic_op_iand:
                                case nir_atomic_op_ior:
                                case nir_atomic_op_ixor:
                                case nir_atomic_op_xchg:
                                case nir_atomic_op_cmpxchg:
                                    break;
                                default:
                                    unsupported_atomic = true;
                                    bad_op = aop;
                                    break;
                            }
                            break;
                        }
                        default:
                            break;
                    }
                    if (unsupported_atomic) break;
                }
                if (unsupported_atomic) break;
            }
            if (unsupported_atomic) break;
        }
        if (unsupported_atomic) {
            ralloc_free(nir);
            if (pre_lsr_unroll_nir) ralloc_free(pre_lsr_unroll_nir);
            if (pre_licm_nir) ralloc_free(pre_licm_nir);
            if (pre_f2f32_phi_nir) ralloc_free(pre_f2f32_phi_nir);
            if (pre_hoist_nir) ralloc_free(pre_hoist_nir);
            if (pre_global_ir3_nir) ralloc_free(pre_global_ir3_nir);
            res.status = NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
            res.error_detail = "unsupported Adreno atomic op=" + std::to_string(static_cast<unsigned>(bad_op));
            return res;
        }
    }

    // Hard compile-time memory safety guard (#387): bound live NIR blocks * SSA defs before
    // ir3_shader_from_nir -> ir3_ra -> ir3_spill::compute_next_distance() allocates
    // 2 * sizeof(unsigned) * block_count * definitions_count (~8B per pair).
    std::string spill_budget_err;
    const uint64_t post_limit = ir3_spill_matrix_limit_for_stage(
        nir->info.stage == MESA_SHADER_COMPUTE, true);
    if (exceeds_ir3_spill_matrix_budget(nir, post_limit, "post-finalize", spill_budget_err)) {
        ralloc_free(nir);
        if (pre_lsr_unroll_nir) ralloc_free(pre_lsr_unroll_nir);
        if (pre_licm_nir) ralloc_free(pre_licm_nir);
        if (pre_f2f32_phi_nir) ralloc_free(pre_f2f32_phi_nir);
        if (pre_hoist_nir) ralloc_free(pre_hoist_nir);
        if (pre_global_ir3_nir) ralloc_free(pre_global_ir3_nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = std::move(spill_budget_err);
        return res;
    }

    const bool nir_uses_fp16 = (nir->info.bit_sizes_float & 16u) != 0;
    bool nir_cs_writes_3d_image = false;
    if (entry.stage == AirStage::Compute) {
        nir_foreach_function_impl (impl, nir) {
            nir_foreach_block (block, impl) {
                nir_foreach_instr (instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    switch (intr->intrinsic) {
                    case nir_intrinsic_image_store:
                    case nir_intrinsic_bindless_image_store:
                    case nir_intrinsic_image_atomic:
                    case nir_intrinsic_bindless_image_atomic:
                    case nir_intrinsic_image_atomic_swap:
                    case nir_intrinsic_bindless_image_atomic_swap:
                        if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_3D ||
                            nir_intrinsic_image_array(intr)) {
                            nir_cs_writes_3d_image = true;
                        }
                        break;
                    default:
                        break;
                    }
                    if (nir_cs_writes_3d_image) break;
                }
                if (nir_cs_writes_3d_image) break;
            }
            if (nir_cs_writes_3d_image) break;
        }
    }

    // v313: Prune dead non-bindless ST6_UBO bindings whose ubo_idx is never read by any
    // remaining load_ubo in the post-optimization NIR (e.g. argbuf / spvDynamicOffsets
    // whose pointer+offset loads were completely folded into a promoted ST6_UBO slot).
    if (entry.stage == AirStage::Vertex || entry.stage == AirStage::Fragment) {
        uint32_t live_direct_ubo_mask = 0u;
        bool has_dynamic_direct_ubo = false;
        nir_foreach_function_impl (impl, nir) {
            nir_foreach_block (block, impl) {
                nir_foreach_instr (instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    if (intr->intrinsic != nir_intrinsic_load_ubo &&
                        intr->intrinsic != nir_intrinsic_load_ubo_vec4) continue;
                    if (nir_src_is_const(intr->src[0])) {
                        const uint32_t idx = nir_src_as_uint(intr->src[0]);
                        if (idx < NM_AIR_MAX_DIRECT_UBOS) {
                            live_direct_ubo_mask |= (1u << idx);
                        }
                    } else {
                        nir_instr *src_ins = nir_def_instr(intr->src[0].ssa);
                        const bool is_bindless =
                            src_ins && src_ins->type == nir_instr_type_intrinsic &&
                            nir_instr_as_intrinsic(src_ins)->intrinsic == nir_intrinsic_bindless_resource_ir3;
                        if (!is_bindless) {
                            has_dynamic_direct_ubo = true;
                        }
                    }
                }
            }
        }
        if (!has_dynamic_direct_ubo) {
            res.meta.bindings.erase(
                std::remove_if(res.meta.bindings.begin(), res.meta.bindings.end(),
                               [&](const NmAirBinding &b) {
                                   return b.desc_set == NM_AIR_DIRECT_UBO_DESC_SET &&
                                          b.desc_slot < NM_AIR_MAX_DIRECT_UBOS &&
                                          ((live_direct_ubo_mask & (1u << b.desc_slot)) == 0u);
                               }),
                res.meta.bindings.end());
        }
    }

    if (opts.capture_nir) {
        res.nir_text = nir_to_string(nir);
    }

    static const bool s_small_tpg_single = []() {
        const char *e = std::getenv("NM_AIR_SMALL_TPG_SINGLE");
        return !e || !e[0] || e[0] != '0';
    }();
    struct ir3_shader_options sh_opts{};
    if ((entry.stage == AirStage::Fragment && res.meta.uses_subgroups) ||
        (s_small_tpg_single && cs_wg_size >= 1ULL && cs_wg_size <= 64ULL)) {
        // Force single wavesize (64) for FS subgroup shaders so nir_load_subgroup_size
        // folds to immediate 64 and 64-bit ballots never truncate lanes, and for <=64-thread
        // compute dispatches (doubles workgroup occupancy per SP and halves subgroup steps).
        sh_opts.api_wavesize = IR3_SINGLE_ONLY;
        sh_opts.real_wavesize = IR3_SINGLE_ONLY;
    } else {
        sh_opts.api_wavesize = IR3_SINGLE_OR_DOUBLE;
        sh_opts.real_wavesize = IR3_SINGLE_OR_DOUBLE;
    }

    static const bool s_single_on_spill = []() {
        const char *e = std::getenv("NM_AIR_CS_SINGLE_ON_SPILL");
        return !e || !e[0] || e[0] != '0';
    }();
    static const bool s_log_fs_spill = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_FS_SPILL");
        return e && e[0] && e[0] != '0';
    }();
    static const int s_w128_max_reg = []() {
        const char *e = std::getenv("NM_AIR_W128_MAX_REG");
        if (!e || !e[0]) return 24;
        const int v = std::atoi(e);
        return (v < 0) ? 0 : (v > 32 ? 32 : v);
    }();
    static const int s_w128_min_waves = []() {
        const char *e = std::getenv("NM_AIR_W128_MIN_WAVES");
        if (!e || !e[0]) return 4;
        const int v = std::atoi(e);
        return (v < 0) ? 0 : (v > 16 ? 16 : v);
    }();
    static const int s_w128_w4_min_insns = []() {
        const char *e = std::getenv("NM_AIR_W128_W4_MIN_INSNS");
        if (!e || !e[0]) return 2750;
        const int v = std::atoi(e);
        return (v < 0) ? 0 : v;
    }();
    static const bool s_no_tight_sy_w128 = []() {
        const char *e = std::getenv("NM_AIR_NO_TIGHT_SY_W128");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_no_w8_occ_retry = []() {
        const char *e = std::getenv("NM_AIR_NO_W8_OCC_RETRY");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_log_w128 = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_W128");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_log_hoist = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_HOIST");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_cs_single_low_occ = []() {
        const char *e = std::getenv("NM_AIR_CS_SINGLE_LOW_OCC");
        return !e || !e[0] || e[0] != '0';
    }();
    static const uint32_t s_low_occ_max_waves = []() -> uint32_t {
        const char *e = std::getenv("NM_AIR_CS_SINGLE_LOW_OCC_MAX_WAVES");
        if (e && e[0]) {
            const unsigned long v = std::strtoul(e, nullptr, 10);
            if (v >= 1ul && v <= 16ul) return static_cast<uint32_t>(v);
        }
        return 4u;
    }();
    const bool eligible_single_on_spill =
        s_single_on_spill &&
        (entry.stage == AirStage::Compute || entry.stage == AirStage::Fragment) &&
        sh_opts.real_wavesize == IR3_SINGLE_OR_DOUBLE;
    const bool eligible_w128_retry =
        !legacy_v34_mode() && s_w128_max_reg > 12 &&
        sh_opts.real_wavesize == IR3_SINGLE_OR_DOUBLE && !res.meta.uses_subgroups &&
        (entry.stage == AirStage::Fragment ||
         (entry.stage == AirStage::Compute && (cs_wg_size == 0u || cs_wg_size >= 128u)));
    const bool eligible_cs_w8_occ_retry =
        !legacy_v34_mode() && !s_no_w8_occ_retry &&
        entry.stage == AirStage::Compute;
    const bool eligible_cs_single_low_occ =
        s_cs_single_low_occ &&
        entry.stage == AirStage::Compute &&
        sh_opts.real_wavesize == IR3_SINGLE_OR_DOUBLE &&
        !(res.meta.uses_subgroups && cs_wg_size > 64u);
    const bool eligible_occ_clone =
        eligible_w128_retry || eligible_cs_w8_occ_retry || eligible_cs_single_low_occ;
    nir_shader *spill_retry_nir =
        eligible_single_on_spill ? nir_shader_clone(nullptr, nir) : nullptr;
    nir_shader *w128_retry_nir =
        eligible_occ_clone ? nir_shader_clone(nullptr, nir) : nullptr;
    nir_shader *safe_delay_nir =
        (safe_compiler && safe_compiler != compiler && nir_uses_fp16)
            ? nir_shader_clone(nullptr, nir)
            : nullptr;

    // ir3_shader_from_nir takes ownership of `nir`!
    struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &sh_opts);
    if (!shader) {
        ralloc_free(nir);
        if (pre_lsr_unroll_nir) ralloc_free(pre_lsr_unroll_nir);
        if (pre_licm_nir) ralloc_free(pre_licm_nir);
        if (pre_f2f32_phi_nir) ralloc_free(pre_f2f32_phi_nir);
        if (pre_hoist_nir) ralloc_free(pre_hoist_nir);
        if (pre_global_ir3_nir) ralloc_free(pre_global_ir3_nir);
        if (spill_retry_nir) ralloc_free(spill_retry_nir);
        if (w128_retry_nir) ralloc_free(w128_retry_nir);
        if (safe_delay_nir) ralloc_free(safe_delay_nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_from_nir returned null";
        return res;
    }

    const bool want_binning = (entry.stage == AirStage::Vertex && opts.binning_pass);
    struct ir3_shader_key key{};
    struct ir3_shader_variant *v =
        ir3_shader_get_variant(shader, &key, want_binning, opts.capture_disasm, nullptr, nullptr);
    if (!v || !v->bin || v->info.size == 0 || v->info.sizedwords == 0) {
        ir3_shader_destroy(shader);
        if (pre_lsr_unroll_nir) ralloc_free(pre_lsr_unroll_nir);
        if (pre_licm_nir) ralloc_free(pre_licm_nir);
        if (pre_f2f32_phi_nir) ralloc_free(pre_f2f32_phi_nir);
        if (pre_hoist_nir) ralloc_free(pre_hoist_nir);
        if (pre_global_ir3_nir) ralloc_free(pre_global_ir3_nir);
        if (spill_retry_nir) ralloc_free(spill_retry_nir);
        if (w128_retry_nir) ralloc_free(w128_retry_nir);
        if (safe_delay_nir) ralloc_free(safe_delay_nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_get_variant failed to emit Adreno 740 IR3 binary";
        return res;
    }

    struct ir3_shader_options final_sh_opts = sh_opts;
    if (spill_retry_nir) {
        if (v->info.double_threadsize && v->pvtmem_size > 0u) {
            struct ir3_shader_options single_opts = sh_opts;
            single_opts.api_wavesize = IR3_SINGLE_ONLY;
            single_opts.real_wavesize = IR3_SINGLE_ONLY;
            struct ir3_shader *s2 = ir3_shader_from_nir(compiler, spill_retry_nir, &single_opts);
            spill_retry_nir = nullptr;
            if (s2) {
                struct ir3_shader_variant *v2 =
                    ir3_shader_get_variant(s2, &key, false, opts.capture_disasm, nullptr, nullptr);
                if (v2 && v2->bin && v2->info.size > 0 && v2->info.sizedwords > 0 &&
                    v2->pvtmem_size < v->pvtmem_size) {
                    if (s_log_fs_spill && entry.stage == AirStage::Fragment) {
                        std::fprintf(stderr,
                                     "[NM-AIR] FS-SINGLE-ON-SPILL fn=%s pvt=%u->%u regs=%d->%d instr=%u->%u\n",
                                     entry.func_name.c_str(), v->pvtmem_size, v2->pvtmem_size,
                                     v->info.max_reg + 1, v2->info.max_reg + 1,
                                     v->info.sizedwords / 2u, v2->info.sizedwords / 2u);
                    }
                    ir3_shader_destroy(shader);
                    shader = s2;
                    v = v2;
                    final_sh_opts = single_opts;
                } else {
                    ir3_shader_destroy(s2);
                }
            }
        } else {
            ralloc_free(spill_retry_nir);
            spill_retry_nir = nullptr;
        }
    }

    // Zero-spill guard for lower_global_to_ir3_base_offset: if sharing 64-bit base pointers
    // across long live ranges caused private-memory spilling (pvtmem_size > 0), retry without
    // lower_global_to_ir3_base_offset (still keeping exact barriers + unsigned GEPs) and adopt
    // the fallback whenever it strictly reduces pvtmem_size.
    if (pre_global_ir3_nir) {
        if (v->pvtmem_size > 0u) {
            lower_ssbo_aligned_offset_shift(pre_global_ir3_nir);
            if (!legacy_v34_mode()) loop_iv_strength_reduce(pre_global_ir3_nir);
            mark_nonuniform_bindless_accesses(pre_global_ir3_nir);
            nir_shader *alt_safe_clone =
                (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, pre_global_ir3_nir) : nullptr;
            nir_shader *alt_w128_clone =
                eligible_occ_clone ? nir_shader_clone(nullptr, pre_global_ir3_nir) : nullptr;
            nir_shader *alt_single_clone =
                eligible_single_on_spill ? nir_shader_clone(nullptr, pre_global_ir3_nir) : nullptr;
            struct ir3_shader *s_alt = ir3_shader_from_nir(compiler, pre_global_ir3_nir, &sh_opts);
            pre_global_ir3_nir = nullptr;
            struct ir3_shader_variant *v_alt = nullptr;
            struct ir3_shader_options alt_opts = sh_opts;
            if (s_alt) {
                v_alt = ir3_shader_get_variant(s_alt, &key, false, opts.capture_disasm, nullptr, nullptr);
                if (alt_single_clone && v_alt && v_alt->info.double_threadsize && v_alt->pvtmem_size > 0u) {
                    struct ir3_shader_options single_opts = sh_opts;
                    single_opts.api_wavesize = IR3_SINGLE_ONLY;
                    single_opts.real_wavesize = IR3_SINGLE_ONLY;
                    struct ir3_shader *s_alt2 = ir3_shader_from_nir(compiler, alt_single_clone, &single_opts);
                    alt_single_clone = nullptr;
                    if (s_alt2) {
                        struct ir3_shader_variant *v_alt2 =
                            ir3_shader_get_variant(s_alt2, &key, false, opts.capture_disasm, nullptr, nullptr);
                        if (v_alt2 && v_alt2->bin && v_alt2->info.size > 0 && v_alt2->info.sizedwords > 0 &&
                            v_alt2->pvtmem_size < v_alt->pvtmem_size) {
                            ir3_shader_destroy(s_alt);
                            s_alt = s_alt2;
                            v_alt = v_alt2;
                            alt_opts = single_opts;
                        } else {
                            ir3_shader_destroy(s_alt2);
                        }
                    }
                }
            }
            if (alt_single_clone) ralloc_free(alt_single_clone);
            if (s_alt && v_alt && v_alt->bin && v_alt->info.size > 0 && v_alt->info.sizedwords > 0 &&
                v_alt->pvtmem_size < v->pvtmem_size) {
                ir3_shader_destroy(shader);
                shader = s_alt;
                v = v_alt;
                final_sh_opts = alt_opts;
                if (safe_delay_nir) ralloc_free(safe_delay_nir);
                safe_delay_nir = alt_safe_clone;
                alt_safe_clone = nullptr;
                if (w128_retry_nir) ralloc_free(w128_retry_nir);
                w128_retry_nir = alt_w128_clone;
                alt_w128_clone = nullptr;
            } else {
                if (s_alt) ir3_shader_destroy(s_alt);
            }
            if (alt_safe_clone) ralloc_free(alt_safe_clone);
            if (alt_w128_clone) ralloc_free(alt_w128_clone);
        } else {
            ralloc_free(pre_global_ir3_nir);
            pre_global_ir3_nir = nullptr;
        }
    }

    // Zero-spill & zero-W128-regression guard for aggressive uniform-if hoisting (v49):
    // if aggressive hoisting caused private-memory spilling OR dropped a borderline FS from
    // W128 to W64, recompile from pre_hoist_nir using conservative v47 hoisting and adopt it
    // whenever it strictly reduces pvtmem_size or restores W128 with zero spilling.
    if (pre_hoist_nir) {
        const bool check_cons =
            (v->pvtmem_size > 0u) ||
            (v->info.max_reg >= 28) ||
            (entry.stage == AirStage::Fragment && !v->info.double_threadsize && v->info.max_reg <= 16);
        if (check_cons) {
            // Try progressively tighter mid-budget aggressive hoists (160, then 80 scalars)
            // when aggressive hoisting spilled or blew up register footprint (e.g. SNL FS228
            // jumping to regs=48 / 4 waves), adopting a mid variant ONLY when it improves spill
            // or wave occupancy. Always still check conservative fallback below if max_reg > 24.
            auto try_mid_budget = [&](uint32_t scalar_cap) {
                if (initial_hoisted_scalars <= scalar_cap) return;
                nir_shader *mid_nir = nir_shader_clone(nullptr, pre_hoist_nir);
                mark_speculatable_global_const_loads(mid_nir);
                hoist_uniform_if_const_loads(mid_nir, /*aggressive=*/true, scalar_cap);
                mark_speculatable_global_const_loads(mid_nir);
                lower_global_to_ir3_base_offset(mid_nir);
                lower_ssbo_aligned_offset_shift(mid_nir);
                if (!legacy_v34_mode()) loop_iv_strength_reduce(mid_nir);
                mark_nonuniform_bindless_accesses(mid_nir);
                nir_shader *mid_safe = (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, mid_nir) : nullptr;
                nir_shader *mid_w128 = eligible_occ_clone ? nir_shader_clone(nullptr, mid_nir) : nullptr;
                struct ir3_shader *s_mid = ir3_shader_from_nir(compiler, mid_nir, &sh_opts);
                struct ir3_shader_variant *v_mid = s_mid
                    ? ir3_shader_get_variant(s_mid, &key, false, opts.capture_disasm, nullptr, nullptr)
                    : nullptr;
                const bool mid_better =
                    s_mid && v_mid && v_mid->bin && v_mid->info.size > 0 && v_mid->info.sizedwords > 0 &&
                    ((v_mid->pvtmem_size < v->pvtmem_size) ||
                     (v_mid->pvtmem_size == 0u && v->pvtmem_size == 0u &&
                      v_mid->info.max_waves > v->info.max_waves));
                if (mid_better) {
                    if (s_log_hoist) {
                        std::fprintf(stderr, "[NM-AIR] HOIST-MID(%u) fn=%s pvt=%u->%u regs=%d->%d w=%d->%d waves=%d->%d\n",
                                     scalar_cap, entry.func_name.c_str(), v->pvtmem_size, v_mid->pvtmem_size,
                                     v->info.max_reg + 1, v_mid->info.max_reg + 1,
                                     v->info.double_threadsize ? 128 : 64, v_mid->info.double_threadsize ? 128 : 64,
                                     v->info.max_waves, v_mid->info.max_waves);
                    }
                    ir3_shader_destroy(shader);
                    shader = s_mid;
                    v = v_mid;
                    final_sh_opts = sh_opts;
                    if (safe_delay_nir) ralloc_free(safe_delay_nir);
                    safe_delay_nir = mid_safe;
                    mid_safe = nullptr;
                    if (w128_retry_nir) ralloc_free(w128_retry_nir);
                    w128_retry_nir = mid_w128;
                    mid_w128 = nullptr;
                } else if (s_mid) {
                    ir3_shader_destroy(s_mid);
                }
                if (mid_safe) ralloc_free(mid_safe);
                if (mid_w128) ralloc_free(mid_w128);
            };
            if (v->pvtmem_size > 0u || v->info.max_reg >= 28) {
                try_mid_budget(160u);
                if (v->pvtmem_size > 0u || v->info.max_reg >= 28) {
                    try_mid_budget(120u);
                }
                if (v->pvtmem_size > 0u || v->info.max_reg >= 28) {
                    try_mid_budget(96u);
                }
                if (v->pvtmem_size > 0u || v->info.max_reg >= 28) {
                    try_mid_budget(64u);
                }
            }
            const bool still_check_cons =
                (v->pvtmem_size > 0u) ||
                (v->info.max_reg >= 28) ||
                (entry.stage == AirStage::Fragment && !v->info.double_threadsize && v->info.max_reg <= 16);
            if (!still_check_cons) {
                ralloc_free(pre_hoist_nir);
                pre_hoist_nir = nullptr;
            }
        }
        if (pre_hoist_nir && check_cons) {
            hoist_uniform_if_const_loads(pre_hoist_nir, /*aggressive=*/false);
            mark_speculatable_global_const_loads(pre_hoist_nir);
            lower_global_to_ir3_base_offset(pre_hoist_nir);
            lower_ssbo_aligned_offset_shift(pre_hoist_nir);
            if (!legacy_v34_mode()) loop_iv_strength_reduce(pre_hoist_nir);
            mark_nonuniform_bindless_accesses(pre_hoist_nir);
            nir_shader *cons_safe_clone =
                (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, pre_hoist_nir) : nullptr;
            nir_shader *cons_w128_clone =
                eligible_occ_clone ? nir_shader_clone(nullptr, pre_hoist_nir) : nullptr;
            nir_shader *cons_single_clone =
                eligible_single_on_spill ? nir_shader_clone(nullptr, pre_hoist_nir) : nullptr;
            struct ir3_shader *s_cons = ir3_shader_from_nir(compiler, pre_hoist_nir, &sh_opts);
            pre_hoist_nir = nullptr;
            struct ir3_shader_variant *v_cons = nullptr;
            struct ir3_shader_options cons_opts = sh_opts;
            if (s_cons) {
                v_cons = ir3_shader_get_variant(s_cons, &key, false, opts.capture_disasm, nullptr, nullptr);
                if (cons_single_clone && v_cons && v_cons->info.double_threadsize && v_cons->pvtmem_size > 0u) {
                    struct ir3_shader_options single_opts = sh_opts;
                    single_opts.api_wavesize = IR3_SINGLE_ONLY;
                    single_opts.real_wavesize = IR3_SINGLE_ONLY;
                    struct ir3_shader *s_cons2 = ir3_shader_from_nir(compiler, cons_single_clone, &single_opts);
                    cons_single_clone = nullptr;
                    if (s_cons2) {
                        struct ir3_shader_variant *v_cons2 =
                            ir3_shader_get_variant(s_cons2, &key, false, opts.capture_disasm, nullptr, nullptr);
                        if (v_cons2 && v_cons2->bin && v_cons2->info.size > 0 && v_cons2->info.sizedwords > 0 &&
                            v_cons2->pvtmem_size < v_cons->pvtmem_size) {
                            ir3_shader_destroy(s_cons);
                            s_cons = s_cons2;
                            v_cons = v_cons2;
                            cons_opts = single_opts;
                        } else {
                            ir3_shader_destroy(s_cons2);
                        }
                    }
                }
            }
            if (cons_single_clone) ralloc_free(cons_single_clone);
            const bool cons_better =
                s_cons && v_cons && v_cons->bin && v_cons->info.size > 0 && v_cons->info.sizedwords > 0 &&
                ((v_cons->pvtmem_size < v->pvtmem_size) ||
                 (v_cons->pvtmem_size == 0u && v->pvtmem_size == 0u &&
                  ((v_cons->info.double_threadsize && !v->info.double_threadsize) ||
                   (v_cons->info.max_waves >= v->info.max_waves + 2))));
            if (cons_better) {
                if (s_log_hoist) {
                    std::fprintf(stderr, "[NM-AIR] HOIST-FALLBACK-CONS fn=%s pvt=%u->%u regs=%d->%d w=%d->%d waves=%d->%d\n",
                                 entry.func_name.c_str(), v->pvtmem_size, v_cons->pvtmem_size,
                                 v->info.max_reg + 1, v_cons->info.max_reg + 1,
                                 v->info.double_threadsize ? 128 : 64, v_cons->info.double_threadsize ? 128 : 64,
                                 v->info.max_waves, v_cons->info.max_waves);
                }
                ir3_shader_destroy(shader);
                shader = s_cons;
                v = v_cons;
                final_sh_opts = cons_opts;
                if (safe_delay_nir) ralloc_free(safe_delay_nir);
                safe_delay_nir = cons_safe_clone;
                cons_safe_clone = nullptr;
                if (w128_retry_nir) ralloc_free(w128_retry_nir);
                w128_retry_nir = cons_w128_clone;
                cons_w128_clone = nullptr;
            } else {
                if (s_cons) ir3_shader_destroy(s_cons);
            }
            if (cons_safe_clone) ralloc_free(cons_safe_clone);
            if (cons_w128_clone) ralloc_free(cons_w128_clone);
        } else if (pre_hoist_nir) {
            ralloc_free(pre_hoist_nir);
            pre_hoist_nir = nullptr;
        }
    }

    // v302/v307: Zero-spill / zero-W128-drop / wave-budget fallback for nir_opt_licm.
    // If full spec LICM spilled, dropped W128->W64 (e.g. WLE m6 fr=12->13), or dropped wave
    // occupancy to <=4 waves, first test EFU-chain-only speculative LICM (hoists loop-invariant
    // sqrt/rcp/exp2/log2/pow chains out of loop `if`s with minimal live-across scalars so WLE m6
    // stays W128!), then dominates_exit-only LICM, then no-LICM if still regressed.
    if (pre_licm_nir) {
        auto needs_licm_fb = [&]() -> bool {
            return (v->pvtmem_size > 0u) ||
                   (entry.stage == AirStage::Fragment && !v->info.double_threadsize && v->info.max_reg <= 16) ||
                   (v->info.max_waves <= 4);
        };
        if (needs_licm_fb()) {
            auto try_licm_fallback = [&](NmLicmMode mode, const char *label) {
                nir_shader *fb_nir = nir_shader_clone(nullptr, pre_licm_nir);
                if (mode != NmLicmMode::None) {
                    run_nm_licm(fb_nir, mode);
                }
                mark_speculatable_global_const_loads(fb_nir);
                hoist_uniform_if_const_loads(fb_nir, /*aggressive=*/true);
                mark_speculatable_global_const_loads(fb_nir);
                lower_global_to_ir3_base_offset(fb_nir);
                lower_ssbo_aligned_offset_shift(fb_nir);
                if (!legacy_v34_mode()) loop_iv_strength_reduce(fb_nir);
                mark_nonuniform_bindless_accesses(fb_nir);
                nir_shader *fb_safe = (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, fb_nir) : nullptr;
                nir_shader *fb_w128 = eligible_occ_clone ? nir_shader_clone(nullptr, fb_nir) : nullptr;
                struct ir3_shader *s_fb = ir3_shader_from_nir(compiler, fb_nir, &sh_opts);
                struct ir3_shader_variant *v_fb = s_fb
                    ? ir3_shader_get_variant(s_fb, &key, want_binning, opts.capture_disasm, nullptr, nullptr)
                    : nullptr;
                const bool fb_better =
                    s_fb && v_fb && v_fb->bin && v_fb->info.size > 0 && v_fb->info.sizedwords > 0 &&
                    ((v_fb->pvtmem_size < v->pvtmem_size) ||
                     (v_fb->pvtmem_size == 0u && v->pvtmem_size == 0u &&
                      ((v_fb->info.double_threadsize && !v->info.double_threadsize) ||
                       (v_fb->info.max_waves >= v->info.max_waves + 2))));
                if (fb_better) {
                    if (s_log_licm) {
                        std::fprintf(stderr,
                                     "[NM-AIR] LICM-FALLBACK(%s) fn=%s pvt=%u->%u regs=%d->%d w=%d->%d waves=%d->%d\n",
                                     label, entry.func_name.c_str(), v->pvtmem_size, v_fb->pvtmem_size,
                                     v->info.max_reg + 1, v_fb->info.max_reg + 1,
                                     v->info.double_threadsize ? 128 : 64, v_fb->info.double_threadsize ? 128 : 64,
                                     v->info.max_waves, v_fb->info.max_waves);
                    }
                    ir3_shader_destroy(shader);
                    shader = s_fb;
                    v = v_fb;
                    final_sh_opts = sh_opts;
                    if (pre_f2f32_phi_nir) {
                        ralloc_free(pre_f2f32_phi_nir);
                        pre_f2f32_phi_nir = nullptr;
                    }
                    if (safe_delay_nir) ralloc_free(safe_delay_nir);
                    safe_delay_nir = fb_safe;
                    fb_safe = nullptr;
                    if (w128_retry_nir) ralloc_free(w128_retry_nir);
                    w128_retry_nir = fb_w128;
                    fb_w128 = nullptr;
                } else if (s_fb) {
                    ir3_shader_destroy(s_fb);
                }
                if (fb_safe) ralloc_free(fb_safe);
                if (fb_w128) ralloc_free(fb_w128);
            };
            static const bool s_no_efu_licm = []() {
                const char *e = std::getenv("NM_AIR_NO_EFU_LICM");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            if (s_licm_spec) {
                if (!s_no_efu_licm) {
                    try_licm_fallback(NmLicmMode::EfuSpec, "efu-spec");
                }
                if (needs_licm_fb()) {
                    try_licm_fallback(NmLicmMode::DomOnly, "dom-only");
                }
            }
            if (needs_licm_fb()) {
                try_licm_fallback(NmLicmMode::None, "no-licm");
            }
        }
        if (s_log_licm) {
            std::fprintf(stderr,
                         "[NM-AIR] LICM-DONE fn=%s stg=%u pvt=%u regs=%d w=%d waves=%d instr=%u\n",
                         entry.func_name.c_str(), static_cast<unsigned>(entry.stage), v->pvtmem_size,
                         v->info.max_reg + 1, v->info.double_threadsize ? 128 : 64, v->info.max_waves,
                         v->info.sizedwords / 2u);
        }
        // v342: Keep `pre_licm_nir` alive until AFTER W128 promotion so shaders that end up at
        // W128 < 6 waves (e.g. SNL #05 DefIllum fr=24 W128 w=4) or W64 <= 24 regs can test tighter
        // LICM modes (EfuSpec/DomOnly/None + tight_sy_cap) directly under IR3_DOUBLE_ONLY!
    }

    // v338: Zero-spill / zero-occupancy-drop guard for promote_f2f32_loop_phis.
    if (pre_f2f32_phi_nir) {
        const bool already_max_occ =
            (v->pvtmem_size == 0u && v->info.double_threadsize && v->info.max_waves >= 8);
        if (!already_max_occ) {
            nir_shader *fb_nir = pre_f2f32_phi_nir;
            pre_f2f32_phi_nir = nullptr;
            mark_speculatable_global_const_loads(fb_nir);
            hoist_uniform_if_const_loads(fb_nir, /*aggressive=*/true);
            mark_speculatable_global_const_loads(fb_nir);
            lower_global_to_ir3_base_offset(fb_nir);
            lower_ssbo_aligned_offset_shift(fb_nir);
            if (!legacy_v34_mode()) loop_iv_strength_reduce(fb_nir);
            mark_nonuniform_bindless_accesses(fb_nir);
            nir_shader *fb_safe = (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, fb_nir) : nullptr;
            nir_shader *fb_w128 = eligible_occ_clone ? nir_shader_clone(nullptr, fb_nir) : nullptr;
            struct ir3_shader *s_fb = ir3_shader_from_nir(compiler, fb_nir, &sh_opts);
            struct ir3_shader_variant *v_fb = s_fb
                ? ir3_shader_get_variant(s_fb, &key, want_binning, opts.capture_disasm, nullptr, nullptr)
                : nullptr;
            const bool fb_better =
                s_fb && v_fb && v_fb->bin && v_fb->info.size > 0 && v_fb->info.sizedwords > 0 &&
                ((v_fb->pvtmem_size < v->pvtmem_size) ||
                 (v_fb->pvtmem_size == v->pvtmem_size &&
                  ((v_fb->info.double_threadsize && !v->info.double_threadsize) ||
                   (v_fb->info.double_threadsize == v->info.double_threadsize &&
                    v_fb->info.max_waves > v->info.max_waves))));
            if (fb_better) {
                if (s_log_licm) {
                    std::fprintf(stderr,
                                 "[NM-AIR] F2F32-PHI-FALLBACK fn=%s pvt=%u->%u regs=%d->%d w=%d->%d waves=%d->%d\n",
                                 entry.func_name.c_str(), v->pvtmem_size, v_fb->pvtmem_size,
                                 v->info.max_reg + 1, v_fb->info.max_reg + 1,
                                 v->info.double_threadsize ? 128 : 64, v_fb->info.double_threadsize ? 128 : 64,
                                 v->info.max_waves, v_fb->info.max_waves);
                }
                ir3_shader_destroy(shader);
                shader = s_fb;
                v = v_fb;
                final_sh_opts = sh_opts;
                if (safe_delay_nir) ralloc_free(safe_delay_nir);
                safe_delay_nir = fb_safe;
                fb_safe = nullptr;
                if (w128_retry_nir) ralloc_free(w128_retry_nir);
                w128_retry_nir = fb_w128;
                fb_w128 = nullptr;
            } else if (s_fb) {
                ir3_shader_destroy(s_fb);
            }
            if (fb_safe) ralloc_free(fb_safe);
            if (fb_w128) ralloc_free(fb_w128);
        } else {
            ralloc_free(pre_f2f32_phi_nir);
            pre_f2f32_phi_nir = nullptr;
        }
    }

    // Zero-spill / zero-occupancy-drop rollback guard for LSR + 4x partial unrolling:
    // if opt_loop_strength_reduction or opt_partial_unroll_4x caused private-memory spilling
    // or dropped wavesize/occupancy, recompile from pre_lsr_unroll_nir and adopt when better.
    if (pre_lsr_unroll_nir) {
        const bool already_max_occ =
            (v->pvtmem_size == 0u && v->info.double_threadsize && v->info.max_waves >= 8);
        if (!already_max_occ) {
            nir_shader *fb_nir = pre_lsr_unroll_nir;
            pre_lsr_unroll_nir = nullptr;
            run_post_unroll_frontend_tail(fb_nir);
            struct ir3_shader_nir_options fb_ir3_opts{};
            ir3_finalize_nir(compiler, &fb_ir3_opts, fb_nir);
            if (!legacy_v34_mode()) {
                disable_dynamic_ubo_push(fb_nir);
                fold_bit_permutations_to_bfrev(fb_nir);
                fold_half_integer_pow(fb_nir);
                fold_sqrt_with_rsq(fb_nir);
                fold_rcp_square(fb_nir);
                fold_efu_exp_mul(fb_nir);
                simplify_sub16_unpack_and_rcp_chain(fb_nir);
                fold_bool_float_sum_and_loop_log2_ratio(fb_nir);
                opt_txf_floor_half_and_guarded_inc_select(fb_nir);
            }
            nir_shader *fb_pre_licm = nullptr;
            if (!legacy_v34_mode() && !s_disable_licm && shader_has_loop(fb_nir)) {
                fb_pre_licm = nir_shader_clone(nullptr, fb_nir);
                const NmLicmMode lmode = s_licm_spec ? NmLicmMode::FullSpec : NmLicmMode::DomOnly;
                bool fb_licm_changed = run_nm_licm(fb_nir, lmode);
                if (reassociate_loop_invariant_affine(fb_nir)) {
                    fb_licm_changed = true;
                    run_nm_licm(fb_nir, lmode);
                }
                if (!fb_licm_changed) {
                    ralloc_free(fb_pre_licm);
                    fb_pre_licm = nullptr;
                }
            }
            mark_speculatable_global_const_loads(fb_nir);
            hoist_uniform_if_const_loads(fb_nir, /*aggressive=*/true);
            mark_speculatable_global_const_loads(fb_nir);
            lower_global_to_ir3_base_offset(fb_nir);
            lower_ssbo_aligned_offset_shift(fb_nir);
            if (!legacy_v34_mode()) loop_iv_strength_reduce(fb_nir);
            mark_nonuniform_bindless_accesses(fb_nir);
            std::string fb_ssbo_err;
            if (!has_illegal_8bit_or_unaligned_ssbo(fb_nir, fb_ssbo_err)) {
                nir_shader *fb_safe = (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, fb_nir) : nullptr;
                nir_shader *fb_w128 = eligible_occ_clone ? nir_shader_clone(nullptr, fb_nir) : nullptr;
                struct ir3_shader *s_fb = ir3_shader_from_nir(compiler, fb_nir, &sh_opts);
                fb_nir = nullptr;
                struct ir3_shader_variant *v_fb = s_fb
                    ? ir3_shader_get_variant(s_fb, &key, want_binning, opts.capture_disasm, nullptr, nullptr)
                    : nullptr;
                const bool fb_better =
                    s_fb && v_fb && v_fb->bin && v_fb->info.size > 0 && v_fb->info.sizedwords > 0 &&
                    ((v_fb->pvtmem_size < v->pvtmem_size) ||
                     (v_fb->pvtmem_size == v->pvtmem_size &&
                      ((v_fb->info.double_threadsize && !v->info.double_threadsize) ||
                       (v_fb->info.double_threadsize == v->info.double_threadsize &&
                        v_fb->info.max_waves > v->info.max_waves))));
                if (fb_better) {
                    if (s_log_licm) {
                        std::fprintf(stderr,
                                     "[NM-AIR] LSR-UNROLL-FALLBACK fn=%s pvt=%u->%u regs=%d->%d w=%d->%d waves=%d->%d\n",
                                     entry.func_name.c_str(), v->pvtmem_size, v_fb->pvtmem_size,
                                     v->info.max_reg + 1, v_fb->info.max_reg + 1,
                                     v->info.double_threadsize ? 128 : 64, v_fb->info.double_threadsize ? 128 : 64,
                                     v->info.max_waves, v_fb->info.max_waves);
                    }
                    ir3_shader_destroy(shader);
                    shader = s_fb;
                    v = v_fb;
                    final_sh_opts = sh_opts;
                    if (pre_licm_nir) ralloc_free(pre_licm_nir);
                    pre_licm_nir = fb_pre_licm;
                    fb_pre_licm = nullptr;
                    if (safe_delay_nir) ralloc_free(safe_delay_nir);
                    safe_delay_nir = fb_safe;
                    fb_safe = nullptr;
                    if (w128_retry_nir) ralloc_free(w128_retry_nir);
                    w128_retry_nir = fb_w128;
                    fb_w128 = nullptr;
                } else if (s_fb) {
                    ir3_shader_destroy(s_fb);
                }
                if (fb_safe) ralloc_free(fb_safe);
                if (fb_w128) ralloc_free(fb_w128);
            }
            if (fb_nir) ralloc_free(fb_nir);
            if (fb_pre_licm) ralloc_free(fb_pre_licm);
        } else {
            ralloc_free(pre_lsr_unroll_nir);
            pre_lsr_unroll_nir = nullptr;
        }
    }

    // v270/v340 Adreno 750 W128 zero-spill retry: Mesa's X1-85 heuristic drops non-FP16 shaders
    // above 12 full regs to W64 even though Adreno 750 (reg_size_vec4=96) runs 4-6 concurrent
    // W128 waves (512-768 threads/SP) at fr=13..24 with 2x wave width and half preamble cost.
    // v340: if standard W128 retry stays below 6 waves on a borderline W64 shader (e.g. SNL #66
    // TAA fr=19 due to greedy pre-RA saml batching), retry with tight live-SY pressure scheduling
    // (cap=12, then cap=6) and adopt ONLY when it achieves zero-spill W128 with >=6 waves!
    nir_shader *occ_tight_nir = nullptr;
    if (w128_retry_nir) {
        const unsigned full_regs = static_cast<unsigned>(v->info.max_reg + 1);
        const unsigned half_pairs = static_cast<unsigned>((v->info.max_half_reg + 2) / 2);
        const unsigned cur_regs = v->mergedregs ? std::max(full_regs, half_pairs) : (full_regs + half_pairs);
        const bool branch_ok =
            std::min<unsigned>(v->branchstack, compiler->info->threadsize_base * 2u) <=
            compiler->max_branchstack;
        const unsigned tight_max_reg = static_cast<unsigned>(std::max(s_w128_max_reg, 24));
        if (eligible_w128_retry && !v->info.double_threadsize && v->pvtmem_size == 0u &&
            cur_regs <= tight_max_reg && branch_ok) {
            nir_shader *tight_base_nir =
                (!s_no_tight_sy_w128 || eligible_cs_single_low_occ)
                    ? nir_shader_clone(nullptr, w128_retry_nir)
                    : nullptr;
            struct ir3_shader_options dbl_opts = final_sh_opts;
            dbl_opts.api_wavesize = IR3_DOUBLE_ONLY;
            dbl_opts.real_wavesize = IR3_DOUBLE_ONLY;
            const bool large_alu_fs =
                entry.stage == AirStage::Fragment && s_w128_w4_min_insns > 0 &&
                (v->info.sizedwords / 2u) >= static_cast<uint32_t>(s_w128_w4_min_insns);
            const int eff_min_waves = large_alu_fs ? std::min(s_w128_min_waves, 4) : s_w128_min_waves;
            if (cur_regs <= static_cast<unsigned>(s_w128_max_reg)) {
                struct ir3_shader *s_dbl = ir3_shader_from_nir(compiler, w128_retry_nir, &dbl_opts);
                w128_retry_nir = nullptr;
                if (s_dbl) {
                    struct ir3_shader_variant *v_dbl =
                        ir3_shader_get_variant(s_dbl, &key, false, opts.capture_disasm, nullptr, nullptr);
                    const bool waves_ok =
                        v_dbl && v_dbl->info.max_waves >= 4 &&
                        ((eff_min_waves > 0 && static_cast<int>(v_dbl->info.max_waves) >= eff_min_waves) ||
                         static_cast<unsigned>(v_dbl->info.max_waves) * 2u >= static_cast<unsigned>(v->info.max_waves));
                    if (v_dbl && v_dbl->bin && v_dbl->info.size > 0 && v_dbl->info.sizedwords > 0 &&
                        v_dbl->info.double_threadsize && v_dbl->pvtmem_size == 0u && waves_ok) {
                        if (s_log_w128) {
                            std::fprintf(stderr,
                                         "[NM-AIR] W128-PROMOTE fn=%s stg=%u fr=%d->%d hr=%d->%d waves=%u->%u instr=%u->%u\n",
                                         entry.func_name.c_str(), static_cast<unsigned>(entry.stage),
                                         v->info.max_reg + 1, v_dbl->info.max_reg + 1,
                                         v->info.max_half_reg + 1, v_dbl->info.max_half_reg + 1,
                                         v->info.max_waves, v_dbl->info.max_waves,
                                         v->info.sizedwords / 2u, v_dbl->info.sizedwords / 2u);
                        }
                        ir3_shader_destroy(shader);
                        shader = s_dbl;
                        v = v_dbl;
                        final_sh_opts = dbl_opts;
                    } else {
                        ir3_shader_destroy(s_dbl);
                    }
                }
            } else {
                ralloc_free(w128_retry_nir);
                w128_retry_nir = nullptr;
            }

            if (tight_base_nir && !s_no_tight_sy_w128 &&
                (!v->info.double_threadsize || v->info.max_waves < 6)) {
                struct TightSyGuard {
                    explicit TightSyGuard(int cap) { ir3_sched_set_tight_sy_cap(cap); }
                    ~TightSyGuard() { ir3_sched_set_tight_sy_cap(0); }
                };
                const int caps[3] = {12, 6, 4};
                for (int ci = 0; ci < 3 && (!v->info.double_threadsize || v->info.max_waves < 6); ++ci) {
                    nir_shader *attempt_nir = nir_shader_clone(nullptr, tight_base_nir);
                    struct ir3_shader *s_t = nullptr;
                    struct ir3_shader_variant *v_t = nullptr;
                    {
                        TightSyGuard guard(caps[ci]);
                        s_t = ir3_shader_from_nir(compiler, attempt_nir, &dbl_opts);
                        if (s_t) {
                            v_t = ir3_shader_get_variant(s_t, &key, false, opts.capture_disasm, nullptr, nullptr);
                        }
                    }
                    const bool better_w128 =
                        s_t && v_t && v_t->bin && v_t->info.size > 0 && v_t->info.sizedwords > 0 &&
                        v_t->info.double_threadsize && v_t->pvtmem_size == 0u &&
                        v_t->info.max_waves >= 6 &&
                        (!v->info.double_threadsize || v_t->info.max_waves > v->info.max_waves);
                    if (better_w128) {
                        if (s_log_w128) {
                            std::fprintf(stderr,
                                         "[NM-AIR] W128-TIGHT-SY(cap=%d) fn=%s stg=%u fr=%d->%d hr=%d->%d waves=%u->%u instr=%u->%u\n",
                                         caps[ci], entry.func_name.c_str(), static_cast<unsigned>(entry.stage),
                                         v->info.max_reg + 1, v_t->info.max_reg + 1,
                                         v->info.max_half_reg + 1, v_t->info.max_half_reg + 1,
                                         v->info.max_waves, v_t->info.max_waves,
                                         v->info.sizedwords / 2u, v_t->info.sizedwords / 2u);
                        }
                        ir3_shader_destroy(shader);
                        shader = s_t;
                        v = v_t;
                        final_sh_opts = dbl_opts;
                    } else if (s_t) {
                        ir3_shader_destroy(s_t);
                    }
                }
            }
            if (tight_base_nir) {
                occ_tight_nir = tight_base_nir;
                tight_base_nir = nullptr;
            }
        } else {
            occ_tight_nir = w128_retry_nir;
            w128_retry_nir = nullptr;
        }
    }

    // v342: Post-W128 LICM occupancy retry. If FullSpec LICM kept too many hoisted scalars live
    // across loops, leaving a shader at W128 < 6 waves (e.g. SNL #05 DefIllum fr=24 W128 w=4) or
    // W64 <= 24 regs (e.g. SNL #59 Water fr=19 W64), test EfuSpec / DomOnly / None LICM directly
    // under IR3_DOUBLE_ONLY (and tight_sy_cap=6 if needed) and adopt ONLY when it achieves
    // zero-spill W128 with >= 6 waves and strictly higher wave occupancy!
    if (pre_licm_nir) {
        if (eligible_w128_retry && v->pvtmem_size == 0u &&
            (!v->info.double_threadsize || v->info.max_waves < 6)) {
            const unsigned full_regs = static_cast<unsigned>(v->info.max_reg + 1);
            const unsigned half_pairs = static_cast<unsigned>((v->info.max_half_reg + 2) / 2);
            const unsigned cur_regs = v->mergedregs ? std::max(full_regs, half_pairs) : (full_regs + half_pairs);
            const bool branch_ok =
                std::min<unsigned>(v->branchstack, compiler->info->threadsize_base * 2u) <=
                compiler->max_branchstack;
            const unsigned tight_max_reg = static_cast<unsigned>(std::max(s_w128_max_reg, 24));
            if (branch_ok && (v->info.double_threadsize || cur_regs <= tight_max_reg)) {
                struct TightSyGuard {
                    explicit TightSyGuard(int cap) { ir3_sched_set_tight_sy_cap(cap); }
                    ~TightSyGuard() { ir3_sched_set_tight_sy_cap(0); }
                };
                static const bool s_no_efu_licm_post = []() {
                    const char *e = std::getenv("NM_AIR_NO_EFU_LICM");
                    return e && e[0] != '\0' && e[0] != '0';
                }();
                struct ir3_shader_options dbl_opts = final_sh_opts;
                dbl_opts.api_wavesize = IR3_DOUBLE_ONLY;
                dbl_opts.real_wavesize = IR3_DOUBLE_ONLY;

                auto try_w128_licm_mode = [&](NmLicmMode mode, const char *label) {
                    if (v->info.double_threadsize && v->info.max_waves >= 6) return;
                    nir_shader *base_nir = nir_shader_clone(nullptr, pre_licm_nir);
                    if (mode != NmLicmMode::None) {
                        run_nm_licm(base_nir, mode);
                    }
                    mark_speculatable_global_const_loads(base_nir);
                    hoist_uniform_if_const_loads(base_nir, /*aggressive=*/true);
                    mark_speculatable_global_const_loads(base_nir);
                    lower_global_to_ir3_base_offset(base_nir);
                    lower_ssbo_aligned_offset_shift(base_nir);
                    if (!legacy_v34_mode()) loop_iv_strength_reduce(base_nir);
                    mark_nonuniform_bindless_accesses(base_nir);

                    const int caps[3] = {0, 6, 4};
                    const int num_caps = s_no_tight_sy_w128 ? 1 : 3;
                    for (int ci = 0; ci < num_caps && (!v->info.double_threadsize || v->info.max_waves < 6); ++ci) {
                        nir_shader *fb_safe = (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, base_nir) : nullptr;
                        nir_shader *attempt_nir = (ci + 1 < num_caps) ? nir_shader_clone(nullptr, base_nir) : base_nir;
                        if (ci + 1 == num_caps) base_nir = nullptr;
                        struct ir3_shader *s_fb = nullptr;
                        struct ir3_shader_variant *v_fb = nullptr;
                        {
                            TightSyGuard guard(caps[ci]);
                            s_fb = ir3_shader_from_nir(compiler, attempt_nir, &dbl_opts);
                            if (s_fb) {
                                v_fb = ir3_shader_get_variant(s_fb, &key, false, opts.capture_disasm, nullptr, nullptr);
                            }
                        }
                        const bool better =
                            s_fb && v_fb && v_fb->bin && v_fb->info.size > 0 && v_fb->info.sizedwords > 0 &&
                            v_fb->info.double_threadsize && v_fb->pvtmem_size == 0u &&
                            v_fb->info.max_waves >= 6 &&
                            (!v->info.double_threadsize || v_fb->info.max_waves > v->info.max_waves);
                        if (better) {
                            if (s_log_w128 || s_log_licm) {
                                std::fprintf(stderr,
                                             "[NM-AIR] W128-LICM-RETRY(%s,sy=%d) fn=%s stg=%u fr=%d->%d hr=%d->%d waves=%u->%u instr=%u->%u\n",
                                             label, caps[ci], entry.func_name.c_str(), static_cast<unsigned>(entry.stage),
                                             v->info.max_reg + 1, v_fb->info.max_reg + 1,
                                             v->info.max_half_reg + 1, v_fb->info.max_half_reg + 1,
                                             v->info.max_waves, v_fb->info.max_waves,
                                             v->info.sizedwords / 2u, v_fb->info.sizedwords / 2u);
                            }
                            ir3_shader_destroy(shader);
                            shader = s_fb;
                            v = v_fb;
                            final_sh_opts = dbl_opts;
                            if (safe_delay_nir) ralloc_free(safe_delay_nir);
                            safe_delay_nir = fb_safe;
                            fb_safe = nullptr;
                        } else if (s_fb) {
                            ir3_shader_destroy(s_fb);
                        }
                        if (fb_safe) ralloc_free(fb_safe);
                    }
                    if (base_nir) ralloc_free(base_nir);
                };

                if (s_licm_spec) {
                    if (!s_no_efu_licm_post) {
                        try_w128_licm_mode(NmLicmMode::EfuSpec, "efu-spec");
                    }
                    try_w128_licm_mode(NmLicmMode::DomOnly, "dom-only");
                }
                try_w128_licm_mode(NmLicmMode::None, "no-licm");
            }
        }
    }

    // v346/v347: fr=16 -> fr=12 (+33% concurrent waves!) occupancy boost for:
    //  (1) W128 FS and CS shaders sitting at max_waves == 6 (fr=13..16, including Metal CS
    //      where cs_wg_size == 0 such as SNL #09 VolumetricSkyCS 4.2-8.2 ms/f) -> target max_waves >= 8 (fr <= 12).
    //  (2) W64 compute shaders at fr=13..24 -> target max_waves >= 16 (fr <= 12, or >= +2 waves).
    // Straight-line shaders without loops (`!pre_licm_nir`, e.g. WLE TAAPS) require zero instruction
    // growth (`vc->info.sizedwords <= v->info.sizedwords`) so tight-sy never breaks multi-tap texture batching;
    // loop shaders (`pre_licm_nir != nullptr`) allow <= +10% instruction growth across tight-sy / LICM fallbacks.
    if (!s_no_w8_occ_retry && v->pvtmem_size == 0u) {
        const bool want_w128_w8 =
            (eligible_w128_retry || eligible_cs_w8_occ_retry) &&
            v->info.double_threadsize && v->info.max_waves == 6;
        const bool want_w64_cs_boost =
            eligible_cs_w8_occ_retry && !v->info.double_threadsize &&
            v->info.max_waves < 16 && v->info.max_reg >= 12 && v->info.max_reg <= 23;
        if (want_w128_w8 || want_w64_cs_boost) {
            struct TightSyGuard {
                explicit TightSyGuard(int cap) { ir3_sched_set_tight_sy_cap(cap); }
                ~TightSyGuard() { ir3_sched_set_tight_sy_cap(0); }
            };
            const int target_waves = want_w128_w8 ? 8 : 16;
            const bool has_loops = (pre_licm_nir != nullptr);
            const uint32_t max_dwords =
                has_loops ? (v->info.sizedwords + v->info.sizedwords / 10u + 32u) : v->info.sizedwords;
            struct ir3_shader_options occ_opts = final_sh_opts;
            if (want_w128_w8) {
                if (!res.meta.uses_subgroups) {
                    occ_opts.api_wavesize = IR3_DOUBLE_ONLY;
                }
                occ_opts.real_wavesize = IR3_DOUBLE_ONLY;
            }
            int best_miss_fr = v->info.max_reg + 1;
            int best_miss_hr = v->info.max_half_reg + 1;
            int best_miss_waves = v->info.max_waves;
            unsigned best_miss_insns = v->info.sizedwords / 2u;
            unsigned best_miss_pvt = v->pvtmem_size;
            auto note_miss_cand = [&](struct ir3_shader_variant *vc) {
                if (!vc || !vc->bin || vc->info.size == 0 || vc->info.sizedwords == 0) return;
                if (vc->info.double_threadsize != v->info.double_threadsize) return;
                if (vc->pvtmem_size < best_miss_pvt ||
                    (vc->pvtmem_size == best_miss_pvt &&
                     (static_cast<int>(vc->info.max_waves) > best_miss_waves ||
                      (static_cast<int>(vc->info.max_waves) == best_miss_waves && vc->info.max_reg + 1 < best_miss_fr)))) {
                    best_miss_pvt = vc->pvtmem_size;
                    best_miss_waves = vc->info.max_waves;
                    best_miss_fr = vc->info.max_reg + 1;
                    best_miss_hr = vc->info.max_half_reg + 1;
                    best_miss_insns = vc->info.sizedwords / 2u;
                }
            };
            auto accept_occ_cand = [&](struct ir3_shader_variant *vc) -> bool {
                note_miss_cand(vc);
                if (!vc || !vc->bin || vc->info.size == 0 || vc->info.sizedwords == 0) return false;
                if (vc->pvtmem_size != 0u) return false;
                if (vc->info.double_threadsize != v->info.double_threadsize) return false;
                if (vc->info.sizedwords > max_dwords) return false;
                return want_w128_w8 ? (static_cast<int>(vc->info.max_waves) >= 8)
                                    : (static_cast<int>(vc->info.max_waves) >= static_cast<int>(v->info.max_waves) + 2);
            };

            if (occ_tight_nir && !s_no_tight_sy_w128) {
                const int caps[3] = {8, 6, 4};
                for (int ci = 0; ci < 3 && static_cast<int>(v->info.max_waves) < target_waves; ++ci) {
                    nir_shader *attempt_nir =
                        (ci < 2 || eligible_cs_single_low_occ)
                            ? nir_shader_clone(nullptr, occ_tight_nir)
                            : occ_tight_nir;
                    if (ci == 2 && !eligible_cs_single_low_occ) occ_tight_nir = nullptr;
                    struct ir3_shader *s_t = nullptr;
                    struct ir3_shader_variant *v_t = nullptr;
                    {
                        TightSyGuard guard(caps[ci]);
                        s_t = ir3_shader_from_nir(compiler, attempt_nir, &occ_opts);
                        if (s_t) {
                            v_t = ir3_shader_get_variant(s_t, &key, false, opts.capture_disasm, nullptr, nullptr);
                        }
                    }
                    if (accept_occ_cand(v_t)) {
                        if (s_log_w128 || s_log_licm) {
                            std::fprintf(stderr,
                                         "[NM-AIR] W8-OCC-RETRY(tight-sy=%d) fn=%s stg=%u fr=%d->%d hr=%d->%d w=%d waves=%u->%u instr=%u->%u\n",
                                         caps[ci], entry.func_name.c_str(), static_cast<unsigned>(entry.stage),
                                         v->info.max_reg + 1, v_t->info.max_reg + 1,
                                         v->info.max_half_reg + 1, v_t->info.max_half_reg + 1,
                                         v_t->info.double_threadsize ? 128 : 64,
                                         v->info.max_waves, v_t->info.max_waves,
                                         v->info.sizedwords / 2u, v_t->info.sizedwords / 2u);
                        }
                        ir3_shader_destroy(shader);
                        shader = s_t;
                        v = v_t;
                        final_sh_opts = occ_opts;
                    } else if (s_t) {
                        ir3_shader_destroy(s_t);
                    }
                }
            }

            if (pre_licm_nir && static_cast<int>(v->info.max_waves) < target_waves) {
                static const bool s_no_efu_licm_w8 = []() {
                    const char *e = std::getenv("NM_AIR_NO_EFU_LICM");
                    return e && e[0] != '\0' && e[0] != '0';
                }();
                auto try_occ_licm = [&](NmLicmMode mode, const char *label) {
                    if (static_cast<int>(v->info.max_waves) >= target_waves) return;
                    nir_shader *base_nir = nir_shader_clone(nullptr, pre_licm_nir);
                    if (mode != NmLicmMode::None) {
                        run_nm_licm(base_nir, mode);
                    }
                    mark_speculatable_global_const_loads(base_nir);
                    hoist_uniform_if_const_loads(base_nir, /*aggressive=*/true);
                    mark_speculatable_global_const_loads(base_nir);
                    lower_global_to_ir3_base_offset(base_nir);
                    lower_ssbo_aligned_offset_shift(base_nir);
                    if (!legacy_v34_mode()) loop_iv_strength_reduce(base_nir);
                    mark_nonuniform_bindless_accesses(base_nir);

                    const int caps[3] = {0, 6, 4};
                    const int num_caps = s_no_tight_sy_w128 ? 1 : 3;
                    for (int ci = 0; ci < num_caps && static_cast<int>(v->info.max_waves) < target_waves; ++ci) {
                        nir_shader *fb_safe = (safe_delay_nir != nullptr) ? nir_shader_clone(nullptr, base_nir) : nullptr;
                        nir_shader *attempt_nir = (ci + 1 < num_caps) ? nir_shader_clone(nullptr, base_nir) : base_nir;
                        if (ci + 1 == num_caps) base_nir = nullptr;
                        struct ir3_shader *s_fb = nullptr;
                        struct ir3_shader_variant *v_fb = nullptr;
                        {
                            TightSyGuard guard(caps[ci]);
                            s_fb = ir3_shader_from_nir(compiler, attempt_nir, &occ_opts);
                            if (s_fb) {
                                v_fb = ir3_shader_get_variant(s_fb, &key, false, opts.capture_disasm, nullptr, nullptr);
                            }
                        }
                        if (accept_occ_cand(v_fb)) {
                            if (s_log_w128 || s_log_licm) {
                                std::fprintf(stderr,
                                             "[NM-AIR] W8-OCC-RETRY(%s,sy=%d) fn=%s stg=%u fr=%d->%d hr=%d->%d w=%d waves=%u->%u instr=%u->%u\n",
                                             label, caps[ci], entry.func_name.c_str(), static_cast<unsigned>(entry.stage),
                                             v->info.max_reg + 1, v_fb->info.max_reg + 1,
                                             v->info.max_half_reg + 1, v_fb->info.max_half_reg + 1,
                                             v_fb->info.double_threadsize ? 128 : 64,
                                             v->info.max_waves, v_fb->info.max_waves,
                                             v->info.sizedwords / 2u, v_fb->info.sizedwords / 2u);
                            }
                            ir3_shader_destroy(shader);
                            shader = s_fb;
                            v = v_fb;
                            final_sh_opts = occ_opts;
                            if (safe_delay_nir) ralloc_free(safe_delay_nir);
                            safe_delay_nir = fb_safe;
                            fb_safe = nullptr;
                        } else if (s_fb) {
                            ir3_shader_destroy(s_fb);
                        }
                        if (fb_safe) ralloc_free(fb_safe);
                    }
                    if (base_nir) ralloc_free(base_nir);
                };

                if (s_licm_spec) {
                    if (!s_no_efu_licm_w8) {
                        try_occ_licm(NmLicmMode::EfuSpec, "efu-spec");
                    }
                    try_occ_licm(NmLicmMode::DomOnly, "dom-only");
                }
                try_occ_licm(NmLicmMode::None, "no-licm");
            }
            if (s_log_licm && entry.stage == AirStage::Compute &&
                v->info.sizedwords >= 1000u && static_cast<int>(v->info.max_waves) < target_waves) {
                std::fprintf(stderr,
                             "[NM-AIR] W8-OCC-MISS fn=%s subg=%d loops=%d cur(fr=%d hr=%d w=%d waves=%u instr=%u) best(pvt=%u fr=%d hr=%d waves=%u instr=%u max_instr=%u)\n",
                             entry.func_name.c_str(), res.meta.uses_subgroups ? 1 : 0, has_loops ? 1 : 0,
                             v->info.max_reg + 1, v->info.max_half_reg + 1,
                             v->info.double_threadsize ? 128 : 64, v->info.max_waves, v->info.sizedwords / 2u,
                             best_miss_pvt, best_miss_fr, best_miss_hr, best_miss_waves, best_miss_insns,
                             max_dwords / 2u);
            }
        }
    }

    // Low-occupancy W128 -> W64 fallback for Compute shaders (runs AFTER W8-OCC-RETRY so W128
    // has first chance to hit high occupancy). Skip when uses_subgroups && cs_wg_size > 64.
    // Accept W64 ONLY when pvtmem_size does not increase AND either W128 was critically
    // low-occupancy (<=2 waves) or W64 strictly beats 2x the W128 wave count (more threads/SP).
    if (eligible_cs_single_low_occ && occ_tight_nir &&
        v->info.double_threadsize &&
        static_cast<uint32_t>(std::max<int>(0, v->info.max_waves)) <= s_low_occ_max_waves) {
        struct ir3_shader_options single_opts = final_sh_opts;
        single_opts.api_wavesize = IR3_SINGLE_ONLY;
        single_opts.real_wavesize = IR3_SINGLE_ONLY;
        nir_shader *low_occ_nir = occ_tight_nir;
        occ_tight_nir = nullptr;
        struct ir3_shader *s2 = ir3_shader_from_nir(compiler, low_occ_nir, &single_opts);
        if (s2) {
            struct ir3_shader_variant *v2 =
                ir3_shader_get_variant(s2, &key, false, opts.capture_disasm, nullptr, nullptr);
            const uint32_t cur_waves = static_cast<uint32_t>(std::max<int>(0, v->info.max_waves));
            const uint32_t alt_waves =
                v2 ? static_cast<uint32_t>(std::max<int>(0, v2->info.max_waves)) : 0u;
            const bool better_occ =
                v2 && v2->bin && v2->info.size > 0 && v2->info.sizedwords > 0 &&
                v2->pvtmem_size <= v->pvtmem_size &&
                (cur_waves <= 2u || alt_waves > cur_waves * 2u);
            if (better_occ) {
                if (s_log_w128 || s_log_licm) {
                    std::fprintf(stderr,
                                 "[NM-AIR] CS-SINGLE-LOW-OCC fn=%s pvt=%u->%u regs=%d->%d w=%d->%d waves=%u->%u instr=%u->%u\n",
                                 entry.func_name.c_str(), v->pvtmem_size, v2->pvtmem_size,
                                 v->info.max_reg + 1, v2->info.max_reg + 1,
                                 v->info.double_threadsize ? 128 : 64, v2->info.double_threadsize ? 128 : 64,
                                 v->info.max_waves, v2->info.max_waves,
                                 v->info.sizedwords / 2u, v2->info.sizedwords / 2u);
                }
                ir3_shader_destroy(shader);
                shader = s2;
                v = v2;
                final_sh_opts = single_opts;
            } else {
                ir3_shader_destroy(s2);
            }
        }
    }

    if (occ_tight_nir) {
        ralloc_free(occ_tight_nir);
        occ_tight_nir = nullptr;
    }
    if (pre_licm_nir) {
        ralloc_free(pre_licm_nir);
        pre_licm_nir = nullptr;
    }

    if (safe_delay_nir) {
        if ((v->info.max_half_reg >= 0 || nir_uses_fp16) &&
            ir3_bin_uses_relgpr_a0(v->bin, v->info.sizedwords)) {
            struct ir3_shader *s_safe = ir3_shader_from_nir(safe_compiler, safe_delay_nir, &final_sh_opts);
            safe_delay_nir = nullptr;
            if (s_safe) {
                struct ir3_shader_variant *v_safe =
                    ir3_shader_get_variant(s_safe, &key, want_binning, opts.capture_disasm, nullptr, nullptr);
                if (v_safe && v_safe->bin && v_safe->info.size > 0 && v_safe->info.sizedwords > 0) {
                    ir3_shader_destroy(shader);
                    shader = s_safe;
                    v = v_safe;
                } else {
                    ir3_shader_destroy(s_safe);
                }
            }
        } else {
            ralloc_free(safe_delay_nir);
            safe_delay_nir = nullptr;
        }
    }

    // Use the final variant's hardware wave width, not Metal's SIMD width.
    // The branch stack may allow an odd number of waves, but A7xx allocates
    // them in pairs. Dynamic groups are checked at dispatch against this cap.
    uint32_t max_waves = v->info.max_waves;
    if (entry.stage == AirStage::Compute && v->has_barrier) {
        max_waves -= max_waves % compiler->info->wave_granularity;
        if (!max_waves || cs_wg_size > max_waves * v->info.subgroup_size ||
            v->shared_size > compiler->info->cs_shared_mem_size) {
            ir3_shader_destroy(shader);
            res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
            res.error_detail = "Workgroup exceeds IR3 barrier residency";
            return res;
        }
    }

    res.ir3_bytes.resize(v->info.size);
    std::memcpy(res.ir3_bytes.data(), v->bin, v->info.size);

    if (opts.capture_disasm && v->disasm_info.disasm) {
        res.disasm_text = v->disasm_info.disasm;
    }

    NmAirReflection &refl = res.reflection;
    std::memset(&refl, 0, sizeof(refl));
    refl.idiv_ubo_count = ubo_div_refl.idiv_ubo_count;
    for (uint32_t ui = 0u; ui < ubo_div_refl.idiv_ubo_count && ui < NM_AIR_MAX_UBO_DIV_SPECS; ++ui) {
        refl.idiv_ubo_slots[ui] = ubo_div_refl.idiv_ubo_slots[ui];
        refl.idiv_ubo_offsets[ui] = ubo_div_refl.idiv_ubo_offsets[ui];
    }
    refl.chip_id = chip_id;
    refl.stage = stage_to_cabi(entry.stage);
    refl.sizedwords = v->info.sizedwords;
    refl.binary_bytes = v->info.size;
    refl.constlen_vec4s = v->constlen;
    refl.instrlen_blocks = v->instrlen;
    refl.max_full_reg = v->info.max_reg;
    refl.max_half_reg = v->info.max_half_reg;
    refl.full_reg_footprint = (v->info.max_reg >= 0) ? static_cast<uint32_t>(v->info.max_reg + 1) : 0u;
    refl.half_reg_footprint = (v->info.max_half_reg >= 0) ? static_cast<uint32_t>(v->info.max_half_reg + 1) : 0u;
    refl.branchstack = ir3_shader_branchstack_hw(v);
    refl.shared_size_bytes = v->shared_size;
    refl.pvtmem_size_bytes = v->pvtmem_size;
    refl.subgroup_size = v->info.subgroup_size;
    refl.max_waves = max_waves;
    refl.local_size[0] = v->local_size[0] ? v->local_size[0] : res.meta.local_size[0];
    refl.local_size[1] = v->local_size[1] ? v->local_size[1] : res.meta.local_size[1];
    refl.local_size[2] = v->local_size[2] ? v->local_size[2] : res.meta.local_size[2];

    refl.total_in = v->total_in;
    refl.sysval_in = v->sysval_in;
    refl.varying_in = v->varying_in;
    refl.attr_in = v->attr_in;
    refl.num_uavs = v->num_uavs;
    refl.num_samp = (v->num_samp > 0) ? static_cast<uint32_t>(v->num_samp) : 0u;
    refl.fb_fetch_mask = res.meta.fb_fetch_mask;

    const bool has_kill = v->has_kill || res.meta.uses_discard;
    if (v->info.max_half_reg >= 0 || nir_uses_fp16) refl.flags |= NM_AIR_REFL_USES_FP16;
    if (res.meta.uses_bindless)    refl.flags |= NM_AIR_REFL_USES_BINDLESS;
    if (v->info.double_threadsize) refl.flags |= NM_AIR_REFL_DOUBLE_THREADSIZE;
    if (v->writes_pos)             refl.flags |= NM_AIR_REFL_WRITES_POSITION;
    if (has_kill)                  refl.flags |= (NM_AIR_REFL_USES_DISCARD | NM_AIR_REFL_HAS_KILL);
    if (v->early_preamble)         refl.flags |= NM_AIR_REFL_EARLY_PREAMBLE;
    if (res.meta.uses_subgroups)   refl.flags |= NM_AIR_REFL_USES_SUBGROUPS;
    if (v->shared_size > 0 || res.meta.uses_shared_mem) refl.flags |= NM_AIR_REFL_USES_SHARED_MEM;
    if (v->mergedregs)             refl.flags |= NM_AIR_REFL_MERGED_REGS;
    if (v->need_pixlod)            refl.flags |= NM_AIR_REFL_NEED_PIXLOD;
    if (v->need_full_quad)         refl.flags |= NM_AIR_REFL_NEED_FULL_QUAD;
    if (v->no_earlyz)              refl.flags |= NM_AIR_REFL_NO_EARLYZ;
    if (v->sample_shading)         refl.flags |= NM_AIR_REFL_SAMPLE_SHADING;
    if (v->dual_src_blend)         refl.flags |= NM_AIR_REFL_DUAL_SRC_BLEND;
    if (v->writes_smask)           refl.flags |= NM_AIR_REFL_WRITES_SMASK;
    if (v->writes_psize)           refl.flags |= NM_AIR_REFL_WRITES_PSIZE;
    if (v->pvtmem_per_wave)        refl.flags |= NM_AIR_REFL_PVTMEM_PER_WAVE;
    if (v->frag_face)              refl.flags |= NM_AIR_REFL_FRAG_FACE;
    if (res.meta.uses_simdgroup_matrix) refl.flags |= NM_AIR_REFL_USES_SIMDGROUP_MATRIX;
    if (entry.stage == AirStage::Compute && (v->cs.force_linear_dispatch || res.meta.uses_subgroups || res.meta.uses_simdgroup_matrix)) refl.flags |= NM_AIR_REFL_CS_FORCE_LINEAR;
    if (entry.stage == AirStage::Compute && v->cs.round_robin_mode)      refl.flags |= NM_AIR_REFL_CS_ROUND_ROBIN;
    if (entry.stage == AirStage::Compute && v->has_barrier)              refl.flags |= NM_AIR_REFL_CS_HAS_BARRIER;
    if (entry.stage == AirStage::Compute && nir_cs_writes_3d_image)      refl.flags |= NM_AIR_REFL_CS_WRITES_3D_IMAGE;
    if (entry.stage == AirStage::Compute) {
        refl.flags |= (ubo_div_refl.flags & (NM_AIR_REFL_CS_WGS_IDIV | NM_AIR_REFL_CS_WGS_LOOP));
        if (res.meta.cs_reads_untracked_ptr)  refl.flags |= NM_AIR_REFL_CS_READS_UNTRACKED_PTR;
        if (res.meta.cs_writes_untracked_ptr) refl.flags |= NM_AIR_REFL_CS_WRITES_UNTRACKED_PTR;
    }
    if (entry.stage == AirStage::Fragment && v->has_no_side_effects) {
        refl.flags |= NM_AIR_REFL_FS_NO_SIDE_EFFECTS;
        if (v->empty && v->has_no_ds_effects && !has_kill && !v->no_earlyz) {
            refl.flags |= NM_AIR_REFL_FS_EMPTY;
        }
    }

    sha256_bytes(res.ir3_bytes.data(), res.ir3_bytes.size(), refl.binary_sha256);

    // Initialize all hardware regids/locs to unused sentinels (0xFC for regids, 0xFF for VPC locs).
    constexpr uint32_t kInvalidReg = NM_AIR_INVALID_REGID;
    constexpr uint32_t kInvalidLoc = 0xFFu;
    refl.consts_ubo_idx = -1;
    refl.constant_data_offset = v->info.constant_data_offset;
    refl.constant_data_size = v->constant_data_size;

    refl.cs_local_id_regid = kInvalidReg;
    refl.cs_wgid_constid = kInvalidReg;
    refl.cs_wgsize_constid = kInvalidReg;
    refl.cs_num_workgroups_constid = kInvalidReg;

    refl.vs_vertex_id_regid = kInvalidReg;
    refl.vs_instance_id_regid = kInvalidReg;
    refl.vs_pos_regid = kInvalidReg;
    refl.vs_psize_regid = kInvalidReg;
    refl.vs_layer_regid = kInvalidReg;
    refl.vs_viewport_regid = kInvalidReg;
    refl.vs_driver_param_offset_vec4 = 0u;
    refl.vs_driver_param_dwords = 0u;
    refl.vs_clip_dist0_regid = kInvalidReg;
    refl.vs_clip_dist1_regid = kInvalidReg;
    refl.vs_clip_mask = 0u;

    refl.fs_face_regid = kInvalidReg;
    refl.fs_sample_id_regid = kInvalidReg;
    refl.fs_sample_mask_in_regid = kInvalidReg;
    refl.fs_coord_xy_regid = kInvalidReg;
    refl.fs_coord_zw_regid = kInvalidReg;
    for (int i = 0; i < 7; ++i) refl.fs_ij_regid[i] = kInvalidReg;
    refl.fs_depth_regid = kInvalidReg;
    refl.fs_smask_out_regid = kInvalidReg;
    refl.fs_stencilref_regid = kInvalidReg;
    for (int i = 0; i < 8; ++i) refl.fs_mrt_regid[i] = kInvalidReg;
    refl.fs_primid_loc = kInvalidLoc;
    refl.fs_viewid_loc = kInvalidLoc;

    const struct ir3_const_state *cs = ir3_const_state(v);
    if (cs) {
        refl.consts_ubo_idx = cs->consts_ubo.idx;
    }

    if (entry.stage == AirStage::Compute) {
        // On A740, ir3 allocates SYSTEM_VALUE_WORKGROUP_ID in shared reg r48.x (0xC0), NOT driver params!
        // Leave cs_wgid_constid = 0xFC when unused (Mesa tu_shader.cc:2227) — never overwrite with dp_base!
        refl.cs_local_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
        refl.cs_wgid_constid = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);
        if (cs && cs->num_driver_params > 0) {
            const uint32_t dp_base = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4 * 4u;
            refl.cs_wgsize_constid = dp_base + IR3_DP_CS(local_group_size_x);
            refl.cs_num_workgroups_constid = dp_base + IR3_DP_CS(num_work_groups_x);
        }
    } else if (entry.stage == AirStage::Vertex) {
        refl.vs_vertex_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_VERTEX_ID);
        refl.vs_instance_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_INSTANCE_ID);
        // Skip zero-initialized output holes (slot==0 == VARYING_SLOT_POS, regid==0xFC)
        // that ir3 `lower_binning` can leave if a non-position output preceded position.
        auto find_valid_output_regid = [&](gl_varying_slot slot) -> uint32_t {
            for (unsigned j = 0; j < v->outputs_count; ++j) {
                if (v->outputs[j].slot == slot && VALIDREG(v->outputs[j].regid)) {
                    return ir3_get_output_regid(&v->outputs[j]);
                }
            }
            return kInvalidReg;
        };
        refl.vs_pos_regid = find_valid_output_regid(VARYING_SLOT_POS);
        refl.vs_psize_regid = find_valid_output_regid(VARYING_SLOT_PSIZ);
        refl.vs_layer_regid = find_valid_output_regid(VARYING_SLOT_LAYER);
        refl.vs_viewport_regid = find_valid_output_regid(VARYING_SLOT_VIEWPORT);
        refl.vs_clip_dist0_regid = find_valid_output_regid(VARYING_SLOT_CLIP_DIST0);
        refl.vs_clip_dist1_regid = find_valid_output_regid(VARYING_SLOT_CLIP_DIST1);
        uint32_t cmask = v->clip_mask;
        if (cmask == 0u) {
            if (VALIDREG(refl.vs_clip_dist0_regid)) {
                auto it = res.meta.output_compmask_by_slot.find(VARYING_SLOT_CLIP_DIST0);
                cmask |= (it != res.meta.output_compmask_by_slot.end() && it->second) ? (it->second & 0xFu) : 0xFu;
            }
            if (VALIDREG(refl.vs_clip_dist1_regid)) {
                auto it = res.meta.output_compmask_by_slot.find(VARYING_SLOT_CLIP_DIST1);
                cmask |= ((it != res.meta.output_compmask_by_slot.end() && it->second) ? (it->second & 0xFu) : 0xFu) << 4;
            }
        }
        refl.vs_clip_mask = cmask & 0xFFu;
        if (cs && cs->num_driver_params > 0 &&
            ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS, v->constlen)) {
            refl.vs_driver_param_offset_vec4 = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
            refl.vs_driver_param_dwords = cs->num_driver_params;
        }

        // Hard compile-time safety invariant (v8 / #403): on Adreno A6XX/A7XX, neither
        // VFD_DEST_CNTL_INSTR nor SP_VS_OUTPUT_REG has a HALF_PRECISION bit — both always read/write
        // 32-bit full registers (rN.c), and VPC interpolators are always 32-bit.
        for (unsigned i = 0; i < v->inputs_count; ++i) {
            if (!v->inputs[i].sysval && v->inputs[i].half) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: VS input allocated to 16-bit half register (VFD requires 32-bit full reg)";
                return res;
            }
        }
        for (unsigned i = 0; i < v->outputs_count; ++i) {
            if (v->outputs[i].half) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: VS output allocated to 16-bit half register (SP_VS_OUTPUT_REG/VPC requires 32-bit full reg)";
                return res;
            }
        }
    } else if (entry.stage == AirStage::Fragment) {
        refl.fs_fragcoord_compmask = v->fragcoord_compmask;
        refl.fs_face_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_FRONT_FACE);
        refl.fs_sample_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_SAMPLE_ID);
        refl.fs_sample_mask_in_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_SAMPLE_MASK_IN);
        refl.fs_coord_xy_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_FRAG_COORD);
        refl.fs_coord_zw_regid = VALIDREG(refl.fs_coord_xy_regid) ? (refl.fs_coord_xy_regid + 2u) : kInvalidReg;
        const uint32_t shading_rate_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_FRAG_SHADING_RATE);
        for (unsigned i = 0; i < 7u; ++i) {
            refl.fs_ij_regid[i] = ir3_find_sysval_regid(v, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);
        }
        // Exact A7XX SP_PS_CNTL_1.SYSVAL_REGS_COUNT formula (tu_shader.cc:2395-2414):
        uint32_t sysval_regs = 0;
        for (unsigned i = 0; i < 7u; ++i) {
            if (VALIDREG(refl.fs_ij_regid[i])) {
                sysval_regs += (i == static_cast<unsigned>(IJ_PERSP_CENTER_RHW)) ? 1u : 2u;
            }
        }
        for (uint32_t sv : {refl.fs_face_regid, refl.fs_sample_id_regid,
                            refl.fs_sample_mask_in_regid, shading_rate_regid}) {
            if (VALIDREG(sv)) sysval_regs += 1u;
        }
        for (uint32_t sv : {refl.fs_coord_xy_regid, refl.fs_coord_zw_regid}) {
            if (VALIDREG(sv)) sysval_regs += 2u;
        }
        refl.fs_sysval_regs_count = sysval_regs;

        refl.fs_depth_regid = ir3_find_output_regid(v, FRAG_RESULT_DEPTH);
        refl.fs_smask_out_regid = ir3_find_output_regid(v, FRAG_RESULT_SAMPLE_MASK);
        refl.fs_stencilref_regid = ir3_find_output_regid(v, FRAG_RESULT_STENCIL);
        if (VALIDREG(refl.fs_depth_regid)) refl.flags |= NM_AIR_REFL_WRITES_DEPTH;

        uint32_t fs_alias_comps = 0u;
        for (unsigned i = 0; i < 8u; ++i) {
            int oidx = ir3_find_output(v, static_cast<gl_varying_slot>(FRAG_RESULT_DATA0 + i));
            if (oidx >= 0) {
                const struct ir3_shader_output &fo = v->outputs[oidx];
                refl.fs_mrt_regid[i] = ir3_get_output_regid(&fo);
                if (VALIDREG(fo.regid) || fo.aliased_components) {
                    refl.fs_mrt_written_mask |= (1u << i);
                    if (fo.half) refl.fs_mrt_half_mask |= (1u << i);
                    fs_alias_comps += static_cast<uint32_t>(__builtin_popcount(fo.aliased_components & 0xFu));
                }
            }
        }
        {
            static const bool sLogAlias = []() {
                const char *e = std::getenv("NM_AIR_LOG_ALIAS_RT");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            if (sLogAlias) {
                static std::atomic<uint64_t> g_fs_tot{0};
                static std::atomic<uint64_t> g_fs_hit{0};
                static std::atomic<uint64_t> g_fs_comps{0};
                const uint64_t t = g_fs_tot.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (fs_alias_comps > 0u) {
                    g_fs_hit.fetch_add(1u, std::memory_order_relaxed);
                    g_fs_comps.fetch_add(fs_alias_comps, std::memory_order_relaxed);
                }
                if (t == 1u || t == 25u || (t % 100u) == 0u) {
                    std::fprintf(stderr,
                                 "[NM-AIR] AliasRT: fs_aliased=%llu/%llu total_comps=%llu\n",
                                 static_cast<unsigned long long>(g_fs_hit.load(std::memory_order_relaxed)),
                                 static_cast<unsigned long long>(t),
                                 static_cast<unsigned long long>(g_fs_comps.load(std::memory_order_relaxed)));
                }
            }
        }

        // Exact VPC varying LM transfer mask (tu_shader.cc:2487-2505)
        for (int i = ir3_next_varying(v, -1); i < static_cast<int>(v->inputs_count);
             i = ir3_next_varying(v, i)) {
            if (v->inputs[i].inloc >= v->total_in) continue;
            const unsigned loc = v->inputs[i].inloc;
            const unsigned ncomp = static_cast<unsigned>(util_last_bit(v->inputs[i].compmask));
            for (unsigned j = 0; j < ncomp; ++j) {
                const unsigned comploc = loc + j;
                if (comploc < 128u) refl.fs_varmask[comploc / 32u] |= (1u << (comploc % 32u));
            }
        }
        refl.fs_primid_loc = ir3_find_input_loc(v, VARYING_SLOT_PRIMITIVE_ID);
        refl.fs_viewid_loc = ir3_find_input_loc(v, VARYING_SLOT_VIEW_INDEX);

        // FS initial texture prefetch state (SP_PS_INITIAL_TEX_LOAD_{CNTL,CMD} + INDEX_CMD)
        refl.num_sampler_prefetch = std::min<uint32_t>(v->num_sampler_prefetch, NM_AIR_MAX_SAMPLER_PREFETCH);
        refl.prefetch_bary_type = static_cast<uint32_t>(v->prefetch_bary_type);
        refl.prefetch_end_of_quad = (v->prefetch_end_of_quad && !used_shfl_deriv) ? 1u : 0u;
        for (uint32_t i = 0; i < refl.num_sampler_prefetch; ++i) {
            const struct ir3_sampler_prefetch &sp = v->sampler_prefetch[i];
            NmAirSamplerPrefetch &dst = refl.sampler_prefetch[i];
            dst.src = sp.src;
            dst.bindless = sp.bindless ? 1u : 0u;
            dst.samp_id = sp.samp_id;
            dst.tex_id = sp.tex_id;
            dst.samp_bindless_id = sp.samp_bindless_id;
            dst.tex_bindless_id = sp.tex_bindless_id;
            dst.dst = sp.dst;
            dst.wrmask = sp.wrmask;
            dst.half_precision = sp.half_precision;
            dst.tex_opc = (sp.tex_opc == OPC_SAM) ? 0u : static_cast<uint8_t>(sp.tex_opc);
        }

        // Hard compile-time safety invariant (B1-P0.1 / #353 & v8 / #403): verify no FS varying slot
        // collided with a barycentric/sysval slot in v->inputs[], no active flat varying was allocated
        // to a 16-bit half register (flat.b cannot downconvert 32-bit VPC values), and any active
        // non-flat barycentric varying has a valid IJ sysval regid programmed!
        bool has_nonflat_bary = false;
        for (unsigned i = 0; i < v->inputs_count; ++i) {
            if (v->inputs[i].sysval && v->inputs[i].bary) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: FS input slot collided between sysval and barycentric varying";
                return res;
            }
            if (v->inputs[i].bary && v->inputs[i].flat && v->inputs[i].half &&
                v->inputs[i].compmask && v->inputs[i].inloc < v->total_in) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: FS flat varying allocated to 16-bit half register (flat.b requires 32-bit load)";
                return res;
            }
            if (v->inputs[i].bary && !v->inputs[i].flat && v->inputs[i].compmask &&
                v->inputs[i].inloc < v->total_in) {
                has_nonflat_bary = true;
            }
        }
        if (has_nonflat_bary) {
            bool any_ij = false;
            for (unsigned i = 0; i < 7u; ++i) {
                if (VALIDREG(refl.fs_ij_regid[i])) {
                    any_ij = true;
                    break;
                }
            }
            if (!any_ij || refl.fs_sysval_regs_count == 0u) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: FS uses non-flat barycentric varying without valid IJ sysval";
                return res;
            }
        }
    }

    // Export IR3 hardware input/output registers merged with our AIR metadata.
    res.meta.inputs.clear();
    for (unsigned i = 0; i < v->inputs_count; ++i) {
        NmAirIoSlot slot{};
        slot.slot = v->inputs[i].slot;
        if (auto it = res.meta.vertex_float_input_by_slot.find(slot.slot);
            it != res.meta.vertex_float_input_by_slot.end()) {
            slot.float_input = it->second;
        }
        slot.regid = v->inputs[i].regid;
        slot.inloc = v->inputs[i].inloc;
        slot.compmask = v->inputs[i].compmask;
        slot.half = v->inputs[i].half ? 1u : 0u;
        slot.sysval = v->inputs[i].sysval ? 1u : 0u;
        slot.bary = v->inputs[i].bary ? 1u : 0u;
        slot.flat = v->inputs[i].flat ? 1u : 0u;
        slot.interp_mode = v->inputs[i].flat ? 1u : 0u;
        if (auto iit = res.meta.input_interp_by_slot.find(slot.slot); iit != res.meta.input_interp_by_slot.end()) {
            slot.interp_mode = iit->second;
        }
        if (auto nit = res.meta.input_name_by_slot.find(slot.slot); nit != res.meta.input_name_by_slot.end()) {
            format_io_tag(nit->second, slot.name);
        }
        if (!slot.sysval) {
            if (entry.stage == AirStage::Vertex && slot.slot >= VERT_ATTRIB_GENERIC0)
                slot.location = slot.slot - VERT_ATTRIB_GENERIC0;
            else if (entry.stage == AirStage::Fragment && slot.slot >= VARYING_SLOT_VAR0)
                slot.location = slot.slot - VARYING_SLOT_VAR0;
        }
        res.meta.inputs.push_back(slot);
    }

    res.meta.outputs.clear();
    for (unsigned i = 0; i < v->outputs_count; ++i) {
        NmAirIoSlot slot{};
        slot.slot = v->outputs[i].slot;
        slot.regid = v->outputs[i].regid;
        slot.half = v->outputs[i].half ? 1u : 0u;
        slot.aliased_components = v->outputs[i].aliased_components;
        if (auto mit = res.meta.output_compmask_by_slot.find(slot.slot);
            mit != res.meta.output_compmask_by_slot.end() && mit->second != 0) {
            slot.compmask = mit->second;
        } else if (slot.slot == VARYING_SLOT_PSIZ || slot.slot == VARYING_SLOT_LAYER ||
                   slot.slot == VARYING_SLOT_VIEWPORT || slot.slot == FRAG_RESULT_DEPTH ||
                   slot.slot == FRAG_RESULT_SAMPLE_MASK || slot.slot == FRAG_RESULT_STENCIL) {
            slot.compmask = 0x1u;
        } else {
            slot.compmask = 0xFu;
        }
        if (auto nit = res.meta.output_name_by_slot.find(slot.slot); nit != res.meta.output_name_by_slot.end()) {
            format_io_tag(nit->second, slot.name);
        }
        if (entry.stage == AirStage::Fragment && slot.slot >= FRAG_RESULT_DATA0)
            slot.location = slot.slot - FRAG_RESULT_DATA0;
        else if (entry.stage == AirStage::Vertex && slot.slot >= VARYING_SLOT_VAR0)
            slot.location = slot.slot - VARYING_SLOT_VAR0;
        res.meta.outputs.push_back(slot);
    }

    if (cs) {
        for (unsigned i = 0; i < cs->ubo_state.num_enabled; ++i) {
            const struct ir3_ubo_range &r = cs->ubo_state.range[i];
            NmAirUboRange ur{};
            ur.binding = r.ubo.block;
            ur.desc_set = r.ubo.bindless_base;
            ur.bindless = r.ubo.bindless ? 1u : 0u;
            ur.start_bytes = r.start;
            ur.end_bytes = r.end;
            ur.dst_offset_bytes = r.offset;
            res.ubo_ranges.push_back(ur);
        }
        refl.imm_const_offset_vec4 = cs->allocs.max_const_offset_vec4;
    }

    // Exact Turnip tu_xs_get_immediates_packet_size_dwords() formula (tu_shader.cc:1836-1850):
    // On A740 (a7xx_gen2, load_shader_consts_via_preamble=false), immediates are uploaded via CP_LOAD_STATE6_*.
    if (cs && v->imm_state.values && v->imm_state.count > 0 &&
        !compiler->info->props.load_shader_consts_via_preamble) {
        const uint32_t base = cs->allocs.max_const_offset_vec4;
        const int32_t raw_vec4s = static_cast<int32_t>((v->imm_state.count + 3u) / 4u);
        const int32_t clamped_vec4s = std::max<int32_t>(
            std::min<int32_t>(raw_vec4s + static_cast<int32_t>(base), static_cast<int32_t>(v->constlen)) -
                static_cast<int32_t>(base),
            0);
        const uint32_t imm_dwords = static_cast<uint32_t>(clamped_vec4s) * 4u;
        if (imm_dwords > 0) {
            res.imm_words.assign(imm_dwords, 0u);
            const uint32_t copy_n = std::min<uint32_t>(imm_dwords, v->imm_state.count);
            std::memcpy(res.imm_words.data(), v->imm_state.values, copy_n * sizeof(uint32_t));
        }
    }

    ir3_shader_destroy(shader);
    res.status = NM_AIR_OK;
    return res;
#endif
}

LoweringResult compile_ycbcr_csc_cs(void *mesa_ir3_compiler,
                                    uint32_t chip_id,
                                    uint32_t matrix,
                                    bool full_range,
                                    bool is_p010) {
    LoweringResult res;
#ifndef NM_AIR_HAS_MESA
    (void)mesa_ir3_compiler;
    (void)chip_id;
    (void)matrix;
    (void)full_range;
    (void)is_p010;
    res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    res.error_detail = "Mesa NIR/IR3 backend not linked";
    return res;
#else
    if (!mesa_ir3_compiler) {
        res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
        res.error_detail = "Mesa ir3_compiler handle is null";
        return res;
    }
    if (matrix > NM_AIR_YCBCR_BT2020) {
        res.status = NM_AIR_ERR_INVALID_ARGUMENT;
        res.error_detail = "invalid YCbCr matrix selector";
        return res;
    }

    // Compute exact Mesa 85fda3b36405 YCbCr->RGB matrix matching nir_lower_tex.c:350-415 & u_ycbcr.h.
    const unsigned bpc = is_p010 ? 10u : 8u;
    const unsigned bpcs[3] = {bpc, bpc, bpc};
    float range[3][2]{};
    if (full_range) {
        util_get_full_range_coeffs(range, bpcs);
    } else {
        util_get_narrow_range_coeffs(range, bpcs);
    }
    float mat[3][4]{};
    if (matrix == NM_AIR_YCBCR_BT709) {
        util_get_ycbcr_to_rgb_matrix(mat, util_ycbcr_bt709_coeffs);
    } else if (matrix == NM_AIR_YCBCR_BT2020) {
        util_get_ycbcr_to_rgb_matrix(mat, util_ycbcr_bt2020_coeffs);
    } else {
        util_get_ycbcr_to_rgb_matrix(mat, util_ycbcr_bt601_coeffs);
    }
    util_ycbcr_adjust_from_range(mat, range);
    // Apple 'x420'/'xf20' and Adreno FMT6_P010 store 10-bit samples MSB-aligned (bits 15..6),
    // so full-scale 1023 maps to 65472/65535 as UNORM16.
    const float p010_scale = is_p010 ? (65535.0f / 65472.0f) : 1.0f;

    struct ir3_compiler *compiler = static_cast<struct ir3_compiler *>(mesa_ir3_compiler);
    nir_builder b = nir_builder_init_simple_shader(
        MESA_SHADER_COMPUTE, ir3_get_compiler_options(compiler), "nm_ycbcr_csc");
    b.shader->info.internal = true;
    b.shader->info.workgroup_size[0] = 8u;
    b.shader->info.workgroup_size[1] = 8u;
    b.shader->info.workgroup_size[2] = 1u;
    b.shader->info.workgroup_size_variable = false;
    b.shader->info.num_textures = 1u;
    b.shader->info.num_ubos = 1u;
    b.shader->info.num_ssbos = 1u;
    BITSET_SET(b.shader->info.textures_used, 0);

    // Global invocation coordinate: wg_id * (8, 8, 1) + local_id (zero driver_params needed).
    nir_def *wg_id = nir_load_workgroup_id(&b);
    nir_def *lid = nir_load_local_invocation_id(&b);
    nir_def *gid = nir_iadd(&b, nir_imul(&b, wg_id, nir_imm_ivec3(&b, 8, 8, 1)), lid);
    nir_def *gx = nir_channel(&b, gid, 0);
    nir_def *gy = nir_channel(&b, gid, 1);

    // Bindless slot 3: params UBO { uint32_t width, height, dst_stride_bytes, 0 }.
    struct _nir_bindless_resource_ir3_indices bi{};
    bi.desc_set = 0u;
    nir_def *ubo_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 3), bi);
    struct _nir_load_ubo_indices ubo_idx{};
    ubo_idx.align_mul = 16u;
    ubo_idx.align_offset = 0u;
    ubo_idx.range_base = 0u;
    ubo_idx.range = 16u;
    nir_def *params = _nir_build_load_ubo(&b, 4, 32, ubo_h, nir_imm_int(&b, 0), ubo_idx);
    nir_def *width = nir_channel(&b, params, 0);
    nir_def *height = nir_channel(&b, params, 1);
    nir_def *dst_stride = nir_channel(&b, params, 2);

    nir_def *in_bounds = nir_iand(&b, nir_ult(&b, gx, width), nir_ult(&b, gy, height));
    nir_if *nif = nir_push_if(&b, in_bounds);

    // Normalized texel-center UV matching Vulkan/Turnip bilinear chroma sampling.
    // Emit fmul+frcp directly (ir3_compiler.c:127 sets .lower_fdiv = true; nir_op_fdiv is unhandled in emit_alu).
    nir_def *fx = nir_fadd_imm(&b, nir_u2f32(&b, gx), 0.5);
    nir_def *fy = nir_fadd_imm(&b, nir_u2f32(&b, gy), 0.5);
    nir_def *u = nir_fmul(&b, fx, nir_frcp(&b, nir_u2f32(&b, width)));
    nir_def *v = nir_fmul(&b, fy, nir_frcp(&b, nir_u2f32(&b, height)));
    nir_def *uv = nir_vec2(&b, u, v);

    // Bindless slot 0: 2-plane YCbCr texture (fd6_view.cc:46-68 swiz {Z,X,Y,W} => .x=Cr,.y=Y,.z=Cb,.w=1).
    // Bindless slot 1: linear CLAMP_TO_EDGE sampler (chroma_linear=1).
    nir_def *tex_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 0), bi);
    nir_def *smp_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 1), bi);
    nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4u);
    tex->op = nir_texop_txl;
    tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
    tex->is_array = false;
    tex->is_shadow = false;
    tex->coord_components = 2;
    tex->dest_type = nir_type_float32;
    tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
    tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
    tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
    tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
    nir_def_init(&tex->instr, &tex->def, 4, 32);
    nir_builder_instr_insert(&b, &tex->instr);

    nir_def *y = nir_channel(&b, &tex->def, 1);
    nir_def *cb = nir_channel(&b, &tex->def, 2);
    nir_def *cr = nir_channel(&b, &tex->def, 0);
    if (is_p010) {
        y = nir_fmul_imm(&b, y, p010_scale);
        cb = nir_fmul_imm(&b, cb, p010_scale);
        cr = nir_fmul_imm(&b, cr, p010_scale);
    }

    // Use nir_fmad (not nir_ffma): Mesa 85fda3b36405 ir3_compiler.c:134 sets
    // float_mul_add32 = has_fmad | fuse (no has_ffma), so nir_opt_algebraic never
    // lowers strict nir_op_ffma and ir3 emit_alu aborts with "Unhandled ALU op: ffma".
    auto eval_row = [&](int r) -> nir_def * {
        nir_def *acc = nir_imm_float(&b, mat[r][3]);
        if (mat[r][2] != 0.0f) acc = nir_fmad(&b, cr, nir_imm_float(&b, mat[r][2]), acc);
        if (mat[r][1] != 0.0f) acc = nir_fmad(&b, cb, nir_imm_float(&b, mat[r][1]), acc);
        if (mat[r][0] != 0.0f) acc = nir_fmad(&b, y, nir_imm_float(&b, mat[r][0]), acc);
        return nir_fsat(&b, acc);
    };
    nir_def *out_r = eval_row(0);
    nir_def *out_g = eval_row(1);
    nir_def *out_b = eval_row(2);

    // Pack little-endian BGRA8Unorm: byte0=B, byte1=G, byte2=R, byte3=A(255).
    nir_def *ub = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, out_b, 255.0)));
    nir_def *ug = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, out_g, 255.0)));
    nir_def *ur = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, out_r, 255.0)));
    nir_def *ua = nir_imm_int(&b, 255);
    nir_def *packed = nir_ior(&b,
                              nir_ior(&b, ub, nir_ishl_imm(&b, ug, 8)),
                              nir_ior(&b, nir_ishl_imm(&b, ur, 16), nir_ishl_imm(&b, ua, 24)));

    // Bindless slot 2: destination BGRA8Unorm SSBO (FMT6_16_UINT).
    nir_def *dst_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 2), bi);
    nir_def *byte_off = nir_iadd(&b, nir_imul(&b, gy, dst_stride), nir_ishl_imm(&b, gx, 2));
    struct _nir_store_ssbo_indices ssbo_idx{};
    ssbo_idx.write_mask = 0x1u;
    ssbo_idx.align_mul = 4u;
    ssbo_idx.align_offset = 0u;
    _nir_build_store_ssbo(&b, packed, dst_h, byte_off, ssbo_idx);

    nir_pop_if(&b, nif);

    nir_shader *nir = b.shader;
    struct ir3_shader_nir_options ir3_nir_opts{};
    ir3_finalize_nir(compiler, &ir3_nir_opts, nir);

    struct ir3_shader_options sh_opts{};
    sh_opts.api_wavesize = IR3_SINGLE_ONLY;
    sh_opts.real_wavesize = IR3_SINGLE_ONLY;
    struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &sh_opts);
    if (!shader) {
        ralloc_free(nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_from_nir failed for nm_ycbcr_csc";
        return res;
    }

    struct ir3_shader_key key{};
    struct ir3_shader_variant *variant =
        ir3_shader_get_variant(shader, &key, false, false, nullptr, nullptr);
    if (!variant || !variant->bin || variant->info.size == 0 || variant->info.sizedwords == 0) {
        ir3_shader_destroy(shader);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_get_variant failed for nm_ycbcr_csc";
        return res;
    }

    res.ir3_bytes.resize(variant->info.size);
    std::memcpy(res.ir3_bytes.data(), variant->bin, variant->info.size);

    NmAirReflection &refl = res.reflection;
    std::memset(&refl, 0, sizeof(refl));
    refl.chip_id = chip_id;
    refl.stage = NM_AIR_STAGE_COMPUTE;
    refl.sizedwords = variant->info.sizedwords;
    refl.binary_bytes = variant->info.size;
    refl.constlen_vec4s = variant->constlen;
    refl.instrlen_blocks = variant->instrlen;
    refl.max_full_reg = variant->info.max_reg;
    refl.max_half_reg = variant->info.max_half_reg;
    refl.full_reg_footprint = (variant->info.max_reg >= 0) ? static_cast<uint32_t>(variant->info.max_reg + 1) : 0u;
    refl.half_reg_footprint = (variant->info.max_half_reg >= 0) ? static_cast<uint32_t>(variant->info.max_half_reg + 1) : 0u;
    refl.branchstack = ir3_shader_branchstack_hw(variant);
    refl.shared_size_bytes = variant->shared_size;
    refl.pvtmem_size_bytes = variant->pvtmem_size;
    refl.subgroup_size = variant->info.subgroup_size;
    refl.max_waves = variant->info.max_waves;
    refl.local_size[0] = 8u;
    refl.local_size[1] = 8u;
    refl.local_size[2] = 1u;
    refl.num_uavs = variant->num_uavs;
    refl.num_samp = (variant->num_samp > 0) ? static_cast<uint32_t>(variant->num_samp) : 0u;
    refl.flags = NM_AIR_REFL_USES_BINDLESS;
    if (variant->info.max_half_reg >= 0) refl.flags |= NM_AIR_REFL_USES_FP16;
    if (variant->info.double_threadsize) refl.flags |= NM_AIR_REFL_DOUBLE_THREADSIZE;
    if (variant->early_preamble) refl.flags |= NM_AIR_REFL_EARLY_PREAMBLE;
    if (variant->mergedregs) refl.flags |= NM_AIR_REFL_MERGED_REGS;
    if (variant->pvtmem_per_wave) refl.flags |= NM_AIR_REFL_PVTMEM_PER_WAVE;
    sha256_bytes(res.ir3_bytes.data(), res.ir3_bytes.size(), refl.binary_sha256);

    constexpr uint32_t kInvalidReg = NM_AIR_INVALID_REGID;
    constexpr uint32_t kInvalidLoc = 0xFFu;
    refl.consts_ubo_idx = -1;
    refl.constant_data_offset = variant->info.constant_data_offset;
    refl.constant_data_size = variant->constant_data_size;
    refl.cs_local_id_regid = ir3_find_sysval_regid(variant, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
    refl.cs_wgid_constid = ir3_find_sysval_regid(variant, SYSTEM_VALUE_WORKGROUP_ID);
    refl.cs_wgsize_constid = kInvalidReg;
    refl.cs_num_workgroups_constid = kInvalidReg;
    refl.vs_vertex_id_regid = kInvalidReg;
    refl.vs_instance_id_regid = kInvalidReg;
    refl.vs_pos_regid = kInvalidReg;
    refl.vs_psize_regid = kInvalidReg;
    refl.vs_layer_regid = kInvalidReg;
    refl.vs_viewport_regid = kInvalidReg;
    refl.vs_clip_dist0_regid = kInvalidReg;
    refl.vs_clip_dist1_regid = kInvalidReg;
    refl.fs_face_regid = kInvalidReg;
    refl.fs_sample_id_regid = kInvalidReg;
    refl.fs_sample_mask_in_regid = kInvalidReg;
    refl.fs_coord_xy_regid = kInvalidReg;
    refl.fs_coord_zw_regid = kInvalidReg;
    for (int i = 0; i < 7; ++i) refl.fs_ij_regid[i] = kInvalidReg;
    refl.fs_depth_regid = kInvalidReg;
    refl.fs_smask_out_regid = kInvalidReg;
    refl.fs_stencilref_regid = kInvalidReg;
    for (int i = 0; i < 8; ++i) refl.fs_mrt_regid[i] = kInvalidReg;
    refl.fs_primid_loc = kInvalidLoc;
    refl.fs_viewid_loc = kInvalidLoc;

    const struct ir3_const_state *cs = ir3_const_state(variant);
    if (cs) {
        refl.consts_ubo_idx = cs->consts_ubo.idx;
        if (cs->num_driver_params > 0) {
            const uint32_t dp_base = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4 * 4u;
            refl.cs_wgsize_constid = dp_base + IR3_DP_CS(local_group_size_x);
            refl.cs_num_workgroups_constid = dp_base + IR3_DP_CS(num_work_groups_x);
        }
        refl.imm_const_offset_vec4 = cs->allocs.max_const_offset_vec4;
        if (variant->imm_state.values && variant->imm_state.count > 0 &&
            !compiler->info->props.load_shader_consts_via_preamble) {
            const uint32_t base = cs->allocs.max_const_offset_vec4;
            const int32_t raw_vec4s = static_cast<int32_t>((variant->imm_state.count + 3u) / 4u);
            const int32_t clamped_vec4s = std::max<int32_t>(
                std::min<int32_t>(raw_vec4s + static_cast<int32_t>(base), static_cast<int32_t>(variant->constlen)) -
                    static_cast<int32_t>(base),
                0);
            const uint32_t imm_dwords = static_cast<uint32_t>(clamped_vec4s) * 4u;
            if (imm_dwords > 0) {
                res.imm_words.assign(imm_dwords, 0u);
                const uint32_t copy_n = std::min<uint32_t>(imm_dwords, variant->imm_state.count);
                std::memcpy(res.imm_words.data(), variant->imm_state.values, copy_n * sizeof(uint32_t));
            }
        }
    }

    ir3_shader_destroy(shader);
    res.status = NM_AIR_OK;
    return res;
#endif
}

LoweringResult compile_ycbcr_split_csc_cs(void *mesa_ir3_compiler,
                                          uint32_t chip_id,
                                          uint32_t eotf_mode) {
    LoweringResult res;
#ifndef NM_AIR_HAS_MESA
    (void)mesa_ir3_compiler;
    (void)chip_id;
    (void)eotf_mode;
    res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    res.error_detail = "Mesa NIR/IR3 backend not linked";
    return res;
#else
    if (!mesa_ir3_compiler) {
        res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
        res.error_detail = "Mesa ir3_compiler handle is null";
        return res;
    }
    if (eotf_mode > 3u) {
        res.status = NM_AIR_ERR_INVALID_ARGUMENT;
        res.error_detail = "invalid YCbCr split EOTF selector";
        return res;
    }

    struct ir3_compiler *compiler = static_cast<struct ir3_compiler *>(mesa_ir3_compiler);
    nir_builder b = nir_builder_init_simple_shader(
        MESA_SHADER_COMPUTE, ir3_get_compiler_options(compiler), "nm_ycbcr_split_csc");
    b.shader->info.internal = true;
    b.shader->info.workgroup_size[0] = 16u;
    b.shader->info.workgroup_size[1] = 8u;
    b.shader->info.workgroup_size[2] = 1u;
    b.shader->info.workgroup_size_variable = false;
    b.shader->info.num_textures = 2u;
    b.shader->info.num_images = 1u;
    b.shader->info.num_ubos = 1u;
    BITSET_SET(b.shader->info.textures_used, 0);
    BITSET_SET(b.shader->info.textures_used, 1);

    nir_def *wg_id = nir_load_workgroup_id(&b);
    nir_def *lid = nir_load_local_invocation_id(&b);
    nir_def *gid = nir_iadd(&b, nir_imul(&b, wg_id, nir_imm_ivec3(&b, 16, 8, 1)), lid);
    nir_def *gx = nir_channel(&b, gid, 0);
    nir_def *gy = nir_channel(&b, gid, 1);

    // Bindless slot 4: 80-byte UBO { float4 rowR, rowG, rowB, invSize; uint4 dims{w, h, 0, 0} }.
    struct _nir_bindless_resource_ir3_indices bi{};
    bi.desc_set = 0u;
    nir_def *ubo_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 4), bi);
    struct _nir_load_ubo_indices ubo_idx{};
    ubo_idx.align_mul = 16u;
    ubo_idx.align_offset = 0u;
    ubo_idx.range_base = 0u;
    ubo_idx.range = 80u;
    nir_def *rowR = _nir_build_load_ubo(&b, 4, 32, ubo_h, nir_imm_int(&b, 0), ubo_idx);
    nir_def *rowG = _nir_build_load_ubo(&b, 4, 32, ubo_h, nir_imm_int(&b, 16), ubo_idx);
    nir_def *rowB = _nir_build_load_ubo(&b, 4, 32, ubo_h, nir_imm_int(&b, 32), ubo_idx);
    nir_def *invS = _nir_build_load_ubo(&b, 4, 32, ubo_h, nir_imm_int(&b, 48), ubo_idx);
    nir_def *dims = _nir_build_load_ubo(&b, 4, 32, ubo_h, nir_imm_int(&b, 64), ubo_idx);
    nir_def *width = nir_channel(&b, dims, 0);
    nir_def *height = nir_channel(&b, dims, 1);

    nir_def *in_bounds = nir_iand(&b, nir_ult(&b, gx, width), nir_ult(&b, gy, height));
    nir_if *nif = nir_push_if(&b, in_bounds);

    nir_def *u = nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, gx), 0.5), nir_channel(&b, invS, 0));
    nir_def *v = nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, gy), 0.5), nir_channel(&b, invS, 1));
    nir_def *uv = nir_vec2(&b, u, v);

    // Slot 0: Y plane (FMT6_TP10_Y_UBWC / FMT6_NV12_Y_UBWC), Slot 1: UV plane, Slot 2: linear sampler.
    nir_def *y_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 0), bi);
    nir_def *uv_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 1), bi);
    nir_def *smp_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 2), bi);

    auto sample2d = [&](nir_def *tex_h) -> nir_def * {
        nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4u);
        tex->op = nir_texop_txl;
        tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
        tex->is_array = false;
        tex->is_shadow = false;
        tex->coord_components = 2;
        tex->dest_type = nir_type_float32;
        tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
        tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
        tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);
        return &tex->def;
    };

    nir_def *y_samp = sample2d(y_h);
    nir_def *uv_samp = sample2d(uv_h);
    nir_def *y_val = nir_channel(&b, y_samp, 0);
    nir_def *cb_val = nir_channel(&b, uv_samp, 0);
    nir_def *cr_val = nir_channel(&b, uv_samp, 1);

    auto eval_row = [&](nir_def *row) -> nir_def * {
        nir_def *acc = nir_channel(&b, row, 3);
        acc = nir_fmad(&b, cr_val, nir_channel(&b, row, 2), acc);
        acc = nir_fmad(&b, cb_val, nir_channel(&b, row, 1), acc);
        acc = nir_fmad(&b, y_val, nir_channel(&b, row, 0), acc);
        return nir_fsat(&b, acc);
    };

    nir_def *zero = nir_imm_float(&b, 0.0f);
    auto safe_pow = [&](nir_def *x, double exp_val) -> nir_def * {
        nir_def *pos = nir_fmax(&b, x, zero);
        nir_def *pw = nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, pos), exp_val));
        return nir_bcsel(&b, nir_flt(&b, zero, pos), pw, zero);
    };
    auto apply_eotf = [&](nir_def *c) -> nir_def * {
        if (eotf_mode == 1u) {
            nir_def *lo = nir_fmul_imm(&b, c, 1.0 / 12.92);
            nir_def *hi = safe_pow(nir_fmul_imm(&b, nir_fadd_imm(&b, c, 0.055), 1.0 / 1.055), 2.4);
            return nir_bcsel(&b, nir_fge(&b, nir_imm_float(&b, 0.04045f), c), lo, hi);
        } else if (eotf_mode == 2u) {
            nir_def *q = safe_pow(c, 1.0 / 78.84375);
            nir_def *num = nir_fmax(&b, nir_fadd_imm(&b, q, -0.8359375), zero);
            nir_def *den = nir_fmax(
                &b, nir_fmad(&b, q, nir_imm_float(&b, -18.6875f), nir_imm_float(&b, 18.8515625f)),
                nir_imm_float(&b, 1e-6f));
            return safe_pow(nir_fmul(&b, num, nir_frcp(&b, den)), 1.0 / 0.1593017578125);
        } else if (eotf_mode == 3u) {
            nir_def *lo = nir_fmul_imm(&b, nir_fmul(&b, c, c), 1.0 / 3.0);
            nir_def *arg = nir_fmul_imm(&b, nir_fadd_imm(&b, c, -0.55991073),
                                        (1.0 / 0.17883277) * 1.4426950408889634);
            nir_def *hi = nir_fmul_imm(&b, nir_fadd_imm(&b, nir_fexp2(&b, arg), 0.28466892), 1.0 / 12.0);
            return nir_bcsel(&b, nir_fge(&b, nir_imm_float(&b, 0.5f), c), lo, hi);
        }
        return c;
    };

    nir_def *out_r = apply_eotf(eval_row(rowR));
    nir_def *out_g = apply_eotf(eval_row(rowG));
    nir_def *out_b = apply_eotf(eval_row(rowB));

    // Slot 3: destination RGBA16Float / RGBA8Unorm image (LINEAR or UBWC_4).
    nir_def *dst_h = _nir_build_bindless_resource_ir3(&b, 32, nir_imm_int(&b, 3), bi);
    nir_def *coord = nir_vec4(&b, gx, gy, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
    nir_def *rgba = nir_vec4(&b, out_r, out_g, out_b, nir_imm_float(&b, 1.0f));
    struct _nir_bindless_image_store_indices write{};
    write.image_dim = GLSL_SAMPLER_DIM_2D;
    write.image_array = false;
    write.format = PIPE_FORMAT_NONE;
    write.src_type = nir_type_float32;
    _nir_build_bindless_image_store(&b, dst_h, coord, nir_imm_int(&b, 0), rgba, nir_imm_int(&b, 0), write);

    nir_pop_if(&b, nif);

    nir_shader *nir = b.shader;
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    struct ir3_shader_nir_options ir3_nir_opts{};
    ir3_finalize_nir(compiler, &ir3_nir_opts, nir);

    struct ir3_shader_options sh_opts{};
    sh_opts.api_wavesize = IR3_DOUBLE_ONLY;
    sh_opts.real_wavesize = IR3_DOUBLE_ONLY;
    struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &sh_opts);
    if (!shader) {
        ralloc_free(nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_from_nir failed for nm_ycbcr_split_csc";
        return res;
    }

    struct ir3_shader_key key{};
    struct ir3_shader_variant *variant =
        ir3_shader_get_variant(shader, &key, false, false, nullptr, nullptr);
    if (!variant || !variant->bin || variant->info.size == 0 || variant->info.sizedwords == 0) {
        ir3_shader_destroy(shader);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_get_variant failed for nm_ycbcr_split_csc";
        return res;
    }

    res.ir3_bytes.resize(variant->info.size);
    std::memcpy(res.ir3_bytes.data(), variant->bin, variant->info.size);

    NmAirReflection &refl = res.reflection;
    std::memset(&refl, 0, sizeof(refl));
    refl.chip_id = chip_id;
    refl.stage = NM_AIR_STAGE_COMPUTE;
    refl.sizedwords = variant->info.sizedwords;
    refl.binary_bytes = variant->info.size;
    refl.constlen_vec4s = variant->constlen;
    refl.instrlen_blocks = variant->instrlen;
    refl.max_full_reg = variant->info.max_reg;
    refl.max_half_reg = variant->info.max_half_reg;
    refl.full_reg_footprint = (variant->info.max_reg >= 0) ? static_cast<uint32_t>(variant->info.max_reg + 1) : 0u;
    refl.half_reg_footprint = (variant->info.max_half_reg >= 0) ? static_cast<uint32_t>(variant->info.max_half_reg + 1) : 0u;
    refl.branchstack = ir3_shader_branchstack_hw(variant);
    refl.shared_size_bytes = variant->shared_size;
    refl.pvtmem_size_bytes = variant->pvtmem_size;
    refl.subgroup_size = variant->info.subgroup_size;
    refl.max_waves = variant->info.max_waves;
    refl.local_size[0] = 16u;
    refl.local_size[1] = 8u;
    refl.local_size[2] = 1u;
    refl.num_uavs = variant->num_uavs;
    refl.num_samp = (variant->num_samp > 0) ? static_cast<uint32_t>(variant->num_samp) : 0u;
    refl.flags = NM_AIR_REFL_USES_BINDLESS;
    if (variant->info.max_half_reg >= 0) refl.flags |= NM_AIR_REFL_USES_FP16;
    if (variant->info.double_threadsize) refl.flags |= NM_AIR_REFL_DOUBLE_THREADSIZE;
    if (variant->early_preamble) refl.flags |= NM_AIR_REFL_EARLY_PREAMBLE;
    if (variant->mergedregs) refl.flags |= NM_AIR_REFL_MERGED_REGS;
    if (variant->pvtmem_per_wave) refl.flags |= NM_AIR_REFL_PVTMEM_PER_WAVE;
    sha256_bytes(res.ir3_bytes.data(), res.ir3_bytes.size(), refl.binary_sha256);

    constexpr uint32_t kInvalidReg = NM_AIR_INVALID_REGID;
    constexpr uint32_t kInvalidLoc = 0xFFu;
    refl.consts_ubo_idx = -1;
    refl.constant_data_offset = variant->info.constant_data_offset;
    refl.constant_data_size = variant->constant_data_size;
    refl.cs_local_id_regid = ir3_find_sysval_regid(variant, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
    refl.cs_wgid_constid = ir3_find_sysval_regid(variant, SYSTEM_VALUE_WORKGROUP_ID);
    refl.cs_wgsize_constid = kInvalidReg;
    refl.cs_num_workgroups_constid = kInvalidReg;
    refl.vs_vertex_id_regid = kInvalidReg;
    refl.vs_instance_id_regid = kInvalidReg;
    refl.vs_pos_regid = kInvalidReg;
    refl.vs_psize_regid = kInvalidReg;
    refl.vs_layer_regid = kInvalidReg;
    refl.vs_viewport_regid = kInvalidReg;
    refl.vs_clip_dist0_regid = kInvalidReg;
    refl.vs_clip_dist1_regid = kInvalidReg;
    refl.fs_face_regid = kInvalidReg;
    refl.fs_sample_id_regid = kInvalidReg;
    refl.fs_sample_mask_in_regid = kInvalidReg;
    refl.fs_coord_xy_regid = kInvalidReg;
    refl.fs_coord_zw_regid = kInvalidReg;
    for (int i = 0; i < 7; ++i) refl.fs_ij_regid[i] = kInvalidReg;
    refl.fs_depth_regid = kInvalidReg;
    refl.fs_smask_out_regid = kInvalidReg;
    refl.fs_stencilref_regid = kInvalidReg;
    for (int i = 0; i < 8; ++i) refl.fs_mrt_regid[i] = kInvalidReg;
    refl.fs_primid_loc = kInvalidLoc;
    refl.fs_viewid_loc = kInvalidLoc;

    const struct ir3_const_state *cs = ir3_const_state(variant);
    if (cs) {
        refl.consts_ubo_idx = cs->consts_ubo.idx;
        if (cs->num_driver_params > 0) {
            const uint32_t dp_base = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4 * 4u;
            refl.cs_wgsize_constid = dp_base + IR3_DP_CS(local_group_size_x);
            refl.cs_num_workgroups_constid = dp_base + IR3_DP_CS(num_work_groups_x);
        }
        refl.imm_const_offset_vec4 = cs->allocs.max_const_offset_vec4;
        if (variant->imm_state.values && variant->imm_state.count > 0 &&
            !compiler->info->props.load_shader_consts_via_preamble) {
            const uint32_t base = cs->allocs.max_const_offset_vec4;
            const int32_t raw_vec4s = static_cast<int32_t>((variant->imm_state.count + 3u) / 4u);
            const int32_t clamped_vec4s = std::max<int32_t>(
                std::min<int32_t>(raw_vec4s + static_cast<int32_t>(base), static_cast<int32_t>(variant->constlen)) -
                    static_cast<int32_t>(base),
                0);
            const uint32_t imm_dwords = static_cast<uint32_t>(clamped_vec4s) * 4u;
            if (imm_dwords > 0) {
                res.imm_words.assign(imm_dwords, 0u);
                const uint32_t copy_n = std::min<uint32_t>(imm_dwords, variant->imm_state.count);
                std::memcpy(res.imm_words.data(), variant->imm_state.values, copy_n * sizeof(uint32_t));
            }
        }
    }

    ir3_shader_destroy(shader);
    res.status = NM_AIR_OK;
    return res;
#endif
}

} // namespace nm::air
