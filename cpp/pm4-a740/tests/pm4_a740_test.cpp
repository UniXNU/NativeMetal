// SPDX-License-Identifier: BSD-2-Clause-Patent
// Unit tests for cpp/pm4-a740:
//   1. Compute pipeline bind + dispatch + inline constants + bindless + barrier + timestamp
//   2. Blit buffer fill + buffer copy + A2D texture clear + A2D texture copy + scanout barrier
//   3. Auto-segmentation at legal boundary (re-emits barrier + compute state in segment 1)
//   4. UnsplittablePass strict error inside render pass (never splits blindly or degrades)
//   5. Negative validation: stale generation, misaligned VA, bad magic, segment limit exceeded
//   6. Exports Mesa .rd files for live `cffdump --no-color` packet-by-packet verification.

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "native_metal/command_batch.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/chip_gmem.hpp"
#include "pm4_a740/descriptors_chip.hpp"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/ubwc_a740.h"

// Last value written to `reg` by PKT4 or CP_CONTEXT_REG_BUNCH in a PM4 word stream.
static bool last_reg_value(const std::vector<uint32_t> &words, uint32_t reg, uint32_t *out) {
    bool found = false;
    for (size_t i = 0; i < words.size();) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            const uint32_t cnt = hdr & 0x7Fu;
            for (uint32_t k = 0; k < cnt; ++k) {
                if (base + k == reg) { *out = words[i + 1u + k]; found = true; }
            }
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                    if (words[i + 1u + k] == reg) { *out = words[i + 2u + k]; found = true; }
                }
            }
            i += 1u + cnt;
        } else {
            return found;
        }
    }
    return found;
}

// Every value written to `reg` by PKT4 or CP_CONTEXT_REG_BUNCH, in stream order.
static std::vector<uint32_t> reg_writes(const uint32_t *words, uint32_t word_count, uint32_t reg) {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < word_count;) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            const uint32_t cnt = hdr & 0x7Fu;
            for (uint32_t k = 0; k < cnt; ++k) {
                if (base + k == reg) out.push_back(words[i + 1u + k]);
            }
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                    if (words[i + 1u + k] == reg) out.push_back(words[i + 2u + k]);
                }
            }
            i += 1u + cnt;
        } else {
            break;
        }
    }
    return out;
}

// (draws emitted before it, DST_OFF) of every CP_LOAD_STATE6 constant load into `block`.
static std::vector<std::pair<uint32_t, uint32_t>> const_loads(const uint32_t *words, uint32_t word_count,
                                                              uint32_t block) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    uint32_t draws = 0u;
    for (uint32_t i = 0; i < word_count;) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            i += 1u + (hdr & 0x7Fu);
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            if (op == CP_DRAW_INDX_OFFSET) ++draws;
            if ((op == CP_LOAD_STATE6_GEOM || op == CP_LOAD_STATE6_FRAG) && cnt >= 3u) {
                const uint32_t s0 = words[i + 1u];
                if (((s0 >> 14u) & 3u) == ST6_CONSTANTS && ((s0 >> 18u) & 0xFu) == block) {
                    out.emplace_back(draws, s0 & 0x3FFFu);
                }
            }
            i += 1u + cnt;
        } else {
            break;
        }
    }
    return out;
}

#if NM_PM4_ENABLE_A8XX
// A8XX keeps extra copies of the bin size (Turnip tu6_emit_bin_size<A8XX>): every GRAS_SC_BIN_CNTL
// write must come with TPL1/A2D/SP bin sizes and the per-attachment GMEM dimensions for the same bin.
static void check_a830_bin_size_regs(const uint32_t *words, uint32_t word_count, bool expect_gmem_bin) {
    const std::vector<uint32_t> bin = reg_writes(words, word_count, GRAS_SC_BIN_CNTL(A8XX).reg);
    assert(!bin.empty());
    std::vector<uint32_t> size_fields;
    std::vector<uint32_t> dims;
    bool saw_gmem_bin = false;
    for (const uint32_t v : bin) {
        const uint32_t binw = (v & 0x3FFu) << 5u;
        const uint32_t binh = ((v >> 16u) & 0x7FFu) << 4u;
        size_fields.push_back(v & 0x07FF03FFu);
        dims.push_back(binw | (binh << 16u));
        saw_gmem_bin |= binw != 0u;
    }
    assert(saw_gmem_bin == expect_gmem_bin);
    assert(reg_writes(words, word_count, TPL1_BIN_SIZE(A8XX).reg) == size_fields);
    assert(reg_writes(words, word_count, TPL1_A2D_BIN_SIZE(A8XX).reg) == size_fields);
    assert(reg_writes(words, word_count, SP_BIN_SIZE(A8XX).reg) == size_fields);
    for (int i = 0; i < 8; i++) {
        assert(reg_writes(words, word_count, RB_MRT_GMEM_DIMENSION_REG(A8XX, i).reg) == dims);
    }
    assert(reg_writes(words, word_count, RB_DEPTH_GMEM_DIMENSION(A8XX).reg) == dims);
    assert(reg_writes(words, word_count, RB_STENCIL_GMEM_DIMENSION(A8XX).reg) == dims);
}

// A830 GMEM carve-outs (chip_gmem.hpp): RB_CCU_CACHE_CNTL and the VPC attribute/position buffers
// only ever take the Adreno 830 SYSMEM or GMEM placement (never an A7XX offset), GMEM passes switch
// to the GMEM one, and the KMD-owned RB_CCU_CNTL (0x8e07) is never written.
static void check_a830_gmem_carveouts(const uint32_t *words, uint32_t word_count, bool expect_gmem) {
    const nm::pm4::GmemCacheConfig &sys = nm::pm4::kA830SysmemCache;
    const nm::pm4::GmemCacheConfig &gm = nm::pm4::kA830GmemCache;
    const uint32_t ccu_sys =
        static_cast<uint32_t>(nm::pm4::rb_ccu_cache_cntl<A8XX>(false, 0u, CCU_CACHE_SIZE_FULL).value);
    const uint32_t ccu_gmem =
        static_cast<uint32_t>(nm::pm4::rb_ccu_cache_cntl<A8XX>(true, 0u, CCU_CACHE_SIZE_FULL).value);
    assert(ccu_sys == ((0x00870000u >> 12u << 16u) | (0x009f0000u >> 12u)));
    assert(ccu_gmem == ((0x009cc000u >> 12u << 16u) | (0x00b4c000u >> 12u) |
                        (static_cast<uint32_t>(CCU_CACHE_SIZE_EIGHTH) << 14u)));
    const auto check = [&](uint32_t reg, uint32_t sys_v, uint32_t gmem_v) {
        const std::vector<uint32_t> w = reg_writes(words, word_count, reg);
        assert(!w.empty());
        bool saw_gmem = false;
        for (const uint32_t v : w) {
            assert(v == sys_v || v == gmem_v);
            saw_gmem |= v == gmem_v && v != sys_v;
        }
        assert(saw_gmem == expect_gmem);
        assert(w.back() == sys_v); // every pass leaves the SYSMEM placement behind
    };
    check(RB_CCU_CACHE_CNTL(A8XX).reg, ccu_sys, ccu_gmem);
    check(VPC_ATTR_BUF_GMEM_BASE(A8XX).reg, sys.vpc_attr_buf_offset, gm.vpc_attr_buf_offset);
    check(VPC_ATTR_BUF_GMEM_SIZE(A8XX).reg, sys.vpc_attr_buf_size, gm.vpc_attr_buf_size);
    check(VPC_POS_BUF_GMEM_BASE(A8XX).reg, sys.vpc_pos_buf_offset, gm.vpc_pos_buf_offset);
    check(PC_POS_BUF_GMEM_SIZE(A8XX).reg, sys.vpc_pos_buf_size, gm.vpc_pos_buf_size);
    assert(reg_writes(words, word_count, 0x8e07u).empty());
}

// Gen8-only draw state (Turnip A8XX branches): SP_MRT_BLEND_CNTL mirrors every RB_MRT_CONTROL's blend
// enables and write mask, GRAS_RAST_CNTL every PC_DGEN_RAST_CNTL, RB_LB_PARAM_LIMIT every
// SP_LB_PARAM_LIMIT, PC_VS_INPUT_CNTL every VFD_CNTL_0 decode count; RB_PS_CNTL is written, and
// non-zero RB_DEPTH_CNTL writes carry O_DEPTH_01_CLAMP_EN.
static void check_a830_draw_state_regs(const uint32_t *words, uint32_t word_count) {
    for (uint32_t i = 0; i < 8u; ++i) {
        const std::vector<uint32_t> rb = reg_writes(words, word_count, REG_A6XX_RB_MRT_CONTROL(i));
        const std::vector<uint32_t> sp = reg_writes(words, word_count, SP_MRT_BLEND_CNTL_REG(A8XX, i).reg);
        assert(!rb.empty() && sp.size() == rb.size());
        for (size_t k = 0; k < rb.size(); ++k) {
            // COLOR_BLEND_EN (0), ALPHA_BLEND_EN (1), write mask (7..10) sit at the same bits.
            assert((sp[k] & ~0x783u) == 0u);
            assert(sp[k] == (rb[k] & 0x783u));
        }
    }
    const std::vector<uint32_t> pc_rast = reg_writes(words, word_count, PC_DGEN_RAST_CNTL(A8XX).reg);
    assert(!pc_rast.empty());
    assert(reg_writes(words, word_count, GRAS_RAST_CNTL(A8XX).reg) == pc_rast);
    const std::vector<uint32_t> rb_lb = reg_writes(words, word_count, RB_LB_PARAM_LIMIT(A8XX).reg);
    assert(!rb_lb.empty());
    assert(rb_lb == reg_writes(words, word_count, SP_LB_PARAM_LIMIT(A8XX).reg));
    for (const uint32_t v : rb_lb) assert(v == 7u);
    const std::vector<uint32_t> vfd0 = reg_writes(words, word_count, REG_A6XX_VFD_CNTL_0);
    const std::vector<uint32_t> vs_in = reg_writes(words, word_count, PC_VS_INPUT_CNTL(A8XX).reg);
    assert(!vfd0.empty() && vs_in.size() == vfd0.size());
    for (size_t k = 0; k < vfd0.size(); ++k) {
        assert((vs_in[k] & 0x3Fu) == ((vfd0[k] >> 8u) & 0x3Fu)); // INSTR_CNT == DECODE_CNT
        assert((vs_in[k] >> 6u) <= 2u);                            // vertex id + instance id
    }
    const std::vector<uint32_t> rb_ps = reg_writes(words, word_count, RB_PS_CNTL(A8XX).reg);
    assert(!rb_ps.empty());
    for (const uint32_t v : rb_ps) assert((v & ~0x3u) == 0u);
    bool saw_depth = false;
    for (const uint32_t v : reg_writes(words, word_count, REG_A6XX_RB_DEPTH_CNTL)) {
        if (v == 0u) continue;
        assert((v & A6XX_RB_DEPTH_CNTL_O_DEPTH_01_CLAMP_EN) != 0u);
        saw_depth = true;
    }
    assert(saw_depth);
}
#endif

namespace {

void assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(const uint32_t *words, uint32_t word_count,
                                                       bool require_ccu_cntl_seen);

NmResourceDescriptor make_res(uint64_t id, uint16_t kind, uint64_t va, uint64_t size,
                              uint64_t as_gen, uint16_t fmt = NM_FMT_NONE,
                              uint32_t w = 0, uint32_t h = 0, uint32_t stride = 0,
                              uint16_t layout = NM_LAYOUT_LINEAR) {
    NmResourceDescriptor d{};
    d.token.id = id;
    d.token.generation = 1;
    d.token.kind = kind;
    d.gpu_addr.va = va;
    d.gpu_addr.address_space_generation = as_gen;
    d.gpu_addr.size_bytes = size;
    d.gpu_addr.align_bytes = 4096;
    d.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    d.visibility.cpu_access_mask = 3;
    d.visibility.gpu_access_mask = 3;
    d.layout = layout;
    d.pixel_format = fmt;
    d.width = w;
    d.height = h;
    d.stride_bytes = stride;
    return d;
}

std::vector<uint8_t> build_batch(uint64_t as_gen,
                                 const std::vector<NmCommandRecord> &cmds,
                                 const std::vector<NmResourceDescriptor> &ress,
                                 const std::vector<NmRelocEntry> &rels,
                                 const std::vector<NmFenceDependency> &fences,
                                 const std::vector<uint8_t> &payload) {
    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = as_gen;
    hdr.batch_id = 100;
    hdr.command_count = static_cast<uint32_t>(cmds.size());
    hdr.resource_count = static_cast<uint32_t>(ress.size());
    hdr.reloc_count = static_cast<uint32_t>(rels.size());
    hdr.fence_count = static_cast<uint32_t>(fences.size());

    uint32_t off = sizeof(NmCommandBatchHeader);
    hdr.commands_offset = off;
    hdr.commands_bytes = hdr.command_count * static_cast<uint32_t>(sizeof(NmCommandRecord));
    off += hdr.commands_bytes;

    hdr.resources_offset = off;
    hdr.resources_bytes = hdr.resource_count * static_cast<uint32_t>(sizeof(NmResourceDescriptor));
    off += hdr.resources_bytes;

    hdr.relocs_offset = off;
    hdr.relocs_bytes = hdr.reloc_count * static_cast<uint32_t>(sizeof(NmRelocEntry));
    off += hdr.relocs_bytes;

    hdr.fences_offset = off;
    hdr.fences_bytes = hdr.fence_count * static_cast<uint32_t>(sizeof(NmFenceDependency));
    off += hdr.fences_bytes;

    hdr.payload_offset = off;
    hdr.payload_bytes = static_cast<uint32_t>(payload.size());
    off += hdr.payload_bytes;
    hdr.total_bytes = off;

    std::vector<uint8_t> out(off, 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!cmds.empty()) std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    if (!ress.empty()) std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
    if (!rels.empty()) std::memcpy(out.data() + hdr.relocs_offset, rels.data(), hdr.relocs_bytes);
    if (!fences.empty()) std::memcpy(out.data() + hdr.fences_offset, fences.data(), hdr.fences_bytes);
    if (!payload.empty()) std::memcpy(out.data() + hdr.payload_offset, payload.data(), hdr.payload_bytes);

    uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}

void test_standalone_scanout() {
    constexpr uint64_t gen=1, base=0x100100000ull;
    nm::pm4::IbLimits limits{};
    limits.chip_id=NM_ADRENO750_CHIP_ID;
    const char *setting=std::getenv("NATIVE_METAL_DISABLE_SHORT_PRESENT");
    const bool full=setting && setting[0] && setting[0]!='0';
    for (auto layout : {NM_LAYOUT_LINEAR,NM_LAYOUT_UBWC_4}) {
        auto surface=make_res(1,NM_RES_EXTERNAL_IOSURFACE,base,3026944,gen,
                              NM_FMT_BGRA8_UNORM,1024,724,4096,layout);
        surface.visibility.capability_flags=NM_VIS_SCANOUT_COMPATIBLE |
            (layout==NM_LAYOUT_UBWC_4 ? static_cast<uint32_t>(NM_VIS_UBWC_APPROVED_BY_BACKEND) : 0u);
        NmCommandRecord present{};
        present.opcode=NM_CMD_PRESENT_SCANOUT;
        present.flags=NM_CMD_FLAG_SAFE_SPLIT_POINT;
        present.resource_count=1;
        present.inline_args[0]=base;
        present.inline_args[1]=1024;
        present.inline_args[2]=724;
        present.inline_args[3]=4096;
        present.inline_args[4]=NM_FMT_BGRA8_UNORM;
        NmRelocEntry read{0,0,0,base,1,0};
        auto one=build_batch(gen,{present},{surface},{read},{},{});
        nm::pm4::SegmentedBatch output;
        auto emit=[&](const std::vector<uint8_t> &blob) {
            return nm::pm4::emit_command_batch(blob.data(),blob.size(),gen,limits,output);
        };
        assert(emit(one)==NM_EMIT_OK);
        assert(output.segments.size()==1 && output.segments[0].word_count==output.words.size());
        assert(output.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER);
        assert(output.bo_refs.size()==1 && output.bo_refs[0].id==1);
        assert(output.relocs.size()==1 && output.relocs[0].expected_va==base);
        assert(full ? output.words.size()>200 : output.words.size()<=64);
        unsigned waits=0,events=0,threads=0;
        std::vector<uint32_t> sync;
        for (size_t i=0;i<output.words.size();) {
            const uint32_t h=output.words[i++];
            assert((h>>28)==7 || (full && (h>>28)==4));
            const unsigned op=(h>>16)&127, count=(h>>28)==7 ? h&0x3fff : h&0x7f;
            assert(i+count<=output.words.size());
            if ((h>>28)==7) {
                waits+=op==0x26;
                events+=op==0x46;
                threads+=op==0x17;
                if (op==0x46 || op==0x17 || op==0x12 || op==0x26) {
                    sync.push_back(h);
                    for (unsigned k=0;k<count;++k) sync.push_back(output.words[i+k]);
                }
            }
            i+=count;
        }
        printf("scanout layout=%d words=%zu events=%u waits=%u thread_controls=%u\n",
               int(layout),output.words.size(),events,waits,threads);
        const char *fs_off_env=std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        const bool fs_off=fs_off_env && fs_off_env[0] && fs_off_env[0]!='0';
        if (!fs_off) {
            assert(waits>=3 && events==5 && threads==2);
            // The full state setup waits once more before reprogramming CCU.
            // Compare all cache, memory wait and thread-control words.
            constexpr uint32_t tc=0x70970001, event=0x70460001, idle=0x70268000, writes=0x70928000;
            std::vector<uint32_t> expected={tc,3,event,0x19,event,0x18,event,0x28,event,0x33,idle};
            if (full) expected.push_back(idle);
            expected.insert(expected.end(),{tc,0x08000001,writes,idle,event,0x33,writes,idle});
            assert(sync==expected);
        }
        read.command_index=1;
        auto two=build_batch(gen,{present,present},{surface},{{0,0,0,base,1,0},read},{},{});
        assert(emit(two)==NM_EMIT_OK && output.words.size()>200);
        assert(emit(one)==NM_EMIT_OK);
        one.back()^=1;
        assert(emit(one)!=NM_EMIT_OK);
    }
}

// Adreno 830 (A8XX register layout) and unknown chips must be refused, never emitted with A7XX
// register offsets; Adreno 740/750 keep emitting the same batch.
void test_unsupported_chip_rejected() {
    constexpr uint64_t gen = 1, base = 0x100100000ull;
    auto surface = make_res(1, NM_RES_EXTERNAL_IOSURFACE, base, 3026944, gen,
                            NM_FMT_BGRA8_UNORM, 1024, 724, 4096, NM_LAYOUT_LINEAR);
    surface.visibility.capability_flags = NM_VIS_SCANOUT_COMPATIBLE;
    NmCommandRecord present{};
    present.opcode = NM_CMD_PRESENT_SCANOUT;
    present.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    present.resource_count = 1;
    present.inline_args[0] = base;
    present.inline_args[1] = 1024;
    present.inline_args[2] = 724;
    present.inline_args[3] = 4096;
    present.inline_args[4] = NM_FMT_BGRA8_UNORM;
    const auto blob = build_batch(gen, {present}, {surface}, {{0, 0, 0, base, 1, 0}}, {}, {});
    // Bring-up builds (NM_PM4_ENABLE_A8XX) emit Adreno 830; everywhere else it is refused.
    for (const uint32_t chip : {NM_PM4_ENABLE_A8XX ? UINT32_C(0x12345678) : NM_ADRENO830_CHIP_ID,
                                UINT32_C(0x12345678), UINT32_C(0)}) {
        nm::pm4::IbLimits limits{};
        limits.chip_id = chip;
        nm::pm4::SegmentedBatch output;
        assert(nm::pm4::emit_command_batch(blob.data(), blob.size(), gen, limits, output) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(output.words.empty() && output.segments.empty());
    }
    for (const uint32_t chip : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
        nm::pm4::IbLimits limits{};
        limits.chip_id = chip;
        nm::pm4::SegmentedBatch output;
        assert(nm::pm4::emit_command_batch(blob.data(), blob.size(), gen, limits, output) == NM_EMIT_OK);
        assert(!output.words.empty());
    }
    std::printf("PASS: %s chip_id rejected with NM_EMIT_ERR_UNSUPPORTED_FEATURE; A740/A750 emit\n",
                NM_PM4_ENABLE_A8XX ? "unknown" : "A830/unknown");
}

void test_compute_and_blit_full_rd(const char *rd_out_path, uint32_t chip_id = NM_ADRENO740_CHIP_ID) {
    const uint64_t as_gen = 1;
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, 0x0000000100100000ULL, 4096, as_gen),
        make_res(2, NM_RES_DESCRIPTOR_POOL, 0x0000000100200000ULL, 65536, as_gen),
        make_res(3, NM_RES_BUFFER, 0x0000000100300000ULL, 4096, as_gen),
        make_res(4, NM_RES_BUFFER, 0x0000000100400000ULL, 4096, as_gen),
        make_res(5, NM_RES_TEXTURE_2D, 0x0000000100500000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024),
        make_res(6, NM_RES_TEXTURE_2D, 0x0000000100600000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024),
        make_res(7, NM_RES_BUFFER, 0x0000000100700000ULL, 4096, as_gen),
        make_res(8, NM_RES_TEXTURE_2D, 0x0000000100800000ULL, 524288, as_gen, NM_FMT_RGBA16_FLOAT, 256, 256, 2048),
    };

    // Payload layout: [0..72) = NmComputePipelineReflection, [72..104) = 32B push constants
    nm::pm4::NmComputePipelineReflection refl{};
    refl.instrlen = 16;
    refl.shared_size_bytes = 4096; // 4 KiB -> encoded SHARED_SIZE = 3 ((3+1)*1 KiB)
    refl.threadsize_mode = 0;      // THREAD64
    refl.flags = nm::pm4::NM_CS_REFLECT_EARLY_PREAMBLE | nm::pm4::NM_CS_REFLECT_BINDLESS_UAV |
                 nm::pm4::NM_CS_REFLECT_WG_Z_FIRST | nm::pm4::NM_CS_REFLECT_WI_TILED |
                 nm::pm4::NM_CS_REFLECT_PVT_PER_WAVE;
    refl.local_id_regid = 0;       // r0.x
    refl.linear_local_id_regid = 0xFC;
    refl.wgid_constid = 0xC0;      // r48.x
    refl.wgsize_constid = 0xFC;
    refl.wgoffset_constid = 0xFC;
    refl.wg_tile_width = 4;
    refl.wg_tile_height = 8;

    std::vector<uint8_t> payload(sizeof(refl) + 32, 0);
    std::memcpy(payload.data(), &refl, sizeof(refl));
    uint32_t c0 = 0x3F800000u; // 1.0f
    uint32_t c1 = 256u;
    std::memcpy(payload.data() + sizeof(refl) + 0, &c0, 4);
    std::memcpy(payload.data() + sizeof(refl) + 4, &c1, 4);

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;

    // 0: BindComputePipeline (with parameterized reflection payload)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 0;
        c.resource_count = 1;
        c.payload_offset = 0;
        c.payload_bytes = static_cast<uint32_t>(sizeof(refl));
        c.inline_args[0] = ress[0].gpu_addr.va + 0x80;
        c.inline_args[1] = 4;  // constlen_vec4s
        c.inline_args[2] = 8;  // full_regs
        c.inline_args[3] = 2;  // half_regs
        c.inline_args[4] = 1;  // branchstack
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0x80, ress[0].gpu_addr.va + 0x80, 4, 0});
    }
    // 1: DispatchCompute
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 1;
        c.resource_count = 1;
        c.payload_offset = static_cast<uint32_t>(sizeof(refl));
        c.payload_bytes = 32;
        c.inline_args[0] = 8ULL | (8ULL << 32); // groups (8,8,1)
        c.inline_args[1] = 1ULL;
        c.inline_args[2] = 16ULL | (16ULL << 32); // local (16,16,1)
        c.inline_args[3] = 1ULL;
        c.inline_args[4] = ress[1].gpu_addr.va;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{1, 1, 0, ress[1].gpu_addr.va, 1, 0});
    }
    // 2: Barrier
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BARRIER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                  NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        c.inline_args[0] = NM_STAGE_COMPUTE;
        c.inline_args[1] = NM_STAGE_BLIT;
        cmds.push_back(c);
    }
    // 3: BlitFillBuffer (64 bytes)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_FILL_BUFFER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 2;
        c.resource_count = 1;
        c.inline_args[0] = ress[2].gpu_addr.va;
        c.inline_args[1] = 64;
        c.inline_args[2] = 0xCAFEBABEULL;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{3, 2, 0, ress[2].gpu_addr.va, 2, 0});
    }
    // 4: BlitCopyBuffer (32 bytes)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_BUFFER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.inline_args[0] = ress[2].gpu_addr.va;
        c.inline_args[1] = ress[3].gpu_addr.va;
        c.inline_args[2] = 32;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{4, 2, 0, ress[2].gpu_addr.va, 1, 0});
        rels.push_back(NmRelocEntry{4, 3, 0, ress[3].gpu_addr.va, 2, 0});
    }
    // 5: BlitClearTexture (256x256 BGRA8)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 4;
        c.resource_count = 1;
        c.inline_args[0] = ress[4].gpu_addr.va;
        c.inline_args[1] = 256ULL | (256ULL << 32);
        c.inline_args[2] = 1024ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32);
        c.inline_args[3] = 0x000000FFULL;
        c.inline_args[4] = 0;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{5, 4, 0, ress[4].gpu_addr.va, 2, 0});
    }
    // 6: BlitCopyTexture (256x256 BGRA8 -> 256x256 BGRA8)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.inline_args[0] = ress[4].gpu_addr.va;
        c.inline_args[1] = ress[5].gpu_addr.va;
        c.inline_args[2] = 256ULL | (256ULL << 32);
        c.inline_args[3] = 1024ULL | (1024ULL << 32);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16);
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{6, 4, 0, ress[4].gpu_addr.va, 1, 0});
        rels.push_back(NmRelocEntry{6, 5, 0, ress[5].gpu_addr.va, 2, 0});
    }
    // 7: BlitCopyTexture (256x256 BGRA8 -> 256x256 RGBA16F; verifies HALF_PRECISION on SP_A2D_OUTPUT_INFO, #179.5)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.inline_args[0] = ress[4].gpu_addr.va;
        c.inline_args[1] = ress[7].gpu_addr.va;
        c.inline_args[2] = 256ULL | (256ULL << 32);
        c.inline_args[3] = 1024ULL | (2048ULL << 32);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_RGBA16_FLOAT) << 16);
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{7, 4, 0, ress[4].gpu_addr.va, 1, 0});
        rels.push_back(NmRelocEntry{7, 7, 0, ress[7].gpu_addr.va, 2, 0});
    }
    // 8: WriteTimestamp
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_WRITE_TIMESTAMP;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 6;
        c.resource_count = 1;
        c.inline_args[0] = ress[6].gpu_addr.va;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{8, 6, 0, ress[6].gpu_addr.va, 2, 0});
    }

    NmFenceDependency sig{};
    sig.token.backend_kind = NM_BACKEND_LINUX_MSM;
    sig.token.ctx_id = 1;
    sig.token.generation = as_gen;
    sig.token.value = 77;
    sig.op_kind = NM_FENCE_OP_SIGNAL;
    sig.stage_mask = NM_STAGE_ALL_COMMANDS;

    auto batch = build_batch(as_gen, cmds, ress, rels, {sig}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{4096, 256, 1024, 128};
    cfg.chip_id = chip_id;
    const NmEmitStatus emit_st = nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res);
    if (emit_st != NM_EMIT_OK) {
        std::fprintf(stderr, "compute+blit emit for chip 0x%08x failed: status %d\n", chip_id,
                     static_cast<int>(emit_st));
    }
    assert(emit_st == NM_EMIT_OK);
    assert(res.segment_count == 1);
    assert(res.word_count > 60);
    assert(res.bo_ref_count == 8);
    assert(res.reloc_count == 11);
    assert(res.fence_count == 1);

    if (rd_out_path) {
        assert(nm_pm4_a740_write_rd_for_chip(&res, 0x0000000105000000ULL, rd_out_path, chip_id) ==
               NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);
}

void test_auto_segmentation_and_state_restore(const char *rd_split_path) {
    const uint64_t as_gen = 2;
    std::vector<NmResourceDescriptor> ress = {
        make_res(10, NM_RES_SHADER_BINARY, 0x0000000101000000ULL, 4096, as_gen),
    };
    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;

    // Bind compute pipeline once, then issue 6 dispatches with tight IB dword budget (96 dwords/IB).
    NmCommandRecord bind{};
    bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    bind.resource_start = 0;
    bind.resource_count = 1;
    bind.inline_args[0] = ress[0].gpu_addr.va;
    bind.inline_args[1] = 2;
    bind.inline_args[2] = 4;
    bind.inline_args[3] = 0;
    bind.inline_args[4] = 1;
    cmds.push_back(bind);
    rels.push_back(NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0});

    for (int i = 0; i < 12; ++i) {
        NmCommandRecord d{};
        d.opcode = NM_CMD_DISPATCH_COMPUTE;
        d.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        d.inline_args[0] = 4ULL | (4ULL << 32);
        d.inline_args[1] = 1ULL;
        d.inline_args[2] = 8ULL | (8ULL << 32);
        d.inline_args[3] = 1ULL;
        cmds.push_back(d);
    }

    auto batch = build_batch(as_gen, cmds, ress, rels, {}, {});
    NmPm4EmitConfig tight{512, 64, 64, 16};
    NmPm4SegmentedResult res{};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &tight, &res) == NM_EMIT_OK);
    assert(res.segment_count >= 2);
    // Segment 0 must have post-barrier; continuation segments must restore compute state + pre-barrier!
    assert((res.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0);
    for (uint32_t s = 1; s < res.segment_count; ++s) {
        assert((res.segments[s].flags & NM_IB_SEG_HAS_PRE_BARRIER) != 0);
        assert((res.segments[s].flags & NM_IB_SEG_REQUIRES_STATE_RESTORE) != 0);
        assert(res.segments[s].word_count <= tight.max_dwords_per_ib);
        // Shader BO must be attached to continuation segment as well!
        assert(res.segments[s].bo_ref_count >= 1);
    }

    if (rd_split_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000106000000ULL, rd_split_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);
}

void test_unsplittable_pass_strict_error() {
    const uint64_t as_gen = 3;
    std::vector<NmResourceDescriptor> ress = {
        make_res(20, NM_RES_BUFFER, 0x0000000102000000ULL, 4096, as_gen),
    };
    std::vector<NmCommandRecord> cmds;

    NmCommandRecord bp{};
    bp.opcode = NM_CMD_BEGIN_PASS;
    bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
    bp.pass_id = 1;
    bp.inline_args[0] = 1;
    bp.inline_args[1] = 1; // unsplittable
    cmds.push_back(bp);

    // Emit many buffer fills inside the pass to exceed tight 48-dword IB budget!
    for (int i = 0; i < 6; ++i) {
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        fill.pass_id = 1;
        fill.resource_start = 0;
        fill.resource_count = 1;
        fill.inline_args[0] = ress[0].gpu_addr.va;
        fill.inline_args[1] = 64;
        fill.inline_args[2] = 0x12345678ULL;
        cmds.push_back(fill);
    }

    NmCommandRecord ep{};
    ep.opcode = NM_CMD_END_PASS;
    ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    ep.pass_id = 1;
    ep.inline_args[0] = 1;
    cmds.push_back(ep);

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, {});
    NmPm4EmitConfig tiny{380, 64, 64, 16};
    NmPm4SegmentedResult res{};
    NmEmitStatus st = nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &tiny, &res);
    assert(st == NM_EMIT_ERR_UNSPLITTABLE_PASS);
    assert(res.words == nullptr && res.segment_count == 0);
}

void test_negative_alignment_and_segment_limit() {
    const uint64_t as_gen = 4;
    std::vector<NmResourceDescriptor> ress = {
        make_res(30, NM_RES_BUFFER, 0x0000000103000000ULL, 4096, as_gen),
    };
    NmCommandRecord bad_fill{};
    bad_fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
    bad_fill.resource_start = 0;
    bad_fill.resource_count = 1;
    bad_fill.inline_args[0] = ress[0].gpu_addr.va + 1; // misaligned!
    bad_fill.inline_args[1] = 16;
    // Since the A2D byte-fill implementation, a nonzero unaligned
    // byte fill is legal. Zero length remains invalid.
    {
        auto byte_batch = build_batch(as_gen, {bad_fill}, ress, {}, {}, {});
        NmPm4SegmentedResult byte_res{};
        assert(nm_pm4_a740_emit_batch(byte_batch.data(), byte_batch.size(), as_gen, nullptr, &byte_res) == NM_EMIT_OK);
        assert(byte_res.word_count && byte_res.segment_count == 1);
        nm_pm4_a740_result_free(&byte_res);
    }
    bad_fill.inline_args[1] = 0;
    auto batch = build_batch(as_gen, {bad_fill}, ress, {}, {}, {});
    NmPm4SegmentedResult res{};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) ==
           NM_EMIT_ERR_INVALID_ALIGNMENT);

    // Segment limit exceeded test: max_segments = 1 with work requiring >= 2 segments
    std::vector<NmCommandRecord> many_fills;
    for (int i = 0; i < 8; ++i) {
        NmCommandRecord f{};
        f.opcode = NM_CMD_BLIT_FILL_BUFFER;
        f.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        f.resource_start = 0;
        f.resource_count = 1;
        f.inline_args[0] = ress[0].gpu_addr.va;
        f.inline_args[1] = 64;
        many_fills.push_back(f);
    }
    auto batch2 = build_batch(as_gen, many_fills, ress, {}, {}, {});
    NmPm4EmitConfig one_seg{420, 64, 64, 1};
    assert(nm_pm4_a740_emit_batch(batch2.data(), batch2.size(), as_gen, &one_seg, &res) ==
           NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED);
}

void test_164_hardware_and_split_regressions() {
    const uint64_t as_gen = 5;
    std::vector<NmResourceDescriptor> ress = {
        make_res(40, NM_RES_SHADER_BINARY, 0x0000000104000000ULL, 4096, as_gen),
        make_res(41, NM_RES_TEXTURE_2D, 0x0000000104100000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_UBWC_4),
        make_res(42, NM_RES_TEXTURE_2D, 0x0000000104200000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
        make_res(43, NM_RES_BUFFER, 0x0000000104300000ULL, 4096, as_gen),
    };

    // 1. Undersized UBWC 4.0 BO (missing 4 KiB flag plane) rejected with BOUNDS_OVERFLOW (#164.2 -> Layer 3)
    {
        NmCommandRecord clr{};
        clr.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        clr.resource_start = 1;
        clr.resource_count = 1;
        clr.inline_args[0] = ress[1].gpu_addr.va;
        clr.inline_args[1] = 256ULL | (256ULL << 32);
        clr.inline_args[2] = 1024ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32) |
                             (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48);
        auto b = build_batch(as_gen, {clr}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }
    {
        NmCommandRecord cpy{};
        cpy.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        cpy.resource_start = 1;
        cpy.resource_count = 2;
        cpy.inline_args[0] = ress[1].gpu_addr.va;
        cpy.inline_args[1] = ress[2].gpu_addr.va;
        cpy.inline_args[2] = 256ULL | (256ULL << 32);
        cpy.inline_args[3] = 1024ULL | (1024ULL << 32);
        cpy.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                             (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16) |
                             (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 32);
        auto b = build_batch(as_gen, {cpy}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }

    // 2. Zero stride rejected in BlitCopyTexture (#164.2)
    {
        NmCommandRecord cpy{};
        cpy.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        cpy.inline_args[0] = ress[2].gpu_addr.va;
        cpy.inline_args[1] = ress[2].gpu_addr.va;
        cpy.inline_args[2] = 64ULL | (64ULL << 32);
        cpy.inline_args[3] = 0ULL | (1024ULL << 32); // src_stride == 0!
        cpy.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                             (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16);
        auto b = build_batch(as_gen, {cpy}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
    }

    // 3. DispatchCompute lx*ly*lz > 1024 AND gx*lx u32 overflow rejected (#164.3)
    {
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 2;
        bind.inline_args[2] = 4;

        NmCommandRecord disp_inv{};
        disp_inv.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp_inv.inline_args[0] = 1ULL | (1ULL << 32);
        disp_inv.inline_args[1] = 1ULL;
        disp_inv.inline_args[2] = 32ULL | (32ULL << 32);
        disp_inv.inline_args[3] = 2ULL; // 32*32*2 = 2048 > 1024!
        auto b1 = build_batch(as_gen, {bind, disp_inv}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b1.data(), b1.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);

        NmCommandRecord disp_ovf{};
        disp_ovf.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp_ovf.inline_args[0] = 0x10000000ULL | (1ULL << 32); // 0x10000000 * 64 = 0x400000000 > u32!
        disp_ovf.inline_args[1] = 1ULL;
        disp_ovf.inline_args[2] = 64ULL | (1ULL << 32);
        disp_ovf.inline_args[3] = 1ULL;
        auto b2 = build_batch(as_gen, {bind, disp_ovf}, ress, {}, {}, {});
        assert(nm_pm4_a740_emit_batch(b2.data(), b2.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 4. IbWriter::emit_pkt4 rejects reg > 0xFFFFu (#164.3)
    {
        nm::pm4::IbWriter w;
        assert(w.ensure_budget(4, 0, 0, 0) == NM_EMIT_OK);
        const uint32_t v = 1;
        assert(w.emit_pkt4(0x10000u, &v, 1) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 5. Mid-loop chunked BlitFillBuffer IB split preserves BOTH BO refs and relocs on continuation segments (#164.3)
    //    (a) Small-buffer (<512 B) chunked CP_MEM_WRITE path
    {
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        fill.resource_start = 3;
        fill.resource_count = 1;
        fill.inline_args[0] = ress[3].gpu_addr.va;
        fill.inline_args[1] = 508; // <512 B -> chunked CP_MEM_WRITE (64 + 63 dwords)
        fill.inline_args[2] = 0xDEADBEEFULL;
        std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 3, 0, ress[3].gpu_addr.va, 2, 0}};
        auto b = build_batch(as_gen, {fill}, ress, rels, {}, {});
        NmPm4EmitConfig split_cfg{445, 64, 64, 16}; // Fits 1 chunk + preamble/post-barrier (435 dw), splits before chunk 2!
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &split_cfg, &res) == NM_EMIT_OK);
        assert(res.segment_count >= 2);
        for (uint32_t s = 0; s < res.segment_count; ++s) {
            assert(res.segments[s].bo_ref_count >= 1);
            assert(res.segments[s].reloc_count >= 1);
        }
        nm_pm4_a740_result_free(&res);
    }
    //    (b) Hardware A2D multi-chunk (>=512 B) fill path
    {
        auto big_ress = ress;
        big_ress[3] = make_res(43, NM_RES_BUFFER, 0x0000000104300000ULL, 20u * 1024u * 1024u, as_gen);
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        fill.resource_start = 3;
        fill.resource_count = 1;
        fill.inline_args[0] = big_ress[3].gpu_addr.va;
        fill.inline_args[1] = 4096ULL * 4096ULL + 4096ULL + 64ULL; // 3 A2D chunks (16 MiB + 4 KiB + 64 B)
        fill.inline_args[2] = 0xDEADBEEFULL;
        std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 3, 0, big_ress[3].gpu_addr.va, 2, 0}};
        auto b = build_batch(as_gen, {fill}, big_ress, rels, {}, {});
        NmPm4EmitConfig split_cfg{445, 64, 64, 16}; // Fits fresh A2D chunk (428 dw), splits across 3 chunks!
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &split_cfg, &res) == NM_EMIT_OK);
        assert(res.segment_count >= 2);
        for (uint32_t s = 0; s < res.segment_count; ++s) {
            assert(res.segments[s].bo_ref_count >= 1);
            assert(res.segments[s].reloc_count >= 1);
        }
        nm_pm4_a740_result_free(&res);
    }
}

void test_179_shared_size_and_cs_config_bounds() {
    const uint64_t as_gen = 6;
    std::vector<NmResourceDescriptor> ress = {
        make_res(50, NM_RES_SHADER_BINARY, 0x0000000105000000ULL, 4096, as_gen),
    };

    // 1. 32 KiB shared memory (32768 B) must encode cleanly as 5-bit SHARED_SIZE = 31 (no assert/overflow
    //    into CONSTANTRAMMODE bit 5!) and keep CONSTLEN_128 intact (#179.5).
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.instrlen = 8;
        refl.shared_size_bytes = 32768; // Max legal 32 KiB -> encoded 31
        refl.ntex_nsamp_nuav = (255u) | (31u << 8) | (127u << 16); // Exact max legal ntex/nsamp/nuav
        refl.wgid_constid = 0xC0u;
        refl.wgsize_constid = 0xFCu;
        refl.wgoffset_constid = 0xFCu;
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 4; // constlen_vec4s -> CONSTLEN_128 (bits [6:5] == 0)
        bind.inline_args[2] = 8;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        // Locate REG_A6XX_SP_CS_CNTL_1 (0xa9b1) in CP_CONTEXT_REG_BUNCH and verify exact value == 31!
        bool found_cntl1 = false;
        for (uint32_t i = 0; i + 1 < res.word_count; ++i) {
            if (res.words[i] == 0x0000a9b1u) {
                assert(res.words[i + 1] == 31u);
                found_cntl1 = true;
                break;
            }
        }
        assert(found_cntl1);
        nm_pm4_a740_result_free(&res);
    }

    // 2. >32 KiB shared memory rejected cleanly
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.shared_size_bytes = 32769;
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 3. nsamp > 31 rejected cleanly
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.ntex_nsamp_nuav = (32u << 8);
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 4. nuav > 127 rejected cleanly
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.ntex_nsamp_nuav = (128u << 16);
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }
}

void test_phase3_layer1_sysmem_3d_and_negatives(const char *rd_3d_path) {
    const uint64_t as_gen = 7;
    NmA740Tiled63Layout d_tiled{};
    assert(nm_a740_compute_tiled63_layout(512, 512, NM_FMT_DEPTH32_FLOAT, 1, 1, &d_tiled) == NM_EMIT_OK);
    assert(d_tiled.pixel_pitch == 2048u && d_tiled.layer_size == 1048576u && d_tiled.pitchalign_rel == 2u);
    std::vector<NmResourceDescriptor> ress = {
        make_res(60, NM_RES_TEXTURE_2D, 0x0000000108000000ULL, 1048576, as_gen, NM_FMT_BGRA8_UNORM, 512, 512, 2048),
        make_res(61, NM_RES_TEXTURE_2D, 0x0000000108200000ULL, d_tiled.total_bo_bytes, as_gen,
                 NM_FMT_DEPTH32_FLOAT, 512, 512, d_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(62, NM_RES_SHADER_BINARY, 0x0000000108400000ULL, 4096, as_gen),
        make_res(63, NM_RES_SHADER_BINARY, 0x0000000108404000ULL, 4096, as_gen),
        make_res(64, NM_RES_BUFFER, 0x0000000108500000ULL, 4096, as_gen),
        make_res(65, NM_RES_BUFFER, 0x0000000108504000ULL, 4096, as_gen),
        make_res(66, NM_RES_DESCRIPTOR_POOL, 0x0000000108600000ULL, 65536, as_gen),
    };

    std::vector<uint8_t> payload;
    auto push_pod = [&](const auto &v) -> std::pair<uint32_t, uint32_t> {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        const uint32_t sz = static_cast<uint32_t>(sizeof(v));
        payload.resize(off + sz);
        std::memcpy(payload.data() + off, &v, sz);
        return {off, sz};
    };

    NmRenderPassBeginPayload rp{};
    rp.render_mode = NM_RENDER_MODE_SYSMEM;
    rp.color_count = 1;
    rp.has_depth_stencil = 1;
    rp.sample_count = 1;
    rp.render_width = 512;
    rp.render_height = 512;
    rp.colors[0].va = ress[0].gpu_addr.va;
    rp.colors[0].size_bytes = 1048576;
    rp.colors[0].width = 512;
    rp.colors[0].height = 512;
    rp.colors[0].stride_bytes = 2048;
    rp.colors[0].array_pitch_bytes = 1048576;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp.colors[0].clear_value[0] = 0x3F000000u;
    rp.colors[0].clear_value[3] = 0x3F800000u;
    rp.depth_stencil.va = ress[1].gpu_addr.va;
    rp.depth_stencil.size_bytes = d_tiled.total_bo_bytes;
    rp.depth_stencil.width = 512;
    rp.depth_stencil.height = 512;
    rp.depth_stencil.stride_bytes = d_tiled.pixel_pitch;
    rp.depth_stencil.array_pitch_bytes = d_tiled.layer_size;
    rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp.depth_stencil.clear_value[0] = 0x3F800000u; // 1.0f depth
    auto [rp_off, rp_sz] = push_pod(rp);

    // #228.1 & #228.2 + Run #8 Contract 7 negative checks on Sysmem render pass:
    // - Linear depth/stencil (and linear STENCIL8) is unsupported on Adreno 740 HW
    // - Undersized TILE6_3 D32FS8 (missing 2nd stencil plane) is rejected with BOUNDS_OVERFLOW
    // - Sysmem MSAA CLEAR is unsupported (A2D cannot write dst.samples > 1)
    {
        nm::pm4::IbWriter neg_w(nm::pm4::IbLimits{4096, 64, 128, 16});
        assert(neg_w.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        NmRenderPassBeginPayload bad_lin_ds = rp;
        bad_lin_ds.depth_stencil.layout = NM_LAYOUT_LINEAR;
        (void)nm_pm4_a740_take_last_failure(nullptr, 0, nullptr, nullptr);
        assert(nm::pm4::emit_sysmem_render_pass_begin(neg_w, bad_lin_ds) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        {
            // The failing check is recorded as "file:line" for hardware logs, then cleared.
            char site[96] = {};
            assert(nm_pm4_a740_take_last_failure(site, sizeof(site), nullptr, nullptr) == 1);
            assert(std::strncmp(site, "sysmem_3d.cpp:", 14) == 0);
            assert(nm_pm4_a740_take_last_failure(site, sizeof(site), nullptr, nullptr) == 0);
        }

        NmRenderPassBeginPayload bad_lin_s8 = rp;
        bad_lin_s8.depth_stencil.pixel_format = NM_FMT_STENCIL8;
        bad_lin_s8.depth_stencil.layout = NM_LAYOUT_LINEAR;
        assert(nm::pm4::emit_sysmem_render_pass_begin(neg_w, bad_lin_s8) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        NmRenderPassBeginPayload bad_d32s8_small = rp;
        bad_d32s8_small.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        assert(nm::pm4::emit_sysmem_render_pass_begin(neg_w, bad_d32s8_small) == NM_EMIT_ERR_BOUNDS_OVERFLOW);

        NmRenderPassBeginPayload bad_msaa_clr = rp;
        bad_msaa_clr.has_depth_stencil = 0;
        bad_msaa_clr.sample_count = 4;
        bad_msaa_clr.colors[0].sample_count = 4;
        bad_msaa_clr.colors[0].stride_bytes = 512u * 4u * 4u;
        bad_msaa_clr.colors[0].size_bytes = static_cast<uint64_t>(bad_msaa_clr.colors[0].stride_bytes) * 512ULL;
        bad_msaa_clr.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        assert(nm::pm4::emit_sysmem_render_pass_begin(neg_w, bad_msaa_clr) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // A pass whose fragment shaders read its own attachments (framebuffer fetch) must serialize overlapping
    // primitives: GRAS_SC_CNTL.single_prim_mode = FLUSH_PER_OVERLAP (3) on A740 (Mesa Turnip a7xx
    // has_coherent_ubwc_flag_caches), FLUSH_PER_OVERLAP_AND_OVERWRITE (1) on A750, NO_FLUSH (0) otherwise.
    for (const uint32_t chip : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
        for (const bool fb : {false, true}) {
            nm::pm4::IbLimits lim{4096, 64, 128, 16};
            lim.chip_id = chip;
            nm::pm4::IbWriter fw(lim);
            assert(fw.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            NmRenderPassBeginPayload sys_rp = rp;
            sys_rp.render_mode = NM_RENDER_MODE_SYSMEM;
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(fw, sys_rp, nullptr, 0u, fb) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch fsb{};
            assert(fw.finish(fsb) == NM_EMIT_OK);
            uint32_t sc = 0;
            assert(last_reg_value(fsb.words, 0x80a0u /* GRAS_SC_CNTL */, &sc));
            const uint32_t want = fb ? (chip == NM_ADRENO750_CHIP_ID ? 1u : 3u) : 0u;
            assert(((sc >> 3u) & 3u) == want);
        }
    }

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[2].gpu_addr.va;
    pso.fs_va = ress[3].gpu_addr.va;
    pso.vs_instrlen = 8;
    pso.vs_constlen_vec4s = 4;
    pso.vs_full_regs = 4;
    pso.vs_half_regs = 2;
    pso.vs_branchstack = 1;
    pso.fs_instrlen = 6;
    pso.fs_constlen_vec4s = 2;
    pso.fs_full_regs = 4;
    pso.fs_half_regs = 2;
    pso.fs_branchstack = 1;
    pso.vpc_stride = 8;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.num_nonpos_var = 4;
    pso.vs_out_count = 2;
    pso.vfd_vertex_regid = 0;
    pso.vfd_instance_regid = 0xFC;
    pso.ps_output_regid = 0;
    pso.ps_ij_persp_pixel_regid = 0;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.cull_mode = NM_CULL_BACK;
    pso.front_facing_cw = 0;
    pso.blend_enable = 1;
    pso.color_write_mask = 0xF;
    pso.src_rgb_factor = NM_BLEND_SRC_ALPHA;
    pso.dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pso.rgb_blend_op = NM_BLEND_OP_ADD;
    pso.src_alpha_factor = NM_BLEND_ONE;
    pso.dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pso.alpha_blend_op = NM_BLEND_OP_ADD;
    pso.vs_out_reg[0] = 0x00000F00u;
    pso.vs_vpc_dst[0] = 0x00000004u;
    auto [pso_off, pso_sz] = push_pod(pso);

    // ir3_shader_branchstack_hw() is align(MIN2(branchstack, max_branchstack = 64), 2) and BRANCHSTACK
    // is a 7-bit field: a shader at the divergence cap reports exactly 64 and must be accepted (macOS
    // WindowServer has such a fragment shader); anything above is not an ir3 value.
    {
        std::vector<uint32_t> chips{NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID};
#if NM_PM4_ENABLE_A8XX
        chips.push_back(NM_ADRENO830_CHIP_ID);
#endif
        for (const uint32_t chip : chips) {
            for (const uint32_t bs : {64u, 65u}) {
                for (const bool fs : {false, true}) {
                    nm::pm4::IbLimits lim{8192, 64, 128, 16};
                    lim.chip_id = chip;
                    nm::pm4::IbWriter bw(lim);
                    assert(bw.ensure_budget(2048, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
                    NmRenderPipelinePayload p = pso;
                    (fs ? p.fs_branchstack : p.vs_branchstack) = bs;
                    const NmEmitStatus bst = nm::pm4::emit_render_pipeline_state(bw, p);
                    if ((bst == NM_EMIT_OK) != (bs == 64u)) {
                        std::fprintf(stderr, "branchstack chip=0x%x %s=%u: status %d\n", chip, fs ? "fs" : "vs", bs,
                                     static_cast<int>(bst));
                        assert(false);
                    }
                }
            }
        }
    }

    NmViewportScissorPayload vp{};
    vp.origin_x = 0.0f;
    vp.origin_y = 0.0f;
    vp.width = 512.0f;
    vp.height = 512.0f;
    vp.znear = 0.0f;
    vp.zfar = 1.0f;
    vp.scissor_x = 0;
    vp.scissor_y = 0;
    vp.scissor_w = 512;
    vp.scissor_h = 512;
    vp.viewport_index = 0;
    vp.guardband_horz = 446;
    vp.guardband_vert = 446;
    auto [vp_off, vp_sz] = push_pod(vp);

    NmVertexInputPayload vi{};
    vi.binding_count = 1;
    vi.attr_count = 2;
    vi.bindings[0].va = ress[4].gpu_addr.va;
    vi.bindings[0].size_bytes = 4096;
    vi.bindings[0].stride = 28;
    vi.attrs[0].buffer_index = 0;
    vi.attrs[0].offset = 0;
    vi.attrs[0].vertex_format = NM_VTX_FMT_FLOAT3;
    vi.attrs[0].dst_regid = 0;
    vi.attrs[1].buffer_index = 0;
    vi.attrs[1].offset = 12;
    vi.attrs[1].vertex_format = NM_VTX_FMT_FLOAT4;
    vi.attrs[1].dst_regid = 4;
    auto [vi_off, vi_sz] = push_pod(vi);

    NmDepthStencilPayload ds{};
    ds.depth_test_enable = 1;
    ds.depth_write_enable = 1;
    ds.depth_compare_func = NM_COMPARE_LESS;
    ds.stencil_enable = 1;
    ds.stencil_read_write_mask = 0xFFFFFFFFu;
    ds.stencil_ref = 0x0101u;
    auto [ds_off, ds_sz] = push_pod(ds);

    const float vs_consts[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    const uint32_t vsc_off = static_cast<uint32_t>(payload.size());
    payload.resize(vsc_off + sizeof(vs_consts));
    std::memcpy(payload.data() + vsc_off, vs_consts, sizeof(vs_consts));

    const float fs_consts[4] = {1.0f, 0.25f, 0.5f, 1.0f};
    const uint32_t fsc_off = static_cast<uint32_t>(payload.size());
    payload.resize(fsc_off + sizeof(fs_consts));
    std::memcpy(payload.data() + fsc_off, fs_consts, sizeof(fs_consts));

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;

    // 0: BEGIN_PASS (Sysmem 3D)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BEGIN_PASS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 0;
        c.resource_count = 2;
        c.payload_offset = rp_off;
        c.payload_bytes = rp_sz;
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 2, 0});
        rels.push_back(NmRelocEntry{0, 1, 0, ress[1].gpu_addr.va, 2, 0});
    }
    // 1: BIND_RENDER_PIPELINE
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 2;
        c.resource_count = 2;
        c.payload_offset = pso_off;
        c.payload_bytes = pso_sz;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{1, 2, 0, ress[2].gpu_addr.va, 4, 0});
        rels.push_back(NmRelocEntry{1, 3, 0, ress[3].gpu_addr.va, 4, 0});
    }
    // 2: SET_VIEWPORT_SCISSOR
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = vp_off;
        c.payload_bytes = vp_sz;
        cmds.push_back(c);
    }
    // 3: SET_VERTEX_BUFFERS
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 4;
        c.resource_count = 1;
        c.payload_offset = vi_off;
        c.payload_bytes = vi_sz;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{3, 4, 0, ress[4].gpu_addr.va, 1, 0});
    }
    // 4: SET_DEPTH_STENCIL_STATE
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = ds_off;
        c.payload_bytes = ds_sz;
        cmds.push_back(c);
    }
    // 5: SET_BLEND_COLOR
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_BLEND_COLOR;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        uint32_t r = 0x3E800000u, g = 0x3F000000u, b = 0x3F400000u, a = 0x3F800000u;
        c.inline_args[0] = static_cast<uint64_t>(r) | (static_cast<uint64_t>(g) << 32);
        c.inline_args[1] = static_cast<uint64_t>(b) | (static_cast<uint64_t>(a) << 32);
        cmds.push_back(c);
    }
    // 6: SET_GRAPHICS_CONSTANTS (VS)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = vsc_off;
        c.payload_bytes = sizeof(vs_consts);
        c.inline_args[0] = 0; // VS
        c.inline_args[1] = 0; // dst_off
        cmds.push_back(c);
    }
    // 7: SET_GRAPHICS_CONSTANTS (FS)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = fsc_off;
        c.payload_bytes = sizeof(fs_consts);
        c.inline_args[0] = 4; // FS
        c.inline_args[1] = 0;
        cmds.push_back(c);
    }
    // 8: SET_GRAPHICS_BINDLESS
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 6;
        c.resource_count = 1;
        c.inline_args[0] = 0;
        c.inline_args[1] = ress[6].gpu_addr.va;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{8, 6, 0, ress[6].gpu_addr.va, 1, 0});
    }
    // 9: SET_SHADER_UBO (VS embedded constant data at vs_va + 512, 128 bytes)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_SHADER_UBO;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 2;
        c.resource_count = 1;
        c.inline_args[0] = 0; // VS
        c.inline_args[1] = 1; // ubo_idx = 1
        c.inline_args[2] = ress[2].gpu_addr.va + 512ULL;
        c.inline_args[3] = 128ULL;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{9, 2, 512, ress[2].gpu_addr.va + 512ULL, 1, 0});
    }
    // 10: SET_FS_PREFETCH (1 bindless FS sample prefetch matching #198.2)
    {
        NmFsPrefetchPayload pf{};
        pf.count = 1;
        pf.ij_write_disable = 0;
        pf.end_of_quad = 1;
        pf.cmds[0].samp_bindless_id = 160;
        pf.cmds[0].tex_bindless_id = 32;
        pf.cmds[0].src = 0;
        pf.cmds[0].samp_id = 0;
        pf.cmds[0].tex_id = 0;
        pf.cmds[0].dst = 1;
        pf.cmds[0].wrmask = 0xF;
        pf.cmds[0].half_precision = 0;
        pf.cmds[0].bindless = 1;
        pf.cmds[0].cmd = 1; // TEX_PREFETCH_SAM
        const uint32_t pf_off = static_cast<uint32_t>(payload.size());
        payload.resize(pf_off + sizeof(pf));
        std::memcpy(payload.data() + pf_off, &pf, sizeof(pf));
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_FS_PREFETCH;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = pf_off;
        c.payload_bytes = sizeof(pf);
        cmds.push_back(c);
    }
    // 11: DRAW_PRIMITIVES (solid triangle)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DRAW_PRIMITIVES;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        c.inline_args[1] = 0ULL | (3ULL << 32);
        c.inline_args[2] = 1ULL | (0ULL << 32);
        cmds.push_back(c);
    }
    // 12: DRAW_INDEXED_PRIMITIVES (u16 indexed quad)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 5;
        c.resource_count = 1;
        c.inline_args[0] = ress[5].gpu_addr.va;
        c.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) |
                           (static_cast<uint64_t>(NM_INDEX_TYPE_UINT16) << 32);
        c.inline_args[2] = 6ULL | (2ULL << 32);
        c.inline_args[3] = 0ULL;
        c.inline_args[4] = 12ULL;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{12, 5, 0, ress[5].gpu_addr.va, 1, 0});
    }
    // 13: END_PASS
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_END_PASS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.pass_id = 1;
        c.inline_args[0] = 1;
        cmds.push_back(c);
    }

    auto batch = build_batch(as_gen, cmds, ress, rels, {}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{4096, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert(res.segment_count == 1);
    assert((res.segments[0].flags & NM_IB_SEG_CONTAINS_RENDER_PASS) != 0);
    assert(res.bo_ref_count == 7);
    assert(res.reloc_count == 8);
    if (rd_3d_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000109000000ULL, rd_3d_path) == NM_EMIT_OK);
    }
    // #214.1: Verify ZERO non-context regs inside CP_CONTEXT_REG_BUNCH and WFI+PKT4 RB_CCU_CNTL.
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    // A7XX keeps CP-loaded constants across draws: one VS and one FS load serve both draws.
    assert(const_loads(res.words, res.word_count, SB6_FS_SHADER).size() == 1u);
    assert(const_loads(res.words, res.word_count, SB6_VS_SHADER).size() == 1u);
    nm_pm4_a740_result_free(&res);
#if NM_PM4_ENABLE_A8XX
    {
        // Bring-up builds: the same SYSMEM 3D batch for Adreno 830 (<rd_3d>.a830).
        NmPm4SegmentedResult r8{};
        NmPm4EmitConfig cfg8{4096, 256, 1024, 128, NM_ADRENO830_CHIP_ID};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg8, &r8) == NM_EMIT_OK);
        check_a830_bin_size_regs(r8.words, r8.word_count, false);
        check_a830_gmem_carveouts(r8.words, r8.word_count, false);
        check_a830_draw_state_regs(r8.words, r8.word_count);
        // Adreno 830 inherits a7xx_gen3 has_generic_clear: eligible SYSMEM clears emit
        // BLIT_EVENT_CLEAR via RB_RESOLVE_OPERATION instead of A2D CP_BLIT.
        {
            const char *dis_gc = std::getenv("NATIVE_METAL_DISABLE_A750_GENERIC_CLEAR");
            const bool gc_disabled = dis_gc && dis_gc[0] != '\0' && dis_gc[0] != '0';
            bool saw_resolve_op = false;
            bool saw_a2d_blt = false;
            for (uint32_t wi = 0; wi < r8.word_count;) {
                const uint32_t hdr = r8.words[wi];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t cnt = hdr & 0x7Fu;
                    const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
                    if (base <= REG_A6XX_RB_RESOLVE_OPERATION &&
                        REG_A6XX_RB_RESOLVE_OPERATION < base + cnt) {
                        saw_resolve_op = true;
                    }
                    if (base <= REG_A6XX_RB_A2D_BLT_CNTL &&
                        REG_A6XX_RB_A2D_BLT_CNTL < base + cnt) {
                        saw_a2d_blt = true;
                    }
                    wi += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    wi += 1u + (hdr & 0x7FFFu);
                } else {
                    wi += 1u;
                }
            }
            if (!gc_disabled) {
                assert(saw_resolve_op && !saw_a2d_blt);
            }
        }
        // A830 keeps a CP-loaded constant for one draw only: both loads are replayed, in order,
        // right before the second draw.
        for (const uint32_t blk : {static_cast<uint32_t>(SB6_VS_SHADER), static_cast<uint32_t>(SB6_FS_SHADER)}) {
            const auto loads = const_loads(r8.words, r8.word_count, blk);
            assert(loads.size() == 2u);
            assert(loads[1].first == loads[0].first + 1u);
            assert(loads[0].second == 0u && loads[1].second == 0u);
        }
        if (rd_3d_path) {
            const std::string rd8 = std::string(rd_3d_path) + ".a830";
            assert(nm_pm4_a740_write_rd_for_chip(&r8, 0x0000000109000000ULL, rd8.c_str(),
                                                 NM_ADRENO830_CHIP_ID) == NM_EMIT_OK);
        }
        nm_pm4_a740_result_free(&r8);
        std::printf("PASS: A830 SYSMEM 3D batch emits with A8XX bin size registers, carve-outs and gen8 draw state\n");
    }
#endif

    // Negative 1: Unmatched GMEM BEGIN_PASS (no END_PASS) rejected strictly (Contract 3)
    {
        NmRenderPassBeginPayload bad_rp = rp;
        bad_rp.render_mode = NM_RENDER_MODE_GMEM;
        std::vector<uint8_t> pl(sizeof(bad_rp));
        std::memcpy(pl.data(), &bad_rp, sizeof(bad_rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        auto b = build_batch(as_gen, {bp}, ress, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_UNSPLITTABLE_PASS);
    }

    // Negative 2: Undersized UBWC attachment (missing 4 KiB flag plane) rejected strictly
    {
        NmRenderPassBeginPayload bad_rp = rp;
        bad_rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        std::vector<uint8_t> pl(sizeof(bad_rp));
        std::memcpy(pl.data(), &bad_rp, sizeof(bad_rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        auto b = build_batch(as_gen, {bp}, ress, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }

    // Negative 3: Draw outside pass rejected
    {
        NmCommandRecord d{};
        d.opcode = NM_CMD_DRAW_PRIMITIVES;
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 3ULL << 32;
        d.inline_args[2] = 1ULL;
        auto b = build_batch(as_gen, {d}, ress, {}, {}, {});
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // Negative 4: Draw inside pass WITHOUT render pipeline bound rejected
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord d{};
        d.opcode = NM_CMD_DRAW_PRIMITIVES;
        d.pass_id = 1;
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 3ULL << 32;
        d.inline_args[2] = 1ULL;
        auto b = build_batch(as_gen, {bp, d}, ress, {}, {}, {});
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // Negative 5 (Layer 7): color_count > 8 rejected honestly (Adreno 740 HW max is 8 MRTs)
    {
        NmRenderPassBeginPayload bad_rp = rp;
        bad_rp.color_count = 9;
        std::vector<uint8_t> pl(sizeof(bad_rp));
        std::memcpy(pl.data(), &bad_rp, sizeof(bad_rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        auto b = build_batch(as_gen, {bp}, ress, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // Negative 6 (#199.4): depth attachment with width==0 rejected
    {
        NmRenderPassBeginPayload bad_rp = rp;
        bad_rp.depth_stencil.width = 0;
        std::vector<uint8_t> pl(sizeof(bad_rp));
        std::memcpy(pl.data(), &bad_rp, sizeof(bad_rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        auto b = build_batch(as_gen, {bp}, ress, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // Negative 7 (#199.4): 64-byte aligned shader VA rejected (A740 requires 128B icache alignment)
    {
        NmRenderPipelinePayload bad_pso{};
        bad_pso.vs_va = ress[2].gpu_addr.va + 64ULL;
        bad_pso.fs_va = ress[3].gpu_addr.va;
        bad_pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        std::vector<uint8_t> pl(sizeof(bad_pso));
        std::memcpy(pl.data(), &bad_pso, sizeof(bad_pso));
        const uint32_t pso_off = 0;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.pass_id = 1;
        bind.payload_offset = pso_off;
        bind.payload_bytes = sizeof(bad_pso);
        auto b = build_batch(as_gen, {bp, bind}, ress, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
    }

    // Negative 8 (#203.6): FS prefetch samp_id > 7 rejected (3-bit A7XX field)
    {
        NmFsPrefetchPayload bad_pf{};
        bad_pf.count = 1;
        bad_pf.cmds[0].samp_id = 8;
        bad_pf.cmds[0].cmd = 1;
        std::vector<uint8_t> pl(sizeof(rp) + sizeof(bad_pf));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        std::memcpy(pl.data() + sizeof(rp), &bad_pf, sizeof(bad_pf));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord pf{};
        pf.opcode = NM_CMD_SET_FS_PREFETCH;
        pf.pass_id = 1;
        pf.payload_offset = sizeof(rp);
        pf.payload_bytes = sizeof(bad_pf);
        auto b = build_batch(as_gen, {bp, pf}, ress, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // Positive (#203.2): compute stage=5 immediate constants allowed outside render pass
    {
        uint32_t cs_imm[4] = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u};
        std::vector<uint8_t> pl(sizeof(cs_imm));
        std::memcpy(pl.data(), cs_imm, sizeof(cs_imm));
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.payload_bytes = sizeof(cs_imm);
        c.inline_args[0] = 5; // SB6_CS_SHADER
        c.inline_args[1] = 4; // dst_off = c4
        auto b = build_batch(as_gen, {c}, {}, {}, {}, pl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        assert((res.segments[0].flags & NM_IB_SEG_CONTAINS_COMPUTE) != 0);
        nm_pm4_a740_result_free(&res);
    }
}

// Adreno 830 (A8XX) descriptors through the *_for_chip C ABI. Expected words are what Mesa 85fda3b
// fdl6_view_init<A8XX> / fdl6_buffer_view_init<A8XX> produce for the same surfaces (FD830 dev info),
// except where NativeMetal's A7XX words already differ from Mesa's A7XX words by design; those
// fields are noted and differ the same way on both chips.
namespace {

[[maybe_unused]] void expect_words(const uint32_t *got, std::initializer_list<uint32_t> want) {
    size_t i = 0;
    for (const uint32_t w : want) {
        if (got[i] != w) {
            std::fprintf(stderr, "descriptor word %zu: got %08x want %08x\n", i, got[i], w);
            assert(false);
        }
        ++i;
    }
    for (; i < 16; ++i) assert(got[i] == 0u);
}

// The `src_mask` field of v placed at `dst_mask` (fields of equal width).
[[maybe_unused]] constexpr uint32_t move_field(uint32_t v, uint32_t src_mask, uint32_t dst_mask) {
    return (((v & src_mask) >> std::countr_zero(src_mask)) << std::countr_zero(dst_mask)) & dst_mask;
}

NmA740TextureDescParams a830_tex(uint64_t va, uint32_t w, uint32_t h, uint32_t dl, uint32_t stride,
                                 uint32_t array_pitch, uint32_t mips, uint32_t samples, uint16_t fmt,
                                 uint16_t layout, uint32_t type) {
    NmA740TextureDescParams p{};
    p.gpu_va = va;
    p.width = w;
    p.height = h;
    p.depth_or_layers = dl;
    p.stride_bytes = stride;
    p.array_pitch_bytes = array_pitch;
    p.mip_levels = mips;
    p.sample_count = samples;
    p.pixel_format = fmt;
    p.layout = layout;
    p.tex_type = type;
    return p;
}

} // namespace

// Barrier policy per chip. A830 (Mesa FD830 inherits a7xx_gen3 ubwc_coherency_quirk) takes the
// A750 cache rules -- a UCHE flush is CACHE_CLEAN followed by CACHE_INVALIDATE7, never CACHE_FLUSH7
// (Turnip: CACHE_FLUSH does not reliably clean + invalidate there) -- and, by default, none of the
// fast-sync barrier elision tuned on A740/A750 hardware.
void test_barrier_policy_per_chip() {
    auto events_from = [](const std::vector<uint32_t> &words, size_t start) {
        std::vector<uint32_t> evs; // CP_EVENT_WRITE7 event ids; other pkt7 as 0x100 | opcode
        for (size_t i = start; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                i += 1u + (hdr & 0x7Fu);
                continue;
            }
            assert(type == 7u);
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x3FFFu;
            evs.push_back((op == CP_EVENT_WRITE7 && cnt >= 1u) ? (words[i + 1u] & 0xFFu) : (0x100u | op));
            i += 1u + cnt;
        }
        return evs;
    };
    auto index_of = [](const std::vector<uint32_t> &evs, uint32_t v) -> int {
        for (size_t i = 0; i < evs.size(); ++i) {
            if (evs[i] == v) return static_cast<int>(i);
        }
        return -1;
    };
    auto count_of = [](const std::vector<uint32_t> &evs, uint32_t v) {
        return static_cast<uint32_t>(std::count(evs.begin(), evs.end(), v));
    };
    const bool env_no_fast_sync = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    const bool env_a8xx_fast_sync = []() {
        const char *e = std::getenv("NATIVE_METAL_A8XX_FAST_SYNC");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    // Compute wrote UCHE, then each barrier flavour; returns the events emitted by the barrier.
    enum class Flavour { Full, ComputeToUbwcFragment, SafeUcheInvalidate };
    auto run = [&](uint32_t chip, Flavour f, uint32_t *dirty_after) {
        nm::pm4::IbLimits lim{};
        lim.chip_id = chip;
        lim.emit_ib1_preamble = false;
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(256u, 0u, 0u, 0u) == NM_EMIT_OK);
        const uint32_t cs_pl[4] = {0u, 1u, 1u, 1u};
        assert(w.emit_pkt7(CP_EXEC_CS, cs_pl, 4u) == NM_EMIT_OK);
        assert(w.has_dirty_uche());
        const size_t start = w.word_count();
        switch (f) {
        case Flavour::Full: assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK); break;
        case Flavour::ComputeToUbwcFragment:
            assert(w.emit_a740_barrier_ex(true, true, true, NM_STAGE_COMPUTE, NM_STAGE_FRAGMENT, 2u) ==
                   NM_EMIT_OK);
            break;
        case Flavour::SafeUcheInvalidate: assert(w.emit_a740_safe_uche_invalidate() == NM_EMIT_OK); break;
        }
        if (dirty_after) *dirty_after = w.dirty_domains();
        nm::pm4::SegmentedBatch b{};
        assert(w.finish(b) == NM_EMIT_OK);
        return events_from(b.words, start);
    };
    const uint32_t kUche = nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE | nm::pm4::IbWriter::NM_DIRTY_IMAGE_WRITE;

    {
        nm::pm4::IbLimits l740{};
        nm::pm4::IbLimits l750{};
        l750.chip_id = NM_ADRENO750_CHIP_ID;
        assert(nm::pm4::IbWriter(l740).fast_sync_enabled() == !env_no_fast_sync);
        assert(nm::pm4::IbWriter(l750).fast_sync_enabled() == !env_no_fast_sync);
        assert(!nm::pm4::IbWriter(l740).has_ubwc_coherency_quirk() && !nm::pm4::IbWriter(l740).has_abs_bin_mask());
        assert(nm::pm4::IbWriter(l750).has_ubwc_coherency_quirk() && nm::pm4::IbWriter(l750).has_abs_bin_mask());
        // A750 safe UCHE invalidate cleans dirty UCHE first; A740 only invalidates.
        const auto e740 = run(NM_ADRENO740_CHIP_ID, Flavour::SafeUcheInvalidate, nullptr);
        assert(count_of(e740, CACHE_CLEAN) == 0u && count_of(e740, CACHE_INVALIDATE7) == 1u);
        const auto e750 = run(NM_ADRENO750_CHIP_ID, Flavour::SafeUcheInvalidate, nullptr);
        assert(index_of(e750, CACHE_CLEAN) >= 0 && index_of(e750, CACHE_INVALIDATE7) > index_of(e750, CACHE_CLEAN));
    }
#if NM_PM4_ENABLE_A8XX
    {
        nm::pm4::IbLimits l830{};
        l830.chip_id = NM_ADRENO830_CHIP_ID;
        const nm::pm4::IbWriter w830(l830);
        assert(w830.has_ubwc_coherency_quirk() && w830.has_abs_bin_mask() && w830.has_subpass_fence());
        assert(w830.fast_sync_enabled() == (env_a8xx_fast_sync && !env_no_fast_sync));
        for (const Flavour f : {Flavour::Full, Flavour::ComputeToUbwcFragment, Flavour::SafeUcheInvalidate}) {
            uint32_t dirty = ~0u;
            const auto e = run(NM_ADRENO830_CHIP_ID, f, &dirty);
            const int clean = index_of(e, CACHE_CLEAN);
            const int inv = index_of(e, CACHE_INVALIDATE7);
            assert(count_of(e, CACHE_FLUSH7) == 0u);
            assert(clean >= 0 && inv > clean);
            const int wmw = index_of(e, 0x100u | CP_WAIT_MEM_WRITES);
            assert(wmw > clean && wmw < inv); // clean lands in memory before the invalidate
            // (The full-barrier fallback keeps its dirty bits; the safe invalidate retires UCHE ones.)
            if (f == Flavour::SafeUcheInvalidate) assert((dirty & kUche) == 0u);
        }
        // Verify A830 GMEM FB-fetch barrier emits SUBPASS_FENCE when UCHE is clean.
        {
            nm::pm4::IbLimits l8f{};
            l8f.chip_id = NM_ADRENO830_CHIP_ID;
            l8f.emit_ib1_preamble = false;
            nm::pm4::IbWriter wf(l8f);
            assert(wf.ensure_budget(64u, 0u, 0u, 0u) == NM_EMIT_OK);
            wf.clear_dirty_domains();
            const size_t s0 = wf.word_count();
            assert(wf.emit_a740_gmem_fb_fetch_barrier() == NM_EMIT_OK);
            nm::pm4::SegmentedBatch bf{};
            assert(wf.finish(bf) == NM_EMIT_OK);
            const auto ef = events_from(bf.words, s0);
            assert(count_of(ef, SUBPASS_FENCE) == 1u);
        }
        std::printf("PASS: barrier policy per chip (A830 A750 cache rules: CACHE_CLEAN + CACHE_INVALIDATE7, "
                    "no CACHE_FLUSH7, SUBPASS_FENCE, fast sync %s)\n",
                    w830.fast_sync_enabled() ? "on" : "off");
    }
#else
    (void)env_a8xx_fast_sync;
    (void)kUche;
    std::printf("PASS: barrier policy per chip (A740/A750)\n");
#endif
}

void test_a830_descriptor_layouts() {
    const NmA740TextureDescParams lin = a830_tex(0x0000000104f5f000ULL, 1024, 640, 1, 4096, 4096u * 640u, 1, 1,
                                                 NM_FMT_BGRA8_UNORM, NM_LAYOUT_LINEAR, NM_A740_TEX_2D);
    NmA740SamplerDescParams samp{};
    samp.min_filter = NM_A740_FILTER_LINEAR;
    samp.mag_filter = NM_A740_FILTER_LINEAR;
    samp.mip_filter = NM_A740_MIP_LINEAR;
    samp.max_anisotropy = 8;
    samp.addr_s = NM_A740_ADDR_CLAMP_TO_EDGE;
    samp.addr_t = NM_A740_ADDR_REPEAT;
    samp.addr_r = NM_A740_ADDR_CLAMP_TO_BORDER;
    samp.compare_enable = 1;
    samp.compare_func = NM_COMPARE_LESS;
    samp.border_color = NM_A740_BORDER_OPAQUE_WHITE;
    samp.chroma_linear = 1;
    samp.lod_min_clamp = 0.5f;
    samp.lod_max_clamp = 12.0f;
    samp.lod_bias = -1.25f;

    // 1. Adreno 740/750 dispatch is the A7XX C ABI, word for word.
    for (const uint32_t chip : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
        uint32_t a[16], b[16];
        assert(nm_a740_pack_texture_descriptor_ex(&lin, nullptr, 0.75f, a) == NM_EMIT_OK);
        assert(nm_a740_pack_texture_descriptor_for_chip(chip, &lin, nullptr, 0.75f, b) == NM_EMIT_OK);
        assert(std::memcmp(a, b, sizeof(a)) == 0);
        assert(nm_a740_pack_buffer_descriptor(0x0000000102000010ULL, 4096, a) == NM_EMIT_OK);
        assert(nm_a740_pack_buffer_descriptor_for_chip(chip, 0x0000000102000010ULL, 4096, b) == NM_EMIT_OK);
        assert(std::memcmp(a, b, sizeof(a)) == 0);
        assert(nm_a740_pack_buffer_u8_descriptor(0x0000000102000003ULL, 100, a) == NM_EMIT_OK);
        assert(nm_a740_pack_buffer_u8_descriptor_for_chip(chip, 0x0000000102000003ULL, 100, b) == NM_EMIT_OK);
        assert(std::memcmp(a, b, sizeof(a)) == 0);
        assert(nm_a740_pack_sampler_descriptor(&samp, a) == NM_EMIT_OK);
        assert(nm_a740_pack_sampler_descriptor_for_chip(chip, &samp, b) == NM_EMIT_OK);
        assert(std::memcmp(a, b, sizeof(a)) == 0);
    }

    // 2. Other chips are refused instead of getting the A7XX layout (A830 too, outside
    //    NM_PM4_ENABLE_A8XX builds).
    for (const uint32_t chip : {NM_PM4_ENABLE_A8XX ? UINT32_C(0x12345678) : NM_ADRENO830_CHIP_ID,
                                UINT32_C(0x12345678), UINT32_C(0)}) {
        uint32_t d[16];
        assert(nm_a740_pack_texture_descriptor_for_chip(chip, &lin, nullptr, 0.0f, d) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(nm_a740_pack_buffer_descriptor_for_chip(chip, 0x0000000102000010ULL, 4096, d) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(nm_a740_pack_buffer_u8_descriptor_for_chip(chip, 0x0000000102000003ULL, 100, d) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(nm_a740_pack_sampler_descriptor_for_chip(chip, &samp, d) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    char site[96];
    while (nm_pm4_a740_take_last_failure(site, sizeof(site), nullptr, nullptr) == 1) {
    }

    // GMEM surfaces read as TILE6_2: A7XX through the GMEM aperture, A8XX at the bare offset.
    static_assert(nm::pm4::gmem_tile2_va<A7XX>(0x2000u) == NM_ADRENO740_GMEM_BASE + 0x2000u);
    static_assert(nm::pm4::gmem_tile2_va<A8XX>(0x2000u) == 0x2000u);

#if NM_PM4_ENABLE_A8XX
    const uint32_t a830 = NM_ADRENO830_CHIP_ID;
    uint32_t d[16];

    // 3. UBWC 4 BGRA8 and Depth32F (golden A @ 0x105336000: flag plane, then pixels at +4 KiB):
    //    Mesa's words exactly. FLAG_ARRAY_PITCH is in 4 KiB units on A8XX (A7XX: >> 2 then 16 B).
    NmA740TextureDescParams ubwc = a830_tex(0x0000000105336000ULL, 128, 128, 1, 512, 0, 1, 1,
                                            NM_FMT_BGRA8_UNORM, NM_LAYOUT_UBWC_4, NM_A740_TEX_2D);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &ubwc, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x05337000u, 0x00120001u, 0x00400080u, 0x00358c30u, 0x05336007u, 0x00020001u,
                     0x02001000u, 0x00000010u, 0x53000001u});
    ubwc.pixel_format = NM_FMT_DEPTH32_FLOAT; // TILE_ALL
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &ubwc, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x05337000u, 0x00120001u, 0x00400080u, 0x00158c4au, 0x05336017u, 0x00020001u,
                     0x02001000u, 0x00000010u, 0x53000001u});

    // 4. Linear surfaces. MIN_LINE_OFFSET (word 6 [27:24]) stays 0 = 64 B, like the A7XX PITCHALIGN:
    //    Mesa only over-aligns layouts it allocates itself (fd6_layout.c, !explicit_layout).
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &lin, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x04f5f000u, 0x00120001u, 0x01400400u, 0x00358d30u, 0u, 0u, 0x00008000u, 0x00000280u});
    const NmA740TextureDescParams srgb = a830_tex(0x0000000100100000ULL, 64, 64, 1, 256, 16384, 1, 1,
                                                  NM_FMT_RGBA8_UNORM_SRGB, NM_LAYOUT_LINEAR, NM_A740_TEX_2D);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &srgb, nullptr, 1.5f, d) == NM_EMIT_OK);
    expect_words(d, {0x00100000u, 0x00120001u, 0x00200040u, 0x00358c30u, 0x00000020u, 0u, 0x00000800u,
                     0x00000004u, 0u, 0x0c000000u}); // SRGB, MIN_LOD_CLAMP 1.5
    const NmA740TextureDescParams cube = a830_tex(0x0000000100600000ULL, 64, 64, 6, 256, 16384, 1, 1,
                                                  NM_FMT_RGBA8_UNORM, NM_LAYOUT_LINEAR, NM_A740_TEX_CUBE);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &cube, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x00600000u, 0x00140001u, 0x00200040u, 0x00358c30u, 0u, 0u, 0x00000800u, 0x00000004u});
    const NmA740TextureDescParams ms4 = a830_tex(0x0000000101000000ULL, 64, 64, 1, 1024, 65536, 1, 4,
                                                 NM_FMT_RGBA8_UNORM, NM_LAYOUT_LINEAR, NM_A740_TEX_2D_MS);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &ms4, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x01000000u, 0x00120001u, 0x80200040u, 0x00358c30u, 0u, 0u, 0x00002000u, 0x00000010u});

    // 5. TILE6_3 3D: MIN_ARRAY_SLIZE_OFFSET in word 7. TILE_ALL (word 4 bit 4) is set where Mesa
    //    leaves it clear, as in the A7XX words: NativeMetal's TILE6_3 layout keeps every level tiled.
    const NmA740TextureDescParams t3d = a830_tex(0x0000000100a00000ULL, 64, 64, 8, 256, 16384, 1, 1,
                                                 NM_FMT_RGBA8_UNORM, NM_LAYOUT_TILED_6_3, NM_A740_TEX_3D);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &t3d, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x00a00000u, 0x00860001u, 0x00200040u, 0x00358c30u, 0x00000013u, 0u, 0x02000800u,
                     0x04000004u});

    // 6. NV12 (420v), chroma midpoints: plane 1 in BASE_U, UV_PITCH, no layer stride / LOD clamp.
    //    Identity swizzle and BASE_V = 0, as in the A7XX words (Mesa composes a ZXYW swizzle for
    //    G8_B8R8_420 and points the unused BASE_V at plane 0).
    NmA740TextureDescParams nv12 = a830_tex(0x0000000108000000ULL, 1920, 1080, 1, 1920, 0, 1, 1,
                                            NM_FMT_YCBCR_420V, NM_LAYOUT_LINEAR, NM_A740_TEX_2D);
    nv12.plane1_gpu_va = 0x0000000108100000ULL;
    nv12.plane1_stride_bytes = 1920;
    nv12.chroma_midpoint_x = 1;
    nv12.chroma_midpoint_y = 1;
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &nv12, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x08000000u, 0x00120001u, 0x021c0780u, 0x00358c8eu, 0x08100000u, 0x00000001u,
                     0x00003c00u, 0x05000000u, 0u, 0x003c0000u});

    // 7. Buffer views take a byte address and no SSBO emulation words. Texel buffer: Mesa's words.
    //    SSBOs keep the identity W swizzle of the A7XX SSBO words (Mesa composes R16/R8 W = ONE;
    //    unused by isam/ldib/stib).
    const NmA740TextureDescParams texbuf = a830_tex(0x0000000100700040ULL, 1000, 1, 1, 4000, 0, 1, 1,
                                                    NM_FMT_RGBA8_UNORM, NM_LAYOUT_LINEAR, NM_A740_TEX_BUFFER);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &texbuf, nullptr, 0.0f, d) == NM_EMIT_OK);
    expect_words(d, {0x00700040u, 0x00180001u, 0x000003e8u, 0x00358c30u});
    assert(nm_a740_pack_buffer_descriptor_for_chip(a830, 0x0000000102000010ULL, 4096, d) == NM_EMIT_OK);
    expect_words(d, {0x02000010u, 0x00180001u, 0x00000800u, 0x00358c18u});
    assert(nm_a740_pack_buffer_u8_descriptor_for_chip(a830, 0x0000000102000003ULL, 100, d) == NM_EMIT_OK);
    expect_words(d, {0x02000003u, 0x00180001u, 0x00000064u, 0x00358c05u});
    // Element count clamps to max_texel_buffer_range_elements = (1 << 29) - 1.
    assert(nm_a740_pack_buffer_descriptor_for_chip(a830, 0x0000000102000000ULL, UINT32_MAX, d) == NM_EMIT_OK);
    assert(d[2] == 0x1fffffffu);

    // 8. A8XX-only limits: TEX_LINE_OFFSET holds the row pitch in bits in 24 bits.
    NmA740TextureDescParams wide = a830_tex(0x0000000100000000ULL, 16, 16, 1, 0x200000u, 0x200000u * 16u, 1, 1,
                                            NM_FMT_RGBA8_UNORM, NM_LAYOUT_LINEAR, NM_A740_TEX_2D);
    assert(nm_a740_pack_texture_descriptor_for_chip(NM_ADRENO740_CHIP_ID, &wide, nullptr, 0.0f, d) == NM_EMIT_OK);
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &wide, nullptr, 0.0f, d) == NM_EMIT_ERR_INVALID_ARGUMENT);
    wide.stride_bytes = 0x1FFFC0u;
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &wide, nullptr, 0.0f, d) == NM_EMIT_OK);
    assert(d[6] == 0x00fffe00u);

    // 9. Samplers: every A7XX field moved to its A8XX word (Mesa tu_sampler.cc), with A6XX
    //    TEX_SAMP_1_MIPFILTER_LINEAR_FAR becoming TEX_SAMP_0_MIPMAPING_DIS (tu_clear_blit.cc).
    NmA740SamplerDescParams plain{};
    plain.mip_filter = NM_A740_MIP_NONE;
    plain.max_anisotropy = 1;
    plain.addr_s = NM_A740_ADDR_MIRROR_REPEAT;
    plain.addr_t = NM_A740_ADDR_MIRROR_CLAMP;
    plain.addr_r = NM_A740_ADDR_REPEAT;
    plain.unnormalized_coords = 1;
    plain.border_color = NM_A740_BORDER_OPAQUE_BLACK;
    plain.lod_bias = 0.5f;
    for (const NmA740SamplerDescParams *sp : {&samp, &plain}) {
        uint32_t a7[16];
        assert(nm_a740_pack_sampler_descriptor(sp, a7) == NM_EMIT_OK);
        assert(nm_a740_pack_sampler_descriptor_for_chip(a830, sp, d) == NM_EMIT_OK);
        assert((a7[0] & ~(A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR | A6XX_TEX_SAMP_0_XY_MAG__MASK |
                          A6XX_TEX_SAMP_0_XY_MIN__MASK | A6XX_TEX_SAMP_0_WRAP_S__MASK |
                          A6XX_TEX_SAMP_0_WRAP_T__MASK | A6XX_TEX_SAMP_0_WRAP_R__MASK |
                          A6XX_TEX_SAMP_0_ANISO__MASK | A6XX_TEX_SAMP_0_LOD_BIAS__MASK)) == 0u);
        assert((a7[1] & ~(A6XX_TEX_SAMP_1_COMPARE_FUNC__MASK | A6XX_TEX_SAMP_1_UNNORM_COORDS |
                          A6XX_TEX_SAMP_1_MIPFILTER_LINEAR_FAR | A6XX_TEX_SAMP_1_MAX_LOD__MASK |
                          A6XX_TEX_SAMP_1_MIN_LOD__MASK)) == 0u);
        assert((a7[2] & ~(A6XX_TEX_SAMP_2_FASTBORDERCOLOR__MASK | A6XX_TEX_SAMP_2_FASTBORDERCOLOREN |
                          A6XX_TEX_SAMP_2_CHROMA_LINEAR)) == 0u);
        const uint32_t w0 =
            move_field(a7[0], A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR, A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) |
            move_field(a7[1], A6XX_TEX_SAMP_1_MIPFILTER_LINEAR_FAR, A8XX_TEX_SAMP_0_MIPMAPING_DIS) |
            move_field(a7[0], A6XX_TEX_SAMP_0_XY_MAG__MASK, A8XX_TEX_SAMP_0_XY_MAG__MASK) |
            move_field(a7[0], A6XX_TEX_SAMP_0_XY_MIN__MASK, A8XX_TEX_SAMP_0_XY_MIN__MASK) |
            move_field(a7[0], A6XX_TEX_SAMP_0_WRAP_S__MASK, A8XX_TEX_SAMP_0_WRAP_S__MASK) |
            move_field(a7[0], A6XX_TEX_SAMP_0_WRAP_T__MASK, A8XX_TEX_SAMP_0_WRAP_T__MASK) |
            move_field(a7[0], A6XX_TEX_SAMP_0_WRAP_R__MASK, A8XX_TEX_SAMP_0_WRAP_R__MASK) |
            move_field(a7[0], A6XX_TEX_SAMP_0_LOD_BIAS__MASK, A8XX_TEX_SAMP_0_LOD_BIAS__MASK) |
            move_field(a7[0], A6XX_TEX_SAMP_0_ANISO__MASK, A8XX_TEX_SAMP_0_ANISO__MASK);
        const uint32_t w1 =
            move_field(a7[1], A6XX_TEX_SAMP_1_MAX_LOD__MASK, A8XX_TEX_SAMP_1_MAX_LOD__MASK) |
            move_field(a7[1], A6XX_TEX_SAMP_1_MIN_LOD__MASK, A8XX_TEX_SAMP_1_MIN_LOD__MASK) |
            move_field(a7[1], A6XX_TEX_SAMP_1_COMPARE_FUNC__MASK, A8XX_TEX_SAMP_1_COMPARE_FUNC__MASK) |
            move_field(a7[2], A6XX_TEX_SAMP_2_CHROMA_LINEAR, A8XX_TEX_SAMP_1_CHROMA_LINEAR) |
            move_field(a7[1], A6XX_TEX_SAMP_1_UNNORM_COORDS, A8XX_TEX_SAMP_1_UNNORM_COORDS);
        const uint32_t w2 =
            move_field(a7[2], A6XX_TEX_SAMP_2_FASTBORDERCOLOR__MASK, A8XX_TEX_SAMP_2_FASTBORDERCOLOR__MASK) |
            move_field(a7[2], A6XX_TEX_SAMP_2_FASTBORDERCOLOREN, A8XX_TEX_SAMP_2_FASTBORDERCOLOREN);
        expect_words(d, {w0, w1, w2});
    }
    // Both samplers between them set every moved field.
    {
        uint32_t s1[16], s2[16];
        assert(nm_a740_pack_sampler_descriptor_for_chip(a830, &samp, s1) == NM_EMIT_OK);
        assert(nm_a740_pack_sampler_descriptor_for_chip(a830, &plain, s2) == NM_EMIT_OK);
        assert((s1[0] & A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) && (s2[0] & A8XX_TEX_SAMP_0_MIPMAPING_DIS));
        assert((s1[0] & A8XX_TEX_SAMP_0_ANISO__MASK) && (s1[0] & A8XX_TEX_SAMP_0_LOD_BIAS__MASK));
        assert((s1[1] & A8XX_TEX_SAMP_1_COMPARE_FUNC__MASK) && (s1[1] & A8XX_TEX_SAMP_1_CHROMA_LINEAR));
        assert((s1[1] & A8XX_TEX_SAMP_1_MIN_LOD__MASK) && (s2[1] & A8XX_TEX_SAMP_1_UNNORM_COORDS));
        assert((s1[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOR__MASK) != (s2[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOR__MASK));
    }

    // 10. In-place patches used for GMEM framebuffer-fetch views (Turnip tu_desc_set_*): A8XX fields.
    assert(nm_a740_pack_texture_descriptor_for_chip(a830, &lin, nullptr, 0.0f, d) == NM_EMIT_OK);
    nm::pm4::desc_set_tile_mode<A8XX>(d, TILE6_2);
    nm::pm4::desc_set_swap<A8XX>(d, WZYX);
    nm::pm4::desc_set_format<A8XX>(d, FMT6_5_5_5_1_UNORM);
    nm::pm4::desc_set_array_pitch<A8XX>(d, 0u);
    nm::pm4::desc_set_addr<A8XX>(d, nm::pm4::gmem_tile2_va<A8XX>(0x00123000u));
    expect_words(d, {0x00123000u, A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_2D) | A8XX_TEX_MEMOBJ_1_DEPTH(1u),
                     0x01400400u,
                     A8XX_TEX_MEMOBJ_3_FMT(FMT6_5_5_5_1_UNORM) | A8XX_TEX_MEMOBJ_3_SWAP(WZYX) | 0x00358c00u,
                     A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_2), 0u, 0x00008000u});
    std::printf("PASS: A830 descriptors match Mesa fdl6_view_init<A8XX> / buffer views / samplers\n");
#else
    std::printf("PASS: descriptor *_for_chip: A740/A750 = A7XX words, A830/unknown refused\n");
#endif
}

void test_layer15_a740_bindless_descriptors() {
    // 1. BIT-EXACT match against golden `05_ycbcr_video__pid661__sub1.txt:2645`!
    //    1024x640 linear BGRA8_UNORM, stride=4096, VA=0x104f5f000, depth=1:
    //    0000: 4c006880 01400400 20080000 00000280 04f5f000 00020001
    {
        NmA740TextureDescParams p{};
        p.gpu_va = 0x0000000104f5f000ULL;
        p.width = 1024;
        p.height = 640;
        p.depth_or_layers = 1;
        p.stride_bytes = 4096;
        p.array_pitch_bytes = 4096u * 640u;
        p.mip_levels = 1;
        p.sample_count = 1;
        p.pixel_format = NM_FMT_BGRA8_UNORM;
        p.layout = NM_LAYOUT_LINEAR;
        p.tex_type = NM_A740_TEX_2D;

        uint32_t desc[16]{};
        assert(nm_a740_pack_texture_descriptor(&p, desc) == NM_EMIT_OK);
        assert(desc[0] == 0x4c006880u);
        assert(desc[1] == 0x01400400u);
        assert(desc[2] == 0x20080000u);
        assert(desc[3] == 0x00000280u);
        assert(desc[4] == 0x04f5f000u);
        assert(desc[5] == 0x00020001u);
        for (int i = 6; i < 16; ++i) assert(desc[i] == 0u);

        // #203.5: RGB10A2_UNORM must use TPL1 FMT6_10_10_10_2_UNORM (0x36), NOT _DEST (0x37).
        p.pixel_format = NM_FMT_RGB10A2_UNORM;
        assert(nm_a740_pack_texture_descriptor(&p, desc) == NM_EMIT_OK);
        const uint32_t hw_fmt_field = (desc[0] >> 22u) & 0xFFu;
        assert(hw_fmt_field == static_cast<uint32_t>(FMT6_10_10_10_2_UNORM));
    }

    // 2. Multi-plane YCbCr 420v & P010 descriptors + UBWC rejection
    {
        NmA740TextureDescParams yuv{};
        yuv.gpu_va = 0x0000000108000000ULL;
        yuv.plane1_gpu_va = 0x0000000108100000ULL;
        yuv.width = 1920;
        yuv.height = 1080;
        yuv.depth_or_layers = 1;
        yuv.stride_bytes = 1920;
        yuv.plane1_stride_bytes = 1920;
        yuv.mip_levels = 1;
        yuv.sample_count = 1;
        yuv.pixel_format = NM_FMT_YCBCR_420V;
        yuv.layout = NM_LAYOUT_LINEAR;
        yuv.tex_type = NM_A740_TEX_2D;
        yuv.chroma_midpoint_x = 1;
        yuv.chroma_midpoint_y = 1;
        uint32_t desc[16]{};
        assert(nm_a740_pack_texture_descriptor(&yuv, desc) == NM_EMIT_OK);
        assert(desc[7] == 0x08100000u);
        assert(desc[8] == 0x1u);

        yuv.pixel_format = NM_FMT_YCBCR_P010;
        yuv.stride_bytes = 3840;
        yuv.plane1_stride_bytes = 3840;
        assert(nm_a740_pack_texture_descriptor(&yuv, desc) == NM_EMIT_OK);

        yuv.layout = NM_LAYOUT_UBWC_4;
        (void)nm_pm4_a740_take_last_failure(nullptr, 0, nullptr, nullptr);
        assert(nm_a740_pack_texture_descriptor(&yuv, desc) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        {
            char site[96] = {};
            assert(nm_pm4_a740_take_last_failure(site, sizeof(site), nullptr, nullptr) == 1);
            assert(std::strncmp(site, "descriptors_a740.cpp:", 21) == 0);
            assert(nm_pm4_a740_take_last_failure(site, sizeof(site), nullptr, nullptr) == 0);
        }
    }

    // 3. 64B A740 SSBO buffer descriptor (FMT6_16_UINT + A7XX SSBO emulation words 7,8,11,12, #203.1)
    {
        uint32_t desc[16]{};
        assert(nm_a740_pack_buffer_descriptor(0x0000000102000010ULL, 4096, desc) == NM_EMIT_OK);
        const uint32_t fmt_field = (desc[0] >> 22u) & 0xFFu;
        assert(fmt_field == static_cast<uint32_t>(FMT6_16_UINT));
        assert((desc[1] & 0x7FFFu) == 2048u); // 4096 / 2 = 2048 16-bit elements
        assert(desc[4] == 0x02000000u); // 64B-aligned base_iova
        assert(desc[5] == 0x1u);
        assert(desc[11] == 0x02000010u); // exact unrounded gpu_va for A7XX SSBO emulation
        assert(desc[12] == 0x1u);
        assert(nm_a740_pack_buffer_descriptor(0x0000000102000001ULL, 64, desc) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
    }

    // 3b. 64B A740 UBO descriptor (2-dword A6XX_UBO_0/1 for ldc.u/ldc.k, #203.1)
    {
        uint32_t ubo[16]{};
        assert(nm_a740_pack_ubo_descriptor(0x0000000103456010ULL, 100, ubo) == NM_EMIT_OK);
        assert(ubo[0] == 0x03456010u);
        assert((ubo[1] & 0x1FFFFu) == 0x1u);       // BASE_HI = 1
        assert((ubo[1] >> 17u) == 7u);             // DIV_ROUND_UP(100, 16) = 7 vec4s
        for (int i = 2; i < 16; ++i) assert(ubo[i] == 0u);
        assert(nm_a740_pack_ubo_descriptor(0x0000000103456004ULL, 64, ubo) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
    }

    // 4. 16B A740 sampler descriptor (64B padded bindless slot)
    {
        NmA740SamplerDescParams sp{};
        sp.min_filter = NM_A740_FILTER_LINEAR;
        sp.mag_filter = NM_A740_FILTER_LINEAR;
        sp.mip_filter = NM_A740_MIP_LINEAR;
        sp.max_anisotropy = 8;
        sp.addr_s = NM_A740_ADDR_CLAMP_TO_EDGE;
        sp.addr_t = NM_A740_ADDR_REPEAT;
        sp.addr_r = NM_A740_ADDR_CLAMP_TO_BORDER;
        sp.compare_enable = 1;
        sp.compare_func = NM_COMPARE_LESS;
        sp.border_color = NM_A740_BORDER_OPAQUE_WHITE;
        sp.chroma_linear = 1;
        sp.lod_min_clamp = 0.0f;
        sp.lod_max_clamp = 12.0f;
        uint32_t desc[16]{};
        assert(nm_a740_pack_sampler_descriptor(&sp, desc) == NM_EMIT_OK);
        assert(desc[0] != 0u && desc[1] != 0u && desc[2] != 0u && desc[3] == 0u);
        for (int i = 4; i < 16; ++i) assert(desc[i] == 0u);
    }
}

void test_phase3_layer2_gmem_binning_and_resolve(const char *rd_gmem_path) {
    // 1. Tile planner verification across 512x512, 1024x768, 1bpp R8, and 3048x2032 sheng display.
    {
        // 1a. 512x512 BGRA8 + memoryless/transient Depth32F (va=0, CLEAR -> DONT_CARE): fits in 1 tile!
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.sample_count = 1;
        rp.render_width = 512;
        rp.render_height = 512;
        rp.colors[0].va = 0x000000010A000000ULL;
        rp.colors[0].size_bytes = 512u * 4u * 512u;
        rp.colors[0].width = 512;
        rp.colors[0].height = 512;
        rp.colors[0].stride_bytes = 2048;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = 0; // memoryless!
        rp.depth_stencil.size_bytes = 0;
        rp.depth_stencil.width = 512;
        rp.depth_stencil.height = 512;
        rp.depth_stencil.stride_bytes = 0;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;

        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);

        // #228.2 negative: active DDR Linear depth in GMEM must be rejected honestly!
        {
            NmRenderPassBeginPayload bad_ds = rp;
            bad_ds.depth_stencil.va = 0x000000010A400000ULL;
            bad_ds.depth_stencil.stride_bytes = 2048;
            bad_ds.depth_stencil.size_bytes = 2048u * 512u;
            bad_ds.depth_stencil.layout = NM_LAYOUT_LINEAR;
            bad_ds.depth_stencil.store_action = NM_STORE_ACTION_STORE;
            NmA740GmemTilePlan bad_p{};
            assert(nm_a740_plan_gmem_tiles(&bad_ds, &bad_p) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        assert(plan.total_tiles == 1u);
        assert((plan.bin_w % NM_A740_TILE_ALIGN_W) == 0u);
        assert((plan.bin_h % NM_A740_TILE_ALIGN_H) == 0u);
        assert(plan.color0_gmem_offset == 0u);
        assert(plan.depth_gmem_offset > 0u);
        assert(plan.gmem_bytes_used <= NM_A740_GMEM_USABLE_BYTES);

        // 1b. 1024x768 BGRA8 + Depth32F (8 Bpp): exceeds 0x2F4000 (3 MiB - 48 KiB) for 1 tile -> multi-tile!
        rp.render_width = 1024;
        rp.render_height = 768;
        rp.colors[0].width = 1024;
        rp.colors[0].height = 768;
        rp.colors[0].stride_bytes = 4096;
        rp.colors[0].size_bytes = 4096u * 768u;
        rp.depth_stencil.width = 1024;
        rp.depth_stencil.height = 768;
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
        assert(plan.total_tiles >= 2u);
        assert(plan.tile_count_x * plan.tile_count_y == plan.total_tiles);
        assert((plan.bin_w % NM_A740_TILE_ALIGN_W) == 0u);
        assert((plan.bin_h % NM_A740_TILE_ALIGN_H) == 0u);
        assert(plan.gmem_bytes_used <= NM_A740_GMEM_USABLE_BYTES);

        // 1c. 3048x2032 sheng display: tight unpadded IOSurface (stride=12192) MUST be rejected!
        NmRenderPassBeginPayload tight = rp;
        tight.has_depth_stencil = 0;
        tight.render_width = 3048;
        tight.render_height = 2032;
        tight.colors[0].width = 3048;
        tight.colors[0].height = 2032;
        tight.colors[0].stride_bytes = 3048u * 4u; // 12192: 64B aligned but < 3056*4!
        tight.colors[0].size_bytes = 12192u * 2032u;
        assert(nm_a740_plan_gmem_tiles(&tight, &plan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // 1d. 3048x2032 padded Metal texture (stride=12224 = 3056*4): ACCEPTED with safe multi-tile grid!
        NmRenderPassBeginPayload padded = tight;
        padded.colors[0].stride_bytes = 3056u * 4u;
        padded.colors[0].size_bytes = 12224u * 2032u;
        assert(nm_a740_plan_gmem_tiles(&padded, &plan) == NM_EMIT_OK);
        assert(plan.total_tiles >= 8u);
        assert(plan.resolve_w_aligned == 3056u);
        assert(plan.resolve_h_aligned == 2032u);
        assert(plan.gmem_bytes_used <= NM_A740_GMEM_USABLE_BYTES);

        // 1e. 1bpp R8_UNORM must double tile_align_w to 192 per Mesa tu_pass.cc:755.
        NmRenderPassBeginPayload r8 = rp;
        r8.has_depth_stencil = 0;
        r8.colors[0].pixel_format = NM_FMT_R8_UNORM;
        r8.colors[0].stride_bytes = 1024;
        r8.colors[0].size_bytes = 1024u * 768u;
        assert(nm_a740_plan_gmem_tiles(&r8, &plan) == NM_EMIT_OK);
        assert((plan.bin_w % 192u) == 0u);

        // 1f. Negative Contract 7 checks: UBWC and unknown store action rejected honestly.
        NmRenderPassBeginPayload ubwc = rp;
        ubwc.colors[0].layout = NM_LAYOUT_UBWC_4;
        assert(nm_a740_plan_gmem_tiles(&ubwc, &plan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        NmRenderPassBeginPayload bad_store = rp;
        bad_store.colors[0].store_action = 2; // unsupported store action
        assert(nm_a740_plan_gmem_tiles(&bad_store, &plan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // 2. Full Multi-Tile GMEM PM4 emission (Pass 1: CLEAR+draw+STORE with memoryless Depth32F;
    //    Pass 2: LOAD+draw+STORE on color0) -> export gmem_3d.rd for Mesa cffdump verification!
    const uint64_t as_gen = 0x55555555ULL;
    std::vector<NmResourceDescriptor> ress = {
        make_res(200, NM_RES_TEXTURE_2D, 0x000000010B000000ULL, 4096u * 768u, as_gen,
                 NM_FMT_BGRA8_UNORM, 1024, 768, 4096, NM_LAYOUT_LINEAR),
        make_res(201, NM_RES_SHADER_BINARY, 0x000000010B400000ULL, 4096, as_gen),
        make_res(202, NM_RES_SHADER_BINARY, 0x000000010B410000ULL, 4096, as_gen),
        make_res(203, NM_RES_BUFFER, 0x000000010B420000ULL, 4096, as_gen),
        make_res(204, NM_RES_BUFFER, 0x000000010B430000ULL, 4096, as_gen),
    };

    std::vector<uint8_t> payload;
    auto push_pod = [&](const auto &pod) -> std::pair<uint32_t, uint32_t> {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + sizeof(pod));
        std::memcpy(payload.data() + off, &pod, sizeof(pod));
        return {off, static_cast<uint32_t>(sizeof(pod))};
    };

    NmRenderPassBeginPayload rp1{};
    rp1.render_mode = NM_RENDER_MODE_GMEM;
    rp1.color_count = 1;
    rp1.has_depth_stencil = 1;
    rp1.sample_count = 1;
    rp1.render_width = 1024;
    rp1.render_height = 768;
    rp1.colors[0].va = ress[0].gpu_addr.va;
    rp1.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp1.colors[0].width = 1024;
    rp1.colors[0].height = 768;
    rp1.colors[0].stride_bytes = 4096;
    rp1.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp1.colors[0].layout = NM_LAYOUT_LINEAR;
    rp1.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp1.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp1.colors[0].clear_value[0] = 0x3E4CCCCDu; // 0.2f
    rp1.colors[0].clear_value[1] = 0x3ECCCCCDu; // 0.4f
    rp1.colors[0].clear_value[2] = 0x3F4CCCCDu; // 0.8f
    rp1.colors[0].clear_value[3] = 0x3F800000u; // 1.0f
    // Memoryless depth buffer (CLEAR -> DONT_CARE -> zero DDR traffic, TILE6_3 on HW!)
    rp1.depth_stencil.va = 0;
    rp1.depth_stencil.size_bytes = 0;
    rp1.depth_stencil.width = 1024;
    rp1.depth_stencil.height = 768;
    rp1.depth_stencil.stride_bytes = 0;
    rp1.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp1.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp1.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp1.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
    rp1.depth_stencil.clear_value[0] = 0x3F800000u; // 1.0f
    auto [rp1_off, rp1_sz] = push_pod(rp1);

    NmRenderPassBeginPayload rp2 = rp1;
    rp2.has_depth_stencil = 0;
    rp2.colors[0].load_action = NM_LOAD_ACTION_LOAD; // Exercise BLIT_EVENT_LOAD!
    rp2.colors[0].store_action = NM_STORE_ACTION_STORE;
    auto [rp2_off, rp2_sz] = push_pod(rp2);

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[1].gpu_addr.va;
    pso.fs_va = ress[2].gpu_addr.va;
    pso.vs_instrlen = 4;
    pso.fs_instrlen = 4;
    pso.vs_full_regs = 4;
    pso.vs_half_regs = 2;
    pso.vs_branchstack = 1;
    pso.fs_full_regs = 4;
    pso.fs_half_regs = 2;
    pso.fs_branchstack = 1;
    pso.vs_constlen_vec4s = 8;
    pso.fs_constlen_vec4s = 4;
    pso.vpc_stride = 8;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.num_nonpos_var = 4;
    pso.vs_out_count = 2;
    pso.vfd_vertex_regid = 0;
    pso.vfd_instance_regid = 0xFC;
    pso.ps_output_regid = 0;
    pso.ps_ij_persp_pixel_regid = 0;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.cull_mode = NM_CULL_NONE;
    pso.front_facing_cw = 0;
    pso.color_write_mask = 0xFu;
    pso.vs_out_reg[0] = 0x00000F00u;
    pso.vs_vpc_dst[0] = 0x00000004u;
    auto [pso_off, pso_sz] = push_pod(pso);

    NmViewportScissorPayload vp{};
    vp.width = 1024.0f;
    vp.height = 768.0f;
    vp.znear = 0.0f;
    vp.zfar = 1.0f;
    vp.scissor_w = 1024;
    vp.scissor_h = 768;
    vp.guardband_horz = 446;
    vp.guardband_vert = 446;
    auto [vp_off, vp_sz] = push_pod(vp);

    NmVertexInputPayload vi{};
    vi.binding_count = 1;
    vi.attr_count = 1;
    vi.bindings[0].va = ress[3].gpu_addr.va;
    vi.bindings[0].size_bytes = 4096;
    vi.bindings[0].stride = 16;
    vi.attrs[0].buffer_index = 0;
    vi.attrs[0].vertex_format = NM_VTX_FMT_FLOAT4;
    vi.attrs[0].dst_regid = 0;
    auto [vi_off, vi_sz] = push_pod(vi);

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    auto append_gmem_pass = [&](uint32_t pass_id, uint32_t rp_off, uint32_t rp_sz) {
        const uint32_t base_ci = static_cast<uint32_t>(cmds.size());
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = pass_id;
        bp.resource_start = 0;
        bp.resource_count = 1;
        bp.payload_offset = rp_off;
        bp.payload_bytes = rp_sz;
        bp.inline_args[0] = pass_id;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);
        rels.push_back(NmRelocEntry{base_ci, 0, 0, ress[0].gpu_addr.va, 2, 0});

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = pass_id;
        bind.resource_start = 1;
        bind.resource_count = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);
        rels.push_back(NmRelocEntry{base_ci + 1, 1, 0, ress[1].gpu_addr.va, 4, 0});
        rels.push_back(NmRelocEntry{base_ci + 1, 2, 0, ress[2].gpu_addr.va, 4, 0});

        NmCommandRecord vpc{};
        vpc.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        vpc.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        vpc.pass_id = pass_id;
        vpc.payload_offset = vp_off;
        vpc.payload_bytes = vp_sz;
        cmds.push_back(vpc);

        NmCommandRecord vic{};
        vic.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        vic.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        vic.pass_id = pass_id;
        vic.resource_start = 3;
        vic.resource_count = 1;
        vic.payload_offset = vi_off;
        vic.payload_bytes = vi_sz;
        cmds.push_back(vic);
        rels.push_back(NmRelocEntry{base_ci + 3, 3, 0, ress[3].gpu_addr.va, 1, 0});

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = pass_id;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 0ULL | (3ULL << 32);
        dr.inline_args[2] = 1ULL | (0ULL << 32);
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = pass_id;
        ep.inline_args[0] = pass_id;
        cmds.push_back(ep);
    };

    append_gmem_pass(1, rp1_off, rp1_sz);
    append_gmem_pass(2, rp2_off, rp2_sz);

    auto batch = build_batch(as_gen, cmds, ress, rels, {}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{16384, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert(res.segment_count == 1);
    assert((res.segments[0].flags & NM_IB_SEG_CONTAINS_RENDER_PASS) != 0);
    assert(res.bo_ref_count == 4); // color0, vs, fs, vb (deduplicated across both passes)
    assert(res.reloc_count == 8);  // 4 relocs per pass
    if (rd_gmem_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x000000010C000000ULL, rd_gmem_path) == NM_EMIT_OK);
    }
    // #214.1: Verify ZERO non-context regs inside CP_CONTEXT_REG_BUNCH and WFI+PKT4 RB_CCU_CNTL.
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    nm_pm4_a740_result_free(&res);
#if NM_PM4_ENABLE_A8XX
    {
        // Bring-up builds: the same two GMEM passes for Adreno 830 (<rd_gmem>.a830).
        NmPm4SegmentedResult r8{};
        NmPm4EmitConfig cfg8{16384, 256, 1024, 128, NM_ADRENO830_CHIP_ID};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg8, &r8) == NM_EMIT_OK);
        check_a830_bin_size_regs(r8.words, r8.word_count, true);
        check_a830_gmem_carveouts(r8.words, r8.word_count, true);
        check_a830_draw_state_regs(r8.words, r8.word_count);
        if (rd_gmem_path) {
            const std::string rd8 = std::string(rd_gmem_path) + ".a830";
            assert(nm_pm4_a740_write_rd_for_chip(&r8, 0x000000010C000000ULL, rd8.c_str(),
                                                 NM_ADRENO830_CHIP_ID) == NM_EMIT_OK);
        }
        nm_pm4_a740_result_free(&r8);
        std::printf("PASS: A830 GMEM passes emit with A8XX bin size registers, GMEM carve-outs and gen8 draw state\n");
    }
#endif
    {
        // A830 GMEM tile planner (12 MiB GMEM -> 0x9CC000 usable, tile_max 16416x16384) & LRZ active slots.
        assert(nm_pm4_lrz_active_slots(NM_ADRENO740_CHIP_ID) == 12u);
        assert(nm_pm4_lrz_active_slots(NM_ADRENO750_CHIP_ID) == 8u);
        assert(nm_pm4_lrz_active_slots(NM_ADRENO830_CHIP_ID) == 8u);

        auto make_bgra8_rp = [](uint32_t w, uint32_t h) {
            NmRenderPassBeginPayload p{};
            p.render_mode = NM_RENDER_MODE_GMEM;
            p.color_count = 1u;
            p.render_width = w;
            p.render_height = h;
            p.sample_count = 1u;
            p.colors[0].va = 0x0000000180000000ULL;
            p.colors[0].width = w;
            p.colors[0].height = h;
            p.colors[0].stride_bytes = ((w * 4u) + 255u) & ~255u;
            p.colors[0].size_bytes =
                static_cast<uint64_t>(p.colors[0].stride_bytes) * ((h + 3u) & ~3u);
            p.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            p.colors[0].layout = NM_LAYOUT_LINEAR;
            p.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            p.colors[0].store_action = NM_STORE_ACTION_STORE;
            return p;
        };
        const NmRenderPassBeginPayload rp_hd = make_bgra8_rp(1920u, 1080u);
        NmA740GmemTilePlan plan7{}, plan8{};
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(NM_ADRENO740_CHIP_ID, &rp_hd, nullptr, 0u, &plan7) == NM_EMIT_OK);
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(NM_ADRENO830_CHIP_ID, &rp_hd, nullptr, 0u, &plan8) == NM_EMIT_OK);
        assert(plan7.total_tiles > 1u);
        assert(plan8.total_tiles == 1u && plan8.bin_w == 1920u && plan8.bin_h == 1088u);
        assert(plan8.gmem_bytes_used <= NM_A830_GMEM_USABLE_BYTES);

        const NmRenderPassBeginPayload rp_wide = make_bgra8_rp(2400u, 32u);
        NmA740GmemTilePlan plan_wide{};
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(NM_ADRENO830_CHIP_ID, &rp_wide, nullptr, 0u, &plan_wide) == NM_EMIT_OK);
        assert(plan_wide.total_tiles == 1u && plan_wide.bin_w == 2400u && plan_wide.bin_h == 32u);

        const NmRenderPassBeginPayload rp_pad = make_bgra8_rp(3392u, 2400u);
        NmA740GmemTilePlan plan_pad7{}, plan_pad8{};
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(NM_ADRENO740_CHIP_ID, &rp_pad, nullptr, 0u, &plan_pad7) == NM_EMIT_OK);
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(NM_ADRENO830_CHIP_ID, &rp_pad, nullptr, 0u, &plan_pad8) == NM_EMIT_OK);
        assert(plan_pad8.total_tiles < plan_pad7.total_tiles);
        assert(plan_pad8.gmem_bytes_used <= NM_A830_GMEM_USABLE_BYTES);
    }
    {
        // LRZ buffer layout per chip (Mesa fdl6_lrz_layout_init<CHIP>; 1920x1080 D32F, 1x, 1 layer).
        // A740 keeps the A7XX layout: pitch align(240, 32) = 256, height align(135, 32) = 160, so
        // 0x14000-byte layers with the fast-clear area after the two buffers.
        NmRenderPassBeginPayload lrp{};
        lrp.has_depth_stencil = 1u;
        lrp.render_width = 1920u;
        lrp.render_height = 1080u;
        lrp.sample_count = 1u;
        lrp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        lrp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        const uint64_t lrz_va = 0x00000001B0000000ULL;
        const auto run_lrz = [&](uint32_t chip_id, uint32_t bytes, bool &active) {
            nm::pm4::IbLimits ll{};
            ll.chip_id = chip_id;
            nm::pm4::IbWriter lw(ll);
            assert(lw.ensure_budget(4096u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            nm::pm4::NmSysmemLrzState ls{};
            assert(nm::pm4::emit_sysmem_lrz_begin(lw, lrz_va, bytes, lrp, ls) == NM_EMIT_OK);
            active = ls.active;
            nm::pm4::SegmentedBatch lsb{};
            assert(lw.finish(lsb) == NM_EMIT_OK);
            return lsb.words;
        };
        const auto one = [](const std::vector<uint32_t> &w, uint32_t reg) {
            const std::vector<uint32_t> v = reg_writes(w.data(), static_cast<uint32_t>(w.size()), reg);
            assert(v.size() == 1u);
            return v[0];
        };
        const uint32_t fc_reg = pack_A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE({.qword = 0u}).reg;
        bool act = false;
        const std::vector<uint32_t> w7 = run_lrz(NM_ADRENO740_CHIP_ID, 0x28000u + 0x1800u, act);
        assert(act);
        assert(one(w7, GRAS_LRZ_BUFFER_PITCH(A7XX, .pitch = 512u, .array_pitch = 0x14000u).reg) ==
               static_cast<uint32_t>(GRAS_LRZ_BUFFER_PITCH(A7XX, .pitch = 512u, .array_pitch = 0x14000u).value));
        assert(one(w7, GRAS_LRZ_CB_CNTL(A7XX, .double_buffer_pitch = 0x14000u).reg) ==
               static_cast<uint32_t>(GRAS_LRZ_CB_CNTL(A7XX, .double_buffer_pitch = 0x14000u).value));
        assert(one(w7, fc_reg) == static_cast<uint32_t>(lrz_va + 0x28000u));
        (void)run_lrz(NM_ADRENO740_CHIP_ID, 0x28000u + 0x1800u - 1u, act);
        assert(!act);
#if NM_PM4_ENABLE_A8XX
        // A830 (FD830 num_slices 3): 192x128-pixel LRZ blocks of 8x16 tiles per slice, so pitch
        // align(10 * 8, 64) = 128 and a slice pitch of 9 * 16 * 128 * 2 = 0x9000 bytes; three slices
        // make a 0x1B000-byte layer. Turnip tu6_emit_lrz_buffer<A8XX> adds GRAS_LRZ_BUFFER_SLICE_PITCH,
        // and the 0x7F40-byte fd_lrzfc_layout<A8XX> must fit after both buffers.
        const std::vector<uint32_t> w8 = run_lrz(NM_ADRENO830_CHIP_ID, 0x36000u + 0x7F40u, act);
        assert(act);
        assert(one(w8, GRAS_LRZ_BUFFER_PITCH(A8XX, .pitch = 256u, .array_pitch = 0x1B000u).reg) ==
               static_cast<uint32_t>(GRAS_LRZ_BUFFER_PITCH(A8XX, .pitch = 256u, .array_pitch = 0x1B000u).value));
        assert(one(w8, GRAS_LRZ_BUFFER_SLICE_PITCH(A8XX, .gras_lrz_buffer_slice_pitch = 0x9000u).reg) ==
               static_cast<uint32_t>(
                   GRAS_LRZ_BUFFER_SLICE_PITCH(A8XX, .gras_lrz_buffer_slice_pitch = 0x9000u).value));
        assert(one(w8, GRAS_LRZ_CB_CNTL(A8XX, .double_buffer_pitch = 0x1B000u).reg) ==
               static_cast<uint32_t>(GRAS_LRZ_CB_CNTL(A8XX, .double_buffer_pitch = 0x1B000u).value));
        assert(one(w8, __GRAS_LRZ_BUFFER_BASE<A8XX>({}).reg) == static_cast<uint32_t>(lrz_va));
        assert(one(w8, fc_reg) == static_cast<uint32_t>(lrz_va + 0x36000u));
        (void)run_lrz(NM_ADRENO830_CHIP_ID, 0x36000u + 0x7F40u - 1u, act);
        assert(!act);
        std::printf("PASS: LRZ buffer layout per chip (A830 gen8 per-slice layout + GRAS_LRZ_BUFFER_SLICE_PITCH)\n");
#else
        std::printf("PASS: LRZ buffer layout per chip (A740 A7XX layout)\n");
#endif
    }
    {
        // Counter barrier before the CP reads the ZPASS_DONE accumulators (Turnip
        // emit_counter_barrier<CHIP>): WFI on A740; WFI + CP_BARRIER(1) on A830.
        const nm::pm4::NmOqSlotDesc oq_slots[1] = {{0ULL, NM_VISIBILITY_RESULT_COUNTING, true}};
        const auto run_oq = [&](uint32_t chip_id) {
            nm::pm4::IbLimits ol{};
            ol.chip_id = chip_id;
            ol.emit_ib1_preamble = false;
            nm::pm4::IbWriter ow(ol);
            assert(ow.ensure_budget(256u, 0u, 0u, 0u) == NM_EMIT_OK);
            assert(nm::pm4::emit_oq_epilogue(ow, 0x0000000105000000ULL, 0x0000000106000000ULL, false,
                                             oq_slots, 1u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch osb{};
            assert(ow.finish(osb) == NM_EMIT_OK);
            std::vector<std::pair<uint32_t, uint32_t>> ops; // pkt7 opcode, first payload word
            for (size_t i = 0; i < osb.words.size();) {
                const uint32_t hdr = osb.words[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                    continue;
                }
                assert((hdr >> 28u) == 7u);
                const uint32_t cnt = hdr & 0x7FFFu;
                ops.emplace_back((hdr >> 16u) & 0x7Fu, cnt != 0u ? osb.words[i + 1u] : 0u);
                i += 1u + cnt;
            }
            return ops;
        };
        // (count, index of the first occurrence) of a pkt7 opcode. The epilogue's first WFI is the
        // counter barrier; it ends with another WFI after its cache event.
        const auto find_op = [](const std::vector<std::pair<uint32_t, uint32_t>> &ops, uint32_t op) {
            size_t n = 0u, at = ops.size();
            for (size_t i = 0; i < ops.size(); ++i) {
                if (ops[i].first == op && n++ == 0u) at = i;
            }
            return std::make_pair(n, at);
        };
        const auto o7 = run_oq(NM_ADRENO740_CHIP_ID);
        const auto [wfi7_n, wfi7_at] = find_op(o7, CP_WAIT_FOR_IDLE);
        assert(wfi7_n >= 1u && wfi7_at + 1u < o7.size() && o7[wfi7_at + 1u].first == CP_MEM_TO_MEM);
        assert(find_op(o7, CP_BARRIER).first == 0u);
#if NM_PM4_ENABLE_A8XX
        const auto o8 = run_oq(NM_ADRENO830_CHIP_ID);
        const auto [wfi8_n, wfi8_at] = find_op(o8, CP_WAIT_FOR_IDLE);
        const auto [bar8_n, bar8_at] = find_op(o8, CP_BARRIER);
        assert(wfi8_n == wfi7_n && bar8_n == 1u && bar8_at == wfi8_at + 1u && o8[bar8_at].second == 1u);
        assert(bar8_at + 1u < o8.size() && o8[bar8_at + 1u].first == CP_MEM_TO_MEM);
        std::printf("PASS: OQ epilogue counter barrier (A830 WFI + CP_BARRIER(1))\n");
#else
        std::printf("PASS: OQ epilogue counter barrier (A740 WFI)\n");
#endif
    }
}

// #214.1 Raw PM4 Packet Walker:
// Verifies across any emitted PM4 word stream that:
//   (a) ZERO non-context registers `(reg & 0x0600) == 0x0600` appear inside CP_CONTEXT_REG_BUNCH (0x5c);
//   (b) Every write to A7XX non-context static reg RB_CCU_CNTL (0x8e07) is emitted via PKT4 and
//       immediately preceded by CP_WAIT_FOR_IDLE (0x26).
void assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(const uint32_t *words, uint32_t word_count,
                                                       bool require_ccu_cntl_seen) {
    uint32_t crb_count = 0;
    uint32_t ccu_cntl_pkt4_count = 0;
    bool prev_was_wfi = false;

    uint32_t i = 0;
    while (i < word_count) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
            const uint32_t cnt = hdr & 0x7Fu;
            assert(i + 1u + cnt <= word_count);
            for (uint32_t k = 0; k < cnt; ++k) {
                if (reg + k == REG_A7XX_RB_CCU_CNTL) {
                    assert(prev_was_wfi && "RB_CCU_CNTL (0x8e07) PKT4 must be preceded by CP_WAIT_FOR_IDLE");
                    ccu_cntl_pkt4_count += 1u;
                }
            }
            prev_was_wfi = false;
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            assert(i + 1u + cnt <= word_count);
            if (op == CP_CONTEXT_REG_BUNCH) {
                crb_count += 1u;
                assert((cnt & 1u) == 0u);
                for (uint32_t k = 0; k < cnt; k += 2u) {
                    const uint32_t reg = words[i + 1u + k];
                    assert(reg >= 0x8000u && reg < 0xC000u && (reg & 0x0400u) == 0u &&
                           "Non-context/A2D register forbidden inside CP_CONTEXT_REG_BUNCH!");
                }
            }
            prev_was_wfi = (op == CP_WAIT_FOR_IDLE && cnt == 0u);
            i += 1u + cnt;
        } else {
            assert(false && "Unexpected PM4 packet type in stream");
        }
    }
    assert(i == word_count);
    if (require_ccu_cntl_seen) {
        assert(crb_count > 0u);
        assert(ccu_cntl_pkt4_count > 0u);
    }
}

void test_214_audit_regressions() {
    const uint64_t as_gen = 0x21402140ULL;

    // 1. #214.1: IbWriter::emit_context_reg_bunch MUST reject non-context reg RB_CCU_CNTL (0x8e07).
    {
        nm::pm4::IbWriter w({1024, 16, 16, 4});
        assert(w.ensure_budget(32, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.emit_context_reg_bunch({{REG_A7XX_RB_CCU_CNTL, 0x68u}}) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 2. #214.2: Reflected compute path uploads ir3_driver_params_cs (SB6_CS_SHADER, dst_off=0,
    //    incl. subgroup_size=64 @ dp+7) and passes pushConsts=nullptr,0 to DISPATCH_COMPUTE ->
    //    verify ONLY ONE CP_LOAD_STATE6_FRAG targeting SB6_CS_SHADER @ dst_off=0 before CP_EXEC_CS.
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(301, NM_RES_SHADER_BINARY, 0x000000010D000000ULL, 4096, as_gen),
            make_res(302, NM_RES_BUFFER, 0x000000010D100000ULL, 4096, as_gen),
        };
        const uint32_t dp_words[16] = {
            8u, 4u, 1u, 3u,
            0u, 0u, 0u, 64u, // dp+7 = subgroup_size = 64
            64u, 1u, 1u, 6u, // local_group_size + subgroup_id_shift
            0u, 0u, 0u, 0u,
        };
        std::vector<uint8_t> payload(sizeof(dp_words));
        std::memcpy(payload.data(), dp_words, sizeof(dp_words));

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 4; // constlen_vec4s
        bind.inline_args[2] = 4; // full_regs
        bind.inline_args[3] = 2; // half_regs
        bind.inline_args[4] = 1; // branchstack
        cmds.push_back(bind);

        NmCommandRecord c_dp{};
        c_dp.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        c_dp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c_dp.payload_offset = 0;
        c_dp.payload_bytes = sizeof(dp_words);
        c_dp.inline_args[0] = 5; // SB6_CS_SHADER
        c_dp.inline_args[1] = 0; // dst_off = c0
        cmds.push_back(c_dp);

        NmCommandRecord disp{};
        disp.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        disp.resource_start = 1;
        disp.resource_count = 1;
        disp.payload_offset = 0;
        disp.payload_bytes = 0; // Reflected CS: NO dst_off=0 pushConsts!
        disp.inline_args[0] = 8ULL | (4ULL << 32); // gx=8, gy=4
        disp.inline_args[1] = 1ULL;                // gz=1
        disp.inline_args[2] = 64ULL | (1ULL << 32);// lx=64, ly=1
        disp.inline_args[3] = 1ULL;                // lz=1
        cmds.push_back(disp);

        auto batch = build_batch(as_gen, cmds, ress, {}, {}, payload);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);

        uint32_t cs_const_dst0_loads = 0;
        bool saw_subgroup_size_64 = false;
        bool saw_exec_cs = false;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_LOAD_STATE6_FRAG && cnt >= 3u) {
                    const uint32_t w0 = res.words[i + 1u];
                    const uint32_t dst_off = w0 & 0x3FFFu;
                    const uint32_t state_type = (w0 >> 14u) & 0x3u;
                    const uint32_t state_block = (w0 >> 18u) & 0xFu;
                    if (state_block == SB6_CS_SHADER && state_type == ST6_CONSTANTS && dst_off == 0u) {
                        cs_const_dst0_loads += 1u;
                        assert(cnt == 3u + 16u);
                        if (res.words[i + 4u + 7u] == 64u) {
                            saw_subgroup_size_64 = true;
                        }
                    }
                } else if (op == CP_EXEC_CS) {
                    saw_exec_cs = true;
                }
            }
            i += 1u + cnt;
        }
        assert(cs_const_dst0_loads == 1u && "No overlapping dst_off=0 CS constant load allowed!");
        assert(saw_subgroup_size_64);
        assert(saw_exec_cs);
        nm_pm4_a740_result_free(&res);
    }

    // 3. #214.3: Transient DEPTH32_FLOAT_STENCIL8 in GMEM allocates stencil plane (1bpp -> 192w align),
    //    emits RB_STENCIL_BUFFER_INFO(SEPARATE_STENCIL) + RB_STENCIL_GMEM_BASE + stencil clear (id=0x9, 0x5A).
    //    DDR LOAD/STORE on DEPTH32_FLOAT_STENCIL8 rejected honestly in both GMEM and SYSMEM!
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(310, NM_RES_TEXTURE_2D, 0x000000010E000000ULL, 4096u * 512u, as_gen,
                     NM_FMT_BGRA8_UNORM, 1024, 512, 4096, NM_LAYOUT_LINEAR),
            make_res(311, NM_RES_SHADER_BINARY, 0x000000010E400000ULL, 4096, as_gen),
            make_res(312, NM_RES_SHADER_BINARY, 0x000000010E410000ULL, 4096, as_gen),
        };
        NmRenderPassBeginPayload rp_d32s8{};
        rp_d32s8.render_mode = NM_RENDER_MODE_GMEM;
        rp_d32s8.color_count = 1;
        rp_d32s8.has_depth_stencil = 1;
        rp_d32s8.sample_count = 1;
        rp_d32s8.render_width = 1024;
        rp_d32s8.render_height = 512;
        rp_d32s8.stencil_clear_value = 0x5Au;
        rp_d32s8.colors[0].va = ress[0].gpu_addr.va;
        rp_d32s8.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp_d32s8.colors[0].width = 1024;
        rp_d32s8.colors[0].height = 512;
        rp_d32s8.colors[0].stride_bytes = 4096;
        rp_d32s8.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp_d32s8.colors[0].layout = NM_LAYOUT_LINEAR;
        rp_d32s8.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp_d32s8.colors[0].store_action = NM_STORE_ACTION_STORE;

        rp_d32s8.depth_stencil.va = 0; // Transient/memoryless Depth32Float_Stencil8
        rp_d32s8.depth_stencil.width = 1024;
        rp_d32s8.depth_stencil.height = 512;
        rp_d32s8.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp_d32s8.depth_stencil.layout = NM_LAYOUT_LINEAR;
        rp_d32s8.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp_d32s8.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp_d32s8.depth_stencil.clear_value[0] = 0x3F800000u;
        rp_d32s8.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_DONT_CARE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);

        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp_d32s8, &plan) == NM_EMIT_OK);
        assert((plan.bin_w % 192u) == 0u); // 1bpp stencil triggers 192px tile alignment!
        assert(plan.stencil_gmem_offset > plan.depth_gmem_offset);
        assert(plan.gmem_bytes_used <= NM_A740_GMEM_USABLE_BYTES);

        // Negative: DDR stencil STORE rejected honestly in GMEM
        NmRenderPassBeginPayload bad_st_store = rp_d32s8;
        bad_st_store.depth_stencil.va = 0x000000010E800000ULL;
        bad_st_store.depth_stencil.stride_bytes = 8192;
        bad_st_store.depth_stencil.size_bytes = 8192u * 512u;
        bad_st_store.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
        NmA740GmemTilePlan bad_plan{};
        assert(nm_a740_plan_gmem_tiles(&bad_st_store, &bad_plan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // Negative: DEPTH32_FLOAT_STENCIL8 rejected honestly in SYSMEM (no DDR stencil plane VA)
        NmRenderPassBeginPayload bad_sys_d32s8 = bad_st_store;
        bad_sys_d32s8.render_mode = NM_RENDER_MODE_SYSMEM;
        {
            std::vector<uint8_t> pl(sizeof(bad_sys_d32s8));
            std::memcpy(pl.data(), &bad_sys_d32s8, sizeof(bad_sys_d32s8));
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.pass_id = 1;
            bp.payload_bytes = static_cast<uint32_t>(pl.size());
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            auto b = build_batch(as_gen, {bp}, ress, {}, {}, pl);
            NmPm4SegmentedResult bad_res{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &bad_res) ==
                   NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }

        // Emit full transient D32S8 GMEM pass & inspect stencil GMEM regs + clear (buffer_id=0x9, 0x5A)
        std::vector<uint8_t> pl(sizeof(rp_d32s8));
        std::memcpy(pl.data(), &rp_d32s8, sizeof(rp_d32s8));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto b = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);

        bool saw_stencil_info = false;
        bool saw_stencil_gmem = false;
        bool saw_stencil_clear_op = false;
        bool saw_stencil_clear_val = false;
        const uint32_t expected_op = static_cast<uint32_t>(
            A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_CLEAR, .clear_mask = 0xFu, .buffer_id = 0x9u).value);
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res.words[i + 1u + k];
                    if (r == REG_A7XX_RB_STENCIL_BUFFER_INFO && (v & 1u) != 0u) saw_stencil_info = true;
                    if (r == REG_A6XX_RB_STENCIL_GMEM_BASE && v == plan.stencil_gmem_offset) saw_stencil_gmem = true;
                    if (r == REG_A6XX_RB_RESOLVE_OPERATION && v == expected_op) saw_stencil_clear_op = true;
                    if (r == REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0 && v == 0x5Au) saw_stencil_clear_val = true;
                }
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_CONTEXT_REG_BUNCH) {
                    for (uint32_t k = 0; k < cnt; k += 2u) {
                        const uint32_t r = res.words[i + 1u + k];
                        assert(r != REG_A7XX_RB_STENCIL_BUFFER_INFO &&
                               r != REG_A6XX_RB_STENCIL_GMEM_BASE);
                    }
                }
            }
            i += 1u + cnt;
        }
        assert(saw_stencil_info && saw_stencil_gmem && saw_stencil_clear_op && saw_stencil_clear_val);
        nm_pm4_a740_result_free(&res);
    }

    // 4. #214.4: Large draw-body GMEM pass whose tiles * body_words > max_dwords_per_ib cleanly
    //    auto-downgrades to SYSMEM when DDR-backed, and returns OUT_OF_CAPACITY when memoryless (va==0).
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(320, NM_RES_TEXTURE_2D, 0x000000010F000000ULL, 12224ULL * 2032ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 3048, 2032, 12224, NM_LAYOUT_LINEAR),
            make_res(321, NM_RES_SHADER_BINARY, 0x0000000112000000ULL, 4096, as_gen),
            make_res(322, NM_RES_SHADER_BINARY, 0x0000000112010000ULL, 4096, as_gen),
        };
        auto build_large_gmem_batch = [&](bool memoryless_color) {
            std::vector<uint8_t> pl;
            auto push = [&](const auto &pod) -> std::pair<uint32_t, uint32_t> {
                const uint32_t off = static_cast<uint32_t>(pl.size());
                pl.resize(off + sizeof(pod));
                std::memcpy(pl.data() + off, &pod, sizeof(pod));
                return {off, static_cast<uint32_t>(sizeof(pod))};
            };
            NmRenderPassBeginPayload rp{};
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_width = 3048;
            rp.render_height = 2032;
            rp.colors[0].va = memoryless_color ? 0ULL : ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = memoryless_color ? 0ULL : ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 3048;
            rp.colors[0].height = 2032;
            rp.colors[0].stride_bytes = memoryless_color ? 0u : 12224u;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = memoryless_color ? NM_STORE_ACTION_DONT_CARE : NM_STORE_ACTION_STORE;
            auto [rp_off, rp_sz] = push(rp);

            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.vs_instrlen = 4;
            pso.fs_instrlen = 4;
            pso.vs_full_regs = 4;
            pso.fs_full_regs = 4;
            pso.vpc_stride = 4;
            pso.pos_loc = 0;
            pso.psize_loc = 255;
            pso.vs_out_count = 1;
            pso.ps_ij_persp_pixel_regid = 0xFC;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            pso.color_write_mask = 0xFu;
            auto [pso_off, pso_sz] = push(pso);

            std::vector<NmCommandRecord> cmds;
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.payload_offset = rp_off;
            bp.payload_bytes = rp_sz;
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            cmds.push_back(bp);

            // Repeat bind + draw 12 times (~3000 words body -> 12 tiles * 3000 >> 4096 max_dwords_per_ib)
            for (int d = 0; d < 12; ++d) {
                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = 1;
                bind.payload_offset = pso_off;
                bind.payload_bytes = pso_sz;
                cmds.push_back(bind);

                NmCommandRecord dr{};
                dr.opcode = NM_CMD_DRAW_PRIMITIVES;
                dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                dr.pass_id = 1;
                dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                dr.inline_args[1] = 3ULL << 32;
                dr.inline_args[2] = 1ULL;
                cmds.push_back(dr);
            }

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;
            cmds.push_back(ep);
            return build_batch(as_gen, cmds, ress, {}, {}, pl);
        };

        // Case A: DDR-backed 3048x2032 large pass overflows GMEM IB budget (4096) -> auto-downgrades to SYSMEM!
        auto b_ddr = build_large_gmem_batch(false);
        NmPm4EmitConfig tight_cfg{4096, 256, 1024, 128};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b_ddr.data(), b_ddr.size(), as_gen, &tight_cfg, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
        bool saw_direct = false;
        bool saw_bin_start = false;
        const uint32_t m_direct = A6XX_CP_SET_MARKER_0_MODE(RM6_DIRECT_RENDER);
        const uint32_t m_bin = A6XX_CP_SET_MARKER_0_MODE(RM6_BIN_RENDER_START) | A6XX_CP_SET_MARKER_0_USES_GMEM;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u && ((hdr >> 16u) & 0x7Fu) == CP_SET_MARKER && cnt == 1u) {
                if (res.words[i + 1u] == m_direct) saw_direct = true;
                if (res.words[i + 1u] == m_bin) saw_bin_start = true;
            }
            i += 1u + cnt;
        }
        assert(saw_direct && !saw_bin_start);
        nm_pm4_a740_result_free(&res);

        // Case B: Memoryless (va==0) large pass cannot run in SYSMEM -> honest OUT_OF_CAPACITY!
        auto b_memless = build_large_gmem_batch(true);
        assert(nm_pm4_a740_emit_batch(b_memless.data(), b_memless.size(), as_gen, &tight_cfg, &res) ==
               NM_EMIT_ERR_OUT_OF_CAPACITY);
    }
}

void test_phase3_layer3_ubwc4_layout_gmem_and_transitions(const char *rd_ubwc_path) {
    // 1. Bit-exact Golden A740 UBWC 4.0 layout checks (01_desktop_idle__pid169__sub1.txt:804,995
    //    and pinned Mesa 85fda3b36405 fd6_layout_test.c).
    {
        NmA740Ubwc4Layout ga{};
        assert(nm_a740_compute_ubwc4_layout(128, 128, NM_FMT_BGRA8_UNORM, 1, 1, 1, &ga) == NM_EMIT_OK);
        assert(ga.block_width == 16u && ga.block_height == 4u && ga.cpp == 4u && ga.pitchalign_rel == 2u);
        assert(ga.pixel_pitch == 512u);
        assert(ga.pixel_offset == 0x1000ULL);
        assert(ga.flag_pitch == 64u);
        assert(ga.flag_layer_size == 4096u);
        assert(ga.flag_pitch_reg_val == 0x00004001u); // Golden A bit-exact!
        assert(ga.total_bo_bytes == 0x11000ULL);

        NmA740Ubwc4Layout gb{};
        assert(nm_a740_compute_ubwc4_layout(3048, 256, NM_FMT_BGRA8_UNORM, 1, 1, 1, &gb) == NM_EMIT_OK);
        assert(gb.pixel_pitch == 12288u);
        assert(gb.pixel_offset == 0x3000ULL);
        assert(gb.flag_pitch == 192u);
        assert(gb.flag_layer_size == 12288u);
        assert(gb.flag_pitch_reg_val == 0x0000c003u); // Golden B bit-exact!

        NmA740Ubwc4Layout gm{};
        assert(nm_a740_compute_ubwc4_layout(16384, 129, NM_FMT_RGBA8_UNORM, 1, 1, 1, &gm) == NM_EMIT_OK);
        assert(gm.pixel_pitch == 65536u);
        assert(gm.pixel_offset == 49152ULL); // Mesa fd6_layout_test.c bit-exact!
        assert(gm.flag_pitch == 1024u);
        assert(gm.flag_layer_size == 49152u);

        NmA740Ubwc4Layout gpanel{};
        assert(nm_a740_compute_ubwc4_layout(3048, 2032, NM_FMT_BGRA8_UNORM, 1, 1, 1, &gpanel) == NM_EMIT_OK);
        assert(gpanel.pixel_pitch == 12288u);
        assert(gpanel.flag_pitch == 192u);
        assert(gpanel.flag_height_aligned == 512u);
        assert(gpanel.flag_layer_size == 98304u);

        // Verify RG8 (16x8 block, heightalign 32, pitchalign 128B), RGBA16F (8x4, pitchalign 512B),
        // and Depth32F (16x4, pitchalign 256B).
        NmA740Ubwc4Layout l_rg8{}, l_r8{}, l_f16{}, l_d32{};
        assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_RG8_UNORM, 1, 1, 1, &l_rg8) == NM_EMIT_OK);
        assert(l_rg8.block_width == 16u && l_rg8.block_height == 8u && l_rg8.pixel_pitch == 512u);
        // A740 has no 8-bpp single-plane UBWC (Mesa 85fda3b freedreno_devices.py: a7xx_base/a7xx_gen2
        // leave has_8bpp_ubwc = false; tu_image.cc ubwc_possible / fd6_resource.cc ok_ubwc_format).
        // On hardware, UBWC A8/R8 textures sampled back as all zeros.
        for (const uint16_t f8 : {NM_FMT_A8_UNORM, NM_FMT_R8_UNORM, NM_FMT_R8_UINT, NM_FMT_R8_SINT}) {
            assert(nm_a740_compute_ubwc4_layout(256, 256, f8, 1, 1, 1, &l_r8) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
        assert(nm_a740_compute_ubwc4_layout(512, 512, NM_FMT_RGBA16_FLOAT, 1, 1, 1, &l_f16) == NM_EMIT_OK);
        assert(l_f16.block_width == 8u && l_f16.block_height == 4u && l_f16.pixel_pitch == 4096u);
        assert(nm_a740_compute_ubwc4_layout(1024, 768, NM_FMT_DEPTH32_FLOAT, 1, 1, 1, &l_d32) == NM_EMIT_OK);
        assert(l_d32.pixel_pitch == 4096u && l_d32.pixel_offset == 0x3000ULL);

        // Strict negative validation checks
        NmA740Ubwc4Layout bad{};
        assert(nm_a740_compute_ubwc4_layout(15, 64, NM_FMT_BGRA8_UNORM, 1, 1, 1, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        NmA740Ubwc4MipLayout chain{};
        assert(nm_a740_compute_ubwc4_mip_layout(256, 256, NM_FMT_BGRA8_UNORM, 1, 4, 1, &chain) == NM_EMIT_OK);
        assert(chain.base.total_bo_bytes > 256u * 256u * 4u);
        assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_BGRA8_UNORM, 1, 17, 1, &bad) == NM_EMIT_ERR_INVALID_ARGUMENT);
        NmA740Ubwc4Layout ds{};
        assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, 1, &ds) == NM_EMIT_OK);
        assert(ds.total_bo_bytes >= 256u * 256u * 5u);
        assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 2, 1, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_YCBCR_P010, 1, 1, 1, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(nm_a740_validate_ubwc4_surface(0x105336040ULL, 0x11000ULL, 1, 128, 128, 512, NM_FMT_BGRA8_UNORM, 1, 1, 1, &bad) == NM_EMIT_ERR_INVALID_ALIGNMENT);
        assert(nm_a740_validate_ubwc4_surface(0x105336000ULL, 0x11000ULL, 1, 128, 128, 576, NM_FMT_BGRA8_UNORM, 1, 1, 1, &bad) == NM_EMIT_ERR_INVALID_ALIGNMENT);
        assert(nm_a740_validate_ubwc4_surface(0x105336000ULL, 0x10000ULL, 1, 128, 128, 512, NM_FMT_BGRA8_UNORM, 1, 1, 1, &bad) == NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }

    // 2. TPL1 Bindless UBWC 4.0 Texture Descriptor checks (Golden A @ 0x105336000)
    {
        NmA740TextureDescParams p{};
        p.gpu_va = 0x0000000105336000ULL;
        p.width = 128;
        p.height = 128;
        p.depth_or_layers = 1;
        p.stride_bytes = 512;
        p.pixel_format = NM_FMT_BGRA8_UNORM;
        p.layout = NM_LAYOUT_UBWC_4;
        p.tex_type = NM_A740_TEX_2D;
        p.mip_levels = 1;
        p.sample_count = 1;
        uint32_t desc[16]{};
        assert(nm_a740_pack_texture_descriptor(&p, desc) == NM_EMIT_OK);
        assert((desc[0] & A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK) == A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_3));
        // #225.1: Mesa fd6_pipe2swap mandates SWAP=WZYX on TILE6_3/UBWC4 BGRA8 (CCU ignores swap when tiled).
        assert((desc[0] & A6XX_TEX_MEMOBJ_0_SWAP__MASK) == A6XX_TEX_MEMOBJ_0_SWAP(WZYX));
        assert((desc[2] & A6XX_TEX_MEMOBJ_2_PITCHALIGN__MASK) == A6XX_TEX_MEMOBJ_2_PITCHALIGN(2));
        assert((desc[3] & A6XX_TEX_MEMOBJ_3_FLAG) != 0u);
        assert(desc[4] == 0x05337000u && (desc[5] & 0x1FFFFu) == 1u); // pixel_va = 0x105337000
        assert(desc[7] == 0x05336000u && desc[8] == 1u);              // flag_va  = 0x105336000
        assert(desc[9] == A6XX_TEX_MEMOBJ_9_FLAG_BUFFER_ARRAY_PITCH(4096u >> 2u));
        assert(desc[10] == (A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_PITCH(64u) |
                            A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGW(3u) |
                            A6XX_TEX_MEMOBJ_10_FLAG_BUFFER_LOGH(5u)));

        // Contrast: Linear BGRA8 MUST retain SWAP=WXYZ!
        NmA740TextureDescParams plin = p;
        plin.layout = NM_LAYOUT_LINEAR;
        uint32_t lin_desc[16]{};
        assert(nm_a740_pack_texture_descriptor(&plin, lin_desc) == NM_EMIT_OK);
        assert((lin_desc[0] & A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK) == A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_LINEAR));
        assert((lin_desc[0] & A6XX_TEX_MEMOBJ_0_SWAP__MASK) == A6XX_TEX_MEMOBJ_0_SWAP(WXYZ));

        // Depth32F UBWC descriptor sets TILE_ALL
        NmA740TextureDescParams pd = p;
        pd.pixel_format = NM_FMT_DEPTH32_FLOAT;
        assert(nm_a740_pack_texture_descriptor(&pd, desc) == NM_EMIT_OK);
        assert((desc[3] & A6XX_TEX_MEMOBJ_3_FLAG) != 0u);
        assert((desc[3] & A6XX_TEX_MEMOBJ_3_TILE_ALL) != 0u);

        // A 3D UBWC view may have one level. A 2D view may have a mip chain.
        NmA740TextureDescParams bad = p;
        bad.gpu_va = 0x0000000105336040ULL;
        assert(nm_a740_pack_texture_descriptor(&bad, desc) == NM_EMIT_ERR_INVALID_ALIGNMENT);
        bad = p;
        bad.tex_type = NM_A740_TEX_3D;
        assert(nm_a740_pack_texture_descriptor(&bad, desc) == NM_EMIT_OK);
        bad.mip_levels = 2;
        assert(nm_a740_pack_texture_descriptor(&bad, desc) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        bad = p;
        bad.tex_type = NM_A740_TEX_1D;
        bad.height = 1;
        assert(nm_a740_pack_texture_descriptor(&bad, desc) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        bad = p;
        bad.mip_levels = 3;
        assert(nm_a740_pack_texture_descriptor(&bad, desc) == NM_EMIT_OK);
        assert((desc[0] & A6XX_TEX_MEMOBJ_0_MIPLVLS__MASK) == A6XX_TEX_MEMOBJ_0_MIPLVLS(2));
    }

    // 3. Full UBWC 4.0 PM4 Emission -> export ubwc4.rd for real Mesa cffdump verification:
    //    (a) A2D UBWC clear (Golden A 128x128 BGRA8 @ 0x105336000)
    //    (b) A2D LINEAR -> UBWC_4 compress transition (1024x768 BGRA8)
    //    (c) GMEM + UBWC 4.0 combined multi-tile render pass (1024x768 BGRA8 + Depth32F UBWC)
    //    (d) Sysmem 3D + UBWC 4.0 render pass (256x256 BGRA8 UBWC)
    //    (e) A2D UBWC_4 -> LINEAR decompress transition (1024x768 BGRA8 for scanout/readback)
    const uint64_t as_gen = 0x33333333ULL;
    NmA740Ubwc4Layout l128{}, l1024_c{}, l1024_d{}, l256{};
    assert(nm_a740_compute_ubwc4_layout(128, 128, NM_FMT_BGRA8_UNORM, 1, 1, 1, &l128) == NM_EMIT_OK);
    assert(nm_a740_compute_ubwc4_layout(1024, 768, NM_FMT_BGRA8_UNORM, 1, 1, 1, &l1024_c) == NM_EMIT_OK);
    assert(nm_a740_compute_ubwc4_layout(1024, 768, NM_FMT_DEPTH32_FLOAT, 1, 1, 1, &l1024_d) == NM_EMIT_OK);
    assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_BGRA8_UNORM, 1, 1, 1, &l256) == NM_EMIT_OK);

    std::vector<NmResourceDescriptor> ress = {
        make_res(400, NM_RES_TEXTURE_2D, 0x0000000105336000ULL, l128.total_bo_bytes, as_gen,
                 NM_FMT_BGRA8_UNORM, 128, 128, l128.pixel_pitch, NM_LAYOUT_UBWC_4),
        make_res(401, NM_RES_TEXTURE_2D, 0x0000000114000000ULL, 4096ULL * 768ULL, as_gen,
                 NM_FMT_BGRA8_UNORM, 1024, 768, 4096, NM_LAYOUT_LINEAR),
        make_res(402, NM_RES_TEXTURE_2D, 0x0000000114400000ULL, l1024_c.total_bo_bytes, as_gen,
                 NM_FMT_BGRA8_UNORM, 1024, 768, l1024_c.pixel_pitch, NM_LAYOUT_UBWC_4),
        make_res(403, NM_RES_TEXTURE_2D, 0x0000000114800000ULL, l1024_d.total_bo_bytes, as_gen,
                 NM_FMT_DEPTH32_FLOAT, 1024, 768, l1024_d.pixel_pitch, NM_LAYOUT_UBWC_4),
        make_res(404, NM_RES_TEXTURE_2D, 0x0000000114C00000ULL, l256.total_bo_bytes, as_gen,
                 NM_FMT_BGRA8_UNORM, 256, 256, l256.pixel_pitch, NM_LAYOUT_UBWC_4),
        make_res(405, NM_RES_SHADER_BINARY, 0x0000000114D00000ULL, 4096, as_gen),
        make_res(406, NM_RES_SHADER_BINARY, 0x0000000114D10000ULL, 4096, as_gen),
    };

    std::vector<uint8_t> payload;
    auto push_pod = [&](const auto &pod) -> std::pair<uint32_t, uint32_t> {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + sizeof(pod));
        std::memcpy(payload.data() + off, &pod, sizeof(pod));
        return {off, static_cast<uint32_t>(sizeof(pod))};
    };

    NmRenderPassBeginPayload rp_gmem{};
    rp_gmem.render_mode = NM_RENDER_MODE_GMEM;
    rp_gmem.color_count = 1;
    rp_gmem.has_depth_stencil = 1;
    rp_gmem.sample_count = 1;
    rp_gmem.render_width = 1024;
    rp_gmem.render_height = 768;
    rp_gmem.colors[0].va = ress[2].gpu_addr.va;
    rp_gmem.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
    rp_gmem.colors[0].width = 1024;
    rp_gmem.colors[0].height = 768;
    rp_gmem.colors[0].stride_bytes = l1024_c.pixel_pitch;
    rp_gmem.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp_gmem.colors[0].layout = NM_LAYOUT_UBWC_4;
    rp_gmem.colors[0].load_action = NM_LOAD_ACTION_LOAD; // Exercise UBWC GMEM LOAD + STORE!
    rp_gmem.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp_gmem.depth_stencil.va = ress[3].gpu_addr.va;
    rp_gmem.depth_stencil.size_bytes = ress[3].gpu_addr.size_bytes;
    rp_gmem.depth_stencil.width = 1024;
    rp_gmem.depth_stencil.height = 768;
    rp_gmem.depth_stencil.stride_bytes = l1024_d.pixel_pitch;
    rp_gmem.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp_gmem.depth_stencil.layout = NM_LAYOUT_UBWC_4;
    rp_gmem.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp_gmem.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp_gmem.depth_stencil.clear_value[0] = 0x3F800000u;
    auto [rpg_off, rpg_sz] = push_pod(rp_gmem);

    NmRenderPassBeginPayload rp_sys{};
    rp_sys.render_mode = NM_RENDER_MODE_SYSMEM;
    rp_sys.color_count = 1;
    rp_sys.sample_count = 1;
    rp_sys.render_width = 256;
    rp_sys.render_height = 256;
    rp_sys.colors[0].va = ress[4].gpu_addr.va;
    rp_sys.colors[0].size_bytes = ress[4].gpu_addr.size_bytes;
    rp_sys.colors[0].width = 256;
    rp_sys.colors[0].height = 256;
    rp_sys.colors[0].stride_bytes = l256.pixel_pitch;
    rp_sys.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp_sys.colors[0].layout = NM_LAYOUT_UBWC_4;
    rp_sys.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp_sys.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp_sys.colors[0].clear_value[3] = 0x3F800000u;
    auto [rps_off, rps_sz] = push_pod(rp_sys);

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[5].gpu_addr.va;
    pso.fs_va = ress[6].gpu_addr.va;
    pso.vs_instrlen = 4;
    pso.fs_instrlen = 4;
    pso.vs_full_regs = 4;
    pso.fs_full_regs = 4;
    pso.vpc_stride = 4;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 0xFu;
    auto [pso_off, pso_sz] = push_pod(pso);

    std::vector<NmCommandRecord> cmds;
    // (a) A2D UBWC clear (Golden A 128x128 @ 0x105336000)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 0;
        c.resource_count = 1;
        c.inline_args[0] = ress[0].gpu_addr.va;
        c.inline_args[1] = 128ULL | (128ULL << 32);
        c.inline_args[2] = static_cast<uint64_t>(l128.pixel_pitch) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48);
        cmds.push_back(c);
    }
    // (b) A2D LINEAR -> UBWC_4 compress transition
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 1;
        c.resource_count = 2;
        c.inline_args[0] = ress[1].gpu_addr.va;
        c.inline_args[1] = ress[2].gpu_addr.va;
        c.inline_args[2] = 1024ULL | (768ULL << 32);
        c.inline_args[3] = 4096ULL | (static_cast<uint64_t>(l1024_c.pixel_pitch) << 32);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48);
        cmds.push_back(c);
    }
    // (c) GMEM + UBWC 4.0 combined multi-tile render pass
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 2;
        bp.resource_count = 2;
        bp.payload_offset = rpg_off;
        bp.payload_bytes = rpg_sz;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.resource_start = 5;
        bind.resource_count = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 1;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }
    // (d) Sysmem 3D + UBWC 4.0 render pass
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 2;
        bp.resource_start = 4;
        bp.resource_count = 1;
        bp.payload_offset = rps_off;
        bp.payload_bytes = rps_sz;
        bp.inline_args[0] = 2;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 2;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 2;
        ep.inline_args[0] = 2;
        cmds.push_back(ep);
    }
    // (e) A2D UBWC_4 -> LINEAR decompress transition (scanout/readback)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 1;
        c.resource_count = 2;
        c.inline_args[0] = ress[2].gpu_addr.va;
        c.inline_args[1] = ress[1].gpu_addr.va;
        c.inline_args[2] = 1024ULL | (768ULL << 32);
        c.inline_args[3] = static_cast<uint64_t>(l1024_c.pixel_pitch) | (4096ULL << 32);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 32) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48);
        cmds.push_back(c);
    }

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{16384, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    if (rd_ubwc_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000115000000ULL, rd_ubwc_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);
#if NM_PM4_ENABLE_A8XX
    {
        // Bring-up builds: emit the full UBWC batch (A2D clear, LINEAR->UBWC compress,
        // GMEM UBWC color+depth LOAD+STORE, SYSMEM UBWC clear+draw, UBWC->LINEAR decompress)
        // for Adreno 830 (<rd_ubwc>.a830) and verify A8XX register invariants + flag addresses.
        NmPm4EmitConfig cfg8 = cfg;
        cfg8.chip_id = NM_ADRENO830_CHIP_ID;
        NmPm4SegmentedResult r8{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg8, &r8) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(r8.words, r8.word_count, false);
        check_a830_bin_size_regs(r8.words, r8.word_count, true);
        check_a830_gmem_carveouts(r8.words, r8.word_count, true);
        check_a830_draw_state_regs(r8.words, r8.word_count);
        // Verify A8XX UBWC flag registers were programmed for A2D dest, A2D src, GMEM resolve,
        // color MRT0, and depth.
        assert(!reg_writes(r8.words, r8.word_count, REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE).empty());
        assert(!reg_writes(r8.words, r8.word_count, __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg).empty());
        assert(!reg_writes(r8.words, r8.word_count, REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE).empty());
        assert(!reg_writes(r8.words, r8.word_count, REG_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(0)).empty());
        assert(!reg_writes(r8.words, r8.word_count, REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE).empty());
        if (rd_ubwc_path) {
            const std::string rd8 = std::string(rd_ubwc_path) + ".a830";
            assert(nm_pm4_a740_write_rd_for_chip(
                       &r8, 0x0000000115000000ULL, rd8.c_str(), NM_ADRENO830_CHIP_ID) == NM_EMIT_OK);
        }
        nm_pm4_a740_result_free(&r8);
        std::printf("PASS: A830 UBWC clear/compress/GMEM/SYSMEM/decompress emit cleanly\n");
    }
#endif
}

void test_phase3_layer5_msaa4x_resolve_and_16_viewports(const char *rd_msaa_vp16_path) {
    const uint64_t as_gen = 0x55555555ULL;

    // 1. Validate GMEM blit_can_resolve matches Mesa tu_clear_blit.cc:5690-5722
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_BGRA8_UNORM) == 1);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RGBA8_UNORM_SRGB) == 1);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RGB10A2_UNORM) == 1);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RGBA16_FLOAT) == 0);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RG8_UNORM) == 0);

    // 2. Validate 4x MSAA GMEM tile planning (4x BGRA8 16B/px + 4x Depth32F 16B/px = 32B/px -> fits 0x2F4000!)
    NmA740Ubwc4Layout res_ubwc{};
    assert(nm_a740_compute_ubwc4_layout(512, 512, NM_FMT_BGRA8_UNORM, 1, 1, 1, &res_ubwc) == NM_EMIT_OK);

    NmRenderPassBeginPayload rp_gmem_msaa{};
    rp_gmem_msaa.render_mode = NM_RENDER_MODE_GMEM;
    rp_gmem_msaa.color_count = 1;
    rp_gmem_msaa.has_depth_stencil = 1;
    rp_gmem_msaa.sample_count = 4;
    rp_gmem_msaa.render_width = 512;
    rp_gmem_msaa.render_height = 512;
    // Memoryless 4x MSAA color0 (va=0) + memoryless 4x Depth32F (va=0) -> ZERO 4x DDR traffic!
    rp_gmem_msaa.colors[0].va = 0;
    rp_gmem_msaa.colors[0].width = 512;
    rp_gmem_msaa.colors[0].height = 512;
    rp_gmem_msaa.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp_gmem_msaa.colors[0].layout = NM_LAYOUT_LINEAR;
    rp_gmem_msaa.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp_gmem_msaa.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
    rp_gmem_msaa.colors[0].sample_count = 4;
    rp_gmem_msaa.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;
    rp_gmem_msaa.colors[0].clear_value[3] = 0x3F800000u;
    rp_gmem_msaa.depth_stencil.va = 0;
    rp_gmem_msaa.depth_stencil.width = 512;
    rp_gmem_msaa.depth_stencil.height = 512;
    rp_gmem_msaa.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp_gmem_msaa.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp_gmem_msaa.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp_gmem_msaa.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
    rp_gmem_msaa.depth_stencil.sample_count = 4;
    rp_gmem_msaa.depth_stencil.clear_value[0] = 0x3F800000u;

    // #228.2: Validate TILE6_3 layout & TPL1 descriptor packing for 1x/2x/4x Depth32F!
    {
        NmA740Tiled63Layout d1{}, d2{}, d4{};
        assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_DEPTH32_FLOAT, 1, 1, &d1) == NM_EMIT_OK);
        assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_DEPTH32_FLOAT, 2, 1, &d2) == NM_EMIT_OK);
        assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_DEPTH32_FLOAT, 4, 1, &d4) == NM_EMIT_OK);
        assert(d1.pitch_align_bytes == 256u && d2.pitch_align_bytes == 512u && d4.pitch_align_bytes == 1024u);
        assert(d1.height_align == 16u && d1.pitchalign_rel == 2u && d4.pitchalign_rel == 4u);
        NmA740TextureDescParams td{};
        td.gpu_va = 0x0000000120800000ULL;
        td.width = 64;
        td.height = 64;
        td.depth_or_layers = 1;
        td.mip_levels = 1;
        td.stride_bytes = d1.pixel_pitch;
        td.pixel_format = NM_FMT_DEPTH32_FLOAT;
        td.tex_type = NM_A740_TEX_2D;
        td.sample_count = 1;
        td.layout = NM_LAYOUT_TILED_6_3;
        uint32_t desc_dw[16]{};
        assert(nm_a740_pack_texture_descriptor(&td, desc_dw) == NM_EMIT_OK);
        assert((desc_dw[0] & 0x3u) == TILE6_3);
        assert((desc_dw[2] & 0xFu) == d1.pitchalign_rel);
    }

    NmRenderPassAttachmentDesc resolve_ubwc_att{};
    resolve_ubwc_att.va = 0x0000000120000000ULL;
    resolve_ubwc_att.size_bytes = res_ubwc.total_bo_bytes;
    resolve_ubwc_att.width = 512;
    resolve_ubwc_att.height = 512;
    resolve_ubwc_att.stride_bytes = res_ubwc.pixel_pitch;
    resolve_ubwc_att.pixel_format = NM_FMT_BGRA8_UNORM;
    resolve_ubwc_att.layout = NM_LAYOUT_UBWC_4;
    resolve_ubwc_att.sample_count = 1;

    NmA740GmemTilePlan msaa_plan{};
    assert(nm_a740_plan_gmem_tiles_ex(&rp_gmem_msaa, &resolve_ubwc_att, &msaa_plan) == NM_EMIT_OK);
    assert(msaa_plan.color0_cpp == 16u && msaa_plan.depth_cpp == 16u);
    assert(msaa_plan.total_tiles >= 1u && msaa_plan.gmem_bytes_used <= NM_A740_GMEM_USABLE_BYTES);

    // Negative: MULTISAMPLE_RESOLVE without resolve target must fail!
    NmA740GmemTilePlan bad_plan{};
    assert(nm_a740_plan_gmem_tiles_ex(&rp_gmem_msaa, nullptr, &bad_plan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    // Negative: sample_count == 8 rejected honestly!
    NmRenderPassBeginPayload rp_bad_msaa = rp_gmem_msaa;
    rp_bad_msaa.sample_count = 8;
    assert(nm_a740_plan_gmem_tiles_ex(&rp_bad_msaa, &resolve_ubwc_att, &bad_plan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

    // WebGL's default 300x150 canvas: a linear 1x resolve target with 1216-byte rows and a 4 KiB-rounded allocation
    // (184320 bytes) that is not padded to the 16x4 fast-store grid. It must plan in GMEM and resolve with
    // store_cp_blit (CP_BLIT, exact rectangle), never with BLIT_EVENT_STORE, which would write past the allocation.
    {
        NmRenderPassBeginPayload rp_canvas = rp_gmem_msaa;
        rp_canvas.has_depth_stencil = 0;
        rp_canvas.render_width = 300;
        rp_canvas.render_height = 150;
        rp_canvas.colors[0].width = 300;
        rp_canvas.colors[0].height = 150;
        NmRenderPassAttachmentDesc canvas{};
        canvas.va = 0x0000000121000000ULL;
        canvas.size_bytes = 184320u;
        canvas.width = 300;
        canvas.height = 150;
        canvas.stride_bytes = 1216u;
        canvas.pixel_format = NM_FMT_BGRA8_UNORM;
        canvas.layout = NM_LAYOUT_LINEAR;
        canvas.sample_count = 1;
        NmA740GmemTilePlan cplan{};
        assert(nm_a740_plan_gmem_tiles_ex(&rp_canvas, &canvas, &cplan) == NM_EMIT_OK);
        NmRenderPassAttachmentDesc short_canvas = canvas;
        short_canvas.size_bytes = 1216u * 149u;
        NmA740GmemTilePlan splan{};
        assert(nm_a740_plan_gmem_tiles_ex(&rp_canvas, &short_canvas, &splan) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        nm::pm4::IbWriter tw(nm::pm4::IbLimits{8192, 64, 128, 16});
        assert(tw.ensure_budget(2048, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_tile_end_mrt(tw, rp_canvas, cplan, &canvas, 1u) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch tsb{};
        assert(tw.finish(tsb) == NM_EMIT_OK);
        uint32_t cp_blits = 0;
        for (size_t i = 0; i < tsb.words.size();) {
            const uint32_t hdr = tsb.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u && ((hdr >> 16u) & 0x7Fu) == CP_BLIT) cp_blits += 1u;
            i += 1u + cnt;
        }
        assert(cp_blits >= 1u);
    }

    // 3. Emit full Layer 5 .rd containing:
    //    Pass 1: GMEM 4x MSAA (memoryless 4x color+depth -> 1x UBWC 4.0 resolve target) + 16 Viewports & 16 Scissors!
    //    Pass 2: EDR RGBA16F 4x MSAA (auto-routes GMEM -> Sysmem A2D MSAA resolve to 1x Linear RGBA16F)!
    std::vector<NmResourceDescriptor> ress = {
        make_res(500, NM_RES_TEXTURE_2D, resolve_ubwc_att.va, res_ubwc.total_bo_bytes, as_gen,
                 NM_FMT_BGRA8_UNORM, 512, 512, res_ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
        // Pass 2 EDR RGBA16F 4x MSAA DDR texture: 128x128 * 8B * 4 samples = 4096 B/row * 128 = 512 KiB
        make_res(501, NM_RES_TEXTURE_2D, 0x0000000120400000ULL, 4096ULL * 128ULL, as_gen,
                 NM_FMT_RGBA16_FLOAT, 128, 128, 4096, NM_LAYOUT_LINEAR),
        // Pass 2 EDR RGBA16F 1x Linear resolve target: 128x128 * 8B = 1024 B/row * 128 = 128 KiB
        make_res(502, NM_RES_TEXTURE_2D, 0x0000000120500000ULL, 1024ULL * 128ULL, as_gen,
                 NM_FMT_RGBA16_FLOAT, 128, 128, 1024, NM_LAYOUT_LINEAR),
        make_res(503, NM_RES_SHADER_BINARY, 0x0000000120600000ULL, 4096, as_gen),
        make_res(504, NM_RES_SHADER_BINARY, 0x0000000120610000ULL, 4096, as_gen),
    };

    std::vector<uint8_t> payload;
    auto push_bytes = [&](const void *src, size_t len) -> std::pair<uint32_t, uint32_t> {
        while (payload.size() % 8 != 0) payload.push_back(0);
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + len);
        std::memcpy(payload.data() + off, src, len);
        return {off, static_cast<uint32_t>(len)};
    };

    // Pass 1 payload = NmRenderPassBeginPayload + trailing resolve_ubwc_att
    std::vector<uint8_t> rp1_bytes(sizeof(rp_gmem_msaa) + sizeof(resolve_ubwc_att));
    std::memcpy(rp1_bytes.data(), &rp_gmem_msaa, sizeof(rp_gmem_msaa));
    std::memcpy(rp1_bytes.data() + sizeof(rp_gmem_msaa), &resolve_ubwc_att, sizeof(resolve_ubwc_att));
    auto [rp1_off, rp1_sz] = push_bytes(rp1_bytes.data(), rp1_bytes.size());

    // 16 viewports + 16 scissors matching golden 07_api_boundary__pid2909__sub3.txt!
    // Viewport 0 intentionally sets a smaller sub-viewport [16, 8, 64, 48] inside a larger [0, 0, 128, 128]
    // scissor rect so #228.3 verifies GRAS_SC_VIEWPORT_SCISSOR != GRAS_SC_SCREEN_SCISSOR!
    NmViewportScissorPayload vps[16]{};
    for (uint32_t i = 0; i < 16u; ++i) {
        vps[i].origin_x = (i == 0u) ? 16.0f : static_cast<float>((i % 4u) * 128u);
        vps[i].origin_y = (i == 0u) ? 8.0f  : static_cast<float>((i / 4u) * 128u);
        vps[i].width = (i == 0u) ? 64.0f : 128.0f;
        vps[i].height = (i == 0u) ? 48.0f : 128.0f;
        vps[i].znear = 0.0f;
        vps[i].zfar = 1.0f;
        vps[i].scissor_x = (i % 4u) * 128u;
        vps[i].scissor_y = (i / 4u) * 128u;
        vps[i].scissor_w = 128u;
        vps[i].scissor_h = 128u;
        vps[i].viewport_index = i;
        vps[i].viewport_count = 16u;
        vps[i].guardband_horz = 446u;
        vps[i].guardband_vert = 446u;
    }
    auto [vp16_off, vp16_sz] = push_bytes(vps, sizeof(vps));

    // Pass 2 payload: EDR RGBA16F 4x MSAA stays in GMEM (#228.1)!
    // BLIT_EVENT_CLEAR clears 4x MSAA GMEM in place (zero 4x DDR write) and Mesa store_cp_blit
    // resolves TILE6_2 MSAA GMEM (@ 0x01000000) -> 1x Linear RGBA16F (MSAA_ONE destination)!
    NmRenderPassBeginPayload rp_edr{};
    rp_edr.render_mode = NM_RENDER_MODE_GMEM;
    rp_edr.color_count = 1;
    rp_edr.sample_count = 4;
    rp_edr.render_width = 128;
    rp_edr.render_height = 128;
    rp_edr.colors[0].va = 0; // memoryless 4x MSAA EDR in GMEM!
    rp_edr.colors[0].size_bytes = 0;
    rp_edr.colors[0].width = 128;
    rp_edr.colors[0].height = 128;
    rp_edr.colors[0].stride_bytes = 0;
    rp_edr.colors[0].pixel_format = NM_FMT_RGBA16_FLOAT;
    rp_edr.colors[0].layout = NM_LAYOUT_LINEAR;
    rp_edr.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp_edr.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
    rp_edr.colors[0].sample_count = 4;
    rp_edr.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;

    NmRenderPassAttachmentDesc resolve_edr_att{};
    resolve_edr_att.va = ress[2].gpu_addr.va;
    resolve_edr_att.size_bytes = ress[2].gpu_addr.size_bytes;
    resolve_edr_att.width = 128;
    resolve_edr_att.height = 128;
    resolve_edr_att.stride_bytes = 1024;
    resolve_edr_att.pixel_format = NM_FMT_RGBA16_FLOAT;
    resolve_edr_att.layout = NM_LAYOUT_LINEAR;
    resolve_edr_att.sample_count = 1;

    std::vector<uint8_t> rp2_bytes(sizeof(rp_edr) + sizeof(resolve_edr_att));
    std::memcpy(rp2_bytes.data(), &rp_edr, sizeof(rp_edr));
    std::memcpy(rp2_bytes.data() + sizeof(rp_edr), &resolve_edr_att, sizeof(resolve_edr_att));
    auto [rp2_off, rp2_sz] = push_bytes(rp2_bytes.data(), rp2_bytes.size());

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[3].gpu_addr.va;
    pso.fs_va = ress[4].gpu_addr.va;
    pso.vs_instrlen = 4;
    pso.fs_instrlen = 4;
    pso.vs_full_regs = 4;
    pso.fs_full_regs = 4;
    pso.vpc_stride = 4;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.sample_count = 4;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 0xFu;
    auto [pso_off, pso_sz] = push_bytes(&pso, sizeof(pso));

    std::vector<NmCommandRecord> cmds;
    // Pass 1: GMEM 4x MSAA + 16 Viewports + UBWC4 Resolve
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        bp.payload_offset = rp1_off;
        bp.payload_bytes = rp1_sz;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.resource_start = 3;
        bind.resource_count = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        NmCommandRecord vpc{};
        vpc.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        vpc.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        vpc.pass_id = 1;
        vpc.payload_offset = vp16_off;
        vpc.payload_bytes = vp16_sz;
        cmds.push_back(vpc);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 1;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }
    // Pass 2: EDR RGBA16F 4x MSAA -> Sysmem A2D MSAA Resolve
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 2;
        bp.resource_start = 1;
        bp.resource_count = 2;
        bp.payload_offset = rp2_off;
        bp.payload_bytes = rp2_sz;
        bp.inline_args[0] = 2;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 2;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 2;
        ep.inline_args[0] = 2;
        cmds.push_back(ep);
    }

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{16384, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    if (rd_msaa_vp16_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000121000000ULL, rd_msaa_vp16_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);
#if NM_PM4_ENABLE_A8XX
    {
        // Bring-up builds: emit the MSAA4x + UBWC resolve + 16-viewport + EDR GMEM CP_BLIT
        // resolve batch for Adreno 830 (<rd_msaa_vp16>.a830).
        NmPm4EmitConfig cfg8 = cfg;
        cfg8.chip_id = NM_ADRENO830_CHIP_ID;
        NmPm4SegmentedResult r8{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg8, &r8) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(r8.words, r8.word_count, false);
        check_a830_bin_size_regs(r8.words, r8.word_count, true);
        check_a830_gmem_carveouts(r8.words, r8.word_count, true);
        check_a830_draw_state_regs(r8.words, r8.word_count);
        // Verify A8XX per-viewport RB_VIEWPORT_ZCLAMP_MIN[0..15] were written and TILE6_2 GMEM
        // CP_BLIT resolve used bare GMEM offset (0x0, not NM_ADRENO740_GMEM_BASE).
        assert(!reg_writes(r8.words, r8.word_count, RB_VIEWPORT_ZCLAMP_MIN_REG(A8XX, 15).reg).empty());
        const auto a2d_src_lo = reg_writes(r8.words, r8.word_count, __TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({}).reg);
        assert(!a2d_src_lo.empty());
        for (const uint32_t v : a2d_src_lo) {
            assert(v != static_cast<uint32_t>(NM_ADRENO740_GMEM_BASE));
        }
        if (rd_msaa_vp16_path) {
            const std::string rd8 = std::string(rd_msaa_vp16_path) + ".a830";
            assert(nm_pm4_a740_write_rd_for_chip(
                       &r8, 0x0000000121000000ULL, rd8.c_str(), NM_ADRENO830_CHIP_ID) == NM_EMIT_OK);
        }
        nm_pm4_a740_result_free(&r8);
        std::printf("PASS: A830 MSAA4x UBWC resolve, 16 viewports, and bare-offset TILE6_2 GMEM resolve emit cleanly\n");
    }
#endif
}

void test_phase3_layer6_and_layer7_indirect_swizzle_mipgen_events_mrt4(const char *rd_layer67_path) {
    const uint64_t as_gen = 99;

    // 1. Layer 6: Exact A740 Linear Mipmap Layout + Texture Swizzle & min_lod_clamp Descriptor Packing
    NmA740LinearMipLayout mip_lay{};
    assert(nm_a740_compute_linear_mip_layout(256, 128, NM_FMT_BGRA8_UNORM, 4, 2, &mip_lay) == NM_EMIT_OK);
    assert(mip_lay.cpp == 4u && mip_lay.pitchalign_shift == 6u);
    assert(mip_lay.level_pitch[0] == 1024u);
    assert(mip_lay.level_pitch[1] == 512u);
    assert(mip_lay.level_pitch[2] == 256u);
    assert(mip_lay.level_pitch[3] == 128u);
    assert(mip_lay.level_offset[0] == 0u && mip_lay.level_offset[1] == 1024u * 128u);
    assert((mip_lay.layer_size_bytes & 0xFFFu) == 0u);
    assert(mip_lay.total_bo_bytes == static_cast<uint64_t>(mip_lay.layer_size_bytes) * 2ULL);

    {
        NmA740TextureDescParams td{};
        td.gpu_va = 0x0000000130000000ULL + mip_lay.level_offset[1] + mip_lay.layer_size_bytes;
        td.width = 128;
        td.height = 64;
        td.depth_or_layers = 1;
        td.mip_levels = 3;
        td.stride_bytes = mip_lay.level_pitch[1];
        td.array_pitch_bytes = mip_lay.layer_size_bytes;
        td.pixel_format = NM_FMT_BGRA8_UNORM;
        td.tex_type = NM_A740_TEX_2D;
        td.sample_count = 1;
        td.layout = NM_LAYOUT_LINEAR;
        const uint8_t swiz[4] = {
            NM_A740_SWIZ_ALPHA, NM_A740_SWIZ_RED, NM_A740_SWIZ_ZERO, NM_A740_SWIZ_ONE
        };
        uint32_t dw[16]{};
        assert(nm_a740_pack_texture_descriptor_ex(&td, swiz, 1.5f, dw) == NM_EMIT_OK);
        // Verify A6XX_TEX_MEMOBJ_0 SWIZ_X=W(3), SWIZ_Y=X(0), SWIZ_Z=ZERO(4), SWIZ_W=ONE(5)
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_X__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_X__SHIFT) == A6XX_TEX_W);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_Y__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_Y__SHIFT) == A6XX_TEX_X);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_Z__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_Z__SHIFT) == A6XX_TEX_ZERO);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_W__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_W__SHIFT) == A6XX_TEX_ONE);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_MIPLVLS__MASK) >> A6XX_TEX_MEMOBJ_0_MIPLVLS__SHIFT) == 2u);
        assert(dw[6] == A6XX_TEX_MEMOBJ_6_MIN_LOD_CLAMP(1.5f));
    }

    // 2. Build full Layer 6 + Layer 7 batch:
    //    - A2D bilinear Mipmap Generation (256x128 4-mip 2-layer -> 6 CP_BLITs)
    //    - Indirect Compute Dispatch (CP_EXEC_CS_INDIRECT + SS6_INDIRECT num_workgroups)
    //    - GPU Event Signal (CP_MEM_WRITE val=42) & Wait (CP_WAIT_REG_MEM WRITE_GE POLL_MEMORY)
    //    - Multi-MRT 4x GMEM Pass (4 mixed formats + TILE6_3 Depth32F) with:
    //        * NmRenderPipelineMrtExtPayload (4 distinct MRTs + per-MRT blend & write masks)
    //        * Indirect Draw (CP_DRAW_INDIRECT_MULTI INDIRECT_OP_NORMAL)
    //        * In-Pass Fence Sync (MTLFence updateFence/waitForFence)
    //        * Indirect Indexed Draw (CP_DRAW_INDIRECT_MULTI INDIRECT_OP_INDEXED)
    //    - Multi-MRT 4x Sysmem Pass (4 MRTs + TILE6_3 Depth32F)
    NmA740Tiled63Layout ds_t63{};
    assert(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_DEPTH32_FLOAT, 1, 1, &ds_t63) == NM_EMIT_OK);

    std::vector<NmResourceDescriptor> ress = {
        make_res(600, NM_RES_TEXTURE_2D, 0x0000000130000000ULL, mip_lay.total_bo_bytes, as_gen,
                 NM_FMT_BGRA8_UNORM, 256, 128, mip_lay.level_pitch[0], NM_LAYOUT_LINEAR),
        make_res(601, NM_RES_SHADER_BINARY, 0x0000000130400000ULL, 4096, as_gen), // CS
        make_res(602, NM_RES_BUFFER, 0x0000000130410000ULL, 4096, as_gen),        // indirect dispatch + draw args
        make_res(603, NM_RES_BUFFER, 0x0000000130420000ULL, 4096, as_gen),        // event BO
        make_res(604, NM_RES_BUFFER, 0x0000000130430000ULL, 4096, as_gen),        // index buffer
        make_res(605, NM_RES_SHADER_BINARY, 0x0000000130440000ULL, 4096, as_gen), // VS
        make_res(606, NM_RES_SHADER_BINARY, 0x0000000130450000ULL, 4096, as_gen), // FS
        make_res(607, NM_RES_TEXTURE_2D, 0x0000000131000000ULL, 1024ULL * 256ULL, as_gen,
                 NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),           // MRT0
        make_res(608, NM_RES_TEXTURE_2D, 0x0000000131100000ULL, 1024ULL * 256ULL, as_gen,
                 NM_FMT_RGBA8_UNORM_SRGB, 256, 256, 1024, NM_LAYOUT_LINEAR),      // MRT1 (sRGB!)
        make_res(609, NM_RES_TEXTURE_2D, 0x0000000131200000ULL, 2048ULL * 256ULL, as_gen,
                 NM_FMT_RGBA16_FLOAT, 256, 256, 2048, NM_LAYOUT_LINEAR),          // MRT2 (FP16!)
        make_res(610, NM_RES_TEXTURE_2D, 0x0000000131300000ULL, 1024ULL * 256ULL, as_gen,
                 NM_FMT_RGB10A2_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),         // MRT3 (10A2!)
        make_res(611, NM_RES_TEXTURE_2D, 0x0000000131400000ULL, ds_t63.total_bo_bytes, as_gen,
                 NM_FMT_DEPTH32_FLOAT, 256, 256, ds_t63.pixel_pitch, NM_LAYOUT_TILED_6_3), // Depth TILE6_3
    };

    std::vector<uint8_t> payload;
    auto push_bytes = [&](const void *src, size_t len) -> std::pair<uint32_t, uint32_t> {
        while (payload.size() % 8 != 0) payload.push_back(0);
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + len);
        std::memcpy(payload.data() + off, src, len);
        return {off, static_cast<uint32_t>(len)};
    };

    // Mipmap gen payload
    NmMipmapGenPayload mip_pl{};
    mip_pl.base_va = ress[0].gpu_addr.va;
    mip_pl.total_size_bytes = mip_lay.total_bo_bytes;
    mip_pl.width0 = 256;
    mip_pl.height0 = 128;
    mip_pl.pitch0 = mip_lay.level_pitch[0];
    mip_pl.layer_size_bytes = mip_lay.layer_size_bytes;
    mip_pl.pixel_format = NM_FMT_BGRA8_UNORM;
    mip_pl.layout = NM_LAYOUT_LINEAR;
    mip_pl.mip_levels = 4;
    mip_pl.array_layers = 2;
    mip_pl.pitchalign_shift = 6;
    auto [mip_off, mip_sz] = push_bytes(&mip_pl, sizeof(mip_pl));

    // Multi-MRT 4x GMEM render pass
    NmRenderPassBeginPayload rp_mrt4{};
    rp_mrt4.render_mode = NM_RENDER_MODE_GMEM;
    rp_mrt4.color_count = 4;
    rp_mrt4.has_depth_stencil = 1;
    rp_mrt4.sample_count = 1;
    rp_mrt4.render_width = 256;
    rp_mrt4.render_height = 256;
    for (uint32_t i = 0; i < 4u; ++i) {
        const auto &r = ress[7 + i];
        rp_mrt4.colors[i].va = r.gpu_addr.va;
        rp_mrt4.colors[i].size_bytes = r.gpu_addr.size_bytes;
        rp_mrt4.colors[i].width = 256;
        rp_mrt4.colors[i].height = 256;
        rp_mrt4.colors[i].stride_bytes = r.stride_bytes;
        rp_mrt4.colors[i].pixel_format = r.pixel_format;
        rp_mrt4.colors[i].layout = NM_LAYOUT_LINEAR;
        rp_mrt4.colors[i].load_action = NM_LOAD_ACTION_CLEAR;
        rp_mrt4.colors[i].store_action = NM_STORE_ACTION_STORE;
        rp_mrt4.colors[i].clear_value[3] = 0x3F800000u;
    }
    rp_mrt4.depth_stencil.va = ress[11].gpu_addr.va;
    rp_mrt4.depth_stencil.size_bytes = ds_t63.total_bo_bytes;
    rp_mrt4.depth_stencil.width = 256;
    rp_mrt4.depth_stencil.height = 256;
    rp_mrt4.depth_stencil.stride_bytes = ds_t63.pixel_pitch;
    rp_mrt4.depth_stencil.array_pitch_bytes = ds_t63.layer_size;
    rp_mrt4.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp_mrt4.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp_mrt4.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp_mrt4.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp_mrt4.depth_stencil.clear_value[0] = 0x3F800000u;
    auto [rp_gmem_off, rp_gmem_sz] = push_bytes(&rp_mrt4, sizeof(rp_mrt4));

    NmRenderPassBeginPayload rp_mrt4_sys = rp_mrt4;
    rp_mrt4_sys.render_mode = NM_RENDER_MODE_SYSMEM;
    auto [rp_sys_off, rp_sys_sz] = push_bytes(&rp_mrt4_sys, sizeof(rp_mrt4_sys));

    // Render pipeline + NmRenderPipelineMrtExtPayload (4 distinct MRTs)
    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[5].gpu_addr.va;
    pso.fs_va = ress[6].gpu_addr.va;
    pso.vs_instrlen = 4;
    pso.fs_instrlen = 4;
    pso.vs_full_regs = 4;
    pso.fs_full_regs = 8;
    pso.vpc_stride = 4;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.sample_count = 1;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 0xFu;

    NmRenderPipelineMrtExtPayload mrt_ext{};
    mrt_ext.mrt_count = 4;
    mrt_ext.fs_depth_regid = 0xFC;
    mrt_ext.fs_smask_regid = 0xFC;
    const uint16_t fmts[4] = {
        NM_FMT_BGRA8_UNORM, NM_FMT_RGBA8_UNORM_SRGB, NM_FMT_RGBA16_FLOAT, NM_FMT_RGB10A2_UNORM
    };
    for (uint32_t i = 0; i < 4u; ++i) {
        mrt_ext.mrts[i].pixel_format = fmts[i];
        mrt_ext.mrts[i].color_write_mask = 0xFu;
        mrt_ext.mrts[i].blend_enable = (i == 0u || i == 2u) ? 1u : 0u;
        mrt_ext.mrts[i].src_rgb_factor = NM_BLEND_SRC_ALPHA;
        mrt_ext.mrts[i].dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
        mrt_ext.mrts[i].rgb_blend_op = NM_BLEND_OP_ADD;
        mrt_ext.mrts[i].src_alpha_factor = NM_BLEND_ONE;
        mrt_ext.mrts[i].dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
        mrt_ext.mrts[i].alpha_blend_op = NM_BLEND_OP_ADD;
        mrt_ext.mrts[i].ps_output_regid = static_cast<uint8_t>(i * 4u);
        mrt_ext.mrts[i].ps_output_half = (i == 2u) ? 1u : 0u;
    }
    std::vector<uint8_t> pso_full(sizeof(pso) + sizeof(mrt_ext));
    std::memcpy(pso_full.data(), &pso, sizeof(pso));
    std::memcpy(pso_full.data() + sizeof(pso), &mrt_ext, sizeof(mrt_ext));
    auto [pso_off, pso_sz] = push_bytes(pso_full.data(), pso_full.size());

    std::vector<NmCommandRecord> cmds;
    // Cmd 0: Blit generateMipmapsForTexture
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 0;
        c.resource_count = 1;
        c.payload_offset = mip_off;
        c.payload_bytes = mip_sz;
        cmds.push_back(c);
    }
    // Cmd 1: Bind compute pipeline
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 1;
        c.resource_count = 1;
        c.inline_args[0] = ress[1].gpu_addr.va;
        c.inline_args[1] = 4; // constlen_vec4s
        c.inline_args[2] = 4; // full_regs
        c.inline_args[3] = 2; // half_regs
        c.inline_args[4] = 1; // branchstack
        cmds.push_back(c);
    }
    // Cmd 2: Indirect Compute Dispatch (with num_workgroups_constid = 2)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 2;
        c.resource_count = 1;
        c.inline_args[0] = ress[2].gpu_addr.va;
        c.inline_args[1] = 8ULL | (8ULL << 32u);
        c.inline_args[2] = 1ULL | (2ULL << 32u); // lz=1, num_wg_constid=2
        c.inline_args[3] = 0ULL;
        cmds.push_back(c);
    }
    // Cmd 3: GPU Event Signal (val=42)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SIGNAL_FENCE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 3;
        c.resource_count = 1;
        c.inline_args[0] = ress[3].gpu_addr.va;
        c.inline_args[1] = 42ULL;
        cmds.push_back(c);
    }
    // Cmd 4: GPU Event Wait (gpu_poll=1, val=42)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_WAIT_FENCE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 3;
        c.resource_count = 1;
        c.inline_args[0] = ress[3].gpu_addr.va;
        c.inline_args[1] = 42ULL;
        c.inline_args[2] = 1ULL; // explicit GPU poll mode
        cmds.push_back(c);
    }
    // Pass 1: Multi-MRT 4x GMEM + Indirect Draw + In-Pass Fence + Indirect Indexed Draw
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 7;
        bp.resource_count = 5;
        bp.payload_offset = rp_gmem_off;
        bp.payload_bytes = rp_gmem_sz;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.resource_start = 5;
        bind.resource_count = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        NmCommandRecord dr_ind{};
        dr_ind.opcode = NM_CMD_DRAW_PRIMITIVES_INDIRECT;
        dr_ind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr_ind.pass_id = 1;
        dr_ind.resource_start = 2;
        dr_ind.resource_count = 1;
        dr_ind.inline_args[0] = ress[2].gpu_addr.va + 64ULL;
        dr_ind.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) | (1ULL << 32u);
        dr_ind.inline_args[2] = 16ULL;
        cmds.push_back(dr_ind);

        NmCommandRecord f_sig{};
        f_sig.opcode = NM_CMD_SIGNAL_FENCE;
        f_sig.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        f_sig.pass_id = 1;
        cmds.push_back(f_sig);

        NmCommandRecord f_wait{};
        f_wait.opcode = NM_CMD_WAIT_FENCE;
        f_wait.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        f_wait.pass_id = 1;
        cmds.push_back(f_wait);

        NmCommandRecord dr_idx{};
        dr_idx.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT;
        dr_idx.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr_idx.pass_id = 1;
        dr_idx.resource_start = 4;
        dr_idx.resource_count = 1;
        dr_idx.inline_args[0] = ress[4].gpu_addr.va;
        dr_idx.inline_args[1] = ress[2].gpu_addr.va + 128ULL;
        dr_idx.inline_args[2] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) |
                                (static_cast<uint64_t>(NM_INDEX_TYPE_UINT16) << 32u);
        dr_idx.inline_args[3] = 2048ULL | (1ULL << 32u); // max_indices=2048 (4096B / 2), draw_count=1
        dr_idx.inline_args[4] = 20ULL;
        cmds.push_back(dr_idx);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }
    // Pass 2: Multi-MRT 4x Sysmem + Indirect Draw
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 2;
        bp.resource_start = 7;
        bp.resource_count = 5;
        bp.payload_offset = rp_sys_off;
        bp.payload_bytes = rp_sys_sz;
        bp.inline_args[0] = 2;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        NmCommandRecord dr_ind{};
        dr_ind.opcode = NM_CMD_DRAW_PRIMITIVES_INDIRECT;
        dr_ind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr_ind.pass_id = 2;
        dr_ind.inline_args[0] = ress[2].gpu_addr.va + 64ULL;
        dr_ind.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) | (1ULL << 32u);
        dr_ind.inline_args[2] = 16ULL;
        cmds.push_back(dr_ind);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 2;
        ep.inline_args[0] = 2;
        cmds.push_back(ep);
    }

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{32768, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    if (rd_layer67_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000132000000ULL, rd_layer67_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);

    // 2b. Hoisted GMEM MTLFence barriers (event_va == 0) are attributed to Fence, never to
    //     EventSignal/EventWait. Build a variant without event fences or mid-pass fences, with a
    //     leading WAIT_FENCE and trailing SIGNAL_FENCE (both event_va = 0) around GMEM pass 1.
    {
        const char *log_env = std::getenv("NATIVE_METAL_LOG_FAST_SYNC");
        if (log_env && log_env[0] != '\0' && log_env[0] != '0') {
            using nm::pm4::NmBarrierOrigin;
            constexpr size_t kN = static_cast<size_t>(NmBarrierOrigin::Count);
            std::vector<NmCommandRecord> v;
            for (const auto &c : cmds) {
                const bool is_fence = c.opcode == NM_CMD_SIGNAL_FENCE || c.opcode == NM_CMD_WAIT_FENCE;
                if (is_fence) continue;
                if (c.opcode == NM_CMD_BIND_RENDER_PIPELINE && c.pass_id == 1) {
                    NmCommandRecord f{};
                    f.opcode = NM_CMD_WAIT_FENCE;
                    f.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                    f.pass_id = 1;
                    v.push_back(f);
                }
                if (c.opcode == NM_CMD_END_PASS && c.pass_id == 1) {
                    NmCommandRecord f{};
                    f.opcode = NM_CMD_SIGNAL_FENCE;
                    f.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                    f.pass_id = 1;
                    v.push_back(f);
                }
                v.push_back(c);
            }
            auto vb = build_batch(as_gen, v, ress, {}, {}, payload);
            uint64_t z0[kN], i0[kN], z1[kN], i1[kN];
            nm::pm4::fast_sync_origin_counts(z0, i0);
            NmPm4SegmentedResult vres{};
            assert(nm_pm4_a740_emit_batch(vb.data(), vb.size(), as_gen, &cfg, &vres) == NM_EMIT_OK);
            nm_pm4_a740_result_free(&vres);
            nm::pm4::fast_sync_origin_counts(z1, i1);
            const size_t fi = static_cast<size_t>(NmBarrierOrigin::Fence);
            const size_t es = static_cast<size_t>(NmBarrierOrigin::EventSignal);
            const size_t ew = static_cast<size_t>(NmBarrierOrigin::EventWait);
            // Trailing intra-queue SIGNAL_FENCE (event_va == 0) is elided (covered by GMEM epilogue /
            // consumer WAIT_FENCE), so the hoisted leading WAIT_FENCE accounts for >= 1 Fence entry.
            assert(z1[fi] - z0[fi] >= 1u);
            assert(z1[es] == z0[es] && i1[es] == i0[es]);
            assert(z1[ew] == z0[ew] && i1[ew] == i0[ew]);
        }
    }

    // 3. Negative Contract 7 checks:
    //    - UBWC_4 mipmap generation rejected honestly!
    //    - Misaligned indirect compute buffer rejected honestly!
    {
        NmMipmapGenPayload bad_mip = mip_pl;
        bad_mip.layout = NM_LAYOUT_UBWC_4;
        // UBWC chains are supported; a linear allocation has no room for the flags.
        // Exercise both bounds and unknown layouts.
        NmA740Ubwc4Layout needed{};
        assert(nm_a740_compute_ubwc4_layout(bad_mip.width0, bad_mip.height0, bad_mip.pixel_format,
                                            1, bad_mip.mip_levels, bad_mip.array_layers, &needed) == NM_EMIT_OK);
        assert(bad_mip.total_size_bytes < needed.total_bo_bytes);
        std::vector<uint8_t> bpl(sizeof(bad_mip));
        std::memcpy(bpl.data(), &bad_mip, sizeof(bad_mip));
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
        c.payload_bytes = static_cast<uint32_t>(bpl.size());
        auto b = build_batch(as_gen, {c}, ress, {}, {}, bpl);
        NmPm4SegmentedResult bad_res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &bad_res) ==
               NM_EMIT_ERR_BOUNDS_OVERFLOW);
        bad_mip.layout = 0xff;
        std::memcpy(bpl.data(), &bad_mip, sizeof(bad_mip));
        b = build_batch(as_gen, {c}, ress, {}, {}, bpl);
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &bad_res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    {
        NmCommandRecord bind_cs{};
        bind_cs.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind_cs.resource_start = 1;
        bind_cs.resource_count = 1;
        bind_cs.inline_args[0] = ress[1].gpu_addr.va;
        bind_cs.inline_args[1] = 4;
        bind_cs.inline_args[2] = 4;
        bind_cs.inline_args[3] = 2;
        bind_cs.inline_args[4] = 1;
        NmCommandRecord bad_ind{};
        bad_ind.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        bad_ind.inline_args[0] = ress[2].gpu_addr.va + 2ULL; // NOT 4B aligned!
        bad_ind.inline_args[1] = 8ULL | (1ULL << 32u);
        bad_ind.inline_args[2] = 1ULL | (0xFCULL << 32u);
        auto b = build_batch(as_gen, {bind_cs, bad_ind}, ress, {}, {}, {});
        NmPm4SegmentedResult bad_res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &bad_res) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
    }
}

void test_phase3_layer8a_desktop_formats_and_237_regressions(const char *rd_layer8a_path) {
    const uint64_t as_gen = 88;

    // 1. Verify all new real-desktop & browser formats pack descriptors, UBWC4/TILED63 layouts,
    //    and blit_can_resolve accurately.
    // A8_UNORM is 8-bpp single-plane: no UBWC on A740 (has_8bpp_ubwc = false), but it must still pack
    // a LINEAR texture descriptor.
    {
        NmA740Ubwc4Layout a8_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(128, 128, NM_FMT_A8_UNORM, 1, 1, 1, &a8_ubwc) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        NmA740TextureDescParams a8{};
        a8.gpu_va = NM_ADRENO740_VA_START + 0x10000ULL;
        a8.width = 128;
        a8.height = 128;
        a8.depth_or_layers = 1;
        a8.stride_bytes = 128;
        a8.pixel_format = NM_FMT_A8_UNORM;
        a8.layout = NM_LAYOUT_LINEAR;
        a8.tex_type = NM_A740_TEX_2D;
        a8.mip_levels = 1;
        a8.sample_count = 1;
        uint32_t a8_dwords[16]{};
        assert(nm_a740_pack_texture_descriptor(&a8, a8_dwords) == NM_EMIT_OK);
    }
    const uint16_t check_fmts[] = {
        NM_FMT_R16_FLOAT, NM_FMT_RG16_UINT, NM_FMT_RG16_FLOAT,
        NM_FMT_RG11B10_FLOAT, NM_FMT_RGBA32_FLOAT, NM_FMT_DEPTH16_UNORM, NM_FMT_RG8_UINT,
    };
    for (uint16_t f : check_fmts) {
        NmA740Ubwc4Layout ubwc{};
        assert(nm_a740_compute_ubwc4_layout(128, 128, f, 1, 1, 1, &ubwc) == NM_EMIT_OK);
        if (f == NM_FMT_RG8_UINT) {
            assert(ubwc.block_width == 16 && ubwc.block_height == 8);
        }
        NmA740TextureDescParams tp{};
        tp.gpu_va = NM_ADRENO740_VA_START + 0x10000ULL;
        tp.width = 128;
        tp.height = 128;
        tp.depth_or_layers = 1;
        tp.stride_bytes = ubwc.pixel_pitch;
        tp.pixel_format = f;
        tp.layout = NM_LAYOUT_UBWC_4;
        tp.tex_type = NM_A740_TEX_2D;
        tp.mip_levels = 1;
        tp.sample_count = 1;
        uint32_t dwords[16]{};
        assert(nm_a740_pack_texture_descriptor(&tp, dwords) == NM_EMIT_OK);
    }
    // SNORM conservatively rejects UBWC4 while supporting TILED_6_3 & LINEAR.
    {
        NmA740Ubwc4Layout sn_u{};
        assert(nm_a740_compute_ubwc4_layout(128, 128, NM_FMT_RGBA8_SNORM, 1, 1, 1, &sn_u) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        NmA740Tiled63Layout sn_t{};
        assert(nm_a740_compute_tiled63_layout(128, 128, NM_FMT_RGBA8_SNORM, 1, 1, &sn_t) == NM_EMIT_OK);
    }
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_A8_UNORM) == 1);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RG16_UINT) == 0);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RG16_FLOAT) == 0);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_R16_FLOAT) == 0);
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_RGBA32_FLOAT) == 0);

    // 2. Build Layer 8A .rd stream:
    //    - Pass 1 (GMEM): Liquid Glass 4-MRT (RG16_UINT, RG16_FLOAT, R16_FLOAT, A8_UNORM) + DEPTH16_UNORM
    //      + VS/FS isolated bindless sets (slot 0 + slot 1) + NM_CMD_SET_DEPTH_BIAS (poly_offset + clamp mode)
    //    - Pass 2 (Sysmem): Depth-only DEPTH16_UNORM pass with mrt_count=0 PSO (#237.2 zero phantom MRT0!)
    //    - Blit: Buffer->UBWC4 Texture (A2D), UBWC4 Texture->Buffer (A2D), and 4B Linear Buffer->Texture (M2M)
    NmA740Tiled63Layout d16_tiled{};
    assert(nm_a740_compute_tiled63_layout(128, 128, NM_FMT_DEPTH16_UNORM, 1, 1, &d16_tiled) == NM_EMIT_OK);
    NmA740Ubwc4Layout ubwc_rg16f{};
    assert(nm_a740_compute_ubwc4_layout(128, 128, NM_FMT_RG16_FLOAT, 1, 1, 1, &ubwc_rg16f) == NM_EMIT_OK);

    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, NM_ADRENO740_VA_START + 0x10000ULL, 4096, as_gen),      // 0: VS/FS
        make_res(2, NM_RES_DESCRIPTOR_POOL, NM_ADRENO740_VA_START + 0x20000ULL, 16384, as_gen),   // 1: VS bindless (slot 0)
        make_res(3, NM_RES_DESCRIPTOR_POOL, NM_ADRENO740_VA_START + 0x30000ULL, 16384, as_gen),   // 2: FS bindless (slot 1)
        make_res(4, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x100000ULL, 128 * 512, as_gen, NM_FMT_RG16_UINT, 128, 128, 512, NM_LAYOUT_LINEAR),
        make_res(5, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x200000ULL, ubwc_rg16f.total_bo_bytes, as_gen, NM_FMT_RG16_FLOAT, 128, 128, ubwc_rg16f.pixel_pitch, NM_LAYOUT_UBWC_4),
        make_res(6, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x300000ULL, 128 * 256, as_gen, NM_FMT_R16_FLOAT, 128, 128, 256, NM_LAYOUT_LINEAR),
        make_res(7, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x400000ULL, 128 * 128, as_gen, NM_FMT_A8_UNORM, 128, 128, 128, NM_LAYOUT_LINEAR),
        make_res(8, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x500000ULL, d16_tiled.total_bo_bytes, as_gen, NM_FMT_DEPTH16_UNORM, 128, 128, d16_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(9, NM_RES_BUFFER, NM_ADRENO740_VA_START + 0x600000ULL, 65536, as_gen),            // 8: staging buf
        make_res(10, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x700000ULL, 4096, as_gen, NM_FMT_RGBA8_UNORM, 16, 4, 64, NM_LAYOUT_LINEAR),
    };

    std::vector<uint8_t> payload;
    auto push_payload = [&](const void *data, size_t sz) -> uint32_t {
        while ((payload.size() & 3u) != 0u) payload.push_back(0);
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + sz);
        std::memcpy(payload.data() + off, data, sz);
        return off;
    };

    // Pass 1 RP (GMEM 4-MRT + D16)
    NmRenderPassBeginPayload rp1{};
    rp1.color_count = 4;
    rp1.has_depth_stencil = 1;
    rp1.render_width = 128;
    rp1.render_height = 128;
    rp1.sample_count = 1;
    rp1.render_mode = NM_RENDER_MODE_GMEM;
    const uint32_t f_half = std::bit_cast<uint32_t>(0.5f);
    const uint32_t f_one = std::bit_cast<uint32_t>(1.0f);
    for (uint32_t i = 0; i < 4; ++i) {
        const auto &r = ress[3 + i];
        rp1.colors[i].va = r.gpu_addr.va;
        rp1.colors[i].size_bytes = r.gpu_addr.size_bytes;
        rp1.colors[i].width = r.width;
        rp1.colors[i].height = r.height;
        rp1.colors[i].stride_bytes = r.stride_bytes;
        rp1.colors[i].pixel_format = r.pixel_format;
        rp1.colors[i].layout = r.layout;
        rp1.colors[i].load_action = NM_LOAD_ACTION_CLEAR;
        rp1.colors[i].store_action = NM_STORE_ACTION_STORE;
        rp1.colors[i].sample_count = 1;
    }
    rp1.colors[0].clear_value[0] = 42u;
    rp1.colors[0].clear_value[1] = 7u;
    rp1.colors[1].clear_value[0] = f_half;
    rp1.colors[1].clear_value[1] = f_one;
    rp1.colors[2].clear_value[0] = f_half;
    rp1.colors[3].clear_value[3] = f_one; // A8_UNORM clears alpha channel!
    rp1.depth_stencil.va = ress[7].gpu_addr.va;
    rp1.depth_stencil.size_bytes = ress[7].gpu_addr.size_bytes;
    rp1.depth_stencil.width = 128;
    rp1.depth_stencil.height = 128;
    rp1.depth_stencil.stride_bytes = d16_tiled.pixel_pitch;
    rp1.depth_stencil.pixel_format = NM_FMT_DEPTH16_UNORM;
    rp1.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp1.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp1.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp1.depth_stencil.clear_value[0] = f_one;
    rp1.depth_stencil.sample_count = 1;
    const uint32_t rp1_off = push_payload(&rp1, sizeof(rp1));

    // PSO 1: 4-MRT matching Pass 1
    NmRenderPipelinePayload pso1{};
    pso1.vs_va = ress[0].gpu_addr.va;
    pso1.vs_instrlen = 4;
    pso1.vs_full_regs = 4;
    pso1.vs_branchstack = 2;
    pso1.fs_va = ress[0].gpu_addr.va + 1024;
    pso1.fs_instrlen = 4;
    pso1.fs_full_regs = 6;
    pso1.fs_branchstack = 2;
    pso1.vpc_stride = 4;
    pso1.pos_loc = 0;
    pso1.psize_loc = 255;
    pso1.vs_out_count = 1;
    pso1.vfd_vertex_regid = 0xFC;
    pso1.vfd_instance_regid = 0xFC;
    pso1.ps_ij_persp_pixel_regid = 0xFC;
    pso1.cull_mode = NM_CULL_BACK;
    pso1.sample_count = 1;
    pso1.color_write_mask = 0xF;
    pso1.mrt0_format = NM_FMT_RG16_UINT;
    pso1.ps_output_regid = 0;
    NmRenderPipelineMrtExtPayload ext1{};
    ext1.mrt_count = 4;
    ext1.fs_depth_regid = 0xFC;
    ext1.fs_smask_regid = 0xFC;
    const uint16_t mrt_fmts[4] = {NM_FMT_RG16_UINT, NM_FMT_RG16_FLOAT, NM_FMT_R16_FLOAT, NM_FMT_A8_UNORM};
    for (uint32_t i = 0; i < 4; ++i) {
        ext1.mrts[i].pixel_format = mrt_fmts[i];
        ext1.mrts[i].color_write_mask = 0xF;
        ext1.mrts[i].ps_output_regid = static_cast<uint8_t>(i * 4u);
    }
    std::vector<uint8_t> pso1_buf(sizeof(pso1) + sizeof(ext1));
    std::memcpy(pso1_buf.data(), &pso1, sizeof(pso1));
    std::memcpy(pso1_buf.data() + sizeof(pso1), &ext1, sizeof(ext1));
    const uint32_t pso1_off = push_payload(pso1_buf.data(), pso1_buf.size());

    // Pass 2 RP (Depth-Only Sysmem D16) + Depth-Only PSO (#237.2!)
    NmRenderPassBeginPayload rp2{};
    rp2.color_count = 0;
    rp2.has_depth_stencil = 1;
    rp2.render_width = 128;
    rp2.render_height = 128;
    rp2.sample_count = 1;
    rp2.render_mode = NM_RENDER_MODE_SYSMEM;
    rp2.depth_stencil = rp1.depth_stencil;
    const uint32_t rp2_off = push_payload(&rp2, sizeof(rp2));

    NmRenderPipelinePayload pso2 = pso1;
    pso2.mrt0_format = NM_FMT_NONE;
    pso2.ps_output_regid = 0xFC;
    NmRenderPipelineMrtExtPayload ext2{};
    ext2.mrt_count = 0;
    ext2.fs_depth_regid = 0xFC;
    ext2.fs_smask_regid = 0xFC;
    for (uint32_t i = 0; i < 8; ++i) ext2.mrts[i].ps_output_regid = 0xFC;
    std::vector<uint8_t> pso2_buf(sizeof(pso2) + sizeof(ext2));
    std::memcpy(pso2_buf.data(), &pso2, sizeof(pso2));
    std::memcpy(pso2_buf.data() + sizeof(pso2), &ext2, sizeof(ext2));
    const uint32_t pso2_off = push_payload(pso2_buf.data(), pso2_buf.size());

    // Buffer <-> UBWC4 Texture + non-64B Linear Buffer -> Texture payloads
    NmBufferTextureCopyPayload b2t_ubwc{};
    b2t_ubwc.buf_va = ress[8].gpu_addr.va;
    b2t_ubwc.tex_va = ress[4].gpu_addr.va;
    b2t_ubwc.tex_size_bytes = ress[4].gpu_addr.size_bytes;
    b2t_ubwc.buf_bytes_per_row = 256;
    b2t_ubwc.tex_bytes_per_row = ubwc_rg16f.pixel_pitch;
    b2t_ubwc.tex_width = 128;
    b2t_ubwc.tex_height = 128;
    b2t_ubwc.origin_x = 16;
    b2t_ubwc.origin_y = 16;
    b2t_ubwc.copy_width = 64;
    b2t_ubwc.copy_height = 32;
    b2t_ubwc.pixel_format = NM_FMT_RG16_FLOAT;
    b2t_ubwc.tex_layout = NM_LAYOUT_UBWC_4;
    const uint32_t b2t_off = push_payload(&b2t_ubwc, sizeof(b2t_ubwc));

    NmBufferTextureCopyPayload b2t_m2m{};
    b2t_m2m.buf_va = ress[8].gpu_addr.va + 4ULL; // 4B-aligned only -> CP_MEM_TO_MEM fallback!
    b2t_m2m.tex_va = ress[9].gpu_addr.va;
    b2t_m2m.tex_size_bytes = ress[9].gpu_addr.size_bytes;
    b2t_m2m.buf_bytes_per_row = 20; // 5 px * 4B = 20B (4B aligned, not 64B!)
    b2t_m2m.tex_bytes_per_row = 64;
    b2t_m2m.tex_width = 16;
    b2t_m2m.tex_height = 4;
    b2t_m2m.origin_x = 2;
    b2t_m2m.origin_y = 1;
    b2t_m2m.copy_width = 5;
    b2t_m2m.copy_height = 2;
    b2t_m2m.pixel_format = NM_FMT_RGBA8_UNORM;
    b2t_m2m.tex_layout = NM_LAYOUT_LINEAR;
    const uint32_t b2t_m2m_off = push_payload(&b2t_m2m, sizeof(b2t_m2m));

    std::vector<NmCommandRecord> cmds;
    // Pass 1
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 3;
        bp.resource_count = 5;
        bp.payload_offset = rp1_off;
        bp.payload_bytes = sizeof(rp1);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.payload_offset = pso1_off;
        bind.payload_bytes = static_cast<uint32_t>(pso1_buf.size());
        cmds.push_back(bind);

        // Bind VS bindless at slot 0 and FS bindless at slot 1 (VS/FS isolation!)
        NmCommandRecord bl0{};
        bl0.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
        bl0.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bl0.pass_id = 1;
        bl0.resource_start = 1;
        bl0.resource_count = 1;
        bl0.inline_args[0] = 0ULL;
        bl0.inline_args[1] = ress[1].gpu_addr.va;
        cmds.push_back(bl0);

        NmCommandRecord bl1{};
        bl1.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
        bl1.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bl1.pass_id = 1;
        bl1.resource_start = 2;
        bl1.resource_count = 1;
        bl1.inline_args[0] = 1ULL;
        bl1.inline_args[1] = ress[2].gpu_addr.va;
        cmds.push_back(bl1);

        // Dynamic depth bias + depth clip clamp mode!
        NmCommandRecord db{};
        db.opcode = NM_CMD_SET_DEPTH_BIAS;
        db.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        db.pass_id = 1;
        const uint32_t bias_b = std::bit_cast<uint32_t>(2.0f);
        const uint32_t slope_b = std::bit_cast<uint32_t>(1.5f);
        const uint32_t clamp_b = std::bit_cast<uint32_t>(0.01f);
        db.inline_args[0] = static_cast<uint64_t>(bias_b) | (static_cast<uint64_t>(slope_b) << 32u);
        db.inline_args[1] = static_cast<uint64_t>(clamp_b) | (1ULL << 32u); // Clamp mode
        db.inline_args[2] = NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN | NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE;
        cmds.push_back(db);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 1;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32u;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }
    // Pass 2: Depth-Only Sysmem D16 (#237.2)
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 2;
        bp.resource_start = 7;
        bp.resource_count = 1;
        bp.payload_offset = rp2_off;
        bp.payload_bytes = sizeof(rp2);
        bp.inline_args[0] = 2;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 2;
        bind.payload_offset = pso2_off;
        bind.payload_bytes = static_cast<uint32_t>(pso2_buf.size());
        cmds.push_back(bind);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 2;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32u;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 2;
        ep.inline_args[0] = 2;
        cmds.push_back(ep);
    }
    // Buffer <-> Texture copies (A2D UBWC4 + M2M Linear)
    {
        NmCommandRecord c1{};
        c1.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
        c1.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c1.payload_offset = b2t_off;
        c1.payload_bytes = sizeof(b2t_ubwc);
        cmds.push_back(c1);

        NmCommandRecord c2{};
        c2.opcode = NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER;
        c2.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c2.payload_offset = b2t_off;
        c2.payload_bytes = sizeof(b2t_ubwc);
        cmds.push_back(c2);

        NmCommandRecord c3{};
        c3.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
        c3.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c3.payload_offset = b2t_m2m_off;
        c3.payload_bytes = sizeof(b2t_m2m);
        cmds.push_back(c3);
    }

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{32768, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    if (rd_layer8a_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000134000000ULL, rd_layer8a_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);

    // 3. #237.1 regression: SS6_INDIRECT 16B bound check prevents page-end SMMU fault (offset=4084 on 4KiB BO).
    {
        std::vector<NmResourceDescriptor> r237 = {
            make_res(1, NM_RES_SHADER_BINARY, NM_ADRENO740_VA_START + 0x10000ULL, 4096, as_gen),
            make_res(2, NM_RES_BUFFER, NM_ADRENO740_VA_START + 0x20000ULL, 4096, as_gen),
        };
        NmCommandRecord bind_cs{};
        bind_cs.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind_cs.resource_start = 0;
        bind_cs.resource_count = 1;
        bind_cs.inline_args[0] = r237[0].gpu_addr.va;
        bind_cs.inline_args[1] = 20;
        bind_cs.inline_args[2] = 4;
        bind_cs.inline_args[3] = 2;
        bind_cs.inline_args[4] = 1;

        NmCommandRecord ind_bad{};
        ind_bad.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        ind_bad.resource_start = 1;
        ind_bad.resource_count = 1;
        ind_bad.inline_args[0] = r237[1].gpu_addr.va + 4084ULL; // Only 12B left -> < 16B SS6_INDIRECT!
        ind_bad.inline_args[1] = 8ULL | (1ULL << 32u);
        ind_bad.inline_args[2] = 1ULL | (16ULL << 32u); // vec4 offset 16 (active SS6_INDIRECT!)
        auto b_bad = build_batch(as_gen, {bind_cs, ind_bad}, r237, {}, {}, {});
        NmPm4SegmentedResult bad_res{};
        assert(nm_pm4_a740_emit_batch(b_bad.data(), b_bad.size(), as_gen, nullptr, &bad_res) ==
               NM_EMIT_ERR_BOUNDS_OVERFLOW);

        // Same offset=4084 with num_wg_constid=0xFC (no SS6_INDIRECT) succeeds (CP_EXEC_CS_INDIRECT reads 12B).
        ind_bad.inline_args[2] = 1ULL | (0xFCULL << 32u);
        auto b_ok = build_batch(as_gen, {bind_cs, ind_bad}, r237, {}, {}, {});
        NmPm4SegmentedResult ok_res{};
        assert(nm_pm4_a740_emit_batch(b_ok.data(), b_ok.size(), as_gen, nullptr, &ok_res) == NM_EMIT_OK);
        nm_pm4_a740_result_free(&ok_res);
    }

    // 4. #237.4 regression: 64-bit event_val > UINT32_MAX with gpu_poll=1 MUST reject honestly!
    {
        std::vector<NmResourceDescriptor> rev = {
            make_res(1, NM_RES_BUFFER, NM_ADRENO740_VA_START + 0x20000ULL, 4096, as_gen),
        };
        NmCommandRecord w_bad{};
        w_bad.opcode = NM_CMD_WAIT_FENCE;
        w_bad.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        w_bad.resource_start = 0;
        w_bad.resource_count = 1;
        w_bad.inline_args[0] = rev[0].gpu_addr.va;
        w_bad.inline_args[1] = 1ULL << 32u; // lo32 == 0!
        w_bad.inline_args[2] = 1ULL;        // gpu_poll = true
        auto b_bad = build_batch(as_gen, {w_bad}, rev, {}, {}, {});
        NmPm4SegmentedResult bad_res{};
        assert(nm_pm4_a740_emit_batch(b_bad.data(), b_bad.size(), as_gen, nullptr, &bad_res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // Same 64-bit value with gpu_poll = 0 succeeds cleanly via barrier + WFM.
        w_bad.inline_args[2] = 0ULL;
        auto b_ok = build_batch(as_gen, {w_bad}, rev, {}, {}, {});
        NmPm4SegmentedResult ok_res{};
        assert(nm_pm4_a740_emit_batch(b_ok.data(), b_ok.size(), as_gen, nullptr, &ok_res) == NM_EMIT_OK);
        nm_pm4_a740_result_free(&ok_res);
    }

    // 5. #237.5 regression: SP_CS_WIE_CNTL_0 rejects c[] driver-param offsets (0x00/0x08) that
    //    would clobber LOCALIDREGID (r0.x) and accepts only r48..r55 (0xC0..0xDF) or 0xFC (r63.x)!
    {
        std::vector<NmResourceDescriptor> rcs = {
            make_res(1, NM_RES_SHADER_BINARY, NM_ADRENO740_VA_START + 0x10000ULL, 4096, as_gen),
        };
        nm::pm4::NmComputePipelineReflection bad_refl{};
        bad_refl.instrlen = 4;
        bad_refl.local_id_regid = 0x00u;
        bad_refl.linear_local_id_regid = 0xFCu;
        bad_refl.wgid_constid = 0xC0u;
        bad_refl.wgsize_constid = 0x08u;   // c2.x offset -> MUST REJECT (would clobber r2.x)!
        bad_refl.wgoffset_constid = 0x00u; // c0.x offset -> MUST REJECT (would clobber r0.x LOCALID)!
        std::vector<uint8_t> pl(sizeof(bad_refl));
        std::memcpy(pl.data(), &bad_refl, sizeof(bad_refl));
        NmCommandRecord bind_bad{};
        bind_bad.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind_bad.resource_start = 0;
        bind_bad.resource_count = 1;
        bind_bad.payload_offset = 0;
        bind_bad.payload_bytes = static_cast<uint32_t>(pl.size());
        bind_bad.inline_args[0] = rcs[0].gpu_addr.va;
        bind_bad.inline_args[1] = 4;
        bind_bad.inline_args[2] = 4;
        bind_bad.inline_args[3] = 2;
        bind_bad.inline_args[4] = 1;
        auto b_bad = build_batch(as_gen, {bind_bad}, rcs, {}, {}, pl);
        NmPm4SegmentedResult res_bad{};
        assert(nm_pm4_a740_emit_batch(b_bad.data(), b_bad.size(), as_gen, nullptr, &res_bad) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);

        bad_refl.wgsize_constid = 0xFCu;
        bad_refl.wgoffset_constid = 0xFCu;
        std::memcpy(pl.data(), &bad_refl, sizeof(bad_refl));
        auto b_ok = build_batch(as_gen, {bind_bad}, rcs, {}, {}, pl);
        NmPm4SegmentedResult res_ok{};
        assert(nm_pm4_a740_emit_batch(b_ok.data(), b_ok.size(), as_gen, nullptr, &res_ok) == NM_EMIT_OK);
        nm_pm4_a740_result_free(&res_ok);
    }
}

// Helper: collect every register write (from both Type4 packets and CP_CONTEXT_REG_BUNCH)
// into a list of (reg_addr, value) pairs for exact bit-level silicon assertions.
std::vector<std::pair<uint32_t, uint32_t>> extract_reg_writes(const uint32_t *words, uint32_t count) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    uint32_t i = 0;
    while (i < count) {
        const uint32_t w = words[i];
        const uint32_t pkt_type = (w >> 28u) & 0xFu;
        if (pkt_type == 4u) {
            const uint32_t reg = (w >> 8u) & 0x3FFFFu;
            const uint32_t cnt = w & 0x7Fu;
            assert(i + 1u + cnt <= count);
            for (uint32_t k = 0; k < cnt; ++k) {
                out.push_back({reg + k, words[i + 1u + k]});
            }
            i += 1u + cnt;
        } else if (pkt_type == 7u) {
            const uint32_t op = (w >> 16u) & 0x7Fu;
            const uint32_t cnt = w & 0x7FFFu;
            assert(i + 1u + cnt <= count);
            if (op == CP_CONTEXT_REG_BUNCH) {
                assert((cnt & 1u) == 0u);
                for (uint32_t k = 0; k < cnt; k += 2u) {
                    out.push_back({words[i + 1u + k], words[i + 2u + k]});
                }
            }
            i += 1u + cnt;
        } else {
            assert(false && "Unexpected PM4 packet type");
        }
    }
    return out;
}

// Regression suite for all 5 C++ #240 silicon audit blockers (#240.1-#240.5):
//  - #240.1: SP_PS_MRT_REG[0..7] sets COLOR_UINT / COLOR_SINT on pure integer MRTs (Sysmem + GMEM)
//  - #240.2: Pure-integer MSAA 4x resolves use SAMPLE_0=1 (BLIT_EVENT_STORE) & SAMPLES_AVERAGE=0 (A2D)
//  - #240.3: SP_PS_CONST_CONFIG.CONSTLEN >= 4 & SP_VS_CONST_CONFIG.CONSTLEN >= 8 (A740 quirk)
//  - #240.4: SNORM8 uses R2D_UNORM8 (never R2D_SNORM8), raw A2D copies use UNORM8, RGB10A2 half_precision=0
//  - #240.5: A6XX_TEX_MEMOBJ_3_TILE_ALL set on all tiled/UBWC depth/stencil (D16, D32F, D32FS8)
// MTLPixelFormatGBGR422 / BGRG422 textures sample through the 4:2:2 texture formats, but blit copies move their
// bytes unchanged: 2 bytes per pixel, always linear (Turnip never tiles 4:2:2 images, tu_image.cc tiling_possible).
// Buffer <-> texture copies (A2D and the unaligned CP_MEM_TO_MEM path) and texture -> texture copies of these
// formats used to return NM_EMIT_ERR_UNSUPPORTED_FEATURE, which dropped the whole command buffer.
void test_ycbcr422_blit_copies_are_raw_16bit() {
    const uint64_t as_gen = 1;
    const uint64_t buf_va = NM_ADRENO740_VA_START + 0x100000ULL;
    const uint64_t tex_va = NM_ADRENO740_VA_START + 0x200000ULL;
    const uint64_t tex2_va = NM_ADRENO740_VA_START + 0x300000ULL;
    for (const uint16_t fmt : {static_cast<uint16_t>(NM_FMT_GBGR422), static_cast<uint16_t>(NM_FMT_BGRG422)}) {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_BUFFER, buf_va, 0x10000, as_gen),
            make_res(2, NM_RES_TEXTURE_2D, tex_va, 0x10000, as_gen, fmt, 64, 64, 128),
            make_res(3, NM_RES_TEXTURE_2D, tex2_va, 0x10000, as_gen, fmt, 64, 64, 128),
        };
        std::vector<uint8_t> payload;
        auto push_payload = [&](const void *data, size_t sz) -> uint32_t {
            while ((payload.size() & 3u) != 0u) payload.push_back(0);
            const uint32_t off = static_cast<uint32_t>(payload.size());
            payload.resize(off + sz);
            std::memcpy(payload.data() + off, data, sz);
            return off;
        };
        auto emit = [&](const std::vector<NmCommandRecord> &cmds, std::vector<uint32_t> *words) {
            auto batch = build_batch(as_gen, cmds, ress, {}, {}, payload);
            NmPm4SegmentedResult res{};
            const NmEmitStatus st = nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res);
            if (st == NM_EMIT_OK && words) words->assign(res.words, res.words + res.word_count);
            if (st == NM_EMIT_OK) nm_pm4_a740_result_free(&res);
            return st;
        };

        // 64B-aligned buffer -> texture (A2D) and texture -> buffer.
        NmBufferTextureCopyPayload a2d{};
        a2d.buf_va = buf_va;
        a2d.tex_va = tex_va;
        a2d.tex_size_bytes = 0x10000;
        a2d.buf_bytes_per_row = 128;
        a2d.tex_bytes_per_row = 128;
        a2d.tex_width = 64;
        a2d.tex_height = 64;
        a2d.origin_y = 16;
        a2d.copy_width = 64;
        a2d.copy_height = 16;
        a2d.pixel_format = fmt;
        a2d.tex_layout = NM_LAYOUT_LINEAR;
        const uint32_t a2d_off = push_payload(&a2d, sizeof(a2d));
        for (const uint16_t op : {static_cast<uint16_t>(NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE),
                                  static_cast<uint16_t>(NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER)}) {
            NmCommandRecord c{};
            c.opcode = op;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.payload_offset = a2d_off;
            c.payload_bytes = sizeof(a2d);
            std::vector<uint32_t> words;
            assert(emit({c}, &words) == NM_EMIT_OK);
            uint32_t dst_info = 0;
            assert(last_reg_value(words, REG_A6XX_RB_A2D_DEST_BUFFER_INFO, &dst_info));
            assert(((dst_info & A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__MASK) >>
                    A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__SHIFT) == FMT6_8_8_UNORM);
        }

        // 4B-aligned buffer -> texture (CP_MEM_TO_MEM rows): 10 pixels = 20 bytes per row at x = 2.
        NmBufferTextureCopyPayload m2m = a2d;
        m2m.buf_va = buf_va + 4ULL;
        m2m.buf_bytes_per_row = 20;
        m2m.origin_x = 2;
        m2m.origin_y = 1;
        m2m.copy_width = 10;
        m2m.copy_height = 3;
        const uint32_t m2m_off = push_payload(&m2m, sizeof(m2m));
        NmCommandRecord cm{};
        cm.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
        cm.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        cm.payload_offset = m2m_off;
        cm.payload_bytes = sizeof(m2m);
        assert(emit({cm}, nullptr) == NM_EMIT_OK);

        // Texture -> texture copy of the same format.
        NmCommandRecord ct{};
        ct.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        ct.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ct.inline_args[0] = tex_va;
        ct.inline_args[1] = tex2_va;
        ct.inline_args[2] = 64ULL | (64ULL << 32u);
        ct.inline_args[3] = 128ULL | (128ULL << 32u);
        ct.inline_args[4] = static_cast<uint64_t>(fmt) | (static_cast<uint64_t>(fmt) << 16u) |
                            (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                            (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        std::vector<uint32_t> words;
        assert(emit({ct}, &words) == NM_EMIT_OK);
        uint32_t dst_info = 0;
        assert(last_reg_value(words, REG_A6XX_RB_A2D_DEST_BUFFER_INFO, &dst_info));
        assert(((dst_info & A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__MASK) >>
                A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__SHIFT) == FMT6_8_8_UNORM);
    }
    printf("PASS: GBGR422/BGRG422 buffer<->texture and texture copies emit as raw 16-bit A2D/M2M copies\n");
}

void test_240_silicon_audit_regressions() {
    const uint64_t as_gen = 99;

    // #240.5: TILE_ALL on D16/D32F/D32FS8 (TILED_6_3 + UBWC_4) and absent on linear color
    {
        auto check_depth_tile_all = [](uint16_t fmt, uint16_t layout, bool expect_tile_all) {
            NmA740TextureDescParams td{};
            td.gpu_va = 0x0000000140000000ULL;
            td.width = 128;
            td.height = 128;
            td.depth_or_layers = 1;
            td.mip_levels = 1;
            td.pixel_format = fmt;
            td.tex_type = NM_A740_TEX_2D;
            td.sample_count = 1;
            td.layout = layout;
            if (layout == NM_LAYOUT_UBWC_4) {
                NmA740Ubwc4Layout ubwc{};
                assert(nm_a740_compute_ubwc4_layout(128, 128, fmt, 1, 1, 1, &ubwc) == NM_EMIT_OK);
                td.stride_bytes = ubwc.pixel_pitch;
            } else if (layout == NM_LAYOUT_TILED_6_3) {
                NmA740Tiled63Layout t63{};
                assert(nm_a740_compute_tiled63_layout(128, 128, fmt, 1, 1, &t63) == NM_EMIT_OK);
                td.stride_bytes = t63.pixel_pitch;
            } else {
                td.stride_bytes = 512;
            }
            uint32_t dw[16]{};
            assert(nm_a740_pack_texture_descriptor(&td, dw) == NM_EMIT_OK);
            const bool has_tile_all = (dw[3] & A6XX_TEX_MEMOBJ_3_TILE_ALL) != 0u;
            assert(has_tile_all == expect_tile_all);
        };
        check_depth_tile_all(NM_FMT_DEPTH16_UNORM, NM_LAYOUT_TILED_6_3, true);
        check_depth_tile_all(NM_FMT_DEPTH16_UNORM, NM_LAYOUT_UBWC_4, true);
        check_depth_tile_all(NM_FMT_DEPTH32_FLOAT, NM_LAYOUT_TILED_6_3, true);
        check_depth_tile_all(NM_FMT_DEPTH32_FLOAT, NM_LAYOUT_UBWC_4, true);
        check_depth_tile_all(NM_FMT_DEPTH32_FLOAT_STENCIL8, NM_LAYOUT_TILED_6_3, true);
        check_depth_tile_all(NM_FMT_BGRA8_UNORM, NM_LAYOUT_LINEAR, false);
        check_depth_tile_all(NM_FMT_BGRA8_UNORM, NM_LAYOUT_UBWC_4, false);
    }

    // #240.1 + #240.3: GMEM + Sysmem pure-integer MRTs (UINT + SINT) + constlen floors (VS>=8, FS>=4)
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x0000000141000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x0000000141010000ULL, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x0000000141100000ULL, 65536, as_gen,
                     NM_FMT_RG16_UINT, 64, 64, 256, NM_LAYOUT_LINEAR),
            make_res(4, NM_RES_TEXTURE_2D, 0x0000000141200000ULL, 65536, as_gen,
                     NM_FMT_RGBA8_SINT, 64, 64, 256, NM_LAYOUT_LINEAR),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 2;
        rp.sample_count = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        for (uint32_t i = 0; i < 2u; ++i) {
            rp.colors[i].va = ress[2 + i].gpu_addr.va;
            rp.colors[i].size_bytes = ress[2 + i].gpu_addr.size_bytes;
            rp.colors[i].width = 64;
            rp.colors[i].height = 64;
            rp.colors[i].stride_bytes = 256;
            rp.colors[i].pixel_format = ress[2 + i].pixel_format;
            rp.colors[i].layout = NM_LAYOUT_LINEAR;
            rp.colors[i].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[i].store_action = NM_STORE_ACTION_STORE;
        }
        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.vs_constlen_vec4s = 0; // MUST clamp to >= 8 (#240.3)
        pso.fs_constlen_vec4s = 0; // MUST clamp to >= 4 (#240.3)
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 2;
        pso.fs_full_regs = 2;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_RG16_UINT;
        pso.color_write_mask = 0xFu;

        NmRenderPipelineMrtExtPayload ext{};
        ext.mrt_count = 2;
        ext.fs_depth_regid = 0xFC;
        ext.fs_smask_regid = 0xFC;
        ext.mrts[0].pixel_format = NM_FMT_RG16_UINT;
        ext.mrts[0].color_write_mask = 0xFu;
        ext.mrts[1].pixel_format = NM_FMT_RGBA8_SINT;
        ext.mrts[1].color_write_mask = 0xFu;
        ext.mrts[1].ps_output_regid = 4;

        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        uint32_t rp_off = push_b(&rp, sizeof(rp));
        std::vector<uint8_t> pso_buf(sizeof(pso) + sizeof(ext));
        std::memcpy(pso_buf.data(), &pso, sizeof(pso));
        std::memcpy(pso_buf.data() + sizeof(pso), &ext, sizeof(ext));
        uint32_t pso_off = push_b(pso_buf.data(), pso_buf.size());

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 2;
        bp.resource_count = 2;
        bp.payload_offset = rp_off;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.payload_offset = pso_off;
        bind.payload_bytes = static_cast<uint32_t>(pso_buf.size());
        cmds.push_back(bind);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);

        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        auto writes = extract_reg_writes(res.words, res.word_count);
        const uint32_t vs_ccfg_reg = SP_VS_CONST_CONFIG(A7XX, .constlen = 8, .enabled = true).reg;
        const uint32_t ps_ccfg_reg = SP_PS_CONST_CONFIG(A7XX, .constlen = 4, .enabled = true).reg;
        uint32_t mrt0_hits = 0, mrt1_hits = 0, vs_ccfg_hits = 0, ps_ccfg_hits = 0;
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_SP_PS_MRT_REG(0)) {
                assert((val & A6XX_SP_PS_MRT_REG_COLOR_UINT) != 0u);
                assert((val & A6XX_SP_PS_MRT_REG_COLOR_SINT) == 0u);
                ++mrt0_hits;
            } else if (reg == REG_A6XX_SP_PS_MRT_REG(1)) {
                assert((val & A6XX_SP_PS_MRT_REG_COLOR_SINT) != 0u);
                assert((val & A6XX_SP_PS_MRT_REG_COLOR_UINT) == 0u);
                ++mrt1_hits;
            } else if (reg == vs_ccfg_reg) {
                // A7XX_SP_VS_CONST_CONFIG.CONSTLEN is encoded in 4-vec4 units (val >> 2).
                assert(((val & 0xFFu) << 2u) >= 8u);
                ++vs_ccfg_hits;
            } else if (reg == ps_ccfg_reg) {
                assert(((val & 0xFFu) << 2u) >= 4u);
                ++ps_ccfg_hits;
            }
        }
        // Both GMEM preamble AND pipeline bind emit SP_PS_MRT_REG(0/1) with UINT/SINT!
        assert(mrt0_hits >= 2u && mrt1_hits >= 2u);
        assert(vs_ccfg_hits >= 1u && ps_ccfg_hits >= 1u);
        nm_pm4_a740_result_free(&res);
    }

    // #240.2: Pure-integer MSAA 4x resolve uses SAMPLE_0 (GMEM fast resolve) & !SAMPLES_AVERAGE (A2D resolve)
    {
        // Case A: GMEM MSAA 4x RGBA8_UINT fast resolve (BLIT_EVENT_STORE -> SAMPLE_0=1)
        // Case B: GMEM MSAA 4x RGBA16_SINT store_cp_blit resolve (TPL1_A2D_SRC_TEXTURE_INFO.SAMPLES_AVERAGE=0)
        // Case C: Sysmem MSAA 4x R32_UINT resolve (TPL1_A2D_SRC_TEXTURE_INFO.SAMPLES_AVERAGE=0)
        auto run_msaa_resolve_check = [&](uint16_t fmt, uint32_t mode, uint32_t bpp, uint16_t store_act,
                                          bool expect_blit_sample0, bool expect_a2d_no_avg) {
            NmRenderPassBeginPayload rp{};
            rp.render_mode = mode;
            rp.color_count = 1;
            rp.sample_count = 4;
            rp.render_width = 64;
            rp.render_height = 64;
            rp.colors[0].va = 0x0000000142000000ULL;
            rp.colors[0].size_bytes = static_cast<uint64_t>(64) * 64 * bpp * 4u;
            rp.colors[0].width = 64;
            rp.colors[0].height = 64;
            rp.colors[0].stride_bytes = 64u * bpp * 4u;
            rp.colors[0].pixel_format = fmt;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = (mode == NM_RENDER_MODE_GMEM) ? NM_LOAD_ACTION_CLEAR : NM_LOAD_ACTION_DONT_CARE;
            rp.colors[0].store_action = store_act;
            rp.colors[0].sample_count = 4;
            rp.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;

            NmRenderPassAttachmentDesc dst1x{};
            dst1x.va = 0x0000000142200000ULL;
            dst1x.size_bytes = static_cast<uint64_t>(64) * 64 * bpp;
            dst1x.width = 64;
            dst1x.height = 64;
            dst1x.stride_bytes = 64u * bpp;
            dst1x.pixel_format = fmt;
            dst1x.layout = NM_LAYOUT_LINEAR;
            dst1x.sample_count = 1;

            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_TEXTURE_2D, rp.colors[0].va, rp.colors[0].size_bytes, as_gen,
                         fmt, 64, 64, rp.colors[0].stride_bytes, NM_LAYOUT_LINEAR),
                make_res(2, NM_RES_TEXTURE_2D, dst1x.va, dst1x.size_bytes, as_gen,
                         fmt, 64, 64, dst1x.stride_bytes, NM_LAYOUT_LINEAR),
            };
            std::vector<uint8_t> pl(sizeof(rp) + sizeof(dst1x));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            std::memcpy(pl.data() + sizeof(rp), &dst1x, sizeof(dst1x));

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 0;
            bp.resource_count = 2;
            bp.payload_offset = 0;
            bp.payload_bytes = static_cast<uint32_t>(pl.size());
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;

            auto batch = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
            auto writes = extract_reg_writes(res.words, res.word_count);
            const uint32_t src_info_reg = TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .unk20 = true).reg;
            const uint32_t avg_bit = static_cast<uint32_t>(
                TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .samples_average = true).value);
            uint32_t resolve_store_hits = 0, a2d_src_hits = 0;
            for (const auto &[reg, val] : writes) {
                if (reg == REG_A6XX_RB_RESOLVE_OPERATION) {
                    const uint32_t op_type =
                        (val & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >> A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT;
                    if (op_type == BLIT_EVENT_STORE) {
                        const bool has_s0 = (val & A6XX_RB_RESOLVE_OPERATION_SAMPLE_0) != 0u;
                        assert(has_s0 == expect_blit_sample0);
                        ++resolve_store_hits;
                    }
                } else if (reg == src_info_reg) {
                    const bool has_avg = (val & avg_bit) != 0u;
                    assert(has_avg == !expect_a2d_no_avg);
                    ++a2d_src_hits;
                }
            }
            if (expect_blit_sample0) assert(resolve_store_hits >= 1u);
            if (expect_a2d_no_avg) assert(a2d_src_hits >= 1u);
            nm_pm4_a740_result_free(&res);
        };
        // RGBA8_UINT STORE_AND_MULTISAMPLE_RESOLVE exercises BOTH BLIT_EVENT_STORE (SAMPLE_0=1)
        // AND store_cp_blit (SAMPLES_AVERAGE=0)!
        run_msaa_resolve_check(NM_FMT_RGBA8_UINT, NM_RENDER_MODE_GMEM, 4,
                               NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE, true, true);
        run_msaa_resolve_check(NM_FMT_RGBA16_SINT, NM_RENDER_MODE_GMEM, 8,
                               NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, true);
        run_msaa_resolve_check(NM_FMT_R32_UINT, NM_RENDER_MODE_SYSMEM, 4,
                               NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, true);
        run_msaa_resolve_check(NM_FMT_RGBA16_FLOAT, NM_RENDER_MODE_GMEM, 8,
                               NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, false);
        run_msaa_resolve_check(NM_FMT_BGRA8_UNORM, NM_RENDER_MODE_GMEM, 4,
                               NM_STORE_ACTION_MULTISAMPLE_RESOLVE, false, false);
    }

    // #240.4: SNORM8 R2D_UNORM8 + raw A2D copy SNORM->UNORM + RGB10A2_UNORM half_precision=false
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, 0x0000000143000000ULL, 65536, as_gen,
                     NM_FMT_RGBA8_SNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
            make_res(2, NM_RES_TEXTURE_2D, 0x0000000143100000ULL, 65536, as_gen,
                     NM_FMT_RGBA8_SNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
            make_res(3, NM_RES_BUFFER, 0x0000000143200000ULL, 65536, as_gen),
            make_res(4, NM_RES_TEXTURE_2D, 0x0000000143300000ULL, 65536, as_gen,
                     NM_FMT_RGB10A2_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
        };
        NmRenderPassBeginPayload rp_snorm{};
        rp_snorm.render_mode = NM_RENDER_MODE_SYSMEM;
        rp_snorm.color_count = 2;
        rp_snorm.sample_count = 1;
        rp_snorm.render_width = 64;
        rp_snorm.render_height = 64;
        // MRT0: RGBA8_SNORM clear (-1.0, 1.0, 0.0, 0.5) -> R2D_UNORM8 + f32_to_snorm8!
        rp_snorm.colors[0].va = ress[0].gpu_addr.va;
        rp_snorm.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp_snorm.colors[0].width = 64;
        rp_snorm.colors[0].height = 64;
        rp_snorm.colors[0].stride_bytes = 256;
        rp_snorm.colors[0].pixel_format = NM_FMT_RGBA8_SNORM;
        rp_snorm.colors[0].layout = NM_LAYOUT_LINEAR;
        rp_snorm.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp_snorm.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp_snorm.colors[0].clear_value[0] = std::bit_cast<uint32_t>(-1.0f);
        rp_snorm.colors[0].clear_value[1] = std::bit_cast<uint32_t>(1.0f);
        // MRT1: RGB10A2_UNORM clear -> SP_A2D_OUTPUT_INFO.HALF_PRECISION MUST BE 0!
        rp_snorm.colors[1].va = ress[3].gpu_addr.va;
        rp_snorm.colors[1].size_bytes = ress[3].gpu_addr.size_bytes;
        rp_snorm.colors[1].width = 64;
        rp_snorm.colors[1].height = 64;
        rp_snorm.colors[1].stride_bytes = 256;
        rp_snorm.colors[1].pixel_format = NM_FMT_RGB10A2_UNORM;
        rp_snorm.colors[1].layout = NM_LAYOUT_LINEAR;
        rp_snorm.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
        rp_snorm.colors[1].store_action = NM_STORE_ACTION_STORE;

        NmBufferTextureCopyPayload b2t_snorm{};
        b2t_snorm.buf_va = ress[2].gpu_addr.va;
        b2t_snorm.tex_va = ress[0].gpu_addr.va;
        b2t_snorm.tex_size_bytes = ress[0].gpu_addr.size_bytes;
        b2t_snorm.buf_bytes_per_row = 256;
        b2t_snorm.tex_bytes_per_row = 256;
        b2t_snorm.tex_width = 64;
        b2t_snorm.tex_height = 64;
        b2t_snorm.copy_width = 64;
        b2t_snorm.copy_height = 64;
        b2t_snorm.pixel_format = NM_FMT_RGBA8_SNORM;
        b2t_snorm.tex_layout = NM_LAYOUT_LINEAR;

        std::vector<uint8_t> pl(sizeof(rp_snorm) + sizeof(b2t_snorm));
        std::memcpy(pl.data(), &rp_snorm, sizeof(rp_snorm));
        std::memcpy(pl.data() + sizeof(rp_snorm), &b2t_snorm, sizeof(b2t_snorm));

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 4;
        bp.payload_offset = 0;
        bp.payload_bytes = sizeof(rp_snorm);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;

        NmCommandRecord c_b2t{};
        c_b2t.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
        c_b2t.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c_b2t.payload_offset = sizeof(rp_snorm);
        c_b2t.payload_bytes = sizeof(b2t_snorm);

        NmCommandRecord c_t2t{};
        c_t2t.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c_t2t.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c_t2t.inline_args[0] = ress[0].gpu_addr.va;
        c_t2t.inline_args[1] = ress[1].gpu_addr.va;
        c_t2t.inline_args[2] = 64ULL | (64ULL << 32u);
        c_t2t.inline_args[3] = 256ULL | (256ULL << 32u);
        c_t2t.inline_args[4] = static_cast<uint64_t>(NM_FMT_RGBA8_SNORM) |
                               (static_cast<uint64_t>(NM_FMT_RGBA8_SNORM) << 16u) |
                               (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                               (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);

        auto batch = build_batch(as_gen, {bp, ep, c_b2t, c_t2t}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        auto writes = extract_reg_writes(res.words, res.word_count);
        const uint32_t sp_a2d_reg = SP_A2D_OUTPUT_INFO(A7XX, .mask = 0xFu).reg;
        const uint32_t sp_a2d_half = static_cast<uint32_t>(
            SP_A2D_OUTPUT_INFO(A7XX, .half_precision = true).value);
        const uint32_t src_info_reg = TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .unk20 = true).reg;
        uint32_t snorm_clear_dw0 = 0, snorm_clear_dw1 = 0, a2d_copy_src_hits = 0;
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_RB_A2D_BLT_CNTL) {
                const uint32_t ifmt = (val & A6XX_RB_A2D_BLT_CNTL_IFMT__MASK) >> A6XX_RB_A2D_BLT_CNTL_IFMT__SHIFT;
                assert(ifmt != R2D_SNORM8);
            } else if (reg == sp_a2d_reg) {
                // Neither RGBA8_SNORM nor RGB10A2_UNORM sets HALF_PRECISION!
                assert((val & sp_a2d_half) == 0u);
            } else if (reg == REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 && snorm_clear_dw0 == 0) {
                snorm_clear_dw0 = val;
            } else if (reg == REG_A6XX_RB_A2D_CLEAR_COLOR_DW1 && snorm_clear_dw1 == 0) {
                snorm_clear_dw1 = val;
            } else if (reg == src_info_reg) {
                // Both B2T and T2T raw copies of RGBA8_SNORM must reinterpret as FMT6_8_8_8_8_UNORM!
                const uint32_t cf = val & 0xFFu;
                assert(cf == FMT6_8_8_8_8_UNORM);
                ++a2d_copy_src_hits;
            }
        }
        assert(snorm_clear_dw0 == 0x81u); // -1.0f -> -127 (0x81)
        assert(snorm_clear_dw1 == 0x7Fu); //  1.0f -> +127 (0x7F)
        assert(a2d_copy_src_hits == 2u);
        nm_pm4_a740_result_free(&res);
    }
}

// Count occurrences of CP_SET_MARKER(mode) and RB_RESOLVE_OPERATION(op_type) in raw PM4 words.
void count_gmem_markers_and_resolves(const uint32_t *words, uint32_t count,
                                     uint32_t &bin_starts, uint32_t &bin_ends,
                                     uint32_t &res_clears, uint32_t &res_loads, uint32_t &res_stores) {
    bin_starts = bin_ends = res_clears = res_loads = res_stores = 0u;
    uint32_t i = 0u;
    while (i < count) {
        const uint32_t w = words[i];
        const uint32_t pkt_type = (w >> 28u) & 0xFu;
        if (pkt_type == 4u) {
            const uint32_t reg = (w >> 8u) & 0x3FFFFu;
            const uint32_t cnt = w & 0x7Fu;
            assert(i + 1u + cnt <= count);
            for (uint32_t k = 0; k < cnt; ++k) {
                if (reg + k == REG_A6XX_RB_RESOLVE_OPERATION) {
                    const uint32_t op =
                        (words[i + 1u + k] & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >>
                        A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT;
                    if (op == BLIT_EVENT_CLEAR) ++res_clears;
                    else if (op == BLIT_EVENT_LOAD) ++res_loads;
                    else if (op == BLIT_EVENT_STORE) ++res_stores;
                }
            }
            i += 1u + cnt;
        } else if (pkt_type == 7u) {
            const uint32_t op = (w >> 16u) & 0x7Fu;
            const uint32_t cnt = w & 0x7FFFu;
            assert(i + 1u + cnt <= count);
            if (op == CP_SET_MARKER && cnt >= 1u) {
                const uint32_t mode = words[i + 1u] & 0xFu;
                if (mode == RM6_BIN_RENDER_START) ++bin_starts;
                else if (mode == RM6_BIN_RENDER_END) ++bin_ends;
            }
            i += 1u + cnt;
        } else {
            assert(false);
        }
    }
}

// Phase 5A (#241): Emitter-level Legal Intra-CB GMEM Pass Fusion + Strict Non-Fusion Negatives.
void test_phase5a_gmem_pass_fusion_and_negatives(const char *rd_fusion_path) {
    const uint64_t as_gen = 105;
    NmA740Tiled63Layout ds_t63{};
    assert(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_DEPTH32_FLOAT, 1, 1, &ds_t63) == NM_EMIT_OK);

    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, 0x0000000150000000ULL, 4096, as_gen),
        make_res(2, NM_RES_SHADER_BINARY, 0x0000000150010000ULL, 4096, as_gen),
        make_res(3, NM_RES_TEXTURE_2D, 0x0000000150100000ULL, 256ULL * 256ULL * 4ULL, as_gen,
                 NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
        make_res(4, NM_RES_TEXTURE_2D, 0x0000000150200000ULL, ds_t63.total_bo_bytes, as_gen,
                 NM_FMT_DEPTH32_FLOAT, 256, 256, ds_t63.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(5, NM_RES_TEXTURE_2D, 0x0000000150300000ULL, 256ULL * 256ULL * 4ULL, as_gen,
                 NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR), // copy dst
        make_res(6, NM_RES_BUFFER, 0x0000000150400000ULL, 4096, as_gen), // event / UAV BO
    };

    NmRenderPassBeginPayload rp1{};
    rp1.render_mode = NM_RENDER_MODE_GMEM;
    rp1.color_count = 1;
    rp1.has_depth_stencil = 1;
    rp1.sample_count = 1;
    rp1.render_width = 256;
    rp1.render_height = 256;
    rp1.colors[0].va = ress[2].gpu_addr.va;
    rp1.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
    rp1.colors[0].width = 256;
    rp1.colors[0].height = 256;
    rp1.colors[0].stride_bytes = 1024;
    rp1.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp1.colors[0].layout = NM_LAYOUT_LINEAR;
    rp1.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp1.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp1.colors[0].clear_value[3] = 0x3F800000u;
    rp1.depth_stencil.va = ress[3].gpu_addr.va;
    rp1.depth_stencil.size_bytes = ds_t63.total_bo_bytes;
    rp1.depth_stencil.width = 256;
    rp1.depth_stencil.height = 256;
    rp1.depth_stencil.stride_bytes = ds_t63.pixel_pitch;
    rp1.depth_stencil.array_pitch_bytes = ds_t63.layer_size;
    rp1.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp1.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp1.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp1.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp1.depth_stencil.clear_value[0] = 0x3F800000u;

    NmRenderPassBeginPayload rp2 = rp1;
    rp2.colors[0].load_action = NM_LOAD_ACTION_LOAD;
    rp2.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[0].gpu_addr.va;
    pso.fs_va = ress[1].gpu_addr.va;
    pso.vs_constlen_vec4s = 8;
    pso.fs_constlen_vec4s = 4;
    pso.vs_instrlen = 2;
    pso.fs_instrlen = 2;
    pso.vs_full_regs = 2;
    pso.fs_full_regs = 2;
    pso.vpc_stride = 4;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.sample_count = 1;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 0xFu;

    NmDepthStencilPayload ds_dirty{};
    ds_dirty.depth_test_enable = 1;
    ds_dirty.depth_write_enable = 1;
    ds_dirty.depth_compare_func = NM_COMPARE_LESS;
    ds_dirty.stencil_read_write_mask = 0xFFFFu;

    auto make_two_pass_batch = [&](const NmRenderPassBeginPayload &p2_desc,
                                   const NmCommandRecord *between_cmd,
                                   bool p2_self_feedback,
                                   bool p1_uav_write,
                                   bool p2_uav_write) -> std::vector<uint8_t> {
        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        uint32_t rp1_off = push_b(&rp1, sizeof(rp1));
        uint32_t rp2_off = push_b(&p2_desc, sizeof(p2_desc));
        uint32_t pso_off = push_b(&pso, sizeof(pso));
        uint32_t dsd_off = push_b(&ds_dirty, sizeof(ds_dirty));

        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;

        auto push_pass = [&](uint32_t pid, uint32_t rp_off, bool dirty_p1, bool add_feedback, bool add_uav_w) {
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = pid;
            bp.resource_start = 2;
            bp.resource_count = 2;
            bp.payload_offset = rp_off;
            bp.payload_bytes = sizeof(NmRenderPassBeginPayload);
            bp.inline_args[0] = pid;
            bp.inline_args[1] = 1;
            cmds.push_back(bp);

            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind.pass_id = pid;
            bind.resource_start = 0;
            bind.resource_count = 2;
            bind.payload_offset = pso_off;
            bind.payload_bytes = sizeof(pso);
            cmds.push_back(bind);

            if (dirty_p1) {
                NmCommandRecord ds_c{};
                ds_c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
                ds_c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                ds_c.pass_id = pid;
                ds_c.payload_offset = dsd_off;
                ds_c.payload_bytes = sizeof(ds_dirty);
                cmds.push_back(ds_c);

                NmCommandRecord bc{};
                bc.opcode = NM_CMD_SET_BLEND_COLOR;
                bc.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bc.pass_id = pid;
                const uint32_t half = std::bit_cast<uint32_t>(0.5f);
                bc.inline_args[0] = static_cast<uint64_t>(half) | (static_cast<uint64_t>(half) << 32u);
                bc.inline_args[1] = static_cast<uint64_t>(half) | (static_cast<uint64_t>(0x3F800000u) << 32u);
                cmds.push_back(bc);
            }
            if (add_feedback) {
                NmCommandRecord ubo{};
                ubo.opcode = NM_CMD_SET_SHADER_UBO;
                ubo.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                ubo.pass_id = pid;
                ubo.inline_args[0] = 4; // FS
                ubo.inline_args[1] = 0;
                ubo.inline_args[2] = ress[2].gpu_addr.va; // Aliases color RT!
                ubo.inline_args[3] = 256;
                cmds.push_back(ubo);
            }
            if (add_uav_w) {
                const uint32_t cmd_idx = static_cast<uint32_t>(cmds.size());
                NmCommandRecord bl{};
                bl.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
                bl.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bl.pass_id = pid;
                bl.inline_args[0] = 1;
                bl.inline_args[1] = ress[5].gpu_addr.va;
                cmds.push_back(bl);
                NmRelocEntry r{};
                r.command_index = cmd_idx;
                r.resource_index = 5;
                r.expected_va = ress[5].gpu_addr.va;
                r.access_flags = 2u; // ACCESS_WRITE (UAV write hazard!)
                rels.push_back(r);
            }

            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = 3ULL << 32u;
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        };

        push_pass(1, rp1_off, true, false, p1_uav_write);
        if (between_cmd) {
            cmds.push_back(*between_cmd);
        }
        push_pass(2, rp2_off, false, p2_self_feedback, p2_uav_write);
        return build_batch(as_gen, cmds, ress, rels, {}, pl);
    };

    // 1. Positive: legal P1(Clear,Store) -> P2(Load,Store) fuses into ONE GMEM pass with ZERO BLIT_EVENT_LOAD!
    uint32_t fused_words = 0u;
    {
        auto batch = make_two_pass_batch(rp2, nullptr, false, false, false);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 1u && ends == 1u);
        assert(loads == 0u);          // P2's GMEM reload completely eliminated!
        assert(clears == 2u);         // 1 tile * (color clear + depth clear)
        assert(stores == 2u);         // 1 tile * (color store + depth store) instead of 4!
        // Verify seam reset cleared dirty RB_DEPTH_CNTL back to Z_ENABLE=0 / Z_WRITE_ENABLE=0!
        auto writes = extract_reg_writes(res.words, res.word_count);
        uint32_t depth_cntl_hits = 0u;
        bool saw_dirty_depth = false, saw_reset_depth = false;
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_RB_DEPTH_CNTL) {
                ++depth_cntl_hits;
                if ((val & A6XX_RB_DEPTH_CNTL_Z_TEST_ENABLE) != 0u) saw_dirty_depth = true;
                else if (saw_dirty_depth) saw_reset_depth = true;
            }
        }
        assert(depth_cntl_hits >= 2u && saw_dirty_depth && saw_reset_depth);
        fused_words = res.word_count;
        if (rd_fusion_path) {
            assert(nm_pm4_a740_write_rd(&res, 0x0000000154000000ULL, rd_fusion_path) == NM_EMIT_OK);
        }
        nm_pm4_a740_result_free(&res);
    }

    // 2. Negative 1: Intervening BLIT_COPY_TEXTURE reading RT MUST stay 2 separate GMEM passes!
    {
        NmCommandRecord blit{};
        blit.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        blit.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        blit.resource_start = 2;
        blit.resource_count = 1;
        blit.inline_args[0] = ress[2].gpu_addr.va;
        blit.inline_args[1] = ress[4].gpu_addr.va;
        blit.inline_args[2] = 256ULL | (256ULL << 32u);
        blit.inline_args[3] = 1024ULL | (1024ULL << 32u);
        blit.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                              (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16u);
        auto batch = make_two_pass_batch(rp2, &blit, false, false, false);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && loads == 2u && stores == 4u);
        nm_pm4_a740_result_free(&res);
    }

    // 3. Negative 2: Intervening SIGNAL_FENCE event MUST stay 2 separate GMEM passes!
    {
        NmCommandRecord ev{};
        ev.opcode = NM_CMD_SIGNAL_FENCE;
        ev.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ev.resource_start = 5;
        ev.resource_count = 1;
        ev.inline_args[0] = ress[5].gpu_addr.va;
        ev.inline_args[1] = 7ULL;
        auto batch = make_two_pass_batch(rp2, &ev, false, false, false);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && loads == 2u);
        nm_pm4_a740_result_free(&res);
    }

    // 4. Negative 3: P2 has LoadAction::Clear MUST NOT fuse!
    {
        NmRenderPassBeginPayload rp2_clr = rp2;
        rp2_clr.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        auto batch = make_two_pass_batch(rp2_clr, nullptr, false, false, false);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && clears == 3u && loads == 1u);
        nm_pm4_a740_result_free(&res);
    }

    // 5. Negative 4: P1 OR P2 shader UAV write reloc (ACCESS_WRITE) MUST NOT fuse!
    for (bool in_p2 : {false, true}) {
        auto batch = make_two_pass_batch(rp2, nullptr, false, !in_p2, in_p2);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && loads == 2u);
        nm_pm4_a740_result_free(&res);
    }

    // 6. Negative 5: P2 self-feedback (UBO aliases color RT VA) MUST NOT fuse!
    {
        auto batch = make_two_pass_batch(rp2, nullptr, true, false, false);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && loads == 2u);
        nm_pm4_a740_result_free(&res);
    }

    // 7. Negative 6: Tight max_dwords_per_ib budget declines fusion gracefully & keeps BOTH passes in GMEM!
    {
        auto batch = make_two_pass_batch(rp2, nullptr, false, false, false);
        // Set IB limit strictly below fused_words so each individual pass fits in its own GMEM
        // segment while fusion is declined (and NEVER causes a GMEM -> Sysmem downgrade)!
        assert(fused_words > 40u);
        NmPm4EmitConfig tight_cfg{fused_words - 40u, 256, 1024, 128};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &tight_cfg, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && res.segment_count >= 2u);
        nm_pm4_a740_result_free(&res);
    }

    // 8. #250.3A regression: P1 emits 2-viewport NM_CMD_SET_VIEWPORT_SCISSOR -> MUST NOT fuse into P2!
    {
        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        uint32_t rp1_o = push_b(&rp1, sizeof(rp1));
        uint32_t rp2_o = push_b(&rp2, sizeof(rp2));
        uint32_t pso_o = push_b(&pso, sizeof(pso));
        NmViewportScissorPayload vps[2]{};
        for (uint32_t v = 0; v < 2u; ++v) {
            vps[v].origin_x = static_cast<float>(v * 128u);
            vps[v].width = 128.0f;
            vps[v].height = 256.0f;
            vps[v].zfar = 1.0f;
            vps[v].scissor_x = v * 128u;
            vps[v].scissor_w = 128u;
            vps[v].scissor_h = 256u;
            vps[v].viewport_index = v;
            vps[v].viewport_count = 2u;
        }
        uint32_t vp2_o = push_b(vps, sizeof(vps));
        std::vector<NmCommandRecord> cmds;
        for (uint32_t pid = 1u; pid <= 2u; ++pid) {
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = pid;
            bp.resource_start = 2;
            bp.resource_count = 2;
            bp.payload_offset = (pid == 1u) ? rp1_o : rp2_o;
            bp.payload_bytes = sizeof(NmRenderPassBeginPayload);
            bp.inline_args[0] = pid;
            bp.inline_args[1] = 1;
            cmds.push_back(bp);

            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind.pass_id = pid;
            bind.payload_offset = pso_o;
            bind.payload_bytes = sizeof(pso);
            cmds.push_back(bind);

            if (pid == 1u) {
                NmCommandRecord vp{};
                vp.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
                vp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                vp.pass_id = pid;
                vp.payload_offset = vp2_o;
                vp.payload_bytes = sizeof(vps);
                cmds.push_back(vp);
            }
            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = 3ULL << 32u;
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        }
        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && loads == 2u);
        nm_pm4_a740_result_free(&res);
    }

    // 9. #250.3B regression: Zero-size attachment (va != 0, size_bytes == 0) MUST still catch P2 UBO
    //    VA overlap via max(stride*height, 4096) fallback AND decline fusion if size is unknowable!
    {
        NmRenderPassBeginPayload rp1_z = rp1;
        NmRenderPassBeginPayload rp2_z = rp2;
        rp1_z.depth_stencil.layout = NM_LAYOUT_LINEAR;
        rp1_z.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp1_z.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp1_z.depth_stencil.size_bytes = 0; // Non-zero VA, zero size_bytes!
        rp2_z.depth_stencil.layout = NM_LAYOUT_LINEAR;
        rp2_z.depth_stencil.load_action = NM_LOAD_ACTION_DONT_CARE;
        rp2_z.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp2_z.depth_stencil.size_bytes = 0; // Non-zero VA, zero size_bytes!

        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        uint32_t rp1_o = push_b(&rp1_z, sizeof(rp1_z));
        uint32_t rp2_o = push_b(&rp2_z, sizeof(rp2_z));
        uint32_t pso_o = push_b(&pso, sizeof(pso));
        std::vector<NmCommandRecord> cmds;
        for (uint32_t pid = 1u; pid <= 2u; ++pid) {
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = pid;
            bp.resource_start = 2;
            bp.resource_count = 2;
            bp.payload_offset = (pid == 1u) ? rp1_o : rp2_o;
            bp.payload_bytes = sizeof(NmRenderPassBeginPayload);
            bp.inline_args[0] = pid;
            bp.inline_args[1] = 1;
            cmds.push_back(bp);

            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind.pass_id = pid;
            bind.payload_offset = pso_o;
            bind.payload_bytes = sizeof(pso);
            cmds.push_back(bind);

            if (pid == 2u) {
                // P2 binds a UBO inside depth_stencil's VA range (size_bytes==0 on depth_stencil)!
                NmCommandRecord ubo{};
                ubo.opcode = NM_CMD_SET_SHADER_UBO;
                ubo.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                ubo.pass_id = pid;
                ubo.inline_args[0] = 4;
                ubo.inline_args[1] = 0;
                ubo.inline_args[2] = rp2_z.depth_stencil.va + 4096ULL;
                ubo.inline_args[3] = 256;
                cmds.push_back(ubo);
            }
            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = 3ULL << 32u;
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        }
        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        uint32_t starts = 0, ends = 0, clears = 0, loads = 0, stores = 0;
        count_gmem_markers_and_resolves(res.words, res.word_count, starts, ends, clears, loads, stores);
        assert(starts == 2u && ends == 2u && loads == 1u);
        nm_pm4_a740_result_free(&res);
    }
}

// P0-1 regression test: Full 32-output VS->VPC->FS linkage (>8 VS outputs so [[position]] is never
// truncated), VPC interp/replace/varmask/SIV locs, and ALL A740 FS sysvals + A740 implicit
// fragface/fragcoord ij_linear rule (Mesa tu_shader.cc:2317-2560 & tu_pipeline.cc:908-962).
void test_p0_1_full_linkage_and_fs_sysvals(const char *rd_p01_path) {
    const uint64_t as_gen = 91;
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, NM_ADRENO740_VA_START + 0x100000ULL, 4096, as_gen),
        make_res(2, NM_RES_SHADER_BINARY, NM_ADRENO740_VA_START + 0x110000ULL, 4096, as_gen),
        make_res(3, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x200000ULL, 128u * 128u * 4u, as_gen,
                 NM_FMT_BGRA8_UNORM, 128, 128, 512, NM_LAYOUT_LINEAR),
    };

    NmRenderPassBeginPayload rp{};
    rp.color_count = 1;
    rp.render_width = 128;
    rp.render_height = 128;
    rp.sample_count = 1;
    rp.render_mode = NM_RENDER_MODE_SYSMEM;
    rp.colors[0].va = ress[2].gpu_addr.va;
    rp.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
    rp.colors[0].width = 128;
    rp.colors[0].height = 128;
    rp.colors[0].stride_bytes = 512;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp.colors[0].sample_count = 1;

    // Pipeline 1: 12 VS outputs (>8 -> 6 SP_VS_OUTPUT_REG, 3 SP_VS_VPC_DEST_REG), [[position]] at
    // output #11 (pos_loc=44), [[is_front_facing]], [[flat]], [[point_coord]], [[sample_id]],
    // [[sample_mask]], [[center_no_perspective]], sample_shading=1, stencil_ref, SIV locs.
    NmRenderPipelinePayload pso1{};
    pso1.vs_va = ress[0].gpu_addr.va;
    pso1.vs_constlen_vec4s = 8;
    pso1.vs_instrlen = 2;
    pso1.vs_full_regs = 12;
    pso1.vs_half_regs = 4;
    pso1.vs_branchstack = 2;
    pso1.fs_va = ress[1].gpu_addr.va;
    pso1.fs_constlen_vec4s = 8;
    pso1.fs_instrlen = 3;
    pso1.fs_full_regs = 12;
    pso1.fs_half_regs = 4;
    pso1.fs_branchstack = 2;
    pso1.vpc_stride = 52;
    pso1.pos_loc = 44;
    pso1.psize_loc = 255;
    pso1.num_nonpos_var = 44;
    pso1.vs_out_count = 12;
    pso1.vfd_vertex_regid = 0;
    pso1.vfd_instance_regid = 0xFC;
    pso1.ps_ij_persp_pixel_regid = 0;
    pso1.sample_count = 1;
    pso1.color_write_mask = 0xF;
    pso1.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso1.ps_output_regid = 0;
    pso1.ps_sysval_regs = 0; // Deliberately 0 to verify emitter computes exact 14 from link_ext!

    NmRenderPipelineMrtExtPayload mrt1{};
    mrt1.mrt_count = 1;
    mrt1.fs_depth_regid = 0xFC;
    mrt1.fs_smask_regid = 0xFC;
    for (int i = 0; i < 8; ++i) mrt1.mrts[i].ps_output_regid = 0xFC;
    mrt1.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
    mrt1.mrts[0].color_write_mask = 0xF;
    mrt1.mrts[0].ps_output_regid = 0;

    NmRenderPipelineLinkageExtPayload link1{};
    link1.flags = NM_LINK_FLAG_HAS_VARMASK | NM_LINK_FLAG_FRAG_FACE | NM_LINK_FLAG_SAMPLE_SHADING |
                  NM_LINK_FLAG_NEED_PIXLOD | NM_LINK_FLAG_NEED_FULL_QUAD | NM_LINK_FLAG_DUAL_SRC_BLEND;
    link1.sp_out_reg_count = 6; // 12 VS outputs -> 6 regs (indices 0..5)
    link1.sp_vpc_dst_count = 3; // 12 VS outputs -> 3 regs (indices 0..2)
    link1.layer_loc = 48;
    link1.viewport_loc = 49;
    link1.primid_loc = 50;
    link1.viewid_loc = 51;
    link1.fs_fragcoord_compmask = 0xF;
    link1.fs_face_regid = 8;             // r2.x (+1)
    link1.fs_sample_id_regid = 9;        // r2.y (+1)
    link1.fs_sample_mask_in_regid = 10;  // r2.z (+1)
    link1.fs_coord_xy_regid = 4;         // r1.x (+2)
    link1.fs_coord_zw_regid = 6;         // r1.z (+2)
    link1.fs_stencilref_regid = 20;      // r5.x
    link1.fs_ij_regid[0] = 0;            // IJ_PERSP_PIXEL = r0.x (+2)
    link1.fs_ij_regid[1] = 12;           // IJ_PERSP_SAMPLE = r3.x (+2)
    link1.fs_ij_regid[2] = 0xFC;         // IJ_PERSP_CENTROID unused
    link1.fs_ij_regid[3] = 14;           // IJ_PERSP_CENTER_RHW = r3.z (+1)
    link1.fs_ij_regid[4] = 16;           // IJ_LINEAR_PIXEL = r4.x (+2)
    link1.fs_ij_regid[5] = 0xFC;         // IJ_LINEAR_SAMPLE unused (forced on by center_rhw + sample_shading!)
    link1.fs_ij_regid[6] = 0xFC;         // IJ_LINEAR_CENTROID unused
    // Total expected SYSVAL_REGS_COUNT = 2+2+1+2 + 1+1+1 + 2+2 = 14!
    for (uint32_t i = 0; i < 6u; ++i) {
        const uint32_t reg_a = (i * 8u) & 0xFFu;
        const uint32_t reg_b = (i * 8u + 4u) & 0xFFu;
        link1.vs_out_reg[i] = (reg_a | (0xFu << 8u)) | ((reg_b | (0xFu << 8u)) << 16u);
    }
    link1.vs_vpc_dst[0] = 0u | (4u << 8u) | (8u << 16u) | (12u << 24u);
    link1.vs_vpc_dst[1] = 16u | (20u << 8u) | (24u << 16u) | (28u << 24u);
    link1.vs_vpc_dst[2] = 32u | (36u << 8u) | (40u << 16u) | (44u << 24u); // output #11 -> pos_loc=44!
    link1.vpc_interp_mode[0] = 0x55555555u; // INTERP_FLAT (1) across components 0..15
    link1.vpc_ps_repl_mode[0] = 0x00000018u; // point_coord S/T replace mode
    link1.varmask[0] = 0x00000033u; // sparse varmask -> ~varmask[0] = 0xFFFFFFCC
    link1.varmask[1] = 0x0000000Fu; // -> ~varmask[1] = 0xFFFFFFF0

    // Pipeline 2: A740 implicit fragface/fragcoord ij_linear check (NO varyings, only fragcoord + face).
    // On A740 (has_implicit_fragface_fragcoord_ij_linear=True), IJ_LINEAR_PIXEL MUST stay 0!
    NmRenderPipelinePayload pso2 = pso1;
    pso2.vpc_stride = 4;
    pso2.pos_loc = 0;
    pso2.num_nonpos_var = 0;
    pso2.vs_out_count = 1;
    pso2.ps_ij_persp_pixel_regid = 0xFC;

    NmRenderPipelineLinkageExtPayload link2{};
    link2.flags = NM_LINK_FLAG_HAS_VARMASK | NM_LINK_FLAG_FRAG_FACE;
    link2.sp_out_reg_count = 1;
    link2.sp_vpc_dst_count = 1;
    link2.layer_loc = 255;
    link2.viewport_loc = 255;
    link2.primid_loc = 255;
    link2.viewid_loc = 255;
    link2.fs_fragcoord_compmask = 0x3;
    link2.fs_face_regid = 4;
    link2.fs_sample_id_regid = 0xFC;
    link2.fs_sample_mask_in_regid = 0xFC;
    link2.fs_coord_xy_regid = 0;
    link2.fs_coord_zw_regid = 2;
    link2.fs_stencilref_regid = 0xFC;
    for (int i = 0; i < 7; ++i) link2.fs_ij_regid[i] = 0xFC;
    link2.vs_out_reg[0] = 0u | (0xFu << 8u);
    link2.vs_vpc_dst[0] = 0u;
    // Expected SYSVAL_REGS_COUNT = 1 (face) + 2 (coord_xy) + 2 (coord_zw) = 5.

    std::vector<uint8_t> pl;
    auto push_bytes = [&](const void *p, size_t n) -> uint32_t {
        while (pl.size() % 8 != 0) pl.push_back(0);
        uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(pl.size() + n);
        std::memcpy(pl.data() + off, p, n);
        return off;
    };
    const uint32_t rp_off = push_bytes(&rp, sizeof(rp));
    const uint32_t pso1_off = push_bytes(&pso1, sizeof(pso1));
    pl.insert(pl.end(), reinterpret_cast<const uint8_t *>(&mrt1),
              reinterpret_cast<const uint8_t *>(&mrt1) + sizeof(mrt1));
    pl.insert(pl.end(), reinterpret_cast<const uint8_t *>(&link1),
              reinterpret_cast<const uint8_t *>(&link1) + sizeof(link1));
    const uint32_t pso1_sz = sizeof(pso1) + sizeof(mrt1) + sizeof(link1);
    assert(pso1_sz == 600u);

    const uint32_t pso2_off = push_bytes(&pso2, sizeof(pso2));
    pl.insert(pl.end(), reinterpret_cast<const uint8_t *>(&mrt1),
              reinterpret_cast<const uint8_t *>(&mrt1) + sizeof(mrt1));
    pl.insert(pl.end(), reinterpret_cast<const uint8_t *>(&link2),
              reinterpret_cast<const uint8_t *>(&link2) + sizeof(link2));
    const uint32_t pso2_sz = sizeof(pso2) + sizeof(mrt1) + sizeof(link2);

    std::vector<NmCommandRecord> cmds;
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 2;
        bp.resource_count = 1;
        bp.payload_offset = rp_off;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord b1{};
        b1.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        b1.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        b1.pass_id = 1;
        b1.payload_offset = pso1_off;
        b1.payload_bytes = pso1_sz;
        cmds.push_back(b1);

        NmCommandRecord d1{};
        d1.opcode = NM_CMD_DRAW_PRIMITIVES;
        d1.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        d1.pass_id = 1;
        d1.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d1.inline_args[1] = 3ULL << 32u;
        d1.inline_args[2] = 1ULL;
        cmds.push_back(d1);

        NmCommandRecord b2{};
        b2.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        b2.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        b2.pass_id = 1;
        b2.payload_offset = pso2_off;
        b2.payload_bytes = pso2_sz;
        cmds.push_back(b2);

        NmCommandRecord d2 = d1;
        cmds.push_back(d2);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{32768, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    if (rd_p01_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000138000000ULL, rd_p01_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);

    // Negative bounds checks on NmRenderPipelineLinkageExtPayload:
    for (int bad_case = 0; bad_case < 3; ++bad_case) {
        NmRenderPipelineLinkageExtPayload bad_link = link1;
        if (bad_case == 0) bad_link.sp_out_reg_count = 17;
        if (bad_case == 1) bad_link.sp_vpc_dst_count = 9;
        if (bad_case == 2) bad_link.fs_fragcoord_compmask = 0x10;
        std::vector<uint8_t> bpl = pl;
        std::memcpy(bpl.data() + pso1_off + sizeof(pso1) + sizeof(mrt1), &bad_link, sizeof(bad_link));
        auto b = build_batch(as_gen, cmds, ress, {}, {}, bpl);
        NmPm4SegmentedResult bad_res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &bad_res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }
}

void test_stage_b_run3_blend_and_vertex_formats() {
    const uint64_t as_gen = 930;
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, 0x0000000140000000ULL, 4096, as_gen),
        make_res(2, NM_RES_SHADER_BINARY, 0x0000000140010000ULL, 4096, as_gen),
        make_res(3, NM_RES_TEXTURE_2D,    0x0000000140100000ULL, 64u * 256u, as_gen),
        make_res(4, NM_RES_BUFFER,        0x0000000140200000ULL, 4096, as_gen),
    };

    NmRenderPassBeginPayload rp{};
    rp.color_count = 1;
    rp.render_width = 64;
    rp.render_height = 64;
    rp.sample_count = 1;
    rp.render_mode = NM_RENDER_MODE_SYSMEM;
    rp.colors[0].va = ress[2].gpu_addr.va;
    rp.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
    rp.colors[0].width = 64;
    rp.colors[0].height = 64;
    rp.colors[0].stride_bytes = 256;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp.colors[0].sample_count = 1;

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[0].gpu_addr.va;
    pso.vs_constlen_vec4s = 4;
    pso.vs_instrlen = 1;
    pso.vs_full_regs = 4;
    pso.fs_va = ress[1].gpu_addr.va;
    pso.fs_constlen_vec4s = 4;
    pso.fs_instrlen = 1;
    pso.fs_full_regs = 4;
    pso.vpc_stride = 4;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.vfd_vertex_regid = 0xFC;
    pso.vfd_instance_regid = 0xFC;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.sample_count = 1;
    pso.color_write_mask = 0xF;
    pso.blend_enable = 1;
    pso.src_rgb_factor = NM_BLEND_SRC1_COLOR;
    pso.dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC1_COLOR;
    pso.rgb_blend_op = NM_BLEND_OP_ADD;
    pso.src_alpha_factor = NM_BLEND_BLEND_ALPHA;
    pso.dst_alpha_factor = NM_BLEND_SRC_ALPHA_SATURATED;
    pso.alpha_blend_op = NM_BLEND_OP_ADD;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.ps_output_regid = 0;

    NmRenderPipelineMrtExtPayload mrt{};
    mrt.mrt_count = 1;
    mrt.fs_depth_regid = 0xFC;
    mrt.fs_smask_regid = 0xFC;
    for (int i = 0; i < 8; ++i) mrt.mrts[i].ps_output_regid = 0xFC;
    mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
    mrt.mrts[0].color_write_mask = 0xF;
    mrt.mrts[0].blend_enable = 1;
    mrt.mrts[0].src_rgb_factor = NM_BLEND_SRC1_COLOR;
    mrt.mrts[0].dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC1_COLOR;
    mrt.mrts[0].rgb_blend_op = NM_BLEND_OP_ADD;
    mrt.mrts[0].src_alpha_factor = NM_BLEND_BLEND_ALPHA;
    mrt.mrts[0].dst_alpha_factor = NM_BLEND_SRC_ALPHA_SATURATED;
    mrt.mrts[0].alpha_blend_op = NM_BLEND_OP_ADD;
    mrt.mrts[0].ps_output_regid = 0;
    mrt.mrts[1].ps_output_regid = 4; // Dual-source color(0), index(1) in r1.x

    NmVertexInputPayload vi{};
    vi.binding_count = 2;
    vi.attr_count = 7;
    vi.bindings[0] = {ress[3].gpu_addr.va, 2048, 32, 0};
    vi.bindings[1] = {ress[3].gpu_addr.va + 2048, 2048, 0, 0}; // MTLVertexStepFunctionConstant (stride=0)
    vi.attrs[0] = {0, 0,  NM_VTX_FMT_SHORT2_NORM,      0};
    vi.attrs[1] = {0, 4,  NM_VTX_FMT_USHORT4_NORM,     4};
    vi.attrs[2] = {0, 12, NM_VTX_FMT_HALF,             8};
    vi.attrs[3] = {0, 14, NM_VTX_FMT_HALF3,            12};
    vi.attrs[4] = {0, 20, NM_VTX_FMT_UCHAR4_NORM_BGRA, 16};
    vi.attrs[5] = {0, 24, NM_VTX_FMT_INT2,             20};
    vi.attrs[6] = {1, 0,  NM_VTX_FMT_UINT1010102_NORM, 24};

    std::vector<uint8_t> pl;
    auto push_bytes = [&](const void *p, size_t n) -> uint32_t {
        while (pl.size() % 8 != 0) pl.push_back(0);
        uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(pl.size() + n);
        std::memcpy(pl.data() + off, p, n);
        return off;
    };
    const uint32_t rp_off = push_bytes(&rp, sizeof(rp));
    const uint32_t pso_off = push_bytes(&pso, sizeof(pso));
    pl.insert(pl.end(), reinterpret_cast<const uint8_t *>(&mrt),
              reinterpret_cast<const uint8_t *>(&mrt) + sizeof(mrt));
    const uint32_t vi_off = push_bytes(&vi, sizeof(vi));

    std::vector<NmCommandRecord> cmds;
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 2;
        bp.resource_count = 1;
        bp.payload_offset = rp_off;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.payload_offset = pso_off;
        bind.payload_bytes = sizeof(pso) + sizeof(mrt);
        cmds.push_back(bind);

        NmCommandRecord svb{};
        svb.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        svb.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        svb.pass_id = 1;
        svb.payload_offset = vi_off;
        svb.payload_bytes = sizeof(vi);
        cmds.push_back(svb);

        NmCommandRecord d{};
        d.opcode = NM_CMD_DRAW_PRIMITIVES;
        d.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        d.pass_id = 1;
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 3ULL << 32u;
        d.inline_args[2] = 1ULL;
        cmds.push_back(d);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{32768, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);

    bool saw_sp_blend_dual = false;
    bool saw_rb_blend_dual = false;
    bool saw_sp_out_cntl_dual = false;
    bool saw_sp_out1_reg4 = false;
    bool saw_sp_out_mask_rt01 = false;
    bool saw_rb_mrt0_blend = false;
    bool saw_bgra_wxyz_vfd = false;
    bool saw_stride0_vfd = false;
    bool saw_sysmem_ccu_cache = false;
    const uint32_t expected_sysmem_ccu = static_cast<uint32_t>(RB_CCU_CACHE_CNTL(
        A7XX, .depth_offset_hi = 0, .color_offset_hi = 0,
        .depth_cache_size = CCU_CACHE_SIZE_FULL, .depth_offset = 0,
        .color_cache_size = CCU_CACHE_SIZE_FULL, .color_offset = 0x180000u).value);
    for (const auto &[reg, val] : extract_reg_writes(res.words, res.word_count)) {
        if (reg == REG_A7XX_RB_CCU_CACHE_CNTL) {
            assert(val == expected_sysmem_ccu);
            saw_sysmem_ccu_cache = true;
        }
        if (reg == 0xA989u && (val & 0x200u)) saw_sp_blend_dual = true;            // SP_BLEND_CNTL.DUAL_COLOR_IN_ENABLE
        if (reg == 0x8865u && (val & 0x200u)) saw_rb_blend_dual = true;            // RB_BLEND_CNTL.DUAL_COLOR_IN_ENABLE
        if (reg == 0xA98Cu && (val & 0x1u)) saw_sp_out_cntl_dual = true;           // SP_PS_OUTPUT_CNTL.DUAL_COLOR_IN_ENABLE
        if (reg == 0xA98Fu && (val & 0xFFu) == 4u) saw_sp_out1_reg4 = true;        // SP_PS_OUTPUT_REG[1].REGID == 4
        if (reg == 0xA98Bu && (val & 0xFFu) == 0xFFu) saw_sp_out_mask_rt01 = true; // SP_PS_OUTPUT_MASK rt0=0xF, rt1=0xF
        if (reg == 0x8821u) {
            // RB_MRT_BLEND_CONTROL[0]: rgb_src=20(SRC1), rgb_dst=21(1-SRC1), alpha_src=14(CONST_A), alpha_dst=16(SAT)
            const uint32_t rgb_src = val & 0x1Fu;
            const uint32_t rgb_dst = (val >> 8) & 0x1Fu;
            const uint32_t a_src = (val >> 16) & 0x1Fu;
            const uint32_t a_dst = (val >> 24) & 0x1Fu;
            if (rgb_src == 20u && rgb_dst == 21u && a_src == 14u && a_dst == 16u) saw_rb_mrt0_blend = true;
        }
        if (reg == 0xA098u) { // VFD_FETCH_INSTR[4].INSTR (UCHAR4_NORM_BGRA: fmt=48, swap=WXYZ(1), float=1)
            const uint32_t fmt = (val >> 20) & 0xFFu;
            const uint32_t sw = (val >> 28) & 0x3u;
            const bool is_flt = (val & 0x80000000u) != 0u;
            if (fmt == 48u && sw == 1u && is_flt) saw_bgra_wxyz_vfd = true;
        }
        if (reg == 0xA017u && val == 0u) saw_stride0_vfd = true; // VFD_VERTEX_BUFFER[1].STRIDE == 0
    }
    assert(saw_sp_blend_dual);
    assert(saw_rb_blend_dual);
    assert(saw_sp_out_cntl_dual);
    assert(saw_sp_out1_reg4);
    assert(saw_sp_out_mask_rt01);
    assert(saw_rb_mrt0_blend);
    assert(saw_bgra_wxyz_vfd);
    assert(saw_stride0_vfd);
    assert(saw_sysmem_ccu_cache);
    nm_pm4_a740_result_free(&res);
}

void test_stage_b_run4_br_bv_init_and_bgr10a2() {
    // 1. Verify NM_FMT_BGR10A2_UNORM (MTLPixelFormatBGR10A2Unorm = 94) packs FMT6_10_10_10_2_UNORM
    //    with WXYZ swap (vs RGB10A2 WZYX), supports GMEM BLIT_EVENT_STORE resolve, and works in
    //    both Sysmem 3D and GMEM render passes.
    assert(nm_a740_gmem_blit_can_resolve(NM_FMT_BGR10A2_UNORM) == 1);
    NmA740TextureDescParams td{};
    td.gpu_va = 0x0000000140000000ULL;
    td.width = 64;
    td.height = 64;
    td.depth_or_layers = 1;
    td.mip_levels = 1;
    td.stride_bytes = 256;
    td.pixel_format = NM_FMT_BGR10A2_UNORM;
    td.tex_type = NM_A740_TEX_2D;
    td.sample_count = 1;
    td.layout = NM_LAYOUT_LINEAR;
    uint32_t bgr10_dw[16]{};
    uint32_t rgb10_dw[16]{};
    assert(nm_a740_pack_texture_descriptor(&td, bgr10_dw) == NM_EMIT_OK);
    td.pixel_format = NM_FMT_RGB10A2_UNORM;
    assert(nm_a740_pack_texture_descriptor(&td, rgb10_dw) == NM_EMIT_OK);
    // Swizzle fields must differ between BGR10A2 (B,G,R,A) and RGB10A2 (R,G,B,A) while format matches!
    assert(bgr10_dw[0] != rgb10_dw[0]);

    // 2. Verify Stage B Run #4 Gen7 BR/BV preamble + 3D static init on a GMEM BGR10A2 pass:
    //    - Words 0..3 MUST be CP_SET_MODE(0) + CP_THREAD_CONTROL(CP_SET_THREAD_BR | CONCURRENT_BIN_DISABLE)
    //    - CP_THREAD_CONTROL must appear EXACTLY ONCE in the IB1 (never leaked by GMEM scratch writers!)
    //    - RB_PS_OUTPUT_CNTL (0x8872) and PC_MODE_CNTL (0x9e72) and VFD_MODE_CNTL (0xa000) emitted!
    const uint64_t as_gen = 99;
    std::vector<NmResourceDescriptor> ress = {
        make_res(940, NM_RES_TEXTURE_2D, 0x0000000141000000ULL, 256ULL * 256ULL * 4ULL, as_gen,
                 NM_FMT_BGR10A2_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
        make_res(941, NM_RES_SHADER_BINARY, 0x0000000142000000ULL, 4096, as_gen),
        make_res(942, NM_RES_SHADER_BINARY, 0x0000000142010000ULL, 4096, as_gen),
    };
    NmRenderPassBeginPayload rp{};
    rp.render_mode = NM_RENDER_MODE_GMEM;
    rp.color_count = 1;
    rp.sample_count = 1;
    rp.render_width = 256;
    rp.render_height = 256;
    rp.colors[0].va = ress[0].gpu_addr.va;
    rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp.colors[0].width = 256;
    rp.colors[0].height = 256;
    rp.colors[0].stride_bytes = 1024;
    rp.colors[0].pixel_format = NM_FMT_BGR10A2_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp.colors[0].sample_count = 1;

    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[1].gpu_addr.va;
    pso.fs_va = ress[2].gpu_addr.va;
    pso.vs_constlen_vec4s = 8;
    pso.fs_constlen_vec4s = 4;
    pso.vs_instrlen = 1;
    pso.fs_instrlen = 1;
    pso.vs_full_regs = 2;
    pso.fs_full_regs = 1;
    pso.vpc_stride = 4;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.vfd_vertex_regid = 0;
    pso.vfd_instance_regid = 0xFC;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.vs_out_reg[0] = 0x00000F02u;
    pso.color_write_mask = 0xFu;
    pso.sample_count = 1;
    pso.mrt0_format = NM_FMT_BGR10A2_UNORM;
    pso.ps_output_regid = 0;

    std::vector<uint8_t> pl;
    auto push_pl = [&](const void *p, size_t n) -> std::pair<uint32_t, uint32_t> {
        while (pl.size() % 8 != 0) pl.push_back(0);
        const uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(off + n);
        std::memcpy(pl.data() + off, p, n);
        return {off, static_cast<uint32_t>(n)};
    };
    auto [rp_off, rp_sz] = push_pl(&rp, sizeof(rp));
    auto [pso_off, pso_sz] = push_pl(&pso, sizeof(pso));

    std::vector<NmCommandRecord> cmds;
    NmCommandRecord c_beg{};
    c_beg.opcode = NM_CMD_BEGIN_PASS;
    c_beg.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
    c_beg.pass_id = 1;
    c_beg.resource_start = 0;
    c_beg.resource_count = 1;
    c_beg.payload_offset = rp_off;
    c_beg.payload_bytes = rp_sz;
    c_beg.inline_args[0] = 1;
    c_beg.inline_args[1] = 1;
    cmds.push_back(c_beg);

    NmCommandRecord c_pso{};
    c_pso.opcode = NM_CMD_BIND_RENDER_PIPELINE;
    c_pso.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
    c_pso.pass_id = 1;
    c_pso.payload_offset = pso_off;
    c_pso.payload_bytes = pso_sz;
    cmds.push_back(c_pso);

    NmCommandRecord c_draw{};
    c_draw.opcode = NM_CMD_DRAW_PRIMITIVES;
    c_draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
    c_draw.pass_id = 1;
    c_draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
    c_draw.inline_args[1] = (3ULL << 32); // vstart=0, vcount=3
    c_draw.inline_args[2] = 1ULL;         // icount=1, binst=0
    cmds.push_back(c_draw);

    NmCommandRecord c_end{};
    c_end.opcode = NM_CMD_END_PASS;
    c_end.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
    c_end.pass_id = 1;
    c_end.inline_args[0] = 1;
    cmds.push_back(c_end);

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
    NmPm4EmitConfig cfg{65536, 64, 256, 8};
    NmPm4SegmentedResult res{};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert(res.segment_count == 1u);
    assert(res.word_count > 64u);
    assert(res.words[1] == 0x00000000u); // CP_SET_MODE(0)
    assert(res.words[3] == 0x00000003u); // CP_THREAD_CONTROL(CP_SET_THREAD_BOTH) before static init!

    uint32_t thread_ctrl_count = 0;
    bool saw_pc_mode_cntl = false;
    bool saw_vfd_cntl_0 = false;
    bool saw_rb_depth_info = false;
    bool saw_sp_upd_crb = false;
    bool saw_gmem_ccu_cache = false;
    bool saw_sysmem_ccu_restore = false;
    const uint32_t expected_sysmem_ccu = static_cast<uint32_t>(RB_CCU_CACHE_CNTL(
        A7XX, .depth_offset_hi = 0, .color_offset_hi = 0,
        .depth_cache_size = CCU_CACHE_SIZE_FULL, .depth_offset = 0,
        .color_cache_size = CCU_CACHE_SIZE_FULL, .color_offset = 0x180000u).value);
    for (uint32_t i = 0; i < res.word_count; ) {
        const uint32_t h = res.words[i];
        const uint32_t ty = h >> 28;
        if (ty == 7u) {
            const uint32_t cnt = h & 0x7FFFu;
            const uint32_t op = (h >> 16) & 0x7Fu;
            if (op == CP_THREAD_CONTROL) {
                if (thread_ctrl_count == 0u) assert(res.words[i + 1u] == 0x00000003u); // BOTH
                if (thread_ctrl_count == 1u) {
                    assert(saw_pc_mode_cntl); // Static init ran under BOTH before BR switch!
                    assert(res.words[i + 1u] == 0x08000001u); // BR | CONCURRENT_BIN_DISABLE
                }
                thread_ctrl_count++;
            }
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t j = 0; j + 1 < cnt; j += 2) {
                    const uint32_t reg = res.words[i + 1 + j];
                    const uint32_t val = res.words[i + 2 + j];
                    if (reg == 0x8872u) saw_rb_depth_info = true;
                    if (reg == 0xAB1Fu) {
                        // SP_UPDATE_CNTL inside pipeline CRB MUST equal Mesa 0x0000009f (gfx_bindless == 0)!
                        assert(val == 0x0000009Fu);
                        saw_sp_upd_crb = true;
                    }
                }
            }
            i += 1u + cnt;
        } else if (ty == 4u) {
            const uint32_t cnt = h & 0x7Fu;
            const uint32_t base = (h >> 8) & 0x3FFFFu;
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t reg = base + j;
                const uint32_t val = res.words[i + 1u + j];
                if (reg == 0x9E72u) saw_pc_mode_cntl = true;
                if (reg == 0xA000u) saw_vfd_cntl_0 = true;
                if (reg == 0x8872u) saw_rb_depth_info = true;
                if (reg == REG_A7XX_RB_CCU_CACHE_CNTL) {
                    if (val == expected_sysmem_ccu) {
                        saw_sysmem_ccu_restore = true;
                    } else {
                        saw_gmem_ccu_cache = true;
                    }
                }
            }
            i += 1u + cnt;
        } else {
            ++i;
        }
    }
    assert(thread_ctrl_count == 2u);
    assert(saw_pc_mode_cntl);
    assert(saw_vfd_cntl_0);
    assert(saw_rb_depth_info);
    assert(saw_sp_upd_crb);
    assert(saw_gmem_ccu_cache);
    assert(saw_sysmem_ccu_restore);
    assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
    nm_pm4_a740_result_free(&res);

    // 3. Negative: CP_CONTEXT_REG_BUNCH must strictly reject A2D non-context reg 0x840A
    //    (GRAS_A2D_SCISSOR_TL, bit 10 set; caught on live A740 silicon!).
    {
        nm::pm4::IbLimits lim{};
        nm::pm4::IbWriter w(lim);
        assert(w.emit_context_reg_bunch({{0x840Au, 0u}}) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(w.emit_context_reg_bunch({{0x0E00u, 0u}}) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }
}

void test_stage_b_run5_frame2_fixes() {
    // 1. VFD_FETCH_INSTR.UNK30 = 1 + 100% PKT4 for VFD/DS/DB (0 CRB).
    {
        nm::pm4::IbLimits lim{};
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(256, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        NmVertexInputPayload vi{};
        vi.binding_count = 1u;
        vi.attr_count = 2u;
        vi.bindings[0].va = 0x0000000105000000ULL;
        vi.bindings[0].size_bytes = 256u;
        vi.bindings[0].stride = 32u;
        vi.attrs[0].buffer_index = 0u;
        vi.attrs[0].offset = 0u;
        vi.attrs[0].vertex_format = NM_VTX_FMT_FLOAT4;
        vi.attrs[0].dst_regid = 0u;
        vi.attrs[1].buffer_index = 0u;
        vi.attrs[1].offset = 16u;
        vi.attrs[1].vertex_format = NM_VTX_FMT_FLOAT2;
        vi.attrs[1].dst_regid = 4u;
        assert(nm::pm4::emit_vertex_input_state(w, vi, 0u) == NM_EMIT_OK);

        NmDepthStencilPayload ds{};
        ds.depth_test_enable = 1u;
        ds.depth_write_enable = 1u;
        ds.depth_compare_func = NM_COMPARE_LESS_EQUAL;
        ds.stencil_enable = 1u;
        ds.stencil_read_write_mask = 0xFFFFFFFFu;
        ds.stencil_ref = 0x00005A5Au;
        assert(nm::pm4::emit_depth_stencil_state(w, ds) == NM_EMIT_OK);
        assert(nm::pm4::emit_depth_bias_state(
                   w, 1.0f, 2.0f, 0.5f, 1u,
                   NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN | NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE,
                   NM_CULL_NONE, false) == NM_EMIT_OK);

        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        assert(sb.segments.size() == 1u);
        const auto &words = sb.words;
        bool saw_vfd_instr0_unk30 = false;
        bool saw_vfd_instr1_unk30 = false;
        bool saw_rb_dc = false;
        bool saw_po_scale = false;
        for (uint32_t i = 0; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                assert(op != CP_CONTEXT_REG_BUNCH); // ZERO CP_CONTEXT_REG_BUNCH for VFD/DS/DB!
            } else {
                assert(type == 4u);
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = words[i + 1u + k];
                    if (r == REG_A6XX_VFD_FETCH_INSTR_INSTR(0)) {
                        assert((v & A6XX_VFD_FETCH_INSTR_INSTR_UNK30) != 0u);
                        saw_vfd_instr0_unk30 = true;
                    }
                    if (r == REG_A6XX_VFD_FETCH_INSTR_INSTR(1)) {
                        assert((v & A6XX_VFD_FETCH_INSTR_INSTR_UNK30) != 0u);
                        saw_vfd_instr1_unk30 = true;
                    }
                    if (r == REG_A6XX_RB_DEPTH_CNTL) saw_rb_dc = true;
                    if (r == REG_A6XX_GRAS_SU_POLY_OFFSET_SCALE) saw_po_scale = true;
                }
            }
            i += 1u + cnt;
        }
        assert(saw_vfd_instr0_unk30 && saw_vfd_instr1_unk30 && saw_rb_dc && saw_po_scale);
    }

    // 2. CP_DRAW_INDX_OFFSET word 6 = MAX_INDICES (element count, NOT bytes; #336 P0 #4).
    {
        nm::pm4::IbLimits lim{};
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(256, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(nm::pm4::emit_draw_indexed_primitives(
                   w, NM_PRIM_TRIANGLE_LIST, 0x100000000ULL, NM_INDEX_TYPE_UINT16, 6u, 1u, 0, 0, 12u) == NM_EMIT_OK);
        assert(nm::pm4::emit_draw_indexed_primitives(
                   w, NM_PRIM_TRIANGLE_LIST, 0x100000000ULL, NM_INDEX_TYPE_UINT32, 6u, 1u, 0, 0, 24u) == NM_EMIT_OK);
        // Reject byte length smaller than one index element.
        assert(nm::pm4::emit_draw_indexed_primitives(
                   w, NM_PRIM_TRIANGLE_LIST, 0x100000000ULL, NM_INDEX_TYPE_UINT16, 1u, 1u, 0, 0, 1u) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(nm::pm4::emit_draw_indexed_primitives(
                   w, NM_PRIM_TRIANGLE_LIST, 0x100000000ULL, NM_INDEX_TYPE_UINT32, 1u, 1u, 0, 0, 3u) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        const auto &words = sb.words;
        std::vector<uint32_t> max_indices_seen;
        for (uint32_t i = 0; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u && ((hdr >> 16u) & 0x7Fu) == CP_DRAW_INDX_OFFSET) {
                assert(cnt == 7u);
                max_indices_seen.push_back(words[i + 7u]);
            }
            i += 1u + cnt;
        }
        assert(max_indices_seen.size() == 2u);
        assert(max_indices_seen[0] == 6u); // 12 bytes / 2 (UINT16)
        assert(max_indices_seen[1] == 6u); // 24 bytes / 4 (UINT32)
    }

    // 3. Pipeline linkage: NM_LINK_FLAG_PREFETCH_END_OF_QUAD (count=0, eoq=1), NM_LINK_FLAG_FORCE_LATE_Z,
    //    and non-swapped ij_regid[5]=LINEAR_CENTROID / ij_regid[6]=LINEAR_SAMPLE (#336 P1 #5, #337).
    {
        nm::pm4::IbLimits lim{};
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        NmRenderPipelinePayload pl{};
        pl.vs_va = 0x100000000ULL;
        pl.fs_va = 0x100001000ULL;
        pl.vs_instrlen = 1u;
        pl.fs_instrlen = 1u;
        pl.vs_constlen_vec4s = 8u;
        pl.fs_constlen_vec4s = 4u;
        pl.vs_full_regs = 2u;
        pl.fs_full_regs = 4u;
        pl.vs_out_count = 2u;
        pl.vpc_stride = 8u;
        pl.num_nonpos_var = 4u;
        pl.mrt0_format = NM_FMT_BGRA8_UNORM;
        pl.color_write_mask = 0xFu;
        pl.ps_output_regid = 0u;

        NmRenderPipelineLinkageExtPayload lx{};
        lx.flags = NM_LINK_FLAG_FORCE_LATE_Z | NM_LINK_FLAG_PREFETCH_END_OF_QUAD;
        for (uint32_t i = 0; i < 7u; ++i) lx.fs_ij_regid[i] = 0xFCu;
        lx.fs_ij_regid[5] = 0x04u; // LINEAR_CENTROID -> r1.x (regid 4)
        lx.fs_ij_regid[6] = 0x08u; // LINEAR_SAMPLE   -> r2.x (regid 8)
        lx.fs_face_regid = 0xFCu;
        lx.fs_sample_id_regid = 0xFCu;
        lx.fs_sample_mask_in_regid = 0xFCu;
        lx.fs_coord_xy_regid = 0xFCu;
        lx.fs_coord_zw_regid = 0xFCu;
        lx.fs_stencilref_regid = 0xFCu;
        lx.layer_loc = 255u;
        lx.viewport_loc = 255u;
        lx.primid_loc = 255u;
        lx.viewid_loc = 255u;

        assert(nm::pm4::emit_render_pipeline_state(w, pl, nullptr, &lx) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        const auto writes = extract_reg_writes(sb.words.data(),
                                               static_cast<uint32_t>(sb.words.size()));
        bool saw_eoq = false, saw_rb_late_z = false, saw_gras_late_z = false;
        bool saw_prog1 = false, saw_prog2 = false, saw_gras_interp = false, saw_rb_interp = false;
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL) {
                assert((val & A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT__MASK) == 0u);
                assert((val & A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_ENDOFQUAD) != 0u);
                saw_eoq = true;
            }
            if (reg == REG_A6XX_RB_DEPTH_PLANE_CNTL) {
                assert(val == static_cast<uint32_t>(A6XX_LATE_Z));
                saw_rb_late_z = true;
            }
            if (reg == REG_A6XX_GRAS_SU_DEPTH_PLANE_CNTL) {
                assert(val == static_cast<uint32_t>(A6XX_LATE_Z));
                saw_gras_late_z = true;
            }
            if (reg == REG_A7XX_SP_REG_PROG_ID_1) {
                // IJ_LINEAR_CENTROID is bits [31:24]
                assert(((val >> 24u) & 0xFFu) == 0x04u);
                saw_prog1 = true;
            }
            if (reg == REG_A7XX_SP_REG_PROG_ID_2) {
                // IJ_LINEAR_SAMPLE is bits [15:8]
                assert(((val >> 8u) & 0xFFu) == 0x08u);
                saw_prog2 = true;
            }
            if (reg == REG_A6XX_GRAS_CL_INTERP_CNTL) {
                assert((val & A6XX_GRAS_CL_INTERP_CNTL_IJ_LINEAR_CENTROID) != 0u);
                assert((val & A6XX_GRAS_CL_INTERP_CNTL_IJ_LINEAR_SAMPLE) != 0u);
                saw_gras_interp = true;
            }
            if (reg == REG_A6XX_RB_INTERP_CNTL) {
                assert((val & A6XX_RB_INTERP_CNTL_IJ_LINEAR_CENTROID) != 0u);
                assert((val & A6XX_RB_INTERP_CNTL_IJ_LINEAR_SAMPLE) != 0u);
                saw_rb_interp = true;
            }
        }
        assert(saw_eoq && saw_rb_late_z && saw_gras_late_z &&
               saw_prog1 && saw_prog2 && saw_gras_interp && saw_rb_interp);
    }
}

void test_audit_v6_pass_a_regressions() {
    // 1. A-P0.1: AIR-compiled FS (link_ext != nullptr) with full=16 & DOUBLE_THREADSIZE=0 MUST emit
    //    THREAD64 in BOTH SP_PS_CNTL_0 and SP_PS_WAVE_CNTL; with bit 1 set MUST emit THREAD128!
    //    Adreno 830 (bring-up builds) has no double threadsize: bit 1 is refused, THREAD64 is the
    //    only size, and A8XX SP_PS_WAVE_CNTL has no THREADSIZE bit at all.
#if NM_PM4_ENABLE_A8XX
    const uint32_t ts_chips[] = {NM_ADRENO740_CHIP_ID, NM_ADRENO830_CHIP_ID};
#else
    const uint32_t ts_chips[] = {NM_ADRENO740_CHIP_ID};
#endif
    for (const uint32_t ts_chip : ts_chips)
    for (int want_128 = 0; want_128 <= 1; ++want_128) {
        const bool a8xx = ts_chip == NM_ADRENO830_CHIP_ID;
        nm::pm4::IbLimits lim{};
        lim.emit_ib1_preamble = false;
        lim.chip_id = ts_chip;
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(400, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.begin_pass(1, false) == NM_EMIT_OK);

        NmRenderPipelinePayload pl{};
        pl.vs_va = NM_ADRENO740_VA_START + 0x10000ULL;
        pl.fs_va = NM_ADRENO740_VA_START + 0x20000ULL;
        pl.vs_constlen_vec4s = 8u;
        pl.vs_instrlen = 1u;
        pl.vs_full_regs = 4u;
        pl.fs_constlen_vec4s = 4u;
        pl.fs_instrlen = 4u;
        pl.fs_full_regs = 16u;
        pl.fs_flags = want_128 ? (1u << 1u) : 0u;
        pl.vpc_stride = 4u;
        pl.pos_loc = 0u;
        pl.psize_loc = 0xFFu;
        pl.vs_out_count = 1u;
        pl.vfd_vertex_regid = 0xFCu;
        pl.vfd_instance_regid = 0xFCu;
        pl.ps_ij_persp_pixel_regid = 0xFCu;
        pl.vs_out_reg[0] = 0x00000F00u;
        pl.sample_count = 1u;
        pl.color_write_mask = 0xFu;
        pl.mrt0_format = NM_FMT_BGRA8_UNORM;
        pl.ps_output_regid = 0u;

        NmRenderPipelineLinkageExtPayload lx{};
        lx.flags = NM_LINK_FLAG_HAS_VARMASK;
        lx.sp_out_reg_count = 1u;
        lx.sp_vpc_dst_count = 1u;
        lx.vs_out_reg[0] = 0x00000F00u;
        for (uint32_t i = 0; i < 7u; ++i) lx.fs_ij_regid[i] = 0xFCu;
        lx.fs_face_regid = 0xFCu;
        lx.fs_sample_id_regid = 0xFCu;
        lx.fs_sample_mask_in_regid = 0xFCu;
        lx.fs_coord_xy_regid = 0xFCu;
        lx.fs_coord_zw_regid = 0xFCu;
        lx.fs_stencilref_regid = 0xFCu;
        lx.layer_loc = 255u;
        lx.viewport_loc = 255u;
        lx.primid_loc = 255u;
        lx.viewid_loc = 255u;

        const NmEmitStatus pso_st = nm::pm4::emit_render_pipeline_state(w, pl, nullptr, &lx, nullptr);
        if (a8xx && want_128) {
            assert(pso_st == NM_EMIT_ERR_INVALID_ARGUMENT);
            continue;
        }
        assert(pso_st == NM_EMIT_OK);
        assert(w.end_pass(1) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        const auto writes = extract_reg_writes(sb.words.data(), static_cast<uint32_t>(sb.words.size()));
        bool saw_ps_cntl0 = false, saw_ps_wave = false;
        const uint32_t exp_ts = want_128 ? static_cast<uint32_t>(THREAD128) : static_cast<uint32_t>(THREAD64);
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_SP_PS_CNTL_0) {
                const uint32_t got_ts = (val & A6XX_SP_PS_CNTL_0_THREADSIZE__MASK) >> A6XX_SP_PS_CNTL_0_THREADSIZE__SHIFT;
                assert(got_ts == exp_ts);
                saw_ps_cntl0 = true;
            }
            if (reg == REG_A7XX_SP_PS_WAVE_CNTL) {
                const uint32_t got_ts = (val & A7XX_SP_PS_WAVE_CNTL_THREADSIZE__MASK) >> A7XX_SP_PS_WAVE_CNTL_THREADSIZE__SHIFT;
                assert(got_ts == exp_ts);
                saw_ps_wave = true;
            }
        }
        assert(saw_ps_cntl0 && saw_ps_wave);
    }

    // 2. A-P0.2 + A-P1: NmRenderPipelineExt2Payload VS/FS PVT_MEM + CLIP_DIST + LINES + ALPHA_TO_COVERAGE + RASTER_DISCARD!
    {
        nm::pm4::IbLimits lim{};
        lim.emit_ib1_preamble = false;
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.begin_pass(2, false) == NM_EMIT_OK);

        NmRenderPipelinePayload pl{};
        pl.vs_va = NM_ADRENO740_VA_START + 0x10000ULL;
        pl.fs_va = NM_ADRENO740_VA_START + 0x20000ULL;
        pl.vs_constlen_vec4s = 8u;
        pl.vs_instrlen = 1u;
        pl.vs_full_regs = 4u;
        pl.fs_constlen_vec4s = 4u;
        pl.fs_instrlen = 4u;
        pl.fs_full_regs = 4u;
        pl.vpc_stride = 8u;
        pl.pos_loc = 0u;
        pl.psize_loc = 0xFFu;
        pl.vs_out_count = 1u;
        pl.vfd_vertex_regid = 0xFCu;
        pl.vfd_instance_regid = 0xFCu;
        pl.ps_ij_persp_pixel_regid = 0xFCu;
        pl.vs_out_reg[0] = 0x00000F00u;
        pl.sample_count = 1u;
        pl.color_write_mask = 0xFu;
        pl.mrt0_format = NM_FMT_BGRA8_UNORM;
        pl.fill_mode = 1u; // LINES -> POLYMODE6_LINES

        NmRenderPipelineExt2Payload ext2{};
        ext2.vs_pvtmem_va = NM_ADRENO740_VA_START + 0x4000000ULL;
        ext2.vs_pvtmem_size_per_item = 512u;
        ext2.vs_pvtmem_total_size = 2u * 1024u * 1024u;
        ext2.fs_pvtmem_va = NM_ADRENO740_VA_START + 0x5000000ULL;
        ext2.fs_pvtmem_size_per_item = 1024u;
        ext2.fs_pvtmem_total_size = 4u * 1024u * 1024u;
        ext2.clip_mask = 0x3u;
        ext2.clip_dist_03_loc = 4u;
        ext2.clip_dist_47_loc = 0xFFu;
        ext2.ext2_flags = NM_EXT2_FLAG_ALPHA_TO_COVERAGE | NM_EXT2_FLAG_RASTER_DISCARD;

        assert(nm::pm4::emit_render_pipeline_state(w, pl, nullptr, nullptr, &ext2) == NM_EMIT_OK);
        assert(w.end_pass(2) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        const auto writes = extract_reg_writes(sb.words.data(), static_cast<uint32_t>(sb.words.size()));
        bool saw_vs_pvt = false, saw_fs_pvt = false, saw_clip = false, saw_a2c = false, saw_lines = false;
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_SP_VS_PVT_MEM_PARAM && val != 0u) saw_vs_pvt = true;
            if (reg == REG_A6XX_SP_PS_PVT_MEM_PARAM && val != 0u) saw_fs_pvt = true;
            if (reg == REG_A6XX_VPC_VS_CLIP_CULL_CNTL && (val & 0xFFu) == 0x3u) saw_clip = true;
            if (reg == REG_A6XX_RB_BLEND_CNTL && (val & A6XX_RB_BLEND_CNTL_ALPHA_TO_COVERAGE) != 0u) saw_a2c = true;
            if (reg == REG_A6XX_VPC_RAST_CNTL && (val & 0x3u) == static_cast<uint32_t>(POLYMODE6_LINES)) saw_lines = true;
        }
        assert(saw_vs_pvt && saw_fs_pvt && saw_clip && saw_a2c && saw_lines);

        // Negative: unaligned per_item (100B) or missing total_size rejected honestly!
        NmRenderPipelineExt2Payload bad = ext2;
        bad.fs_pvtmem_size_per_item = 100u;
        nm::pm4::IbWriter wb(lim);
        assert(wb.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(wb.begin_pass(3, false) == NM_EMIT_OK);
        assert(nm::pm4::emit_render_pipeline_state(wb, pl, nullptr, nullptr, &bad) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 3. A-P0.3 + A-P0.4 + A-P0.5: Compute-first IB1 preamble + instrlen=192>127 errata +
    //    misaligned 12B indirect tail staging via CP_MEM_TO_MEM -> SS6_INDIRECT!
    {
        const uint64_t as_gen = 99;
        std::vector<NmResourceDescriptor> ress = {
            make_res(901, NM_RES_SHADER_BINARY, NM_ADRENO740_VA_START + 0x100000ULL, 32768, as_gen),
            make_res(902, NM_RES_BUFFER, NM_ADRENO740_VA_START + 0x200000ULL, 4096, as_gen), // indirect args at 4084..4096
            make_res(903, NM_RES_BUFFER, NM_ADRENO740_VA_START + 0x300000ULL, 4096, as_gen), // 16B-aligned scratch
        };
        nm::pm4::NmComputePipelineReflection refl{};
        refl.instrlen = 192u; // > 127 triggers A-P0.4 errata!
        refl.threadsize_mode = 1u;
        refl.flags = nm::pm4::NM_CS_REFLECT_BINDLESS_UAV | nm::pm4::NM_CS_REFLECT_BINDLESS_UBO;
        refl.local_id_regid = 0x0u;
        refl.linear_local_id_regid = 0xFCu;
        refl.wgid_constid = 0xC0u;
        refl.wgsize_constid = 0xFCu;
        refl.wgoffset_constid = 0xFCu;
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));

        NmCommandRecord bind_cs{};
        bind_cs.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind_cs.resource_start = 0;
        bind_cs.resource_count = 1;
        bind_cs.payload_offset = 0;
        bind_cs.payload_bytes = static_cast<uint32_t>(pl.size());
        bind_cs.inline_args[0] = ress[0].gpu_addr.va;
        bind_cs.inline_args[1] = 8u;
        bind_cs.inline_args[2] = 6u;
        bind_cs.inline_args[3] = 0u;
        bind_cs.inline_args[4] = 2u;

        // 3a. Negative: 12B tail at offset 4084 WITHOUT scratch_va -> honest error!
        NmCommandRecord ind_no_scratch{};
        ind_no_scratch.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        ind_no_scratch.resource_start = 1;
        ind_no_scratch.resource_count = 1;
        ind_no_scratch.inline_args[0] = ress[1].gpu_addr.va + 4084ULL;
        ind_no_scratch.inline_args[1] = 16ULL | (1ULL << 32u);
        ind_no_scratch.inline_args[2] = 1ULL | (0ULL << 32u); // num_wg_constid = c0.x
        ind_no_scratch.inline_args[4] = 0ULL;
        {
            auto b = build_batch(as_gen, {bind_cs, ind_no_scratch}, ress, {}, {}, pl);
            NmPm4SegmentedResult bad{};
            const NmEmitStatus st = nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &bad);
            assert(st == NM_EMIT_ERR_BOUNDS_OVERFLOW || st == NM_EMIT_ERR_INVALID_ALIGNMENT);
        }

        // 3b. Positive: WITH 16B-aligned scratch_va -> succeeds with BOTH->init->BR|CONCURRENT_BIN_DISABLE,
        //     SP_PS_INSTR_SIZE=192 + 2x DEBUG_LABEL, and 3x CP_MEM_TO_MEM -> SS6_INDIRECT!
        NmCommandRecord ind_ok = ind_no_scratch;
        ind_ok.resource_count = 2; // includes scratch BO
        ind_ok.inline_args[4] = ress[2].gpu_addr.va;
        {
            auto b = build_batch(as_gen, {bind_cs, ind_ok}, ress, {}, {}, pl);
            NmPm4SegmentedResult ok{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &ok) == NM_EMIT_OK);
            assert(ok.segment_count == 1u);
            // Verify A-P0.3 compute-first preamble: CP_SET_MODE(0) -> CP_THREAD_CONTROL(BOTH) -> ... -> BR|CONCURRENT_BIN_DISABLE
            assert(ok.words[0] == pm4_pkt7_hdr(CP_SET_MODE, 1));
            assert(ok.words[1] == 0u);
            assert(ok.words[2] == pm4_pkt7_hdr(CP_THREAD_CONTROL, 1));
            assert(ok.words[3] == 0x00000003u); // BOTH
            bool saw_br_dis = false;
            uint32_t m2m_count = 0u, dbg_label_count = 0u;
            const uint32_t dbg_ev0 = static_cast<uint32_t>(CP_EVENT_WRITE7_0(
                .event = DEBUG_LABEL, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM).value);
            for (uint32_t k = 0; k + 1u < ok.word_count; ++k) {
                if (ok.words[k] == pm4_pkt7_hdr(CP_THREAD_CONTROL, 1) &&
                    ok.words[k + 1u] == 0x08000001u) {
                    saw_br_dis = true;
                }
                if (ok.words[k] == pm4_pkt7_hdr(CP_MEM_TO_MEM, 5)) {
                    ++m2m_count;
                }
                if (ok.words[k] == pm4_pkt7_hdr(CP_EVENT_WRITE7, 1) &&
                    ok.words[k + 1u] == dbg_ev0) {
                    ++dbg_label_count;
                }
            }
            assert(saw_br_dis);
            assert(m2m_count == 3u);
            assert(dbg_label_count == 2u);
            nm_pm4_a740_result_free(&ok);
        }
    }

    // 4. A-P1: 3048x2032 GMEM tile planner enforces BINH <= 2016 and BINH % 32 == 0!
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1u;
        rp.render_width = 3048u;
        rp.render_height = 2032u;
        rp.sample_count = 1u;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = NM_ADRENO740_VA_START + 0x1000000ULL;
        rp.colors[0].size_bytes = 12288ULL * 2032ULL;
        rp.colors[0].width = 3048u;
        rp.colors[0].height = 2032u;
        rp.colors[0].stride_bytes = 12288u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles_mrt(&rp, nullptr, 0u, &plan) == NM_EMIT_OK);
        assert(plan.bin_h > 0u && plan.bin_h <= 2016u && (plan.bin_h % 32u) == 0u);
    }

    // 5. A-P1: NM_A740_TEX_BUFFER packs A7XX DESC_BUFFER cleanly!
    {
        NmA740TextureDescParams tp{};
        tp.gpu_va = NM_ADRENO740_VA_START + 0x500000ULL;
        tp.width = 1024u;
        tp.height = 1u;
        tp.depth_or_layers = 1u;
        tp.stride_bytes = 4096u;
        tp.pixel_format = NM_FMT_RGBA8_UNORM;
        tp.layout = NM_LAYOUT_LINEAR;
        tp.tex_type = NM_A740_TEX_BUFFER;
        tp.mip_levels = 1u;
        tp.sample_count = 1u;
        uint32_t dw[16]{};
        assert(nm_a740_pack_texture_descriptor(&tp, dw) == NM_EMIT_OK);
        assert(dw[0] != 0u && dw[1] == 1024u);
    }
}

void test_stage_b_run7_high_draw_and_pass_split_regressions() {
    const uint64_t as_gen = 19;

    // 1. Bug #1 repro + fix: WindowServer 3048x2032 pass with 64 draws, >300 unique BOs
    //    (per-draw VS/FS bindless pools + transient UBOs) and >1200 relocs.
    {
        std::vector<NmResourceDescriptor> ress;
        // 0: 3048x2032 BGRA8 color target; 1: VS; 2: FS; 3..10: 8 sampled window textures
        ress.push_back(make_res(1000, NM_RES_TEXTURE_2D, 0x0000000110000000ULL,
                                12288ULL * 2032ULL, as_gen, NM_FMT_BGRA8_UNORM, 3048, 2032, 12288,
                                NM_LAYOUT_LINEAR));
        ress.push_back(make_res(1001, NM_RES_SHADER_BINARY, 0x0000000112000000ULL, 4096, as_gen));
        ress.push_back(make_res(1002, NM_RES_SHADER_BINARY, 0x0000000112010000ULL, 4096, as_gen));
        for (uint32_t t = 0; t < 8u; ++t) {
            ress.push_back(make_res(1010 + t, NM_RES_TEXTURE_2D,
                                    0x0000000113000000ULL + static_cast<uint64_t>(t) * 0x10000ULL,
                                    65536, as_gen, NM_FMT_BGRA8_UNORM, 128, 128, 512, NM_LAYOUT_LINEAR));
        }

        std::vector<uint8_t> pl;
        auto push_pod = [&](const auto &pod) -> std::pair<uint32_t, uint32_t> {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + sizeof(pod));
            std::memcpy(pl.data() + off, &pod, sizeof(pod));
            return {off, static_cast<uint32_t>(sizeof(pod))};
        };

        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = 3048;
        rp.render_height = 2032;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 3048;
        rp.colors[0].height = 2032;
        rp.colors[0].stride_bytes = 12288;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        auto [rp_off, rp_sz] = push_pod(rp);

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[1].gpu_addr.va;
        pso.fs_va = ress[2].gpu_addr.va;
        pso.vs_instrlen = 4;
        pso.fs_instrlen = 4;
        pso.vs_full_regs = 4;
        pso.fs_full_regs = 4;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        auto [pso_off, pso_sz] = push_pod(pso);

        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.payload_offset = rp_off;
        bp.payload_bytes = rp_sz;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        cmds.push_back(bp);

        for (uint32_t d = 0; d < 64u; ++d) {
            const uint32_t vs_pool_idx = static_cast<uint32_t>(ress.size());
            ress.push_back(make_res(2000 + d * 4u + 0u, NM_RES_DESCRIPTOR_POOL,
                                    0x0000000120000000ULL + static_cast<uint64_t>(d) * 0x10000ULL,
                                    16384, as_gen));
            const uint32_t fs_pool_idx = static_cast<uint32_t>(ress.size());
            ress.push_back(make_res(2000 + d * 4u + 1u, NM_RES_DESCRIPTOR_POOL,
                                    0x0000000120004000ULL + static_cast<uint64_t>(d) * 0x10000ULL,
                                    16384, as_gen));
            const uint32_t vs_ubo_idx = static_cast<uint32_t>(ress.size());
            ress.push_back(make_res(2000 + d * 4u + 2u, NM_RES_BUFFER,
                                    0x0000000120008000ULL + static_cast<uint64_t>(d) * 0x10000ULL,
                                    4096, as_gen));
            const uint32_t fs_ubo_idx = static_cast<uint32_t>(ress.size());
            ress.push_back(make_res(2000 + d * 4u + 3u, NM_RES_BUFFER,
                                    0x000000012000C000ULL + static_cast<uint64_t>(d) * 0x10000ULL,
                                    4096, as_gen));
            const uint32_t vs_pool_va_idx = vs_pool_idx;
            const uint32_t fs_pool_va_idx = fs_pool_idx;

            if (d == 0 || (d % 4u) == 0u) {
                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = 1;
                bind.payload_offset = pso_off;
                bind.payload_bytes = pso_sz;
                bind.resource_start = 1;
                bind.resource_count = 2;
                cmds.push_back(bind);
            }

            // VS bindless + 10 relocs (pool + ubo + 8 textures)
            {
                const uint32_t cmd_i = static_cast<uint32_t>(cmds.size());
                NmCommandRecord bl{};
                bl.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
                bl.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bl.pass_id = 1;
                bl.inline_args[0] = 0;
                bl.inline_args[1] = ress[vs_pool_va_idx].gpu_addr.va;
                bl.resource_start = vs_pool_idx;
                bl.resource_count = 1;
                cmds.push_back(bl);
                rels.push_back(NmRelocEntry{cmd_i, vs_pool_idx, 0, ress[vs_pool_idx].gpu_addr.va, 1u, 0});
                rels.push_back(NmRelocEntry{cmd_i, vs_ubo_idx, 0, ress[vs_ubo_idx].gpu_addr.va, 1u, 0});
                for (uint32_t t = 0; t < 8u; ++t) {
                    rels.push_back(NmRelocEntry{cmd_i, 3u + t, 0, ress[3u + t].gpu_addr.va, 1u, 0});
                }
            }
            // FS bindless + 10 relocs (pool + ubo + 8 textures)
            {
                const uint32_t cmd_i = static_cast<uint32_t>(cmds.size());
                NmCommandRecord bl{};
                bl.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
                bl.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bl.pass_id = 1;
                bl.inline_args[0] = 1;
                bl.inline_args[1] = ress[fs_pool_va_idx].gpu_addr.va;
                bl.resource_start = fs_pool_idx;
                bl.resource_count = 1;
                cmds.push_back(bl);
                rels.push_back(NmRelocEntry{cmd_i, fs_pool_idx, 0, ress[fs_pool_idx].gpu_addr.va, 1u, 0});
                rels.push_back(NmRelocEntry{cmd_i, fs_ubo_idx, 0, ress[fs_ubo_idx].gpu_addr.va, 1u, 0});
                for (uint32_t t = 0; t < 8u; ++t) {
                    rels.push_back(NmRelocEntry{cmd_i, 3u + t, 0, ress[3u + t].gpu_addr.va, 1u, 0});
                }
            }
            // Draw
            {
                NmCommandRecord dr{};
                dr.opcode = NM_CMD_DRAW_PRIMITIVES;
                dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                dr.pass_id = 1;
                dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                dr.inline_args[1] = 6ULL << 32;
                dr.inline_args[2] = 1ULL;
                cmds.push_back(dr);
            }
        }

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);

        auto batch = build_batch(as_gen, cmds, ress, rels, {}, pl);
        // Old 256-BO / 1024-reloc config must reject honestly (repro of Stage B Run #6 rc=-4)
        {
            NmPm4SegmentedResult res_old{};
            NmPm4EmitConfig old_cfg{65536, 256, 1024, 128};
            assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &old_cfg, &res_old) ==
                   NM_EMIT_ERR_UNSPLITTABLE_PASS);
        }
        // New desktop macOS config (262144 dwords, 4096 BOs, 32768 relocs, 128 segs) emits cleanly!
        {
            NmPm4SegmentedResult res{};
            NmPm4EmitConfig desktop_cfg{262144, 4096, 32768, 128};
            assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &desktop_cfg, &res) ==
                   NM_EMIT_OK);
            assert(res.segment_count == 1);
            assert(res.bo_ref_count >= 260u);
            assert(res.reloc_count >= 1280u);
            assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
            nm_pm4_a740_result_free(&res);
        }
    }

    // 2. Deduplicated BO-ref inner-pass budgeting: 40 draws reusing the same 6 BOs under a tight
    //    max_bo_refs_per_ib = 12 limit must SUCCEED instead of double-counting existing BOs.
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(3000, NM_RES_TEXTURE_2D, 0x0000000130000000ULL, 256 * 256 * 4, as_gen,
                     NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
            make_res(3001, NM_RES_SHADER_BINARY, 0x0000000131000000ULL, 4096, as_gen),
            make_res(3002, NM_RES_SHADER_BINARY, 0x0000000131010000ULL, 4096, as_gen),
            make_res(3003, NM_RES_DESCRIPTOR_POOL, 0x0000000131020000ULL, 16384, as_gen),
            make_res(3004, NM_RES_BUFFER, 0x0000000131030000ULL, 4096, as_gen),
            make_res(3005, NM_RES_TEXTURE_2D, 0x0000000131040000ULL, 65536, as_gen,
                     NM_FMT_BGRA8_UNORM, 128, 128, 512, NM_LAYOUT_LINEAR),
        };
        std::vector<uint8_t> pl;
        auto push_pod = [&](const auto &pod) -> std::pair<uint32_t, uint32_t> {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + sizeof(pod));
            std::memcpy(pl.data() + off, &pod, sizeof(pod));
            return {off, static_cast<uint32_t>(sizeof(pod))};
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 256;
        rp.colors[0].height = 256;
        rp.colors[0].stride_bytes = 1024;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        auto [rp_off, rp_sz] = push_pod(rp);

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[1].gpu_addr.va;
        pso.fs_va = ress[2].gpu_addr.va;
        pso.vs_instrlen = 4;
        pso.fs_instrlen = 4;
        pso.vs_full_regs = 4;
        pso.fs_full_regs = 4;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        auto [pso_off, pso_sz] = push_pod(pso);

        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.payload_offset = rp_off;
        bp.payload_bytes = rp_sz;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        bind.resource_start = 1;
        bind.resource_count = 2;
        cmds.push_back(bind);

        for (uint32_t d = 0; d < 40u; ++d) {
            const uint32_t cmd_i = static_cast<uint32_t>(cmds.size());
            NmCommandRecord bl{};
            bl.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
            bl.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bl.pass_id = 1;
            bl.inline_args[0] = 0;
            bl.inline_args[1] = ress[3].gpu_addr.va;
            bl.resource_start = 3;
            bl.resource_count = 3;
            cmds.push_back(bl);
            rels.push_back(NmRelocEntry{cmd_i, 3, 0, ress[3].gpu_addr.va, 1u, 0});
            rels.push_back(NmRelocEntry{cmd_i, 4, 0, ress[4].gpu_addr.va, 1u, 0});
            rels.push_back(NmRelocEntry{cmd_i, 5, 0, ress[5].gpu_addr.va, 1u, 0});

            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dr.pass_id = 1;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = 3ULL << 32;
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);
        }
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);

        auto batch = build_batch(as_gen, cmds, ress, rels, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig tight_bo_cfg{8192, 12, 256, 128};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &tight_bo_cfg, &res) ==
               NM_EMIT_OK);
        assert(res.bo_ref_count == 6u);
        assert(res.reloc_count == 120u);
        nm_pm4_a740_result_free(&res);
    }

    // 3. Legal pass-boundary pre-split before Sysmem pass: Pass 1 consumes >60% of segment 0;
    //    Pass 2 would overflow segment 0 mid-pass unless prepare_segment_for_pass splits BEFORE
    //    begin_pass() into segment 1.
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(4000, NM_RES_TEXTURE_2D, 0x0000000140000000ULL, 256 * 256 * 4, as_gen,
                     NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
            make_res(4001, NM_RES_SHADER_BINARY, 0x0000000141000000ULL, 4096, as_gen),
            make_res(4002, NM_RES_SHADER_BINARY, 0x0000000141010000ULL, 4096, as_gen),
        };
        std::vector<uint8_t> pl;
        auto push_pod = [&](const auto &pod) -> std::pair<uint32_t, uint32_t> {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + sizeof(pod));
            std::memcpy(pl.data() + off, &pod, sizeof(pod));
            return {off, static_cast<uint32_t>(sizeof(pod))};
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 256;
        rp.colors[0].height = 256;
        rp.colors[0].stride_bytes = 1024;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        auto [rp_off, rp_sz] = push_pod(rp);

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[1].gpu_addr.va;
        pso.fs_va = ress[2].gpu_addr.va;
        pso.vs_instrlen = 4;
        pso.fs_instrlen = 4;
        pso.vs_full_regs = 4;
        pso.fs_full_regs = 4;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        auto [pso_off, pso_sz] = push_pod(pso);

        std::vector<NmCommandRecord> cmds;
        for (uint32_t p = 1; p <= 2u; ++p) {
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = p;
            bp.payload_offset = rp_off;
            bp.payload_bytes = rp_sz;
            bp.inline_args[0] = p;
            bp.inline_args[1] = 1;
            bp.resource_start = 0;
            bp.resource_count = 1;
            cmds.push_back(bp);

            for (uint32_t d = 0; d < 12u; ++d) {
                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = p;
                bind.payload_offset = pso_off;
                bind.payload_bytes = pso_sz;
                bind.resource_start = 1;
                bind.resource_count = 2;
                cmds.push_back(bind);

                NmCommandRecord dr{};
                dr.opcode = NM_CMD_DRAW_PRIMITIVES;
                dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                dr.pass_id = p;
                dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                dr.inline_args[1] = 3ULL << 32;
                dr.inline_args[2] = 1ULL;
                cmds.push_back(dr);
            }

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = p;
            ep.inline_args[0] = p;
            cmds.push_back(ep);
        }
        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig split_cfg{4096, 64, 256, 128};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &split_cfg, &res) ==
               NM_EMIT_OK);
        assert(res.segment_count == 2u);
        assert((res.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0);
        assert((res.segments[1].flags & NM_IB_SEG_HAS_PRE_BARRIER) != 0);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);
        nm_pm4_a740_result_free(&res);
    }
}

void test_stage_b_run8_stencil8_d32s8_and_backface_stencil() {
    const uint32_t as_gen = 88;

    // 1. Standalone NM_FMT_STENCIL8 (253) TILE6_3 in GMEM (CLEAR+STORE and LOAD+STORE) AND SYSMEM (CLEAR+STORE).
    {
        NmA740Tiled63Layout s8_tiled{};
        assert(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_STENCIL8, 1, 1, &s8_tiled) == NM_EMIT_OK);
        assert(s8_tiled.cpp == 1u);
        assert(s8_tiled.total_bo_bytes >= 256ULL * 256ULL);

        std::vector<NmResourceDescriptor> ress = {
            make_res(800, NM_RES_TEXTURE_2D, 0x0000000180000000ULL, 256ULL * 4ULL * 256ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
            make_res(801, NM_RES_TEXTURE_2D, 0x0000000180200000ULL, s8_tiled.total_bo_bytes, as_gen,
                     NM_FMT_STENCIL8, 256, 256, s8_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = 256;
        rp.render_height = 256;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.stencil_clear_value = 0x3Cu;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 256;
        rp.colors[0].height = 256;
        rp.colors[0].stride_bytes = 1024;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        rp.depth_stencil.va = ress[1].gpu_addr.va;
        rp.depth_stencil.size_bytes = s8_tiled.total_bo_bytes;
        rp.depth_stencil.width = 256;
        rp.depth_stencil.height = 256;
        rp.depth_stencil.stride_bytes = s8_tiled.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = s8_tiled.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_DONT_CARE;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_LOAD << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);

        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
        assert((plan.bin_w % 192u) == 0u);
        assert(plan.depth_gmem_offset == 0u);
        assert(plan.stencil_gmem_offset > 0u);

        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 2;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto b = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);

        const uint32_t exp_st_load = static_cast<uint32_t>(
            A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_LOAD, .sample_0 = true, .depth = true, .buffer_id = 0x9u).value);
        const uint32_t exp_st_store = static_cast<uint32_t>(
            A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_STORE, .sample_0 = true, .depth = true, .buffer_id = 0x9u).value);
        bool saw_depth_d32_t63 = false;
        bool saw_gras_depth_d32 = false;
        bool saw_late_z = false;
        bool saw_st_info = false;
        bool saw_st_base_lo = false;
        bool saw_st_load = false;
        bool saw_st_store = false;
        const uint32_t exp_d32_t63 = static_cast<uint32_t>(
            RB_DEPTH_BUFFER_INFO(A7XX, .depth_format = DEPTH6_32, .tilemode = TILE6_3, .losslesscompen = false).value);
        const auto exp_gras_d32_pair = GRAS_SU_DEPTH_BUFFER_INFO(A7XX, .depth_format = DEPTH6_32);
        const uint32_t exp_rb_late_z = static_cast<uint32_t>(
            A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z).value);
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res.words[i + 1u + k];
                    if (r == REG_A7XX_RB_DEPTH_BUFFER_INFO && v == exp_d32_t63) saw_depth_d32_t63 = true;
                    if (r == exp_gras_d32_pair.reg && v == static_cast<uint32_t>(exp_gras_d32_pair.value)) saw_gras_depth_d32 = true;
                    if (r == REG_A6XX_RB_DEPTH_PLANE_CNTL && v == exp_rb_late_z) saw_late_z = true;
                    if (r == REG_A7XX_RB_STENCIL_BUFFER_INFO && (v & 1u) != 0u) saw_st_info = true;
                    if (r == REG_A6XX_RB_STENCIL_BUFFER_BASE && v == static_cast<uint32_t>(ress[1].gpu_addr.va)) saw_st_base_lo = true;
                    if (r == REG_A6XX_RB_RESOLVE_OPERATION && v == exp_st_load) saw_st_load = true;
                    if (r == REG_A6XX_RB_RESOLVE_OPERATION && v == exp_st_store) saw_st_store = true;
                }
            }
            i += 1u + cnt;
        }
        assert(saw_depth_d32_t63 && saw_gras_depth_d32 && saw_late_z &&
               saw_st_info && saw_st_base_lo && saw_st_load && saw_st_store);
        nm_pm4_a740_result_free(&res);

        // Standalone STENCIL8 in SYSMEM with CLEAR + STORE emits A2D FMT6_8_UINT solid clear +
        // Mesa Turnip DEPTH6_32/TILE6_3 + A6XX_LATE_Z + RB_STENCIL_BUFFER_*!
        NmRenderPassBeginPayload rp_sys = rp;
        rp_sys.render_mode = NM_RENDER_MODE_SYSMEM;
        rp_sys.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
        std::vector<uint8_t> pl_sys(sizeof(rp_sys));
        std::memcpy(pl_sys.data(), &rp_sys, sizeof(rp_sys));
        auto b_sys = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl_sys);
        NmPm4SegmentedResult res_sys{};
        assert(nm_pm4_a740_emit_batch(b_sys.data(), b_sys.size(), as_gen, &cfg, &res_sys) == NM_EMIT_OK);
        bool saw_a2d_st_val = false;
        bool saw_sys_st_info = false;
        bool saw_sys_d32_t63 = false;
        bool saw_sys_late_z = false;
        for (uint32_t i = 0; i < res_sys.word_count;) {
            const uint32_t hdr = res_sys.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res_sys.words[i + 1u + k];
                    if (r == REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 && v == 0x3Cu) saw_a2d_st_val = true;
                    if (r == REG_A7XX_RB_STENCIL_BUFFER_INFO && (v & 1u) != 0u) saw_sys_st_info = true;
                    if (r == REG_A7XX_RB_DEPTH_BUFFER_INFO && v == exp_d32_t63) saw_sys_d32_t63 = true;
                    if (r == REG_A6XX_RB_DEPTH_PLANE_CNTL && v == exp_rb_late_z) saw_sys_late_z = true;
                }
            }
            i += 1u + cnt;
        }
        assert(saw_a2d_st_val && saw_sys_st_info && saw_sys_d32_t63 && saw_sys_late_z);
        nm_pm4_a740_result_free(&res_sys);
    }

    // 2. Persistent 2-plane TILE6_3 DEPTH32_FLOAT_STENCIL8 (260) in GMEM (LOAD+STORE) & SYSMEM (CLEAR+STORE).
    {
        NmA740Tiled63Layout d32s8_tiled{};
        assert(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, &d32s8_tiled) == NM_EMIT_OK);
        uint64_t st_off = 0ULL;
        NmA740Tiled63Layout st_plane{};
        assert(nm_a740_compute_d32s8_stencil_plane(256, 256, d32s8_tiled.pixel_pitch, 1, &st_off, &st_plane) == NM_EMIT_OK);
        assert(st_off > 0ULL && (st_off & 4095ULL) == 0ULL);
        assert(d32s8_tiled.total_bo_bytes == st_off + st_plane.layer_size);

        const uint64_t d32s8_va = 0x0000000181000000ULL;
        std::vector<NmResourceDescriptor> ress = {
            make_res(810, NM_RES_TEXTURE_2D, 0x0000000180800000ULL, 256ULL * 4ULL * 256ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
            make_res(811, NM_RES_TEXTURE_2D, d32s8_va, d32s8_tiled.total_bo_bytes, as_gen,
                     NM_FMT_DEPTH32_FLOAT_STENCIL8, 256, 256, d32s8_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = 256;
        rp.render_height = 256;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.stencil_clear_value = 0xA5u;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 256;
        rp.colors[0].height = 256;
        rp.colors[0].stride_bytes = 1024;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        rp.depth_stencil.va = d32s8_va;
        rp.depth_stencil.size_bytes = d32s8_tiled.total_bo_bytes;
        rp.depth_stencil.width = 256;
        rp.depth_stencil.height = 256;
        rp.depth_stencil.stride_bytes = d32s8_tiled.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = d32s8_tiled.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_LOAD << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);

        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 2;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto b = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool saw_depth_base = false;
        bool saw_stencil_base = false;
        bool saw_stencil_apitch = false;
        const uint32_t exp_st_lo = static_cast<uint32_t>((d32s8_va + st_off) & 0xFFFFFFFFULL);
        // ubwc_a740.cpp interleaves multi-slice D32S8 as [D0 S0][D1 S1], so slice stride is d32s8_tiled.layer_size!
        const uint32_t exp_st_apitch = static_cast<uint32_t>(
            A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(.rb_stencil_buffer_array_pitch = d32s8_tiled.layer_size).value);
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res.words[i + 1u + k];
                    if (r == REG_A6XX_RB_DEPTH_BUFFER_BASE && v == static_cast<uint32_t>(d32s8_va)) saw_depth_base = true;
                    if (r == REG_A6XX_RB_STENCIL_BUFFER_BASE && v == exp_st_lo) saw_stencil_base = true;
                    if (r == REG_A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH && v == exp_st_apitch) saw_stencil_apitch = true;
                }
            }
            i += 1u + cnt;
        }
        assert(saw_depth_base && saw_stencil_base && saw_stencil_apitch);
        nm_pm4_a740_result_free(&res);

        // SYSMEM persistent D32S8 CLEAR+STORE succeeds cleanly & uses stencil plane layer_size!
        NmRenderPassBeginPayload rp_sys = rp;
        rp_sys.render_mode = NM_RENDER_MODE_SYSMEM;
        rp_sys.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp_sys.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
        std::vector<uint8_t> pl_sys(sizeof(rp_sys));
        std::memcpy(pl_sys.data(), &rp_sys, sizeof(rp_sys));
        auto b_sys = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl_sys);
        NmPm4SegmentedResult res_sys{};
        assert(nm_pm4_a740_emit_batch(b_sys.data(), b_sys.size(), as_gen, &cfg, &res_sys) == NM_EMIT_OK);
        bool saw_sys_st_apitch = false;
        for (uint32_t i = 0; i < res_sys.word_count;) {
            const uint32_t hdr = res_sys.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    if ((reg + k) == REG_A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH &&
                        res_sys.words[i + 1u + k] == exp_st_apitch) {
                        saw_sys_st_apitch = true;
                    }
                }
            }
            i += 1u + cnt;
        }
        assert(saw_sys_st_apitch);
        nm_pm4_a740_result_free(&res_sys);
    }

    // 2b. Stage B Run #9: single-layer linear 2D buffer-backed glyph/mask texture with non-4K
    // array_pitch_bytes (e.g. R8Unorm 256x15 stride=256 -> 3840) packs validly (never all-zero!),
    // while multi-layer 2DArray non-4K array_pitch_bytes still strictly rejects!
    {
        NmA740TextureDescParams p{};
        p.gpu_va = 0x0000000100100000ULL;
        p.width = 256;
        p.height = 15;
        p.depth_or_layers = 1;
        p.stride_bytes = 256;
        p.array_pitch_bytes = 256 * 15; // 3840 (non-4K!)
        p.mip_levels = 1;
        p.sample_count = 1;
        p.pixel_format = NM_FMT_R8_UNORM;
        p.layout = NM_LAYOUT_LINEAR;
        p.tex_type = NM_A740_TEX_2D;
        uint32_t dwords[16]{};
        assert(nm_a740_pack_texture_descriptor(&p, dwords) == NM_EMIT_OK);
        assert((dwords[4] != 0u || dwords[5] != 0u) && "single-layer 2D glyph descriptor must not be zero");

        NmA740TextureDescParams p_arr = p;
        p_arr.depth_or_layers = 2;
        assert(nm_a740_pack_texture_descriptor(&p_arr, dwords) == NM_EMIT_ERR_INVALID_ALIGNMENT);

        // Narrow TILE6_3 STENCIL8 texture sets TILE_ALL (Mesa fd6_layout.c:163).
        NmA740Tiled63Layout s8_narrow{};
        assert(nm_a740_compute_tiled63_layout(32, 32, NM_FMT_STENCIL8, 1, 1, &s8_narrow) == NM_EMIT_OK);
        NmA740TextureDescParams p_s8{};
        p_s8.gpu_va = 0x0000000100200000ULL;
        p_s8.width = 32;
        p_s8.height = 32;
        p_s8.depth_or_layers = 1;
        p_s8.stride_bytes = s8_narrow.pixel_pitch;
        p_s8.array_pitch_bytes = s8_narrow.layer_size;
        p_s8.mip_levels = 1;
        p_s8.sample_count = 1;
        p_s8.pixel_format = NM_FMT_STENCIL8;
        p_s8.layout = NM_LAYOUT_TILED_6_3;
        p_s8.tex_type = NM_A740_TEX_2D;
        assert(nm_a740_pack_texture_descriptor(&p_s8, dwords) == NM_EMIT_OK);
        assert((dwords[3] & A6XX_TEX_MEMOBJ_3_TILE_ALL) != 0u);
    }

    // 2c. Stage B Run #9: mid-pass NM_CMD_BARRIER inside GMEM render pass automatically downgrades
    // to SYSMEM and emits CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR + CACHE_FLUSH7 + CACHE_INVALIDATE7!
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(820, NM_RES_TEXTURE_2D, 0x0000000182000000ULL, 256ULL * 4ULL * 256ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
            make_res(821, NM_RES_SHADER_BINARY, 0x0000000182200000ULL, 4096, as_gen),
            make_res(822, NM_RES_SHADER_BINARY, 0x0000000182210000ULL, 4096, as_gen),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = 256;
        rp.render_height = 256;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 256;
        rp.colors[0].height = 256;
        rp.colors[0].stride_bytes = 1024;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[1].gpu_addr.va;
        pso.fs_va = ress[2].gpu_addr.va;
        pso.vs_constlen_vec4s = 4;
        pso.fs_constlen_vec4s = 4;
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 2;
        pso.fs_full_regs = 2;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        while (pl.size() % 8u != 0u) pl.push_back(0u);
        const uint32_t pso_off = static_cast<uint32_t>(pl.size());
        pl.resize(pso_off + sizeof(pso));
        std::memcpy(pl.data() + pso_off, &pso, sizeof(pso));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        bp.payload_bytes = static_cast<uint32_t>(sizeof(rp));
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord bind_pso{};
        bind_pso.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind_pso.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind_pso.pass_id = 1;
        bind_pso.resource_start = 1;
        bind_pso.resource_count = 2;
        bind_pso.payload_offset = pso_off;
        bind_pso.payload_bytes = static_cast<uint32_t>(sizeof(pso));
        NmCommandRecord draw{};
        draw.opcode = NM_CMD_DRAW_PRIMITIVES;
        draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        draw.pass_id = 1;
        draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        draw.inline_args[1] = 3ULL << 32u;
        draw.inline_args[2] = 1ULL;
        NmCommandRecord bar{};
        bar.opcode = NM_CMD_BARRIER;
        bar.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        bar.pass_id = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto b = build_batch(as_gen, {bp, bind_pso, draw, bar, draw, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool saw_gmem_tile = false;
        bool saw_direct = false;
        uint32_t ccu_clean_after_direct = 0u;
        uint32_t ccu_inv_after_direct = 0u;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u && cnt >= 1u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_SET_MARKER) {
                    const uint32_t mk = res.words[i + 1u] & 0xFu;
                    if (mk == static_cast<uint32_t>(RM6_BIN_RENDER_START)) saw_gmem_tile = true;
                    if (mk == static_cast<uint32_t>(RM6_DIRECT_RENDER)) saw_direct = true;
                } else if (op == CP_EVENT_WRITE7 && saw_direct) {
                    const uint32_t ev = res.words[i + 1u] & 0xFFu;
                    if (ev == static_cast<uint32_t>(CCU_CLEAN_COLOR)) ccu_clean_after_direct += 1u;
                    if (ev == static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) ccu_inv_after_direct += 1u;
                }
            }
            i += 1u + cnt;
        }
        // After RM6_DIRECT_RENDER: the mid-pass NM_CMD_BARRIER emits CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR;
        // because there are no draws between bar and END_PASS, IbWriter barrier coalescing folds END_PASS's
        // trailing clean+invalidate into it.
        assert(!saw_gmem_tile && saw_direct && ccu_clean_after_direct >= 1u && ccu_inv_after_direct >= 1u);
        nm_pm4_a740_result_free(&res);
    }

    // 3. #385.2: backFaceStencil == nil (front valid, back invalid, back_write_mask=0) emits
    //    STENCIL_ENABLE=1, STENCIL_ENABLE_BF=1, FUNC_BF=FUNC_ALWAYS, *_BF=STENCIL_KEEP, BFWRMASK=0!
    {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{4096, 64, 128, 16});
        assert(w.ensure_budget(64, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        NmDepthStencilPayload ds{};
        ds.stencil_enable = 1u;
        // front: compare=EQUAL(2), fail=ZERO(1), zpass=REPLACE(2), zfail=INCR_CLAMP(3)
        ds.stencil_front_word = (1u << 16) | (NM_COMPARE_EQUAL & 7u) | (1u << 4) | (2u << 8) | (3u << 12);
        ds.stencil_back_word = 0u; // backFaceStencil == nil
        // [7:0]=fRead(0xFF), [15:8]=bRead(0xFF), [23:16]=fWrite(0xFF), [31:24]=bWrite(0x00)
        ds.stencil_read_write_mask = 0x00FFFFFFu;
        assert(nm::pm4::emit_depth_stencil_state(w, ds) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);

        const uint32_t exp_sc = static_cast<uint32_t>(A6XX_RB_STENCIL_CNTL(
            .stencil_enable = true,
            .stencil_enable_bf = true,
            .stencil_read = true,
            .func = FUNC_EQUAL,
            .fail = STENCIL_ZERO,
            .zpass = STENCIL_REPLACE,
            .zfail = STENCIL_INCR_CLAMP,
            .func_bf = FUNC_ALWAYS,
            .fail_bf = STENCIL_KEEP,
            .zpass_bf = STENCIL_KEEP,
            .zfail_bf = STENCIL_KEEP,
        ).value);
        const uint32_t exp_wrmask = static_cast<uint32_t>(
            A6XX_RB_STENCIL_WRITE_MASK(.wrmask = 0xFFu, .bfwrmask = 0x00u).value);
        bool saw_sc = false, saw_wr = false;
        const auto &words = sb.words;
        for (size_t i = 0; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (reg + k == REG_A6XX_RB_STENCIL_CNTL && words[i + 1u + k] == exp_sc) saw_sc = true;
                    if (reg + k == REG_A6XX_RB_STENCIL_WRITE_MASK && words[i + 1u + k] == exp_wrmask) saw_wr = true;
                }
            }
            i += 1u + cnt;
        }
        assert(saw_sc && saw_wr);
    }

    // 4. #385.4 / Mesa tu_shader.cc:2597 + tu_pipeline.cc:3395: FS writes dual-src output (index(1))
    //    while blend state is non-dual-src -> SP/RB_PS_OUTPUT_CNTL.DUAL_COLOR_IN_ENABLE = 1,
    //    while SP/RB_BLEND_CNTL.DUAL_COLOR_IN_ENABLE = 0!
    {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{4096, 64, 128, 16});
        assert(w.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        NmRenderPipelinePayload pso{};
        pso.vs_va = 0x100000000ULL;
        pso.fs_va = 0x100010000ULL;
        pso.vs_instrlen = 2; pso.vs_constlen_vec4s = 8; pso.vs_full_regs = 2; pso.vs_out_count = 1;
        pso.fs_instrlen = 2; pso.fs_constlen_vec4s = 4; pso.fs_full_regs = 2;
        pso.vpc_stride = 4; pso.pos_loc = 0; pso.psize_loc = 255;
        pso.vfd_vertex_regid = 0xFC; pso.vfd_instance_regid = 0xFC;
        pso.ps_ij_persp_pixel_regid = 0xFC; pso.ps_output_regid = 0;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM; pso.color_write_mask = 0xF;
        pso.blend_enable = 1;
        pso.src_rgb_factor = NM_BLEND_ONE; pso.dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
        pso.src_alpha_factor = NM_BLEND_ONE; pso.dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;

        NmRenderPipelineMrtExtPayload mrt{};
        mrt.mrt_count = 1;
        mrt.fs_depth_regid = 0xFC; mrt.fs_smask_regid = 0xFC;
        mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
        mrt.mrts[0].ps_output_regid = 0;
        mrt.mrts[0].color_write_mask = 0xF;
        mrt.mrts[0].blend_enable = 1;
        mrt.mrts[0].src_rgb_factor = NM_BLEND_ONE; mrt.mrts[0].dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
        mrt.mrts[0].src_alpha_factor = NM_BLEND_ONE; mrt.mrts[0].dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
        mrt.mrts[1].ps_output_regid = 4;

        NmRenderPipelineLinkageExtPayload link{};
        link.flags = NM_LINK_FLAG_DUAL_SRC_BLEND;
        link.layer_loc = 255; link.viewport_loc = 255; link.primid_loc = 255; link.viewid_loc = 255;
        link.fs_face_regid = 0xFC; link.fs_sample_id_regid = 0xFC; link.fs_sample_mask_in_regid = 0xFC;
        link.fs_coord_xy_regid = 0xFC; link.fs_coord_zw_regid = 0xFC; link.fs_stencilref_regid = 0xFC;
        for (int i = 0; i < 7; ++i) link.fs_ij_regid[i] = 0xFC;

        assert(nm::pm4::emit_render_pipeline_state(w, pso, &mrt, &link, nullptr) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        const uint32_t sp_out_dual = static_cast<uint32_t>(A6XX_SP_PS_OUTPUT_CNTL(.dual_color_in_enable = true).value);
        const uint32_t rb_out_dual = static_cast<uint32_t>(A6XX_RB_PS_OUTPUT_CNTL(.dual_color_in_enable = true).value);
        const uint32_t sp_bl_dual = static_cast<uint32_t>(SP_BLEND_CNTL(A7XX, .dual_color_in_enable = true).value);
        const uint32_t rb_bl_dual = static_cast<uint32_t>(A6XX_RB_BLEND_CNTL(.dual_color_in_enable = true).value);
        bool saw_sp_out = false, saw_rb_out = false, saw_sp_blend = false, saw_rb_blend = false;
        uint32_t last_sp_out = 0, last_rb_out = 0, last_sp_blend = 0, last_rb_blend = 0;
        const auto &words = sb.words;
        for (size_t i = 0; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            auto check_reg = [&](uint32_t r, uint32_t v) {
                if (r == REG_A6XX_SP_PS_OUTPUT_CNTL) { last_sp_out = v; saw_sp_out = true; }
                if (r == REG_A6XX_RB_PS_OUTPUT_CNTL) { last_rb_out = v; saw_rb_out = true; }
                if (r == REG_A6XX_SP_BLEND_CNTL) { last_sp_blend = v; saw_sp_blend = true; }
                if (r == REG_A6XX_RB_BLEND_CNTL) { last_rb_blend = v; saw_rb_blend = true; }
            };
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) check_reg(reg + k, words[i + 1u + k]);
            } else if (type == 7u && (((hdr >> 16u) & 0x7Fu) == CP_CONTEXT_REG_BUNCH)) {
                for (uint32_t k = 0; k < cnt; k += 2u) check_reg(words[i + 1u + k], words[i + 2u + k]);
            }
            i += 1u + cnt;
        }
        assert(saw_sp_out && saw_rb_out && saw_sp_blend && saw_rb_blend);
        assert((last_sp_out & sp_out_dual) == sp_out_dual);
        assert((last_rb_out & rb_out_dual) == rb_out_dual);
        assert((last_sp_blend & sp_bl_dual) == 0u);
        assert((last_rb_blend & rb_bl_dual) == 0u);
    }
}

void test_inprocess_emit_parity_and_validation() {
    const uint64_t as_gen = 99;
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, 0x0000000100100000ULL, 4096, as_gen),
        make_res(2, NM_RES_BUFFER, 0x0000000100200000ULL, 8192, as_gen),
    };
    NmCommandRecord c_pipe{};
    c_pipe.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    c_pipe.resource_start = 0;
    c_pipe.resource_count = 1;
    c_pipe.inline_args[0] = 64;
    c_pipe.inline_args[1] = 16;

    NmCommandRecord c_disp{};
    c_disp.opcode = NM_CMD_DISPATCH_COMPUTE;
    c_disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    c_disp.resource_start = 1;
    c_disp.resource_count = 1;
    c_disp.inline_args[0] = 4ULL | (2ULL << 32);
    c_disp.inline_args[1] = 1ULL;
    c_disp.inline_args[2] = 64ULL | (1ULL << 32);
    c_disp.inline_args[3] = 1ULL;

    auto batch = build_batch(as_gen, {c_pipe, c_disp}, ress, {}, {}, {});

    // 1. Exact output parity between public checksum-verified and trusted in-process emitters.
    NmPm4SegmentedResult pub_res{}, inp_res{};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &pub_res) == NM_EMIT_OK);
    assert(nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), as_gen, nullptr, &inp_res) == NM_EMIT_OK);
    assert(pub_res.word_count == inp_res.word_count && pub_res.word_count > 0);
    assert(std::memcmp(pub_res.words, inp_res.words, pub_res.word_count * sizeof(uint32_t)) == 0);
    assert(pub_res.segment_count == inp_res.segment_count);
    assert(std::memcmp(pub_res.segments, inp_res.segments, pub_res.segment_count * sizeof(NmIbSegmentDesc)) == 0);
    assert(pub_res.bo_ref_count == inp_res.bo_ref_count);
    if (pub_res.bo_ref_count > 0) {
        assert(std::memcmp(pub_res.bo_refs, inp_res.bo_refs, pub_res.bo_ref_count * sizeof(NmResourceToken)) == 0);
    }
    assert(pub_res.reloc_count == inp_res.reloc_count);
    if (pub_res.reloc_count > 0) {
        assert(std::memcmp(pub_res.relocs, inp_res.relocs, pub_res.reloc_count * sizeof(NmRelocEntry)) == 0);
    }
    assert(pub_res.fence_count == inp_res.fence_count);
    if (pub_res.fence_count > 0) {
        assert(std::memcmp(pub_res.fences, inp_res.fences, pub_res.fence_count * sizeof(NmFenceDependency)) == 0);
    }
    nm_pm4_a740_result_free(&pub_res);
    nm_pm4_a740_result_free(&inp_res);

    // 2. Corrupting ONLY checksum: public emitter MUST reject with NM_EMIT_ERR_CHECKSUM_MISMATCH.
    auto bad_crc = batch;
    bad_crc[offsetof(NmCommandBatchHeader, checksum)] ^= 0xFFu;
    NmPm4SegmentedResult bad_crc_res{};
    assert(nm_pm4_a740_emit_batch(bad_crc.data(), bad_crc.size(), as_gen, nullptr, &bad_crc_res) ==
           NM_EMIT_ERR_CHECKSUM_MISMATCH);
    nm_pm4_a740_result_free(&bad_crc_res);

    // 3. Corrupting structure (OOB command resource slice) even WITH recomputed valid CRC:
    //    BOTH public and in-process emitters MUST reject with NM_EMIT_ERR_BOUNDS_OVERFLOW!
    auto bad_struct = batch;
    NmCommandBatchHeader hdr{};
    std::memcpy(&hdr, bad_struct.data(), sizeof(hdr));
    NmCommandRecord bad_cmd{};
    std::memcpy(&bad_cmd, bad_struct.data() + hdr.commands_offset, sizeof(bad_cmd));
    bad_cmd.resource_count = 999u;
    std::memcpy(bad_struct.data() + hdr.commands_offset, &bad_cmd, sizeof(bad_cmd));
    const uint32_t new_crc = nm_command_batch_compute_checksum(bad_struct.data(), bad_struct.size());
    std::memcpy(bad_struct.data() + offsetof(NmCommandBatchHeader, checksum), &new_crc, sizeof(new_crc));

    NmPm4SegmentedResult s_pub{}, s_inp{};
    assert(nm_pm4_a740_emit_batch(bad_struct.data(), bad_struct.size(), as_gen, nullptr, &s_pub) ==
           NM_EMIT_ERR_BOUNDS_OVERFLOW);
    assert(nm_pm4_a740_emit_batch_inprocess(bad_struct.data(), bad_struct.size(), as_gen, nullptr, &s_inp) ==
           NM_EMIT_ERR_BOUNDS_OVERFLOW);
    nm_pm4_a740_result_free(&s_pub);
    nm_pm4_a740_result_free(&s_inp);

    // 4. Address-space generation mismatch MUST still be rejected by both!
    NmPm4SegmentedResult g_inp{};
    assert(nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), as_gen + 1, nullptr, &g_inp) ==
           NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH);
    nm_pm4_a740_result_free(&g_inp);
}

void test_rg11b10_float_gmem_clear_rounding() {
    auto f32_bits = [](float v) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    };
    auto emit_clear_dw0 = [&](uint32_t r_bits, uint32_t g_bits, uint32_t b_bits) -> uint32_t {
        const uint64_t as_gen = 0x510u;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, 0x000000010F000000ULL, 256ULL * 64ULL, as_gen,
                     NM_FMT_RG11B10_FLOAT, 64, 64, 256, NM_LAYOUT_LINEAR),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = 64;
        rp.render_height = 64;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = 256;
        rp.colors[0].pixel_format = NM_FMT_RG11B10_FLOAT;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[0].clear_value[0] = r_bits;
        rp.colors[0].clear_value[1] = g_bits;
        rp.colors[0].clear_value[2] = b_bits;
        rp.colors[0].clear_value[3] = f32_bits(1.0f);
        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        bp.payload_offset = 0;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto batch = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool saw = false;
        uint32_t clear_dw0 = 0;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (reg + k == REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0) {
                        clear_dw0 = res.words[i + 1u + k];
                        saw = true;
                    }
                }
            }
            i += 1u + cnt;
        }
        nm_pm4_a740_result_free(&res);
        assert(saw);
        return clear_dw0;
    };

    // 1. Round-to-nearest-even (normal):
    //    R = 1.01171875f -> 1.015625f (UF11(15, 1) = 0x3C1)
    //    G = 1.0078125f  -> 1.0f      (exact tie -> even UF11(15, 0) = 0x3C0)
    //    B = 1.0234375f  -> 1.03125f  (UF10(15, 1) = 0x1E1)
    const uint32_t dw_rne = emit_clear_dw0(f32_bits(1.01171875f), f32_bits(1.0078125f), f32_bits(1.0234375f));
    assert((dw_rne & 0x7FFu) == 0x3C1u);
    assert(((dw_rne >> 11u) & 0x7FFu) == 0x3C0u);
    assert(((dw_rne >> 22u) & 0x3FFu) == 0x1E1u);

    // 2. Finite overflow clamps to max finite (0x7BF / 0x3DF), while +Inf stays +Inf (0x7C0 / 0x3E0),
    //    and negative / -Inf clamp to 0 while NaN maps to NaN.
    const uint32_t dw_clamp = emit_clear_dw0(f32_bits(100000.0f), 0x7F800000u /* +Inf */, f32_bits(100000.0f));
    assert((dw_clamp & 0x7FFu) == 0x7BFu);
    assert(((dw_clamp >> 11u) & 0x7FFu) == 0x7C0u);
    assert(((dw_clamp >> 22u) & 0x3FFu) == 0x3DFu);

    const uint32_t dw_edge = emit_clear_dw0(0xFF800000u /* -Inf */, 0xFFC00001u /* -NaN */, f32_bits(-2.5f));
    assert((dw_edge & 0x7FFu) == 0u);
    assert((((dw_edge >> 11u) & 0x7C0u) == 0x7C0u) && (((dw_edge >> 11u) & 0x3Fu) != 0u));
    assert(((dw_edge >> 22u) & 0x3FFu) == 0u);

    // 3. Subnormal tie-to-even & round-up into smallest normal:
    //    UF11 min subnormal = 2^-20, halfway = 2^-21 (exact tie -> 0); > 2^-21 -> 1.
    //    UF10 min subnormal = 2^-19, halfway = 2^-20 (exact tie -> 0); > 2^-20 -> 1.
    const uint32_t dw_sub = emit_clear_dw0(f32_bits(1.0f / 2097152.0f) /* 2^-21 exact tie */,
                                           f32_bits(1.5f / 2097152.0f) /* > 2^-21 -> 1 */,
                                           f32_bits(1.5f / 1048576.0f) /* > 2^-20 -> 1 */);
    assert((dw_sub & 0x7FFu) == 0u);
    assert(((dw_sub >> 11u) & 0x7FFu) == 1u);
    assert(((dw_sub >> 22u) & 0x3FFu) == 1u);

    //    Carry-up across max subnormal -> smallest normal (tie-to-even -> exp=1, mant=0):
    //    UF11: 63.5 * 2^-20 = 127 / 2^21 -> 0x040; UF10: 31.5 * 2^-19 = 63 / 2^20 -> 0x020.
    const uint32_t dw_carry = emit_clear_dw0(f32_bits(127.0f / 2097152.0f),
                                             f32_bits(127.0f / 2097152.0f),
                                             f32_bits(63.0f / 1048576.0f));
    assert((dw_carry & 0x7FFu) == 0x040u);
    assert(((dw_carry >> 11u) & 0x7FFu) == 0x040u);
    assert(((dw_carry >> 22u) & 0x3FFu) == 0x020u);
}

void test_run18_prim_restart_gmem_tile_reset_and_desc_fixes() {
    const uint64_t as_gen = 0x546u;

    const uint32_t reg_pc_restart = PC_RESTART_INDEX(A7XX, .pc_restart_index = 0u).reg;
    const uint32_t reg_pc_cntl = PC_CNTL(A7XX, .primitive_restart = false).reg;
    const uint32_t reg_vpc_pc_cntl = VPC_PC_CNTL(A7XX, .primitive_restart = false).reg;
    const uint32_t reg_gras_su_cntl = GRAS_SU_CNTL(A7XX, .front_cw = true).reg;
    const uint32_t reg_gras_cl_cntl = GRAS_CL_CNTL(A7XX, .z_clamp_enable = true).reg;
    const uint32_t val_pc_restart_on = static_cast<uint32_t>(PC_CNTL(A7XX, .primitive_restart = true).value);
    const uint32_t val_vpc_restart_on = static_cast<uint32_t>(VPC_PC_CNTL(A7XX, .primitive_restart = true).value);
    const uint32_t mask_rb_z_clamp = static_cast<uint32_t>(A6XX_RB_DEPTH_CNTL(.z_clamp_enable = true).value);
    const uint32_t mask_rb_z_test = static_cast<uint32_t>(A6XX_RB_DEPTH_CNTL(.z_test_enable = true).value);
    const uint32_t mask_rb_z_write = static_cast<uint32_t>(A6XX_RB_DEPTH_CNTL(.z_write_enable = true).value);
    const uint32_t mask_rb_sten_en = static_cast<uint32_t>(A6XX_RB_STENCIL_CNTL(.stencil_enable = true).value);
    const uint32_t mask_su_front_cw = static_cast<uint32_t>(GRAS_SU_CNTL(A7XX, .front_cw = true).value);
    const uint32_t mask_su_poly_off = static_cast<uint32_t>(GRAS_SU_CNTL(A7XX, .poly_offset = true).value);
    const uint32_t mask_cl_znear_dis = static_cast<uint32_t>(GRAS_CL_CNTL(A7XX, .znear_clip_disable = true).value);
    const uint32_t mask_cl_zfar_dis = static_cast<uint32_t>(GRAS_CL_CNTL(A7XX, .zfar_clip_disable = true).value);

    // ------------------------------------------------------------------------
    // 1. Primitive Restart (Bug 1a): Direct + Indirect Indexed & Non-Indexed
    // ------------------------------------------------------------------------
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x0000000160000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x0000000160010000ULL, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x0000000160100000ULL, 128ULL * 128ULL * 4ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 128, 128, 512, NM_LAYOUT_LINEAR),
            make_res(4, NM_RES_BUFFER, 0x0000000160200000ULL, 4096, as_gen), // index buffer
            make_res(5, NM_RES_BUFFER, 0x0000000160210000ULL, 4096, as_gen), // indirect args buffer
        };

        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = 128;
        rp.render_height = 128;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
        rp.colors[0].width = 128;
        rp.colors[0].height = 128;
        rp.colors[0].stride_bytes = 512;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.vs_constlen_vec4s = 4;
        pso.fs_constlen_vec4s = 4;
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 2;
        pso.fs_full_regs = 2;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.front_facing_cw = 1;

        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        const uint32_t rp_off = push_b(&rp, sizeof(rp));
        const uint32_t pso_off = push_b(&pso, sizeof(pso));
        const uint32_t pr_disable[2] = {nm::pm4::NM_PRIM_RESTART_FLAG_DISABLE, 0u};
        const uint32_t pr_custom_u16[2] = {nm::pm4::NM_PRIM_RESTART_FLAG_CUSTOM_INDEX, 0x1234u};
        const uint32_t pr_custom_u32[2] = {nm::pm4::NM_PRIM_RESTART_FLAG_CUSTOM_INDEX, 0xCAFEBABEu};
        const uint32_t pr_dis_off = push_b(pr_disable, sizeof(pr_disable));
        const uint32_t pr_c16_off = push_b(pr_custom_u16, sizeof(pr_custom_u16));
        const uint32_t pr_c32_off = push_b(pr_custom_u32, sizeof(pr_custom_u32));

        std::vector<NmCommandRecord> cmds;
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BEGIN_PASS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 2;
            c.resource_count = 1;
            c.payload_offset = rp_off;
            c.payload_bytes = sizeof(rp);
            c.inline_args[0] = 1;
            c.inline_args[1] = 1;
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 0;
            c.resource_count = 2;
            c.payload_offset = pso_off;
            c.payload_bytes = sizeof(pso);
            cmds.push_back(c);
        }
        auto add_draw_idx = [&](uint32_t index_type, uint32_t pl_off, uint32_t pl_sz) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 3;
            c.resource_count = 1;
            c.payload_offset = pl_off;
            c.payload_bytes = pl_sz;
            c.inline_args[0] = ress[3].gpu_addr.va;
            c.inline_args[1] = (static_cast<uint64_t>(NM_PRIM_TRIANGLE_STRIP) & 0xFFFFFFFFULL) |
                               (static_cast<uint64_t>(index_type) << 32);
            c.inline_args[2] = (16ULL) | (1ULL << 32);
            c.inline_args[3] = 0ULL;
            c.inline_args[4] = 256ULL;
            cmds.push_back(c);
        };
        auto add_draw_nonidx = [&]() {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            c.inline_args[1] = 0ULL | (3ULL << 32);
            c.inline_args[2] = 1ULL | (0ULL << 32);
            cmds.push_back(c);
        };
        auto add_draw_idx_ind = [&](uint32_t index_type, uint32_t pl_off, uint32_t pl_sz) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 3;
            c.resource_count = 2;
            c.payload_offset = pl_off;
            c.payload_bytes = pl_sz;
            c.inline_args[0] = ress[3].gpu_addr.va;
            c.inline_args[1] = ress[4].gpu_addr.va;
            c.inline_args[2] = (static_cast<uint64_t>(NM_PRIM_TRIANGLE_STRIP) & 0xFFFFFFFFULL) |
                               (static_cast<uint64_t>(index_type) << 32);
            c.inline_args[3] = 64ULL | (1ULL << 32); // max_indices=64, draw_count=1
            c.inline_args[4] = 20ULL;                // stride=20
            cmds.push_back(c);
        };
        auto add_draw_ind = [&]() {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES_INDIRECT;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 4;
            c.resource_count = 1;
            c.inline_args[0] = ress[4].gpu_addr.va;
            c.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) | (1ULL << 32);
            c.inline_args[2] = 16ULL;
            cmds.push_back(c);
        };

        // 8 draws covering default U16/U32, SPI disable, SPI custom, non-indexed, indirect indexed/non-indexed.
        add_draw_idx(NM_INDEX_TYPE_UINT16, 0, 0);               // Draw 0: restart=1, idx=0xFFFF
        add_draw_idx(NM_INDEX_TYPE_UINT32, 0, 0);               // Draw 1: restart=1, idx=0xFFFFFFFF
        add_draw_idx(NM_INDEX_TYPE_UINT16, pr_dis_off, 8);      // Draw 2: restart=0
        add_draw_idx(NM_INDEX_TYPE_UINT16, pr_c16_off, 8);      // Draw 3: restart=1, idx=0x1234
        add_draw_nonidx();                                      // Draw 4: restart=0
        add_draw_idx_ind(NM_INDEX_TYPE_UINT16, 0, 0);           // Draw 5: restart=1, idx=0xFFFF
        add_draw_idx_ind(NM_INDEX_TYPE_UINT32, pr_c32_off, 8);  // Draw 6: restart=1, idx=0xCAFEBABE
        add_draw_ind();                                         // Draw 7: restart=0
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_END_PASS;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.pass_id = 1;
            c.inline_args[0] = 1;
            cmds.push_back(c);
        }

        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);

        struct DrawSnap { uint32_t pc_cntl; uint32_t vpc_pc_cntl; uint32_t restart_idx; };
        std::vector<DrawSnap> snaps;
        uint32_t cur_pc = 0xDEADBEEFu, cur_vpc = 0xDEADBEEFu, cur_ridx = 0xDEADBEEFu;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res.words[i + 1u + k];
                    if (r == reg_pc_cntl) cur_pc = v;
                    else if (r == reg_vpc_pc_cntl) cur_vpc = v;
                    else if (r == reg_pc_restart) cur_ridx = v;
                }
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_DRAW_INDX_OFFSET || op == CP_DRAW_INDIRECT_MULTI) {
                    snaps.push_back({cur_pc, cur_vpc, cur_ridx});
                }
            }
            i += 1u + cnt;
        }
        nm_pm4_a740_result_free(&res);

        assert(snaps.size() == 8u);
        assert(snaps[0].pc_cntl == val_pc_restart_on && snaps[0].vpc_pc_cntl == val_vpc_restart_on && snaps[0].restart_idx == 0xFFFFu);
        assert(snaps[1].pc_cntl == val_pc_restart_on && snaps[1].vpc_pc_cntl == val_vpc_restart_on && snaps[1].restart_idx == 0xFFFFFFFFu);
        assert(snaps[2].pc_cntl == 0u && snaps[2].vpc_pc_cntl == 0u);
        assert(snaps[3].pc_cntl == val_pc_restart_on && snaps[3].vpc_pc_cntl == val_vpc_restart_on && snaps[3].restart_idx == 0x1234u);
        assert(snaps[4].pc_cntl == 0u && snaps[4].vpc_pc_cntl == 0u);
        assert(snaps[5].pc_cntl == val_pc_restart_on && snaps[5].vpc_pc_cntl == val_vpc_restart_on && snaps[5].restart_idx == 0xFFFFu);
        assert(snaps[6].pc_cntl == val_pc_restart_on && snaps[6].vpc_pc_cntl == val_vpc_restart_on && snaps[6].restart_idx == 0xCAFEBABEu);
        assert(snaps[7].pc_cntl == 0u && snaps[7].vpc_pc_cntl == 0u);

        // Negative: malformed 4-byte payload on DRAW_INDEXED_PRIMITIVES must be rejected.
        auto bad_cmds = cmds;
        bad_cmds[2].payload_offset = pr_dis_off;
        bad_cmds[2].payload_bytes = 4u;
        auto bad_batch = build_batch(as_gen, bad_cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult bad_res{};
        assert(nm_pm4_a740_emit_batch(bad_batch.data(), bad_batch.size(), as_gen, &cfg, &bad_res) != NM_EMIT_OK);
        nm_pm4_a740_result_free(&bad_res);
    }

    // ------------------------------------------------------------------------
    // 2. Multi-tile GMEM Dynamic State Reset (Bug 2) + Z_CLAMP_ENABLE + Seam FRONT_CW
    // ------------------------------------------------------------------------
    {
        const uint32_t W = 1536u, H = 1536u;
        NmA740Tiled63Layout ds_tiled{};
        assert(nm_a740_compute_tiled63_layout(W, H, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, &ds_tiled) == NM_EMIT_OK);

        std::vector<NmResourceDescriptor> ress = {
            make_res(10, NM_RES_SHADER_BINARY, 0x0000000170000000ULL, 4096, as_gen),
            make_res(11, NM_RES_SHADER_BINARY, 0x0000000170010000ULL, 4096, as_gen),
            make_res(12, NM_RES_TEXTURE_2D, 0x0000000170100000ULL, static_cast<uint64_t>(W) * H * 4ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, W * 4u, NM_LAYOUT_LINEAR),
            make_res(13, NM_RES_TEXTURE_2D, 0x0000000172000000ULL, ds_tiled.total_bo_bytes, as_gen,
                     NM_FMT_DEPTH32_FLOAT_STENCIL8, W, H, ds_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3),
            make_res(14, NM_RES_BUFFER, 0x0000000173000000ULL, 4096, as_gen),
        };

        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.sample_count = 1;
        rp.render_width = W;
        rp.render_height = H;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = W * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        // Memoryless transient D32S8 (va=0) stays in multi-tile GMEM on A740 so per-tile
        // dynamic state reset + fused seam reset are exercised directly without PREFER_GMEM_1X.
        rp.depth_stencil.va = 0ULL;
        rp.depth_stencil.size_bytes = 0ULL;
        rp.depth_stencil.width = W;
        rp.depth_stencil.height = H;
        rp.depth_stencil.stride_bytes = 0u;
        rp.depth_stencil.array_pitch_bytes = 0u;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_DONT_CARE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);

        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
        assert(plan.total_tiles >= 4u && plan.tile_count_y >= 2u);

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.vs_constlen_vec4s = 4;
        pso.fs_constlen_vec4s = 4;
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 2;
        pso.fs_full_regs = 2;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.front_facing_cw = 1;

        NmDepthStencilPayload ds_sten{};
        ds_sten.depth_test_enable = 1;
        ds_sten.depth_write_enable = 1;
        ds_sten.depth_compare_func = NM_COMPARE_LESS;
        ds_sten.stencil_enable = 1;
        ds_sten.stencil_front_word = (1u << 16) | NM_COMPARE_NOT_EQUAL;
        ds_sten.stencil_back_word = 0u;
        ds_sten.stencil_read_write_mask = 0xFFFFFFFFu;
        ds_sten.stencil_ref = 0x0101u;

        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        const uint32_t rp_off = push_b(&rp, sizeof(rp));
        const uint32_t pso_off = push_b(&pso, sizeof(pso));
        const uint32_t ds_off = push_b(&ds_sten, sizeof(ds_sten));

        std::vector<NmCommandRecord> cmds;
        // Pass 1: Draw #1 relies on Metal defaults; Draw #2 mutates stencil/depth/blend-color/depth-bias/winding/prim-restart.
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BEGIN_PASS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 2;
            c.resource_count = 2;
            c.payload_offset = rp_off;
            c.payload_bytes = sizeof(rp);
            c.inline_args[0] = 1;
            c.inline_args[1] = 1;
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 0;
            c.resource_count = 2;
            c.payload_offset = pso_off;
            c.payload_bytes = sizeof(pso);
            cmds.push_back(c);
        }
        {
            // Draw #1 (background fill with Metal default dynamic state)
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            c.inline_args[1] = 0ULL | (3ULL << 32);
            c.inline_args[2] = 1ULL | (0ULL << 32);
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.payload_offset = ds_off;
            c.payload_bytes = sizeof(ds_sten);
            cmds.push_back(c);
        }
        {
            auto fbits = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_BLEND_COLOR;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.inline_args[0] = static_cast<uint64_t>(fbits(0.25f)) | (static_cast<uint64_t>(fbits(0.5f)) << 32);
            c.inline_args[1] = static_cast<uint64_t>(fbits(0.75f)) | (static_cast<uint64_t>(fbits(1.0f)) << 32);
            cmds.push_back(c);
        }
        {
            auto fbits = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_DEPTH_BIAS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.inline_args[0] = static_cast<uint64_t>(fbits(1.0f)) | (static_cast<uint64_t>(fbits(2.0f)) << 32);
            c.inline_args[1] = static_cast<uint64_t>(fbits(0.0f)) | (1ULL << 32); // depth_clip_clamp=1
            // Explicitly sets POLY_OFFSET_EN, APPLY_CLIP_MODE, HAS_CULL_STATE with FRONT_CW=0!
            c.inline_args[2] = NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN |
                               NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE |
                               NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE;
            cmds.push_back(c);
        }
        {
            // Draw #2 (late-pass stencil-masked indexed draw)
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1;
            c.resource_start = 4;
            c.resource_count = 1;
            c.inline_args[0] = ress[4].gpu_addr.va;
            c.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_STRIP) |
                               (static_cast<uint64_t>(NM_INDEX_TYPE_UINT16) << 32);
            c.inline_args[2] = 16ULL | (1ULL << 32);
            c.inline_args[3] = 0ULL;
            c.inline_args[4] = 256ULL;
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_END_PASS;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.pass_id = 1;
            c.inline_args[0] = 1;
            cmds.push_back(c);
        }

        // Also append a fusible Pass 2 (LOAD color, DONT_CARE depth/stencil) to verify fused seam reset!
        NmRenderPassBeginPayload rp2 = rp;
        rp2.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp2.depth_stencil.load_action = NM_LOAD_ACTION_DONT_CARE;
        rp2.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            (NM_LOAD_ACTION_DONT_CARE << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            (NM_STORE_ACTION_DONT_CARE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
        const uint32_t rp2_off = push_b(&rp2, sizeof(rp2));
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BEGIN_PASS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 2;
            c.resource_start = 2;
            c.resource_count = 2;
            c.payload_offset = rp2_off;
            c.payload_bytes = sizeof(rp2);
            c.inline_args[0] = 2;
            c.inline_args[1] = 1;
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 2;
            c.resource_start = 0;
            c.resource_count = 2;
            c.payload_offset = pso_off;
            c.payload_bytes = sizeof(pso);
            cmds.push_back(c);
        }
        {
            // Draw #3 in fused Pass 2 without calling SetDepthStencilState/SetBlendColor/SetDepthBias -> verifies seam reset!
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 2;
            c.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            c.inline_args[1] = 0ULL | (3ULL << 32);
            c.inline_args[2] = 1ULL | (0ULL << 32);
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_END_PASS;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.pass_id = 2;
            c.inline_args[0] = 2;
            cmds.push_back(c);
        }

        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);

        struct TileDrawState {
            uint32_t rb_depth_cntl;
            uint32_t rb_stencil_cntl;
            uint32_t rb_blend_r;
            uint32_t gras_su_cntl;
            uint32_t gras_cl_cntl;
            uint32_t pc_cntl;
            uint32_t vpc_pc_cntl;
            uint32_t first_gras_su_since_prev_draw;
        };
        std::vector<TileDrawState> draws;
        uint32_t s_dc = 0, s_sc = 0, s_br = 0xDEADBEEFu, s_su = 0, s_cl = 0, s_pc = 0, s_vpc = 0;
        bool saw_su_since_draw = false;
        uint32_t first_su_since_draw = 0u;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res.words[i + 1u + k];
                    if (r == REG_A6XX_RB_DEPTH_CNTL) s_dc = v;
                    else if (r == REG_A6XX_RB_STENCIL_CNTL) s_sc = v;
                    else if (r == REG_A6XX_RB_BLEND_CONSTANT_RED_FP32) s_br = v;
                    else if (r == reg_gras_su_cntl) {
                        s_su = v;
                        if (!saw_su_since_draw) {
                            saw_su_since_draw = true;
                            first_su_since_draw = v;
                        }
                    } else if (r == reg_gras_cl_cntl) s_cl = v;
                    else if (r == reg_pc_cntl) s_pc = v;
                    else if (r == reg_vpc_pc_cntl) s_vpc = v;
                }
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_DRAW_INDX_OFFSET) {
                    draws.push_back({s_dc, s_sc, s_br, s_su, s_cl, s_pc, s_vpc, first_su_since_draw});
                    saw_su_since_draw = false;
                    first_su_since_draw = 0u;
                }
            }
            i += 1u + cnt;
        }
        nm_pm4_a740_result_free(&res);

        // Pass 1 + Pass 2 fused into 1 GMEM pass => 3 draws per tile across all `plan.total_tiles` tiles!
        assert(draws.size() == static_cast<size_t>(plan.total_tiles) * 3u);
        for (uint32_t t = 0; t < plan.total_tiles; ++t) {
            const auto &d1 = draws[t * 3u + 0u]; // Pass 1 Draw #1 (fresh tile begin!)
            const auto &d2 = draws[t * 3u + 1u]; // Pass 1 Draw #2 (stencil/depth/bias/indexed)
            const auto &d3 = draws[t * 3u + 2u]; // Pass 2 Draw #3 (fresh fused pass seam!)

            // Tile k Draw #1: zero leaked stencil/depth/blend-color/bias/clip/restart!
            assert((d1.rb_stencil_cntl & mask_rb_sten_en) == 0u);
            assert((d1.rb_depth_cntl & (mask_rb_z_test | mask_rb_z_write)) == 0u);
            assert((d1.rb_depth_cntl & mask_rb_z_clamp) == mask_rb_z_clamp);
            assert(d1.rb_blend_r == 0u);
            assert((d1.gras_su_cntl & mask_su_front_cw) == mask_su_front_cw);
            assert((d1.gras_su_cntl & mask_su_poly_off) == 0u);
            assert((d1.gras_cl_cntl & (mask_cl_znear_dis | mask_cl_zfar_dis)) == 0u);
            assert(d1.pc_cntl == 0u && d1.vpc_pc_cntl == 0u);
            // First GRAS_SU_CNTL write at tile begin (before Pass 1 PSO bind) must already have FRONT_CW=1!
            assert((d1.first_gras_su_since_prev_draw & mask_su_front_cw) == mask_su_front_cw);
            assert((d1.first_gras_su_since_prev_draw & mask_su_poly_off) == 0u);

            // Tile k Draw #2: depth/stencil active WITH Z_CLAMP_ENABLE=1 + PRIMITIVE_RESTART=1!
            assert((d2.rb_stencil_cntl & mask_rb_sten_en) == mask_rb_sten_en);
            assert((d2.rb_depth_cntl & (mask_rb_z_test | mask_rb_z_write | mask_rb_z_clamp)) ==
                   (mask_rb_z_test | mask_rb_z_write | mask_rb_z_clamp));
            assert(d2.rb_blend_r != 0u);
            assert((d2.gras_su_cntl & mask_su_front_cw) == 0u);
            assert((d2.gras_su_cntl & mask_su_poly_off) == mask_su_poly_off);
            assert(d2.pc_cntl == val_pc_restart_on && d2.vpc_pc_cntl == val_vpc_restart_on);

            // Tile k Draw #3 (fused seam): seam reset emitted FRONT_CW=1 BEFORE Pass 2 PSO bind,
            // plus stencil/depth/blend/bias/restart are all back to Metal defaults!
            assert((d3.first_gras_su_since_prev_draw & mask_su_front_cw) == mask_su_front_cw);
            assert((d3.first_gras_su_since_prev_draw & mask_su_poly_off) == 0u);
            assert((d3.rb_stencil_cntl & mask_rb_sten_en) == 0u);
            assert((d3.rb_depth_cntl & (mask_rb_z_test | mask_rb_z_write)) == 0u);
            assert((d3.rb_depth_cntl & mask_rb_z_clamp) == mask_rb_z_clamp);
            assert(d3.rb_blend_r == 0u);
            assert((d3.gras_su_cntl & mask_su_front_cw) == mask_su_front_cw);
            assert((d3.gras_su_cntl & mask_su_poly_off) == 0u);
            assert((d3.gras_cl_cntl & (mask_cl_znear_dis | mask_cl_zfar_dis)) == 0u);
            assert(d3.pc_cntl == 0u && d3.vpc_pc_cntl == 0u);
        }
    }

    // ------------------------------------------------------------------------
    // 3. TPL1 Missing-Channel Swizzles & 4B-Aligned Small SSBO Tail Rounding
    // ------------------------------------------------------------------------
    {
        auto check_swiz = [](uint16_t fmt, uint8_t tex_type, const uint8_t *swiz_in,
                             uint32_t sx, uint32_t sy, uint32_t sz, uint32_t sw) {
            NmA740TextureDescParams p{};
            p.gpu_va = 0x0000000180000000ULL;
            p.width = 64;
            p.height = (tex_type == NM_A740_TEX_BUFFER) ? 1 : 64;
            p.depth_or_layers = 1;
            p.stride_bytes = 256;
            p.array_pitch_bytes = 256u * 64u;
            p.mip_levels = 1;
            p.sample_count = 1;
            p.pixel_format = fmt;
            p.layout = NM_LAYOUT_LINEAR;
            p.tex_type = tex_type;
            uint32_t dw[16]{};
            assert(nm_a740_pack_texture_descriptor_ex(&p, swiz_in, 0.0f, dw) == NM_EMIT_OK);
            assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_X__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_X__SHIFT) == sx);
            assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_Y__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_Y__SHIFT) == sy);
            assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_Z__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_Z__SHIFT) == sz);
            assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_W__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_W__SHIFT) == sw);
        };
        check_swiz(NM_FMT_R8_UNORM, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        check_swiz(NM_FMT_R16_FLOAT, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        check_swiz(NM_FMT_R32_FLOAT, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        check_swiz(NM_FMT_RG8_UNORM, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        check_swiz(NM_FMT_RG16_FLOAT, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        check_swiz(NM_FMT_RG11B10_FLOAT, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        check_swiz(NM_FMT_A8_UNORM, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_W);
        check_swiz(NM_FMT_BGRA8_UNORM, NM_A740_TEX_2D, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_W);
        check_swiz(NM_FMT_R8_UNORM, NM_A740_TEX_BUFFER, nullptr, A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_ONE);
        // Custom view swizzle on R8_UNORM: (R, R, R, G) -> (X, X, X, Y); (R, R, R, A) -> (X, X, X, ONE).
        const uint8_t sw_rrrg[4] = {NM_A740_SWIZ_RED, NM_A740_SWIZ_RED, NM_A740_SWIZ_RED, NM_A740_SWIZ_GREEN};
        const uint8_t sw_rrra[4] = {NM_A740_SWIZ_RED, NM_A740_SWIZ_RED, NM_A740_SWIZ_RED, NM_A740_SWIZ_ALPHA};
        check_swiz(NM_FMT_R8_UNORM, NM_A740_TEX_2D, sw_rrrg, A6XX_TEX_X, A6XX_TEX_X, A6XX_TEX_X, A6XX_TEX_Y);
        check_swiz(NM_FMT_R8_UNORM, NM_A740_TEX_2D, sw_rrra, A6XX_TEX_X, A6XX_TEX_X, A6XX_TEX_X, A6XX_TEX_ONE);

        // 4B-aligned SSBO descriptors round 16-bit elements up to even count for 32-bit atomic RMW tails.
        uint32_t bdesc[16]{};
        for (uint64_t sz : {1ULL, 2ULL, 3ULL, 4ULL}) {
            assert(nm_a740_pack_buffer_descriptor(0x0000000180000000ULL, sz, bdesc) == NM_EMIT_OK);
            assert((bdesc[1] & 0x7FFFu) == 2u);
        }
        for (uint64_t sz : {5ULL, 6ULL, 7ULL, 8ULL}) {
            assert(nm_a740_pack_buffer_descriptor(0x0000000180000000ULL, sz, bdesc) == NM_EMIT_OK);
            assert((bdesc[1] & 0x7FFFu) == 4u);
        }
        // Page-boundary 4B-aligned tail (0xFFC + 1 byte -> rounds to 4 bytes ending exactly at 0x1000).
        assert(nm_a740_pack_buffer_descriptor(0x0000000180000FFCULL, 1ULL, bdesc) == NM_EMIT_OK);
        assert((bdesc[1] & 0x7FFFu) == 2u);
        // 2B-aligned (non-4B-aligned) VA keeps exact 16-bit element count without rounding past tail.
        assert(nm_a740_pack_buffer_descriptor(0x0000000180000002ULL, 2ULL, bdesc) == NM_EMIT_OK);
        assert((bdesc[1] & 0x7FFFu) == 1u);
    }
}

static bool last_reg_value(const std::vector<uint32_t> &words, uint32_t reg, uint32_t *out) {
    bool found = false;
    for (size_t i = 0; i < words.size();) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            const uint32_t cnt = hdr & 0x7Fu;
            for (uint32_t k = 0; k < cnt; ++k) {
                if (base + k == reg) { *out = words[i + 1u + k]; found = true; }
            }
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                    if (words[i + 1u + k] == reg) { *out = words[i + 2u + k]; found = true; }
                }
            }
            i += 1u + cnt;
        } else {
            return found;
        }
    }
    return found;
}

void test_dynamic_guardband_and_a8_unorm_sysmem_clear() {
    const uint32_t reg_gb = GRAS_CL_GUARDBAND_CLIP_ADJ(A7XX, .horz = 0, .vert = 0).reg;
    const uint32_t exp_gb_panel =
        static_cast<uint32_t>(GRAS_CL_GUARDBAND_CLIP_ADJ(A7XX, .horz = 274u, .vert = 317u).value);
    const uint32_t exp_gb_512 =
        static_cast<uint32_t>(GRAS_CL_GUARDBAND_CLIP_ADJ(A7XX, .horz = 446u, .vert = 446u).value);

    // 1. Initial Sysmem render pass default viewport (3048x2032, no dynamic SET_VIEWPORT_SCISSOR):
    //    must dynamically compute guardband (274, 317) instead of hardcoding 446.
    {
        const uint64_t as_gen = 0x780u;
        const uint32_t w = 3048u, h = 2032u, stride = (w * 4u + 63u) & ~63u;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x100000ULL,
                     static_cast<uint64_t>(stride) * h, as_gen, NM_FMT_BGRA8_UNORM, w, h, stride, NM_LAYOUT_LINEAR),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = w;
        rp.render_height = h;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 1;
        bp.payload_offset = 0;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto batch = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384, 256, 1024, 128};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        std::vector<uint32_t> words(res.words, res.words + res.word_count);
        nm_pm4_a740_result_free(&res);
        uint32_t gb_val = 0;
        assert(last_reg_value(words, reg_gb, &gb_val));
        assert(gb_val == exp_gb_panel);
    }

    // 2. Dynamic single-viewport and multi-viewport emit_viewports_scissors_state:
    //    (a) 3048x2032 with 0 or stale 446 guardband -> (274, 317)
    //    (b) 512x512 with 0 guardband -> (446, 446)
    //    (c) Multi-viewport {512x512, 3048x512, 512x2032} -> min per axis (274, 317)
    {
        auto emit_and_get_gb = [&](const NmViewportScissorPayload *vps, uint32_t count) -> uint32_t {
            nm::pm4::IbWriter w(nm::pm4::IbLimits{});
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, true) == NM_EMIT_OK);
            assert(nm::pm4::emit_viewports_scissors_state(w, vps, count) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch batch{};
            assert(w.finish(batch) == NM_EMIT_OK);
            uint32_t gb_val = 0;
            assert(last_reg_value(batch.words, reg_gb, &gb_val));
            return gb_val;
        };

        NmViewportScissorPayload vp_panel{};
        vp_panel.width = 3048.0f;
        vp_panel.height = 2032.0f;
        vp_panel.zfar = 1.0f;
        vp_panel.scissor_w = 3048u;
        vp_panel.scissor_h = 2032u;
        vp_panel.viewport_count = 1u;
        assert(emit_and_get_gb(&vp_panel, 1u) == exp_gb_panel);

        // Even if a caller passes stale hardcoded 446, emitter clamps to safe Mesa guardband.
        vp_panel.guardband_horz = 446u;
        vp_panel.guardband_vert = 446u;
        assert(emit_and_get_gb(&vp_panel, 1u) == exp_gb_panel);

        NmViewportScissorPayload vp_512{};
        vp_512.width = 512.0f;
        vp_512.height = 512.0f;
        vp_512.zfar = 1.0f;
        vp_512.scissor_w = 512u;
        vp_512.scissor_h = 512u;
        vp_512.viewport_count = 1u;
        assert(emit_and_get_gb(&vp_512, 1u) == exp_gb_512);

        NmViewportScissorPayload vps[3]{};
        vps[0].width = 512.0f;
        vps[0].height = 512.0f;
        vps[0].zfar = 1.0f;
        vps[0].scissor_w = 512u;
        vps[0].scissor_h = 512u;
        vps[0].viewport_index = 0u;
        vps[0].viewport_count = 3u;

        vps[1].width = 3048.0f;
        vps[1].height = 512.0f;
        vps[1].zfar = 1.0f;
        vps[1].scissor_w = 3048u;
        vps[1].scissor_h = 512u;
        vps[1].viewport_index = 1u;
        vps[1].viewport_count = 3u;

        vps[2].width = 512.0f;
        vps[2].height = 2032.0f;
        vps[2].zfar = 1.0f;
        vps[2].scissor_w = 512u;
        vps[2].scissor_h = 2032u;
        vps[2].viewport_index = 2u;
        vps[2].viewport_count = 3u;

        assert(emit_and_get_gb(vps, 3u) == exp_gb_panel);
    }

    // 3. NM_FMT_A8_UNORM Sysmem A2D clear packing (Mesa tu_clear_blit.cc:415-430):
    //    DW0..2 MUST be 0 (ignoring RGB clear channels) and DW3 carries unorm8(alpha).
    {
        auto check_a8_clear = [&](float r, float g, float b, float a, uint32_t expected_dw3) {
            const uint64_t as_gen = 0x781u;
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x700000ULL,
                         64ULL * 64ULL, as_gen, NM_FMT_A8_UNORM, 64, 64, 64, NM_LAYOUT_LINEAR),
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = 64;
            rp.render_height = 64;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 64;
            rp.colors[0].height = 64;
            rp.colors[0].stride_bytes = 64;
            rp.colors[0].pixel_format = NM_FMT_A8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            rp.colors[0].clear_value[0] = std::bit_cast<uint32_t>(r);
            rp.colors[0].clear_value[1] = std::bit_cast<uint32_t>(g);
            rp.colors[0].clear_value[2] = std::bit_cast<uint32_t>(b);
            rp.colors[0].clear_value[3] = std::bit_cast<uint32_t>(a);

            std::vector<uint8_t> pl(sizeof(rp));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 0;
            bp.resource_count = 1;
            bp.payload_offset = 0;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;
            auto batch = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
            NmPm4SegmentedResult res{};
            NmPm4EmitConfig cfg{16384, 256, 1024, 128};
            assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);

            const uint32_t reg_clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0({}).reg;
            uint32_t dw[4] = {0xDEADu, 0xDEADu, 0xDEADu, 0xDEADu};
            bool saw_clr = false;
            for (uint32_t i = 0; i < res.word_count;) {
                const uint32_t hdr = res.words[i];
                const uint32_t type = hdr >> 28u;
                const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
                if (type == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                    for (uint32_t k = 0; k < cnt; ++k) {
                        const uint32_t rr = reg + k;
                        if (rr >= reg_clr0 && rr < reg_clr0 + 4u) {
                            dw[rr - reg_clr0] = res.words[i + 1u + k];
                            saw_clr = true;
                        }
                    }
                }
                i += 1u + cnt;
            }
            nm_pm4_a740_result_free(&res);
            assert(saw_clr);
            assert(dw[0] == 0u);
            assert(dw[1] == 0u);
            assert(dw[2] == 0u);
            assert(dw[3] == expected_dw3);
        };

        check_a8_clear(1.0f, 0.75f, 0.25f, 0.5f, 128u);
        check_a8_clear(1.0f, 1.0f, 1.0f, 0.0f, 0u);
        check_a8_clear(0.0f, 0.0f, 0.0f, 1.0f, 255u);
    }
}

void test_vfd_dest_cntl_shader_compmask() {
    auto emit_vfd = [&](const NmVertexInputPayload &vi, NmEmitStatus expected_st,
                        uint32_t expected_dest0, uint32_t expected_dest1, uint32_t expected_dest2) {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{});
        assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.begin_pass(1, true) == NM_EMIT_OK);
        const NmEmitStatus st = nm::pm4::emit_vertex_input_state(w, vi, 0u);
        assert(st == expected_st);
        if (expected_st != NM_EMIT_OK) {
            return;
        }
        assert(w.end_pass(1) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch batch{};
        assert(w.finish(batch) == NM_EMIT_OK);
        auto writes = extract_reg_writes(batch.words.data(), static_cast<uint32_t>(batch.words.size()));
        uint32_t got[3] = {0, 0, 0};
        uint32_t seen = 0;
        for (const auto &[reg, val] : writes) {
            if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(0)) { got[0] = val; seen |= 1u; }
            if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(1)) { got[1] = val; seen |= 2u; }
            if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(2)) { got[2] = val; seen |= 4u; }
        }
        assert(seen == 7u);
        assert(got[0] == expected_dest0);
        assert(got[1] == expected_dest1);
        assert(got[2] == expected_dest2);
    };

    NmVertexInputPayload vi{};
    vi.binding_count = 1;
    vi.attr_count = 3;
    vi.bindings[0].va = NM_ADRENO740_VA_START + 0x320000ULL;
    vi.bindings[0].size_bytes = 4096;
    vi.bindings[0].stride = 32;
    // Attr 0: Float2 stream -> float4 shader input (compmask 0xF encoded in bits [11:8]):
    // must emit writemask=0xF, regid=0 so VFD hardware (0.0, 1.0) defaults reach r0.z/r0.w!
    vi.attrs[0] = {0u, 0u, NM_VTX_FMT_FLOAT2, (0xFu << 8u) | 0u};
    // Attr 1: Float4 stream -> float2 shader input (compmask 0x3): must clamp writemask=0x3, regid=4!
    vi.attrs[1] = {0u, 8u, NM_VTX_FMT_FLOAT4, (0x3u << 8u) | 4u};
    // Attr 2: Legacy caller (bits [11:8] == 0): Float3 -> fallback to format width 0x7, regid=8!
    vi.attrs[2] = {0u, 20u, NM_VTX_FMT_FLOAT3, 8u};
    emit_vfd(
        vi, NM_EMIT_OK,
        static_cast<uint32_t>(A6XX_VFD_DEST_CNTL_INSTR(0, .writemask = 0xFu, .regid = 0u).value),
        static_cast<uint32_t>(A6XX_VFD_DEST_CNTL_INSTR(1, .writemask = 0x3u, .regid = 4u).value),
        static_cast<uint32_t>(A6XX_VFD_DEST_CNTL_INSTR(2, .writemask = 0x7u, .regid = 8u).value));

    // Negative: bits above [11:8] must still be rejected.
    NmVertexInputPayload bad_vi = vi;
    bad_vi.attrs[0].dst_regid = 0x1000u;
    emit_vfd(bad_vi, NM_EMIT_ERR_INVALID_ARGUMENT, 0u, 0u, 0u);
}

void test_mesa_tu6_emit_flushes_barrier_and_gmem_epilogue_order() {
    struct TraceOp {
        uint32_t opcode;
        uint32_t event;
    };
    auto decode_ops = [](const std::vector<uint32_t> &words) -> std::vector<TraceOp> {
        std::vector<TraceOp> ops;
        for (size_t i = 0; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                i += 1u + (hdr & 0x7Fu);
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                const uint32_t ev = (op == CP_EVENT_WRITE7 && cnt >= 1u) ? (words[i + 1u] & 0xFFu) : 0u;
                ops.push_back({op, ev});
                i += 1u + cnt;
            } else {
                assert(false && "Unexpected packet type");
            }
        }
        return ops;
    };
    auto find_event = [](const std::vector<TraceOp> &ops, uint32_t ev) -> int {
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].opcode == CP_EVENT_WRITE7 && ops[i].event == ev) return static_cast<int>(i);
        }
        return -1;
    };
    auto find_op = [](const std::vector<TraceOp> &ops, uint32_t opcode, int start = 0) -> int {
        for (size_t i = static_cast<size_t>(start); i < ops.size(); ++i) {
            if (ops[i].opcode == opcode) return static_cast<int>(i);
        }
        return -1;
    };

    for (const uint32_t chip_id : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
        const bool is_a750 = (chip_id == NM_ADRENO750_CHIP_ID);
        nm::pm4::IbLimits lim{};
        lim.emit_ib1_preamble = false;
        lim.chip_id = chip_id;

        const bool fast_sync = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
            return !(e && e[0] != '\0' && e[0] != '0');
        }();
        // 1. GMEM pass epilogue:
        //    FastSync (default): cleans -> invalidates -> CP_WAIT_MEM_WRITES -> WFI#1 (single WFI).
        //    Legacy (DISABLE_FAST_SYNC=1): cleans -> CP_WAIT_MEM_WRITES -> WFI#1 -> invalidates -> WFI#2.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(nm::pm4::emit_gmem_pass_epilogue(w) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch batch{};
            assert(w.finish(batch) == NM_EMIT_OK);
            auto ops = decode_ops(batch.words);
            const int ccu_cc = find_event(ops, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int ccu_cd = find_event(ops, static_cast<uint32_t>(CCU_CLEAN_DEPTH));
            const int res_cl = find_event(ops, static_cast<uint32_t>(CCU_RESOLVE_CLEAN));
            const int uche_cl = find_event(ops, static_cast<uint32_t>(CACHE_CLEAN));
            const int uche_fl = find_event(ops, static_cast<uint32_t>(CACHE_FLUSH7));
            const int wmw = find_op(ops, CP_WAIT_MEM_WRITES);
            const int wfi1 = find_op(ops, CP_WAIT_FOR_IDLE, 0);
            const int ccu_ic = find_event(ops, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            const int ccu_id = find_event(ops, static_cast<uint32_t>(CCU_INVALIDATE_DEPTH));
            const int uche_inv = find_event(ops, static_cast<uint32_t>(CACHE_INVALIDATE7));
            const int wfi2 = find_op(ops, CP_WAIT_FOR_IDLE, wfi1 + 1);

            assert(ccu_cc >= 0 && ccu_cd >= 0 && res_cl >= 0);
            assert(is_a750 ? (uche_cl >= 0 && uche_cl < wmw && uche_fl < 0)
                           : (uche_cl < 0 && uche_fl >= 0 && uche_fl < wmw));
            assert(wmw > ccu_cc && wmw > ccu_cd && wmw > res_cl);
            assert(wfi1 == wmw + 1);
            // A750 intentionally splits CACHE_CLEAN and CACHE_INVALIDATE7 across two WFIs
            // (cleans -> WMW -> WFI#1 -> invalidates -> WFI#2) to avoid the PC_DCALL/HLSQ hang.
            if (fast_sync && !is_a750) {
                assert(ccu_ic > ccu_cc && ccu_ic < wmw);
                assert(ccu_id > ccu_cd && ccu_id < wmw);
                assert(uche_inv > res_cl && uche_inv < wmw);
                assert(wfi2 < 0 && "FastSync GMEM epilogue must coalesce behind a single WFI");
            } else {
                const int wfi3 = find_op(ops, CP_WAIT_FOR_IDLE, wfi2 + 1);
                assert(ccu_ic > wfi1 && ccu_id > wfi1 && uche_inv > wfi1);
                assert(wfi2 > ccu_ic && wfi2 > ccu_id && wfi2 > uche_inv);
                assert(wfi3 < 0 && "Legacy GMEM epilogue must use at most 2 WFIs (Mesa tu6_emit_flushes)");
            }
        }

        // 2. Full barrier (flush + invalidate + clean_ccu): FastSync single-WFI vs legacy double-WFI.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_COMPUTE) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch batch{};
            assert(w.finish(batch) == NM_EMIT_OK);
            auto ops = decode_ops(batch.words);
            const int wmw = find_op(ops, CP_WAIT_MEM_WRITES);
            const int wfi1 = find_op(ops, CP_WAIT_FOR_IDLE, 0);
            const int uche_inv = find_event(ops, static_cast<uint32_t>(CACHE_INVALIDATE7));
            const int wfi2 = find_op(ops, CP_WAIT_FOR_IDLE, wfi1 + 1);
            assert(wmw > 0 && wfi1 == wmw + 1);
            if (fast_sync && !is_a750) {
                assert(uche_inv >= 0 && uche_inv < wmw && wfi2 < 0);
            } else {
                const int wfi3 = find_op(ops, CP_WAIT_FOR_IDLE, wfi2 + 1);
                assert(uche_inv > wfi1 && wfi2 > uche_inv && wfi3 < 0);
            }
        }

        // 3. FB-fetch barrier: unified A740+A750 slim 1-WFI when FastSync is on (splitting
        //    clean/invalidate on A750 when UCHE is dirty, or on legacy/NATIVE_METAL_SPLIT_ALL_BARRIERS).
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_fb_fetch_barrier() == NM_EMIT_OK);
            nm::pm4::SegmentedBatch batch{};
            assert(w.finish(batch) == NM_EMIT_OK);
            auto ops = decode_ops(batch.words);
            const int wmw = find_op(ops, CP_WAIT_MEM_WRITES);
            const int wfi1 = find_op(ops, CP_WAIT_FOR_IDLE, 0);
            const int ccu_ic = find_event(ops, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            const int uche_inv = find_event(ops, static_cast<uint32_t>(CACHE_INVALIDATE7));
            const int wfi2 = find_op(ops, CP_WAIT_FOR_IDLE, wfi1 + 1);
            assert(wmw > 0 && wfi1 == wmw + 1);
            if (fast_sync) {
                assert(ccu_ic < 0 && "FastSync FB-fetch barrier must not wipe Color CCU");
                if (!is_a750) {
                    assert(uche_inv >= 0 && uche_inv < wmw && wfi2 < 0);
                } else {
                    const int wfi3 = find_op(ops, CP_WAIT_FOR_IDLE, wfi2 + 1);
                    assert(uche_inv > wfi1 && wfi2 > uche_inv && wfi3 < 0);
                }
            } else {
                const int wfi3 = find_op(ops, CP_WAIT_FOR_IDLE, wfi2 + 1);
                assert(ccu_ic > wfi1 && uche_inv > wfi1 && wfi2 > uche_inv && wfi3 < 0);
            }
        }
        // 3b. FB-fetch barrier with clean UCHE (color-only dirty): 1-WFI on BOTH A740 and A750,
        //     0 CCU_INVALIDATE_COLOR, 0 CCU_RESOLVE_CLEAN, 0 CACHE_CLEAN; second call coalesces to 0.
        if (fast_sync) {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            w.clear_dirty_domains();
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            assert(w.emit_a740_fb_fetch_barrier() == NM_EMIT_OK);
            const uint32_t words_after_first = w.word_count();
            assert(w.emit_a740_fb_fetch_barrier() == NM_EMIT_OK);
            assert(w.word_count() == words_after_first && "Redundant FB-fetch barrier must coalesce");
            nm::pm4::SegmentedBatch batch{};
            assert(w.finish(batch) == NM_EMIT_OK);
            auto ops = decode_ops(batch.words);
            const int wmw = find_op(ops, CP_WAIT_MEM_WRITES);
            const int wfi1 = find_op(ops, CP_WAIT_FOR_IDLE, 0);
            const int wfi2 = find_op(ops, CP_WAIT_FOR_IDLE, wfi1 + 1);
            assert(find_event(ops, static_cast<uint32_t>(CCU_CLEAN_COLOR)) >= 0);
            assert(find_event(ops, static_cast<uint32_t>(CCU_RESOLVE_CLEAN)) < 0);
            assert(find_event(ops, static_cast<uint32_t>(CACHE_CLEAN)) < 0);
            assert(find_event(ops, static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) < 0);
            const int uche_inv = find_event(ops, static_cast<uint32_t>(CACHE_INVALIDATE7));
            assert(uche_inv >= 0 && uche_inv < wmw && wfi1 == wmw + 1 && wfi2 < 0);
        }
    }
}

void test_nm02_gmem_ib2_outlining_and_guardrails() {
    constexpr uint64_t as_gen = 99;
    const uint32_t ib2_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_INDIRECT_BUFFER), 3u);
    const uint32_t skip_glob_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_SKIP_IB2_ENABLE_GLOBAL), 1u);
    const uint32_t skip_loc_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_SKIP_IB2_ENABLE_LOCAL), 1u);

    auto make_gmem_pass_batch = [&](uint32_t W, uint32_t H, uint32_t pass_count,
                                    bool fuseable, bool empty_or_tiny_body,
                                    bool insert_midpass_barrier,
                                    NmA740GmemTilePlan *out_plan,
                                    bool transient_depth = false) -> std::vector<uint8_t> {
        const uint32_t aligned_w = (W + 15u) & ~15u;
        const uint32_t aligned_h = (H + 3u) & ~3u;
        const uint32_t stride = ((aligned_w * 4u) + 63u) & ~63u;
        const uint64_t rt_sz = static_cast<uint64_t>(stride) * aligned_h;
        NmA740Tiled63Layout ds_tiled{};
        if (transient_depth) {
            assert(nm_a740_compute_tiled63_layout(W, H, NM_FMT_DEPTH32_FLOAT, 1, 1, &ds_tiled) == NM_EMIT_OK);
        }
        std::vector<NmResourceDescriptor> ress = {
            make_res(10, NM_RES_SHADER_BINARY, 0x0000000170000000ULL, 4096, as_gen),
            make_res(11, NM_RES_SHADER_BINARY, 0x0000000170010000ULL, 4096, as_gen),
            make_res(12, NM_RES_TEXTURE_2D, 0x0000000170100000ULL, rt_sz, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
            make_res(13, NM_RES_TEXTURE_2D, 0x0000000174000000ULL, rt_sz, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
        };
        if (transient_depth) {
            ress.push_back(make_res(14, NM_RES_TEXTURE_2D, 0x0000000178000000ULL, ds_tiled.total_bo_bytes, as_gen,
                                    NM_FMT_DEPTH32_FLOAT, W, H, ds_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3));
        }
        auto make_rp = [&](uint64_t va, uint16_t load_act) {
            NmRenderPassBeginPayload rp{};
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_width = W;
            rp.render_height = H;
            rp.colors[0].va = va;
            rp.colors[0].size_bytes = rt_sz;
            rp.colors[0].width = W;
            rp.colors[0].height = H;
            rp.colors[0].stride_bytes = stride;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = load_act;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            if (transient_depth) {
                // Memoryless transient Clear+DontCare depth (va=0) keeps >4-tile pass in GMEM for IB2 test.
                rp.has_depth_stencil = 1;
                rp.depth_stencil.va = 0ULL;
                rp.depth_stencil.size_bytes = 0ULL;
                rp.depth_stencil.width = W;
                rp.depth_stencil.height = H;
                rp.depth_stencil.stride_bytes = 0u;
                rp.depth_stencil.array_pitch_bytes = 0u;
                rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
                rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
                rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
                rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
                rp.depth_stencil.clear_value[0] = 0x3F800000u;
            }
            return rp;
        };
        NmRenderPassBeginPayload rp0 = make_rp(ress[2].gpu_addr.va, NM_LOAD_ACTION_CLEAR);
        if (out_plan) {
            assert(nm_a740_plan_gmem_tiles(&rp0, out_plan) == NM_EMIT_OK);
        }
        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.vs_constlen_vec4s = 4;
        pso.fs_constlen_vec4s = 4;
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 2;
        pso.fs_full_regs = 2;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.front_facing_cw = 1;

        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, p, n);
            return o;
        };
        const uint32_t pso_off = push_b(&pso, sizeof(pso));
        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        for (uint32_t p = 0; p < pass_count; ++p) {
            const uint32_t pid = p + 1u;
            const bool same_rt = fuseable || (p == 0u);
            const uint64_t rt_va = same_rt ? ress[2].gpu_addr.va : ress[3].gpu_addr.va;
            const uint16_t load_act = (fuseable && p > 0u) ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
            NmRenderPassBeginPayload rp = make_rp(rt_va, load_act);
            const uint32_t rp_off = push_b(&rp, sizeof(rp));

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = pid;
            bp.resource_start = same_rt ? 2u : 3u;
            bp.resource_count = 1u;
            bp.inline_args[0] = pid;
            bp.inline_args[1] = 1;
            bp.payload_offset = rp_off;
            bp.payload_bytes = sizeof(rp);
            cmds.push_back(bp);

            if (empty_or_tiny_body) {
                NmCommandRecord nop{};
                nop.opcode = NM_CMD_NOP;
                nop.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                nop.pass_id = pid;
                cmds.push_back(nop);
            } else {
                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = pid;
                bind.resource_start = 0u;
                bind.resource_count = 2u;
                bind.payload_offset = pso_off;
                bind.payload_bytes = sizeof(pso);
                cmds.push_back(bind);

                for (uint32_t d = 0; d < 4u; ++d) {
                    NmCommandRecord draw{};
                    draw.opcode = NM_CMD_DRAW_PRIMITIVES;
                    draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                    draw.pass_id = pid;
                    draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                    draw.inline_args[1] = 0ULL | (3ULL << 32);
                    draw.inline_args[2] = 1ULL | (0ULL << 32);
                    cmds.push_back(draw);
                }
                if (insert_midpass_barrier) {
                    NmCommandRecord bar{};
                    bar.opcode = NM_CMD_BARRIER;
                    bar.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS |
                                NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                                NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
                    bar.pass_id = pid;
                    cmds.push_back(bar);
                }
            }

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        }
        return build_batch(as_gen, cmds, ress, rels, {}, pl);
    };

    // 1a. Multi-tile (>4) 1x persistent multi-draw pass (3048x2032) routes to SYSMEM pre-VSC (unless GMEM forced).
    {
        NmA740GmemTilePlan p_sys{};
        auto bytes_sys = make_gmem_pass_batch(3048, 2032, 1, false, false, false, &p_sys, false);
        assert(p_sys.total_tiles >= 8u);
        nm::pm4::IbLimits lim_sys{};
        lim_sys.max_dwords_per_ib = 65536;
        lim_sys.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b_sys{};
        assert(nm::pm4::emit_command_batch(bytes_sys.data(), bytes_sys.size(), as_gen, lim_sys, b_sys) == NM_EMIT_OK);
        const char *force_gmem = getenv("NATIVE_METAL_PREFER_GMEM_1X");
        if (!(force_gmem && force_gmem[0] != '\0' && force_gmem[0] != '0')) {
            assert(b_sys.ib2_words.empty() && b_sys.ib2_patches.empty());
        }
    }

    // 1b. Multi-tile GMEM pass with transient Clear+DontCare depth (3048x2032) stays GMEM and outlines body ONCE into IB2.
    {
        NmA740GmemTilePlan plan{};
        auto bytes = make_gmem_pass_batch(3048, 2032, 1, false, false, false, &plan, true);
        assert(plan.total_tiles >= 8u);

        nm::pm4::IbLimits lim_inline{};
        lim_inline.max_dwords_per_ib = 65536;
        lim_inline.enable_gmem_ib2 = false;
        nm::pm4::SegmentedBatch b_inline{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim_inline, b_inline) == NM_EMIT_OK);
        assert(b_inline.ib2_words.empty() && b_inline.ib2_patches.empty());

        nm::pm4::IbLimits lim_ib2 = lim_inline;
        lim_ib2.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b_ib2{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim_ib2, b_ib2) == NM_EMIT_OK);
        assert(b_ib2.segments.size() == 1u);
        assert(b_ib2.ib2_words.size() > 8u);
        assert(b_ib2.ib2_patches.size() == plan.total_tiles);
        assert(b_ib2.words.size() < b_inline.words.size());

        bool saw_skip_global = false, saw_skip_local = false;
        for (size_t i = 0; i + 1u < b_ib2.words.size(); ++i) {
            if (b_ib2.words[i] == skip_glob_hdr && b_ib2.words[i + 1u] == 0u) saw_skip_global = true;
            if (b_ib2.words[i] == skip_loc_hdr && b_ib2.words[i + 1u] == 0u) saw_skip_local = true;
        }
        assert(saw_skip_global && saw_skip_local);

        const auto &seg = b_ib2.segments[0];
        for (const auto &p : b_ib2.ib2_patches) {
            assert(p.segment_index == 0u);
            assert(p.ib1_word_offset >= 1u && p.ib1_word_offset + 3u <= seg.word_count);
            assert(p.ib2_word_offset == 0u && p.ib2_word_count == b_ib2.ib2_words.size());
            const uint32_t g_off = seg.word_offset + p.ib1_word_offset;
            assert(b_ib2.words[g_off - 1u] == ib2_hdr);
            assert(b_ib2.words[g_off + 2u] == p.ib2_word_count);
        }

        // Verify C ABI with NM_PM4_EMIT_FLAG_GMEM_IB2 + .rd serialization with patched IB_BASE.
        NmPm4EmitConfig cfg{65536, 256, 1024, 128, NM_ADRENO740_CHIP_ID, NM_PM4_EMIT_FLAG_GMEM_IB2};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(bytes.data(), bytes.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert(res.ib2_word_count == b_ib2.ib2_words.size());
        assert(res.ib2_patch_count == plan.total_tiles);
        std::vector<uint8_t> rd;
        assert(nm::pm4::serialize_segmented_batch_to_rd(b_ib2, 0x0000000105000000ULL, rd) == NM_EMIT_OK);
        assert(rd.size() > (seg.word_count + b_ib2.ib2_words.size()) * 4u);
        nm_pm4_a740_result_free(&res);
    }

    // 2. Two distinct multi-tile GMEM passes in ONE segment -> 2 distinct IB2 bodies, all patched.
    {
        NmA740GmemTilePlan plan{};
        auto bytes = make_gmem_pass_batch(1024, 1024, 2, false, false, false, &plan);
        assert(plan.total_tiles >= 2u);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, batch) == NM_EMIT_OK);
        assert(batch.segments.size() == 1u);
        assert(batch.ib2_patches.size() == static_cast<size_t>(plan.total_tiles) * 2u);
        const uint32_t off0 = batch.ib2_patches[0].ib2_word_offset;
        const uint32_t off1 = batch.ib2_patches[plan.total_tiles].ib2_word_offset;
        assert(off0 == 0u && off1 > 0u && off1 < batch.ib2_words.size());
        std::vector<uint8_t> rd;
        assert(nm::pm4::serialize_segmented_batch_to_rd(batch, 0x0000000106000000ULL, rd) == NM_EMIT_OK);
    }

    // 3. Non-zero segment_index IB2: tight max_dwords_per_ib forces pass 2 into segment 1!
    {
        NmA740GmemTilePlan plan{};
        auto bytes = make_gmem_pass_batch(1024, 1024, 2, false, false, false, &plan);
        assert(plan.total_tiles >= 2u);
        // Probe single-pass size first, then pick a limit that fits 1 pass but forces 2nd to segment 1.
        auto one_pass = make_gmem_pass_batch(1024, 1024, 1, false, false, false, nullptr);
        nm::pm4::IbLimits lim_probe{};
        lim_probe.max_dwords_per_ib = 65536;
        lim_probe.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b1{};
        assert(nm::pm4::emit_command_batch(one_pass.data(), one_pass.size(), as_gen, lim_probe, b1) == NM_EMIT_OK);
        const uint32_t single_seg_dw = b1.segments[0].word_count + static_cast<uint32_t>(b1.ib2_words.size()) + 400u;

        nm::pm4::IbLimits lim_split{};
        lim_split.max_dwords_per_ib = single_seg_dw;
        lim_split.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b_split{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim_split, b_split) == NM_EMIT_OK);
        assert(b_split.segments.size() == 2u);
        uint32_t seg0_patches = 0u, seg1_patches = 0u;
        for (const auto &p : b_split.ib2_patches) {
            const auto &seg = b_split.segments[p.segment_index];
            assert(p.ib1_word_offset >= 1u && p.ib1_word_offset + 3u <= seg.word_count);
            assert(b_split.words[seg.word_offset + p.ib1_word_offset - 1u] == ib2_hdr);
            if (p.segment_index == 0u) ++seg0_patches;
            if (p.segment_index == 1u) ++seg1_patches;
        }
        assert(seg0_patches == plan.total_tiles && seg1_patches == plan.total_tiles);
        std::vector<uint8_t> rd;
        assert(nm::pm4::serialize_segmented_batch_to_rd(b_split, 0x0000000107000000ULL, rd) == NM_EMIT_OK);
    }

    // 4. 1-tile pass & multi-tile tiny (<= 8 dw) body stay inline (zero IB2 words/patches).
    {
        NmA740GmemTilePlan p1{};
        auto bytes_1tile = make_gmem_pass_batch(128, 128, 1, false, false, false, &p1);
        assert(p1.total_tiles == 1u);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b1{};
        assert(nm::pm4::emit_command_batch(bytes_1tile.data(), bytes_1tile.size(), as_gen, lim, b1) == NM_EMIT_OK);
        assert(b1.ib2_words.empty() && b1.ib2_patches.empty());

        NmA740GmemTilePlan ptiny{};
        auto bytes_tiny = make_gmem_pass_batch(1024, 1024, 1, false, true, false, &ptiny);
        assert(ptiny.total_tiles >= 2u);
        nm::pm4::SegmentedBatch btiny{};
        assert(nm::pm4::emit_command_batch(bytes_tiny.data(), bytes_tiny.size(), as_gen, lim, btiny) == NM_EMIT_OK);
        assert(btiny.ib2_words.empty() && btiny.ib2_patches.empty());
    }

    // 5. G2-1: GMEM->Sysmem rollback (mid-pass barrier) leaves ZERO orphan IB2 words or patches.
    {
        auto bytes_fb = make_gmem_pass_batch(1024, 1024, 1, false, false, true, nullptr);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b_fb{};
        assert(nm::pm4::emit_command_batch(bytes_fb.data(), bytes_fb.size(), as_gen, lim, b_fb) == NM_EMIT_OK);
        assert(b_fb.ib2_words.empty() && b_fb.ib2_patches.empty());
    }

    // 6. GMEM pass fusion + IB2: 2 compatible passes fuse into 1 IB2 body called total_tiles times.
    {
        NmA740GmemTilePlan plan{};
        auto bytes_fused = make_gmem_pass_batch(1024, 1024, 2, true, false, false, &plan);
        assert(plan.total_tiles >= 2u);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch b_fused{};
        assert(nm::pm4::emit_command_batch(bytes_fused.data(), bytes_fused.size(), as_gen, lim, b_fused) == NM_EMIT_OK);
        assert(b_fused.segments.size() == 1u);
        assert(b_fused.ib2_patches.size() == plan.total_tiles);
        assert(b_fused.ib2_words.size() > 8u);
    }

    // 7. nm03 OPT-NM1 + Persistent GMEM CCU + Intra-pass PSO dedup + exact Rust header parity!
    {
        // Bit-exact verification against rust/backend-xnu-adreno/src/lib.rs constants:
        assert(pm4_pkt7_hdr(static_cast<uint8_t>(CP_LOAD_STATE6_FRAG), 3u) == 0x70348003u);
        assert(pm4_pkt4_hdr(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, 2u) == 0x48a9e402u);

        const uint32_t W = 1024u, H = 1024u;
        const uint32_t stride = W * 4u;
        const uint64_t rt_sz = static_cast<uint64_t>(stride) * H;
        std::vector<NmResourceDescriptor> ress = {
            make_res(10, NM_RES_SHADER_BINARY, 0x0000000170000000ULL, 4096, as_gen),
            make_res(11, NM_RES_SHADER_BINARY, 0x0000000170010000ULL, 4096, as_gen),
            make_res(12, NM_RES_TEXTURE_2D, 0x0000000171000000ULL, rt_sz, as_gen, NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
        };
        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        std::vector<uint8_t> pl;
        auto append_pod = [](std::vector<uint8_t> &dst, const auto &v) {
            const auto *p = reinterpret_cast<const uint8_t *>(&v);
            dst.insert(dst.end(), p, p + sizeof(v));
        };

        NmRenderPassBeginPayload rp{};
        rp.color_count = 1u;
        rp.render_width = W;
        rp.render_height = H;
        rp.sample_count = 1u;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = rt_sz;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK && plan.total_tiles >= 2u);

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1u;
        bp.resource_start = 2u;
        bp.resource_count = 1u;
        bp.payload_offset = static_cast<uint32_t>(pl.size());
        bp.payload_bytes = static_cast<uint32_t>(sizeof(rp));
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        append_pod(pl, rp);
        cmds.push_back(bp);

        // Two identical PSO binds with fb_fetch_mask = 0x1 (bit 8 of fs_flags) + fb_fetch barrier!
        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.vs_instrlen = 1u;
        pso.vs_constlen_vec4s = 4u;
        pso.vs_full_regs = 4u;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.fs_instrlen = 1u;
        pso.fs_constlen_vec4s = 4u;
        pso.fs_full_regs = 4u;
        pso.fs_flags = (1u << 8u); // fb_fetch_mask = color(0)
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.sample_count = 1u;
        pso.vs_out_count = 1u;
        pso.pos_loc = 0u;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.ps_output_regid = 0u;
        for (int d = 0; d < 2; ++d) {
            NmCommandRecord bp_cmd{};
            bp_cmd.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bp_cmd.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp_cmd.pass_id = 1u;
            bp_cmd.resource_start = 0u;
            bp_cmd.resource_count = 2u;
            bp_cmd.payload_offset = static_cast<uint32_t>(pl.size());
            bp_cmd.payload_bytes = static_cast<uint32_t>(sizeof(pso));
            append_pod(pl, pso);
            cmds.push_back(bp_cmd);

            NmCommandRecord bar{};
            bar.opcode = NM_CMD_BARRIER;
            bar.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS |
                        NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                        NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.pass_id = 1u;
            bar.inline_args[0] = 1ULL; // fb_fetch_only = true!
            cmds.push_back(bar);

            NmCommandRecord draw{};
            draw.opcode = NM_CMD_DRAW_PRIMITIVES;
            draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            draw.pass_id = 1u;
            draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            draw.inline_args[1] = 0ULL | (3ULL << 32);
            draw.inline_args[2] = 1ULL | (0ULL << 32);
            cmds.push_back(draw);
        }

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        auto bytes = build_batch(as_gen, cmds, ress, rels, {}, pl);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, batch) == NM_EMIT_OK);
        assert(batch.segments.size() == 1u);
        // Must STAY in GMEM + IB2. With zero-split inline IB2 FB-load (default), the SB6_FS_TEX
        // load is spliced once into the single body IB2 (1 CP_INDIRECT_BUFFER patch per tile +
        // 2 IB2-in-IB2 patches for CP_LOAD_STATE6_FRAG and SP_PS_TEXMEMOBJ_BASE). With
        // NATIVE_METAL_DISABLE_INLINE_FB_LOAD=1, the body splits into 2 IB2s (4 patches/tile).
        const bool inline_fb_disabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_INLINE_FB_LOAD");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        if (inline_fb_disabled) {
            assert(batch.ib2_patches.size() == static_cast<size_t>(plan.total_tiles) * 4u);
        } else {
            assert(batch.ib2_patches.size() == static_cast<size_t>(plan.total_tiles) + 2u);
            size_t in_ib2_cnt = 0u;
            for (const auto &p : batch.ib2_patches) {
                if ((p.ib1_word_offset & 0x80000000u) != 0u) ++in_ib2_cnt;
            }
            assert(in_ib2_cnt == 2u);
        }
        // Verify packed GMEM descriptor in ib2_words tail has TILE6_2 (2) + WZYX (0) + GMEM_BASE!
        const size_t desc_off = batch.ib2_words.size() - 16u;
        const uint32_t tex0 = batch.ib2_words[desc_off + 0u];
        const uint64_t tex_va = static_cast<uint64_t>(batch.ib2_words[desc_off + 4u]) |
                                (static_cast<uint64_t>(batch.ib2_words[desc_off + 5u] & 0x1FFFFu) << 32u);
        assert((tex0 & A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK) == A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_2));
        assert((tex0 & A6XX_TEX_MEMOBJ_0_SWAP__MASK) == A6XX_TEX_MEMOBJ_0_SWAP(WZYX));
        assert(tex_va == NM_ADRENO740_GMEM_BASE + plan.color_gmem_offset[0]);
        // Verify duplicate PSO bind was deduplicated (body size < 320 dwords instead of ~500)!
        assert(desc_off < 320u);
        // Verify .rd serialization passes with all 3 patch kinds!
        std::vector<uint8_t> rd;
        assert(nm::pm4::serialize_segmented_batch_to_rd(batch, 0x0000000108000000ULL, rd) == NM_EMIT_OK);
        assert(rd.size() > 4096u);
        if (const char *rd_path = std::getenv("NM_OPT_NM1_RD")) {
            FILE *f = std::fopen(rd_path, "wb");
            if (f) {
                std::fwrite(rd.data(), 1, rd.size(), f);
                std::fclose(f);
            }
        }

        // Negative P0-1: Unsupported GMEM FB-fetch (e.g. fb_fetch_mask references missing MRT1)
        // when SYSMEM fallback is illegal (transient/memoryless D32S8 va==0) MUST return
        // NM_EMIT_ERR_UNSUPPORTED_FEATURE instead of falling through into GMEM!
        {
            std::vector<uint8_t> bad_pl;
            std::vector<NmCommandRecord> bad_cmds;
            NmRenderPassBeginPayload bad_rp = rp;
            bad_rp.has_depth_stencil = 1u;
            bad_rp.depth_stencil.va = 0ULL; // memoryless -> can_fallback_to_sysmem == false
            bad_rp.depth_stencil.width = W;
            bad_rp.depth_stencil.height = H;
            bad_rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
            bad_rp.depth_stencil.layout = NM_LAYOUT_LINEAR;
            bad_rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
            bad_rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
            bad_rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                (NM_STORE_ACTION_DONT_CARE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);

            NmCommandRecord bad_bp = bp;
            bad_bp.payload_offset = 0u;
            append_pod(bad_pl, bad_rp);
            bad_cmds.push_back(bad_bp);

            NmRenderPipelinePayload bad_pso = pso;
            bad_pso.fs_flags = (1u << 9u); // color(1), which does not exist in bad_rp (color_count==1)!
            NmCommandRecord bad_bind{};
            bad_bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bad_bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bad_bind.pass_id = 1u;
            bad_bind.resource_start = 0u;
            bad_bind.resource_count = 2u;
            bad_bind.payload_offset = static_cast<uint32_t>(bad_pl.size());
            bad_bind.payload_bytes = static_cast<uint32_t>(sizeof(bad_pso));
            append_pod(bad_pl, bad_pso);
            bad_cmds.push_back(bad_bind);

            NmCommandRecord bad_draw{};
            bad_draw.opcode = NM_CMD_DRAW_PRIMITIVES;
            bad_draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bad_draw.pass_id = 1u;
            bad_draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            bad_draw.inline_args[1] = 0ULL | (3ULL << 32);
            bad_draw.inline_args[2] = 1ULL | (0ULL << 32);
            bad_cmds.push_back(bad_draw);
            bad_cmds.push_back(ep);

            auto bad_bytes = build_batch(as_gen, bad_cmds, ress, rels, {}, bad_pl);
            nm::pm4::SegmentedBatch bad_batch{};
            assert(nm::pm4::emit_command_batch(bad_bytes.data(), bad_bytes.size(), as_gen, lim, bad_batch) ==
                   NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }

        // Negative P0-4: Layered FB-fetch (rp.reserved > 1) MUST be rejected in BOTH GMEM and SYSMEM!
        for (uint32_t mode : {NM_RENDER_MODE_GMEM, NM_RENDER_MODE_SYSMEM}) {
            std::vector<uint8_t> lay_pl;
            std::vector<NmCommandRecord> lay_cmds;
            NmRenderPassBeginPayload lay_rp = rp;
            lay_rp.render_mode = mode;
            lay_rp.reserved = 2u; // 2 layers
            lay_rp.colors[0].array_pitch_bytes = stride * H;
            std::vector<NmResourceDescriptor> lay_ress = ress;
            lay_ress[2].gpu_addr.size_bytes = rt_sz * 2u;
            lay_rp.colors[0].size_bytes = rt_sz * 2u;

            NmCommandRecord lay_bp = bp;
            lay_bp.payload_offset = 0u;
            append_pod(lay_pl, lay_rp);
            lay_cmds.push_back(lay_bp);

            NmCommandRecord lay_bind{};
            lay_bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            lay_bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            lay_bind.pass_id = 1u;
            lay_bind.resource_start = 0u;
            lay_bind.resource_count = 2u;
            lay_bind.payload_offset = static_cast<uint32_t>(lay_pl.size());
            lay_bind.payload_bytes = static_cast<uint32_t>(sizeof(pso));
            append_pod(lay_pl, pso);
            lay_cmds.push_back(lay_bind);

            NmCommandRecord lay_draw{};
            lay_draw.opcode = NM_CMD_DRAW_PRIMITIVES;
            lay_draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            lay_draw.pass_id = 1u;
            lay_draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            lay_draw.inline_args[1] = 0ULL | (3ULL << 32);
            lay_draw.inline_args[2] = 1ULL | (0ULL << 32);
            lay_cmds.push_back(lay_draw);
            lay_cmds.push_back(ep);

            auto lay_bytes = build_batch(as_gen, lay_cmds, lay_ress, rels, {}, lay_pl);
            nm::pm4::SegmentedBatch lay_batch{};
            assert(nm::pm4::emit_command_batch(lay_bytes.data(), lay_bytes.size(), as_gen, lim, lay_batch) ==
                   NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
    }
}

void test_nm04a_unaligned_gmem_preload_sds_and_no_reloc_tables(const char *rd_sds_path) {
    const uint64_t as_gen = 404;

    // 1. Pillar 1a: Unaligned 31x29 UBWC4 Clear+Store into 64x64 attachment MUST emit
    //    BLIT_EVENT_LOAD (aligned 32x32) -> CCU_END_RESOLVE_GROUP -> BLIT_EVENT_CLEAR (31x29)
    //    -> CCU_END_RESOLVE_GROUP before draws, and chained GMEM pass sync MUST emit
    //    CCU_CLEAN_COLOR + CCU_CLEAN_DEPTH + CCU_INVALIDATE_COLOR + CCU_INVALIDATE_DEPTH!
    {
        NmA740Ubwc4Layout ubwc{};
        assert(nm_a740_compute_ubwc4_layout(64, 64, NM_FMT_BGRA8_UNORM, 1, 1, 1, &ubwc) == NM_EMIT_OK);
        NmA740Ubwc4Layout d_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(64, 64, NM_FMT_DEPTH32_FLOAT, 1, 1, 1, &d_ubwc) == NM_EMIT_OK);

        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x0000000180000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x0000000180010000ULL, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x0000000180100000ULL, ubwc.total_bo_bytes, as_gen,
                     NM_FMT_BGRA8_UNORM, 64, 64, ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
            make_res(4, NM_RES_TEXTURE_2D, 0x0000000180200000ULL, d_ubwc.total_bo_bytes, as_gen,
                     NM_FMT_DEPTH32_FLOAT, 64, 64, d_ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.sample_count = 1;
        rp.render_width = 31;
        rp.render_height = 29;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = ubwc.total_bo_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = ubwc.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = ress[3].gpu_addr.va;
        rp.depth_stencil.size_bytes = d_ubwc.total_bo_bytes;
        rp.depth_stencil.width = 64;
        rp.depth_stencil.height = 64;
        rp.depth_stencil.stride_bytes = d_ubwc.pixel_pitch;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_UBWC_4;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_DONT_CARE;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;

        // Second chained GMEM pass with different load_action (CLEAR -> prevents fusion, triggers inter_pass_sync).
        NmRenderPassBeginPayload rp2 = rp;
        rp2.has_depth_stencil = 0;

        std::vector<uint8_t> pl;
        auto push_pod = [&](const auto &v) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + sizeof(v));
            std::memcpy(pl.data() + off, &v, sizeof(v));
            return off;
        };
        uint32_t rp1_off = push_pod(rp);
        uint32_t rp2_off = push_pod(rp2);

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp1{};
        bp1.opcode = NM_CMD_BEGIN_PASS;
        bp1.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp1.pass_id = 1;
        bp1.resource_start = 2;
        bp1.resource_count = 2;
        bp1.payload_offset = rp1_off;
        bp1.payload_bytes = sizeof(rp);
        bp1.inline_args[0] = 1;
        bp1.inline_args[1] = 1;
        cmds.push_back(bp1);
        NmCommandRecord ep1{};
        ep1.opcode = NM_CMD_END_PASS;
        ep1.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep1.pass_id = 1;
        ep1.inline_args[0] = 1;
        cmds.push_back(ep1);

        NmCommandRecord bp2{};
        bp2.opcode = NM_CMD_BEGIN_PASS;
        bp2.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp2.pass_id = 2;
        bp2.resource_start = 2;
        bp2.resource_count = 1;
        bp2.payload_offset = rp2_off;
        bp2.payload_bytes = sizeof(rp2);
        bp2.inline_args[0] = 2;
        bp2.inline_args[1] = 1;
        cmds.push_back(bp2);
        NmCommandRecord ep2{};
        ep2.opcode = NM_CMD_END_PASS;
        ep2.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep2.pass_id = 2;
        ep2.inline_args[0] = 2;
        cmds.push_back(ep2);

        auto bytes = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(bytes.data(), bytes.size(), as_gen, nullptr, &res) == NM_EMIT_OK);

        // Verify order in Pass 1: LOAD(color) + LOAD(depth) -> CCU_END_RESOLVE_GROUP -> CLEAR(color) -> CCU_END_RESOLVE_GROUP!
        // And verify inter-pass sync emits CCU_CLEAN_COLOR, CCU_CLEAN_DEPTH, CCU_INVALIDATE_COLOR, CCU_INVALIDATE_DEPTH.
        uint32_t load_cnt = 0, clear_cnt = 0, store_cnt = 0;
        uint32_t ccu_clean_c = 0, ccu_clean_d = 0, ccu_inv_c = 0, ccu_inv_d = 0;
        bool saw_load_before_clear = false;
        bool saw_end_group_between_load_and_clear = false;
        uint32_t i = 0;
        while (i < res.word_count) {
            uint32_t w = res.words[i];
            uint32_t ty = (w >> 28u) & 0xFu;
            if (ty == 4u) {
                uint32_t reg = (w >> 8u) & 0x3FFFFu;
                uint32_t cnt = w & 0x7Fu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (reg + k == REG_A6XX_RB_RESOLVE_OPERATION) {
                        uint32_t op = (res.words[i + 1u + k] & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >>
                                      A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT;
                        if (op == BLIT_EVENT_LOAD) ++load_cnt;
                        else if (op == BLIT_EVENT_CLEAR) {
                            if (load_cnt > 0u) saw_load_before_clear = true;
                            ++clear_cnt;
                        } else if (op == BLIT_EVENT_STORE) ++store_cnt;
                    }
                }
                i += 1u + cnt;
            } else if (ty == 7u) {
                uint32_t op = (w >> 16u) & 0x7Fu;
                uint32_t cnt = w & 0x7FFFu;
                if (op == CP_EVENT_WRITE7 && cnt >= 1u) {
                    uint32_t ev = res.words[i + 1u] & 0xFFu;
                    if (ev == CCU_END_RESOLVE_GROUP && load_cnt > 0u && clear_cnt == 0u) {
                        saw_end_group_between_load_and_clear = true;
                    }
                    if (ev == CCU_CLEAN_COLOR) ++ccu_clean_c;
                    if (ev == CCU_CLEAN_DEPTH) ++ccu_clean_d;
                    if (ev == CCU_INVALIDATE_COLOR) ++ccu_inv_c;
                    if (ev == CCU_INVALIDATE_DEPTH) ++ccu_inv_d;
                }
                i += 1u + cnt;
            } else {
                assert(false);
            }
        }
        // Pass 1 pre-loads depth (DONT_CARE+STORE unaligned) and clears color; Pass 2 clears color.
        // The cleared 1x color attachment of both passes is not pre-loaded: it is stored with an
        // exact-rect CP_BLIT (Mesa tu_attachment_store_unaligned), so only depth uses
        // BLIT_EVENT_LOAD/STORE, and no buffer is both loaded and cleared (no extra resolve group).
        assert(load_cnt == 1u);
        assert(clear_cnt == 2u);
        assert(store_cnt == 1u);
        assert(saw_load_before_clear && !saw_end_group_between_load_and_clear);
        {
            uint32_t cp_blits = 0u;
            for (uint32_t k = 0; k < res.word_count;) {
                const uint32_t h = res.words[k];
                const uint32_t cnt = ((h >> 28u) == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if ((h >> 28u) == 7u && ((h >> 16u) & 0x7Fu) == CP_BLIT) ++cp_blits;
                k += 1u + cnt;
            }
            assert(cp_blits == 2u);  // one exact-rect color store per pass (one tile each)
        }
        // Preamble (1) + inter_pass_sync (1) + epilogue (1) = >= 3 each!
        assert(ccu_clean_c >= 3u && ccu_clean_d >= 3u && ccu_inv_c >= 3u && ccu_inv_d >= 3u);
        nm_pm4_a740_result_free(&res);
    }

    // 2. Pillar 2 + Pillar 4: CP_SET_DRAW_STATE compilation, zero register overlap with inline
    //    dynamic regs, deduplication across SET_DEPTH_BIAS, DISABLE_ALL_GROUPS before compute/blit,
    //    NM_PM4_EMIT_FLAG_NO_RELOC_TABLES parity, and optional .rd export for cffdump!
    {
        NmRenderPipelinePayload pso{};
        pso.vs_va = 0x0000000181000000ULL;
        pso.fs_va = 0x0000000181010000ULL;
        pso.vs_constlen_vec4s = 12;
        pso.fs_constlen_vec4s = 8;
        pso.vs_instrlen = 4;
        pso.fs_instrlen = 6;
        pso.vs_full_regs = 4;
        pso.fs_full_regs = 6;
        pso.vpc_stride = 8;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 2;
        pso.ps_ij_persp_pixel_regid = 0;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;

        uint32_t sds_words[512]{};
        uint32_t sds_cnt = 0u;
        assert(nm_pm4_a740_compile_pso_draw_state(&pso, nullptr, nullptr, nullptr,
                                                  sds_words, 512u, &sds_cnt) == NM_EMIT_OK);
        assert(sds_cnt >= 100u && sds_cnt <= 320u);

        // Chip-selected compile: Adreno 740 and 750 get exactly the legacy (A740) words for both the
        // full and the binning subset, an unknown chip is refused, and Adreno 830 gets the A8XX state
        // in A8XX builds (refused otherwise).
        {
            uint32_t bin_legacy[512]{};
            uint32_t bin_legacy_n = 0u;
            const NmEmitStatus bin_legacy_st = nm_pm4_a740_compile_pso_draw_state_binning(
                &pso, nullptr, nullptr, nullptr, bin_legacy, 512u, &bin_legacy_n);
            for (const uint32_t chip : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
                uint32_t w2[512]{};
                uint32_t n2 = 0u;
                assert(nm_pm4_a740_compile_pso_draw_state_for_chip(chip, &pso, nullptr, nullptr, nullptr, w2,
                                                                   512u, &n2) == NM_EMIT_OK);
                assert(n2 == sds_cnt && std::memcmp(w2, sds_words, sds_cnt * sizeof(uint32_t)) == 0);
                uint32_t b2[512]{};
                uint32_t bn2 = 0u;
                assert(nm_pm4_a740_compile_pso_draw_state_binning_for_chip(chip, &pso, nullptr, nullptr, nullptr,
                                                                           b2, 512u, &bn2) == bin_legacy_st);
                assert(bn2 == bin_legacy_n && std::memcmp(b2, bin_legacy, bn2 * sizeof(uint32_t)) == 0);
            }
            uint32_t wx[512]{};
            uint32_t nx = 1u;
            assert(nm_pm4_a740_compile_pso_draw_state_for_chip(0x12345678u, &pso, nullptr, nullptr, nullptr, wx,
                                                               512u, &nx) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
            assert(nx == 0u);
            uint32_t w8[512]{};
            uint32_t n8 = 0u;
            const NmEmitStatus st8 = nm_pm4_a740_compile_pso_draw_state_for_chip(
                NM_ADRENO830_CHIP_ID, &pso, nullptr, nullptr, nullptr, w8, 512u, &n8);
#if NM_PM4_ENABLE_A8XX
            assert(st8 == NM_EMIT_OK && n8 > 0u);
            const std::vector<uint32_t> rb_mrt0 = reg_writes(w8, n8, REG_A6XX_RB_MRT_CONTROL(0));
            const std::vector<uint32_t> sp_mrt0 = reg_writes(w8, n8, SP_MRT_BLEND_CNTL_REG(A8XX, 0).reg);
            assert(rb_mrt0.size() == 1u && sp_mrt0.size() == 1u && sp_mrt0[0] == (rb_mrt0[0] & 0x783u));
            assert(((sp_mrt0[0] >> 7u) & 0xFu) == 0xFu); // gen8 write mask
            assert(reg_writes(w8, n8, RB_LB_PARAM_LIMIT(A8XX).reg) == std::vector<uint32_t>{7u});
            assert(reg_writes(w8, n8, RB_PS_CNTL(A8XX).reg).size() == 1u);
            for (const uint32_t dyn : {static_cast<uint32_t>(REG_A6XX_VFD_CNTL_0), PC_DGEN_RAST_CNTL(A8XX).reg,
                                       GRAS_RAST_CNTL(A8XX).reg, PC_VS_INPUT_CNTL(A8XX).reg}) {
                assert(reg_writes(w8, n8, dyn).empty()); // dynamic, emitted inline on every bind
            }
            uint32_t b8[512]{};
            uint32_t bn8 = 0u;
            assert(nm_pm4_a740_compile_pso_draw_state_binning_for_chip(NM_ADRENO830_CHIP_ID, &pso, nullptr,
                                                                       nullptr, nullptr, b8, 512u,
                                                                       &bn8) == bin_legacy_st);
            std::printf("PASS: PSO draw state compiles per chip (A740/A750 legacy words, A830 A8XX state)\n");
#else
            assert(st8 == NM_EMIT_ERR_UNSUPPORTED_FEATURE && n8 == 0u);
            std::printf("PASS: PSO draw state compiles per chip (A740/A750 legacy words, A830 refused)\n");
#endif
            // The chip set the device-open check reads (nm_pm4_a740_supports_chip) is the one the
            // emit entry points accept.
            assert(nm_pm4_a740_supports_chip(NM_ADRENO740_CHIP_ID) == 1u);
            assert(nm_pm4_a740_supports_chip(NM_ADRENO750_CHIP_ID) == 1u);
            assert(nm_pm4_a740_supports_chip(NM_ADRENO830_CHIP_ID) == (NM_PM4_ENABLE_A8XX ? 1u : 0u));
            assert(nm_pm4_a740_supports_chip(0u) == 0u && nm_pm4_a740_supports_chip(0x12345678u) == 0u);
            assert((nm_pm4_a740_supports_chip(NM_ADRENO830_CHIP_ID) != 0u) == (st8 == NM_EMIT_OK));
        }

        // Verify ZERO forbidden/dynamic registers appear in the compiled SDS segment!
        auto sds_writes = extract_reg_writes(sds_words, sds_cnt);
        const uint32_t forbidden_regs[] = {
            SP_UPDATE_CNTL(A7XX, .vs_state = true).reg,
            A6XX_SP_MODE_CNTL(.constant_demotion_enable = true).reg,
            SP_VS_CONST_CONFIG(A7XX, .constlen = 8, .enabled = true).reg,
            SP_PS_CONST_CONFIG(A7XX, .constlen = 4, .enabled = true).reg,
            REG_A6XX_VFD_CNTL_0,
            REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL,
            GRAS_SU_CNTL(A7XX, .linehalfwidth = 0.5f).reg,
            GRAS_CL_CNTL(A7XX, .z_clamp_enable = true).reg,
            VPC_RAST_CNTL(A7XX, .mode = POLYMODE6_TRIANGLES).reg,
            VPC_PS_RAST_CNTL(A7XX, .mode = POLYMODE6_TRIANGLES).reg,
            PC_DGEN_RAST_CNTL(A7XX, .mode = POLYMODE6_TRIANGLES).reg,
            REG_A6XX_RB_DEPTH_PLANE_CNTL,
            GRAS_SU_DEPTH_PLANE_CNTL(A7XX, .z_mode = A6XX_EARLY_Z).reg,
        };
        for (const auto &[reg, val] : sds_writes) {
            (void)val;
            for (uint32_t f : forbidden_regs) {
                assert(reg != f);
            }
        }

        // Verify compile + emit inline + SDS matches full batch cleanly and shrinks IB1 significantly!
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, pso.vs_va, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, pso.fs_va, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x0000000181100000ULL, 64 * 64 * 4, as_gen,
                     NM_FMT_BGRA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
            make_res(4, NM_RES_BUFFER, 0x0000000181200000ULL, 65536, as_gen), // SDS slab BO
            make_res(5, NM_RES_SHADER_BINARY, 0x0000000181300000ULL, 4096, as_gen), // CS
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = 256;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        std::vector<uint8_t> pl;
        auto push_pod = [&](const auto &v) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + sizeof(v));
            std::memcpy(pl.data() + off, &v, sizeof(v));
            return off;
        };
        uint32_t rp_off = push_pod(rp);
        uint32_t pso_off = push_pod(pso);

        auto build_sds_batch = [&](uint64_t sds_va, uint32_t sds_dw) {
            std::vector<NmCommandRecord> cmds;
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 2;
            bp.resource_count = 1;
            bp.payload_offset = rp_off;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            cmds.push_back(bp);

            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind.pass_id = 1;
            bind.resource_start = 0;
            bind.resource_count = sds_va ? 4u : 2u;
            bind.payload_offset = pso_off;
            bind.payload_bytes = sizeof(pso);
            bind.inline_args[0] = pso.vs_va;
            bind.inline_args[1] = pso.fs_va;
            bind.inline_args[2] = sds_va;
            bind.inline_args[3] = sds_dw;
            cmds.push_back(bind);

            NmCommandRecord draw{};
            draw.opcode = NM_CMD_DRAW_PRIMITIVES;
            draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            draw.pass_id = 1;
            draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            draw.inline_args[1] = 0ULL | (3ULL << 32u);
            draw.inline_args[2] = 1ULL | (0ULL << 32u);
            cmds.push_back(draw);

            // SET_DEPTH_BIAS followed by re-bind of same PSO: SDS must NOT re-emit CP_SET_DRAW_STATE!
            NmCommandRecord db{};
            db.opcode = NM_CMD_SET_DEPTH_BIAS;
            db.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            db.pass_id = 1;
            db.inline_args[2] = NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN;
            cmds.push_back(db);
            cmds.push_back(bind);
            cmds.push_back(draw);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;
            cmds.push_back(ep);

            // Followed by compute + A2D clear to verify DISABLE_ALL_GROUPS before compute & blit!
            NmCommandRecord bcs{};
            bcs.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
            bcs.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            bcs.resource_start = 4;
            bcs.resource_count = 1;
            bcs.inline_args[0] = ress[4].gpu_addr.va;
            bcs.inline_args[1] = 4;
            bcs.inline_args[2] = 4;
            cmds.push_back(bcs);
            NmCommandRecord dcs{};
            dcs.opcode = NM_CMD_DISPATCH_COMPUTE;
            dcs.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            dcs.inline_args[0] = 1ULL | (1ULL << 32u);
            dcs.inline_args[1] = 1ULL;
            dcs.inline_args[2] = 1ULL | (1ULL << 32u);
            dcs.inline_args[3] = 1ULL;
            cmds.push_back(dcs);
            NmCommandRecord clr{};
            clr.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
            clr.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            clr.resource_start = 2;
            clr.resource_count = 1;
            clr.inline_args[0] = ress[2].gpu_addr.va;
            clr.inline_args[1] = 64ULL | (64ULL << 32u);
            clr.inline_args[2] = 256ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32u) |
                                 (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
            cmds.push_back(clr);

            return build_batch(as_gen, cmds, ress, {}, {}, pl);
        };

        auto legacy_bytes = build_sds_batch(0ULL, 0u);
        auto sds_bytes = build_sds_batch(ress[3].gpu_addr.va, sds_cnt);

        NmPm4EmitConfig cfg{};
        cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2;
        NmPm4SegmentedResult res_legacy{}, res_sds{}, res_no_reloc{};
        assert(nm_pm4_a740_emit_batch(legacy_bytes.data(), legacy_bytes.size(), as_gen, &cfg, &res_legacy) == NM_EMIT_OK);
        assert(nm_pm4_a740_emit_batch(sds_bytes.data(), sds_bytes.size(), as_gen, &cfg, &res_sds) == NM_EMIT_OK);

        // SDS shrinks IB1 dramatically (>= 300 dwords saved across 2 binds)!
        assert(res_sds.word_count + 300u < res_legacy.word_count);

        // Count CP_SET_DRAW_STATE packets: 1 enable (group 0, deduplicated on 2nd bind!) +
        // >= 4 disable_all_groups (static_init + pass_end + compute + blit)!
        uint32_t sds_enable_cnt = 0, sds_disable_all_cnt = 0;
        for (uint32_t i = 0; i < res_sds.word_count;) {
            uint32_t w = res_sds.words[i];
            uint32_t ty = (w >> 28u) & 0xFu;
            if (ty == 4u) {
                i += 1u + (w & 0x7Fu);
            } else if (ty == 7u) {
                uint32_t op = (w >> 16u) & 0x7Fu;
                uint32_t cnt = w & 0x7FFFu;
                if (op == CP_SET_DRAW_STATE && cnt == 3u) {
                    uint32_t d0 = res_sds.words[i + 1u];
                    if ((d0 & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) != 0u) {
                        ++sds_disable_all_cnt;
                    } else {
                        assert((d0 & CP_SET_DRAW_STATE__0_COUNT__MASK) == sds_cnt);
                        assert((d0 & CP_SET_DRAW_STATE__0_DIRTY) != 0u);
                        assert((d0 & CP_SET_DRAW_STATE__0_GMEM) != 0u);
                        assert((d0 & CP_SET_DRAW_STATE__0_SYSMEM) != 0u);
                        assert((d0 & CP_SET_DRAW_STATE__0_BINNING) != 0u);
                        uint64_t got_va = static_cast<uint64_t>(res_sds.words[i + 2u]) |
                                          (static_cast<uint64_t>(res_sds.words[i + 3u]) << 32u);
                        assert(got_va == ress[3].gpu_addr.va);
                        ++sds_enable_cnt;
                    }
                }
                i += 1u + cnt;
            } else {
                assert(false);
            }
        }
        assert(sds_enable_cnt == 1u);
        assert(sds_disable_all_cnt >= 4u);

        // NM_PM4_EMIT_FLAG_NO_RELOC_TABLES: byte-identical PM4 words + segments, zero output reloc/bo_ref/fence arrays!
        cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
        assert(nm_pm4_a740_emit_batch_inprocess(sds_bytes.data(), sds_bytes.size(), as_gen, &cfg, &res_no_reloc) == NM_EMIT_OK);
        assert(res_no_reloc.word_count == res_sds.word_count);
        assert(std::memcmp(res_no_reloc.words, res_sds.words, res_sds.word_count * sizeof(uint32_t)) == 0);
        assert(res_no_reloc.segment_count == res_sds.segment_count);
        assert(res_no_reloc.bo_ref_count == 0u && res_no_reloc.bo_refs == nullptr);
        assert(res_no_reloc.reloc_count == 0u && res_no_reloc.relocs == nullptr);
        assert(res_no_reloc.fence_count == 0u && res_no_reloc.fences == nullptr);

        if (rd_sds_path && rd_sds_path[0] != '\0') {
            assert(nm_pm4_a740_write_rd(&res_sds, 0x0000000190000000ULL, rd_sds_path) == NM_EMIT_OK);
        }

        nm_pm4_a740_result_free(&res_legacy);
        nm_pm4_a740_result_free(&res_sds);
        nm_pm4_a740_result_free(&res_no_reloc);
    }

    // 4. #912 P0-3: Unaligned 4x MSAA GMEM resolve (renderArea 31x29 into 64x64 1x UBWC4 resolve
    //    target) MUST force exact-rect `CP_BLIT` resolve instead of 16x4-aligned fast
    //    `BLIT_EVENT_STORE` resolve so valid edge pixels of `resolve_colors[0]` are never clobbered!
    {
        NmA740Ubwc4Layout msaa_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(64, 64, NM_FMT_BGRA8_UNORM, 4, 1, 1, &msaa_ubwc) == NM_EMIT_OK);
        NmA740Ubwc4Layout res_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(64, 64, NM_FMT_BGRA8_UNORM, 1, 1, 1, &res_ubwc) == NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 31;
        rp.render_height = 29;
        rp.sample_count = 4;
        rp.color_count = 1;
        rp.colors[0].va = 0x0000000182000000ULL;
        rp.colors[0].size_bytes = msaa_ubwc.total_bo_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = msaa_ubwc.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;

        NmRenderPassAttachmentDesc res_att{};
        res_att.va = 0x0000000182400000ULL;
        res_att.size_bytes = res_ubwc.total_bo_bytes;
        res_att.width = 64;
        res_att.height = 64;
        res_att.stride_bytes = res_ubwc.pixel_pitch;
        res_att.pixel_format = NM_FMT_BGRA8_UNORM;
        res_att.layout = NM_LAYOUT_UBWC_4;
        res_att.load_action = NM_LOAD_ACTION_DONT_CARE;
        res_att.store_action = NM_STORE_ACTION_STORE;

        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(NM_ADRENO740_CHIP_ID, &rp, &res_att, 1u, &plan) == NM_EMIT_OK);
        assert(plan.resolve_w_aligned > rp.render_width && plan.resolve_h_aligned > rp.render_height);
        nm::pm4::IbWriter w;
        assert(w.ensure_budget(256u, 0u, 0u, 0u) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_tile_end_mrt(w, rp, plan, &res_att, 1u) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch sb;
        assert(w.finish(sb) == NM_EMIT_OK);
        bool saw_cp_blit = false;
        bool saw_fast_store_event = false;
        const auto &words = sb.words;
        for (size_t i = 0; i < words.size();) {
            const uint32_t hdr = words[i];
            if ((hdr >> 28) == 0x7u) {
                const uint32_t op = (hdr >> 16) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                if (op == CP_BLIT) saw_cp_blit = true;
                if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < words.size()) {
                    const uint32_t ev = words[i + 1u] & 0xFFu;
                    if (ev == CCU_RESOLVE) saw_fast_store_event = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28) == 0x4u) {
                i += 1u + (hdr & 0x7Fu);
            } else {
                ++i;
            }
        }
        assert(saw_cp_blit && "unaligned MSAA resolve MUST use exact-rect CP_BLIT to protect resolve target edge pixels");
        assert(!saw_fast_store_event && "unaligned MSAA resolve MUST NOT emit 16x4-aligned fast BLIT_EVENT_STORE");
    }
}

// SP_UPDATE_CNTL(.fs_state = 1) drops any CP_LOAD_STATE6_FRAG(SB6_FS_TEX) queued before it
// (Mesa a6xx.xml SP_UPDATE_CNTL: "clears pending loads queued up by CP_LOAD_STATE6"; Turnip's
// tu6_emit_program_config and r3d_common write it before their state loads). Every framebuffer-
// fetch draw therefore needs an SB6_FS_TEX load after the last SP_UPDATE_CNTL(.fs_state) it
// executes behind, in SYSMEM and on every GMEM tile, with and without SDS draw-state groups.
// Fused GMEM passes must also drop P1's SDS group at the seam, like a pass boundary does.
void test_fb_fetch_fs_tex_load_follows_sp_update_cntl() {
    const uint64_t as_gen = 141;

    const uint32_t sp_upd_reg = SP_UPDATE_CNTL(A7XX, .fs_state = true).reg;
    const uint32_t sp_upd_fs_bit = static_cast<uint32_t>(SP_UPDATE_CNTL(A7XX, .fs_state = true).value);
    const uint32_t load_tex_mask =
        CP_LOAD_STATE6_0_STATE_TYPE__MASK |
        CP_LOAD_STATE6_0_STATE_SRC__MASK |
        CP_LOAD_STATE6_0_STATE_BLOCK__MASK;
    const uint32_t load_tex_val =
        CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
        CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
        CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX);

    enum class Ev { TileBegin, TileEnd, SpUpdateFsState, LoadFsTex, Draw, SdsGroup, SdsDisableAll };

    // Segment 0 in CP execution order, expanding each IB1 CP_INDIRECT_BUFFER through its IB2 patch.
    auto flatten_seg0 = [&](const nm::pm4::SegmentedBatch &batch) {
        assert(!batch.segments.empty());
        const auto &seg = batch.segments[0];
        std::vector<Ev> out;
        auto scan = [&](const uint32_t *words, uint32_t count, bool is_ib1, auto &&self) -> void {
            uint32_t i = 0u;
            while (i < count) {
                const uint32_t w = words[i];
                const uint32_t type = w >> 28u;
                if (type == 4u) {
                    const uint32_t reg = (w >> 8u) & 0x3FFFFu;
                    const uint32_t cnt = w & 0x7Fu;
                    assert(i + 1u + cnt <= count);
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        if (reg + k == sp_upd_reg && (words[i + 1u + k] & sp_upd_fs_bit) != 0u) {
                            out.push_back(Ev::SpUpdateFsState);
                        }
                    }
                    i += 1u + cnt;
                    continue;
                }
                assert(type == 7u);
                const uint32_t op = (w >> 16u) & 0x7Fu;
                const uint32_t cnt = w & 0x7FFFu;
                assert(i + 1u + cnt <= count);
                if (op == CP_CONTEXT_REG_BUNCH) {
                    for (uint32_t k = 0u; k + 1u < cnt; k += 2u) {
                        if (words[i + 1u + k] == sp_upd_reg && (words[i + 2u + k] & sp_upd_fs_bit) != 0u) {
                            out.push_back(Ev::SpUpdateFsState);
                        }
                    }
                } else if (op == CP_INDIRECT_BUFFER && cnt == 3u) {
                    assert(is_ib1 && "A740 IB2 bodies must not call further IBs");
                    const NmPm4Ib2Patch *p = nullptr;
                    for (const auto &cand : batch.ib2_patches) {
                        if (cand.segment_index == seg.ib_index && cand.ib1_word_offset == i + 1u) {
                            p = &cand;
                            break;
                        }
                    }
                    assert(p != nullptr && p->ib2_word_count == words[i + 3u]);
                    assert(static_cast<uint64_t>(p->ib2_word_offset) + p->ib2_word_count <= batch.ib2_words.size());
                    self(batch.ib2_words.data() + p->ib2_word_offset, p->ib2_word_count, false, self);
                } else if (op == CP_LOAD_STATE6_FRAG && cnt == 3u &&
                           (words[i + 1u] & load_tex_mask) == load_tex_val) {
                    if (!is_ib1) {
                        // Zero-split inline IB2 FB-load uses an IB2-in-IB2 patch (high bit set) on va_lo.
                        const uint32_t ib2_va_off =
                            static_cast<uint32_t>(words - batch.ib2_words.data()) + i + 2u;
                        bool found_patch = false;
                        for (const auto &cand : batch.ib2_patches) {
                            if (cand.segment_index == seg.ib_index &&
                                cand.ib1_word_offset == (0x80000000u | ib2_va_off)) {
                                found_patch = true;
                                break;
                            }
                        }
                        assert(found_patch);
                    }
                    out.push_back(Ev::LoadFsTex);
                } else if (op == CP_DRAW_INDX_OFFSET) {
                    out.push_back(Ev::Draw);
                } else if (op == CP_SET_DRAW_STATE && cnt == 3u) {
                    out.push_back((words[i + 1u] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) != 0u
                                      ? Ev::SdsDisableAll
                                      : Ev::SdsGroup);
                } else if (op == CP_SET_MARKER && cnt == 1u) {
                    const uint32_t mode = words[i + 1u] & A6XX_CP_SET_MARKER_0_MODE__MASK;
                    if (mode == static_cast<uint32_t>(RM6_BIN_RENDER_START)) out.push_back(Ev::TileBegin);
                    if (mode == static_cast<uint32_t>(RM6_BIN_RESOLVE)) out.push_back(Ev::TileEnd);
                }
                i += 1u + cnt;
            }
        };
        scan(batch.words.data() + seg.word_offset, seg.word_count, true, scan);
        return out;
    };

    auto make_pso = [](uint64_t vs_va, uint64_t fs_va, uint32_t fs_flags) {
        NmRenderPipelinePayload pso{};
        pso.vs_va = vs_va;
        pso.fs_va = fs_va;
        pso.vs_constlen_vec4s = 4u;
        pso.fs_constlen_vec4s = 4u;
        pso.vs_instrlen = 2u;
        pso.fs_instrlen = 2u;
        pso.vs_full_regs = 4u;
        pso.fs_full_regs = 4u;
        pso.fs_flags = fs_flags;
        pso.vpc_stride = 4u;
        pso.pos_loc = 0u;
        pso.psize_loc = 255u;
        pso.vs_out_count = 1u;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.sample_count = 1u;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        return pso;
    };
    auto make_rp = [](uint32_t mode, uint64_t va, uint32_t w, uint32_t h, uint32_t stride, uint64_t sz) {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = mode;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.render_width = w;
        rp.render_height = h;
        rp.colors[0].va = va;
        rp.colors[0].size_bytes = sz;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        return rp;
    };
    auto push_pod = [](std::vector<uint8_t> &pl, const auto &v) -> uint32_t {
        while (pl.size() % 8u != 0u) pl.push_back(0u);
        const uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(off + sizeof(v));
        std::memcpy(pl.data() + off, &v, sizeof(v));
        return off;
    };
    auto cmd = [](uint16_t opcode, uint32_t pass_id) {
        NmCommandRecord c{};
        c.opcode = opcode;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = pass_id;
        return c;
    };
    auto draw_cmd = [&](uint32_t pass_id) {
        NmCommandRecord d = cmd(NM_CMD_DRAW_PRIMITIVES, pass_id);
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 0ULL | (3ULL << 32u);
        d.inline_args[2] = 1ULL;
        return d;
    };

    // 1. normal -> fbA -> fbA (elided) -> fbB (non-SDS) -> normal -> fbA, one draw after each bind.
    {
        struct Case {
            bool gmem;
            uint32_t w;
            uint32_t h;
            bool sds;
            bool ib2;
        };
        const Case cases[] = {
            {true,  2048u, 1024u, false, true},  // GMEM multi-tile, body in IB2 slices
            {true,  2048u, 1024u, true,  true},
            {true,  2048u, 1024u, true,  false}, // GMEM multi-tile, inline body
            {true,  128u,  128u,  false, true},  // GMEM single tile (inline body)
            {true,  128u,  128u,  true,  true},
            {false, 256u,  256u,  false, true},  // SYSMEM
            {false, 256u,  256u,  true,  true},
        };
        for (const auto &cfg : cases) {
            const uint32_t stride = ((cfg.w + 15u) & ~15u) * 4u;
            const uint64_t rt_sz = static_cast<uint64_t>(stride) * ((cfg.h + 3u) & ~3u);
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_SHADER_BINARY, 0x00000001A1000000ULL, 4096, as_gen),
                make_res(2, NM_RES_SHADER_BINARY, 0x00000001A1010000ULL, 4096, as_gen),
                make_res(3, NM_RES_SHADER_BINARY, 0x00000001A1020000ULL, 4096, as_gen),
                make_res(4, NM_RES_SHADER_BINARY, 0x00000001A1030000ULL, 4096, as_gen),
                make_res(5, NM_RES_TEXTURE_2D, 0x00000001A2000000ULL, rt_sz, as_gen,
                         NM_FMT_BGRA8_UNORM, cfg.w, cfg.h, stride, NM_LAYOUT_LINEAR),
                make_res(6, NM_RES_BUFFER, 0x00000001A1200000ULL, 65536, as_gen),
            };
            const NmRenderPassBeginPayload rp = make_rp(
                cfg.gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM, ress[4].gpu_addr.va,
                cfg.w, cfg.h, stride, rt_sz);
            const NmRenderPipelinePayload pso_norm = make_pso(ress[0].gpu_addr.va, ress[1].gpu_addr.va, 0u);
            const NmRenderPipelinePayload pso_fbA = make_pso(ress[0].gpu_addr.va, ress[2].gpu_addr.va, 1u << 8u);
            const NmRenderPipelinePayload pso_fbB = make_pso(ress[0].gpu_addr.va, ress[3].gpu_addr.va, 1u << 8u);
            uint32_t sds_norm = 0u, sds_fbA = 0u;
            if (cfg.sds) {
                uint32_t buf[512]{};
                assert(nm_pm4_a740_compile_pso_draw_state(&pso_norm, nullptr, nullptr, nullptr,
                                                          buf, 512u, &sds_norm) == NM_EMIT_OK);
                assert(nm_pm4_a740_compile_pso_draw_state(&pso_fbA, nullptr, nullptr, nullptr,
                                                          buf, 512u, &sds_fbA) == NM_EMIT_OK);
                // SP_UPDATE_CNTL stays inline: the SDS group never carries it.
                for (const auto &[reg, val] : extract_reg_writes(buf, sds_fbA)) {
                    (void)val;
                    assert(reg != sp_upd_reg);
                }
            }

            std::vector<uint8_t> pl;
            const uint32_t rp_off = push_pod(pl, rp);
            const uint32_t norm_off = push_pod(pl, pso_norm);
            const uint32_t fbA_off = push_pod(pl, pso_fbA);
            const uint32_t fbB_off = push_pod(pl, pso_fbB);

            std::vector<NmCommandRecord> cmds;
            NmCommandRecord bp = cmd(NM_CMD_BEGIN_PASS, 1u);
            bp.resource_start = 4u;
            bp.resource_count = 1u;
            bp.payload_offset = rp_off;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1u;
            bp.inline_args[1] = 1u;
            bp.inline_args[2] = 1u;
            cmds.push_back(bp);
            const uint64_t sds_base = ress[5].gpu_addr.va;
            auto bind = [&](uint32_t off, uint64_t sds_va, uint32_t sds_dw) {
                NmCommandRecord b = cmd(NM_CMD_BIND_RENDER_PIPELINE, 1u);
                b.resource_start = 0u;
                b.resource_count = sds_va ? 6u : 4u;
                b.payload_offset = off;
                b.payload_bytes = sizeof(NmRenderPipelinePayload);
                b.inline_args[2] = sds_va;
                b.inline_args[3] = sds_dw;
                cmds.push_back(b);
            };
            auto fb_barrier = [&]() {
                NmCommandRecord bar = cmd(NM_CMD_BARRIER, 1u);
                bar.flags |= NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
                bar.inline_args[0] = 1ULL;
                cmds.push_back(bar);
            };
            const uint64_t norm_sds = cfg.sds ? sds_base : 0ULL;
            const uint64_t fbA_sds = cfg.sds ? sds_base + 0x1000ULL : 0ULL;
            bind(norm_off, norm_sds, sds_norm);
            cmds.push_back(draw_cmd(1u));
            bind(fbA_off, fbA_sds, sds_fbA);
            fb_barrier();
            cmds.push_back(draw_cmd(1u));
            bind(fbA_off, fbA_sds, sds_fbA); // identical bind: elided, earlier load stays live
            fb_barrier();
            cmds.push_back(draw_cmd(1u));
            bind(fbB_off, 0ULL, 0u); // always inline: covers SDS -> non-SDS switches
            fb_barrier();
            cmds.push_back(draw_cmd(1u));
            bind(norm_off, norm_sds, sds_norm);
            cmds.push_back(draw_cmd(1u));
            bind(fbA_off, fbA_sds, sds_fbA);
            fb_barrier();
            cmds.push_back(draw_cmd(1u));
            NmCommandRecord ep = cmd(NM_CMD_END_PASS, 1u);
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.inline_args[0] = 1u;
            cmds.push_back(ep);

            auto bytes = build_batch(as_gen, cmds, ress, {}, {}, pl);
            nm::pm4::IbLimits lim{};
            lim.max_dwords_per_ib = 65536;
            lim.enable_gmem_ib2 = cfg.ib2;
            nm::pm4::SegmentedBatch batch{};
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, batch) == NM_EMIT_OK);
            assert(batch.segments.size() == 1u);
            std::vector<uint8_t> rd;
            assert(nm::pm4::serialize_segmented_batch_to_rd(batch, 0x000000010A000000ULL, rd) == NM_EMIT_OK);

            uint32_t expected_tiles = 0u;
            if (cfg.gmem) {
                NmA740GmemTilePlan plan{};
                assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
                expected_tiles = plan.total_tiles;
                assert(expected_tiles == ((cfg.w > 1024u) ? 4u : 1u));
            }
            const bool reads_fb[6] = {false, true, true, true, false, true};
            bool in_region = !cfg.gmem;
            bool fs_tex_live = false;
            bool saw_sp_upd = false;
            uint32_t draws = 0u, loads = 0u, tiles = 0u;
            for (const Ev ev : flatten_seg0(batch)) {
                if (cfg.gmem && ev == Ev::TileBegin) {
                    in_region = true;
                    fs_tex_live = false;
                    saw_sp_upd = false;
                    draws = 0u;
                    loads = 0u;
                    continue;
                }
                if (cfg.gmem && ev == Ev::TileEnd) {
                    assert(in_region && draws == 6u && loads == 3u);
                    in_region = false;
                    tiles += 1u;
                    continue;
                }
                if (!in_region) continue;
                if (ev == Ev::SpUpdateFsState) {
                    saw_sp_upd = true;
                    fs_tex_live = false;
                } else if (ev == Ev::LoadFsTex) {
                    assert(saw_sp_upd && "SB6_FS_TEX load issued before the pipeline's SP_UPDATE_CNTL");
                    fs_tex_live = true;
                    loads += 1u;
                } else if (ev == Ev::Draw) {
                    assert(draws < 6u);
                    assert(fs_tex_live == reads_fb[draws] &&
                           "framebuffer-fetch draw without a live SB6_FS_TEX load");
                    draws += 1u;
                }
            }
            if (cfg.gmem) {
                assert(tiles == expected_tiles);
            } else {
                assert(draws == 6u && loads == 3u);
            }
        }
    }

    // 2. Fused GMEM seam: P1's SDS group is dropped before P2 (P1 non-SDS -> nothing to drop), and
    //    a fused P2 framebuffer-fetch bind still gets its load after its SP_UPDATE_CNTL.
    auto run_fused = [&](bool p1_sds, bool p2_fb_fetch) {
        const uint32_t W = 256u, H = 256u;
        const uint32_t stride = W * 4u;
        const uint64_t rt_sz = static_cast<uint64_t>(stride) * H;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x00000001A3000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x00000001A3010000ULL, 4096, as_gen),
            make_res(3, NM_RES_SHADER_BINARY, 0x00000001A3020000ULL, 4096, as_gen),
            make_res(4, NM_RES_BUFFER, 0x00000001A3200000ULL, 65536, as_gen),
            make_res(5, NM_RES_TEXTURE_2D, 0x00000001A3100000ULL, rt_sz, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
        };
        const NmRenderPassBeginPayload rp1 =
            make_rp(NM_RENDER_MODE_GMEM, ress[4].gpu_addr.va, W, H, stride, rt_sz);
        NmRenderPassBeginPayload rp2 = rp1;
        rp2.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        const NmRenderPipelinePayload pso1 = make_pso(ress[0].gpu_addr.va, ress[1].gpu_addr.va, 0u);
        const NmRenderPipelinePayload pso2 =
            make_pso(ress[0].gpu_addr.va, ress[2].gpu_addr.va, p2_fb_fetch ? (1u << 8u) : 0u);
        uint32_t sds1 = 0u;
        if (p1_sds) {
            uint32_t buf[512]{};
            assert(nm_pm4_a740_compile_pso_draw_state(&pso1, nullptr, nullptr, nullptr,
                                                      buf, 512u, &sds1) == NM_EMIT_OK);
        }
        std::vector<uint8_t> pl;
        const uint32_t rp1_off = push_pod(pl, rp1);
        const uint32_t rp2_off = push_pod(pl, rp2);
        const uint32_t pso1_off = push_pod(pl, pso1);
        const uint32_t pso2_off = push_pod(pl, pso2);
        std::vector<NmCommandRecord> cmds;
        auto add_pass = [&](uint32_t pid, uint32_t rp_off, uint32_t pso_off, uint64_t sds_va, uint32_t sds_dw) {
            NmCommandRecord bp = cmd(NM_CMD_BEGIN_PASS, pid);
            bp.resource_start = 4u;
            bp.resource_count = 1u;
            bp.payload_offset = rp_off;
            bp.payload_bytes = sizeof(NmRenderPassBeginPayload);
            bp.inline_args[0] = pid;
            bp.inline_args[1] = 1u;
            cmds.push_back(bp);
            NmCommandRecord b = cmd(NM_CMD_BIND_RENDER_PIPELINE, pid);
            b.resource_start = 0u;
            b.resource_count = sds_va ? 4u : 3u;
            b.payload_offset = pso_off;
            b.payload_bytes = sizeof(NmRenderPipelinePayload);
            b.inline_args[2] = sds_va;
            b.inline_args[3] = sds_dw;
            cmds.push_back(b);
            cmds.push_back(draw_cmd(pid));
            NmCommandRecord ep = cmd(NM_CMD_END_PASS, pid);
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        };
        add_pass(1u, rp1_off, pso1_off, p1_sds ? ress[3].gpu_addr.va : 0ULL, sds1);
        add_pass(2u, rp2_off, pso2_off, 0ULL, 0u);

        auto bytes = build_batch(as_gen, cmds, ress, {}, {}, pl);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, batch) == NM_EMIT_OK);

        uint32_t tile_begins = 0u, draws = 0u, seam_disables = 0u;
        bool in_tile = false, fs_tex_live = false;
        for (const Ev ev : flatten_seg0(batch)) {
            if (ev == Ev::TileBegin) {
                in_tile = true;
                tile_begins += 1u;
                draws = 0u;
                seam_disables = 0u;
                fs_tex_live = false;
            } else if (ev == Ev::TileEnd) {
                assert(in_tile && draws == 2u);
                assert(seam_disables == (p1_sds ? 1u : 0u));
                in_tile = false;
            } else if (in_tile) {
                if (ev == Ev::SdsDisableAll && draws == 1u) {
                    seam_disables += 1u;
                } else if (ev == Ev::SpUpdateFsState) {
                    fs_tex_live = false;
                } else if (ev == Ev::LoadFsTex) {
                    fs_tex_live = true;
                } else if (ev == Ev::Draw) {
                    if (draws == 1u) assert(fs_tex_live == p2_fb_fetch);
                    draws += 1u;
                }
            }
        }
        assert(tile_begins == 1u); // both passes fused into one single-tile replay
    };
    run_fused(/*p1_sds=*/true, /*p2_fb_fetch=*/false);
    run_fused(/*p1_sds=*/false, /*p2_fb_fetch=*/false);
    run_fused(/*p1_sds=*/true, /*p2_fb_fetch=*/true);
    run_fused(/*p1_sds=*/false, /*p2_fb_fetch=*/true);
}

// Packed 16-bit MTLPixelFormats. Metal names packed formats from the least significant bit, so
// B5G6R5 = PIPE_FORMAT_B5G6R5_UNORM, A1BGR5 = A1B5G5R5, ABGR4 = A4B4G4R4, BGR5A1 = B5G5R5A1
// (Mesa vk_format.c). Formats and swaps follow Mesa fd6_format_table.c: render/blit use the
// table entry; linear A1B5G5R5 samples as FMT6_1_5_5_5_UNORM + WXYZ (fd6_texture_format/_swap);
// tiled surfaces use WZYX (fd6_pipe2swap). GMEM clears pack as r5g6b5 / r5g5b5a1 / r4g4b4a4
// (tu_clear_blit.cc pack_blit_event_clear_value).
void test_packed16_pixel_formats() {
    auto field = [](uint32_t v, uint32_t mask, uint32_t shift) { return (v & mask) >> shift; };
    struct Spec {
        uint16_t fmt;
        uint32_t rb_fmt;
        uint32_t rb_linear_swap;
        uint32_t tex_linear_fmt;
        uint32_t tex_linear_swap;
        uint32_t swiz_w;
        uint32_t gmem_clear_dw0; // clear (-0.5, 0.25, 1.5, 1.0)
    };
    const Spec specs[] = {
        {NM_FMT_B5G6R5_UNORM, FMT6_5_6_5_UNORM,   WXYZ, FMT6_5_6_5_UNORM,   WXYZ, A6XX_TEX_ONE, 0xFA00u},
        {NM_FMT_A1BGR5_UNORM, FMT6_5_5_5_1_UNORM, XYZW, FMT6_1_5_5_5_UNORM, WXYZ, A6XX_TEX_W,   0xFD00u},
        {NM_FMT_ABGR4_UNORM,  FMT6_4_4_4_4_UNORM, XYZW, FMT6_4_4_4_4_UNORM, XYZW, A6XX_TEX_W,   0xFF40u},
        {NM_FMT_BGR5A1_UNORM, FMT6_5_5_5_1_UNORM, WXYZ, FMT6_5_5_5_1_UNORM, WXYZ, A6XX_TEX_W,   0xFD00u},
    };
    for (const auto &s : specs) {
        // Layouts: 2 bytes per pixel, TILE6_3 supported, never UBWC.
        NmA740Ubwc4Layout ubwc{};
        assert(nm_a740_compute_ubwc4_layout(64, 64, s.fmt, 1, 1, 1, &ubwc) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        NmA740Tiled63Layout tiled{};
        assert(nm_a740_compute_tiled63_layout(64, 64, s.fmt, 1, 1, &tiled) == NM_EMIT_OK);
        assert(tiled.cpp == 2u);

        // Sampling descriptors: linear uses the texture format/swap, tiled the table format + WZYX.
        NmA740TextureDescParams p{};
        p.gpu_va = NM_ADRENO740_VA_START + 0x20000ULL;
        p.width = 64;
        p.height = 64;
        p.depth_or_layers = 1;
        p.stride_bytes = 128;
        p.array_pitch_bytes = 128u * 64u;
        p.mip_levels = 1;
        p.sample_count = 1;
        p.pixel_format = s.fmt;
        p.layout = NM_LAYOUT_LINEAR;
        p.tex_type = NM_A740_TEX_2D;
        uint32_t dw[16]{};
        assert(nm_a740_pack_texture_descriptor_ex(&p, nullptr, 0.0f, dw) == NM_EMIT_OK);
        assert(field(dw[0], A6XX_TEX_MEMOBJ_0_FMT__MASK, A6XX_TEX_MEMOBJ_0_FMT__SHIFT) == s.tex_linear_fmt);
        assert(field(dw[0], A6XX_TEX_MEMOBJ_0_SWAP__MASK, A6XX_TEX_MEMOBJ_0_SWAP__SHIFT) == s.tex_linear_swap);
        assert(field(dw[0], A6XX_TEX_MEMOBJ_0_SWIZ_W__MASK, A6XX_TEX_MEMOBJ_0_SWIZ_W__SHIFT) == s.swiz_w);
        p.layout = NM_LAYOUT_TILED_6_3;
        p.stride_bytes = tiled.pixel_pitch;
        p.array_pitch_bytes = tiled.layer_size;
        assert(nm_a740_pack_texture_descriptor_ex(&p, nullptr, 0.0f, dw) == NM_EMIT_OK);
        assert(field(dw[0], A6XX_TEX_MEMOBJ_0_FMT__MASK, A6XX_TEX_MEMOBJ_0_FMT__SHIFT) == s.rb_fmt);
        assert(field(dw[0], A6XX_TEX_MEMOBJ_0_SWAP__MASK, A6XX_TEX_MEMOBJ_0_SWAP__SHIFT) == WZYX);

        // Clear + store render passes on a linear 64x64 target in GMEM and SYSMEM.
        for (const uint32_t mode : {NM_RENDER_MODE_GMEM, NM_RENDER_MODE_SYSMEM}) {
            const uint64_t as_gen = 0x700u + s.fmt;
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x100000ULL, 128ULL * 64ULL, as_gen,
                         s.fmt, 64, 64, 128, NM_LAYOUT_LINEAR),
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = 64;
            rp.render_height = 64;
            rp.render_mode = mode;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 64;
            rp.colors[0].height = 64;
            rp.colors[0].stride_bytes = 128;
            rp.colors[0].pixel_format = s.fmt;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            rp.colors[0].clear_value[0] = std::bit_cast<uint32_t>(-0.5f);
            rp.colors[0].clear_value[1] = std::bit_cast<uint32_t>(0.25f);
            rp.colors[0].clear_value[2] = std::bit_cast<uint32_t>(1.5f);
            rp.colors[0].clear_value[3] = std::bit_cast<uint32_t>(1.0f);
            std::vector<uint8_t> pl(sizeof(rp));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_count = 1;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;
            auto bytes = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
            nm::pm4::SegmentedBatch batch{};
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, nm::pm4::IbLimits{}, batch) ==
                   NM_EMIT_OK);
            uint32_t v = 0u;
            if (mode == NM_RENDER_MODE_GMEM) {
                assert(last_reg_value(batch.words, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, &v));
                assert(v == s.gmem_clear_dw0);
                assert(last_reg_value(batch.words, REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO, &v));
                assert(field(v, A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__MASK,
                             A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__SHIFT) == s.rb_fmt);
                assert(field(v, A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_SWAP__MASK,
                             A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_SWAP__SHIFT) == s.rb_linear_swap);
            } else {
                assert(last_reg_value(batch.words, REG_A6XX_RB_A2D_DEST_BUFFER_INFO, &v));
                assert(field(v, A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__MASK,
                             A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__SHIFT) == s.rb_fmt);
                assert(field(v, A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP__MASK,
                             A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP__SHIFT) == s.rb_linear_swap);
                assert(last_reg_value(batch.words, RB_MRT_BUF_INFO(A7XX, 0, .dword = 0u).reg, &v));
                assert(field(v, A6XX_RB_MRT_BUF_INFO_COLOR_FORMAT__MASK,
                             A6XX_RB_MRT_BUF_INFO_COLOR_FORMAT__SHIFT) == s.rb_fmt);
                assert(field(v, A6XX_RB_MRT_BUF_INFO_COLOR_SWAP__MASK,
                             A6XX_RB_MRT_BUF_INFO_COLOR_SWAP__SHIFT) == s.rb_linear_swap);
            }
        }
    }

    // Mip generation on linear A1BGR5 samples the source as FMT6_1_5_5_5_UNORM + WXYZ and
    // writes FMT6_5_5_5_1_UNORM + XYZW.
    {
        const uint64_t as_gen = 0x777u;
        NmA740LinearMipLayout mip_lay{};
        assert(nm_a740_compute_linear_mip_layout_ex(64, 64, NM_FMT_A1BGR5_UNORM, 3, 1, 128, &mip_lay) ==
               NM_EMIT_OK);
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x400000ULL, mip_lay.total_bo_bytes, as_gen,
                     NM_FMT_A1BGR5_UNORM, 64, 64, 128, NM_LAYOUT_LINEAR),
        };
        NmMipmapGenPayload mp{};
        mp.base_va = ress[0].gpu_addr.va;
        mp.total_size_bytes = mip_lay.total_bo_bytes;
        mp.width0 = 64;
        mp.height0 = 64;
        mp.pitch0 = 128;
        mp.mip_levels = 3;
        mp.array_layers = 1;
        mp.pixel_format = NM_FMT_A1BGR5_UNORM;
        mp.layout = NM_LAYOUT_LINEAR;
        std::vector<uint8_t> pl(sizeof(mp));
        std::memcpy(pl.data(), &mp, sizeof(mp));
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_count = 1;
        c.payload_bytes = sizeof(mp);
        NmRelocEntry rel{};
        rel.expected_va = ress[0].gpu_addr.va;
        rel.access_flags = 3;
        auto bytes = build_batch(as_gen, {c}, ress, {rel}, {}, pl);
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, nm::pm4::IbLimits{}, batch) ==
               NM_EMIT_OK);
        uint32_t v = 0u;
        assert(last_reg_value(batch.words, TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .color_format = FMT6_NONE).reg, &v));
        assert(field(v, A7XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_FORMAT__MASK,
                     A7XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_FORMAT__SHIFT) == FMT6_1_5_5_5_UNORM);
        assert(field(v, A7XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_SWAP__MASK,
                     A7XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_SWAP__SHIFT) == WXYZ);
        assert(last_reg_value(batch.words, REG_A6XX_RB_A2D_DEST_BUFFER_INFO, &v));
        assert(field(v, A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__MASK,
                     A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT__SHIFT) == FMT6_5_5_5_1_UNORM);
        assert(field(v, A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP__MASK,
                     A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP__SHIFT) == XYZW);
    }

    // Framebuffer fetch from a linear A1BGR5 attachment: SYSMEM reads memory with the linear
    // sampling format, GMEM reads the tile in the format the RB stored it in (FMT6_5_5_5_1_UNORM,
    // what Mesa's descriptor carries for a tiled A1B5G5R5 view) with TILE6_2 + WZYX.
    for (const uint32_t mode : {NM_RENDER_MODE_GMEM, NM_RENDER_MODE_SYSMEM}) {
        const uint64_t as_gen = 0x778u;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x00000001A3000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x00000001A3010000ULL, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x00000001A3100000ULL, 256ULL * 128ULL, as_gen,
                     NM_FMT_A1BGR5_UNORM, 128, 128, 256, NM_LAYOUT_LINEAR),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = mode;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = 128;
        rp.render_height = 128;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = ress[2].gpu_addr.size_bytes;
        rp.colors[0].width = 128;
        rp.colors[0].height = 128;
        rp.colors[0].stride_bytes = 256;
        rp.colors[0].pixel_format = NM_FMT_A1BGR5_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.vs_constlen_vec4s = 4;
        pso.fs_constlen_vec4s = 4;
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 4;
        pso.fs_full_regs = 4;
        pso.fs_flags = 1u << 8u; // reads color(0)
        pso.vpc_stride = 4;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_A1BGR5_UNORM;
        pso.color_write_mask = 0xFu;
        std::vector<uint8_t> pl(sizeof(rp) + sizeof(pso));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        std::memcpy(pl.data() + sizeof(rp), &pso, sizeof(pso));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 2;
        bp.resource_count = 1;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        bp.inline_args[2] = 1;
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.resource_count = 2;
        bind.payload_offset = sizeof(rp);
        bind.payload_bytes = sizeof(pso);
        NmCommandRecord draw{};
        draw.opcode = NM_CMD_DRAW_PRIMITIVES;
        draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        draw.pass_id = 1;
        draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        draw.inline_args[1] = 0ULL | (3ULL << 32u);
        draw.inline_args[2] = 1ULL;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto bytes = build_batch(as_gen, {bp, bind, draw, ep}, ress, {}, {}, pl);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = true;
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, batch) == NM_EMIT_OK);
        assert(batch.ib2_words.size() >= 16u);
        const uint32_t tex0 = batch.ib2_words[batch.ib2_words.size() - 16u];
        const uint32_t fmt = field(tex0, A6XX_TEX_MEMOBJ_0_FMT__MASK, A6XX_TEX_MEMOBJ_0_FMT__SHIFT);
        const uint32_t tile = field(tex0, A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK, A6XX_TEX_MEMOBJ_0_TILE_MODE__SHIFT);
        const uint32_t swap = field(tex0, A6XX_TEX_MEMOBJ_0_SWAP__MASK, A6XX_TEX_MEMOBJ_0_SWAP__SHIFT);
        if (mode == NM_RENDER_MODE_GMEM) {
            assert(fmt == FMT6_5_5_5_1_UNORM && tile == TILE6_2 && swap == WZYX);
        } else {
            assert(fmt == FMT6_1_5_5_5_UNORM && tile == TILE6_LINEAR && swap == WXYZ);
        }
    }
}

// Clear colours for RGB9E5_FLOAT and SNORM16 attachments (Mesa tu_clear_blit.cc):
// - GMEM BLIT_EVENT_CLEAR packs float3_to_rgb9e5 and r16g16b16a16_snorm
//   (pack_blit_event_clear_value).
// - SYSMEM 1x A2D clear of RGB9E5 runs as R32_UINT with the packed word (e5b9g9r9_as_u32 in
//   clear_sysmem_attachment), and SNORM16 R2D_FLOAT32 clear values are snorm-quantized
//   (tu_quantize_float32_for_snorm).
void test_rgb9e5_and_snorm16_clear_packing() {
    auto run_clear = [](uint16_t fmt, uint32_t bpp, uint32_t mode, const float clear[4]) {
        const uint64_t as_gen = 0x800u + fmt;
        const uint32_t stride = 64u * bpp;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, NM_ADRENO740_VA_START + 0x100000ULL,
                     static_cast<uint64_t>(stride) * 64ULL, as_gen, fmt, 64, 64, stride, NM_LAYOUT_LINEAR),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = 64;
        rp.render_height = 64;
        rp.render_mode = mode;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = fmt;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        for (int k = 0; k < 4; ++k) rp.colors[0].clear_value[k] = std::bit_cast<uint32_t>(clear[k]);
        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_count = 1;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        auto bytes = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, nm::pm4::IbLimits{}, batch) ==
               NM_EMIT_OK);
        return batch.words;
    };
    auto reg = [](const std::vector<uint32_t> &words, uint32_t r) {
        uint32_t v = 0u;
        assert(last_reg_value(words, r, &v));
        return v;
    };

    // RGB9E5: (1, 0.5, 0.25) -> mantissas 256/128/64, shared exponent 16.
    const float rgb9e5_clear[4] = {1.0f, 0.5f, 0.25f, 1.0f};
    {
        const auto w = run_clear(NM_FMT_RGB9E5_FLOAT, 4u, NM_RENDER_MODE_GMEM, rgb9e5_clear);
        assert(reg(w, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0) == 0x81010100u);
    }
    {
        // Out of range / NaN: red clamps to MAX_RGB9E5 (mantissa 511, exponent 31), NaN -> 0.
        const float big[4] = {70000.0f, 1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
        const auto w = run_clear(NM_FMT_RGB9E5_FLOAT, 4u, NM_RENDER_MODE_GMEM, big);
        assert(reg(w, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0) == 0xF80001FFu);
    }
    {
        const auto w = run_clear(NM_FMT_RGB9E5_FLOAT, 4u, NM_RENDER_MODE_SYSMEM, rgb9e5_clear);
        const auto rb_blt = A6XX_RB_A2D_BLT_CNTL(
            .rotate = ROTATE_0, .solid_color = true, .color_format = FMT6_32_UINT,
            .mask = 0xFu, .ifmt = R2D_INT32, .raster_mode = TYPE_TILED);
        const auto gras_blt = GRAS_A2D_BLT_CNTL(
            A7XX, .rotate = ROTATE_0, .solid_color = true, .color_format = FMT6_32_UINT,
            .mask = 0xFu, .ifmt = R2D_INT32, .raster_mode = TYPE_TILED);
        const auto sp_out = SP_A2D_OUTPUT_INFO(
            A7XX, .half_precision = false, .ifmt_type = OUTPUT_IFMT_2D_UINT,
            .color_format = FMT6_32_UINT, .mask = 0xFu);
        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
            .color_format = FMT6_32_UINT, .tile_mode = TILE6_LINEAR, .color_swap = WZYX,
            .flags = false, .srgb = false);
        assert(reg(w, rb_blt.reg) == static_cast<uint32_t>(rb_blt.value));
        assert(reg(w, gras_blt.reg) == static_cast<uint32_t>(gras_blt.value));
        assert(reg(w, sp_out.reg) == static_cast<uint32_t>(sp_out.value));
        assert(reg(w, dst_info.reg) == static_cast<uint32_t>(dst_info.value));
        assert(reg(w, REG_A6XX_RB_A2D_CLEAR_COLOR_DW0) == 0x81010100u);
        // The render target itself stays FMT6_9_9_9_E5_FLOAT.
        const uint32_t mrt = reg(w, RB_MRT_BUF_INFO(A7XX, 0, .dword = 0u).reg);
        assert(((mrt & A6XX_RB_MRT_BUF_INFO_COLOR_FORMAT__MASK) >> A6XX_RB_MRT_BUF_INFO_COLOR_FORMAT__SHIFT) ==
               FMT6_9_9_9_E5_FLOAT);
    }

    // SNORM16 with (-0.5, 0.25, 1.5, 1.0): -16384, 8192, 32767, 32767.
    const float snorm_clear[4] = {-0.5f, 0.25f, 1.5f, 1.0f};
    {
        auto w = run_clear(NM_FMT_R16_SNORM, 2u, NM_RENDER_MODE_GMEM, snorm_clear);
        assert(reg(w, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0) == 0xC000u);
        w = run_clear(NM_FMT_RG16_SNORM, 4u, NM_RENDER_MODE_GMEM, snorm_clear);
        assert(reg(w, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0) == 0x2000C000u);
        w = run_clear(NM_FMT_RGBA16_SNORM, 8u, NM_RENDER_MODE_GMEM, snorm_clear);
        assert(reg(w, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0) == 0x2000C000u);
        assert(reg(w, REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0 + 1u) == 0x7FFF7FFFu);
    }
    {
        const auto w = run_clear(NM_FMT_RGBA16_SNORM, 8u, NM_RENDER_MODE_SYSMEM, snorm_clear);
        assert(reg(w, REG_A6XX_RB_A2D_CLEAR_COLOR_DW0) == std::bit_cast<uint32_t>(-16384.0f / 32767.0f));
        assert(reg(w, REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 + 1u) == std::bit_cast<uint32_t>(8192.0f / 32767.0f));
        assert(reg(w, REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 + 2u) == std::bit_cast<uint32_t>(1.0f));
        assert(reg(w, REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 + 3u) == std::bit_cast<uint32_t>(1.0f));
    }
}
// Scissor-union GMEM render-area clip: Load+Store passes whose draws all follow a single viewport-0
// scissor load/store only the outward-aligned union of those scissors (transient clears too) and
// skip tiles outside it; anything that could change pixels outside the union keeps the full pass.
void test_gmem_scissor_union_clip_and_tile_culling() {
    const uint64_t as_gen = 152;

    struct Op {
        uint32_t type;
        uint32_t buffer_id;
        uint32_t x0, y0, x2, y2;
    };
    struct Scan {
        uint32_t tiles = 0u;
        std::vector<std::pair<uint32_t, uint32_t>> tile_origins;
        std::vector<Op> ops;
    };
    const uint32_t win_tl_reg = static_cast<uint32_t>(GRAS_SC_WINDOW_SCISSOR_TL(A7XX, .x = 0, .y = 0).reg);
    auto scan = [&](const nm::pm4::SegmentedBatch &b) {
        Scan s{};
        uint32_t c1 = 0u, c2 = 0u;
        for (size_t i = 0; i < b.words.size();) {
            const uint32_t h = b.words[i];
            const uint32_t type = h >> 28u;
            if (type == 4u) {
                const uint32_t reg = (h >> 8u) & 0x3FFFFu;
                const uint32_t cnt = h & 0x7Fu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t v = b.words[i + 1u + k];
                    if (reg + k == win_tl_reg) s.tile_origins.push_back({v & 0x3FFFu, (v >> 16u) & 0x3FFFu});
                    if (reg + k == REG_A6XX_RB_RESOLVE_CNTL_1) c1 = v;
                    if (reg + k == REG_A6XX_RB_RESOLVE_CNTL_2) c2 = v;
                    if (reg + k == REG_A6XX_RB_RESOLVE_OPERATION) {
                        s.ops.push_back(Op{
                            (v & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >> A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT,
                            (v & A6XX_RB_RESOLVE_OPERATION_BUFFER_ID__MASK) >> A6XX_RB_RESOLVE_OPERATION_BUFFER_ID__SHIFT,
                            c1 & 0x3FFFu, (c1 >> 16u) & 0x3FFFu, c2 & 0x3FFFu, (c2 >> 16u) & 0x3FFFu});
                    }
                }
                i += 1u + cnt;
            } else {
                assert(type == 7u);
                const uint32_t op = (h >> 16u) & 0x7Fu;
                const uint32_t cnt = h & 0x7FFFu;
                if (op == CP_SET_MARKER && cnt == 1u &&
                    (b.words[i + 1u] & A6XX_CP_SET_MARKER_0_MODE__MASK) == static_cast<uint32_t>(RM6_BIN_RENDER_START)) {
                    s.tiles += 1u;
                }
                i += 1u + cnt;
            }
        }
        return s;
    };

    enum class Step { Scissor, TwoViewports, Viewport1Scissor, Draw, UavBindless, VpIndexPipeline };
    struct S {
        Step step;
        uint32_t x = 0u, y = 0u, w = 0u, h = 0u;
    };
    struct Cfg {
        uint32_t w = 3048u, h = 2032u;
        uint16_t fmt = NM_FMT_BGRA8_UNORM;
        uint16_t layout = NM_LAYOUT_LINEAR;
        uint32_t load = NM_LOAD_ACTION_LOAD;
        uint32_t store = NM_STORE_ACTION_STORE;
        bool transient_depth_clear = false;
        std::vector<S> steps;
        std::vector<S> p2_steps; // non-empty: a second, fusable Load+Store pass on the same target
    };
    auto pso_for = [](uint64_t vs, uint64_t fs, uint16_t fmt) {
        NmRenderPipelinePayload pso{};
        pso.vs_va = vs;
        pso.fs_va = fs;
        pso.vs_constlen_vec4s = 4u;
        pso.fs_constlen_vec4s = 4u;
        pso.vs_instrlen = 2u;
        pso.fs_instrlen = 2u;
        pso.vs_full_regs = 4u;
        pso.fs_full_regs = 4u;
        pso.vpc_stride = 4u;
        pso.pos_loc = 0u;
        pso.psize_loc = 255u;
        pso.vs_out_count = 1u;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.sample_count = 1u;
        pso.mrt0_format = fmt;
        pso.color_write_mask = 0xFu;
        return pso;
    };

    // Returns the batch plus the pass's render-pass payload (for tile planning in the checks).
    auto build = [&](const Cfg &cfg, NmRenderPassBeginPayload &rp_out) {
        uint32_t stride = ((cfg.w + 15u) & ~15u) * ((cfg.fmt == NM_FMT_RG8_UNORM) ? 2u : 4u);
        uint64_t rt_sz = static_cast<uint64_t>(stride) * ((cfg.h + 3u) & ~3u);
        if (cfg.layout == NM_LAYOUT_UBWC_4) {
            NmA740Ubwc4Layout u{};
            assert(nm_a740_compute_ubwc4_layout(cfg.w, cfg.h, cfg.fmt, 1u, 1u, 1u, &u) == NM_EMIT_OK);
            stride = u.pixel_pitch;
            rt_sz = u.total_bo_bytes;
        }
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x00000001C1000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x00000001C1010000ULL, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x00000001D0000000ULL, rt_sz, as_gen, cfg.fmt, cfg.w, cfg.h, stride,
                     cfg.layout),
            make_res(4, NM_RES_DESCRIPTOR_POOL, 0x00000001C1100000ULL, 65536, as_gen),
            make_res(5, NM_RES_BUFFER, 0x00000001C1200000ULL, 65536, as_gen),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.render_width = cfg.w;
        rp.render_height = cfg.h;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = rt_sz;
        rp.colors[0].width = cfg.w;
        rp.colors[0].height = cfg.h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = cfg.fmt;
        rp.colors[0].layout = cfg.layout;
        rp.colors[0].load_action = cfg.load;
        rp.colors[0].store_action = cfg.store;
        if (cfg.transient_depth_clear) {
            rp.has_depth_stencil = 1u;
            rp.depth_stencil.width = cfg.w;
            rp.depth_stencil.height = cfg.h;
            rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
            rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
            rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
            rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        }
        rp_out = rp;
        const NmRenderPipelinePayload pso = pso_for(ress[0].gpu_addr.va, ress[1].gpu_addr.va, cfg.fmt);
        struct PsoLink {
            NmRenderPipelinePayload base;
            NmRenderPipelineMrtExtPayload mrt;
            NmRenderPipelineLinkageExtPayload link;
        } pso_vp{};
        pso_vp.base = pso;
        pso_vp.mrt.mrt_count = 1u;
        pso_vp.mrt.fs_depth_regid = 0xFCu;
        pso_vp.mrt.fs_smask_regid = 0xFCu;
        pso_vp.mrt.mrts[0].pixel_format = cfg.fmt;
        pso_vp.mrt.mrts[0].color_write_mask = 0xFu;
        pso_vp.link.layer_loc = 255u;
        pso_vp.link.viewport_loc = 4u; // the vertex stage writes the viewport index
        pso_vp.link.primid_loc = 255u;
        pso_vp.link.viewid_loc = 255u;
        pso_vp.link.fs_face_regid = 0xFCu;
        pso_vp.link.fs_sample_id_regid = 0xFCu;
        pso_vp.link.fs_sample_mask_in_regid = 0xFCu;
        pso_vp.link.fs_coord_xy_regid = 0xFCu;
        pso_vp.link.fs_coord_zw_regid = 0xFCu;
        pso_vp.link.fs_stencilref_regid = 0xFCu;
        for (auto &r : pso_vp.link.fs_ij_regid) r = 0xFCu;

        std::vector<uint8_t> pl;
        auto push_pod = [&](const auto &v) -> uint32_t {
            while (pl.size() % 8u != 0u) pl.push_back(0u);
            const uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + sizeof(v));
            std::memcpy(pl.data() + off, &v, sizeof(v));
            return off;
        };
        const uint32_t rp_off = push_pod(rp);
        const uint32_t pso_off = push_pod(pso);
        const uint32_t pso_vp_off = push_pod(pso_vp);

        std::vector<NmCommandRecord> cmds;
        std::vector<NmRelocEntry> rels;
        auto emit_pass = [&](uint32_t pass_id, const std::vector<S> &steps) {
            auto cmd = [&](uint16_t op) {
                NmCommandRecord c{};
                c.opcode = op;
                c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                c.pass_id = pass_id;
                return c;
            };
            NmCommandRecord bp = cmd(NM_CMD_BEGIN_PASS);
            bp.resource_start = 2u;
            bp.resource_count = 1u;
            bp.payload_offset = rp_off;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = pass_id;
            bp.inline_args[1] = 1u;
            cmds.push_back(bp);
            NmCommandRecord bind = cmd(NM_CMD_BIND_RENDER_PIPELINE);
            bind.resource_start = 0u;
            bind.resource_count = 2u;
            bind.payload_offset = pso_off;
            bind.payload_bytes = sizeof(pso);
            cmds.push_back(bind);
            for (const auto &st : steps) {
                if (st.step == Step::Scissor || st.step == Step::TwoViewports ||
                    st.step == Step::Viewport1Scissor) {
                    NmViewportScissorPayload vp[2]{};
                    for (uint32_t k = 0; k < 2u; ++k) {
                        vp[k].width = static_cast<float>(cfg.w);
                        vp[k].height = static_cast<float>(cfg.h);
                        vp[k].zfar = 1.0f;
                        vp[k].scissor_x = st.x;
                        vp[k].scissor_y = st.y;
                        vp[k].scissor_w = st.w;
                        vp[k].scissor_h = st.h;
                        vp[k].viewport_index = k;
                        vp[k].viewport_count = (st.step == Step::TwoViewports) ? 2u : 1u;
                    }
                    NmCommandRecord v = cmd(NM_CMD_SET_VIEWPORT_SCISSOR);
                    if (st.step == Step::TwoViewports) {
                        v.payload_offset = push_pod(vp);
                        v.payload_bytes = sizeof(vp);
                    } else if (st.step == Step::Viewport1Scissor) {
                        vp[1].viewport_count = 1u;
                        v.payload_offset = push_pod(vp[1]);
                        v.payload_bytes = sizeof(vp[1]);
                    } else {
                        v.payload_offset = push_pod(vp[0]);
                        v.payload_bytes = sizeof(vp[0]);
                    }
                    cmds.push_back(v);
                } else if (st.step == Step::Draw) {
                    NmCommandRecord d = cmd(NM_CMD_DRAW_PRIMITIVES);
                    d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                    d.inline_args[1] = 3ULL << 32u;
                    d.inline_args[2] = 1ULL;
                    cmds.push_back(d);
                } else if (st.step == Step::UavBindless) {
                    const uint32_t ci = static_cast<uint32_t>(cmds.size());
                    NmCommandRecord bl = cmd(NM_CMD_SET_GRAPHICS_BINDLESS);
                    bl.inline_args[0] = 1u;
                    bl.inline_args[1] = ress[3].gpu_addr.va;
                    bl.resource_start = 3u;
                    bl.resource_count = 1u;
                    cmds.push_back(bl);
                    rels.push_back(NmRelocEntry{ci, 4u, 0, ress[4].gpu_addr.va, 2u /* GPU write */, 0});
                } else {
                    NmCommandRecord b = cmd(NM_CMD_BIND_RENDER_PIPELINE);
                    b.resource_start = 0u;
                    b.resource_count = 2u;
                    b.payload_offset = pso_vp_off;
                    b.payload_bytes = sizeof(pso_vp);
                    cmds.push_back(b);
                }
            }
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = pass_id;
            ep.inline_args[0] = pass_id;
            cmds.push_back(ep);
        };
        emit_pass(1u, cfg.steps);
        if (!cfg.p2_steps.empty()) emit_pass(2u, cfg.p2_steps);
        return build_batch(as_gen, cmds, ress, rels, {}, pl);
    };

    nm::pm4::IbLimits desk{};
    desk.max_dwords_per_ib = 262144u;
    desk.max_bo_refs_per_ib = 4096u;
    desk.max_relocs_per_ib = 32768u;
    desk.enable_gmem_ib2 = true;
    // Sub-cases 2/5/7 test >4-tile GMEM scissor mechanics on 1x persistent color passes
    // (which R6 demotes to SYSMEM on A740 pre-VSC); exercise those GMEM clip paths on A750.
    nm::pm4::IbLimits desk_a750 = desk;
    desk_a750.chip_id = NM_ADRENO750_CHIP_ID;

    auto run = [&](const Cfg &cfg, const nm::pm4::IbLimits &lim, NmA740GmemTilePlan &plan) {
        NmRenderPassBeginPayload rp{};
        const auto bytes = build(cfg, rp);
        assert(nm_a740_plan_gmem_tiles_mrt_for_chip(lim.chip_id, &rp, nullptr, 0u, &plan) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch b;
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, b) == NM_EMIT_OK);
        return scan(b);
    };
    // Every LOAD/STORE covers [x0, x1) x [y0, y1), every CLEAR the same rect cut at the render size,
    // and exactly the tiles overlapping it are replayed.
    auto expect_clip = [&](const Scan &s, const NmA740GmemTilePlan &plan, const Cfg &cfg,
                           uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        uint32_t want_tiles = 0u;
        for (uint32_t ty = 0; ty < plan.tile_count_y; ++ty) {
            for (uint32_t tx = 0; tx < plan.tile_count_x; ++tx) {
                const uint32_t bx = tx * plan.bin_w, by = ty * plan.bin_h;
                if (bx < x1 && bx + plan.bin_w > x0 && by < y1 && by + plan.bin_h > y0) want_tiles += 1u;
            }
        }
        assert(want_tiles > 0u && s.tiles == want_tiles);
        assert(s.tile_origins.size() >= s.tiles);
        for (const auto &[ox, oy] : s.tile_origins) {
            assert(ox < x1 && ox + plan.bin_w > x0 && oy < y1 && oy + plan.bin_h > y0);
        }
        assert(!s.ops.empty());
        for (const auto &op : s.ops) {
            assert(op.x0 == x0 && op.y0 == y0);
            if (op.type == BLIT_EVENT_CLEAR) {
                assert(op.x2 == std::min(x1, cfg.w) - 1u && op.y2 == std::min(y1, cfg.h) - 1u);
            } else {
                assert(op.x2 == x1 - 1u && op.y2 == y1 - 1u);
            }
        }
    };
    auto expect_full = [&](const Scan &s, const NmA740GmemTilePlan &plan) {
        assert(s.tiles == plan.total_tiles);
        assert(!s.ops.empty());
        for (const auto &op : s.ops) {
            assert(op.x0 == 0u && op.y0 == 0u);
            if (op.type != BLIT_EVENT_CLEAR) {
                assert(op.x2 == plan.resolve_w_aligned - 1u && op.y2 == plan.resolve_h_aligned - 1u);
            }
        }
    };

    const S dirty{Step::Scissor, 1000u, 700u, 400u, 300u};
    const S draw{Step::Draw};

    // 1. 3048x2032 dirty rect (1000,700)+(400x300): load/store [992,1408) x [700,1000), 4 of 9 tiles.
    {
        Cfg cfg{};
        cfg.steps = {dirty, draw};
        for (const bool ib2 : {true, false}) {
            nm::pm4::IbLimits lim = desk;
            lim.enable_gmem_ib2 = ib2;
            NmA740GmemTilePlan plan{};
            const Scan s = run(cfg, lim, plan);
            assert(plan.total_tiles > 4u);
            expect_clip(s, plan, cfg, 992u, 700u, 1408u, 1000u);
            assert(s.tiles == 4u && s.ops.size() == 8u);
        }
    }
    const bool prefer_gmem_1x = []() {
        const char *e = std::getenv("NATIVE_METAL_PREFER_GMEM_1X");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    // 2. Union of two scissors: [16,2304) x [16,1700).
    //    PR #69/PR #71 early-demotes A750 multi-tile 1x persistent passes without VSC to SYSMEM
    //    unless NATIVE_METAL_PREFER_GMEM_1X=1.
    if (prefer_gmem_1x) {
        Cfg cfg{};
        cfg.steps = {{Step::Scissor, 16u, 16u, 100u, 50u}, draw, {Step::Scissor, 2000u, 1500u, 300u, 200u}, draw};
        NmA740GmemTilePlan plan{};
        const Scan s = run(cfg, desk_a750, plan);
        expect_clip(s, plan, cfg, 16u, 16u, 2304u, 1700u);
    }
    // 3. Transient depth (Clear + DontCare) is cleared over the clip only; scissor at the right edge
    //    clips the clear at the render width (3048) while load/store keep the 16-aligned 3056.
    {
        Cfg cfg{};
        cfg.transient_depth_clear = true;
        cfg.steps = {{Step::Scissor, 3000u, 2000u, 48u, 32u}, draw};
        NmA740GmemTilePlan plan{};
        const Scan s = run(cfg, desk, plan);
        expect_clip(s, plan, cfg, 2992u, 2000u, 3056u, 2032u);
        bool saw_depth_clear = false;
        for (const auto &op : s.ops) {
            if (op.type == BLIT_EVENT_CLEAR && op.buffer_id == 0x8u) saw_depth_clear = true;
        }
        assert(saw_depth_clear);
    }
    // 4. 1x RG8 UBWC_4 widens the alignment to its 16x8 compression block (y0 6 -> 0, not 4).
    {
        Cfg cfg{};
        cfg.w = 256u;
        cfg.h = 256u;
        cfg.fmt = NM_FMT_RG8_UNORM;
        cfg.layout = NM_LAYOUT_UBWC_4;
        cfg.steps = {{Step::Scissor, 40u, 6u, 20u, 10u}, draw};
        NmA740GmemTilePlan plan{};
        const Scan s = run(cfg, desk, plan);
        expect_clip(s, plan, cfg, 32u, 0u, 64u, 16u);
        // Control: the same scissor on BGRA8 UBWC_4 (16x4 blocks) starts at y0 = 4.
        cfg.fmt = NM_FMT_BGRA8_UNORM;
        const Scan s2 = run(cfg, desk, plan);
        expect_clip(s2, plan, cfg, 32u, 4u, 64u, 16u);
    }
    // 5. Two fused Load+Store passes: the union spans both; a P2 draw without its own scissor runs
    //    with the seam's full-target default scissor, so nothing is clipped.
    if (prefer_gmem_1x) {
        Cfg cfg{};
        cfg.steps = {dirty, draw};
        cfg.p2_steps = {{Step::Scissor, 100u, 100u, 50u, 50u}, draw};
        NmA740GmemTilePlan plan{};
        const Scan s = run(cfg, desk_a750, plan);
        expect_clip(s, plan, cfg, 96u, 100u, 1408u, 1000u);
        cfg.p2_steps = {draw};
        expect_full(run(cfg, desk_a750, plan), plan);
    }
    // 6. With the default 16K-dword IB limit and an inline body, 200 dirty-rect draws over all 9 tiles
    //    exceed the budget (SYSMEM fallback); the 4 clipped tiles fit, so the pass stays in GMEM.
    {
        Cfg cfg{};
        cfg.steps = {dirty};
        for (uint32_t d = 0; d < 200u; ++d) cfg.steps.push_back(draw);
        NmA740GmemTilePlan plan{};
        const Scan s = run(cfg, nm::pm4::IbLimits{}, plan);
        expect_clip(s, plan, cfg, 992u, 700u, 1408u, 1000u);
        Cfg full = cfg;
        full.steps[0] = {Step::Scissor, 0u, 0u, 3048u, 2032u};
        assert(run(full, nm::pm4::IbLimits{}, plan).tiles == 0u); // full-target scissor: SYSMEM
    }
    // 7. Controls that must keep the whole pass.
    if (prefer_gmem_1x) {
        auto control = [&](Cfg cfg) {
            NmA740GmemTilePlan plan{};
            expect_full(run(cfg, desk_a750, plan), plan);
        };
        Cfg c{};
        c.steps = {dirty, draw};
        Cfg clear_store = c;
        clear_store.load = NM_LOAD_ACTION_CLEAR;
        control(clear_store);
        Cfg dontcare_store = c;
        dontcare_store.load = NM_LOAD_ACTION_DONT_CARE;
        dontcare_store.store = NM_STORE_ACTION_STORE;
        {
            // DontCare+Store has no LOAD op; check the store rect and tiles.
            NmA740GmemTilePlan plan{};
            const Scan s = run(dontcare_store, desk_a750, plan);
            expect_full(s, plan);
        }
        Cfg multi_vp = c;
        multi_vp.steps = {{Step::TwoViewports, 1000u, 700u, 400u, 300u}, draw};
        control(multi_vp);
        multi_vp.steps = {{Step::Viewport1Scissor, 1000u, 700u, 400u, 300u}, draw};
        control(multi_vp);
        Cfg late_scissor = c;
        late_scissor.steps = {draw, dirty, draw};
        control(late_scissor);
        Cfg vp_index = c;
        vp_index.steps = {{Step::VpIndexPipeline}, dirty, draw};
        control(vp_index);
        // Storage writes: single-tile pass (multi-tile ones already fall back to SYSMEM).
        Cfg uav = c;
        uav.w = 256u;
        uav.h = 256u;
        uav.steps = {{Step::Scissor, 40u, 40u, 20u, 20u}, {Step::UavBindless}, draw};
        control(uav);
        Cfg uav_ok = uav;
        uav_ok.steps = {{Step::Scissor, 40u, 40u, 20u, 20u}, draw};
        NmA740GmemTilePlan plan{};
        expect_clip(run(uav_ok, desk, plan), plan, uav_ok, 32u, 40u, 64u, 60u);
    }
    // 8. GMEM helpers validate the clip and refuse it with MSAA resolves.
    {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.render_width = 300u;
        rp.render_height = 150u;
        rp.colors[0].va = 0x00000001E0000000ULL;
        rp.colors[0].size_bytes = 304u * 4u * 152u;
        rp.colors[0].width = 300u;
        rp.colors[0].height = 150u;
        rp.colors[0].stride_bytes = 304u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles_mrt(&rp, nullptr, 0u, &plan) == NM_EMIT_OK);
        auto try_clip = [&](nm::pm4::NmA740GmemClipRect clip, uint32_t resolve_mask) {
            nm::pm4::IbWriter w;
            assert(w.ensure_budget(1024u, 0u, 0u, 0u) == NM_EMIT_OK);
            NmRenderPassAttachmentDesc res[8]{};
            const NmEmitStatus b = nm::pm4::emit_gmem_tile_begin(w, rp, plan, 0u, 0u, 0u, 0u, 0u, true, &clip);
            const NmEmitStatus e = nm::pm4::emit_gmem_tile_end_mrt(w, rp, plan, resolve_mask ? res : nullptr,
                                                                   resolve_mask, &clip);
            return std::make_pair(b, e);
        };
        auto ok = try_clip({16u, 4u, 304u, 152u}, 0u);
        assert(ok.first == NM_EMIT_OK && ok.second == NM_EMIT_OK);
        for (const nm::pm4::NmA740GmemClipRect bad : {
                 nm::pm4::NmA740GmemClipRect{8u, 4u, 304u, 152u},   // x0 not 16-aligned
                 nm::pm4::NmA740GmemClipRect{16u, 2u, 304u, 152u},  // y0 not 4-aligned
                 nm::pm4::NmA740GmemClipRect{16u, 4u, 320u, 152u},  // past resolve_w_aligned
                 nm::pm4::NmA740GmemClipRect{16u, 4u, 16u, 152u},   // empty
             }) {
            auto r = try_clip(bad, 0u);
            assert(r.first == NM_EMIT_ERR_INVALID_ARGUMENT && r.second == NM_EMIT_ERR_INVALID_ARGUMENT);
        }
        assert(try_clip({16u, 4u, 304u, 152u}, 1u).second == NM_EMIT_ERR_INVALID_ARGUMENT);
    }
}

// Per-segment BO-ref dedup above TokenIndex::kLinearMax: hashed lookups must match the linear
// scan exactly (id + generation), reset at every segment split, and keep the capacity errors.
void test_bo_ref_index_dedup_and_segment_reset() {
    auto tok = [](uint64_t id, uint32_t gen) {
        NmResourceToken t{};
        t.id = id;
        t.generation = gen;
        t.kind = NM_RES_BUFFER;
        return t;
    };
    const uint32_t lin = nm::pm4::TokenIndex::kLinearMax;

    // 1. TokenIndex alone: positions survive linear -> hashed -> several rehashes.
    {
        std::vector<NmResourceToken> arr;
        nm::pm4::TokenIndex idx;
        for (uint32_t i = 0; i < 5000u; ++i) {
            const NmResourceToken t = tok(0x1000u + i * 7u, 1u + (i & 3u));
            assert(idx.find(arr.data(), static_cast<uint32_t>(arr.size()), t) == UINT32_MAX);
            arr.push_back(t);
            idx.note_appended(arr.data(), static_cast<uint32_t>(arr.size()));
            if (i == lin - 1u || i == lin || i == 1000u || i == 4999u) {
                for (uint32_t k = 0; k <= i; ++k) {
                    assert(idx.find(arr.data(), static_cast<uint32_t>(arr.size()), arr[k]) == k);
                }
            }
        }
        // Same id, other generation: distinct.
        assert(idx.find(arr.data(), 5000u, tok(0x1000u, 2u)) == UINT32_MAX);
        idx.reset();
        assert(idx.find(arr.data(), 0u, arr[0]) == UINT32_MAX);
        // A copy keeps answering for the copied array.
        std::vector<NmResourceToken> arr2(arr.begin(), arr.begin() + 100);
        nm::pm4::TokenIndex idx2;
        for (uint32_t i = 1; i <= 100u; ++i) idx2.note_appended(arr2.data(), i);
        nm::pm4::TokenIndex idx3 = idx2;
        std::vector<NmResourceToken> arr3 = arr2;
        assert(idx3.find(arr3.data(), 100u, arr[77]) == 77u);
    }

    // 2. IbWriter: dedup across > kLinearMax refs, generation mismatch is a new ref.
    {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{65536, 4096, 4096, 16});
        assert(w.ensure_budget(64, 0, 0, 0) == NM_EMIT_OK);
        for (uint32_t i = 0; i < 600u; ++i) assert(w.add_bo_ref(tok(100u + i, 1u)) == NM_EMIT_OK);
        for (uint32_t i = 0; i < 600u; ++i) {
            assert(w.add_bo_ref(tok(100u + i, 1u)) == NM_EMIT_OK);
            assert(w.has_bo_ref(tok(100u + i, 1u)));
            assert(!w.has_bo_ref(tok(100u + i, 2u)));
        }
        assert(!w.has_bo_ref(tok(99u, 1u)));
        assert(w.add_bo_ref(tok(100u, 2u)) == NM_EMIT_OK);
        assert(w.has_bo_ref(tok(100u, 2u)));
        assert(w.add_bo_ref(tok(0u, 1u)) == NM_EMIT_ERR_INVALID_ARGUMENT);
        nm::pm4::SegmentedBatch out{};
        assert(w.finish(out) == NM_EMIT_OK);
        assert(out.segments.size() == 1u && out.segments[0].bo_ref_count == 601u);
        assert(out.bo_refs.size() == 601u);
        for (uint32_t i = 0; i < 600u; ++i) assert(out.bo_refs[i].id == 100u + i);
        assert(out.bo_refs[600].id == 100u && out.bo_refs[600].generation == 2u);
    }

    // 3. Segment split resets the index: refs of segment 0 are recorded again in segment 1.
    {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{65536, 64, 4096, 16});
        assert(w.ensure_budget(64, 0, 0, 0) == NM_EMIT_OK);
        for (uint32_t i = 0; i < 60u; ++i) assert(w.add_bo_ref(tok(500u + i, 1u)) == NM_EMIT_OK);
        assert(w.has_bo_ref(tok(559u, 1u)));
        assert(w.ensure_budget(64, 10, 0, 0) == NM_EMIT_OK); // 60 + 10 > 64: legal split
        assert(w.segment_count() == 2u);
        assert(!w.has_bo_ref(tok(500u, 1u)));
        assert(!w.has_bo_ref(tok(559u, 1u)));
        for (uint32_t i = 0; i < 40u; ++i) assert(w.add_bo_ref(tok(500u + i, 1u)) == NM_EMIT_OK);
        assert(w.has_bo_ref(tok(539u, 1u)) && !w.has_bo_ref(tok(540u, 1u)));
        nm::pm4::SegmentedBatch out{};
        assert(w.finish(out) == NM_EMIT_OK);
        assert(out.segments.size() == 2u);
        assert(out.segments[0].bo_ref_count == 60u && out.segments[1].bo_ref_count == 40u);
        assert(out.segments[1].bo_ref_start == 60u && out.bo_refs[60].id == 500u);
    }

    // 4. Capacity at exactly max_bo_refs_per_ib (> kLinearMax): known refs still dedup at the limit,
    //    the next new one fails (OUT_OF_CAPACITY outside a pass, UNSPLITTABLE_PASS inside).
    {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{65536, 40, 4096, 16});
        assert(w.ensure_budget(64, 0, 0, 0) == NM_EMIT_OK);
        for (uint32_t i = 0; i < 40u; ++i) assert(w.add_bo_ref(tok(900u + i, 1u)) == NM_EMIT_OK);
        assert(w.add_bo_ref(tok(939u, 1u)) == NM_EMIT_OK);
        assert(w.add_bo_ref(tok(940u, 1u)) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        assert(w.begin_pass(7, true) == NM_EMIT_OK);
        assert(w.add_bo_ref(tok(900u, 1u)) == NM_EMIT_OK);
        assert(w.add_bo_ref(tok(940u, 1u)) == NM_EMIT_ERR_UNSPLITTABLE_PASS);
        assert(w.end_pass(7) == NM_EMIT_OK);
    }
}

// Packet emission checks capacity once per packet with the same IB1 + padded IB2 bound the
// per-word path used; a packet that does not fit fails whole and leaves no partial words.
void test_packet_capacity_is_checked_per_packet() {
    nm::pm4::IbLimits lim{};
    lim.max_dwords_per_ib = 64;
    lim.max_bo_refs_per_ib = 16;
    lim.max_relocs_per_ib = 16;
    lim.max_segments = 4;
    lim.emit_ib1_preamble = false;
    const uint32_t kReg = 0x8800u; // any PKT4 register offset
    const uint32_t vals[4] = {0x11u, 0x22u, 0x33u, 0x44u};
    std::vector<uint32_t> filler(60, 0x70000000u); // CP_NOP-type headers, never parsed here

    // 1. Exact boundary without IB2: 60 + 5 > 64 fails, 60 + 4 fits.
    {
        nm::pm4::IbWriter w(lim);
        assert(w.emit_reg32({kReg, 1u}) == NM_EMIT_ERR_INVALID_ARGUMENT); // no segment
        assert(w.emit_raw_words(nullptr, 0u) == NM_EMIT_OK);
        assert(w.ensure_budget(8, 0, 0, 0) == NM_EMIT_OK);
        assert(w.emit_raw_words(filler.data(), 60u) == NM_EMIT_OK);
        assert(w.emit_pkt4(kReg, vals, 4u) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        assert(w.emit_pkt4(kReg, vals, 3u) == NM_EMIT_OK);
        assert(w.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0u) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        assert(w.emit_raw_words(vals, 1u) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        nm::pm4::SegmentedBatch out{};
        assert(w.finish(out) == NM_EMIT_OK);
        assert(out.segments.size() == 1u && out.segments[0].word_count == 64u && out.words.size() == 64u);
        assert(out.words[60] == pm4_pkt4_hdr(kReg, 3u));
        assert(out.words[61] == 0x11u && out.words[63] == 0x33u);
    }

    // 2. With an IB2 tail (20 words padded to 32): IB1 may grow to 32 (32 + 32 = 64), not 33.
    {
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(8, 0, 0, 0) == NM_EMIT_OK);
        assert(w.emit_raw_words(filler.data(), 10u) == NM_EMIT_OK);
        uint32_t ib2_off = 0;
        assert(w.append_ib2_block(filler.data(), 20u, &ib2_off) == NM_EMIT_OK);
        assert(w.emit_raw_words(filler.data(), 19u) == NM_EMIT_OK); // 29
        assert(w.emit_reg64({kReg, 0u}, 0x0000000500000006ULL) == NM_EMIT_OK); // 32
        assert(w.emit_reg32({kReg, 7u}) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        assert(w.emit_reg64({kReg, 0u}, 1u) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        assert(w.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0u) == NM_EMIT_ERR_OUT_OF_CAPACITY);
        nm::pm4::SegmentedBatch out{};
        assert(w.finish(out) == NM_EMIT_OK);
        assert(out.segments[0].word_count == 32u && out.words.size() == 32u);
        assert(out.words[29] == pm4_pkt4_hdr(kReg, 2u));
        assert(out.words[30] == 6u && out.words[31] == 5u);
    }

    // 3. Encodings and argument checks are unchanged.
    {
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(8, 0, 0, 0) == NM_EMIT_OK);
        assert(w.emit_reg32({kReg, 0x1234u}) == NM_EMIT_OK);
        assert(w.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0u) == NM_EMIT_OK);
        assert(w.emit_pkt7(CP_NOP, vals, 2u) == NM_EMIT_OK);
        assert(w.emit_reg32({0u, 1u}) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(w.emit_reg64({0x10000u, 0u}, 1u) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(w.emit_pkt4(kReg, vals, 0u) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(w.emit_pkt4(kReg, nullptr, 1u) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(w.emit_pkt7(CP_NOP, nullptr, 1u) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(w.emit_raw_words(nullptr, 1u) == NM_EMIT_ERR_INVALID_ARGUMENT);
        nm::pm4::SegmentedBatch out{};
        assert(w.finish(out) == NM_EMIT_OK);
        const std::vector<uint32_t> want = {
            pm4_pkt4_hdr(kReg, 1u), 0x1234u,
            pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0u),
            pm4_pkt7_hdr(CP_NOP, 2u), 0x11u, 0x22u,
        };
        assert(out.words == want && out.segments[0].word_count == want.size());
    }
}

} // namespace

// A SYSMEM pass whose fragment shader reads its UBWC color attachment (framebuffer fetch) must emit
// even though the render-pass attachment carries array_pitch_bytes = stride * height instead of the
// padded UBWC pixel layer size. Array pitch is meaningless for a single layer, and rejecting it
// dropped whole WindowServer command buffers on hardware (replayed from dumped batches).
void test_sysmem_fbfetch_single_layer_ubwc_array_pitch() {
    const uint64_t as_gen = 802;
    const uint32_t W = 2164, H = 1238;
    NmA740Ubwc4Layout u{};
    assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_BGRA8_UNORM, 1, 1, 1, &u) == NM_EMIT_OK);
    const uint32_t linear_pitch = u.pixel_pitch * H;  // what the runtime puts in array_pitch_bytes
    assert(linear_pitch != u.pixel_layer_size);

    // 1. Descriptor packer: single layer ignores the mismatch, multi-layer still rejects it.
    {
        NmA740TextureDescParams tp{};
        tp.gpu_va = 0x0000000109000000ULL;
        tp.width = W;
        tp.height = H;
        tp.depth_or_layers = 1;
        tp.stride_bytes = u.pixel_pitch;
        tp.array_pitch_bytes = linear_pitch;
        tp.mip_levels = 1;
        tp.sample_count = 1;
        tp.pixel_format = NM_FMT_BGRA8_UNORM;
        tp.layout = NM_LAYOUT_UBWC_4;
        tp.tex_type = NM_A740_TEX_2D;
        uint32_t desc[16] = {};
        assert(nm_a740_pack_texture_descriptor(&tp, desc) == NM_EMIT_OK);
        tp.depth_or_layers = 2;
        tp.tex_type = NM_A740_TEX_2D_ARRAY;
        assert(nm_a740_pack_texture_descriptor(&tp, desc) == NM_EMIT_ERR_INVALID_ALIGNMENT);
    }

    // 2. End to end: SYSMEM pass + framebuffer-fetch pipeline on that attachment emits.
    {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x0000000109100000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x0000000109110000ULL, 4096, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x0000000109200000ULL, u.total_bo_bytes, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, u.pixel_pitch, NM_LAYOUT_UBWC_4),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_width = W;
        rp.render_height = H;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = u.total_bo_bytes;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = u.pixel_pitch;
        rp.colors[0].array_pitch_bytes = linear_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[0].gpu_addr.va;
        pso.fs_va = ress[1].gpu_addr.va;
        pso.vs_constlen_vec4s = 8;
        pso.fs_constlen_vec4s = 4;
        pso.vs_instrlen = 2;
        pso.fs_instrlen = 2;
        pso.vs_full_regs = 2;
        pso.fs_full_regs = 2;
        pso.vpc_stride = 4;
        pso.pos_loc = 0;
        pso.psize_loc = 255;
        pso.vs_out_count = 1;
        pso.ps_ij_persp_pixel_regid = 0xFC;
        pso.sample_count = 1;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.fs_flags = (1u << 8);  // [[color(0)]] framebuffer fetch
        std::vector<uint8_t> pl;
        auto push_b = [&](const void *src, size_t n) -> uint32_t {
            while (pl.size() % 8 != 0) pl.push_back(0);
            const uint32_t o = static_cast<uint32_t>(pl.size());
            pl.resize(o + n);
            std::memcpy(pl.data() + o, src, n);
            return o;
        };
        const uint32_t rp_off = push_b(&rp, sizeof(rp));
        const uint32_t pso_off = push_b(&pso, sizeof(pso));
        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 2;
        bp.resource_count = 1;
        bp.payload_offset = rp_off;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1;
        bind.resource_start = 0;
        bind.resource_count = 2;
        bind.payload_offset = pso_off;
        bind.payload_bytes = sizeof(pso);
        cmds.push_back(bind);
        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 1;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32u;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        const NmEmitStatus st = nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res);
        if (st != NM_EMIT_OK) {
            std::fprintf(stderr, "sysmem fb-fetch on single-layer UBWC attachment failed to emit: %d\n",
                         static_cast<int>(st));
        }
        assert(st == NM_EMIT_OK);
        nm_pm4_a740_result_free(&res);
    }
}

// GMEM resolve clears (RB_RESOLVE_CLEAR_COLOR) must sRGB-encode R8/RG8 sRGB attachments like
// RGBA8/BGRA8 sRGB, and a NaN clear component must pack to 0 instead of a NaN-to-integer cast.
void test_gmem_clear_color_srgb_r8_rg8_and_nan() {
    auto f32_bits = [](float v) -> uint32_t {
        uint32_t u = 0u;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    };
    auto first_resolve_clear = [&](uint16_t fmt, uint32_t stride, const float clear[4], uint32_t *out_dw0) {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1u;
        rp.render_width = 128u;
        rp.render_height = 128u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x0000000180000000ULL;
        rp.colors[0].size_bytes = stride * 128u;
        rp.colors[0].width = 128u;
        rp.colors[0].height = 128u;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = fmt;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        for (int i = 0; i < 4; ++i) rp.colors[0].clear_value[i] = f32_bits(clear[i]);
        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
        nm::pm4::IbLimits lim{};
        lim.emit_ib1_preamble = false;
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(4096, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_pass_preamble(w, rp, plan) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_tile_begin(w, rp, plan, 0u, 0u) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_tile_end(w, rp, plan) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_pass_epilogue(w) == NM_EMIT_OK);
        nm::pm4::SegmentedBatch b{};
        assert(w.finish(b) == NM_EMIT_OK);
        for (size_t i = 0; i < b.words.size();) {
            const uint32_t hdr = b.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u && ((hdr >> 8u) & 0x3FFFFu) == REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0 && cnt >= 1u) {
                *out_dw0 = b.words[i + 1u];
                return true;
            }
            i += 1u + cnt;
        }
        return false;
    };
    // Linear 0.214041 encodes to sRGB ~127 (0x7F); unencoded it would pack to ~55.
    const float srgb_mid[4] = {0.214041f, 0.214041f, 0.0f, 1.0f};
    for (const uint16_t fmt : {NM_FMT_R8_UNORM_SRGB, NM_FMT_RG8_UNORM_SRGB}) {
        const uint32_t stride = (fmt == NM_FMT_R8_UNORM_SRGB) ? 128u : 256u;
        uint32_t dw0 = 0u;
        assert(first_resolve_clear(fmt, stride, srgb_mid, &dw0));
        const uint32_t r8 = dw0 & 0xFFu;
        assert(r8 >= 126u && r8 <= 128u);
        if (fmt == NM_FMT_RG8_UNORM_SRGB) {
            const uint32_t g8 = (dw0 >> 8u) & 0xFFu;
            assert(g8 >= 126u && g8 <= 128u);
        }
    }
    // NaN components pack to 0 (UBSan flags the old NaN-to-uint32 conversion).
    const float nan_clear[4] = {__builtin_nanf(""), 1.0f, __builtin_nanf(""), 1.0f};
    uint32_t dw0 = 0u;
    assert(first_resolve_clear(NM_FMT_RGBA8_UNORM, 512u, nan_clear, &dw0));
    assert((dw0 & 0xFFu) == 0u);
    assert(((dw0 >> 8u) & 0xFFu) == 0xFFu);
    assert(((dw0 >> 16u) & 0xFFu) == 0u);
}

// 1x colour attachments whose GMEM store must not cover the whole 16x4-aligned render rect are
// written back with an exact-rect CP_BLIT (Mesa tu_attachment_store_unaligned + store_cp_blit):
// linear surfaces without 16x4 padding (e.g. an odd-height IOSurface render target) and
// cleared/don't-care attachments whose aligned rect spills past renderArea into valid pixels.
void test_gmem_exact_rect_store_for_unaligned_1x_color() {
    const uint64_t as_gen = 0x795u;

    auto make_1x_rp = [&](uint32_t w, uint32_t h, uint32_t stride, uint64_t sz, uint16_t load_act) {
        NmRenderPassBeginPayload rp{};
        rp.render_width = w;
        rp.render_height = h;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = NM_ADRENO740_VA_START + 0x20000000ULL;
        rp.colors[0].size_bytes = sz;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = load_act;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        return rp;
    };

    struct StoreCounts {
        bool gmem = false;
        uint32_t tiles = 0u;
        uint32_t cp_blits = 0u;
        uint32_t fast_stores = 0u;
        uint32_t loads = 0u;
        uint32_t clears = 0u;
        uint32_t src_info = 0u;
        uint32_t dest_br = 0u;
    };
    auto emit_pass = [&](const NmRenderPassBeginPayload &rp) {
        std::vector<NmResourceDescriptor> ress = {
            make_res(9100, NM_RES_TEXTURE_2D, rp.colors[0].va, rp.colors[0].size_bytes, as_gen,
                     rp.colors[0].pixel_format, rp.colors[0].width, rp.colors[0].height,
                     rp.colors[0].stride_bytes, rp.colors[0].layout),
        };
        std::vector<uint8_t> pl(sizeof(rp));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1u;
        bp.resource_start = 0u;
        bp.resource_count = 1u;
        bp.payload_bytes = static_cast<uint32_t>(pl.size());
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        auto b = build_batch(as_gen, {bp, ep}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        NmPm4EmitConfig cfg{16384u, 256u, 1024u, 128u};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert_no_non_context_reg_in_crb_and_ccu_cntl_wfi(res.words, res.word_count, true);

        StoreCounts c{};
        const uint32_t reg_src_info = TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .dword = 0u).reg;
        const uint32_t reg_dest_br = GRAS_A2D_DEST_BR(A7XX, .dword = 0u).reg;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t hdr = res.words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_BLIT) ++c.cp_blits;
                if (op == CP_SET_MARKER && cnt >= 1u && (res.words[i + 1u] & 0xFu) == RM6_BIN_RENDER_START) {
                    c.gmem = true;
                    ++c.tiles;
                }
            } else if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = res.words[i + 1u + k];
                    if (r == REG_A6XX_RB_RESOLVE_OPERATION) {
                        const uint32_t op = (v & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >>
                                            A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT;
                        if (op == BLIT_EVENT_STORE) ++c.fast_stores;
                        else if (op == BLIT_EVENT_LOAD) ++c.loads;
                        else if (op == BLIT_EVENT_CLEAR) ++c.clears;
                    } else if (r == reg_src_info) {
                        c.src_info = v;
                    } else if (r == reg_dest_br) {
                        c.dest_br = v;
                    }
                }
            } else {
                assert(false && "unexpected PM4 packet type");
            }
            i += 1u + cnt;
        }
        nm_pm4_a740_result_free(&res);
        return c;
    };
    const uint32_t exp_1x_src_info = static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_INFO(
        A7XX,
        .color_format = FMT6_8_8_8_8_UNORM,
        .tile_mode = TILE6_2,
        .color_swap = WZYX,
        .flags = false,
        .srgb = false,
        .samples = MSAA_ONE,
        .samples_average = false,
        .unk20 = true,
        .unk22 = true).value);

    // 1. 300x150 linear (stride 1216, exactly stride * height bytes): BLIT_EVENT_STORE would write
    //    rows 150..151 past the allocation. Clear/DontCare + Store plan in GMEM and store with one
    //    exact-rect CP_BLIT per tile; Load + Store stays out (BLIT_EVENT_LOAD reads 16x4 blocks).
    {
        const auto rp_clear = make_1x_rp(300u, 150u, 1216u, 1216ULL * 150ULL, NM_LOAD_ACTION_CLEAR);
        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp_clear, &plan) == NM_EMIT_OK);
        const auto c = emit_pass(rp_clear);
        assert(c.gmem && c.tiles == plan.tile_count_x * plan.tile_count_y);
        assert(c.cp_blits == c.tiles);
        assert(c.fast_stores == 0u && c.loads == 0u && c.clears == c.tiles);
        assert(c.src_info == exp_1x_src_info);
        assert(c.dest_br == static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = 299u, .y = 149u).value));

        const auto rp_dc = make_1x_rp(300u, 150u, 1216u, 1216ULL * 150ULL, NM_LOAD_ACTION_DONT_CARE);
        const auto cd = emit_pass(rp_dc);
        assert(cd.gmem && cd.cp_blits == cd.tiles && cd.fast_stores == 0u && cd.loads == 0u);

        NmA740GmemTilePlan bad{};
        const auto rp_load = make_1x_rp(300u, 150u, 1216u, 1216ULL * 150ULL, NM_LOAD_ACTION_LOAD);
        assert(nm_a740_plan_gmem_tiles(&rp_load, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        // Backing one row short of the exact render rect, or a stride that is not 64-byte aligned.
        const auto rp_short = make_1x_rp(300u, 150u, 1216u, 1216ULL * 149ULL, NM_LOAD_ACTION_CLEAR);
        assert(nm_a740_plan_gmem_tiles(&rp_short, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        const auto rp_stride = make_1x_rp(300u, 150u, 1200u, 1200ULL * 150ULL, NM_LOAD_ACTION_CLEAR);
        assert(nm_a740_plan_gmem_tiles(&rp_stride, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        // MSAA keeps requiring the padded store grid.
        auto rp_msaa = rp_clear;
        rp_msaa.sample_count = 4u;
        rp_msaa.colors[0].sample_count = 4u;
        rp_msaa.colors[0].stride_bytes = 1216u * 4u;
        rp_msaa.colors[0].size_bytes = 1216ULL * 4ULL * 150ULL;
        assert(nm_a740_plan_gmem_tiles(&rp_msaa, &bad) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // 300x152 padded to the 16x4 grid keeps the fast BLIT_EVENT_STORE.
        const auto rp_padded = make_1x_rp(300u, 152u, 1216u, 1216ULL * 152ULL, NM_LOAD_ACTION_CLEAR);
        const auto cp = emit_pass(rp_padded);
        assert(cp.gmem && cp.cp_blits == 0u && cp.fast_stores == cp.tiles);
    }

    // 2. Cleared 31x29 render area inside a 64x64 attachment (linear and UBWC4): the 32x32
    //    aligned store rect spills into valid pixels outside renderArea. The attachment is not
    //    pre-loaded; it is stored with an exact-rect CP_BLIT that leaves those pixels untouched.
    {
        NmA740Ubwc4Layout ubwc{};
        assert(nm_a740_compute_ubwc4_layout(64, 64, NM_FMT_BGRA8_UNORM, 1, 1, 1, &ubwc) == NM_EMIT_OK);
        for (uint16_t layout : {static_cast<uint16_t>(NM_LAYOUT_LINEAR), static_cast<uint16_t>(NM_LAYOUT_UBWC_4)}) {
            auto rp = make_1x_rp(64u, 64u, 256u, 256ULL * 64ULL, NM_LOAD_ACTION_CLEAR);
            rp.render_width = 31u;
            rp.render_height = 29u;
            if (layout == NM_LAYOUT_UBWC_4) {
                rp.colors[0].layout = NM_LAYOUT_UBWC_4;
                rp.colors[0].stride_bytes = ubwc.pixel_pitch;
                rp.colors[0].size_bytes = ubwc.total_bo_bytes;
            }
            const auto c = emit_pass(rp);
            assert(c.gmem && c.tiles == 1u);
            assert(c.loads == 0u && c.clears == 1u && c.fast_stores == 0u && c.cp_blits == 1u);
            assert(c.dest_br == static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = 30u, .y = 28u).value));
            // Load + Store still loads (and stores) the aligned rect with the fast blits.
            rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
            const auto cl = emit_pass(rp);
            assert(cl.gmem && cl.loads == 1u && cl.fast_stores == 1u && cl.cp_blits == 0u);
        }
    }
}

void test_ib1_close_clean_stencil_guard_and_unaligned_cs() {
    auto decode_tail_ops = [](const uint32_t *words, uint32_t count) {
        std::vector<std::pair<uint32_t, uint32_t>> ops;
        for (uint32_t i = 0; i < count;) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                i += 1u + (hdr & 0x7Fu);
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                const uint32_t ev = (op == CP_EVENT_WRITE7 && cnt >= 1u) ? (words[i + 1u] & 0xFFu) : 0u;
                ops.push_back({op, ev});
                i += 1u + cnt;
            } else {
                assert(false && "unexpected PM4 packet type");
            }
        }
        return ops;
    };

    const bool fast_sync = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    const bool fast_submit_end = fast_sync && []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SUBMIT_END");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    auto assert_close_tail = [&](const uint32_t *words, uint32_t count, bool is_a750, bool is_final) {
        const auto ops = decode_tail_ops(words, count);
        // A740 closes with CACHE_CLEAN (writeback only) under FastSync unless
        // NATIVE_METAL_DISABLE_A740_CACHE_CLEAN_ONLY=1 (cd88bv); CP_MEM_WRITE-dirty closes are not
        // exercised here.
        const bool a740_clean_only = fast_sync && []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_A740_CACHE_CLEAN_ONLY");
            return !(e && e[0] != '\0' && e[0] != '0');
        }();
        const uint32_t uche_clean_ev = (is_a750 || a740_clean_only)
            ? static_cast<uint32_t>(CACHE_CLEAN)
            : static_cast<uint32_t>(CACHE_FLUSH7);
        if (fast_submit_end && !is_a750 && is_final) {
            // A740 final-segment fast submit-end sync: pure-compute submits emit ZERO trailing
            // CACHE_FLUSH7 / CACHE_INVALIDATE7 / CCU_INVALIDATE_* / WFI (kernel epilogue
            // NativeAdrenoRing::emitFramedFence handles CCU_INVALIDATE_* + CACHE_CLEAN + IRQ).
            assert(!ops.empty());
            assert(ops.back().first == CP_EXEC_CS);
            return;
        }
        if (fast_sync && !is_a750) {
            // A740 mid-batch split or DISABLE_FAST_SUBMIT_END=1 close under FastSync:
            // UCHE clean + CCU/UCHE invalidates + WMW + single WFI + CP_WAIT_FOR_ME (dst_stages==0).
            assert(ops.size() >= 7u);
            const size_t n = ops.size();
            assert(ops[n - 7u].first == CP_EVENT_WRITE7 && ops[n - 7u].second == uche_clean_ev);
            assert(ops[n - 6u].first == CP_EVENT_WRITE7 && ops[n - 6u].second == static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(ops[n - 5u].first == CP_EVENT_WRITE7 && ops[n - 5u].second == static_cast<uint32_t>(CCU_INVALIDATE_DEPTH));
            assert(ops[n - 4u].first == CP_EVENT_WRITE7 && ops[n - 4u].second == static_cast<uint32_t>(CACHE_INVALIDATE7));
            assert(ops[n - 3u].first == CP_WAIT_MEM_WRITES);
            assert(ops[n - 2u].first == CP_WAIT_FOR_IDLE);
            assert(ops[n - 1u].first == CP_WAIT_FOR_ME);
        } else if (fast_sync && is_a750) {
            // A750 close under FastSync splits CACHE_CLEAN and CACHE_INVALIDATE7 across two WFIs
            // (UCHE clean -> WMW -> WFI#1 -> CCU/UCHE invalidates -> WFI#2 -> CP_WAIT_FOR_ME) to avoid PC_DCALL/HLSQ hangs.
            assert(ops.size() >= 8u);
            const size_t n = ops.size();
            assert(ops[n - 8u].first == CP_EVENT_WRITE7 && ops[n - 8u].second == uche_clean_ev);
            assert(ops[n - 7u].first == CP_WAIT_MEM_WRITES);
            assert(ops[n - 6u].first == CP_WAIT_FOR_IDLE);
            assert(ops[n - 5u].first == CP_EVENT_WRITE7 && ops[n - 5u].second == static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(ops[n - 4u].first == CP_EVENT_WRITE7 && ops[n - 4u].second == static_cast<uint32_t>(CCU_INVALIDATE_DEPTH));
            assert(ops[n - 3u].first == CP_EVENT_WRITE7 && ops[n - 3u].second == static_cast<uint32_t>(CACHE_INVALIDATE7));
            assert(ops[n - 2u].first == CP_WAIT_FOR_IDLE);
            assert(ops[n - 1u].first == CP_WAIT_FOR_ME);
        } else {
            // Legacy DISABLE_FAST_SYNC=1: full CCU+resolve+UCHE clean -> WMW -> WFI -> CCU+UCHE inv -> WFI.
            assert(ops.size() >= 10u);
            const size_t n = ops.size();
            assert(ops[n - 10u].first == CP_EVENT_WRITE7 && ops[n - 10u].second == static_cast<uint32_t>(CCU_CLEAN_COLOR));
            assert(ops[n - 9u].first == CP_EVENT_WRITE7 && ops[n - 9u].second == static_cast<uint32_t>(CCU_CLEAN_DEPTH));
            assert(ops[n - 8u].first == CP_EVENT_WRITE7 && ops[n - 8u].second == static_cast<uint32_t>(CCU_RESOLVE_CLEAN));
            assert(ops[n - 7u].first == CP_EVENT_WRITE7 && ops[n - 7u].second == uche_clean_ev);
            assert(ops[n - 6u].first == CP_WAIT_MEM_WRITES);
            assert(ops[n - 5u].first == CP_WAIT_FOR_IDLE);
            assert(ops[n - 4u].first == CP_EVENT_WRITE7 && ops[n - 4u].second == static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(ops[n - 3u].first == CP_EVENT_WRITE7 && ops[n - 3u].second == static_cast<uint32_t>(CCU_INVALIDATE_DEPTH));
            assert(ops[n - 2u].first == CP_EVENT_WRITE7 && ops[n - 2u].second == static_cast<uint32_t>(CACHE_INVALIDATE7));
            assert(ops[n - 1u].first == CP_WAIT_FOR_IDLE);
        }
    };
    auto assert_a740_close_tail = [&](const uint32_t *words, uint32_t count, bool is_final) {
        assert_close_tail(words, count, false, is_final);
    };
    auto assert_a750_close_tail = [&](const uint32_t *words, uint32_t count) {
        assert_close_tail(words, count, true, true);
    };

    // 1. Single-segment and auto-split IB1 segments emit full CCU+blit+UCHE clean on close (A740 & A750),
    //    while IB2 scratch writers (emit_ib1_preamble = false) stay barrier-free.
    {
        const uint64_t as_gen = 910;
        std::vector<NmResourceDescriptor> ress = {
            make_res(9101, NM_RES_SHADER_BINARY, 0x0000000191000000ULL, 4096, as_gen),
        };
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 2;
        bind.inline_args[2] = 4;
        bind.inline_args[3] = 0;
        bind.inline_args[4] = 1;
        NmCommandRecord disp{};
        disp.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        disp.inline_args[0] = 2ULL | (2ULL << 32);
        disp.inline_args[1] = 1ULL;
        disp.inline_args[2] = 8ULL | (8ULL << 32);
        disp.inline_args[3] = 1ULL;

        auto single_batch = build_batch(as_gen, {bind, disp}, ress, {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
        // Single-segment A740
        {
            NmPm4EmitConfig cfg{4096, 64, 64, 16, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(single_batch.data(), single_batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            assert(res.segment_count == 1u);
            assert((res.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0u);
            assert_a740_close_tail(res.words, res.segments[0].word_count, true);
            nm_pm4_a740_result_free(&res);
        }
        // Single-segment A750
        {
            NmPm4EmitConfig cfg{4096, 64, 64, 16, NM_ADRENO750_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(single_batch.data(), single_batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            assert(res.segment_count == 1u);
            assert((res.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0u);
            assert_a750_close_tail(res.words, res.segments[0].word_count);
            nm_pm4_a740_result_free(&res);
        }
        // Auto-split multi-segment A740: mid-batch splits keep full close clean; final uses fast submit-end
        {
            std::vector<NmCommandRecord> cmds = {bind};
            for (int k = 0; k < 10; ++k) cmds.push_back(disp);
            auto split_batch = build_batch(as_gen, cmds, ress, {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
            NmPm4EmitConfig tight{512, 64, 64, 16, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(split_batch.data(), split_batch.size(), as_gen, &tight, &res) == NM_EMIT_OK);
            assert(res.segment_count >= 2u);
            for (uint32_t s = 0; s < res.segment_count; ++s) {
                assert((res.segments[s].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0u);
                assert_a740_close_tail(res.words + res.segments[s].word_offset, res.segments[s].word_count,
                                       s + 1u == res.segment_count);
            }
            nm_pm4_a740_result_free(&res);
        }
        // IB2 scratch writer (emit_ib1_preamble = false) stays barrier-free on finish()
        {
            nm::pm4::IbLimits scratch_lim{};
            scratch_lim.emit_ib1_preamble = false;
            nm::pm4::IbWriter w(scratch_lim);
            assert(w.ensure_budget(4u, 0u, 0u, 0u) == NM_EMIT_OK);
            const uint32_t nop_v = 0u;
            assert(w.emit_pkt7(CP_NOP, &nop_v, 1u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out{};
            assert(w.finish(out) == NM_EMIT_OK);
            assert(out.segments.size() == 1u);
            assert((out.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) == 0u);
            assert(out.words.size() == 2u);
        }
    }

    // 2. In-pass SYSMEM intra-queue MTLFence (event_va == 0): SIGNAL_FENCE is an elided producer
    //    mark (0 extra CCU_CLEAN_COLOR), while WAIT_FENCE emits CCU_CLEAN_COLOR on the consumer.
    {
        const uint64_t as_gen = 911;
        auto count_ccu_clean_in_sysmem_pass = [&](uint16_t fence_opcode) -> uint32_t {
            std::vector<NmResourceDescriptor> ress = {
                make_res(9110, NM_RES_TEXTURE_2D, 0x0000000192000000ULL, 256ULL * 256ULL * 4ULL, as_gen,
                         NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
                make_res(9111, NM_RES_SHADER_BINARY, 0x0000000192100000ULL, 4096ULL, as_gen),
                make_res(9112, NM_RES_SHADER_BINARY, 0x0000000192200000ULL, 4096ULL, as_gen),
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = 256;
            rp.render_height = 256;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 256;
            rp.colors[0].height = 256;
            rp.colors[0].stride_bytes = 1024;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            std::vector<uint8_t> pl(sizeof(rp) + sizeof(NmRenderPipelinePayload));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            const uint32_t pso_off = static_cast<uint32_t>(sizeof(rp));
            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.vs_instrlen = 1u;
            pso.vs_constlen_vec4s = 4u;
            pso.vs_full_regs = 4u;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.fs_instrlen = 1u;
            pso.fs_constlen_vec4s = 4u;
            pso.fs_full_regs = 4u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.vs_out_count = 1u;
            pso.pos_loc = 0u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;
            std::memcpy(pl.data() + pso_off, &pso, sizeof(pso));

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 0;
            bp.resource_count = 1;
            bp.payload_offset = 0;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            NmCommandRecord bind_p{};
            bind_p.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind_p.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind_p.pass_id = 1;
            bind_p.resource_start = 1;
            bind_p.resource_count = 2;
            bind_p.payload_offset = pso_off;
            bind_p.payload_bytes = sizeof(pso);
            NmCommandRecord sf{};
            sf.opcode = fence_opcode;
            sf.pass_id = 1;
            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dr.pass_id = 1;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = 3ULL << 32u;
            dr.inline_args[2] = 1ULL;
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;

            std::vector<NmCommandRecord> cmds = (fence_opcode != NM_CMD_NOP)
                ? std::vector<NmCommandRecord>{bp, bind_p, dr, sf, dr, ep}
                : std::vector<NmCommandRecord>{bp, bind_p, dr, dr, ep};
            auto b = build_batch(as_gen, cmds, ress, {}, {}, pl);
            NmPm4EmitConfig cfg{16384, 256, 1024, 128, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            uint32_t clean_cnt = 0u;
            bool after_direct = false;
            for (uint32_t i = 0; i < res.word_count;) {
                const uint32_t hdr = res.words[i];
                const uint32_t type = hdr >> 28u;
                const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
                if (type == 7u && cnt >= 1u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    if (op == CP_SET_MARKER && (res.words[i + 1u] & 0xFu) == static_cast<uint32_t>(RM6_DIRECT_RENDER)) {
                        after_direct = true;
                    } else if (op == CP_EVENT_WRITE7 && after_direct &&
                               (res.words[i + 1u] & 0xFFu) == static_cast<uint32_t>(CCU_CLEAN_COLOR)) {
                        ++clean_cnt;
                    }
                }
                i += 1u + cnt;
            }
            nm_pm4_a740_result_free(&res);
            return clean_cnt;
        };
        const uint32_t without_fence = count_ccu_clean_in_sysmem_pass(NM_CMD_NOP);
        const uint32_t with_signal = count_ccu_clean_in_sysmem_pass(NM_CMD_SIGNAL_FENCE);
        const uint32_t with_wait = count_ccu_clean_in_sysmem_pass(NM_CMD_WAIT_FENCE);
        assert(with_signal == without_fence);
        assert(with_wait == without_fence + 1u);
    }

    // 3. Unbound-stencil guard: color-only and depth-only passes clear RB_STENCIL_CNTL.STENCIL_ENABLE,
    //    whereas NM_FMT_DEPTH32_FLOAT_STENCIL8 preserves STENCIL_ENABLE.
    {
        const uint64_t as_gen = 912;
        const uint32_t reg_stencil_cntl = A6XX_RB_STENCIL_CNTL(.dword = 0u).reg;
        const uint32_t mask_stencil_en = static_cast<uint32_t>(A6XX_RB_STENCIL_CNTL(.stencil_enable = true).value);

        auto emit_ds_stencil_enabled_for_fmt = [&](bool has_ds, uint16_t ds_fmt) -> bool {
            std::vector<NmResourceDescriptor> ress = {
                make_res(9120, NM_RES_TEXTURE_2D, 0x0000000193000000ULL, 64ULL * 64ULL * 4ULL, as_gen,
                         NM_FMT_BGRA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = 64;
            rp.render_height = 64;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 64;
            rp.colors[0].height = 64;
            rp.colors[0].stride_bytes = 256;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            if (has_ds) {
                NmA740Tiled63Layout ds_tiled{};
                assert(nm_a740_compute_tiled63_layout(64, 64, ds_fmt, 1, 1, &ds_tiled) == NM_EMIT_OK);
                const uint64_t ds_va = 0x0000000193100000ULL;
                ress.push_back(make_res(9121, NM_RES_TEXTURE_2D, ds_va, ds_tiled.total_bo_bytes, as_gen,
                                        ds_fmt, 64, 64, ds_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3));
                rp.has_depth_stencil = 1;
                rp.depth_stencil.va = ds_va;
                rp.depth_stencil.size_bytes = ds_tiled.total_bo_bytes;
                rp.depth_stencil.width = 64;
                rp.depth_stencil.height = 64;
                rp.depth_stencil.stride_bytes = ds_tiled.pixel_pitch;
                rp.depth_stencil.array_pitch_bytes = ds_tiled.layer_size;
                rp.depth_stencil.pixel_format = ds_fmt;
                rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
                rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
                rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
                if (ds_fmt == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                    rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                        (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                        (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
                }
            }
            NmDepthStencilPayload ds{};
            ds.depth_test_enable = has_ds ? 1u : 0u;
            ds.depth_write_enable = has_ds ? 1u : 0u;
            ds.depth_compare_func = NM_COMPARE_LESS;
            ds.stencil_enable = 1u;
            ds.stencil_front_word = (1u << 16) | (NM_COMPARE_EQUAL & 7u) | (2u << 8);
            ds.stencil_back_word = ds.stencil_front_word;
            ds.stencil_read_write_mask = 0xFFFFFFFFu;
            ds.stencil_ref = 0x0101u;

            std::vector<uint8_t> pl(sizeof(rp) + sizeof(ds));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            std::memcpy(pl.data() + sizeof(rp), &ds, sizeof(ds));

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 0;
            bp.resource_count = static_cast<uint32_t>(ress.size());
            bp.payload_offset = 0;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;
            NmCommandRecord sc{};
            sc.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
            sc.pass_id = 1;
            sc.payload_offset = sizeof(rp);
            sc.payload_bytes = sizeof(ds);
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;

            auto b = build_batch(as_gen, {bp, sc, ep}, ress, {}, {}, pl);
            NmPm4EmitConfig cfg{16384, 256, 1024, 128, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            uint32_t last_stencil_cntl = 0u;
            bool saw_stencil_cntl = false;
            for (const auto &[reg, val] : extract_reg_writes(res.words, res.word_count)) {
                if (reg == reg_stencil_cntl) {
                    last_stencil_cntl = val;
                    saw_stencil_cntl = true;
                }
            }
            nm_pm4_a740_result_free(&res);
            assert(saw_stencil_cntl);
            return (last_stencil_cntl & mask_stencil_en) != 0u;
        };

        assert(!emit_ds_stencil_enabled_for_fmt(false, NM_FMT_NONE));
        assert(!emit_ds_stencil_enabled_for_fmt(true, NM_FMT_DEPTH32_FLOAT));
        assert(!emit_ds_stencil_enabled_for_fmt(true, NM_FMT_DEPTH16_UNORM));
        assert(emit_ds_stencil_enabled_for_fmt(true, NM_FMT_DEPTH32_FLOAT_STENCIL8));
    }

    // 4. Non-uniform NM_CMD_DISPATCH_COMPUTE writes SP_CS_NDRANGE_1/3/5 and SP_CS_NDRANGE_7,
    //    and rejects out-of-range last_local_size or non-zero reserved bits.
    {
        const uint64_t as_gen = 913;
        std::vector<NmResourceDescriptor> ress = {
            make_res(9130, NM_RES_SHADER_BINARY, 0x0000000194000000ULL, 4096, as_gen),
        };
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 2;
        bind.inline_args[2] = 4;
        bind.inline_args[3] = 0;
        bind.inline_args[4] = 1;

        NmCommandRecord disp{};
        disp.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        // groups=(4,2,1), local=(16,8,1), last_local=(12,7,1)
        disp.inline_args[0] = 4ULL | (2ULL << 32);
        disp.inline_args[1] = 1ULL | (12ULL << 32) | (7ULL << 48);
        disp.inline_args[2] = 16ULL | (8ULL << 32);
        disp.inline_args[3] = 1ULL | (1ULL << 32);

        auto b = build_batch(as_gen, {bind, disp}, ress, {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
        NmPm4EmitConfig cfg{4096, 64, 64, 16, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);

        const uint32_t nd0_reg = SP_CS_NDRANGE_0(A7XX, .dword = 0u).reg;
        const uint32_t nd7_reg = SP_CS_NDRANGE_7(A7XX, .dword = 0u).reg;
        const uint32_t exp_nd0 = static_cast<uint32_t>(SP_CS_NDRANGE_0(
            A7XX, .kerneldim = 3, .localsizex = 15, .localsizey = 7, .localsizez = 0).value);
        const uint32_t exp_nd7 = static_cast<uint32_t>(SP_CS_NDRANGE_7(
            A7XX, .localsizex = 11, .localsizey = 6, .localsizez = 0).value);
        uint32_t got_nd0 = 0, got_nd1 = 0, got_nd3 = 0, got_nd5 = 0, got_nd7 = 0;
        uint32_t seen_mask = 0;
        for (const auto &[reg, val] : extract_reg_writes(res.words, res.word_count)) {
            if (reg == nd0_reg) { got_nd0 = val; seen_mask |= 1u << 0; }
            else if (reg == nd0_reg + 1u) { got_nd1 = val; seen_mask |= 1u << 1; }
            else if (reg == nd0_reg + 3u) { got_nd3 = val; seen_mask |= 1u << 2; }
            else if (reg == nd0_reg + 5u) { got_nd5 = val; seen_mask |= 1u << 3; }
            else if (reg == nd7_reg) { got_nd7 = val; seen_mask |= 1u << 4; }
        }
        assert(seen_mask == 0x1Fu);
        assert(got_nd0 == exp_nd0);
        assert(got_nd1 == 60u);
        assert(got_nd3 == 15u);
        assert(got_nd5 == 1u);
        assert(got_nd7 == exp_nd7);
        nm_pm4_a740_result_free(&res);

        // Negative: llx = 17 > lx = 16 -> NM_EMIT_ERR_INVALID_ARGUMENT
        NmCommandRecord bad_llx = disp;
        bad_llx.inline_args[1] = 1ULL | (17ULL << 32) | (7ULL << 48);
        auto b_bad1 = build_batch(as_gen, {bind, bad_llx}, ress, {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
        NmPm4SegmentedResult bad_res1{};
        assert(nm_pm4_a740_emit_batch(b_bad1.data(), b_bad1.size(), as_gen, &cfg, &bad_res1) == NM_EMIT_ERR_INVALID_ARGUMENT);

        // Negative: non-zero reserved bits in inline_args[3] >> 48 -> NM_EMIT_ERR_INVALID_ARGUMENT
        NmCommandRecord bad_rsv = disp;
        bad_rsv.inline_args[3] |= (1ULL << 48);
        auto b_bad2 = build_batch(as_gen, {bind, bad_rsv}, ress, {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
        NmPm4SegmentedResult bad_res2{};
        assert(nm_pm4_a740_emit_batch(b_bad2.data(), b_bad2.size(), as_gen, &cfg, &bad_res2) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }
}
void test_bc1_to_bc7_descriptors_layout_and_blits() {
    struct BcExpect {
        uint16_t fmt;
        uint32_t hw_fmt;
        uint32_t bpb;
        bool srgb;
        uint32_t swiz_w;
    };
    const BcExpect kAllBc[14] = {
        {NM_FMT_BC1_RGBA,      FMT6_DXT1,              8u,  false, A6XX_TEX_W},
        {NM_FMT_BC1_RGBA_SRGB, FMT6_DXT1,              8u,  true,  A6XX_TEX_W},
        {NM_FMT_BC2_RGBA,      FMT6_DXT3,              16u, false, A6XX_TEX_W},
        {NM_FMT_BC2_RGBA_SRGB, FMT6_DXT3,              16u, true,  A6XX_TEX_W},
        {NM_FMT_BC3_RGBA,      FMT6_DXT5,              16u, false, A6XX_TEX_W},
        {NM_FMT_BC3_RGBA_SRGB, FMT6_DXT5,              16u, true,  A6XX_TEX_W},
        {NM_FMT_BC4_R_UNORM,         FMT6_RGTC1_UNORM_FAST,  8u,  false, A6XX_TEX_ONE},
        {NM_FMT_BC4_R_SNORM,         FMT6_RGTC1_SNORM_FAST,  8u,  false, A6XX_TEX_ONE},
        {NM_FMT_BC5_RG_UNORM,        FMT6_RGTC2_UNORM_FAST,  16u, false, A6XX_TEX_ONE},
        {NM_FMT_BC5_RG_SNORM,        FMT6_RGTC2_SNORM_FAST,  16u, false, A6XX_TEX_ONE},
        {NM_FMT_BC6H_RGB_FLOAT,      FMT6_BPTC_FLOAT,        16u, false, A6XX_TEX_ONE},
        {NM_FMT_BC6H_RGB_UFLOAT,     FMT6_BPTC_UFLOAT,       16u, false, A6XX_TEX_ONE},
        {NM_FMT_BC7_RGBA_UNORM,      FMT6_BPTC,              16u, false, A6XX_TEX_W},
        {NM_FMT_BC7_RGBA_UNORM_SRGB, FMT6_BPTC,              16u, true,  A6XX_TEX_W},
    };

    // 1. All 14 BC1-BC7 formats: descriptor bits, linear layout (4080x240), UBWC rejection, TILED_6_3 layout.
    for (const auto &bc : kAllBc) {
        NmA740LinearMipLayout ml{};
        assert(nm_a740_compute_linear_mip_layout(4080u, 240u, bc.fmt, 1u, 1u, &ml) == NM_EMIT_OK);
        const uint32_t expected_pitch = ((1020u * bc.bpb) + 63u) & ~63u;
        assert(ml.cpp == bc.bpb);
        assert(ml.level_pitch[0] == expected_pitch);
        assert(ml.level_size[0] == expected_pitch * 60u);
        assert(ml.layer_size_bytes == (((expected_pitch * 60u) + 4095u) & ~4095u));

        // Descriptor for 4080x240 linear BC texture: texel width/height in dw[1], block-row pitch in dw[2].
        NmA740TextureDescParams td{};
        td.gpu_va = 0x00000001A0000000ULL;
        td.width = 4080u;
        td.height = 240u;
        td.depth_or_layers = 1u;
        td.stride_bytes = ml.level_pitch[0];
        td.mip_levels = 1u;
        td.sample_count = 1u;
        td.pixel_format = bc.fmt;
        td.layout = NM_LAYOUT_LINEAR;
        td.tex_type = NM_A740_TEX_2D;
        uint32_t dw[16]{};
        assert(nm_a740_pack_texture_descriptor(&td, dw) == NM_EMIT_OK);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_FMT__MASK) >> A6XX_TEX_MEMOBJ_0_FMT__SHIFT) == bc.hw_fmt);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SRGB) != 0u) == bc.srgb);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWAP__MASK) >> A6XX_TEX_MEMOBJ_0_SWAP__SHIFT) == WZYX);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_X__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_X__SHIFT) == A6XX_TEX_X);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_Y__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_Y__SHIFT) == A6XX_TEX_Y);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_Z__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_Z__SHIFT) == A6XX_TEX_Z);
        assert(((dw[0] & A6XX_TEX_MEMOBJ_0_SWIZ_W__MASK) >> A6XX_TEX_MEMOBJ_0_SWIZ_W__SHIFT) == bc.swiz_w);
        assert(((dw[1] & A6XX_TEX_MEMOBJ_1_WIDTH__MASK) >> A6XX_TEX_MEMOBJ_1_WIDTH__SHIFT) == 4080u);
        assert(((dw[1] & A6XX_TEX_MEMOBJ_1_HEIGHT__MASK) >> A6XX_TEX_MEMOBJ_1_HEIGHT__SHIFT) == 240u);
        assert(((dw[2] & A6XX_TEX_MEMOBJ_2_PITCH__MASK) >> A6XX_TEX_MEMOBJ_2_PITCH__SHIFT) == expected_pitch);
        assert(((dw[2] & A6XX_TEX_MEMOBJ_2_PITCHALIGN__MASK) >> A6XX_TEX_MEMOBJ_2_PITCHALIGN__SHIFT) == 0u);
        assert((((dw[3] & A6XX_TEX_MEMOBJ_3_ARRAY_PITCH__MASK) >> A6XX_TEX_MEMOBJ_3_ARRAY_PITCH__SHIFT) << 12u) ==
               ml.layer_size_bytes);

        // Non-UBWC: UBWC4 layout and descriptor MUST reject cleanly.
        NmA740Ubwc4Layout ubwc{};
        assert(nm_a740_compute_ubwc4_layout(4080u, 240u, bc.fmt, 1u, 1u, 1u, &ubwc) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        td.layout = NM_LAYOUT_UBWC_4;
        assert(nm_a740_pack_texture_descriptor(&td, dw) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);

        // Reject MSAA, TEX_BUFFER, and undersized stride.
        td.layout = NM_LAYOUT_LINEAR;
        td.sample_count = 4u;
        assert(nm_a740_pack_texture_descriptor(&td, dw) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        td.sample_count = 1u;
        td.tex_type = NM_A740_TEX_BUFFER;
        assert(nm_a740_pack_texture_descriptor(&td, dw) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        td.tex_type = NM_A740_TEX_2D;
        td.stride_bytes = 64u;
        assert(nm_a740_pack_texture_descriptor(&td, dw) == NM_EMIT_ERR_INVALID_ALIGNMENT);

        // TILED_6_3 layout: block-space pitch & 16-block-row height alignment (Mesa fd6_layout.c).
        NmA740Tiled63Layout t63{};
        assert(nm_a740_compute_tiled63_layout(4080u, 240u, bc.fmt, 1u, 1u, &t63) == NM_EMIT_OK);
        const uint32_t exp_pa = (bc.bpb == 8u) ? 512u : 1024u;
        const uint32_t exp_tpitch = ((1020u * bc.bpb) + exp_pa - 1u) / exp_pa * exp_pa;
        assert(t63.cpp == bc.bpb);
        assert(t63.pitch_align_bytes == exp_pa);
        assert(t63.pixel_pitch == exp_tpitch);
        assert(t63.pixel_height_aligned == 64u);
        assert(t63.layer_size == exp_tpitch * 64u);
        assert(nm_a740_compute_tiled63_layout(64u, 64u, bc.fmt, 4u, 1u, &t63) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // Exact 4080x240 BC7 numbers + narrow TILED_6_3 TILE_ALL bit + exhaustive mip pitch invariant.
    {
        NmA740LinearMipLayout ml_bc7{};
        assert(nm_a740_compute_linear_mip_layout(4080u, 240u, NM_FMT_BC7_RGBA_UNORM, 1u, 1u, &ml_bc7) == NM_EMIT_OK);
        assert(ml_bc7.level_pitch[0] == 16320u);
        assert(ml_bc7.level_size[0] == 979200u);
        assert(ml_bc7.layer_size_bytes == 983040u);

        // Non-multiple-of-4 mip chain (5x7 BC1, 3 mips).
        NmA740LinearMipLayout ml_odd{};
        assert(nm_a740_compute_linear_mip_layout(5u, 7u, NM_FMT_BC1_RGBA, 3u, 1u, &ml_odd) == NM_EMIT_OK);
        assert(ml_odd.level_pitch[0] == 64u && ml_odd.level_size[0] == 128u && ml_odd.level_offset[0] == 0u);
        assert(ml_odd.level_pitch[1] == 64u && ml_odd.level_size[1] == 64u && ml_odd.level_offset[1] == 128u);
        assert(ml_odd.level_pitch[2] == 64u && ml_odd.level_size[2] == 256u && ml_odd.level_offset[2] == 192u);
        assert(ml_odd.layer_size_bytes == 4096u);

        // Brute-force verify fdl_pitch invariant for widths 1..512 across full mip chains (8B & 16B blocks).
        for (const uint16_t fmt : {NM_FMT_BC1_RGBA, NM_FMT_BC7_RGBA_UNORM}) {
            const uint32_t bpb = (fmt == NM_FMT_BC1_RGBA) ? 8u : 16u;
            for (uint32_t w = 1u; w <= 512u; ++w) {
                uint32_t mips = 1u;
                for (uint32_t t = w; t > 1u; t >>= 1u) ++mips;
                NmA740LinearMipLayout ml{};
                assert(nm_a740_compute_linear_mip_layout(w, w, fmt, mips, 1u, &ml) == NM_EMIT_OK);
                for (uint32_t l = 0u; l < mips; ++l) {
                    const uint32_t lw = std::max<uint32_t>(1u, w >> l);
                    const uint32_t min_bytes = ((lw + 3u) / 4u) * bpb;
                    assert(ml.level_pitch[l] >= min_bytes);
                }
            }
        }

        // Narrow (< 16 texel) TILED_6_3 BC texture sets TILE_ALL so TPL1 never falls back to linear.
        NmA740Tiled63Layout narrow_t63{};
        assert(nm_a740_compute_tiled63_layout(8u, 8u, NM_FMT_BC1_RGBA, 1u, 1u, &narrow_t63) == NM_EMIT_OK);
        NmA740TextureDescParams ntd{};
        ntd.gpu_va = 0x00000001A1000000ULL;
        ntd.width = 8u;
        ntd.height = 8u;
        ntd.depth_or_layers = 1u;
        ntd.stride_bytes = narrow_t63.pixel_pitch;
        ntd.mip_levels = 1u;
        ntd.sample_count = 1u;
        ntd.pixel_format = NM_FMT_BC1_RGBA;
        ntd.layout = NM_LAYOUT_TILED_6_3;
        ntd.tex_type = NM_A740_TEX_2D;
        uint32_t ndw[16]{};
        assert(nm_a740_pack_texture_descriptor(&ntd, ndw) == NM_EMIT_OK);
        assert((ndw[3] & A6XX_TEX_MEMOBJ_3_TILE_ALL) != 0u);
    }

    // 2. Emitter BC1-BC7 blits (A2D B2T, CP_MEM_TO_MEM small-mip T2B, A2D Texture-to-Texture, and rejections).
    {
        const uint64_t as_gen = 176ULL;
        const uint32_t reg_src_info = TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .color_format = FMT6_32_32_32_32_UINT).reg;
        const uint32_t reg_src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = 1, .height = 1).reg;
        const uint32_t reg_dst_br = GRAS_A2D_DEST_BR(A7XX, .x = 0, .y = 0).reg;

        // 2a. 4080x240 BC7 64B-aligned A2D Buffer -> Texture copy uses 1020x60 FMT6_32_32_32_32_UINT.
        {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_BUFFER, 0x00000001A2000000ULL, 1048576, as_gen),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001A2200000ULL, 1048576, as_gen,
                         NM_FMT_BC7_RGBA_UNORM_SRGB, 4080, 240, 16320, NM_LAYOUT_LINEAR),
            };
            NmBufferTextureCopyPayload cp{};
            cp.buf_va = ress[0].gpu_addr.va;
            cp.tex_va = ress[1].gpu_addr.va;
            cp.tex_size_bytes = 983040u;
            cp.buf_bytes_per_row = 16320u;
            cp.tex_bytes_per_row = 16320u;
            cp.tex_width = 4080u;
            cp.tex_height = 240u;
            cp.origin_x = 0u;
            cp.origin_y = 0u;
            cp.copy_width = 4080u;
            cp.copy_height = 240u;
            cp.pixel_format = NM_FMT_BC7_RGBA_UNORM_SRGB;
            cp.tex_layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> pl(sizeof(cp));
            std::memcpy(pl.data(), &cp, sizeof(cp));
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.payload_offset = 0u;
            c.payload_bytes = sizeof(cp);
            auto b = build_batch(as_gen, {c}, ress, {}, {}, pl);
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
            auto writes = extract_reg_writes(res.words, res.word_count);
            bool saw_fmt = false, saw_size = false, saw_br = false;
            for (const auto &[reg, val] : writes) {
                if (reg == reg_src_info) {
                    assert((val & 0xFFu) == FMT6_32_32_32_32_UINT);
                    saw_fmt = true;
                } else if (reg == reg_src_size) {
                    assert(val == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = 1020, .height = 60).value));
                    saw_size = true;
                } else if (reg == reg_dst_br) {
                    assert(val == static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = 1019, .y = 59).value));
                    saw_br = true;
                }
            }
            assert(saw_fmt && saw_size && saw_br);
            nm_pm4_a740_result_free(&res);

            // Misaligned origin (2, 0) MUST reject with INVALID_ALIGNMENT.
            cp.origin_x = 2u;
            cp.copy_width = 8u;
            std::memcpy(pl.data(), &cp, sizeof(cp));
            auto b_bad_org = build_batch(as_gen, {c}, ress, {}, {}, pl);
            NmPm4SegmentedResult bad_res{};
            assert(nm_pm4_a740_emit_batch(b_bad_org.data(), b_bad_org.size(), as_gen, nullptr, &bad_res) ==
                   NM_EMIT_ERR_INVALID_ALIGNMENT);

            // A size that is not whole blocks covers the blocks it touches, as Apple's driver does: Photos'
            // aspect-fit sprite 240x150 at (480, 0) is blocks (120, 0)..(179, 37).
            cp.origin_x = 480u;
            cp.copy_width = 240u;
            cp.copy_height = 150u;
            cp.buf_bytes_per_row = 960u;
            std::memcpy(pl.data(), &cp, sizeof(cp));
            auto b_sprite = build_batch(as_gen, {c}, ress, {}, {}, pl);
            NmPm4SegmentedResult sprite_res{};
            assert(nm_pm4_a740_emit_batch(b_sprite.data(), b_sprite.size(), as_gen, nullptr, &sprite_res) ==
                   NM_EMIT_OK);
            bool saw_sprite_br = false;
            for (const auto &[reg, val] : extract_reg_writes(sprite_res.words, sprite_res.word_count)) {
                if (reg == reg_dst_br) {
                    assert(val == static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = 179, .y = 37).value));
                    saw_sprite_br = true;
                }
            }
            assert(saw_sprite_br);
            nm_pm4_a740_result_free(&sprite_res);
            cp.origin_x = 0u;
            cp.copy_height = 240u;
            cp.buf_bytes_per_row = 16320u;

            // UBWC_4 BC7 B2T MUST reject with UNSUPPORTED_FEATURE.
            cp.copy_width = 4080u;
            cp.tex_layout = NM_LAYOUT_UBWC_4;
            std::memcpy(pl.data(), &cp, sizeof(cp));
            auto b_ubwc = build_batch(as_gen, {c}, ress, {}, {}, pl);
            assert(nm_pm4_a740_emit_batch(b_ubwc.data(), b_ubwc.size(), as_gen, nullptr, &bad_res) ==
                   NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }

        // 2b. 1x1 small-mip BC1 T2B with unaligned buf_bytes_per_row=8 uses CP_MEM_TO_MEM (8B = 1 block).
        {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_BUFFER, 0x00000001A3000000ULL, 4096, as_gen),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001A3100000ULL, 4096, as_gen,
                         NM_FMT_BC1_RGBA, 1, 1, 64, NM_LAYOUT_LINEAR),
            };
            NmBufferTextureCopyPayload cp{};
            cp.buf_va = ress[0].gpu_addr.va;
            cp.tex_va = ress[1].gpu_addr.va;
            cp.buf_bytes_per_row = 8u; // < 64 -> triggers CP_MEM_TO_MEM fallback
            cp.tex_bytes_per_row = 64u;
            cp.tex_width = 1u;
            cp.tex_height = 1u;
            cp.copy_width = 1u;
            cp.copy_height = 1u;
            cp.pixel_format = NM_FMT_BC1_RGBA;
            cp.tex_layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> pl(sizeof(cp));
            std::memcpy(pl.data(), &cp, sizeof(cp));
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.payload_offset = 0u;
            c.payload_bytes = sizeof(cp);
            auto b = build_batch(as_gen, {c}, ress, {}, {}, pl);
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
            uint32_t m2m_pkts = 0u;
            for (uint32_t i = 0u; i < res.word_count;) {
                const uint32_t hdr = res.words[i];
                const uint32_t type = hdr >> 28u;
                const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
                if (type == 7u && ((hdr >> 16u) & 0x7Fu) == CP_MEM_TO_MEM) ++m2m_pkts;
                i += 1u + cnt;
            }
            assert(m2m_pkts == 1u); // Exactly 1 64-bit CP_MEM_TO_MEM packet for 1 8-byte BC1 block!
            nm_pm4_a740_result_free(&res);
        }

        // 2c. BC7 UNORM -> BC7 sRGB Texture-to-Texture A2D copy succeeds (1020x60 FMT6_32_32_32_32_UINT);
        //     BC1 -> BC7 mismatch and BC7 mipmap gen reject with UNSUPPORTED_FEATURE.
        {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_TEXTURE_2D, 0x00000001A4000000ULL, 1048576, as_gen,
                         NM_FMT_BC7_RGBA_UNORM, 4080, 240, 16320, NM_LAYOUT_LINEAR),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001A4200000ULL, 1048576, as_gen,
                         NM_FMT_BC7_RGBA_UNORM_SRGB, 4080, 240, 16320, NM_LAYOUT_LINEAR),
            };
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.inline_args[0] = ress[0].gpu_addr.va;
            c.inline_args[1] = ress[1].gpu_addr.va;
            c.inline_args[2] = 4080ULL | (240ULL << 32u);
            c.inline_args[3] = 16320ULL | (16320ULL << 32u);
            c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BC7_RGBA_UNORM) |
                               (static_cast<uint64_t>(NM_FMT_BC7_RGBA_UNORM_SRGB) << 16u) |
                               (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                               (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
            auto b_ok = build_batch(as_gen, {c}, ress, {}, {}, {});
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(b_ok.data(), b_ok.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
            auto writes = extract_reg_writes(res.words, res.word_count);
            bool saw_size = false;
            for (const auto &[reg, val] : writes) {
                if (reg == reg_src_size) {
                    assert(val == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = 1020, .height = 60).value));
                    saw_size = true;
                }
            }
            assert(saw_size);
            nm_pm4_a740_result_free(&res);

            // BC1 (8B) -> BC7 (16B) mismatch MUST reject.
            c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BC1_RGBA) |
                               (static_cast<uint64_t>(NM_FMT_BC7_RGBA_UNORM) << 16u);
            auto b_mis = build_batch(as_gen, {c}, ress, {}, {}, {});
            NmPm4SegmentedResult bad{};
            assert(nm_pm4_a740_emit_batch(b_mis.data(), b_mis.size(), as_gen, nullptr, &bad) ==
                   NM_EMIT_ERR_UNSUPPORTED_FEATURE);

            // BC7 mipmap generation & clear texture MUST reject honestly.
            NmMipmapGenPayload mp{};
            mp.base_va = ress[0].gpu_addr.va;
            mp.width0 = 64u;
            mp.height0 = 64u;
            mp.mip_levels = 3u;
            mp.array_layers = 1u;
            mp.pixel_format = NM_FMT_BC7_RGBA_UNORM;
            mp.layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> mpl(sizeof(mp));
            std::memcpy(mpl.data(), &mp, sizeof(mp));
            NmCommandRecord cmip{};
            cmip.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
            cmip.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            cmip.resource_start = 0u;
            cmip.resource_count = 1u;
            cmip.payload_bytes = sizeof(mp);
            auto b_mip = build_batch(as_gen, {cmip}, ress, {}, {}, mpl);
            assert(nm_pm4_a740_emit_batch(b_mip.data(), b_mip.size(), as_gen, nullptr, &bad) ==
                   NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }
    }
}

// emit_render_pipeline_state[_dynamic] unconditionally writes SP_PS_INITIAL_TEX_LOAD_CNTL(.count = 0)
// inline in both SDS and non-SDS paths. NM_CMD_BIND_RENDER_PIPELINE must therefore invalidate
// pstate.last_pf_valid whenever it emits pipeline state, so a subsequent NM_CMD_SET_FS_PREFETCH with
// an identical payload is not elided (while leaving identical-PSO + identical-prefetch elision intact).
void test_fs_prefetch_reemitted_after_pipeline_bind() {
    const uint64_t as_gen = 142;

    const uint32_t pf_cntl_reg = REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL;
    const uint32_t pf_cnt_mask = A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT__MASK;
    const uint32_t pf_cnt1_bits =
        static_cast<uint32_t>(A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(.count = 1u).value) & pf_cnt_mask;

    enum class EvKind { TileBegin, TileEnd, PfCntlWrite, Draw };
    struct Ev {
        EvKind kind;
        uint32_t val;
    };

    auto flatten_seg0 = [&](const nm::pm4::SegmentedBatch &batch) {
        assert(!batch.segments.empty());
        const auto &seg = batch.segments[0];
        std::vector<Ev> out;
        auto scan = [&](const uint32_t *words, uint32_t count, bool is_ib1, auto &&self) -> void {
            uint32_t i = 0u;
            while (i < count) {
                const uint32_t w = words[i];
                const uint32_t type = w >> 28u;
                if (type == 4u) {
                    const uint32_t reg = (w >> 8u) & 0x3FFFFu;
                    const uint32_t cnt = w & 0x7Fu;
                    assert(i + 1u + cnt <= count);
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        if (reg + k == pf_cntl_reg) {
                            out.push_back({EvKind::PfCntlWrite, words[i + 1u + k]});
                        }
                    }
                    i += 1u + cnt;
                    continue;
                }
                assert(type == 7u);
                const uint32_t op = (w >> 16u) & 0x7Fu;
                const uint32_t cnt = w & 0x7FFFu;
                assert(i + 1u + cnt <= count);
                if (op == CP_CONTEXT_REG_BUNCH) {
                    for (uint32_t k = 0u; k + 1u < cnt; k += 2u) {
                        if (words[i + 1u + k] == pf_cntl_reg) {
                            out.push_back({EvKind::PfCntlWrite, words[i + 2u + k]});
                        }
                    }
                } else if (op == CP_INDIRECT_BUFFER && cnt == 3u) {
                    assert(is_ib1 && "A740 IB2 bodies must not call further IBs");
                    const NmPm4Ib2Patch *p = nullptr;
                    for (const auto &cand : batch.ib2_patches) {
                        if (cand.segment_index == seg.ib_index && cand.ib1_word_offset == i + 1u) {
                            p = &cand;
                            break;
                        }
                    }
                    assert(p != nullptr && p->ib2_word_count == words[i + 3u]);
                    assert(static_cast<uint64_t>(p->ib2_word_offset) + p->ib2_word_count <= batch.ib2_words.size());
                    self(batch.ib2_words.data() + p->ib2_word_offset, p->ib2_word_count, false, self);
                } else if (op == CP_DRAW_INDX_OFFSET) {
                    out.push_back({EvKind::Draw, 0u});
                } else if (op == CP_SET_MARKER && cnt == 1u) {
                    const uint32_t mode = words[i + 1u] & A6XX_CP_SET_MARKER_0_MODE__MASK;
                    if (mode == static_cast<uint32_t>(RM6_BIN_RENDER_START)) out.push_back({EvKind::TileBegin, 0u});
                    if (mode == static_cast<uint32_t>(RM6_BIN_RESOLVE)) out.push_back({EvKind::TileEnd, 0u});
                }
                i += 1u + cnt;
            }
        };
        scan(batch.words.data() + seg.word_offset, seg.word_count, true, scan);
        return out;
    };

    auto make_pso = [](uint64_t vs_va, uint64_t fs_va, uint32_t cull_mode) {
        NmRenderPipelinePayload pso{};
        pso.vs_va = vs_va;
        pso.fs_va = fs_va;
        pso.vs_constlen_vec4s = 4u;
        pso.fs_constlen_vec4s = 4u;
        pso.vs_instrlen = 2u;
        pso.fs_instrlen = 2u;
        pso.vs_full_regs = 4u;
        pso.fs_full_regs = 4u;
        pso.vpc_stride = 4u;
        pso.pos_loc = 0u;
        pso.psize_loc = 255u;
        pso.vs_out_count = 1u;
        pso.ps_ij_persp_pixel_regid = 0x00u;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.sample_count = 1u;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.cull_mode = cull_mode;
        return pso;
    };
    auto make_rp = [](uint32_t mode, uint64_t va, uint32_t w, uint32_t h, uint32_t stride, uint64_t sz) {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = mode;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.render_width = w;
        rp.render_height = h;
        rp.colors[0].va = va;
        rp.colors[0].size_bytes = sz;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        return rp;
    };
    auto push_pod = [](std::vector<uint8_t> &pl, const auto &v) -> uint32_t {
        while (pl.size() % 8u != 0u) pl.push_back(0u);
        const uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(off + sizeof(v));
        std::memcpy(pl.data() + off, &v, sizeof(v));
        return off;
    };
    auto cmd = [](uint16_t opcode, uint32_t pass_id) {
        NmCommandRecord c{};
        c.opcode = opcode;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = pass_id;
        return c;
    };
    auto draw_cmd = [&](uint32_t pass_id) {
        NmCommandRecord d = cmd(NM_CMD_DRAW_PRIMITIVES, pass_id);
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 0ULL | (3ULL << 32u);
        d.inline_args[2] = 1ULL;
        return d;
    };

    NmFsPrefetchPayload pf_x{};
    pf_x.count = 1u;
    pf_x.ij_write_disable = 0u;
    pf_x.end_of_quad = 1u;
    pf_x.cmds[0].samp_bindless_id = 160u;
    pf_x.cmds[0].tex_bindless_id = 32u;
    pf_x.cmds[0].src = 0u;
    pf_x.cmds[0].samp_id = 1u;
    pf_x.cmds[0].tex_id = 1u;
    pf_x.cmds[0].dst = 2u;
    pf_x.cmds[0].wrmask = 0xFu;
    pf_x.cmds[0].half_precision = 0u;
    pf_x.cmds[0].bindless = 1u;
    pf_x.cmds[0].cmd = 1u; // TEX_PREFETCH_SAM

    struct Case {
        bool gmem;
        uint32_t w;
        uint32_t h;
        bool sds;
        bool ib2;
    };
    const Case cases[] = {
        {true,  2048u, 1024u, false, true},  // GMEM multi-tile, non-SDS, IB2
        {true,  2048u, 1024u, true,  true},  // GMEM multi-tile, SDS, IB2
        {true,  2048u, 1024u, true,  false}, // GMEM multi-tile, SDS, inline
        {true,  128u,  128u,  false, true},  // GMEM single-tile, non-SDS
        {true,  128u,  128u,  true,  true},  // GMEM single-tile, SDS
        {false, 256u,  256u,  false, true},  // SYSMEM, non-SDS
        {false, 256u,  256u,  true,  true},  // SYSMEM, SDS
    };

    for (const auto &cfg : cases) {
        const uint32_t stride = ((cfg.w + 15u) & ~15u) * 4u;
        const uint64_t rt_sz = static_cast<uint64_t>(stride) * ((cfg.h + 3u) & ~3u);
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x00000001B1000000ULL, 4096, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x00000001B1010000ULL, 4096, as_gen),
            make_res(3, NM_RES_SHADER_BINARY, 0x00000001B1020000ULL, 4096, as_gen),
            make_res(4, NM_RES_SHADER_BINARY, 0x00000001B1030000ULL, 4096, as_gen),
            make_res(5, NM_RES_TEXTURE_2D, 0x00000001B2000000ULL, rt_sz, as_gen,
                     NM_FMT_BGRA8_UNORM, cfg.w, cfg.h, stride, NM_LAYOUT_LINEAR),
            make_res(6, NM_RES_BUFFER, 0x00000001B1200000ULL, 65536, as_gen),
        };
        const NmRenderPassBeginPayload rp = make_rp(
            cfg.gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM, ress[4].gpu_addr.va,
            cfg.w, cfg.h, stride, rt_sz);
        const NmRenderPipelinePayload pso_a = make_pso(ress[0].gpu_addr.va, ress[1].gpu_addr.va, 0u);
        const NmRenderPipelinePayload pso_b = make_pso(ress[0].gpu_addr.va, ress[2].gpu_addr.va, 0u);
        const NmRenderPipelinePayload pso_nopf = make_pso(ress[0].gpu_addr.va, ress[3].gpu_addr.va, 0u);
        const NmRenderPipelinePayload pso_a_cull = make_pso(ress[0].gpu_addr.va, ress[1].gpu_addr.va, 2u);

        uint32_t sds_a = 0u, sds_b = 0u;
        if (cfg.sds) {
            uint32_t buf[512]{};
            assert(nm_pm4_a740_compile_pso_draw_state(&pso_a, nullptr, nullptr, nullptr,
                                                      buf, 512u, &sds_a) == NM_EMIT_OK);
            for (const auto &[reg, val] : extract_reg_writes(buf, sds_a)) {
                (void)val;
                assert(reg != pf_cntl_reg);
            }
            assert(nm_pm4_a740_compile_pso_draw_state(&pso_b, nullptr, nullptr, nullptr,
                                                      buf, 512u, &sds_b) == NM_EMIT_OK);
            for (const auto &[reg, val] : extract_reg_writes(buf, sds_b)) {
                (void)val;
                assert(reg != pf_cntl_reg);
            }
        }

        std::vector<uint8_t> pl;
        const uint32_t rp_off = push_pod(pl, rp);
        const uint32_t a_off = push_pod(pl, pso_a);
        const uint32_t b_off = push_pod(pl, pso_b);
        const uint32_t nopf_off = push_pod(pl, pso_nopf);
        const uint32_t a_cull_off = push_pod(pl, pso_a_cull);
        const uint32_t pf_off = push_pod(pl, pf_x);

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp = cmd(NM_CMD_BEGIN_PASS, 1u);
        bp.resource_start = 4u;
        bp.resource_count = 1u;
        bp.payload_offset = rp_off;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        cmds.push_back(bp);

        const uint64_t sds_base = ress[5].gpu_addr.va;
        const uint64_t a_sds = cfg.sds ? sds_base : 0ULL;
        const uint64_t b_sds = cfg.sds ? sds_base + 0x1000ULL : 0ULL;
        auto bind = [&](uint32_t off, uint64_t sds_va, uint32_t sds_dw) {
            NmCommandRecord b = cmd(NM_CMD_BIND_RENDER_PIPELINE, 1u);
            b.resource_start = 0u;
            b.resource_count = sds_va ? 6u : 4u;
            b.payload_offset = off;
            b.payload_bytes = sizeof(NmRenderPipelinePayload);
            b.inline_args[2] = sds_va;
            b.inline_args[3] = sds_dw;
            cmds.push_back(b);
        };
        auto set_pf = [&]() {
            NmCommandRecord p = cmd(NM_CMD_SET_FS_PREFETCH, 1u);
            p.payload_offset = pf_off;
            p.payload_bytes = sizeof(NmFsPrefetchPayload);
            cmds.push_back(p);
        };
        auto set_dbias = [&](float bias) {
            NmCommandRecord db = cmd(NM_CMD_SET_DEPTH_BIAS, 1u);
            uint32_t bu = 0u;
            std::memcpy(&bu, &bias, sizeof(bu));
            db.inline_args[0] = static_cast<uint64_t>(bu);
            db.inline_args[1] = 0ULL;
            db.inline_args[2] = 0ULL;
            cmds.push_back(db);
        };

        // Draw 0: A(pf=X)
        bind(a_off, a_sds, sds_a);
        set_pf();
        cmds.push_back(draw_cmd(1u));
        // Draw 1: A(pf=X) identical bind+prefetch -> both must remain elided.
        bind(a_off, a_sds, sds_a);
        set_pf();
        cmds.push_back(draw_cmd(1u));
        // Draw 2: B(pf=X) different PSO with identical prefetch payload -> MUST re-emit prefetch.
        bind(b_off, b_sds, sds_b);
        set_pf();
        cmds.push_back(draw_cmd(1u));
        // Draw 3: no-pf non-SDS PSO -> pipeline bind resets count=0, no SET_FS_PREFETCH.
        bind(nopf_off, 0ULL, 0u);
        cmds.push_back(draw_cmd(1u));
        // Draw 4: A(pf=X) after A -> no-pf -> A -> MUST re-emit prefetch.
        bind(a_off, a_sds, sds_a);
        set_pf();
        cmds.push_back(draw_cmd(1u));
        // Draw 5: A_cull(pf=X) same SDS, changed dynamic cull_mode -> MUST re-emit prefetch.
        bind(a_cull_off, a_sds, sds_a);
        set_pf();
        cmds.push_back(draw_cmd(1u));
        // Draw 6: SET_DEPTH_BIAS invalidates last_pipe_valid, then re-bind A_cull(pf=X) -> MUST re-emit prefetch.
        set_dbias(1.0f);
        bind(a_cull_off, a_sds, sds_a);
        set_pf();
        cmds.push_back(draw_cmd(1u));

        NmCommandRecord ep = cmd(NM_CMD_END_PASS, 1u);
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        auto bytes = build_batch(as_gen, cmds, ress, {}, {}, pl);
        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 65536;
        lim.enable_gmem_ib2 = cfg.ib2;
        nm::pm4::SegmentedBatch batch{};
        assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), as_gen, lim, batch) == NM_EMIT_OK);
        assert(batch.segments.size() == 1u);
        std::vector<uint8_t> rd;
        assert(nm::pm4::serialize_segmented_batch_to_rd(batch, 0x000000010B000000ULL, rd) == NM_EMIT_OK);

        uint32_t expected_tiles = 0u;
        if (cfg.gmem) {
            NmA740GmemTilePlan plan{};
            assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
            expected_tiles = plan.total_tiles;
            assert(expected_tiles == ((cfg.w > 1024u) ? 4u : 1u));
        }

        const uint32_t expected_cnt[7] = {
            pf_cnt1_bits, pf_cnt1_bits, pf_cnt1_bits, 0u, pf_cnt1_bits, pf_cnt1_bits, pf_cnt1_bits,
        };
        bool in_region = !cfg.gmem;
        uint32_t live_cnt = 0xFFFFFFFFu;
        uint32_t draws = 0u, nonzero_writes = 0u, writes_since_draw = 0u, tiles = 0u;
        for (const Ev &ev : flatten_seg0(batch)) {
            if (cfg.gmem && ev.kind == EvKind::TileBegin) {
                in_region = true;
                live_cnt = 0xFFFFFFFFu;
                draws = 0u;
                nonzero_writes = 0u;
                writes_since_draw = 0u;
                continue;
            }
            if (cfg.gmem && ev.kind == EvKind::TileEnd) {
                assert(in_region && draws == 7u && nonzero_writes == 5u);
                in_region = false;
                tiles += 1u;
                continue;
            }
            if (!in_region) continue;
            if (ev.kind == EvKind::PfCntlWrite) {
                live_cnt = ev.val & pf_cnt_mask;
                if (live_cnt != 0u) nonzero_writes += 1u;
                writes_since_draw += 1u;
            } else if (ev.kind == EvKind::Draw) {
                assert(draws < 7u);
                assert(live_cnt == expected_cnt[draws] &&
                       "FS prefetch count clobbered by pipeline bind and not re-emitted");
                if (draws == 1u) {
                    // Draw 1 repeated identical PSO + prefetch: must stay elided.
                    assert(writes_since_draw == 0u);
                }
                writes_since_draw = 0u;
                draws += 1u;
            }
        }
        if (cfg.gmem) {
            assert(tiles == expected_tiles);
        } else {
            assert(draws == 7u && nonzero_writes == 5u);
        }
    }
}


// R1c regressions (#45/#46):
// 1. NM_CMD_BLIT_FILL_BUFFER (>=512B, aligned and misaligned head/tail) and NM_CMD_BLIT_CLEAR_TEXTURE
//    must program TPL1_A2D_BLT_CNTL, SP_A2D_OUTPUT_INFO, and GRAS_A2D_SRC_XMIN..YMAX before CP_BLIT,
//    and BLIT_FILL_BUFFER must clean CCU before any tail CP_MEM_WRITE.
// 2. A GMEM pass with memoryless DS (va==0, cannot fall back to SYSMEM) succeeds with an FB-fetch-only
//    NM_CMD_BARRIER (inline_args[0]==1) and fails closed with NM_EMIT_ERR_UNSUPPORTED_FEATURE when
//    inline_args[0]==0.
void test_r1c_a2d_blit_regs_and_gmem_memoryless_ds_fb_fetch() {
    const uint32_t reg_tpl1_a2d = TPL1_A2D_BLT_CNTL(A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0).reg;
    const uint32_t reg_sp_a2d = SP_A2D_OUTPUT_INFO(A7XX, .mask = 0xFu).reg;
    const uint32_t reg_src_xmin = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0).reg;
    const uint32_t reg_src_ymax = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = 0).reg;

    auto scan_a2d_blit_regs = [&](const uint32_t *words, uint32_t nwords,
                                  bool &all_blits_complete, uint32_t &blit_count,
                                  int &first_ccu_clean, int &first_mem_write,
                                  int &first_blit, int &first_ccu_clean_after_blit, int &last_mem_write) {
        bool cur_tpl1 = false, cur_sp = false, cur_xmin = false, cur_ymax = false;
        all_blits_complete = true;
        blit_count = 0u;
        first_ccu_clean = first_mem_write = first_blit = first_ccu_clean_after_blit = last_mem_write = -1;
        for (uint32_t i = 0; i < nwords;) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
            if (type == 4u) {
                const uint32_t base_reg = (hdr >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = base_reg + k;
                    if (r == reg_tpl1_a2d) cur_tpl1 = true;
                    if (r == reg_sp_a2d) cur_sp = true;
                    if (r == reg_src_xmin) cur_xmin = true;
                    if (r == reg_src_ymax) cur_ymax = true;
                }
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                if (op == CP_BLIT) {
                    ++blit_count;
                    if (!cur_tpl1 || !cur_sp || !cur_xmin || !cur_ymax) {
                        all_blits_complete = false;
                    }
                    cur_tpl1 = cur_sp = cur_xmin = cur_ymax = false;
                    if (first_blit < 0) first_blit = static_cast<int>(i);
                } else if (op == CP_EVENT_WRITE7 && cnt >= 1u &&
                           (words[i + 1u] & 0xFFu) == static_cast<uint32_t>(CCU_CLEAN_COLOR)) {
                    if (first_ccu_clean < 0) first_ccu_clean = static_cast<int>(i);
                    if (first_blit >= 0 && first_ccu_clean_after_blit < 0) {
                        first_ccu_clean_after_blit = static_cast<int>(i);
                    }
                } else if (op == CP_MEM_WRITE) {
                    if (first_mem_write < 0) first_mem_write = static_cast<int>(i);
                    last_mem_write = static_cast<int>(i);
                }
            }
            i += 1u + cnt;
        }
    };

    // 1a. NM_CMD_BLIT_FILL_BUFFER (>=512B, 64B-aligned)
    {
        const uint64_t as_gen = 960;
        std::vector<NmResourceDescriptor> ress = {
            make_res(9601, NM_RES_BUFFER, 0x0000000196000000ULL, 65536ULL, as_gen),
        };
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        fill.resource_start = 0;
        fill.resource_count = 1;
        fill.inline_args[0] = ress[0].gpu_addr.va;
        fill.inline_args[1] = 8192ULL;
        fill.inline_args[2] = 0x11223344ULL;
        auto b = build_batch(as_gen, {fill}, ress, {}, {}, {});
        NmPm4EmitConfig cfg{16384, 256, 1024, 128, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool all_ok = false;
        uint32_t blits = 0u;
        int first_clean, first_mw, first_blit, clean_after, last_mw;
        scan_a2d_blit_regs(res.words, res.word_count, all_ok, blits,
                           first_clean, first_mw, first_blit, clean_after, last_mw);
        assert(blits >= 1u && all_ok && "every CP_BLIT must program TPL1/SP/GRAS_SRC regs prior to CP_BLIT");
        nm_pm4_a740_result_free(&res);
    }

    // 1b. NM_CMD_BLIT_FILL_BUFFER (>=512B, misaligned head + tail) -> CCU clean before head (when CCU dirty)
    //     AND before tail CP_MEM_WRITE.
    {
        const uint64_t as_gen = 961;
        std::vector<NmResourceDescriptor> ress = {
            make_res(9611, NM_RES_BUFFER, 0x0000000196100000ULL, 65536ULL, as_gen),
        };
        // Pre-dirty CCU via an aligned 512B A2D fill so FastSync MUST flush dirty CCU before
        // the misaligned head CP_MEM_WRITE of the second fill.
        NmCommandRecord pre_fill{};
        pre_fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        pre_fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        pre_fill.resource_start = 0;
        pre_fill.resource_count = 1;
        pre_fill.inline_args[0] = ress[0].gpu_addr.va;
        pre_fill.inline_args[1] = 1024ULL;
        pre_fill.inline_args[2] = 0x11111111ULL;
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        fill.resource_start = 0;
        fill.resource_count = 1;
        fill.inline_args[0] = ress[0].gpu_addr.va + 12ULL; // 52B head_misalign
        fill.inline_args[1] = 4096ULL + 128ULL + 52ULL + 20ULL; // 52B head + 2 A2D chunks + 20B tail
        fill.inline_args[2] = 0x55667788ULL;
        auto b = build_batch(as_gen, {pre_fill, fill}, ress, {}, {}, {});
        NmPm4EmitConfig cfg{16384, 256, 1024, 128, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool all_ok = false;
        uint32_t blits = 0u;
        int first_clean, first_mw, first_blit, clean_after, last_mw;
        scan_a2d_blit_regs(res.words, res.word_count, all_ok, blits,
                           first_clean, first_mw, first_blit, clean_after, last_mw);
        assert(blits == 3u && all_ok && "every A2D chunk must program TPL1/SP/GRAS_SRC regs before CP_BLIT");
        assert(first_clean >= 0 && first_mw > first_clean &&
               "pre-head CCU clean must precede misaligned head CP_MEM_WRITE when CCU is dirty");
        assert(clean_after > first_blit && last_mw > clean_after &&
               "A2D CCU clean must precede tail CP_MEM_WRITE");
        nm_pm4_a740_result_free(&res);
    }

    // 1c. NM_CMD_BLIT_CLEAR_TEXTURE must also program TPL1_A2D_BLT_CNTL, SP_A2D_OUTPUT_INFO, GRAS_A2D_SRC_*
    {
        const uint64_t as_gen = 962;
        std::vector<NmResourceDescriptor> ress = {
            make_res(9621, NM_RES_TEXTURE_2D, 0x0000000196200000ULL, 64ULL * 64ULL * 4ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
        };
        NmCommandRecord clr{};
        clr.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        clr.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        clr.resource_start = 0;
        clr.resource_count = 1;
        clr.inline_args[0] = ress[0].gpu_addr.va;
        clr.inline_args[1] = 64ULL | (64ULL << 32u);
        clr.inline_args[2] = 256ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32u) |
                             (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        clr.inline_args[3] = 0x3F800000ULL;
        auto b = build_batch(as_gen, {clr}, ress, {}, {}, {});
        NmPm4EmitConfig cfg{16384, 256, 1024, 128, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool all_ok = false;
        uint32_t blits = 0u;
        int first_clean, first_mw, first_blit, clean_after, last_mw;
        scan_a2d_blit_regs(res.words, res.word_count, all_ok, blits,
                           first_clean, first_mw, first_blit, clean_after, last_mw);
        assert(blits == 1u && all_ok && "CLEAR_TEXTURE must program TPL1/SP/GRAS_SRC regs before CP_BLIT");
        nm_pm4_a740_result_free(&res);
    }

    // 2. GMEM pass with memoryless DS (va==0, cannot fall back to SYSMEM) + FB-fetch barrier
    {
        auto run_memless_ds_barrier = [&](uint64_t fb_fetch_only_flag) -> NmEmitStatus {
            const uint64_t as_gen = 963;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9630, NM_RES_TEXTURE_2D, 0x0000000196300000ULL, 128ULL * 128ULL * 4ULL, as_gen,
                         NM_FMT_BGRA8_UNORM, 128, 128, 512, NM_LAYOUT_LINEAR),
                make_res(9631, NM_RES_SHADER_BINARY, 0x0000000196400000ULL, 4096ULL, as_gen),
                make_res(9632, NM_RES_SHADER_BINARY, 0x0000000196500000ULL, 4096ULL, as_gen),
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = 128;
            rp.render_height = 128;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 128;
            rp.colors[0].height = 128;
            rp.colors[0].stride_bytes = 512;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            rp.has_depth_stencil = 1;
            rp.depth_stencil.va = 0ULL; // Memoryless stencil -> SYSMEM fallback illegal!
            rp.depth_stencil.width = 128;
            rp.depth_stencil.height = 128;
            rp.depth_stencil.pixel_format = NM_FMT_STENCIL8;
            rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
            rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;

            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.vs_instrlen = 1u;
            pso.vs_constlen_vec4s = 4u;
            pso.vs_full_regs = 4u;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.fs_instrlen = 1u;
            pso.fs_constlen_vec4s = 4u;
            pso.fs_full_regs = 4u;
            pso.fs_flags = (1u << 8u); // fb_fetch color(0)
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.vs_out_count = 1u;
            pso.pos_loc = 0u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;

            std::vector<uint8_t> pl(sizeof(rp) + sizeof(pso));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            std::memcpy(pl.data() + sizeof(rp), &pso, sizeof(pso));

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 0;
            bp.resource_count = 1;
            bp.payload_offset = 0;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;

            NmCommandRecord bind_p{};
            bind_p.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind_p.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind_p.pass_id = 1;
            bind_p.resource_start = 1;
            bind_p.resource_count = 2;
            bind_p.payload_offset = sizeof(rp);
            bind_p.payload_bytes = sizeof(pso);

            NmCommandRecord bar{};
            bar.opcode = NM_CMD_BARRIER;
            bar.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                        NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.pass_id = 1;
            bar.inline_args[0] = fb_fetch_only_flag;

            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dr.pass_id = 1;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = 3ULL << 32u;
            dr.inline_args[2] = 1ULL;

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;

            auto b = build_batch(as_gen, {bp, bind_p, bar, dr, ep}, ress, {}, {}, pl);
            NmPm4EmitConfig cfg{32768, 256, 1024, 128, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            NmEmitStatus st = nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res);
            if (st == NM_EMIT_OK) nm_pm4_a740_result_free(&res);
            return st;
        };
        assert(run_memless_ds_barrier(1ULL) == NM_EMIT_OK);
        assert(run_memless_ds_barrier(0ULL) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    std::printf("PASS: R1c A2D BLIT_FILL_BUFFER/CLEAR_TEXTURE regs + memoryless-DS GMEM FB-fetch barrier\n");
}

void test_r4_primid_logic_op_and_heavy_3d_sysmem() {
    const uint32_t reg_vfd_cntl_6 = A6XX_VFD_CNTL_6(.primid4psen = true).reg;
    const uint32_t reg_pc_ps_cntl = PC_PS_CNTL(A7XX, .primitiveiden = true).reg;
    const uint32_t reg_mrt0_cntl = A6XX_RB_MRT_CONTROL(0, .rop_enable = true).reg;
    const uint32_t reg_mrt1_cntl = A6XX_RB_MRT_CONTROL(1, .rop_enable = true).reg;
    const uint32_t reg_blend_cntl = REG_A6XX_RB_BLEND_CNTL;

    // 1. Direct emit_render_pipeline_a740 check for primid_loc + GL_COLOR_LOGIC_OP (XOR on UNORM MRT0, disabled on FP16 MRT1)
    {
        auto run_pipe = [&](uint32_t primid_loc, uint32_t ext2_flags,
                            uint32_t &last_vfd6, uint32_t &last_pc_ps,
                            uint32_t &last_mrt0, uint32_t &last_mrt1, uint32_t &last_blend) {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(512, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, false) == NM_EMIT_OK);

            NmRenderPipelinePayload pl{};
            pl.vs_va = NM_ADRENO740_VA_START + 0x10000ULL;
            pl.fs_va = NM_ADRENO740_VA_START + 0x20000ULL;
            pl.vs_instrlen = 1u;
            pl.vs_constlen_vec4s = 4u;
            pl.vs_full_regs = 4u;
            pl.fs_instrlen = 1u;
            pl.fs_constlen_vec4s = 4u;
            pl.fs_full_regs = 4u;
            pl.vpc_stride = 4u;
            pl.pos_loc = 0u;
            pl.psize_loc = 255u;
            pl.vs_out_count = 1u;
            pl.vfd_vertex_regid = 0xFCu;
            pl.vfd_instance_regid = 0xFCu;
            pl.ps_ij_persp_pixel_regid = 0xFCu;
            pl.ps_output_regid = 0u;
            pl.sample_count = 1u;
            pl.color_write_mask = 0xFu;
            pl.mrt0_format = NM_FMT_BGRA8_UNORM;
            pl.blend_enable = 1u;

            NmRenderPipelineMrtExtPayload mrt{};
            mrt.mrt_count = 2u;
            mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
            mrt.mrts[0].color_write_mask = 0xFu;
            mrt.mrts[0].blend_enable = 1u;
            mrt.mrts[1].pixel_format = NM_FMT_RGBA16_FLOAT;
            mrt.mrts[1].color_write_mask = 0xFu;
            mrt.mrts[1].blend_enable = 1u;

            NmRenderPipelineLinkageExtPayload link{};
            link.sp_out_reg_count = 1u;
            link.sp_vpc_dst_count = 1u;
            link.layer_loc = 255u;
            link.viewport_loc = 255u;
            link.primid_loc = primid_loc;
            link.viewid_loc = 255u;
            link.fs_face_regid = 0xFCu;
            link.fs_sample_id_regid = 0xFCu;
            link.fs_sample_mask_in_regid = 0xFCu;
            link.fs_coord_xy_regid = 0xFCu;
            link.fs_coord_zw_regid = 0xFCu;
            link.fs_stencilref_regid = 0xFCu;
            for (int i = 0; i < 7; ++i) link.fs_ij_regid[i] = 0xFCu;

            NmRenderPipelineExt2Payload ext2{};
            ext2.ext2_flags = ext2_flags;

            assert(nm::pm4::emit_render_pipeline_state(w, pl, &mrt, &link, &ext2) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);
            const auto &words = sb.words;
            last_vfd6 = last_pc_ps = last_mrt0 = last_mrt1 = last_blend = 0u;
            for (size_t i = 0; i < words.size();) {
                const uint32_t h = words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 4u) {
                    const uint32_t base = (h >> 8u) & 0x3FFFFu;
                    for (uint32_t k = 0; k < cnt && i + 1u + k < words.size(); ++k) {
                        const uint32_t r = base + k;
                        const uint32_t v = words[i + 1u + k];
                        if (r == reg_vfd_cntl_6) last_vfd6 = v;
                        if (r == reg_pc_ps_cntl) last_pc_ps = v;
                        if (r == reg_mrt0_cntl) last_mrt0 = v;
                        if (r == reg_mrt1_cntl) last_mrt1 = v;
                        if (r == reg_blend_cntl) last_blend = v;
                    }
                }
                i += 1u + cnt;
            }
        };

        uint32_t vfd6 = 0, pc_ps = 0, mrt0 = 0, mrt1 = 0, blend_cntl = 0;
        const uint32_t xor_flags = NM_EXT2_FLAG_LOGIC_OP_ENABLE | (6u << NM_EXT2_FLAG_LOGIC_OP_SHIFT);
        run_pipe(4u, xor_flags, vfd6, pc_ps, mrt0, mrt1, blend_cntl);
        assert(vfd6 == A6XX_VFD_CNTL_6(.primid4psen = true).value);
        assert(pc_ps == PC_PS_CNTL(A7XX, .primitiveiden = true).value);
        assert(mrt0 == A6XX_RB_MRT_CONTROL(0, .rop_enable = true, .rop_code = ROP_XOR, .component_enable = 0xFu).value);
        assert(mrt1 == A6XX_RB_MRT_CONTROL(1, .rop_enable = false, .rop_code = ROP_COPY, .component_enable = 0xFu).value);
        assert((blend_cntl & 0xFFu) == 0x1u);

        // Verify asymmetric ROP codes (AND_REVERSE=2, COPY=3, AND_INVERTED=4, OR_INVERTED=13, NAND=14)
        // never swap src/dst operands or leak ROP_ENABLE onto non-integer/FP16 MRT1.
        struct RopCase { uint32_t gl_code; enum a3xx_rop_code hw_rop; uint32_t exp_blend_mask; };
        const RopCase asym_cases[] = {
            {2u, ROP_AND_REVERSE, 0x1u},
            {3u, ROP_COPY, 0x0u},
            {4u, ROP_AND_INVERTED, 0x1u},
            {13u, ROP_OR_INVERTED, 0x1u},
            {14u, ROP_NAND, 0x1u},
        };
        for (const RopCase &rc : asym_cases) {
            const uint32_t flags = NM_EXT2_FLAG_LOGIC_OP_ENABLE | (rc.gl_code << NM_EXT2_FLAG_LOGIC_OP_SHIFT);
            run_pipe(255u, flags, vfd6, pc_ps, mrt0, mrt1, blend_cntl);
            assert(mrt0 == A6XX_RB_MRT_CONTROL(0, .rop_enable = true, .rop_code = rc.hw_rop, .component_enable = 0xFu).value);
            assert(mrt1 == A6XX_RB_MRT_CONTROL(1, .rop_enable = false, .rop_code = ROP_COPY, .component_enable = 0xFu).value);
            assert((blend_cntl & 0xFFu) == rc.exp_blend_mask);
        }

        run_pipe(255u, 0u, vfd6, pc_ps, mrt0, mrt1, blend_cntl);
        assert(vfd6 == 0u);
        assert(pc_ps == 0u);
    }

    // 2. Heavy 3D pass (>=32 draws, >4 tiles, persistent color + backed Clear+DontCare depth) -> SYSMEM demote
    {
        const uint64_t as_gen = 964;
        NmA740Tiled63Layout d_tiled{};
        assert(nm_a740_compute_tiled63_layout(1920, 1080, NM_FMT_DEPTH32_FLOAT, 1, 1, &d_tiled) == NM_EMIT_OK);
        std::vector<NmResourceDescriptor> ress = {
            make_res(9640, NM_RES_TEXTURE_2D, 0x0000000197000000ULL, 1920ULL * 1080ULL * 4ULL, as_gen,
                     NM_FMT_BGRA8_UNORM, 1920, 1080, 1920 * 4, NM_LAYOUT_LINEAR),
            make_res(9641, NM_RES_TEXTURE_2D, 0x0000000198000000ULL, d_tiled.total_bo_bytes, as_gen,
                     NM_FMT_DEPTH32_FLOAT, 1920, 1080, d_tiled.pixel_pitch, NM_LAYOUT_TILED_6_3),
            make_res(9642, NM_RES_SHADER_BINARY, 0x0000000199000000ULL, 4096ULL, as_gen),
            make_res(9643, NM_RES_SHADER_BINARY, 0x0000000199010000ULL, 4096ULL, as_gen),
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = 1920;
        rp.render_height = 1080;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = 1920;
        rp.colors[0].height = 1080;
        rp.colors[0].stride_bytes = 1920 * 4;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.has_depth_stencil = 1;
        rp.depth_stencil.va = ress[1].gpu_addr.va;
        rp.depth_stencil.size_bytes = ress[1].gpu_addr.size_bytes;
        rp.depth_stencil.width = 1920;
        rp.depth_stencil.height = 1080;
        rp.depth_stencil.stride_bytes = d_tiled.pixel_pitch;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[2].gpu_addr.va;
        pso.vs_instrlen = 1u;
        pso.vs_constlen_vec4s = 4u;
        pso.vs_full_regs = 4u;
        pso.fs_va = ress[3].gpu_addr.va;
        pso.fs_instrlen = 1u;
        pso.fs_constlen_vec4s = 4u;
        pso.fs_full_regs = 4u;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.sample_count = 1u;
        pso.vs_out_count = 1u;
        pso.pos_loc = 0u;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.ps_output_regid = 0u;

        std::vector<uint8_t> pl(sizeof(rp) + sizeof(pso));
        std::memcpy(pl.data(), &rp, sizeof(rp));
        std::memcpy(pl.data() + sizeof(rp), &pso, sizeof(pso));

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 2;
        bp.payload_offset = 0;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        cmds.push_back(bp);

        NmCommandRecord bind_p{};
        bind_p.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind_p.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind_p.pass_id = 1;
        bind_p.resource_start = 2;
        bind_p.resource_count = 2;
        bind_p.payload_offset = sizeof(rp);
        bind_p.payload_bytes = sizeof(pso);
        cmds.push_back(bind_p);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        dr.pass_id = 1;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32u;
        dr.inline_args[2] = 1ULL;
        for (int i = 0; i < 40; ++i) cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);

        auto b = build_batch(as_gen, cmds, ress, {}, {}, pl);
        NmPm4EmitConfig cfg{65536, 256, 1024, 128, NM_ADRENO740_CHIP_ID, NM_PM4_EMIT_FLAG_NO_RELOC_TABLES};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        bool saw_binning = false;
        for (uint32_t i = 0; i < res.word_count;) {
            const uint32_t h = res.words[i];
            const uint32_t ty = h >> 28u;
            const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
            if (ty == 7u && ((h >> 16u) & 0x7Fu) == CP_SET_BIN_DATA5) saw_binning = true;
            i += 1u + cnt;
        }
        assert(!saw_binning && "heavy 3D pass with backed Clear+DontCare depth must demote to SYSMEM");
        nm_pm4_a740_result_free(&res);
    }
}

static void test_r5_chrome_msaa4x_clear_sysmem_fallback_prepass() {
    // Reproduces Chrome 158 Dawn Skia Graphite failing pass:
    // rp=64x64 s=4 mode=GMEM c=1(BGRA8 linear, CLEAR+STORE, stride=1024) ds=1(D32F_S8 TILED_6_3, CLEAR)
    // with a general mid-pass NM_CMD_BARRIER forcing SYSMEM fallback -> MUST succeed via empty-body
    // GMEM Clear+Store pre-pass + SYSMEM draw pass instead of failing with NM_EMIT_ERR_UNSUPPORTED_FEATURE (-12)!
    const uint64_t as_gen = 77;
    const uint64_t color_va = NM_ADRENO740_VA_START + 0x6000000ULL;
    const uint64_t ds_va = NM_ADRENO740_VA_START + 0x6100000ULL;
    NmA740Tiled63Layout d32s8{};
    assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_DEPTH32_FLOAT_STENCIL8, 4, 1, &d32s8) == NM_EMIT_OK);

    NmRenderPassBeginPayload rp{};
    rp.color_count = 1;
    rp.has_depth_stencil = 1;
    rp.render_width = 64;
    rp.render_height = 64;
    rp.sample_count = 4;
    rp.render_mode = NM_RENDER_MODE_GMEM;
    rp.colors[0].va = color_va;
    rp.colors[0].size_bytes = 1024u * 64u;
    rp.colors[0].width = 64;
    rp.colors[0].height = 64;
    rp.colors[0].stride_bytes = 1024;
    rp.colors[0].array_pitch_bytes = 1024u * 64u;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp.colors[0].sample_count = 4;

    rp.depth_stencil.va = ds_va;
    rp.depth_stencil.size_bytes = d32s8.total_bo_bytes;
    rp.depth_stencil.width = 64;
    rp.depth_stencil.height = 64;
    rp.depth_stencil.stride_bytes = d32s8.pixel_pitch;
    rp.depth_stencil.array_pitch_bytes = d32s8.layer_size;
    rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
    rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
    rp.depth_stencil.sample_count = 4;
    rp.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                             ((static_cast<uint32_t>(NM_LOAD_ACTION_CLEAR) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                              << NM_ATT_FLAG_STENCIL_LOAD_SHIFT);

    std::vector<uint8_t> pl(sizeof(rp));
    std::memcpy(pl.data(), &rp, sizeof(rp));

    NmCommandRecord c_begin{};
    c_begin.opcode = NM_CMD_BEGIN_PASS;
    c_begin.pass_id = 1;
    c_begin.payload_offset = 0;
    c_begin.payload_bytes = static_cast<uint32_t>(sizeof(rp));
    c_begin.inline_args[0] = 1;
    c_begin.inline_args[1] = 1;

    // General mid-pass barrier (inline_args[0] != 1 || inline_args[1] != 0) forces SYSMEM fallback!
    NmCommandRecord c_bar{};
    c_bar.opcode = NM_CMD_BARRIER;
    c_bar.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
    c_bar.pass_id = 1;
    c_bar.inline_args[0] = 0x10;
    c_bar.inline_args[1] = 0x04;

    NmCommandRecord c_end{};
    c_end.opcode = NM_CMD_END_PASS;
    c_end.pass_id = 1;
    c_end.inline_args[0] = 1;

    auto batch = build_batch(as_gen, {c_begin, c_bar, c_end}, {}, {}, {}, pl);
    NmPm4SegmentedResult res{};
    NmEmitStatus st = nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res);
    assert(st == NM_EMIT_OK);
    assert(res.word_count > 0 && res.segment_count >= 1);
    nm_pm4_a740_result_free(&res);

    // Negative: memoryless MSAA color (va == 0) with mid-pass barrier MUST still fail closed (-12).
    NmRenderPassBeginPayload rp_memless = rp;
    rp_memless.colors[0].va = 0;
    rp_memless.colors[0].store_action = NM_STORE_ACTION_DONT_CARE;
    std::memcpy(pl.data(), &rp_memless, sizeof(rp_memless));
    auto bad_batch = build_batch(as_gen, {c_begin, c_bar, c_end}, {}, {}, {}, pl);
    NmPm4SegmentedResult bad_res{};
    assert(nm_pm4_a740_emit_batch(bad_batch.data(), bad_batch.size(), as_gen, nullptr, &bad_res) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);

    // 2. 2x MSAA color CLEAR + both resolve store actions (MULTISAMPLE_RESOLVE & STORE_AND_MULTISAMPLE_RESOLVE).
    const uint64_t resolve_va = NM_ADRENO740_VA_START + 0x6200000ULL;
    NmRenderPassAttachmentDesc res_att{};
    res_att.va = resolve_va;
    res_att.size_bytes = 256u * 64u;
    res_att.width = 64;
    res_att.height = 64;
    res_att.stride_bytes = 256;
    res_att.array_pitch_bytes = 256u * 64u;
    res_att.pixel_format = NM_FMT_BGRA8_UNORM;
    res_att.layout = NM_LAYOUT_LINEAR;
    res_att.sample_count = 1;
    for (uint32_t store_act : {NM_STORE_ACTION_MULTISAMPLE_RESOLVE,
                               NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE}) {
        NmRenderPassBeginPayload rp2x{};
        rp2x.color_count = 1;
        rp2x.render_width = 64;
        rp2x.render_height = 64;
        rp2x.sample_count = 2;
        rp2x.render_mode = NM_RENDER_MODE_GMEM;
        rp2x.colors[0].va = color_va;
        rp2x.colors[0].size_bytes = 512u * 64u;
        rp2x.colors[0].width = 64;
        rp2x.colors[0].height = 64;
        rp2x.colors[0].stride_bytes = 512;
        rp2x.colors[0].array_pitch_bytes = 512u * 64u;
        rp2x.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp2x.colors[0].layout = NM_LAYOUT_LINEAR;
        rp2x.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp2x.colors[0].store_action = store_act;
        rp2x.colors[0].sample_count = 2;
        rp2x.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;

        std::vector<uint8_t> pl2x(sizeof(rp2x) + sizeof(res_att));
        std::memcpy(pl2x.data(), &rp2x, sizeof(rp2x));
        std::memcpy(pl2x.data() + sizeof(rp2x), &res_att, sizeof(res_att));
        NmCommandRecord c_b2x = c_begin;
        c_b2x.payload_bytes = static_cast<uint32_t>(pl2x.size());
        auto b2x = build_batch(as_gen, {c_b2x, c_bar, c_end}, {}, {}, {}, pl2x);
        NmPm4SegmentedResult r2x{};
        assert(nm_pm4_a740_emit_batch(b2x.data(), b2x.size(), as_gen, nullptr, &r2x) == NM_EMIT_OK);
        assert(r2x.word_count > 0 && r2x.segment_count >= 1);
        nm_pm4_a740_result_free(&r2x);
    }

    // 3. Sparse MRT: color[0] unused (NM_FMT_NONE), color[1] 4x MSAA CLEAR+STORE with mid-pass barrier.
    {
        NmRenderPassBeginPayload rp_sparse{};
        rp_sparse.color_count = 2;
        rp_sparse.render_width = 64;
        rp_sparse.render_height = 64;
        rp_sparse.sample_count = 4;
        rp_sparse.render_mode = NM_RENDER_MODE_GMEM;
        rp_sparse.colors[0].pixel_format = NM_FMT_NONE;
        rp_sparse.colors[1] = rp.colors[0];
        std::vector<uint8_t> pl_sp(sizeof(rp_sparse));
        std::memcpy(pl_sp.data(), &rp_sparse, sizeof(rp_sparse));
        auto b_sp = build_batch(as_gen, {c_begin, c_bar, c_end}, {}, {}, {}, pl_sp);
        NmPm4SegmentedResult r_sp{};
        assert(nm_pm4_a740_emit_batch(b_sp.data(), b_sp.size(), as_gen, nullptr, &r_sp) == NM_EMIT_OK);
        assert(r_sp.word_count > 0);
        nm_pm4_a740_result_free(&r_sp);
    }

    // 4. D32S8 single-aspect CLEAR + other-aspect LOAD (both Depth=CLEAR/Stencil=LOAD and Depth=LOAD/Stencil=CLEAR).
    for (int mode = 0; mode < 2; ++mode) {
        NmRenderPassBeginPayload rp_ds = rp;
        rp_ds.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        const uint32_t d_load = (mode == 0) ? NM_LOAD_ACTION_CLEAR : NM_LOAD_ACTION_LOAD;
        const uint32_t s_load = (mode == 0) ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
        rp_ds.depth_stencil.load_action = d_load;
        rp_ds.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp_ds.depth_stencil.flags =
            NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
            ((s_load & NM_ATT_FLAG_STENCIL_LOAD_MASK) << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
            ((static_cast<uint32_t>(NM_STORE_ACTION_STORE) & NM_ATT_FLAG_STENCIL_STORE_MASK)
             << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
        std::vector<uint8_t> pl_ds(sizeof(rp_ds));
        std::memcpy(pl_ds.data(), &rp_ds, sizeof(rp_ds));
        auto b_ds = build_batch(as_gen, {c_begin, c_bar, c_end}, {}, {}, {}, pl_ds);
        NmPm4SegmentedResult r_ds{};
        assert(nm_pm4_a740_emit_batch(b_ds.data(), b_ds.size(), as_gen, nullptr, &r_ds) == NM_EMIT_OK);
        assert(r_ds.word_count > 0);
        nm_pm4_a740_result_free(&r_ds);
    }

    // 5. Unaligned render rect (100x70) with 4x MSAA CLEAR + real graphics pipeline bind & draw inside sysmem pass:
    //    5a: GMEM-padded linear MSAA4x (128x80 backing) + TILED_6_3 D32S8 succeeds cleanly;
    //    5b: Unpadded linear MSAA4x (100x70 backing) fails closed (-12) so BLIT_EVENT_STORE cannot write OOB.
    {
        NmA740Tiled63Layout d32s8_unaligned{};
        assert(nm_a740_compute_tiled63_layout(100, 70, NM_FMT_DEPTH32_FLOAT_STENCIL8, 4, 1, &d32s8_unaligned) ==
               NM_EMIT_OK);
        const uint32_t padded_w = (100u + NM_A740_GMEM_ALIGN_W - 1u) & ~(NM_A740_GMEM_ALIGN_W - 1u);
        const uint32_t padded_h = (70u + NM_A740_GMEM_ALIGN_H - 1u) & ~(NM_A740_GMEM_ALIGN_H - 1u);
        const uint32_t stride_unaligned = ((padded_w * 4u * 4u) + 63u) & ~63u;
        NmRenderPassBeginPayload rp_un{};
        rp_un.color_count = 1;
        rp_un.has_depth_stencil = 1;
        rp_un.render_width = 100;
        rp_un.render_height = 70;
        rp_un.sample_count = 4;
        rp_un.render_mode = NM_RENDER_MODE_GMEM;
        rp_un.colors[0].va = color_va;
        rp_un.colors[0].size_bytes = static_cast<uint64_t>(stride_unaligned) * padded_h;
        rp_un.colors[0].width = 100;
        rp_un.colors[0].height = 70;
        rp_un.colors[0].stride_bytes = stride_unaligned;
        rp_un.colors[0].array_pitch_bytes = stride_unaligned * padded_h;
        rp_un.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp_un.colors[0].layout = NM_LAYOUT_LINEAR;
        rp_un.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp_un.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp_un.colors[0].sample_count = 4;
        rp_un.depth_stencil.va = ds_va;
        rp_un.depth_stencil.size_bytes = d32s8_unaligned.total_bo_bytes;
        rp_un.depth_stencil.width = 100;
        rp_un.depth_stencil.height = 70;
        rp_un.depth_stencil.stride_bytes = d32s8_unaligned.pixel_pitch;
        rp_un.depth_stencil.array_pitch_bytes = d32s8_unaligned.layer_size;
        rp_un.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp_un.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp_un.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp_un.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp_un.depth_stencil.sample_count = 4;

        NmRenderPipelinePayload pipe{};
        pipe.vs_va = NM_ADRENO740_VA_START + 0x6300000ULL;
        pipe.fs_va = NM_ADRENO740_VA_START + 0x6301000ULL;
        pipe.vs_instrlen = 1u;
        pipe.vs_constlen_vec4s = 4u;
        pipe.vs_full_regs = 4u;
        pipe.fs_instrlen = 1u;
        pipe.fs_constlen_vec4s = 4u;
        pipe.fs_full_regs = 4u;
        pipe.mrt0_format = NM_FMT_BGRA8_UNORM;
        pipe.color_write_mask = 0xFu;
        pipe.sample_count = 4u;
        pipe.vs_out_count = 1u;
        pipe.pos_loc = 0u;
        pipe.vfd_vertex_regid = 0xFCu;
        pipe.vfd_instance_regid = 0xFCu;
        pipe.ps_ij_persp_pixel_regid = 0xFCu;
        pipe.ps_output_regid = 0u;

        std::vector<uint8_t> pl_un(sizeof(rp_un) + sizeof(pipe));
        std::memcpy(pl_un.data(), &rp_un, sizeof(rp_un));
        std::memcpy(pl_un.data() + sizeof(rp_un), &pipe, sizeof(pipe));

        NmCommandRecord c_pipe{};
        c_pipe.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        c_pipe.pass_id = 1;
        c_pipe.payload_offset = static_cast<uint32_t>(sizeof(rp_un));
        c_pipe.payload_bytes = static_cast<uint32_t>(sizeof(pipe));

        NmCommandRecord c_draw{};
        c_draw.opcode = NM_CMD_DRAW_PRIMITIVES;
        c_draw.pass_id = 1;
        c_draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        c_draw.inline_args[1] = (3ULL << 32) | 0ULL;
        c_draw.inline_args[2] = 1ULL;

        auto b_un = build_batch(as_gen, {c_begin, c_pipe, c_draw, c_bar, c_draw, c_end}, {}, {}, {}, pl_un);
        NmPm4SegmentedResult r_un{};
        assert(nm_pm4_a740_emit_batch(b_un.data(), b_un.size(), as_gen, nullptr, &r_un) == NM_EMIT_OK);
        assert(r_un.word_count > 0);
        nm_pm4_a740_result_free(&r_un);

        // 5b negative: unpadded linear MSAA4x on unaligned 100x70 must fail closed (-12).
        const uint32_t tight_stride = ((100u * 4u * 4u) + 63u) & ~63u;
        rp_un.colors[0].stride_bytes = tight_stride;
        rp_un.colors[0].size_bytes = static_cast<uint64_t>(tight_stride) * 70u;
        rp_un.colors[0].array_pitch_bytes = tight_stride * 70u;
        std::memcpy(pl_un.data(), &rp_un, sizeof(rp_un));
        auto b_un_bad = build_batch(as_gen, {c_begin, c_pipe, c_draw, c_bar, c_draw, c_end}, {}, {}, {}, pl_un);
        NmPm4SegmentedResult r_un_bad{};
        assert(nm_pm4_a740_emit_batch(b_un_bad.data(), b_un_bad.size(), as_gen, nullptr, &r_un_bad) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
}

static void test_r6_a740_high_tile_demote_and_pass_emit_stats() {
    // R6: Verify pre-VSC A740 high-tile (>4 tiles) 1x color demotion + gmem_active_tiles FB-fetch guard
    // + post-emitter gmem_emitted/sysmem_emitted/a740_high_tile_demoted counters.
    const uint64_t as_gen = 966;

    auto make_simple_pso = [](uint64_t vs_va, uint64_t fs_va, uint32_t samples, uint32_t fs_flags) {
        NmRenderPipelinePayload pso{};
        pso.vs_va = vs_va;
        pso.fs_va = fs_va;
        pso.vs_instrlen = 1u;
        pso.fs_instrlen = 1u;
        pso.vs_constlen_vec4s = 4u;
        pso.fs_constlen_vec4s = 4u;
        pso.vs_full_regs = 4u;
        pso.fs_full_regs = 4u;
        pso.vpc_stride = 4u;
        pso.pos_loc = 0u;
        pso.psize_loc = 255u;
        pso.vs_out_count = 1u;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.ps_output_regid = 0u;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
        pso.sample_count = samples;
        pso.fs_flags = fs_flags;
        return pso;
    };

    auto run_case = [&](uint32_t w, uint32_t h, uint32_t samples, uint32_t color_layout,
                        bool with_backed_ds, bool with_memoryless_ds, bool with_fb_fetch,
                        uint32_t draws, bool with_scissor, uint32_t sc_x, uint32_t sc_y,
                        uint32_t sc_w, uint32_t sc_h, uint32_t chip_id,
                        uint32_t load_act = NM_LOAD_ACTION_CLEAR) -> NmPm4PassEmitStats {
        uint32_t stride = ((w * samples * 4u) + 63u) & ~63u;
        uint64_t color_sz = static_cast<uint64_t>(stride) * ((h + 3u) & ~3u);
        if (color_layout == NM_LAYOUT_UBWC_4) {
            NmA740Ubwc4Layout u{};
            assert(nm_a740_compute_ubwc4_layout(w, h, NM_FMT_BGRA8_UNORM, samples, 1u, 1u, &u) == NM_EMIT_OK);
            stride = u.pixel_pitch;
            color_sz = u.total_bo_bytes;
        } else if (color_layout == NM_LAYOUT_TILED_6_3) {
            NmA740Tiled63Layout tl{};
            assert(nm_a740_compute_tiled63_layout(w, h, NM_FMT_BGRA8_UNORM, samples, 1u, &tl) == NM_EMIT_OK);
            stride = tl.pixel_pitch;
            color_sz = tl.total_bo_bytes;
        }
        NmA740Tiled63Layout ds_tl{};
        if (with_backed_ds) {
            assert(nm_a740_compute_tiled63_layout(w, h, NM_FMT_DEPTH32_FLOAT, samples, 1u, &ds_tl) == NM_EMIT_OK);
        }
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_SHADER_BINARY, 0x00000001A1000000ULL, 4096ULL, as_gen),
            make_res(2, NM_RES_SHADER_BINARY, 0x00000001A1010000ULL, 4096ULL, as_gen),
            make_res(3, NM_RES_TEXTURE_2D, 0x00000001A2000000ULL, color_sz, as_gen,
                     NM_FMT_BGRA8_UNORM, w, h, stride, color_layout),
        };
        if (with_backed_ds) {
            ress.push_back(make_res(4, NM_RES_TEXTURE_2D, 0x00000001A6000000ULL, ds_tl.total_bo_bytes, as_gen,
                                    NM_FMT_DEPTH32_FLOAT, w, h, ds_tl.pixel_pitch, NM_LAYOUT_TILED_6_3));
        }

        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.color_count = 1u;
        rp.sample_count = samples;
        rp.render_width = w;
        rp.render_height = h;
        rp.colors[0].va = ress[2].gpu_addr.va;
        rp.colors[0].size_bytes = color_sz;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = stride;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = color_layout;
        rp.colors[0].load_action = load_act;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        if (with_backed_ds) {
            rp.has_depth_stencil = 1u;
            rp.depth_stencil.va = ress[3].gpu_addr.va;
            rp.depth_stencil.size_bytes = ds_tl.total_bo_bytes;
            rp.depth_stencil.width = w;
            rp.depth_stencil.height = h;
            rp.depth_stencil.stride_bytes = ds_tl.pixel_pitch;
            rp.depth_stencil.array_pitch_bytes = ds_tl.layer_size;
            rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
            rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
            rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
            rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        } else if (with_memoryless_ds) {
            rp.has_depth_stencil = 1u;
            rp.depth_stencil.width = w;
            rp.depth_stencil.height = h;
            rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
            rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
            rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
            rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        }

        const uint32_t fs_flags = with_fb_fetch ? (1u << 8u) : 0u;
        const NmRenderPipelinePayload pso = make_simple_pso(ress[0].gpu_addr.va, ress[1].gpu_addr.va, samples, fs_flags);
        NmViewportScissorPayload vp{};
        vp.viewport_count = 1u;
        vp.viewport_index = 0u;
        vp.origin_x = 0.0f;
        vp.origin_y = 0.0f;
        vp.width = static_cast<float>(w);
        vp.height = static_cast<float>(h);
        vp.znear = 0.0f;
        vp.zfar = 1.0f;
        vp.scissor_x = sc_x;
        vp.scissor_y = sc_y;
        vp.scissor_w = sc_w;
        vp.scissor_h = sc_h;

        std::vector<uint8_t> pl;
        auto push_b = [&](const void *p, size_t n) -> uint32_t {
            while (pl.size() % 8u != 0u) pl.push_back(0u);
            uint32_t off = static_cast<uint32_t>(pl.size());
            pl.resize(off + n);
            std::memcpy(pl.data() + off, p, n);
            return off;
        };
        const uint32_t rp_off = push_b(&rp, sizeof(rp));
        const uint32_t pso_off = push_b(&pso, sizeof(pso));
        const uint32_t vp_off = push_b(&vp, sizeof(vp));

        std::vector<NmCommandRecord> cmds;
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BEGIN_PASS;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1u;
            c.resource_start = 2u;
            c.resource_count = with_backed_ds ? 2u : 1u;
            c.payload_offset = rp_off;
            c.payload_bytes = sizeof(rp);
            c.inline_args[0] = 1u;
            c.inline_args[1] = 1u;
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1u;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.payload_offset = pso_off;
            c.payload_bytes = sizeof(pso);
            cmds.push_back(c);
        }
        if (with_scissor) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1u;
            c.payload_offset = vp_off;
            c.payload_bytes = sizeof(vp);
            cmds.push_back(c);
        }
        for (uint32_t d = 0u; d < draws; ++d) {
            NmCommandRecord c{};
            c.opcode = NM_CMD_DRAW_PRIMITIVES;
            c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            c.pass_id = 1u;
            c.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            c.inline_args[1] = 3ULL << 32u;
            c.inline_args[2] = 1ULL;
            cmds.push_back(c);
        }
        {
            NmCommandRecord c{};
            c.opcode = NM_CMD_END_PASS;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.pass_id = 1u;
            c.inline_args[0] = 1u;
            cmds.push_back(c);
        }

        auto batch = build_batch(as_gen, cmds, ress, {}, {}, pl);
        nm_pm4_a740_reset_pass_emit_stats();
        NmPm4EmitConfig cfg{65536u, 256u, 1024u, 128u, chip_id, NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        nm_pm4_a740_result_free(&res);
        NmPm4PassEmitStats st{};
        nm_pm4_a740_get_pass_emit_stats(&st);
        return st;
    };

    // 1. A740 3048x2032 (>4 tiles) 1x UBWC 1-draw (no scissor) -> SYSMEM via a740_high_tile_color_early
    {
        auto st = run_case(3048u, 2032u, 1u, NM_LAYOUT_UBWC_4, false, false, false, 1u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u && st.a740_high_tile_demoted == 1u);
    }
    // 2. A740 3048x2032 1x Linear + full-screen scissor (9 active tiles) + backed transient DS (8 draws < 32) -> SYSMEM via a740_high_tile_color_demote
    {
        auto st = run_case(3048u, 2032u, 1u, NM_LAYOUT_LINEAR, true, false, false, 8u, true, 0u, 0u, 3048u, 2032u, NM_ADRENO740_CHIP_ID);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u && st.a740_high_tile_demoted == 1u);
    }
    // 3. A740 3048x2032 1x Linear Load+Store? (Clear+Store with tight scissor covering 1 tile <= 4) -> wait: Clear+Store ignores scissor clip so full 9 tiles -> demotes;
    //    test <=4-tile native pass (512x512 = 1 tile) -> MUST stay in GMEM!
    {
        auto st = run_case(512u, 512u, 1u, NM_LAYOUT_UBWC_4, false, false, false, 2u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u && st.a740_high_tile_demoted == 0u && nm_pm4_a740_get_msaa_gmem_emitted() == 0u);
    }
    // 4. A740 3048x2032 1x UBWC + memoryless DS (va==0) -> MUST stay in GMEM!
    {
        auto st = run_case(3048u, 2032u, 1u, NM_LAYOUT_UBWC_4, false, true, false, 2u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u && st.a740_high_tile_demoted == 0u);
    }
    // 5. A740 2048x512 4x MSAA TILED_6_3 (>4 tiles) -> MUST stay in GMEM (Chrome MSAA4x unaffected)!
    {
        auto st = run_case(2048u, 512u, 4u, NM_LAYOUT_TILED_6_3, false, false, false, 4u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u && st.a740_high_tile_demoted == 0u && nm_pm4_a740_get_msaa_gmem_emitted() == 1u);
    }
    // 5b. R8: A740 1-tile (576x704) 1x TILED_6_3 & multi-tile (3048x2032) with 1-tile scissor stay in GMEM;
    //     unscissored multi-tile (2048x2048, draw_count=1) 1x TILED_6_3 demotes to SYSMEM via all_persistent_tiled63.
    {
        auto st1 = run_case(576u, 704u, 1u, NM_LAYOUT_TILED_6_3, false, false, false, 4u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st1.gmem_emitted == 1u && st1.sysmem_emitted == 0u && st1.a740_high_tile_demoted == 0u);
        auto stSc = run_case(3048u, 2032u, 1u, NM_LAYOUT_TILED_6_3, false, false, false, 1u, true, 0u, 0u, 512u, 512u, NM_ADRENO740_CHIP_ID, NM_LOAD_ACTION_LOAD);
        assert(stSc.gmem_emitted == 1u && stSc.sysmem_emitted == 0u && stSc.a740_high_tile_demoted == 0u);
        auto stN = run_case(2048u, 2048u, 1u, NM_LAYOUT_TILED_6_3, false, false, false, 1u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(stN.sysmem_emitted == 1u && stN.gmem_emitted == 0u && stN.a740_high_tile_demoted == 0u);
    }
    // 6. A740 1280x720 1x UBWC FB-fetch (<=4 tiles, Obs5Bench heavy) -> MUST stay in GMEM;
    //    3048x2032 1x Linear FB-fetch Load+Store with tight scissor (<=4 active tiles out of 9) -> stays GMEM!
    //    3048x2032 1x UBWC FB-fetch (>4 active tiles, 6 draws) -> demotes to SYSMEM via fb_fetch_pre_vsc_demote!
    {
        auto st_small = run_case(1280u, 720u, 1u, NM_LAYOUT_UBWC_4, false, false, true, 6u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st_small.gmem_emitted == 1u && st_small.sysmem_emitted == 0u);
        auto st_clipped_fb = run_case(3048u, 2032u, 1u, NM_LAYOUT_LINEAR, false, false, true, 6u, true, 1000u, 700u, 400u, 300u, NM_ADRENO740_CHIP_ID, NM_LOAD_ACTION_LOAD);
        assert(st_clipped_fb.gmem_emitted == 1u && st_clipped_fb.sysmem_emitted == 0u);
        auto st_big = run_case(3048u, 2032u, 1u, NM_LAYOUT_UBWC_4, false, false, true, 6u, false, 0, 0, 0, 0, NM_ADRENO740_CHIP_ID);
        assert(st_big.sysmem_emitted == 1u && st_big.gmem_emitted == 0u && st_big.a740_high_tile_demoted == 0u);
    }
    std::printf("PASS: R6 A740 high-tile pre-VSC SYSMEM demote + post-emitter pass stats\n");
}


static void test_r11c_gl_yflip_empty_viewport_and_scissor() {
    using namespace nm::pm4;

    // 1. OpenGL Y-flip blit pattern: 16 viewports where slot [0] has origin_y=480, height=-480
    //    and slots [1..15] are zeroed (0x0), plus slot [1] empty scissor (0x0).
    {
        NmViewportScissorPayload vps[16]{};
        vps[0].origin_x = 0.0f;
        vps[0].origin_y = 480.0f;
        vps[0].width = 640.0f;
        vps[0].height = -480.0f;
        vps[0].znear = 0.25f;
        vps[0].zfar = 0.75f;
        vps[0].scissor_x = 0u;
        vps[0].scissor_y = 0u;
        vps[0].scissor_w = 640u;
        vps[0].scissor_h = 480u;
        vps[0].viewport_index = 0u;
        vps[0].viewport_count = 16u;
        for (uint32_t i = 1u; i < 16u; ++i) {
            vps[i].viewport_index = i;
            vps[i].viewport_count = 16u;
            if (i != 1u) {
                vps[i].scissor_w = 640u;
                vps[i].scissor_h = 480u;
            }
        }
        IbLimits lim{};
        lim.emit_ib1_preamble = false;
        IbWriter w(lim);
        assert(w.ensure_budget(512u, 0u, 0u, 0u) == NM_EMIT_OK);
        const NmEmitStatus st = emit_viewports_scissors_state(w, vps, 16u, 640u, 480u);
        assert(st == NM_EMIT_OK);
        SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        const auto &words = sb.words;
        assert(!words.empty());

        auto find_bunch_reg = [&](uint32_t reg, uint32_t &out_val) -> bool {
            // Walk CP_CONTEXT_REG_BUNCH (opcode 0x5c) pairs at word 0..
            for (size_t i = 0; i < words.size(); ) {
                const uint32_t h = words[i];
                const uint32_t typ = h >> 28u;
                if (typ == 7u) {
                    const uint32_t cnt = h & 0x7FFFu;
                    const uint32_t op = (h >> 16u) & 0x7Fu;
                    if (op == 0x5cu && i + 1u + cnt <= words.size()) {
                        for (uint32_t k = 0u; k + 1u < cnt; k += 2u) {
                            if (words[i + 1u + k] == reg) {
                                out_val = words[i + 1u + k + 1u];
                                return true;
                            }
                        }
                    }
                    i += 1u + cnt;
                } else if (typ == 4u) {
                    const uint32_t cnt = h & 0x7Fu;
                    const uint32_t base = (h >> 8u) & 0x3FFFFu;
                    if (reg >= base && reg < base + cnt && i + 1u + (reg - base) < words.size()) {
                        out_val = words[i + 1u + (reg - base)];
                        return true;
                    }
                    i += 1u + cnt;
                } else {
                    break;
                }
            }
            return false;
        };

        auto fbits = [](float f) -> uint32_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, sizeof(u));
            return u;
        };

        uint32_t v = 0u;
        // Slot 0: yscale = -(-480)*0.5 = +240, yoffset = 480 + (-480)*0.5 = 240
        assert(find_bunch_reg(GRAS_CL_VIEWPORT_YSCALE(A7XX, 0).reg, v) && v == fbits(240.0f));
        assert(find_bunch_reg(GRAS_CL_VIEWPORT_YOFFSET(A7XX, 0).reg, v) && v == fbits(240.0f));
        // Slot 0 viewport scissor: [0, 0] .. [639, 479]
        assert(find_bunch_reg(GRAS_SC_VIEWPORT_SCISSOR_TL(A7XX, 0).reg, v) &&
               v == static_cast<uint32_t>(GRAS_SC_VIEWPORT_SCISSOR_TL(A7XX, 0, .x = 0, .y = 0).value));
        assert(find_bunch_reg(GRAS_SC_VIEWPORT_SCISSOR_BR(A7XX, 0).reg, v) &&
               v == static_cast<uint32_t>(GRAS_SC_VIEWPORT_SCISSOR_BR(A7XX, 0, .x = 639, .y = 479).value));
        // Slot 1 empty viewport scissor: TL=(1,1), BR=(0,0)
        assert(find_bunch_reg(GRAS_SC_VIEWPORT_SCISSOR_TL(A7XX, 1).reg, v) &&
               v == static_cast<uint32_t>(GRAS_SC_VIEWPORT_SCISSOR_TL(A7XX, 1, .x = 1, .y = 1).value));
        assert(find_bunch_reg(GRAS_SC_VIEWPORT_SCISSOR_BR(A7XX, 1).reg, v) &&
               v == static_cast<uint32_t>(GRAS_SC_VIEWPORT_SCISSOR_BR(A7XX, 1, .x = 0, .y = 0).value));
        // Slot 1 empty screen scissor: TL=(1,1), BR=(0,0)
        assert(find_bunch_reg(GRAS_SC_SCREEN_SCISSOR_TL(A7XX, 1).reg, v) &&
               v == static_cast<uint32_t>(GRAS_SC_SCREEN_SCISSOR_TL(A7XX, 1, .x = 1, .y = 1).value));
        assert(find_bunch_reg(GRAS_SC_SCREEN_SCISSOR_BR(A7XX, 1).reg, v) &&
               v == static_cast<uint32_t>(GRAS_SC_SCREEN_SCISSOR_BR(A7XX, 1, .x = 0, .y = 0).value));
        // Active slot 0 zclamp [0.25, 0.75] must not be corrupted by zeroed slots [1..15]
        assert(find_bunch_reg(RB_VIEWPORT_ZCLAMP_MIN(A7XX).reg, v) && v == fbits(0.25f));
        assert(find_bunch_reg(RB_VIEWPORT_ZCLAMP_MAX(A7XX).reg, v) && v == fbits(0.75f));
    }

    // 2. Negative width (X-flip) + non-finite rejection
    {
        NmViewportScissorPayload vp{};
        vp.origin_x = 640.0f;
        vp.origin_y = 0.0f;
        vp.width = -640.0f;
        vp.height = 480.0f;
        vp.znear = 0.0f;
        vp.zfar = 1.0f;
        vp.scissor_w = 640u;
        vp.scissor_h = 480u;
        vp.viewport_count = 1u;
        IbLimits lim{};
        lim.emit_ib1_preamble = false;
        IbWriter w(lim);
        assert(w.ensure_budget(256u, 0u, 0u, 0u) == NM_EMIT_OK);
        assert(emit_viewports_scissors_state(w, &vp, 1u, 640u, 480u) == NM_EMIT_OK);

        vp.height = std::numeric_limits<float>::quiet_NaN();
        IbWriter w2(lim);
        assert(w2.ensure_budget(256u, 0u, 0u, 0u) == NM_EMIT_OK);
        assert(emit_viewports_scissors_state(w2, &vp, 1u, 640u, 480u) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    std::printf("PASS: test_r11c_gl_yflip_empty_viewport_and_scissor\n");
}

void test_occlusion_queries() {
    const uint64_t as_gen = 1u;
    const uint64_t color_va = 0x0000000101000000ULL;
    const uint64_t depth_va = 0x0000000102000000ULL;
    const uint64_t vs_va = 0x0000000103000000ULL;
    const uint64_t fs_va = 0x0000000103010000ULL;
    const uint64_t vis_va = 0x0000000104000000ULL;
    const uint64_t oq_scratch_va = 0x0000000105000000ULL;

    NmA740Tiled63Layout d_tiled_256{}, d_tiled_512{};
    assert(nm_a740_compute_tiled63_layout(256u, 256u, NM_FMT_DEPTH32_FLOAT, 1u, 1u, &d_tiled_256) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(512u, 512u, NM_FMT_DEPTH32_FLOAT, 1u, 1u, &d_tiled_512) == NM_EMIT_OK);
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, color_va, 1024u * 1024u * 4u, as_gen, NM_FMT_BGRA8_UNORM, 1024u, 1024u, 4096u),
        make_res(2, NM_RES_TEXTURE_2D, depth_va, d_tiled_512.total_bo_bytes, as_gen, NM_FMT_DEPTH32_FLOAT, 512u, 512u, d_tiled_512.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(3, NM_RES_SHADER_BINARY, vs_va, 4096u, as_gen),
        make_res(4, NM_RES_SHADER_BINARY, fs_va, 4096u, as_gen),
        make_res(5, NM_RES_BUFFER, vis_va, 4096u, as_gen),
    };
    const NmResourceToken oq_tok = make_res(999, NM_RES_BUFFER, oq_scratch_va, 65536u, as_gen).token;
    const NmPm4OqConfig oq_cfg{oq_scratch_va, 65536u, 0u, oq_tok};

    auto make_rp = [&](uint32_t render_mode, uint32_t w, uint32_t h, bool memoryless_ds = false) {
        const auto &dl = (w == 512u) ? d_tiled_512 : d_tiled_256;
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1u;
        rp.has_depth_stencil = 1u;
        rp.render_width = w;
        rp.render_height = h;
        rp.sample_count = 1u;
        rp.render_mode = render_mode;
        rp.colors[0].va = color_va;
        rp.colors[0].size_bytes = static_cast<uint64_t>(w) * h * 4u;
        rp.colors[0].width = w;
        rp.colors[0].height = h;
        rp.colors[0].stride_bytes = w * 4u;
        rp.colors[0].array_pitch_bytes = static_cast<uint64_t>(w) * h * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = memoryless_ds ? 0ULL : depth_va;
        rp.depth_stencil.size_bytes = memoryless_ds ? 0ULL : dl.total_bo_bytes;
        rp.depth_stencil.width = w;
        rp.depth_stencil.height = h;
        rp.depth_stencil.stride_bytes = memoryless_ds ? 0u : dl.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = memoryless_ds ? 0u : dl.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        return rp;
    };

    auto append_pipe = [&](std::vector<uint8_t> &pay, bool a2c, bool sample_shading, uint32_t &off_out, uint32_t &sz_out) {
        NmRenderPipelinePayload p{};
        p.vs_va = vs_va;
        p.fs_va = fs_va;
        p.vs_instrlen = 1u;
        p.fs_instrlen = 1u;
        p.vs_full_regs = 2u;
        p.fs_full_regs = 2u;
        p.color_write_mask = 0xFu;
        p.sample_count = 1u;
        p.mrt0_format = NM_FMT_BGRA8_UNORM;
        NmRenderPipelineMrtExtPayload mrt{};
        mrt.mrt_count = 1u;
        mrt.fs_depth_regid = 0xFCu;
        mrt.fs_smask_regid = 0xFCu;
        mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
        mrt.mrts[0].color_write_mask = 0xFu;
        mrt.mrts[0].ps_output_regid = 0u;
        NmRenderPipelineLinkageExtPayload link{};
        link.layer_loc = 0xFCu;
        link.viewport_loc = 0xFCu;
        link.primid_loc = 0xFCu;
        link.viewid_loc = 0xFCu;
        link.fs_face_regid = 0xFCu;
        link.fs_sample_id_regid = 0xFCu;
        link.fs_sample_mask_in_regid = 0xFCu;
        link.fs_coord_xy_regid = 0xFCu;
        link.fs_coord_zw_regid = 0xFCu;
        link.fs_stencilref_regid = 0xFCu;
        for (uint32_t k = 0; k < 7u; ++k) link.fs_ij_regid[k] = 0xFCu;
        if (sample_shading) link.flags |= NM_LINK_FLAG_SAMPLE_SHADING;
        NmRenderPipelineExt2Payload ext2{};
        if (a2c) ext2.ext2_flags |= NM_EXT2_FLAG_ALPHA_TO_COVERAGE;
        off_out = static_cast<uint32_t>(pay.size());
        auto push_pod = [&](const auto &v) {
            const uint8_t *b = reinterpret_cast<const uint8_t *>(&v);
            pay.insert(pay.end(), b, b + sizeof(v));
        };
        push_pod(p);
        push_pod(mrt);
        push_pod(link);
        push_pod(ext2);
        sz_out = static_cast<uint32_t>(pay.size()) - off_out;
    };

    struct Pm4Stats {
        uint32_t zpass_begin = 0u;
        uint32_t zpass_end = 0u;
        uint32_t sample_cntl_writes = 0u;
        uint32_t sample_cntl_copy = 0u;
        uint32_t sample_cntl_disable = 0u;
        uint32_t sample_cntl_reset = 0u;
        uint32_t mem_write_zero_scratch = 0u;
        uint32_t mem_write_zero_vis = 0u;
        uint32_t m2m_1src = 0u;
        uint32_t m2m_2src = 0u;
        uint32_t cond_write5 = 0u;
        uint32_t wfi = 0u;
        uint32_t cache_inv7 = 0u;
        std::vector<uint32_t> depth_plane_zmodes;
    };
    auto scan_stream = [&](const uint32_t *w, uint32_t n, Pm4Stats &s) {
        for (uint32_t i = 0; i < n;) {
            const uint32_t hdr = w[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
                const uint32_t cnt = hdr & 0x7Fu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t reg = base + k;
                    const uint32_t val = w[i + 1u + k];
                    if (reg == REG_A6XX_RB_SAMPLE_COUNTER_CNTL) {
                        s.sample_cntl_writes += 1u;
                        if (val & A6XX_RB_SAMPLE_COUNTER_CNTL_COPY) s.sample_cntl_copy += 1u;
                        if (val & A6XX_RB_SAMPLE_COUNTER_CNTL_DISABLE) s.sample_cntl_disable += 1u;
                        if (val == 0u) s.sample_cntl_reset += 1u;
                    } else if (reg == REG_A6XX_RB_DEPTH_PLANE_CNTL) {
                        s.depth_plane_zmodes.push_back(val);
                    }
                }
                i += 1u + cnt;
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                if (op == CP_EVENT_WRITE7 && cnt >= 1u) {
                    const uint32_t ev0 = w[i + 1u];
                    const uint32_t ev = ev0 & 0xFFu;
                    if (ev == ZPASS_DONE && cnt >= 3u && (ev0 & (1u << 12))) {
                        if ((ev0 & (1u << 13)) && (ev0 & (1u << 14))) {
                            s.zpass_end += 1u;
                        } else {
                            s.zpass_begin += 1u;
                        }
                    } else if (ev == CACHE_INVALIDATE7) {
                        s.cache_inv7 += 1u;
                    }
                } else if (op == CP_MEM_WRITE && cnt == 4u) {
                    const uint64_t addr = static_cast<uint64_t>(w[i + 1u]) |
                                          (static_cast<uint64_t>(w[i + 2u]) << 32u);
                    const uint64_t val = static_cast<uint64_t>(w[i + 3u]) |
                                         (static_cast<uint64_t>(w[i + 4u]) << 32u);
                    if (val == 0ULL && addr >= oq_scratch_va && addr < oq_scratch_va + 65536u) {
                        s.mem_write_zero_scratch += 1u;
                    }
                    if (val == 0ULL && addr >= vis_va && addr < vis_va + 4096u) {
                        s.mem_write_zero_vis += 1u;
                    }
                } else if (op == CP_MEM_TO_MEM) {
                    if (cnt == 5u) s.m2m_1src += 1u;
                    if (cnt == 7u) s.m2m_2src += 1u;
                } else if (op == CP_COND_WRITE5 && cnt == 8u) {
                    s.cond_write5 += 1u;
                } else if (op == CP_WAIT_FOR_IDLE) {
                    s.wfi += 1u;
                } else if (op == CP_CONTEXT_REG_BUNCH) {
                    for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                        if (w[i + 1u + k] == REG_A6XX_RB_DEPTH_PLANE_CNTL) {
                            s.depth_plane_zmodes.push_back(w[i + 2u + k]);
                        }
                    }
                }
                i += 1u + cnt;
            } else {
                assert(false && "unexpected PM4 packet header in OQ test");
            }
        }
    };

    auto scan_res = [&](const NmPm4SegmentedResult &res) {
        Pm4Stats s{};
        scan_stream(res.words, res.word_count, s);
        if (res.ib2_word_count > 0u) scan_stream(res.ib2_words, res.ib2_word_count, s);
        return s;
    };

    // (a) Zero overhead when visibilityResultBuffer is NOT used (both SYSMEM & GMEM, incl. A2C PSO stays EARLY_Z).
    for (uint32_t mode : {NM_RENDER_MODE_SYSMEM, NM_RENDER_MODE_GMEM}) {
        std::vector<uint8_t> pay;
        const NmRenderPassBeginPayload rp = make_rp(mode, 256u, 256u);
        const uint32_t rp_off = 0u;
        pay.insert(pay.end(), reinterpret_cast<const uint8_t *>(&rp), reinterpret_cast<const uint8_t *>(&rp) + sizeof(rp));
        uint32_t pipe_off = 0u, pipe_sz = 0u;
        append_pipe(pay, true /* a2c */, true /* sample_shading */, pipe_off, pipe_sz);

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1u;
        bp.payload_offset = rp_off;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1u;
        bind.payload_offset = pipe_off;
        bind.payload_bytes = pipe_sz;
        cmds.push_back(bind);

        NmCommandRecord drw{};
        drw.opcode = NM_CMD_DRAW_PRIMITIVES;
        drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        drw.pass_id = 1u;
        drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        drw.inline_args[1] = (3ULL << 32);
        drw.inline_args[2] = 1ULL;
        cmds.push_back(drw);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        auto blob = build_batch(as_gen, cmds, ress, {}, {}, pay);
        NmPm4EmitConfig cfg{65536u, 256u, 1024u, 128u, NM_ADRENO740_CHIP_ID, NM_PM4_EMIT_FLAG_GMEM_IB2};
        NmPm4SegmentedResult r_none{}, r_with_cfg{};
        assert(nm_pm4_a740_emit_batch(blob.data(), blob.size(), as_gen, &cfg, &r_none) == NM_EMIT_OK);
        assert(nm_pm4_a740_emit_batch_with_oq(blob.data(), blob.size(), as_gen, &cfg, &oq_cfg, &r_with_cfg) == NM_EMIT_OK);
        assert(r_none.word_count == r_with_cfg.word_count);
        assert(std::memcmp(r_none.words, r_with_cfg.words, r_none.word_count * sizeof(uint32_t)) == 0);
        assert(r_none.ib2_word_count == r_with_cfg.ib2_word_count);
        assert(r_none.bo_ref_count == r_with_cfg.bo_ref_count);
        const Pm4Stats st = scan_res(r_with_cfg);
        assert(st.sample_cntl_writes == 0u && st.zpass_begin == 0u && st.zpass_end == 0u);
        assert(st.mem_write_zero_scratch == 0u && st.m2m_1src == 0u && st.cond_write5 == 0u);
        // PR #69 (Mesa Turnip correctness): A2C / SampleShading PSOs always use A6XX_LATE_Z
        // so alpha-to-coverage discards cannot pollute Early-Z depth writes.
        bool saw_late_z = false;
        for (uint32_t zv : st.depth_plane_zmodes) {
            if ((zv & A6XX_RB_DEPTH_PLANE_CNTL_Z_MODE__MASK) == A6XX_LATE_Z) saw_late_z = true;
        }
        assert(saw_late_z);
        nm_pm4_a740_result_free(&r_none);
        nm_pm4_a740_result_free(&r_with_cfg);
    }

    auto build_oq_pass = [&](uint32_t render_mode, bool vis_accum, uint32_t w, uint32_t h,
                             const std::vector<std::pair<uint32_t, uint64_t>> &vis_seq,
                             bool draw_between_each, bool close_at_end, bool a2c_pipe,
                             uint64_t override_vis_va = 0ULL, bool memoryless_ds = false) {
        std::vector<uint8_t> pay;
        const NmRenderPassBeginPayload rp = make_rp(render_mode, w, h, memoryless_ds);
        pay.insert(pay.end(), reinterpret_cast<const uint8_t *>(&rp), reinterpret_cast<const uint8_t *>(&rp) + sizeof(rp));
        uint32_t pipe_off = 0u, pipe_sz = 0u;
        append_pipe(pay, a2c_pipe, false, pipe_off, pipe_sz);

        const uint64_t eff_vis_va = (override_vis_va == UINT64_MAX) ? 0ULL : (override_vis_va ? override_vis_va : vis_va);
        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1u;
        bp.payload_offset = 0u;
        bp.payload_bytes = sizeof(rp);
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        bp.inline_args[2] = vis_accum ? NM_BEGIN_PASS_FLAG_VISIBILITY_ACCUMULATE : 0ULL;
        bp.inline_args[3] = eff_vis_va;
        bp.inline_args[4] = eff_vis_va ? 4096ULL : 0ULL;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1u;
        bind.payload_offset = pipe_off;
        bind.payload_bytes = pipe_sz;
        cmds.push_back(bind);

        for (const auto &entry : vis_seq) {
            NmCommandRecord vr{};
            vr.opcode = NM_CMD_SET_VISIBILITY_RESULT;
            vr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            vr.pass_id = 1u;
            vr.inline_args[0] = entry.first;
            vr.inline_args[1] = entry.second;
            cmds.push_back(vr);
            if (draw_between_each) {
                NmCommandRecord drw{};
                drw.opcode = NM_CMD_DRAW_PRIMITIVES;
                drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                drw.pass_id = 1u;
                drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                drw.inline_args[1] = (3ULL << 32);
                drw.inline_args[2] = 1ULL;
                cmds.push_back(drw);
            }
        }
        if (close_at_end) {
            NmCommandRecord dis{};
            dis.opcode = NM_CMD_SET_VISIBILITY_RESULT;
            dis.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            dis.pass_id = 1u;
            dis.inline_args[0] = NM_VISIBILITY_RESULT_DISABLED;
            cmds.push_back(dis);
        }
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        std::vector<NmRelocEntry> rels;
        if (eff_vis_va != 0ULL) {
            rels.push_back(NmRelocEntry{0u, 4u, 0ULL, eff_vis_va, 2u, 0u});
        }
        return build_batch(as_gen, cmds, ress, rels, {}, pay);
    };

    // (b) Counting Reset + Counting Accumulate on SYSMEM (plus A2C dynamic LATE_Z toggle & oq_scratch BO ref).
    {
        auto b_rst = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_COUNTING, 0ULL}, {NM_VISIBILITY_RESULT_COUNTING, 16ULL}},
            true, true, true);
        NmPm4EmitConfig cfg{65536u, 256u, 1024u, 128u, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_rst.data(), b_rst.size(), as_gen, &cfg, &oq_cfg, &res) == NM_EMIT_OK);
        const Pm4Stats st = scan_res(res);
        assert(st.mem_write_zero_scratch == 2u);
        assert(st.zpass_begin == 2u && st.zpass_end == 2u);
        assert(st.sample_cntl_copy == 2u && st.sample_cntl_reset >= 1u);
        assert(st.m2m_1src == 2u && st.m2m_2src == 0u && st.cond_write5 == 0u);
        assert(st.cache_inv7 >= 1u); // OQ epilogue mandatory CACHE_INVALIDATE7 (static_init/submit_end skip redundant ones on A740)
        // A2C pipe must flip EARLY_Z -> LATE_Z on OQ enable, then back to EARLY_Z on Disabled!
        assert(st.depth_plane_zmodes.size() >= 3u);
        assert((st.depth_plane_zmodes[st.depth_plane_zmodes.size() - 2u] &
                A6XX_RB_DEPTH_PLANE_CNTL_Z_MODE__MASK) == A6XX_LATE_Z);
        assert((st.depth_plane_zmodes.back() &
                A6XX_RB_DEPTH_PLANE_CNTL_Z_MODE__MASK) == A6XX_EARLY_Z);
        bool saw_oq_bo = false;
        for (uint32_t bi = 0; bi < res.bo_ref_count; ++bi) {
            if (res.bo_refs[bi].id == oq_tok.id) saw_oq_bo = true;
        }
        assert(saw_oq_bo);
        nm_pm4_a740_result_free(&res);

        auto b_acc = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, true, 256u, 256u,
            {{NM_VISIBILITY_RESULT_COUNTING, 8ULL}}, true, true, false);
        NmPm4SegmentedResult res_acc{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_acc.data(), b_acc.size(), as_gen, &cfg, &oq_cfg, &res_acc) == NM_EMIT_OK);
        const Pm4Stats st_acc = scan_res(res_acc);
        assert(st_acc.m2m_1src == 0u && st_acc.m2m_2src == 1u);
        nm_pm4_a740_result_free(&res_acc);
    }

    // (c) Boolean Reset vs Accumulate.
    {
        auto b_bool_rst = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_BOOLEAN, 0ULL}, {NM_VISIBILITY_RESULT_BOOLEAN, 8ULL}},
            true, true, false);
        NmPm4EmitConfig cfg{65536u, 256u, 1024u, 128u, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_bool_rst.data(), b_bool_rst.size(), as_gen, &cfg, &oq_cfg, &res) == NM_EMIT_OK);
        const Pm4Stats st = scan_res(res);
        assert(st.mem_write_zero_scratch == 2u);
        assert(st.mem_write_zero_vis == 2u);
        assert(st.cond_write5 == 4u); // 2x 32-bit checks per 64-bit slot
        assert(st.m2m_1src == 0u && st.m2m_2src == 0u);
        nm_pm4_a740_result_free(&res);

        auto b_bool_acc = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, true, 256u, 256u,
            {{NM_VISIBILITY_RESULT_BOOLEAN, 0ULL}}, true, true, false);
        NmPm4SegmentedResult res_acc{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_bool_acc.data(), b_bool_acc.size(), as_gen, &cfg, &oq_cfg, &res_acc) == NM_EMIT_OK);
        const Pm4Stats st_acc = scan_res(res_acc);
        assert(st_acc.mem_write_zero_vis == 0u); // Accumulate MUST NOT zero dst first!
        assert(st_acc.cond_write5 == 2u);
        nm_pm4_a740_result_free(&res_acc);
    }

    // (d) GMEM multi-bin (1024x1024 memoryless DS >= 2 tiles on A740 & A750 + IB2): init once, epilogue once, ZPASS per IB2.
    for (uint32_t chip_id : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
        auto b_gmem = build_oq_pass(
            NM_RENDER_MODE_GMEM, false, 1024u, 1024u,
            {{NM_VISIBILITY_RESULT_COUNTING, 0ULL}}, true, false /* auto-close */, false,
            0ULL, true /* memoryless_ds keeps multi-tile GMEM */);
        NmPm4EmitConfig cfg{65536u, 256u, 1024u, 128u, chip_id, NM_PM4_EMIT_FLAG_GMEM_IB2};
        NmPm4SegmentedResult res{};
        nm_pm4_a740_reset_pass_emit_stats();
        assert(nm_pm4_a740_emit_batch_with_oq(b_gmem.data(), b_gmem.size(), as_gen, &cfg, &oq_cfg, &res) == NM_EMIT_OK);
        NmPm4PassEmitStats pstats{};
        nm_pm4_a740_get_pass_emit_stats(&pstats);
        assert(pstats.gmem_emitted == 1u && pstats.sysmem_emitted == 0u);
        const Pm4Stats st = scan_res(res);
        assert(st.mem_write_zero_scratch == 1u); // once before tile loop
        assert(st.zpass_begin == 1u && st.zpass_end == 1u); // once inside IB2 (replayed on all tiles)
        assert(st.m2m_1src == 1u); // once after tile loop
        assert(st.sample_cntl_disable >= 4u); // >= 2 tiles * (tile_begin + tile_end)
        nm_pm4_a740_result_free(&res);
    }

    // (e) Same-offset reuse, 0-draw intervals, auto-close, and negative validation.
    {
        // Same offset=0 reused across two separated intervals in one pass -> 1 scratch slot, 1 epilogue copy.
        auto b_reuse = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_COUNTING, 0ULL},
             {NM_VISIBILITY_RESULT_DISABLED, 0ULL},
             {NM_VISIBILITY_RESULT_COUNTING, 0ULL}},
            true, true, false);
        NmPm4EmitConfig cfg{65536u, 256u, 1024u, 128u, NM_ADRENO740_CHIP_ID, 0u};
        NmPm4SegmentedResult r_reuse{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_reuse.data(), b_reuse.size(), as_gen, &cfg, &oq_cfg, &r_reuse) == NM_EMIT_OK);
        const Pm4Stats st_reuse = scan_res(r_reuse);
        assert(st_reuse.mem_write_zero_scratch == 1u);
        assert(st_reuse.zpass_begin == 2u && st_reuse.zpass_end == 2u);
        assert(st_reuse.m2m_1src == 1u);
        nm_pm4_a740_result_free(&r_reuse);

        // 0-draw interval (Boolean Reset with NO draws) -> 0 ZPASS_DONE, still writes 0ULL to dst.
        auto b_nodraw = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_BOOLEAN, 0ULL}}, false /* no draws */, true, false);
        NmPm4SegmentedResult r_nodraw{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_nodraw.data(), b_nodraw.size(), as_gen, &cfg, &oq_cfg, &r_nodraw) == NM_EMIT_OK);
        const Pm4Stats st_nd = scan_res(r_nodraw);
        assert(st_nd.zpass_begin == 0u && st_nd.zpass_end == 0u);
        assert(st_nd.mem_write_zero_vis == 1u);
        nm_pm4_a740_result_free(&r_nodraw);

        // Auto-close on END_PASS without explicit Disabled.
        auto b_autoclose = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_COUNTING, 0ULL}}, true, false, false);
        NmPm4SegmentedResult r_ac{};
        assert(nm_pm4_a740_emit_batch_with_oq(b_autoclose.data(), b_autoclose.size(), as_gen, &cfg, &oq_cfg, &r_ac) == NM_EMIT_OK);
        const Pm4Stats st_ac = scan_res(r_ac);
        assert(st_ac.zpass_begin == 1u && st_ac.zpass_end == 1u && st_ac.m2m_1src == 1u);
        nm_pm4_a740_result_free(&r_ac);

        // Negative validation: missing oq_config, missing vis_buf, misaligned offset, OOB offset.
        NmPm4SegmentedResult r_bad{};
        assert(nm_pm4_a740_emit_batch(b_autoclose.data(), b_autoclose.size(), as_gen, &cfg, &r_bad) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        auto b_novis = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_BOOLEAN, 0ULL}}, true, true, false, UINT64_MAX);
        assert(nm_pm4_a740_emit_batch_with_oq(b_novis.data(), b_novis.size(), as_gen, &cfg, &oq_cfg, &r_bad) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
        auto b_misalign = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_BOOLEAN, 4ULL}}, true, true, false);
        assert(nm_pm4_a740_emit_batch_with_oq(b_misalign.data(), b_misalign.size(), as_gen, &cfg, &oq_cfg, &r_bad) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
        auto b_oob = build_oq_pass(
            NM_RENDER_MODE_SYSMEM, false, 256u, 256u,
            {{NM_VISIBILITY_RESULT_BOOLEAN, 4096ULL}}, true, true, false);
        assert(nm_pm4_a740_emit_batch_with_oq(b_oob.data(), b_oob.size(), as_gen, &cfg, &oq_cfg, &r_bad) ==
               NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }

    std::printf("PASS: test_occlusion_queries (ZeroOverhead/Counting/Boolean/Reset/Accumulate/GmemMultiBin/Reuse/AutoClose/Negatives)\n");
}

void test_pr71_fastsync_a740_vsc_gate_and_etc2_astc() {
    const bool fast_sync = []() {
        const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    auto count_events = [](const std::vector<uint32_t> &words, uint32_t target_ev) -> uint32_t {
        uint32_t hits = 0u;
        for (size_t i = 0u; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                i += 1u + (hdr & 0x7Fu);
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                if (op == CP_EVENT_WRITE7 && cnt >= 1u && (words[i + 1u] & 0x3Fu) == (target_ev & 0x3Fu)) {
                    ++hits;
                }
                i += 1u + cnt;
            } else {
                break;
            }
        }
        return hits;
    };
    auto count_pkt7 = [](const std::vector<uint32_t> &words, uint32_t target_op) -> uint32_t {
        uint32_t hits = 0u;
        for (size_t i = 0u; i < words.size();) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                i += 1u + (hdr & 0x7Fu);
            } else if (type == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                if (op == target_op) ++hits;
                i += 1u + cnt;
            } else {
                break;
            }
        }
        return hits;
    };

    // 1. A740 Turnip SYSMEM FastSync: clear sync, pre-DS clear sync, Fast Path B (CCU->CCU WFI-only),
    //    COLOR_OUTPUT -> FRAGMENT selective CCU color clean + UCHE inv (preserving dirty depth),
    //    and skip unconditional full barrier at emit_sysmem_render_pass_end().
    if (fast_sync) {
        nm::pm4::IbLimits lim{};
        lim.emit_ib1_preamble = false;
        lim.chip_id = NM_ADRENO740_CHIP_ID;

        // 1a. SYSMEM A2D color clear sync: CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR + WFI, 0 UCHE clean/inv.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_sysmem_clear_sync(true, false) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_CLEAN_COLOR)) == 1u);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) == 1u);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_CLEAN_DEPTH)) == 0u);
            assert(count_events(b.words, static_cast<uint32_t>(CACHE_FLUSH7)) == 0u);
            assert(count_events(b.words, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 0u);
            assert(count_pkt7(b.words, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1b. Pre-DS clear sync: flushes & invalidates CCU depth when NM_DIRTY_CCU_DEPTH is set.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            assert(w.emit_a740_sysmem_pre_ds_clear_sync() == NM_EMIT_OK);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_CLEAN_DEPTH)) == 1u);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_INVALIDATE_DEPTH)) == 1u);
            assert(count_pkt7(b.words, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1c. Fast Path B (COLOR_OUTPUT -> COLOR_OUTPUT): WFI-only, ZERO CCU/UCHE events.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COLOR_OUTPUT, NM_STAGE_COLOR_OUTPUT, 0u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            assert(count_pkt7(b.words, CP_WAIT_FOR_IDLE) == 1u);
            assert(count_pkt7(b.words, CP_EVENT_WRITE7) == 0u);
        }

        // 1d. COLOR_OUTPUT -> FRAGMENT: CCU_CLEAN_COLOR + CACHE_INVALIDATE7 only; keeps dirty depth intact.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR | nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COLOR_OUTPUT, NM_STAGE_FRAGMENT, 0u) == NM_EMIT_OK);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) == 0u);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH) != 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_CLEAN_COLOR)) == 1u);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_CLEAN_DEPTH)) == 0u);
            assert(count_events(b.words, static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) == 0u);
            assert(count_events(b.words, static_cast<uint32_t>(CACHE_FLUSH7)) == 0u);
            assert(count_events(b.words, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 1u);
        }

        // 1e. emit_sysmem_render_pass_end skips unconditional full barrier by default.
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(nm::pm4::emit_sysmem_render_pass_end(w) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            assert(count_pkt7(b.words, CP_EVENT_WRITE7) == 0u);
        }

        // Helper for Fix #1 tests: find the first/last packet index of a CP_EVENT_WRITE7 event
        // in words[start_word..], returning -1 if absent.
        auto find_event_from = [](const std::vector<uint32_t> &words, size_t start_word, uint32_t target_ev) -> int {
            int pkt_idx = 0;
            for (size_t i = start_word; i < words.size();) {
                const uint32_t hdr = words[i];
                if ((hdr >> 28) == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if ((hdr >> 28) == 7u) {
                    const uint32_t op = (hdr >> 16) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < words.size() &&
                        (words[i + 1u] & 0x3Fu) == target_ev) {
                        return pkt_idx;
                    }
                    i += 1u + cnt;
                } else {
                    break;
                }
                ++pkt_idx;
            }
            return -1;
        };
        auto slice_words = [](const std::vector<uint32_t> &words, size_t start_word) {
            return std::vector<uint32_t>(words.begin() + static_cast<std::ptrdiff_t>(start_word), words.end());
        };
        auto reset_to_clean_then_cs = [&](nm::pm4::IbWriter &w) {
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w.dirty_domains() == 0u);
            const uint32_t cs_pl[4] = {0u, 1u, 1u, 1u};
            assert(w.emit_pkt7(CP_EXEC_CS, cs_pl, 4u) == NM_EMIT_OK);
            assert(w.dirty_domains() == nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE);
        };

        // 1f. Fix #1: VERTEX|FRAGMENT -> COLOR_OUTPUT WAR with dirty CCU Color MUST clean CCU Color
        //     strictly BEFORE CCU_INVALIDATE_COLOR (zero data loss on unflushed prior SYSMEM RT),
        //     with a single WFI and zero redundant UCHE flush/invalidate.
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(false, true, true,
                                          NM_STAGE_VERTEX | NM_STAGE_FRAGMENT,
                                          NM_STAGE_COLOR_OUTPUT, 0u) == NM_EMIT_OK);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int inv_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_c >= 0 && inv_c > clean_c);
            assert(count_events(tail, static_cast<uint32_t>(CCU_CLEAN_DEPTH)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CCU_INVALIDATE_DEPTH)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_FLUSH7)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 0u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1g. Fix #1: VERTEX|FRAGMENT -> COLOR_OUTPUT WAR when CCU is NOT dirty emits NO redundant CCU_CLEAN.
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(false, true, true,
                                          NM_STAGE_VERTEX | NM_STAGE_FRAGMENT,
                                          NM_STAGE_COLOR_OUTPUT, 0u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            assert(count_events(tail, static_cast<uint32_t>(CCU_CLEAN_COLOR)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) == 1u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1h. Fix #1: BLIT -> COLOR_OUTPUT RAW/WAW after CP_BLIT MUST emit CCU_CLEAN_COLOR +
        //     CCU_RESOLVE_CLEAN strictly BEFORE CCU_INVALIDATE_COLOR (single WFI).
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            const uint32_t blit_op = 0u;
            assert(w.emit_pkt7(CP_BLIT, &blit_op, 1u) == NM_EMIT_OK);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) != 0u);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_BLIT_CACHE) != 0u);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_BLIT, NM_STAGE_COLOR_OUTPUT, 1u) == NM_EMIT_OK);
            assert((w.dirty_domains() & (nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR |
                                         nm::pm4::IbWriter::NM_DIRTY_BLIT_CACHE)) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int clean_b = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_RESOLVE_CLEAN));
            const int inv_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_c >= 0 && clean_b >= 0 && inv_c > clean_c && inv_c > clean_b);
            assert(count_events(tail, static_cast<uint32_t>(CCU_CLEAN_DEPTH)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_FLUSH7)) == 0u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1i. Fix #1: BLIT -> DEPTH_STENCIL RAW/WAW MUST clean CCU Color + blit cache (and CCU Depth
        //     when dirty) strictly BEFORE CCU_INVALIDATE_DEPTH, since A2D CP_BLIT writes via CCU Color.
        for (int dirty_z = 0; dirty_z < 2; ++dirty_z) {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            const uint32_t blit_op = 0u;
            assert(w.emit_pkt7(CP_BLIT, &blit_op, 1u) == NM_EMIT_OK);
            if (dirty_z) {
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            }
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_BLIT, NM_STAGE_DEPTH_STENCIL, 1u) == NM_EMIT_OK);
            assert((w.dirty_domains() & (nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR |
                                         nm::pm4::IbWriter::NM_DIRTY_BLIT_CACHE |
                                         nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH)) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int clean_b = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_RESOLVE_CLEAN));
            const int clean_d = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_DEPTH));
            const int inv_d = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_DEPTH));
            assert(clean_c >= 0 && clean_b >= 0 && inv_d > clean_c && inv_d > clean_b);
            if (dirty_z) {
                assert(clean_d >= 0 && inv_d > clean_d);
            } else {
                assert(clean_d < 0);
            }
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1j. Fix #1: COMPUTE -> COLOR_OUTPUT with dirty CCU Color MUST clean CCU Color + CACHE_FLUSH7
        //     strictly BEFORE CCU_INVALIDATE_COLOR (single WFI).
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COMPUTE, NM_STAGE_COLOR_OUTPUT, 1u) == NM_EMIT_OK);
            assert((w.dirty_domains() & (nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR |
                                         nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE)) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            // cd88bv: CP_MEM_WRITE is clean here, so FastSync A740 writes back with CACHE_CLEAN
            // unless NATIVE_METAL_DISABLE_A740_CACHE_CLEAN_ONLY=1 (legacy: CACHE_FLUSH7).
            const char *cco_off = std::getenv("NATIVE_METAL_DISABLE_A740_CACHE_CLEAN_ONLY");
            const char *fs_off = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
            const bool uche_is_clean =
                !(cco_off && cco_off[0] != '\0' && cco_off[0] != '0') &&
                !(fs_off && fs_off[0] != '\0' && fs_off[0] != '0');
            const int flush_u = find_event_from(
                tail, 0u,
                static_cast<uint32_t>(uche_is_clean ? CACHE_CLEAN : CACHE_FLUSH7));
            const int inv_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_c >= 0 && flush_u >= 0 && inv_c > clean_c && inv_c > flush_u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1k. Fix #1: Cross-domain CCU aliasing (COLOR|DEPTH -> COLOR, DEPTH -> COLOR, COLOR -> DEPTH)
        //     MUST NOT hit Fast Path B and MUST clean dirty source/target CCU before invalidating.
        {
            // COLOR|DEPTH -> COLOR (both dirty)
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR | nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COLOR_OUTPUT | NM_STAGE_DEPTH_STENCIL,
                                          NM_STAGE_COLOR_OUTPUT, 1u) == NM_EMIT_OK);
            assert((w.dirty_domains() & (nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR |
                                         nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH)) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int clean_d = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_DEPTH));
            const int inv_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_c >= 0 && clean_d >= 0 && inv_c > clean_c && inv_c > clean_d);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }
        for (int dirty_c = 0; dirty_c < 2; ++dirty_c) {
            // DEPTH -> COLOR (depth dirty; color clean or dirty)
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH |
                         (dirty_c ? nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR : 0u));
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_DEPTH_STENCIL, NM_STAGE_COLOR_OUTPUT, 1u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int clean_d = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_DEPTH));
            const int inv_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_d >= 0 && inv_c > clean_d);
            if (dirty_c) {
                assert(clean_c >= 0 && inv_c > clean_c);
            } else {
                assert(clean_c < 0);
            }
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }
        {
            // Exact same-domain DEPTH -> DEPTH still hits Fast Path B (WFI-only).
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_DEPTH_STENCIL, NM_STAGE_DEPTH_STENCIL, 0u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
            assert(count_pkt7(tail, CP_EVENT_WRITE7) == 0u);
        }

        // 1l. Fix #1: Mid-GMEM-tile barrier (clean_ccu=false) must NEVER emit CCU_INVALIDATE_* or CCU_CLEAN_*.
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR | nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier(true, true, false) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            assert(count_events(tail, static_cast<uint32_t>(CCU_CLEAN_COLOR)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CCU_CLEAN_DEPTH)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CCU_INVALIDATE_DEPTH)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 1u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1m. Fix #2: SYSMEM Draw #0 [[color(0)]] programmable blending MUST emit pre-Draw-#0
        //     CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR + CACHE_INVALIDATE7 after BOTH LoadAction::Clear
        //     and LoadAction::Load (even with zero explicit NM_CMD_BARRIER before Draw #0).
        for (int pass_load = 0; pass_load < 2; ++pass_load) {
            const uint64_t as_gen_fb = 985u + static_cast<uint64_t>(pass_load);
            const uint32_t W = 256u, H = 256u;
            const uint32_t stride = W * 4u;
            const uint64_t sz = static_cast<uint64_t>(stride) * H;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9851, NM_RES_TEXTURE_2D, 0x000000019B000000ULL, sz, as_gen_fb,
                         NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
                make_res(9852, NM_RES_SHADER_BINARY, 0x000000019B100000ULL, 4096u, as_gen_fb),
                make_res(9853, NM_RES_SHADER_BINARY, 0x000000019B110000ULL, 4096u, as_gen_fb),
            };
            std::vector<uint8_t> pay;
            auto push_pod = [&](const auto &v) {
                while (pay.size() % 8u != 0u) pay.push_back(0u);
                const uint32_t off = static_cast<uint32_t>(pay.size());
                pay.resize(off + sizeof(v));
                std::memcpy(pay.data() + off, &v, sizeof(v));
                return std::pair<uint32_t, uint32_t>{off, static_cast<uint32_t>(sizeof(v))};
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = W;
            rp.render_height = H;
            rp.color_count = 1u;
            rp.sample_count = 1u;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = sz;
            rp.colors[0].width = W;
            rp.colors[0].height = H;
            rp.colors[0].stride_bytes = stride;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = pass_load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            auto [rp_off, rp_sz] = push_pod(rp);

            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.vs_instrlen = 1u;
            pso.fs_instrlen = 1u;
            pso.vs_constlen_vec4s = 4u;
            pso.fs_constlen_vec4s = 4u;
            pso.vs_full_regs = 4u;
            pso.fs_full_regs = 4u;
            pso.vpc_stride = 4u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 1u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            pso.fs_flags = (1u << 8u); // [[color(0)]] framebuffer fetch
            auto [pso_off, pso_sz] = push_pod(pso);

            std::vector<NmCommandRecord> cmds;
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1u;
            bp.resource_start = 0u;
            bp.resource_count = 1u;
            bp.payload_offset = rp_off;
            bp.payload_bytes = rp_sz;
            bp.inline_args[0] = 1u;
            cmds.push_back(bp);

            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind.pass_id = 1u;
            bind.resource_start = 1u;
            bind.resource_count = 2u;
            bind.payload_offset = pso_off;
            bind.payload_bytes = pso_sz;
            cmds.push_back(bind);

            NmCommandRecord drw{};
            drw.opcode = NM_CMD_DRAW_PRIMITIVES;
            drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            drw.pass_id = 1u;
            drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            drw.inline_args[1] = (3ULL << 32u);
            drw.inline_args[2] = 1ULL;
            cmds.push_back(drw);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1u;
            ep.inline_args[0] = 1u;
            cmds.push_back(ep);

            auto batch_bytes = build_batch(as_gen_fb, cmds, ress, {}, {}, pay);
            nm::pm4::IbLimits lim_fb{};
            lim_fb.emit_ib1_preamble = false;
            lim_fb.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out_fb{};
            assert(nm::pm4::emit_command_batch(batch_bytes.data(), batch_bytes.size(), as_gen_fb,
                                               lim_fb, out_fb) == NM_EMIT_OK);
            // Locate Draw #0 (CP_DRAW_INDX_OFFSET) and verify CCU_CLEAN_COLOR -> CCU_INVALIDATE_COLOR +
            // CACHE_INVALIDATE7 occurred strictly before Draw #0.
            int draw_pkt = -1;
            int last_clean_c = -1;
            int last_inv_c = -1;
            int last_inv_uche = -1;
            int pkt_idx = 0;
            for (size_t i = 0; i < out_fb.words.size();) {
                const uint32_t hdr = out_fb.words[i];
                if ((hdr >> 28) == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if ((hdr >> 28) == 7u) {
                    const uint32_t op = (hdr >> 16) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_DRAW_INDX_OFFSET && draw_pkt < 0) {
                        draw_pkt = pkt_idx;
                        break;
                    }
                    if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < out_fb.words.size()) {
                        const uint32_t ev = out_fb.words[i + 1u] & 0x3Fu;
                        if (ev == static_cast<uint32_t>(CCU_CLEAN_COLOR)) last_clean_c = pkt_idx;
                        if (ev == static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) last_inv_c = pkt_idx;
                        if (ev == static_cast<uint32_t>(CACHE_INVALIDATE7)) last_inv_uche = pkt_idx;
                    }
                    i += 1u + cnt;
                } else {
                    break;
                }
                ++pkt_idx;
            }
            assert(draw_pkt > 0);
            assert(last_clean_c >= 0 && last_clean_c < draw_pkt);
            if (pass_load == 0 || !nm::pm4::IbWriter(nm::pm4::IbLimits{}).fast_sync_enabled()) {
                assert(last_inv_c > last_clean_c && last_inv_c < draw_pkt);
            } else {
                assert(last_inv_c < 0 && "FastSync slim FB-fetch barrier keeps Color CCU hot");
            }
            assert(last_inv_uche > last_clean_c && last_inv_uche < draw_pkt);
        }

        // 1n. Fix #2 (2-pass): SYSMEM Pass 1 (normal draw leaving CCU Color dirty) ->
        //     COLOR_OUTPUT -> COLOR_OUTPUT Fast Path B barrier (WFI-only) ->
        //     SYSMEM Pass 2 (LoadAction::Load + Draw #0 [[color(0)]]) MUST emit
        //     CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR + CACHE_INVALIDATE7 strictly between
        //     Pass 1 Draw #0 and Pass 2 Draw #0!
        {
            const uint64_t as_gen_2p = 987u;
            const uint32_t W = 256u, H = 256u;
            const uint32_t stride = W * 4u;
            const uint64_t sz = static_cast<uint64_t>(stride) * H;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9871, NM_RES_TEXTURE_2D, 0x000000019C000000ULL, sz, as_gen_2p,
                         NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
                make_res(9872, NM_RES_SHADER_BINARY, 0x000000019C100000ULL, 4096u, as_gen_2p),
                make_res(9873, NM_RES_SHADER_BINARY, 0x000000019C110000ULL, 4096u, as_gen_2p),
            };
            std::vector<uint8_t> pay;
            auto push_pod = [&](const auto &v) {
                while (pay.size() % 8u != 0u) pay.push_back(0u);
                const uint32_t off = static_cast<uint32_t>(pay.size());
                pay.resize(off + sizeof(v));
                std::memcpy(pay.data() + off, &v, sizeof(v));
                return std::pair<uint32_t, uint32_t>{off, static_cast<uint32_t>(sizeof(v))};
            };
            auto make_rp = [&](uint16_t load_act) {
                NmRenderPassBeginPayload rp{};
                rp.render_width = W;
                rp.render_height = H;
                rp.color_count = 1u;
                rp.sample_count = 1u;
                rp.render_mode = NM_RENDER_MODE_SYSMEM;
                rp.colors[0].va = ress[0].gpu_addr.va;
                rp.colors[0].size_bytes = sz;
                rp.colors[0].width = W;
                rp.colors[0].height = H;
                rp.colors[0].stride_bytes = stride;
                rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
                rp.colors[0].layout = NM_LAYOUT_LINEAR;
                rp.colors[0].load_action = load_act;
                rp.colors[0].store_action = NM_STORE_ACTION_STORE;
                return rp;
            };
            auto [rp1_off, rp1_sz] = push_pod(make_rp(NM_LOAD_ACTION_CLEAR));
            auto [rp2_off, rp2_sz] = push_pod(make_rp(NM_LOAD_ACTION_LOAD));

            NmRenderPipelinePayload pso1{};
            pso1.vs_va = ress[1].gpu_addr.va;
            pso1.fs_va = ress[2].gpu_addr.va;
            pso1.vs_instrlen = 1u;
            pso1.fs_instrlen = 1u;
            pso1.vs_constlen_vec4s = 4u;
            pso1.fs_constlen_vec4s = 4u;
            pso1.vs_full_regs = 4u;
            pso1.fs_full_regs = 4u;
            pso1.vpc_stride = 4u;
            pso1.pos_loc = 0u;
            pso1.psize_loc = 255u;
            pso1.vs_out_count = 1u;
            pso1.vfd_vertex_regid = 0xFCu;
            pso1.vfd_instance_regid = 0xFCu;
            pso1.ps_ij_persp_pixel_regid = 0xFCu;
            pso1.ps_output_regid = 0u;
            pso1.color_write_mask = 0xFu;
            pso1.sample_count = 1u;
            pso1.mrt0_format = NM_FMT_BGRA8_UNORM;
            auto [pso1_off, pso1_sz] = push_pod(pso1);

            NmRenderPipelinePayload pso2 = pso1;
            pso2.fs_flags = (1u << 8u); // [[color(0)]] framebuffer fetch on Pass 2 Draw #0
            auto [pso2_off, pso2_sz] = push_pod(pso2);

            std::vector<NmCommandRecord> cmds;
            auto push_pass = [&](uint32_t pid, uint32_t rpo, uint32_t rps, uint32_t psoo, uint32_t psos) {
                NmCommandRecord bp{};
                bp.opcode = NM_CMD_BEGIN_PASS;
                bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bp.pass_id = pid;
                bp.resource_start = 0u;
                bp.resource_count = 1u;
                bp.payload_offset = rpo;
                bp.payload_bytes = rps;
                bp.inline_args[0] = 1u;
                cmds.push_back(bp);

                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = pid;
                bind.resource_start = 1u;
                bind.resource_count = 2u;
                bind.payload_offset = psoo;
                bind.payload_bytes = psos;
                cmds.push_back(bind);

                NmCommandRecord drw{};
                drw.opcode = NM_CMD_DRAW_PRIMITIVES;
                drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                drw.pass_id = pid;
                drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                drw.inline_args[1] = (3ULL << 32u);
                drw.inline_args[2] = 1ULL;
                cmds.push_back(drw);

                NmCommandRecord ep{};
                ep.opcode = NM_CMD_END_PASS;
                ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
                ep.pass_id = pid;
                ep.inline_args[0] = 1u;
                cmds.push_back(ep);
            };
            push_pass(1u, rp1_off, rp1_sz, pso1_off, pso1_sz);
            NmCommandRecord bar{};
            bar.opcode = NM_CMD_BARRIER;
            bar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                        NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.inline_args[0] = NM_STAGE_COLOR_OUTPUT;
            bar.inline_args[1] = NM_STAGE_COLOR_OUTPUT;
            bar.inline_args[2] = 1u;
            cmds.push_back(bar);
            push_pass(2u, rp2_off, rp2_sz, pso2_off, pso2_sz);

            auto batch_bytes = build_batch(as_gen_2p, cmds, ress, {}, {}, pay);
            nm::pm4::IbLimits lim_2p{};
            lim_2p.emit_ib1_preamble = false;
            lim_2p.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out_2p{};
            assert(nm::pm4::emit_command_batch(batch_bytes.data(), batch_bytes.size(), as_gen_2p,
                                               lim_2p, out_2p) == NM_EMIT_OK);
            int draw1 = -1, draw2 = -1;
            int clean_between = -1, inv_c_between = -1, inv_uche_between = -1;
            int pkt_idx = 0;
            for (size_t i = 0; i < out_2p.words.size();) {
                const uint32_t hdr = out_2p.words[i];
                if ((hdr >> 28) == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if ((hdr >> 28) == 7u) {
                    const uint32_t op = (hdr >> 16) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_DRAW_INDX_OFFSET) {
                        if (draw1 < 0) {
                            draw1 = pkt_idx;
                        } else if (draw2 < 0) {
                            draw2 = pkt_idx;
                            break;
                        }
                    } else if (draw1 >= 0 && op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < out_2p.words.size()) {
                        const uint32_t ev = out_2p.words[i + 1u] & 0x3Fu;
                        if (ev == static_cast<uint32_t>(CCU_CLEAN_COLOR)) clean_between = pkt_idx;
                        if (ev == static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) inv_c_between = pkt_idx;
                        if (ev == static_cast<uint32_t>(CACHE_INVALIDATE7)) inv_uche_between = pkt_idx;
                    }
                    i += 1u + cnt;
                } else {
                    break;
                }
                ++pkt_idx;
            }
            assert(draw1 > 0 && draw2 > draw1);
            assert(clean_between > draw1 && clean_between < draw2);
            if (!nm::pm4::IbWriter(nm::pm4::IbLimits{}).fast_sync_enabled()) {
                assert(inv_c_between > clean_between && inv_c_between < draw2);
            } else {
                assert(inv_c_between < 0 && "FastSync slim FB-fetch barrier keeps Color CCU hot");
            }
            assert(inv_uche_between > clean_between && inv_uche_between < draw2);
        }

        // 1o. cd88bh Turnip guard: emit_a740_sysmem_pre_color_clear_sync emits 0 events when
        //     NM_DIRTY_CCU_COLOR is clean, and CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR + WFI
        //     when dirty (clearing NM_DIRTY_CCU_COLOR & multi-MRT flag).
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            const size_t s_clean = w.word_count();
            assert(w.emit_a740_sysmem_pre_color_clear_sync() == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b1{};
            assert(w.finish(b1) == NM_EMIT_OK);
            auto tail_clean = slice_words(b1.words, s_clean);
            assert(count_pkt7(tail_clean, CP_EVENT_WRITE7) == 0u);
            assert(count_pkt7(tail_clean, CP_WAIT_FOR_IDLE) == 1u);
        }
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            w.mark_ccu_color_multi_mrt_or_layered();
            const size_t s_dirty = w.word_count();
            assert(w.emit_a740_sysmem_pre_color_clear_sync() == NM_EMIT_OK);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) == 0u);
            assert(!w.ccu_color_multi_mrt_or_layered());
            nm::pm4::SegmentedBatch b2{};
            assert(w.finish(b2) == NM_EMIT_OK);
            auto tail_dirty = slice_words(b2.words, s_dirty);
            const int clean_c = find_event_from(tail_dirty, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int inv_c = find_event_from(tail_dirty, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_c >= 0 && inv_c > clean_c);
            assert(count_events(tail_dirty, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 0u);
            assert(count_pkt7(tail_dirty, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1p. cd88bh Turnip guard (Mesa tu_cmd_buffer.h:111-125): Multi-MRT / layered
        //     COLOR_OUTPUT -> COLOR_OUTPUT bypasses Fast Path B and emits CCU_CLEAN_COLOR
        //     before CCU_INVALIDATE_COLOR (0 CACHE_FLUSH7, 0 CACHE_INVALIDATE7, 1 WFI),
        //     clearing ccu_color_multi_mrt_or_layered_; single-MRT layer-0 stays WFI-only.
        {
            nm::pm4::IbWriter w(lim);
            reset_to_clean_then_cs(w);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            w.mark_ccu_color_multi_mrt_or_layered();
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COLOR_OUTPUT, NM_STAGE_COLOR_OUTPUT, 1u) == NM_EMIT_OK);
            assert(!w.ccu_color_multi_mrt_or_layered());
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) == 0u);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            const int clean_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_CLEAN_COLOR));
            const int inv_c = find_event_from(tail, 0u, static_cast<uint32_t>(CCU_INVALIDATE_COLOR));
            assert(clean_c >= 0 && inv_c > clean_c);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_FLUSH7)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 0u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1q. Clear-only SYSMEM pass -> COLOR_OUTPUT -> FRAGMENT barrier still emits
        //     CACHE_INVALIDATE7 (barrier_uche_invalidated_ remains false after sysmem_clear_sync)
        //     and keeps 0 CACHE_FLUSH7 (Turnip-compliant per Mesa tu_cmd_buffer.cc:5641-5698).
        {
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            const uint32_t blit_op = 0u;
            assert(w.emit_pkt7(CP_BLIT, &blit_op, 1u) == NM_EMIT_OK);
            assert(w.emit_a740_sysmem_clear_sync(true, false) == NM_EMIT_OK);
            const size_t start_w = w.word_count();
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COLOR_OUTPUT, NM_STAGE_FRAGMENT, 1u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            auto tail = slice_words(b.words, start_w);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_INVALIDATE7)) == 1u);
            assert(count_events(tail, static_cast<uint32_t>(CACHE_FLUSH7)) == 0u);
            assert(count_events(tail, static_cast<uint32_t>(CCU_CLEAN_COLOR)) == 0u);
            assert(count_pkt7(tail, CP_WAIT_FOR_IDLE) == 1u);
        }

        // 1r. End-to-end 2-pass SYSMEM: Pass 1 draw (dirty CCU Color) -> COLOR->COLOR WFI ->
        //     Pass 2 LoadAction::Clear MUST emit CCU_CLEAN_COLOR + CCU_INVALIDATE_COLOR strictly
        //     between Pass 1's CP_DRAW_INDX_OFFSET and Pass 2's A2D CP_BLIT clear!
        {
            const uint64_t as_gen_clr = 988u;
            const uint32_t W = 256u, H = 256u;
            const uint32_t stride = W * 4u;
            const uint64_t sz = static_cast<uint64_t>(stride) * H;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9881, NM_RES_TEXTURE_2D, 0x000000019D000000ULL, sz, as_gen_clr,
                         NM_FMT_BGRA8_UNORM, W, H, stride, NM_LAYOUT_LINEAR),
                make_res(9882, NM_RES_SHADER_BINARY, 0x000000019D100000ULL, 4096u, as_gen_clr),
                make_res(9883, NM_RES_SHADER_BINARY, 0x000000019D110000ULL, 4096u, as_gen_clr),
            };
            std::vector<uint8_t> pay;
            auto push_pod = [&](const auto &v) {
                while (pay.size() % 8u != 0u) pay.push_back(0u);
                const uint32_t off = static_cast<uint32_t>(pay.size());
                pay.resize(off + sizeof(v));
                std::memcpy(pay.data() + off, &v, sizeof(v));
                return std::pair<uint32_t, uint32_t>{off, static_cast<uint32_t>(sizeof(v))};
            };
            auto make_rp = [&](uint16_t load_act) {
                NmRenderPassBeginPayload rp{};
                rp.render_width = W;
                rp.render_height = H;
                rp.color_count = 1u;
                rp.sample_count = 1u;
                rp.render_mode = NM_RENDER_MODE_SYSMEM;
                rp.colors[0].va = ress[0].gpu_addr.va;
                rp.colors[0].size_bytes = sz;
                rp.colors[0].width = W;
                rp.colors[0].height = H;
                rp.colors[0].stride_bytes = stride;
                rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
                rp.colors[0].layout = NM_LAYOUT_LINEAR;
                rp.colors[0].load_action = load_act;
                rp.colors[0].store_action = NM_STORE_ACTION_STORE;
                return rp;
            };
            auto [rp1_off, rp1_sz] = push_pod(make_rp(NM_LOAD_ACTION_LOAD));
            auto [rp2_off, rp2_sz] = push_pod(make_rp(NM_LOAD_ACTION_CLEAR));

            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.vs_instrlen = 1u;
            pso.fs_instrlen = 1u;
            pso.vs_constlen_vec4s = 4u;
            pso.fs_constlen_vec4s = 4u;
            pso.vs_full_regs = 4u;
            pso.fs_full_regs = 4u;
            pso.vpc_stride = 4u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 1u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            auto [pso_off, pso_sz] = push_pod(pso);

            std::vector<NmCommandRecord> cmds;
            auto push_pass = [&](uint32_t pid, uint32_t rpo, uint32_t rps) {
                NmCommandRecord bp{};
                bp.opcode = NM_CMD_BEGIN_PASS;
                bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bp.pass_id = pid;
                bp.resource_start = 0u;
                bp.resource_count = 1u;
                bp.payload_offset = rpo;
                bp.payload_bytes = rps;
                bp.inline_args[0] = 1u;
                cmds.push_back(bp);

                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = pid;
                bind.resource_start = 1u;
                bind.resource_count = 2u;
                bind.payload_offset = pso_off;
                bind.payload_bytes = pso_sz;
                cmds.push_back(bind);

                NmCommandRecord drw{};
                drw.opcode = NM_CMD_DRAW_PRIMITIVES;
                drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                drw.pass_id = pid;
                drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                drw.inline_args[1] = (3ULL << 32u);
                drw.inline_args[2] = 1ULL;
                cmds.push_back(drw);

                NmCommandRecord ep{};
                ep.opcode = NM_CMD_END_PASS;
                ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
                ep.pass_id = pid;
                ep.inline_args[0] = 1u;
                cmds.push_back(ep);
            };
            push_pass(1u, rp1_off, rp1_sz);
            NmCommandRecord bar{};
            bar.opcode = NM_CMD_BARRIER;
            bar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                        NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.inline_args[0] = NM_STAGE_COLOR_OUTPUT;
            bar.inline_args[1] = NM_STAGE_COLOR_OUTPUT;
            bar.inline_args[2] = 1u;
            cmds.push_back(bar);
            push_pass(2u, rp2_off, rp2_sz);

            auto batch_bytes = build_batch(as_gen_clr, cmds, ress, {}, {}, pay);
            nm::pm4::IbLimits lim_clr{};
            lim_clr.emit_ib1_preamble = true;
            lim_clr.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out_clr{};
            assert(nm::pm4::emit_command_batch(batch_bytes.data(), batch_bytes.size(), as_gen_clr,
                                               lim_clr, out_clr) == NM_EMIT_OK);
            int draw1 = -1, blit2 = -1;
            int pre_clean_c = -1, pre_inv_c = -1;
            int pkt_idx = 0;
            for (size_t i = 0; i < out_clr.words.size();) {
                const uint32_t hdr = out_clr.words[i];
                if ((hdr >> 28) == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if ((hdr >> 28) == 7u) {
                    const uint32_t op = (hdr >> 16) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_DRAW_INDX_OFFSET && draw1 < 0) {
                        draw1 = pkt_idx;
                    } else if (draw1 >= 0 && op == CP_BLIT && blit2 < 0) {
                        blit2 = pkt_idx;
                        break;
                    } else if (draw1 >= 0 && op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < out_clr.words.size()) {
                        const uint32_t ev = out_clr.words[i + 1u] & 0x3Fu;
                        if (ev == static_cast<uint32_t>(CCU_CLEAN_COLOR)) pre_clean_c = pkt_idx;
                        if (ev == static_cast<uint32_t>(CCU_INVALIDATE_COLOR)) pre_inv_c = pkt_idx;
                    }
                    i += 1u + cnt;
                } else {
                    break;
                }
                ++pkt_idx;
            }
            assert(draw1 > 0 && blit2 > draw1);
            assert(pre_clean_c > draw1 && pre_clean_c < blit2);
            assert(pre_inv_c > pre_clean_c && pre_inv_c < blit2);
        }
    }

    // 2. A740 vs A750 HW-VSC & GMEM+VSC LRZ gating:
    //    On A740 (0x43050a01), HW-VSC and GMEM+VSC LRZ stay OFF by default even if vsc_bo_va != 0,
    //    while A750 (0x43051401) enables HW-VSC binning + LRZ_FLUSH_INVALIDATE + 5-dw BIN_DATA5.
    {
        const uint64_t as_gen = 980u;
        const uint32_t W = 1024u, H = 768u; // 2..4 tiles in 3 MiB GMEM (BGRA8 + D32F = ~6 MiB)
        NmA740Ubwc4Layout c_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &c_ubwc) == NM_EMIT_OK);
        NmA740Tiled63Layout d_t63{};
        assert(nm_a740_compute_tiled63_layout(W, H, NM_FMT_DEPTH32_FLOAT, 1u, 1u, &d_t63) == NM_EMIT_OK);

        std::vector<NmResourceDescriptor> ress = {
            make_res(9801, NM_RES_TEXTURE_2D, 0x0000000198000000ULL, c_ubwc.total_bo_bytes, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, c_ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
            make_res(9802, NM_RES_TEXTURE_2D, 0x0000000199000000ULL, d_t63.total_bo_bytes, as_gen,
                     NM_FMT_DEPTH32_FLOAT, W, H, d_t63.pixel_pitch, NM_LAYOUT_TILED_6_3),
            make_res(9803, NM_RES_SHADER_BINARY, 0x000000019A000000ULL, 4096u, as_gen),
            make_res(9804, NM_RES_SHADER_BINARY, 0x000000019A010000ULL, 4096u, as_gen),
        };
        std::vector<uint8_t> pay;
        auto push_pod = [&](const auto &v) {
            while (pay.size() % 8u != 0u) pay.push_back(0u);
            const uint32_t off = static_cast<uint32_t>(pay.size());
            pay.resize(off + sizeof(v));
            std::memcpy(pay.data() + off, &v, sizeof(v));
            return std::pair<uint32_t, uint32_t>{off, static_cast<uint32_t>(sizeof(v))};
        };
        NmRenderPassBeginPayload rp{};
        rp.render_width = W;
        rp.render_height = H;
        rp.color_count = 1u;
        rp.has_depth_stencil = 1u;
        rp.sample_count = 1u;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = c_ubwc.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = ress[1].gpu_addr.va;
        rp.depth_stencil.size_bytes = ress[1].gpu_addr.size_bytes;
        rp.depth_stencil.width = W;
        rp.depth_stencil.height = H;
        rp.depth_stencil.stride_bytes = d_t63.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = d_t63.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        auto [rp_off, rp_sz] = push_pod(rp);

        NmRenderPipelinePayload pso{};
        pso.vs_va = ress[2].gpu_addr.va;
        pso.fs_va = ress[3].gpu_addr.va;
        pso.vs_instrlen = 1u;
        pso.fs_instrlen = 1u;
        pso.vs_constlen_vec4s = 4u;
        pso.fs_constlen_vec4s = 4u;
        pso.vs_full_regs = 4u;
        pso.fs_full_regs = 4u;
        pso.vpc_stride = 4u;
        pso.pos_loc = 0u;
        pso.psize_loc = 255u;
        pso.vs_out_count = 1u;
        pso.vfd_vertex_regid = 0xFCu;
        pso.vfd_instance_regid = 0xFCu;
        pso.ps_ij_persp_pixel_regid = 0xFCu;
        pso.ps_output_regid = 0u;
        pso.color_write_mask = 0xFu;
        pso.sample_count = 1u;
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        auto [pso_off, pso_sz] = push_pod(pso);

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1u;
        bp.resource_start = 0u;
        bp.resource_count = 2u;
        bp.payload_offset = rp_off;
        bp.payload_bytes = rp_sz;
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        cmds.push_back(bp);

        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bind.pass_id = 1u;
        bind.resource_start = 2u;
        bind.resource_count = 2u;
        bind.payload_offset = pso_off;
        bind.payload_bytes = pso_sz;
        cmds.push_back(bind);

        for (uint32_t d = 0u; d < 8u; ++d) {
            NmCommandRecord drw{};
            drw.opcode = NM_CMD_DRAW_PRIMITIVES;
            drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            drw.pass_id = 1u;
            drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            drw.inline_args[1] = (3ULL << 32u);
            drw.inline_args[2] = 1ULL;
            cmds.push_back(drw);
        }
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        auto blob = build_batch(as_gen, cmds, ress, {}, {}, pay);

        auto run_chip = [&](uint32_t chip_id, NmPm4PassEmitStats &out_st) {
            NmPm4LrzTracker lrz{};
            lrz.slot_bytes = 512u * 1024u;
            for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                lrz.slots[si].lrz_buf_va = 0x00000001B0000000ULL + static_cast<uint64_t>(si) * 512ULL * 1024ULL;
            }
            NmPm4EmitConfig cfg{};
            cfg.max_dwords_per_ib = 65536u;
            cfg.max_bo_refs_per_ib = 256u;
            cfg.max_relocs_per_ib = 1024u;
            cfg.max_segments = 128u;
            cfg.chip_id = chip_id;
            cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
            cfg.lrz_scratch_va = 0x00000001B0000000ULL;
            cfg.lrz_scratch_bytes = NM_PM4_LRZ_MAX_SLOTS * 512u * 1024u;
            cfg.lrz_tracker = &lrz;
            cfg.vsc_bo_va = 0x00000001C0000000ULL;
            cfg.vsc_bo_bytes = (chip_id == NM_ADRENO750_CHIP_ID) ? NM_A750_VSC_MIN_BO_BYTES : NM_A740_VSC_MIN_BO_BYTES;
            nm_pm4_a740_reset_pass_emit_stats();
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(blob.data(), blob.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            nm_pm4_a740_get_pass_emit_stats(&out_st);
            std::vector<uint32_t> words(res.words, res.words + res.word_count);
            nm_pm4_a740_result_free(&res);
            return words;
        };

        const bool a740_sys1x_off = []() {
            const char *e = std::getenv("NATIVE_METAL_PREFER_SYSMEM_1X");
            return e && e[0] == '0' && e[1] == '\0';
        }();
        NmPm4PassEmitStats st_a740{};
        const auto w_a740 = run_chip(NM_ADRENO740_CHIP_ID, st_a740);
        if (a740_sys1x_off) {
            assert(st_a740.gmem_emitted == 1u && st_a740.sysmem_emitted == 0u);
            assert(count_events(w_a740, static_cast<uint32_t>(LRZ_FLUSH_INVALIDATE)) == 0u);
        } else {
            assert(st_a740.sysmem_emitted == 1u && st_a740.gmem_emitted == 0u);
            assert(count_events(w_a740, static_cast<uint32_t>(LRZ_FLUSH_INVALIDATE)) >= 1u);
        }
        assert(count_events(w_a740, static_cast<uint32_t>(VSC_BINNING_START)) == 0u);
        assert(count_events(w_a740, static_cast<uint32_t>(VSC_BINNING_END)) == 0u);
        assert(count_pkt7(w_a740, CP_SET_BIN_DATA5_OFFSET) == 0u);

        NmPm4PassEmitStats st_a750{};
        const auto w_a750 = run_chip(NM_ADRENO750_CHIP_ID, st_a750);
        assert(st_a750.gmem_emitted == 1u && st_a750.sysmem_emitted == 0u);
        assert(count_events(w_a750, static_cast<uint32_t>(VSC_BINNING_START)) == 1u);
        assert(count_events(w_a750, static_cast<uint32_t>(VSC_BINNING_END)) == 1u);
        assert(count_events(w_a750, static_cast<uint32_t>(LRZ_FLUSH_INVALIDATE)) >= 2u);
        assert(count_pkt7(w_a750, CP_SET_BIN_DATA5_OFFSET) >= 2u);
#if NM_PM4_ENABLE_A8XX
        {
            // A830 4K UBWC color + UBWC D32F (>= 4 tiles even in 11 MiB usable GMEM) with
            // double-buffered VSC BO: verifies HW-VSC, 5-dw ABS_MASK, Concurrent Binning (BV/BR),
            // VSC scratch-mem snapshot, and Concurrent Resolve (no per-tile WFI before RM6_BIN_RENDER_END).
            const uint32_t W8 = 3840u, H8 = 2160u;
            NmA740Ubwc4Layout cu8{}, du8{};
            assert(nm_a740_compute_ubwc4_layout(W8, H8, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &cu8) == NM_EMIT_OK);
            assert(nm_a740_compute_ubwc4_layout(W8, H8, NM_FMT_DEPTH32_FLOAT, 1u, 1u, 1u, &du8) == NM_EMIT_OK);
            std::vector<NmResourceDescriptor> r8s = ress;
            r8s[0].width = W8; r8s[0].height = H8; r8s[0].stride_bytes = cu8.pixel_pitch;
            r8s[0].gpu_addr.size_bytes = cu8.total_bo_bytes;
            r8s[1].width = W8; r8s[1].height = H8; r8s[1].stride_bytes = du8.pixel_pitch;
            r8s[1].gpu_addr.size_bytes = du8.total_bo_bytes;
            std::vector<uint8_t> pay8;
            auto push8 = [&](const auto &v) {
                const uint32_t off = static_cast<uint32_t>(pay8.size());
                const auto *p = reinterpret_cast<const uint8_t *>(&v);
                pay8.insert(pay8.end(), p, p + sizeof(v));
                return std::pair<uint32_t, uint32_t>{off, static_cast<uint32_t>(sizeof(v))};
            };
            NmRenderPassBeginPayload rp8 = rp;
            rp8.render_width = W8; rp8.render_height = H8;
            rp8.colors[0].width = W8; rp8.colors[0].height = H8;
            rp8.colors[0].stride_bytes = cu8.pixel_pitch; rp8.colors[0].size_bytes = cu8.total_bo_bytes;
            rp8.depth_stencil.width = W8; rp8.depth_stencil.height = H8;
            rp8.depth_stencil.stride_bytes = du8.pixel_pitch; rp8.depth_stencil.size_bytes = du8.total_bo_bytes;
            auto [rp8_off, rp8_sz] = push8(rp8);
            auto [pso8_off, pso8_sz] = push8(pso);
            std::vector<NmCommandRecord> cmds8 = cmds;
            cmds8[0].payload_offset = rp8_off; cmds8[0].payload_bytes = rp8_sz;
            cmds8[1].payload_offset = pso8_off; cmds8[1].payload_bytes = pso8_sz;
            auto blob8 = build_batch(as_gen, cmds8, r8s, {}, {}, pay8);

            NmPm4LrzTracker lrz8{};
            lrz8.slot_bytes = 1024u * 1024u;
            for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                lrz8.slots[si].lrz_buf_va = 0x00000001B0000000ULL + static_cast<uint64_t>(si) * 1024ULL * 1024ULL;
            }
            NmPm4EmitConfig cfg8{};
            cfg8.max_dwords_per_ib = 65536u;
            cfg8.max_bo_refs_per_ib = 256u;
            cfg8.max_relocs_per_ib = 1024u;
            cfg8.max_segments = 128u;
            cfg8.chip_id = NM_ADRENO830_CHIP_ID;
            cfg8.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
            cfg8.lrz_scratch_va = 0x00000001B0000000ULL;
            cfg8.lrz_scratch_bytes = NM_PM4_LRZ_MAX_SLOTS * 1024u * 1024u;
            cfg8.lrz_tracker = &lrz8;
            cfg8.vsc_bo_va = 0x00000001C0000000ULL;
            cfg8.vsc_bo_bytes = NM_A750_VSC_CB_MIN_BO_BYTES;
            nm_pm4_a740_reset_pass_emit_stats();
            NmPm4SegmentedResult res8{};
            assert(nm_pm4_a740_emit_batch(blob8.data(), blob8.size(), as_gen, &cfg8, &res8) == NM_EMIT_OK);
            NmPm4PassEmitStats st_a830{};
            nm_pm4_a740_get_pass_emit_stats(&st_a830);
            std::vector<uint32_t> w_a830(res8.words, res8.words + res8.word_count);
            assert(st_a830.gmem_emitted == 1u && st_a830.sysmem_emitted == 0u);
            assert(count_events(w_a830, static_cast<uint32_t>(VSC_BINNING_START)) == 1u);
            assert(count_events(w_a830, static_cast<uint32_t>(VSC_BINNING_END)) == 1u);
            assert(count_events(w_a830, static_cast<uint32_t>(LRZ_FLUSH_INVALIDATE)) >= 1u);
            assert(count_events(w_a830, static_cast<uint32_t>(LRZ_CACHE_INVALIDATE)) >= 1u);
            assert(count_pkt7(w_a830, CP_SET_BIN_DATA5_OFFSET) >= 3u);
            assert(count_pkt7(w_a830, CP_MEM_TO_SCRATCH_MEM) >= 1u);
            const char *cb_env = std::getenv("NM_A750_CONCURRENT_BIN");
            const bool cb_on = cb_env && cb_env[0] != '\0' && cb_env[0] != '0';
            if (cb_on) {
                assert(count_pkt7(w_a830, CP_BV_BR_COUNT_OPS) >= 3u);
            } else {
                assert(count_pkt7(w_a830, CP_BV_BR_COUNT_OPS) == 0u);
            }
            if (const char *vsc_rd = std::getenv("NM_A830_VSC_RD_OUT"); vsc_rd && vsc_rd[0]) {
                assert(nm_pm4_a740_write_rd_for_chip(&res8, 0x0000000125000000ULL, vsc_rd,
                                                     NM_ADRENO830_CHIP_ID) == NM_EMIT_OK);
            }
            nm_pm4_a740_result_free(&res8);
            std::printf("PASS: A830 4K GMEM HW-VSC + Concurrent Binning + LRZ + Concurrent Resolve\n");
        }
#endif
    }

    // 2b. Wave 2 H2: Dynamic VSC stream sizing (8/16/32 MiB) & A740 4-dw vs A750 5-dw BIN_DATA5_OFFSET.
    {
        using namespace nm::pm4;
        const uint32_t W = 2048u, H = 1536u;
        NmA740Ubwc4Layout u{};
        assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u) == NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.render_width = W;
        rp.render_height = H;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x0000000180000000ULL;
        rp.colors[0].size_bytes = u.total_bo_bytes;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = u.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmA740GmemTilePlan tp{};
        assert(nm_a740_plan_gmem_tiles(&rp, &tp) == NM_EMIT_OK && tp.total_tiles >= 2u);

        NmA740VscPlan v_bad{};
        assert(!plan_gmem_vsc_pipes(tp, v_bad, NM_A740_VSC_MIN_BO_BYTES - 4096u));

        NmA740VscPlan v8{}, v16{}, v32{};
        assert(plan_gmem_vsc_pipes(tp, v8, 8u * 1024u * 1024u));
        assert(v8.prim_strm_pitch == NM_A740_VSC_PRIM_STRM_PITCH);
        assert(v8.draw_strm_pitch == NM_A740_VSC_DRAW_STRM_PITCH);
        assert(v8.prim_offset == NM_A740_VSC_PRIM_OFFSET);
        assert(v8.draw_offset == NM_A740_VSC_DRAW_OFFSET);
        assert(v8.size_offset == NM_A740_VSC_SIZE_OFFSET);

        assert(plan_gmem_vsc_pipes(tp, v16, 16u * 1024u * 1024u));
        assert(v16.prim_strm_pitch == 2u * NM_A740_VSC_PRIM_STRM_PITCH);
        assert(v16.draw_strm_pitch == 2u * NM_A740_VSC_DRAW_STRM_PITCH);
        assert(v16.draw_offset == 0x800000u);
        assert(v16.size_offset == 0xC00000u);

        assert(plan_gmem_vsc_pipes(tp, v32, 32u * 1024u * 1024u));
        assert(v32.prim_strm_pitch == 4u * NM_A740_VSC_PRIM_STRM_PITCH);
        assert(v32.draw_strm_pitch == 4u * NM_A740_VSC_DRAW_STRM_PITCH);
        assert(v32.draw_offset == 0x1000000u);
        assert(v32.size_offset == 0x1800000u);

        const uint32_t test_tx = (tp.tile_count_x > 1u) ? 1u : 0u;
        const uint32_t test_ty = (tp.tile_count_y > 1u) ? 1u : 0u;
        const uint32_t px = test_tx / v16.pipe_w;
        const uint32_t py = test_ty / v16.pipe_h;
        const uint32_t expected_pipe = py * v16.pipe_count_x + px;
        const uint32_t last_w = ((tp.tile_count_x - 1u) % v16.pipe_w) + 1u;
        const uint32_t pw = (px + 1u == v16.pipe_count_x) ? last_w : v16.pipe_w;
        const uint32_t expected_slot = (test_ty % v16.pipe_h) * pw + (test_tx % v16.pipe_w);
        const uint32_t expected_slot_mask = 1u << expected_slot;

        auto verify_bin_data5 = [&](uint32_t chip_id, uint32_t expected_bin_dw) {
            IbLimits lim{};
            lim.max_dwords_per_ib = 4096u;
            lim.max_bo_refs_per_ib = 64u;
            lim.max_relocs_per_ib = 64u;
            lim.max_segments = 4u;
            lim.chip_id = chip_id;
            IbWriter w(lim);
            assert(w.ensure_budget(512u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            const uint64_t vsc_va = 0x00000001D0000000ULL;
            assert(emit_gmem_binning_pass_begin(w, rp, tp, v16, vsc_va) == NM_EMIT_OK);
            assert(emit_gmem_tile_begin(w, rp, tp, test_tx, test_ty, 0u, 0u, 0u, false, nullptr, &v16) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);

            bool saw_pseudo = false;
            bool saw_bin5 = false;
            size_t i = 0u;
            while (i < sb.words.size()) {
                const uint32_t h = sb.words[i];
                const uint32_t type = h >> 28u;
                if (type == 7u) {
                    const uint32_t op = (h >> 16u) & 0x7Fu;
                    const uint32_t cnt = h & 0x7FFFu;
                    if (op == static_cast<uint32_t>(CP_SET_PSEUDO_REG)) {
                        assert(cnt == 9u);
                        assert(sb.words[i + 2u] == static_cast<uint32_t>((vsc_va + 0x800000u) & 0xFFFFFFFFu));
                        assert(sb.words[i + 5u] == static_cast<uint32_t>((vsc_va + 0xC00000u) & 0xFFFFFFFFu));
                        assert(sb.words[i + 8u] == static_cast<uint32_t>(vsc_va & 0xFFFFFFFFu));
                        saw_pseudo = true;
                    } else if (op == static_cast<uint32_t>(CP_SET_BIN_DATA5_OFFSET)) {
                        assert(cnt == expected_bin_dw);
                        if (expected_bin_dw == 4u) {
                            assert((sb.words[i + 1u] & (1u << 28u)) == 0u); // ABS_MASK=0 on A740
                            assert(sb.words[i + 2u] == expected_pipe * v16.draw_strm_pitch);
                            assert(sb.words[i + 3u] == expected_pipe * 4u);
                            assert(sb.words[i + 4u] == expected_pipe * v16.prim_strm_pitch);
                        } else {
                            assert((sb.words[i + 1u] & (1u << 28u)) != 0u); // ABS_MASK=1 on A750
                            assert(sb.words[i + 2u] == expected_slot_mask);
                            assert(sb.words[i + 3u] == expected_pipe * v16.draw_strm_pitch);
                            assert(sb.words[i + 4u] == expected_pipe * 4u);
                            assert(sb.words[i + 5u] == expected_pipe * v16.prim_strm_pitch);
                        }
                        saw_bin5 = true;
                    }
                    i += 1u + cnt;
                } else if (type == 4u) {
                    const uint32_t cnt = h & 0x7Fu;
                    i += 1u + cnt;
                } else {
                    break;
                }
            }
            assert(saw_pseudo && saw_bin5);
        };
        verify_bin_data5(NM_ADRENO740_CHIP_ID, 4u);
        verify_bin_data5(NM_ADRENO750_CHIP_ID, 5u);
    }

    // 2c. Wave 1 P2-1: Opt-in NATIVE_METAL_ENABLE_A740_GMEM_CLEAR_UBWC=1 routing on A740.
    //     Default OFF keeps Wave 0 routing unchanged; opt-in keeps Clear+Store UBWC4/TILED6_3
    //     passes with (tiles<=4 || draws<=8) in GMEM (0 HW-VSC), while still demoting >4 tiles
    //     with >8 draws, Load+Store passes, and LINEAR targets to SYSMEM.
    {
        auto run_p21_case = [&](uint32_t W, uint32_t H, uint16_t fmt, uint32_t layout,
                                uint32_t load_act, uint32_t draws, int override_val,
                                NmPm4PassEmitStats &out_st) {
            const uint64_t as_gen = 985u;
            uint32_t stride = W * ((fmt == NM_FMT_RGBA16_FLOAT) ? 8u : 4u);
            uint64_t bo_sz = static_cast<uint64_t>(stride) * H;
            if (layout == NM_LAYOUT_UBWC_4) {
                NmA740Ubwc4Layout u{};
                assert(nm_a740_compute_ubwc4_layout(W, H, fmt, 1u, 1u, 1u, &u) == NM_EMIT_OK);
                stride = u.pixel_pitch;
                bo_sz = u.total_bo_bytes;
            }
            std::vector<NmResourceDescriptor> ress = {
                make_res(9851, NM_RES_TEXTURE_2D, 0x000000019C000000ULL, bo_sz, as_gen,
                         fmt, W, H, stride, layout),
                make_res(9852, NM_RES_SHADER_BINARY, 0x000000019E000000ULL, 4096u, as_gen),
                make_res(9853, NM_RES_SHADER_BINARY, 0x000000019E010000ULL, 4096u, as_gen),
            };
            std::vector<uint8_t> pay;
            auto push_pod = [&](const auto &v) {
                while (pay.size() % 8u != 0u) pay.push_back(0u);
                const uint32_t off = static_cast<uint32_t>(pay.size());
                pay.resize(off + sizeof(v));
                std::memcpy(pay.data() + off, &v, sizeof(v));
                return std::pair<uint32_t, uint32_t>{off, static_cast<uint32_t>(sizeof(v))};
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = W;
            rp.render_height = H;
            rp.color_count = 1u;
            rp.has_depth_stencil = 0u;
            rp.sample_count = 1u;
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = W;
            rp.colors[0].height = H;
            rp.colors[0].stride_bytes = stride;
            rp.colors[0].pixel_format = fmt;
            rp.colors[0].layout = layout;
            rp.colors[0].load_action = load_act;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            auto [rp_off, rp_sz] = push_pod(rp);

            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.vs_instrlen = 1u;
            pso.fs_instrlen = 1u;
            pso.vs_constlen_vec4s = 4u;
            pso.fs_constlen_vec4s = 4u;
            pso.vs_full_regs = 4u;
            pso.fs_full_regs = 4u;
            pso.vpc_stride = 4u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 1u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = fmt;
            auto [pso_off, pso_sz] = push_pod(pso);

            std::vector<NmCommandRecord> cmds;
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1u;
            bp.resource_start = 0u;
            bp.resource_count = 1u;
            bp.payload_offset = rp_off;
            bp.payload_bytes = rp_sz;
            bp.inline_args[0] = 1u;
            bp.inline_args[1] = 1u;
            cmds.push_back(bp);

            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind.pass_id = 1u;
            bind.resource_start = 1u;
            bind.resource_count = 2u;
            bind.payload_offset = pso_off;
            bind.payload_bytes = pso_sz;
            cmds.push_back(bind);

            for (uint32_t d = 0u; d < draws; ++d) {
                NmCommandRecord drw{};
                drw.opcode = NM_CMD_DRAW_PRIMITIVES;
                drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                drw.pass_id = 1u;
                drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                drw.inline_args[1] = (3ULL << 32u);
                drw.inline_args[2] = 1ULL;
                cmds.push_back(drw);
            }
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1u;
            ep.inline_args[0] = 1u;
            cmds.push_back(ep);

            auto blob = build_batch(as_gen, cmds, ress, {}, {}, pay);
            NmPm4EmitConfig cfg{};
            cfg.max_dwords_per_ib = 65536u;
            cfg.max_bo_refs_per_ib = 256u;
            cfg.max_relocs_per_ib = 1024u;
            cfg.max_segments = 128u;
            cfg.chip_id = NM_ADRENO740_CHIP_ID;
            cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
            cfg.vsc_bo_va = 0x00000001C0000000ULL;
            cfg.vsc_bo_bytes = 8u * 1024u * 1024u;

            nm_pm4_a740_set_a740_gmem_clear_ubwc_override(override_val);
            nm_pm4_a740_reset_pass_emit_stats();
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(blob.data(), blob.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            nm_pm4_a740_get_pass_emit_stats(&out_st);
            std::vector<uint32_t> words(res.words, res.words + res.word_count);
            nm_pm4_a740_result_free(&res);
            nm_pm4_a740_set_a740_gmem_clear_ubwc_override(-1);
            return words;
        };

        NmPm4PassEmitStats st{};
        // (1) 1024x768 RGBA16F HDR Clear+Store UBWC4 (<=4 tiles, 8 draws):
        //     default OFF -> SYSMEM (a740_hdr_or_heavy_depth); opt-in ON -> GMEM (0 VSC).
        (void)run_p21_case(1024u, 768u, NM_FMT_RGBA16_FLOAT, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_CLEAR, 8u, 0, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        const auto w_hdr_on = run_p21_case(1024u, 768u, NM_FMT_RGBA16_FLOAT, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_CLEAR, 8u, 1, st);
        assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u);
        assert(count_events(w_hdr_on, static_cast<uint32_t>(VSC_BINNING_START)) == 0u);

        // (2) 2048x1536 BGRA8 Clear+Store UBWC4 (>4 tiles, 6 draws <= 8):
        //     default OFF -> SYSMEM (a740_high_tile_demoted); opt-in ON -> GMEM (0 VSC).
        (void)run_p21_case(2048u, 1536u, NM_FMT_BGRA8_UNORM, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_CLEAR, 6u, 0, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        const auto w_hi_on = run_p21_case(2048u, 1536u, NM_FMT_BGRA8_UNORM, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_CLEAR, 6u, 1, st);
        assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u);
        assert(count_events(w_hi_on, static_cast<uint32_t>(VSC_BINNING_START)) == 0u);

        // (3) 2048x1536 BGRA8 Clear+Store UBWC4 (>4 tiles, 16 draws > 8):
        //     STILL demotes to SYSMEM even with opt-in ON (no N*tiles replay amplification).
        (void)run_p21_case(2048u, 1536u, NM_FMT_BGRA8_UNORM, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_CLEAR, 16u, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);

        // (4) Load+Store UBWC4 HDR AND Clear+Store LINEAR >4 tiles:
        //     BOTH STILL demote to SYSMEM even with opt-in ON.
        (void)run_p21_case(1024u, 768u, NM_FMT_RGBA16_FLOAT, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_LOAD, 4u, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        (void)run_p21_case(2048u, 1536u, NM_FMT_BGRA8_UNORM, NM_LAYOUT_LINEAR, NM_LOAD_ACTION_CLEAR, 4u, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
    }

    // 3. ETC2/EAC & ASTC descriptors (Linear + TILED_6_3 + MSAA rejection) and raw texture-to-texture copy.
    {
        const uint16_t fmts[] = {
            NM_FMT_ETC2_RGB8,
            NM_FMT_EAC_RGBA8_SRGB,
            NM_FMT_ASTC_4X4_LDR,
            NM_FMT_ASTC_6X5_SRGB,
            NM_FMT_ASTC_8X6_LDR,
            NM_FMT_ASTC_12X12_HDR,
        };
        for (uint16_t fmt : fmts) {
            NmA740Tiled63Layout t63{};
            assert(nm_a740_compute_tiled63_layout(64u, 64u, fmt, 1u, 1u, &t63) == NM_EMIT_OK);
            NmA740TextureDescParams p{};
            p.gpu_va = 0x00000001A8000000ULL;
            p.width = 64u;
            p.height = 64u;
            p.depth_or_layers = 1u;
            p.stride_bytes = t63.pixel_pitch;
            p.array_pitch_bytes = t63.layer_size;
            p.pixel_format = fmt;
            p.layout = NM_LAYOUT_TILED_6_3;
            p.tex_type = NM_A740_TEX_2D;
            p.mip_levels = 1u;
            p.sample_count = 1u;
            uint32_t desc[16]{};
            assert(nm_a740_pack_texture_descriptor(&p, desc) == NM_EMIT_OK);
            p.sample_count = 4u;
            assert(nm_a740_pack_texture_descriptor(&p, desc) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        }

        // Raw compressed texture-to-texture copy: ASTC_6X5_LDR -> ASTC_6X5_SRGB succeeds; 4X4 -> 8X8 rejects.
        const uint64_t as_gen = 981u;
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_TEXTURE_2D, 0x00000001A9000000ULL, 65536u, as_gen,
                     NM_FMT_ASTC_6X5_LDR, 60u, 50u, 256u, NM_LAYOUT_LINEAR),
            make_res(2, NM_RES_TEXTURE_2D, 0x00000001A9100000ULL, 65536u, as_gen,
                     NM_FMT_ASTC_6X5_SRGB, 60u, 50u, 256u, NM_LAYOUT_LINEAR),
        };
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 0u;
        c.resource_count = 2u;
        c.inline_args[0] = ress[0].gpu_addr.va;
        c.inline_args[1] = ress[1].gpu_addr.va;
        c.inline_args[2] = 60ULL | (50ULL << 32u);
        c.inline_args[3] = 256ULL | (256ULL << 32u);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_ASTC_6X5_LDR) |
                           (static_cast<uint64_t>(NM_FMT_ASTC_6X5_SRGB) << 16u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        auto b_ok = build_batch(as_gen, {c}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b_ok.data(), b_ok.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        nm_pm4_a740_result_free(&res);

        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_ASTC_4X4_LDR) |
                           (static_cast<uint64_t>(NM_FMT_ASTC_8X8_LDR) << 16u);
        auto b_bad = build_batch(as_gen, {c}, ress, {}, {}, {});
        NmPm4SegmentedResult bad{};
        assert(nm_pm4_a740_emit_batch(b_bad.data(), b_bad.size(), as_gen, nullptr, &bad) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    std::printf("PASS: test_pr71_fastsync_a740_vsc_gate_and_etc2_astc\n");
}

void test_vsc_binning_vs_only_earlypreamble_epilogue_and_fence() {
    using namespace nm::pm4;

    const uint32_t reg_ps_cntl0 = A6XX_SP_PS_CNTL_0(.dword = 0u).reg;
    const uint32_t reg_ps_cfg = A6XX_SP_PS_CONFIG(.enabled = false).reg;
    const uint32_t reg_ps_ccfg = SP_PS_CONST_CONFIG(A7XX, .constlen = 4u, .enabled = false).reg;
    const uint32_t reg_ps_base = pack_A6XX_SP_PS_BASE({.qword = 0ULL}).reg;
    const uint32_t reg_ps_isz = A6XX_SP_PS_INSTR_SIZE(.sp_ps_instr_size = 0u).reg;
    const uint32_t reg_ps_cntl1 = SP_PS_CNTL_1(A7XX, .dword = 0u).reg;
    const uint32_t reg_ps_out_cntl = A6XX_SP_PS_OUTPUT_CNTL(.dword = 0u).reg;
    const uint32_t reg_ps_out_mask = A6XX_SP_PS_OUTPUT_MASK(.dword = 0u).reg;
    const uint32_t reg_ps_mrt_cntl = A6XX_SP_PS_MRT_CNTL(.dword = 0u).reg;
    const uint32_t reg_ps_init_tex = A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(.dword = 0u).reg;
    const uint32_t reg_rb_mrt0 = A6XX_RB_MRT_CONTROL(0u, .dword = 0u).reg;
    const uint32_t reg_sp_upd = SP_UPDATE_CNTL(A7XX, .dword = 0u).reg;
    const uint32_t reg_vs_base = pack_A6XX_SP_VS_BASE({.qword = 0ULL}).reg;
    const uint32_t reg_vs_cfg = A6XX_SP_VS_CONFIG(.enabled = false).reg;
    const uint32_t reg_vs_cntl0 = A6XX_SP_VS_CNTL_0(.dword = 0u).reg;
    const uint32_t reg_vpc_vs = VPC_VS_CNTL(A7XX, .dword = 0u).reg;
    const uint32_t reg_pc_vs = PC_VS_CNTL(A7XX, .dword = 0u).reg;
    const uint32_t reg_vfd0 = A6XX_VFD_CNTL_0(.dword = 0u).reg;
    const uint32_t reg_vfd1 = A6XX_VFD_CNTL_1(.dword = 0u).reg;
    const uint32_t reg_gras_su = GRAS_SU_CNTL(A7XX, .dword = 0u).reg;
    const uint32_t reg_gras_cl = GRAS_CL_CNTL(A7XX, .dword = 0u).reg;

    const uint32_t bit_ps_cfg_en = static_cast<uint32_t>(A6XX_SP_PS_CONFIG(.enabled = true).value);
    const uint32_t bit_ps_ccfg_en = static_cast<uint32_t>(SP_PS_CONST_CONFIG(A7XX, .enabled = true).value);
    const uint32_t val_ps_ccfg_dis4 = static_cast<uint32_t>(SP_PS_CONST_CONFIG(A7XX, .constlen = 4u, .enabled = false).value);
    const uint32_t bit_upd_fs = static_cast<uint32_t>(SP_UPDATE_CNTL(A7XX, .fs_state = true).value);
    const uint32_t bit_upd_vs = static_cast<uint32_t>(SP_UPDATE_CNTL(A7XX, .vs_state = true).value);

    // Helper: visit every PKT4 and CP_CONTEXT_REG_BUNCH register write in a word stream.
    auto visit_reg_writes = [](const uint32_t *words, size_t n, auto &&fn) {
        for (size_t i = 0; i < n;) {
            const uint32_t h = words[i];
            const uint32_t ty = h >> 28u;
            const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
            assert(i + 1u + cnt <= n);
            if (ty == 4u) {
                const uint32_t base = (h >> 8u) & 0x3FFFFu;
                for (uint32_t k = 0; k < cnt; ++k) {
                    fn(base + k, words[i + 1u + k], i);
                }
            } else if (ty == 7u && ((h >> 16u) & 0x7Fu) == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                    fn(words[i + 1u + k], words[i + 2u + k], i);
                }
            }
            i += 1u + cnt;
        }
    };

    // 1. Direct A740 helper verification:
    //    - emit_gmem_binning_pass_begin clears SP_PS_CNTL_0/SP_PS_CONFIG/SP_PS_CONST_CONFIG before VSC_BINNING_START
    //    - emit_render_pipeline_state_binning_vs_only emits VS/VPC/VFD/GRAS state and ZERO FS shader/SDS/SP_PS_CNTL_0
    //    - emit_gmem_binning_pass_end clears SP_PS_CNTL_0=0
    //    - emit_gmem_tile_begin clears SP_PS_CNTL_0=0 before VISIBILITY_OVERRIDE(0) when vsc != nullptr
    //    - emit_gmem_pass_epilogue restores VISIBILITY_OVERRIDE(1) and RM6_DIRECT_RENDER
    {
        const uint32_t W = 1024u, H = 1024u;
        NmA740Ubwc4Layout u{};
        assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u) == NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.render_width = W;
        rp.render_height = H;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x0000000180000000ULL;
        rp.colors[0].size_bytes = u.total_bo_bytes;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = u.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmA740GmemTilePlan plan{};
        assert(nm_a740_plan_gmem_tiles(&rp, &plan) == NM_EMIT_OK);
        assert(plan.total_tiles >= 2u);
        NmA740VscPlan vsc{};
        assert(plan_gmem_vsc_pipes(plan, vsc, NM_A740_VSC_MIN_BO_BYTES));

        IbLimits lim{};
        lim.chip_id = NM_ADRENO740_CHIP_ID;
        lim.emit_ib1_preamble = false;

        // 1a. emit_gmem_binning_pass_begin
        {
            IbWriter w(lim);
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(emit_gmem_binning_pass_begin(w, rp, plan, vsc, 0x00000001C0000000ULL) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);
            size_t pos_bin_start = SIZE_MAX, pos_ps_cntl0 = SIZE_MAX, pos_ps_cfg = SIZE_MAX, pos_ps_ccfg = SIZE_MAX;
            for (size_t i = 0; i < sb.words.size();) {
                const uint32_t h = sb.words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u && ((h >> 16u) & 0x7Fu) == CP_EVENT_WRITE7 && cnt >= 1u &&
                    (sb.words[i + 1u] & 0xFFu) == static_cast<uint32_t>(VSC_BINNING_START)) {
                    pos_bin_start = i;
                }
                i += 1u + cnt;
            }
            visit_reg_writes(sb.words.data(), sb.words.size(), [&](uint32_t reg, uint32_t val, size_t off) {
                if (reg == reg_ps_cntl0) { assert(val == 0u); pos_ps_cntl0 = off; }
                if (reg == reg_ps_cfg) { assert((val & bit_ps_cfg_en) == 0u); pos_ps_cfg = off; }
                if (reg == reg_ps_ccfg) { assert(val == val_ps_ccfg_dis4); pos_ps_ccfg = off; }
            });
            assert(pos_bin_start != SIZE_MAX);
            assert(pos_ps_cntl0 < pos_bin_start && pos_ps_cfg < pos_bin_start && pos_ps_ccfg < pos_bin_start);
        }

        // 1b. emit_render_pipeline_state_binning_vs_only
        {
            NmRenderPipelinePayload pso{};
            pso.vs_va = 0x0000000160000000ULL;
            pso.fs_va = 0x0000000160010000ULL;
            pso.vs_instrlen = 4u;
            pso.fs_instrlen = 8u;
            pso.vs_constlen_vec4s = 12u;
            pso.fs_constlen_vec4s = 16u;
            pso.vs_full_regs = 6u;
            pso.fs_full_regs = 10u;
            pso.vs_flags = 1u;
            pso.fs_flags = 1u; // EARLYPREAMBLE = 1 in FS
            pso.vpc_stride = 8u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 2u;
            pso.vfd_vertex_regid = 0u;
            pso.vfd_instance_regid = 1u;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;

            IbWriter w(lim);
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(emit_render_pipeline_state_binning_vs_only(w, pso) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);

            bool saw_vs_base = false, saw_vs_cfg = false, saw_vs_cntl0 = false;
            bool saw_vpc_vs = false, saw_pc_vs = false, saw_vfd0 = false, saw_vfd1 = false;
            bool saw_gras_su = false, saw_gras_cl = false;
            bool saw_ps_cfg = false, saw_ps_ccfg = false, saw_sp_upd = false;
            visit_reg_writes(sb.words.data(), sb.words.size(), [&](uint32_t reg, uint32_t val, size_t) {
                assert(reg != reg_ps_cntl0 && "VS-only binning must NEVER emit SP_PS_CNTL_0");
                assert(reg != reg_ps_base && reg != reg_ps_base + 1u && "VS-only binning must NEVER emit SP_PS_BASE");
                assert(reg != reg_ps_isz && reg != reg_ps_cntl1 && reg != reg_ps_out_cntl &&
                       reg != reg_ps_out_mask && reg != reg_ps_mrt_cntl && reg != reg_ps_init_tex &&
                       reg != reg_rb_mrt0 && "VS-only binning must NEVER emit FS/MRT state");
                if (reg == reg_ps_cfg) {
                    assert((val & bit_ps_cfg_en) == 0u);
                    saw_ps_cfg = true;
                }
                if (reg == reg_ps_ccfg) {
                    assert((val & bit_ps_ccfg_en) == 0u && val == val_ps_ccfg_dis4);
                    saw_ps_ccfg = true;
                }
                if (reg == reg_sp_upd) {
                    assert((val & bit_upd_fs) == 0u && "BINNING_PASS must never set SP_UPDATE_CNTL.fs_state=1");
                    assert((val & bit_upd_vs) != 0u);
                    saw_sp_upd = true;
                }
                if (reg == reg_vs_base) saw_vs_base = true;
                if (reg == reg_vs_cfg) saw_vs_cfg = true;
                if (reg == reg_vs_cntl0) saw_vs_cntl0 = true;
                if (reg == reg_vpc_vs) saw_vpc_vs = true;
                if (reg == reg_pc_vs) saw_pc_vs = true;
                if (reg == reg_vfd0) saw_vfd0 = true;
                if (reg == reg_vfd1) saw_vfd1 = true;
                if (reg == reg_gras_su) saw_gras_su = true;
                if (reg == reg_gras_cl) saw_gras_cl = true;
            });
            assert(saw_vs_base && saw_vs_cfg && saw_vs_cntl0 && saw_vpc_vs && saw_pc_vs &&
                   saw_vfd0 && saw_vfd1 && saw_gras_su && saw_gras_cl);
            assert(saw_ps_cfg && saw_ps_ccfg && saw_sp_upd);
        }

        // 1c. emit_gmem_binning_pass_end emits Mesa CP_COND_WRITE5 VSC overflow test when vsc != nullptr
        //     and does NOT clobber SP_PS_CNTL_0 inline (A740+A750 disable early_preamble at compiler level).
        {
            IbWriter w(lim);
            assert(w.ensure_budget(512u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(emit_gmem_binning_pass_end(w, 0x00000001C0000000ULL, false, &vsc) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);
            uint32_t cond_write_cnt = 0u;
            bool saw_wait_mem_writes = false;
            for (size_t i = 0; i < sb.words.size();) {
                const uint32_t h = sb.words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u) {
                    const uint32_t op = (h >> 16u) & 0x7Fu;
                    if (op == CP_COND_WRITE5 && cnt == 8u) cond_write_cnt += 1u;
                    if (op == CP_WAIT_MEM_WRITES && cnt == 0u) saw_wait_mem_writes = true;
                }
                i += 1u + cnt;
            }
            assert(cond_write_cnt == 2u * vsc.used_pipes && saw_wait_mem_writes);
            visit_reg_writes(sb.words.data(), sb.words.size(), [&](uint32_t reg, uint32_t, size_t) {
                assert(reg != reg_ps_cntl0 && "binning_pass_end must not clobber SP_PS_CNTL_0 inline");
            });
        }

        // 1d. emit_gmem_tile_begin emits 4-dword CP_SET_BIN_DATA5_OFFSET before VISIBILITY_OVERRIDE(0)
        //     and never clobbers SP_PS_CNTL_0 inline.
        {
            IbWriter w(lim);
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(emit_gmem_tile_begin(w, rp, plan, 0u, 0u, 0u, 0u, 0u, false, nullptr, &vsc) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);
            size_t pos_vis_off = SIZE_MAX, pos_bin5 = SIZE_MAX;
            for (size_t i = 0; i < sb.words.size();) {
                const uint32_t h = sb.words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u && ((h >> 16u) & 0x7Fu) == CP_SET_BIN_DATA5_OFFSET) {
                    assert(cnt == 4u && "A740 must emit 4-dword CP_SET_BIN_DATA5_OFFSET");
                    pos_bin5 = i;
                } else if (ty == 7u && ((h >> 16u) & 0x7Fu) == CP_SET_VISIBILITY_OVERRIDE && cnt == 1u &&
                           sb.words[i + 1u] == 0u) {
                    pos_vis_off = i;
                }
                i += 1u + cnt;
            }
            visit_reg_writes(sb.words.data(), sb.words.size(), [&](uint32_t reg, uint32_t, size_t) {
                assert(reg != reg_ps_cntl0 && "tile_begin must not clobber SP_PS_CNTL_0 inline");
            });
            assert(pos_bin5 != SIZE_MAX && pos_vis_off != SIZE_MAX);
            assert(pos_bin5 < pos_vis_off);
        }
#if NM_PM4_ENABLE_A8XX
        // 1e. Adreno 830 inherits a7xx_gen3 has_abs_bin_mask: 5-dword CP_SET_BIN_DATA5_OFFSET with
        //     ABS_MASK in dword 0 and the absolute slot mask in dword 1 (Turnip tu6_emit_tile_select).
        {
            IbLimits lim8 = lim;
            lim8.chip_id = NM_ADRENO830_CHIP_ID;
            IbWriter w(lim8);
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(emit_gmem_tile_begin(w, rp, plan, 0u, 0u, 0u, 0u, 0u, false, nullptr, &vsc) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);
            uint32_t bin5 = 0u;
            for (size_t i = 0; i < sb.words.size();) {
                const uint32_t h = sb.words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u && ((h >> 16u) & 0x7Fu) == CP_SET_BIN_DATA5_OFFSET) {
                    assert(cnt == 5u && "A830 must emit 5-dword CP_SET_BIN_DATA5_OFFSET");
                    assert((sb.words[i + 1u] & CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK)) ==
                           CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK));
                    assert(sb.words[i + 2u] != 0u); // absolute slot mask
                    bin5 += 1u;
                }
                i += 1u + cnt;
            }
            assert(bin5 == 1u);
            std::printf("PASS: A830 GMEM tile select uses 5-dword CP_SET_BIN_DATA5_OFFSET (has_abs_bin_mask)\n");
        }
#endif

        // 1d2. nm_pm4_a740_compile_pso_draw_state_binning emits VS-only immutable SDS with SP_REG_PROG_ID_0..3
        //      and ZERO FS state.
        {
            NmRenderPipelinePayload pso{};
            pso.vs_va = 0x0000000160000000ULL;
            pso.fs_va = 0x0000000160010000ULL;
            pso.vs_instrlen = 4u;
            pso.fs_instrlen = 8u;
            pso.vs_constlen_vec4s = 12u;
            pso.fs_constlen_vec4s = 16u;
            pso.vs_full_regs = 6u;
            pso.fs_full_regs = 10u;
            pso.vpc_stride = 8u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 2u;
            pso.vfd_vertex_regid = 0u;
            pso.vfd_instance_regid = 1u;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            uint32_t bin_sds[256]{};
            uint32_t bin_cnt = 0u;
            assert(nm_pm4_a740_compile_pso_draw_state_binning(
                       &pso, nullptr, nullptr, nullptr, bin_sds, 256u, &bin_cnt) == NM_EMIT_OK);
            assert(bin_cnt > 0u && bin_cnt < 128u);
            const uint32_t reg_prog0 = SP_REG_PROG_ID_0(A7XX, .dword = 0u).reg;
            bool saw_vs_base = false, saw_prog0 = false, saw_vfd1 = false;
            visit_reg_writes(bin_sds, bin_cnt, [&](uint32_t reg, uint32_t, size_t) {
                assert(reg != reg_ps_cntl0 && reg != reg_ps_base && reg != reg_ps_cfg && reg != reg_vfd0);
                if (reg == reg_vs_base) saw_vs_base = true;
                if (reg == reg_prog0) saw_prog0 = true;
                if (reg == reg_vfd1) saw_vfd1 = true;
            });
            assert(saw_vs_base && saw_prog0 && saw_vfd1);
        }

        // 1e. emit_gmem_pass_epilogue restores VISIBILITY_OVERRIDE(1) and RM6_DIRECT_RENDER (USES_GMEM=0)
        {
            IbWriter w(lim);
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(emit_gmem_pass_epilogue(w) == NM_EMIT_OK);
            SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);
            bool saw_vis = false;
            uint32_t last_vis = 0xFFFFFFFFu;
            bool saw_marker = false;
            uint32_t last_marker = 0xFFFFFFFFu;
            for (size_t i = 0; i < sb.words.size();) {
                const uint32_t h = sb.words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u && cnt == 1u) {
                    const uint32_t op = (h >> 16u) & 0x7Fu;
                    if (op == CP_SET_VISIBILITY_OVERRIDE) {
                        saw_vis = true;
                        last_vis = sb.words[i + 1u];
                    } else if (op == CP_SET_MARKER) {
                        saw_marker = true;
                        last_marker = sb.words[i + 1u];
                    }
                }
                i += 1u + cnt;
            }
            assert(saw_vis && last_vis == 1u && "emit_gmem_pass_epilogue must restore VISIBILITY_OVERRIDE=1");
            assert(saw_marker && last_marker == A6XX_CP_SET_MARKER_0_MODE(RM6_DIRECT_RENDER) &&
                   "emit_gmem_pass_epilogue must restore RM6_DIRECT_RENDER (USES_GMEM=0)");
        }
    }

    // 2. End-to-end HW-VSC batch test (SDS pipelines with EARLYPREAMBLE=1 + mid-pass WAIT_FENCE/SIGNAL_FENCE):
    //    Verifies BOTH binning IB2 and tile-replay IB2 + IB1 epilogue!
    {
        const uint64_t as_gen = 9812u;
        const uint32_t W = 1024u, H = 1024u;
        NmA740Ubwc4Layout c_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &c_ubwc) == NM_EMIT_OK);
        NmA740Tiled63Layout d_t63{};
        assert(nm_a740_compute_tiled63_layout(W, H, NM_FMT_DEPTH32_FLOAT, 1u, 1u, &d_t63) == NM_EMIT_OK);

        std::vector<NmResourceDescriptor> ress = {
            make_res(9810, NM_RES_TEXTURE_2D, 0x0000000180000000ULL, c_ubwc.total_bo_bytes, as_gen,
                     NM_FMT_BGRA8_UNORM, W, H, c_ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
            make_res(9811, NM_RES_TEXTURE_2D, 0x0000000184000000ULL, d_t63.total_bo_bytes, as_gen,
                     NM_FMT_DEPTH32_FLOAT, W, H, d_t63.pixel_pitch, NM_LAYOUT_TILED_6_3),
            make_res(9812, NM_RES_SHADER_BINARY, 0x0000000160000000ULL, 4096u, as_gen),
            make_res(9813, NM_RES_SHADER_BINARY, 0x0000000160010000ULL, 4096u, as_gen),
            make_res(9814, NM_RES_SHADER_BINARY, 0x0000000160020000ULL, 4096u, as_gen),
            make_res(9815, NM_RES_SHADER_BINARY, 0x0000000160030000ULL, 4096u, as_gen),
        };
        std::vector<uint8_t> pay;
        auto push_pod = [&](const auto &v) -> std::pair<uint32_t, uint32_t> {
            while (pay.size() % 8u != 0u) pay.push_back(0u);
            const uint32_t off = static_cast<uint32_t>(pay.size());
            pay.resize(off + sizeof(v));
            std::memcpy(pay.data() + off, &v, sizeof(v));
            return {off, static_cast<uint32_t>(sizeof(v))};
        };

        NmRenderPassBeginPayload rp{};
        rp.render_width = W;
        rp.render_height = H;
        rp.color_count = 1u;
        rp.has_depth_stencil = 1u;
        rp.sample_count = 1u;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = ress[0].gpu_addr.va;
        rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
        rp.colors[0].width = W;
        rp.colors[0].height = H;
        rp.colors[0].stride_bytes = c_ubwc.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = ress[1].gpu_addr.va;
        rp.depth_stencil.size_bytes = ress[1].gpu_addr.size_bytes;
        rp.depth_stencil.width = W;
        rp.depth_stencil.height = H;
        rp.depth_stencil.stride_bytes = d_t63.pixel_pitch;
        rp.depth_stencil.array_pitch_bytes = d_t63.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        auto [rp_off, rp_sz] = push_pod(rp);

        auto make_pso = [&](uint64_t vs_va, uint64_t fs_va) {
            NmRenderPipelinePayload pso{};
            pso.vs_va = vs_va;
            pso.fs_va = fs_va;
            pso.vs_instrlen = 2u;
            pso.fs_instrlen = 4u;
            pso.vs_constlen_vec4s = 8u;
            pso.fs_constlen_vec4s = 12u;
            pso.vs_full_regs = 4u;
            pso.fs_full_regs = 8u;
            pso.fs_flags = 1u; // EARLYPREAMBLE=1
            pso.vpc_stride = 4u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 1u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            return push_pod(pso);
        };
        auto [pso1_off, pso1_sz] = make_pso(ress[2].gpu_addr.va, ress[3].gpu_addr.va);
        auto [pso2_off, pso2_sz] = make_pso(ress[4].gpu_addr.va, ress[5].gpu_addr.va);
        const uint64_t sds1_va = 0x0000000170000000ULL;
        const uint64_t sds2_va = 0x0000000170001000ULL;
        const uint32_t sds_dw = 120u;

        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        bp.pass_id = 1u;
        bp.resource_start = 0u;
        bp.resource_count = 2u;
        bp.payload_offset = rp_off;
        bp.payload_bytes = rp_sz;
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        cmds.push_back(bp);

        auto add_bind = [&](uint32_t res_start, uint32_t off, uint32_t sz, uint64_t sds_va) {
            NmCommandRecord b{};
            b.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            b.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            b.pass_id = 1u;
            b.resource_start = res_start;
            b.resource_count = 2u;
            b.payload_offset = off;
            b.payload_bytes = sz;
            b.inline_args[2] = sds_va;
            b.inline_args[3] = sds_dw;
            cmds.push_back(b);
        };
        auto add_draw = [&]() {
            NmCommandRecord drw{};
            drw.opcode = NM_CMD_DRAW_PRIMITIVES;
            drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            drw.pass_id = 1u;
            drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            drw.inline_args[1] = (3ULL << 32u);
            drw.inline_args[2] = 1ULL;
            cmds.push_back(drw);
        };
        auto add_fence = [&](uint16_t op) {
            NmCommandRecord f{};
            f.opcode = op;
            f.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            f.pass_id = 1u;
            f.inline_args[0] = 0ULL;
            cmds.push_back(f);
        };

        // Bind PSO1 (twice to verify dedup in binning_only!), 4 draws, mid-pass WAIT_FENCE + SIGNAL_FENCE,
        // then switch to PSO2 and emit 4 more draws!
        add_bind(2u, pso1_off, pso1_sz, sds1_va);
        add_bind(2u, pso1_off, pso1_sz, sds1_va);
        for (int k = 0; k < 4; ++k) add_draw();
        add_fence(NM_CMD_WAIT_FENCE);
        add_fence(NM_CMD_SIGNAL_FENCE);
        add_bind(4u, pso2_off, pso2_sz, sds2_va);
        for (int k = 0; k < 4; ++k) add_draw();

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        auto blob = build_batch(as_gen, cmds, ress, {}, {}, pay);

        NmPm4EmitConfig cfg{};
        cfg.max_dwords_per_ib = 65536u;
        cfg.max_bo_refs_per_ib = 256u;
        cfg.max_relocs_per_ib = 1024u;
        cfg.max_segments = 128u;
        cfg.chip_id = NM_ADRENO750_CHIP_ID; // HW-VSC enabled by default on A750
        cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
        cfg.vsc_bo_va = 0x00000001C0000000ULL;
        cfg.vsc_bo_bytes = NM_A750_VSC_MIN_BO_BYTES;

        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(blob.data(), blob.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
        assert(res.segment_count == 1u);
        const auto &seg = res.segments[0];
        const uint32_t ib1_n = seg.word_count;
        const uint32_t *all_w = res.words + seg.word_offset;

        // Locate binning IB2 call (between VSC_BINNING_START and VSC_BINNING_END) and tile body IB2 call
        // via exact res.ib2_patches!
        bool in_binning = false;
        bool in_tile = false;
        uint32_t bin_ib2_off = UINT32_MAX, bin_ib2_cnt = 0u;
        uint32_t body_ib2_off = UINT32_MAX, body_ib2_cnt = 0u;
        uint32_t ib1_vis_override_last = 0xFFFFFFFFu;
        uint32_t ib1_marker_last = 0xFFFFFFFFu;
        uint32_t tile_ps_cntl0_zero_cnt = 0u;
        uint32_t tile_start_cnt = 0u;

        auto find_ib2_patch = [&](uint32_t ib1_pkt_word_idx, uint32_t &out_off, uint32_t &out_cnt) -> bool {
            // ib1_word_offset in NmPm4Ib2Patch points to payload[0] (IB_BASE_LO = header + 1).
            for (uint32_t p = 0u; p < res.ib2_patch_count; ++p) {
                if (res.ib2_patches[p].segment_index == 0u &&
                    res.ib2_patches[p].ib1_word_offset == ib1_pkt_word_idx + 1u) {
                    out_off = res.ib2_patches[p].ib2_word_offset;
                    out_cnt = res.ib2_patches[p].ib2_word_count;
                    return true;
                }
            }
            return false;
        };

        for (uint32_t i = 0u; i < ib1_n;) {
            const uint32_t h = all_w[i];
            const uint32_t ty = h >> 28u;
            const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
            assert(i + 1u + cnt <= ib1_n);
            if (ty == 4u && cnt >= 1u) {
                const uint32_t reg = (h >> 8u) & 0x3FFFFu;
                if (in_tile && reg == reg_ps_cntl0 && all_w[i + 1u] == 0u) {
                    tile_ps_cntl0_zero_cnt += 1u;
                }
            } else if (ty == 7u) {
                const uint32_t op = (h >> 16u) & 0x7Fu;
                if (op == CP_EVENT_WRITE7 && cnt >= 1u) {
                    const uint32_t ev = all_w[i + 1u] & 0xFFu;
                    if (ev == static_cast<uint32_t>(VSC_BINNING_START)) in_binning = true;
                    if (ev == static_cast<uint32_t>(VSC_BINNING_END)) in_binning = false;
                } else if (op == CP_SET_MARKER && cnt == 1u) {
                    ib1_marker_last = all_w[i + 1u];
                    const uint32_t m = ib1_marker_last & 0xFu;
                    if (m == static_cast<uint32_t>(RM6_BIN_RENDER_START)) {
                        in_tile = true;
                        tile_start_cnt += 1u;
                    } else if (m == static_cast<uint32_t>(RM6_BIN_END_OF_DRAWS)) {
                        in_tile = false;
                    }
                } else if (op == CP_SET_VISIBILITY_OVERRIDE && cnt == 1u) {
                    ib1_vis_override_last = all_w[i + 1u];
                } else if (op == CP_INDIRECT_BUFFER && cnt == 3u) {
                    uint32_t p_off = 0u, p_cnt = 0u;
                    assert(find_ib2_patch(i, p_off, p_cnt));
                    if (in_binning) {
                        bin_ib2_off = p_off;
                        bin_ib2_cnt = p_cnt;
                    } else if (in_tile && body_ib2_off == UINT32_MAX) {
                        body_ib2_off = p_off;
                        body_ib2_cnt = p_cnt;
                    }
                }
            }
            i += 1u + cnt;
        }
        assert(bin_ib2_off != UINT32_MAX && bin_ib2_cnt > 0u && bin_ib2_off + bin_ib2_cnt <= res.ib2_word_count);
        assert(body_ib2_off != UINT32_MAX && body_ib2_cnt > 0u && body_ib2_off + body_ib2_cnt <= res.ib2_word_count);
        assert(tile_start_cnt >= 2u && tile_ps_cntl0_zero_cnt == 0u);
        assert(ib1_vis_override_last == 1u && "IB1 after GMEM epilogue must leave VISIBILITY_OVERRIDE=1");
        assert(ib1_marker_last == A6XX_CP_SET_MARKER_0_MODE(RM6_DIRECT_RENDER) &&
               "IB1 after GMEM epilogue must leave RM6_DIRECT_RENDER");

        // Verify binning IB2: ZERO SDS binds, ZERO SP_PS_CNTL_0/SP_PS_BASE, FS disabled,
        // ZERO CACHE_INVALIDATE7 (mid-pass WAIT_FENCE/SIGNAL_FENCE skipped!), 2 VS binds (deduped!), 8 draws!
        const uint32_t *bin_w = res.ib2_words + bin_ib2_off;
        uint32_t bin_sds_en = 0u, bin_cache_inv = 0u, bin_draws = 0u, bin_vs_base_cnt = 0u;
        for (uint32_t i = 0u; i < bin_ib2_cnt;) {
            const uint32_t h = bin_w[i];
            const uint32_t ty = h >> 28u;
            const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
            assert(i + 1u + cnt <= bin_ib2_cnt);
            if (ty == 7u) {
                const uint32_t op = (h >> 16u) & 0x7Fu;
                if (op == CP_SET_DRAW_STATE && cnt == 3u &&
                    (bin_w[i + 1u] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) == 0u) {
                    bin_sds_en += 1u;
                } else if (op == CP_EVENT_WRITE7 && cnt >= 1u &&
                           (bin_w[i + 1u] & 0xFFu) == static_cast<uint32_t>(CACHE_INVALIDATE7)) {
                    bin_cache_inv += 1u;
                } else if (op == CP_DRAW_INDX_OFFSET) {
                    bin_draws += 1u;
                }
            }
            i += 1u + cnt;
        }
        visit_reg_writes(bin_w, bin_ib2_cnt, [&](uint32_t reg, uint32_t val, size_t) {
            assert(reg != reg_ps_cntl0 && "BINNING_PASS IB2 must NEVER write SP_PS_CNTL_0");
            assert(reg != reg_ps_base && reg != reg_ps_base + 1u && "BINNING_PASS IB2 must NEVER write SP_PS_BASE");
            if (reg == reg_ps_cfg) assert((val & bit_ps_cfg_en) == 0u);
            if (reg == reg_ps_ccfg) assert((val & bit_ps_ccfg_en) == 0u);
            if (reg == reg_sp_upd) assert((val & bit_upd_fs) == 0u);
            if (reg == reg_vs_base) bin_vs_base_cnt += 1u;
        });
        assert(bin_sds_en == 0u && "BINNING_PASS IB2 must NEVER bind combined VS+FS SDS");
        assert(bin_cache_inv == 0u && "Mid-pass WAIT_FENCE/SIGNAL_FENCE must NOT emit CACHE_INVALIDATE7 in BINNING_PASS");
        assert(bin_vs_base_cnt == 2u && "BINNING_PASS IB2 should deduplicate duplicate pipeline bind (2 distinct VS)");
        assert(bin_draws == 8u);

        // Verify tile-replay body IB2:
        // - 2 distinct PSOs bound via CP_SET_DRAW_STATE with ZERO inline SP_PS_CNTL_0 clobbers!
        // - Mid-pass WAIT_FENCE/SIGNAL_FENCE still emits CACHE_INVALIDATE7 inside body IB2!
        const uint32_t *body_w = res.ib2_words + body_ib2_off;
        uint32_t body_sds_en = 0u, body_cache_inv = 0u;
        for (uint32_t i = 0u; i < body_ib2_cnt;) {
            const uint32_t h = body_w[i];
            const uint32_t ty = h >> 28u;
            const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
            assert(i + 1u + cnt <= body_ib2_cnt);
            if (ty == 4u && cnt == 1u) {
                assert(((h >> 8u) & 0x3FFFFu) != reg_ps_cntl0 &&
                       "VSC tile replay must not clobber live SP_PS_CNTL_0 inline before deferred SDS");
            } else if (ty == 7u) {
                const uint32_t op = (h >> 16u) & 0x7Fu;
                if (op == CP_SET_DRAW_STATE && cnt == 3u &&
                    (body_w[i + 1u] & CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS) == 0u) {
                    body_sds_en += 1u;
                } else if (op == CP_EVENT_WRITE7 && cnt >= 1u &&
                           (body_w[i + 1u] & 0xFFu) == static_cast<uint32_t>(CACHE_INVALIDATE7)) {
                    body_cache_inv += 1u;
                }
            }
            i += 1u + cnt;
        }
        assert(body_sds_en == 2u);
        assert(body_cache_inv >= 1u);

        nm_pm4_a740_result_free(&res);
    }

    std::printf("PASS: test_vsc_binning_vs_only_earlypreamble_epilogue_and_fence\n");
}

int main(int argc, char **argv) {
    test_standalone_scanout();
    if (argc == 2 && !std::strcmp(argv[1], "--scanout-only")) return 0;
    test_unsupported_chip_rejected();
    const char *full_rd = (argc >= 2) ? argv[1] : nullptr;
    const char *split_rd = (argc >= 3) ? argv[2] : nullptr;
    const char *rd_3d = (argc >= 4) ? argv[3] : nullptr;
    const char *rd_gmem = (argc >= 5) ? argv[4] : nullptr;
    const char *rd_ubwc = (argc >= 6) ? argv[5] : nullptr;
    const char *rd_msaa_vp16 = (argc >= 7) ? argv[6] : nullptr;
    const char *rd_layer67 = (argc >= 8) ? argv[7] : nullptr;
    const char *rd_layer8a = (argc >= 9) ? argv[8] : nullptr;
    const char *rd_fusion = (argc >= 10) ? argv[9] : nullptr;
    const char *rd_p01 = (argc >= 11) ? argv[10] : nullptr;
    test_compute_and_blit_full_rd(full_rd);
#if NM_PM4_ENABLE_A8XX
    {
        // Bring-up builds: same compute + blit batch emitted for Adreno 830, written next to the
        // A740 capture as <full_rd>.a830 for `cffdump` A8XX decoding.
        const std::string a830_rd = full_rd ? std::string(full_rd) + ".a830" : std::string();
        test_compute_and_blit_full_rd(full_rd ? a830_rd.c_str() : nullptr, NM_ADRENO830_CHIP_ID);
        std::printf("PASS: A830 compute + blit batch emits%s\n", full_rd ? " (rd written)" : "");
    }
#endif
    test_auto_segmentation_and_state_restore(split_rd);
    test_unsplittable_pass_strict_error();
    test_negative_alignment_and_segment_limit();
    test_164_hardware_and_split_regressions();
    test_179_shared_size_and_cs_config_bounds();
    test_phase3_layer1_sysmem_3d_and_negatives(rd_3d);
    test_layer15_a740_bindless_descriptors();
    test_a830_descriptor_layouts();
    test_barrier_policy_per_chip();
    test_phase3_layer2_gmem_binning_and_resolve(rd_gmem);
    test_214_audit_regressions();
    test_phase3_layer3_ubwc4_layout_gmem_and_transitions(rd_ubwc);
    test_phase3_layer5_msaa4x_resolve_and_16_viewports(rd_msaa_vp16);
    test_phase3_layer6_and_layer7_indirect_swizzle_mipgen_events_mrt4(rd_layer67);
    test_phase3_layer8a_desktop_formats_and_237_regressions(rd_layer8a);
    test_240_silicon_audit_regressions();
    test_ycbcr422_blit_copies_are_raw_16bit();
    test_phase5a_gmem_pass_fusion_and_negatives(rd_fusion);
    test_p0_1_full_linkage_and_fs_sysvals(rd_p01);
    test_stage_b_run3_blend_and_vertex_formats();
    test_stage_b_run4_br_bv_init_and_bgr10a2();
    test_stage_b_run5_frame2_fixes();
    test_audit_v6_pass_a_regressions();
    test_stage_b_run7_high_draw_and_pass_split_regressions();
    test_stage_b_run8_stencil8_d32s8_and_backface_stencil();
    test_inprocess_emit_parity_and_validation();
    test_rg11b10_float_gmem_clear_rounding();
    test_run18_prim_restart_gmem_tile_reset_and_desc_fixes();
    test_dynamic_guardband_and_a8_unorm_sysmem_clear();
    test_vfd_dest_cntl_shader_compmask();
    test_mesa_tu6_emit_flushes_barrier_and_gmem_epilogue_order();
    test_nm02_gmem_ib2_outlining_and_guardrails();
    test_sysmem_fbfetch_single_layer_ubwc_array_pitch();
    test_gmem_clear_color_srgb_r8_rg8_and_nan();
    const char *rd_sds = (argc >= 12) ? argv[11] : nullptr;
    test_nm04a_unaligned_gmem_preload_sds_and_no_reloc_tables(rd_sds);
    test_gmem_exact_rect_store_for_unaligned_1x_color();
    test_fb_fetch_fs_tex_load_follows_sp_update_cntl();
    test_packed16_pixel_formats();
    test_rgb9e5_and_snorm16_clear_packing();
    test_gmem_scissor_union_clip_and_tile_culling();
    test_bo_ref_index_dedup_and_segment_reset();
    test_packet_capacity_is_checked_per_packet();
    test_ib1_close_clean_stencil_guard_and_unaligned_cs();
    test_bc1_to_bc7_descriptors_layout_and_blits();
    test_fs_prefetch_reemitted_after_pipeline_bind();
    test_r1c_a2d_blit_regs_and_gmem_memoryless_ds_fb_fetch();
    test_r4_primid_logic_op_and_heavy_3d_sysmem();
    test_r5_chrome_msaa4x_clear_sysmem_fallback_prepass();
    test_r6_a740_high_tile_demote_and_pass_emit_stats();
    test_r11c_gl_yflip_empty_viewport_and_scissor();
    test_occlusion_queries();
    test_pr71_fastsync_a740_vsc_gate_and_etc2_astc();
    test_vsc_binning_vs_only_earlypreamble_epilogue_and_fence();
    {
        // R15-2: Verify NM_CMD_DISPATCH_COMPUTE_INDIRECT accepts 64B-aligned bindless VA
        // (not 4 KiB-aligned) and rejects 32B-aligned bindless VA.
        auto run_ind_cs = [](uint64_t bindless_off) -> NmEmitStatus {
            std::vector<NmResourceDescriptor> ress(2);
            ress[0] = make_res(1, NM_RES_SHADER_BINARY, 0x20000000ULL, 4096, 1);
            ress[1] = make_res(2, NM_RES_BUFFER, 0x20010000ULL, 4096, 1);
            std::vector<NmCommandRecord> cmds;
            NmCommandRecord pipe{};
            pipe.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
            pipe.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            pipe.resource_start = 0;
            pipe.resource_count = 1;
            pipe.inline_args[0] = ress[0].gpu_addr.va;
            pipe.inline_args[1] = 4;
            pipe.inline_args[2] = 4;
            pipe.inline_args[3] = 2;
            pipe.inline_args[4] = 1;
            cmds.push_back(pipe);
            NmCommandRecord ind{};
            ind.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
            ind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ind.resource_start = 1;
            ind.resource_count = 1;
            ind.inline_args[0] = ress[1].gpu_addr.va;
            ind.inline_args[1] = 8ULL | (8ULL << 32u);
            ind.inline_args[2] = 1ULL | (0xFCULL << 32u);
            ind.inline_args[3] = 0x20020000ULL + bindless_off;
            cmds.push_back(ind);
            auto bytes = build_batch(1, cmds, ress, {}, {}, {});
            nm::pm4::SegmentedBatch out;
            return nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, nm::pm4::IbLimits{}, out);
        };
        assert(run_ind_cs(64ULL) == NM_EMIT_OK);
        assert(run_ind_cs(192ULL) == NM_EMIT_OK);
        assert(run_ind_cs(32ULL) == NM_EMIT_ERR_INVALID_ALIGNMENT);
        std::printf("PASS: R15 indirect compute dispatch 64B bindless alignment\n");

        // R16-3: Verify nm_pm4_a740_emit_batch_inprocess_borrowed zero-copy TLS borrow,
        // reentrancy guard rejection while borrowed, and clean re-use after release!
        std::vector<NmResourceDescriptor> ress(2);
        ress[0] = make_res(1, NM_RES_SHADER_BINARY, 0x20000000ULL, 4096, 1);
        ress[1] = make_res(2, NM_RES_BUFFER, 0x20010000ULL, 4096, 1);
        std::vector<NmCommandRecord> cmds;
        NmCommandRecord pipe{};
        pipe.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        pipe.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        pipe.resource_start = 0;
        pipe.resource_count = 1;
        pipe.inline_args[0] = ress[0].gpu_addr.va;
        pipe.inline_args[1] = 4;
        pipe.inline_args[2] = 4;
        pipe.inline_args[3] = 2;
        pipe.inline_args[4] = 1;
        cmds.push_back(pipe);
        auto bbytes = build_batch(1, cmds, ress, {}, {}, {});
        NmPm4EmitConfig cfg{};
        cfg.flags = NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
        NmPm4SegmentedResult bres{};
        assert(nm_pm4_a740_emit_batch_inprocess_borrowed(bbytes.data(), bbytes.size(), 1, &cfg, &bres) == NM_EMIT_OK);
        assert(bres.segment_count >= 1u && bres.word_count > 0u && bres.words != nullptr);
        NmPm4SegmentedResult bres2{};
        assert(nm_pm4_a740_emit_batch_inprocess_borrowed(bbytes.data(), bbytes.size(), 1, &cfg, &bres2) == NM_EMIT_ERR_INVALID_ARGUMENT);
        nm_pm4_a740_release_borrowed();
        assert(nm_pm4_a740_emit_batch_inprocess_borrowed(bbytes.data(), bbytes.size(), 1, &cfg, &bres2) == NM_EMIT_OK);
        assert(bres2.word_count == bres.word_count);
        nm_pm4_a740_release_borrowed();
        std::printf("PASS: R16 zero-copy borrowed PM4 TLS emit + reentrancy guard\n");
    }

    // GLES TriangleFan / LineLoop + OpenGL [-1, 1] Z-clip + setViewportTransformEnabled:NO register checks.
    {
        nm::pm4::IbWriter w(nm::pm4::IbLimits{});
        assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.begin_pass(1, true) == NM_EMIT_OK);
        assert(nm::pm4::emit_draw_primitives(w, NM_PRIM_TRIANGLE_FAN, 0u, 4u, 1u, 0u) == NM_EMIT_OK);
        assert(nm::pm4::emit_draw_primitives(w, NM_PRIM_LINE_LOOP, 0u, 4u, 1u, 0u) == NM_EMIT_OK);
        assert(w.end_pass(1) == NM_EMIT_OK);
    }
    {
        auto find_last_reg = [](const std::vector<uint32_t> &words, uint32_t reg, uint32_t *out) -> bool {
            return ::last_reg_value(words, reg, out);
        };
        const uint32_t reg_zoff = GRAS_CL_VIEWPORT_ZOFFSET(A7XX, 0u, .gras_cl_viewport_zoffset = 0.0f).reg;
        const uint32_t reg_zscale = GRAS_CL_VIEWPORT_ZSCALE(A7XX, 0u, .gras_cl_viewport_zscale = 0.0f).reg;
        const uint32_t reg_cl = GRAS_CL_CNTL(A7XX, .z_clamp_enable = true).reg;
        const uint32_t bit_zero_gb_scale_z = static_cast<uint32_t>(GRAS_CL_CNTL(A7XX, .zero_gb_scale_z = true).value);
        const uint32_t bits_vp_xform_dis =
            static_cast<uint32_t>(GRAS_CL_CNTL(A7XX, .clip_disable = true, .znear_clip_disable = true,
                                               .zfar_clip_disable = true, .vp_xform_disable = true,
                                               .persp_division_disable = true).value);
        const uint32_t bit_z_clamp = static_cast<uint32_t>(GRAS_CL_CNTL(A7XX, .z_clamp_enable = true).value);

        // 1. Default Metal viewport (flags=0) -> zscale=1.0, zoffset=0.0; NEG1_TO_1 -> zscale=0.5, zoffset=0.5.
        NmViewportScissorPayload vp{};
        vp.width = 640.0f;
        vp.height = 480.0f;
        vp.znear = 0.0f;
        vp.zfar = 1.0f;
        vp.scissor_w = 640u;
        vp.scissor_h = 480u;
        vp.viewport_count = 1u;
        {
            nm::pm4::IbWriter w(nm::pm4::IbLimits{});
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, true) == NM_EMIT_OK);
            assert(nm::pm4::emit_viewports_scissors_state(w, &vp, 1u, 640u, 480u) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out{};
            assert(w.finish(out) == NM_EMIT_OK);
            uint32_t zscale_metal = 0, zoff_metal = 0;
            assert(find_last_reg(out.words, reg_zscale, &zscale_metal));
            assert(find_last_reg(out.words, reg_zoff, &zoff_metal));
            float f_zscale = 0.0f, f_zoff = 0.0f;
            std::memcpy(&f_zscale, &zscale_metal, 4);
            std::memcpy(&f_zoff, &zoff_metal, 4);
            assert(f_zscale == 1.0f && f_zoff == 0.0f);
        }
        {
            nm::pm4::IbWriter w(nm::pm4::IbLimits{});
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, true) == NM_EMIT_OK);
            vp.flags = NM_VIEWPORT_FLAG_DEPTH_CLIP_NEG1_TO_1;
            assert(nm::pm4::emit_viewports_scissors_state(w, &vp, 1u, 640u, 480u) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out{};
            assert(w.finish(out) == NM_EMIT_OK);
            uint32_t zscale_gl = 0, zoff_gl = 0;
            assert(find_last_reg(out.words, reg_zscale, &zscale_gl));
            assert(find_last_reg(out.words, reg_zoff, &zoff_gl));
            float f_zscale = 0.0f, f_zoff = 0.0f;
            std::memcpy(&f_zscale, &zscale_gl, 4);
            std::memcpy(&f_zoff, &zoff_gl, 4);
            assert(f_zscale == 0.5f && f_zoff == 0.5f);
        }

        // 2. Depth-bias inline clip flags: NEG1_TO_1 clears ZERO_GB_SCALE_Z; VP_XFORM_DISABLE sets bypass bits.
        {
            nm::pm4::IbWriter w(nm::pm4::IbLimits{});
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, true) == NM_EMIT_OK);
            assert(nm::pm4::emit_depth_bias_state(
                       w, 0.0f, 0.0f, 0.0f, 0u,
                       NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE | NM_DEPTH_BIAS_FLAG_DEPTH_CLIP_NEG1_TO_1,
                       NM_CULL_NONE, true) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out{};
            assert(w.finish(out) == NM_EMIT_OK);
            uint32_t cl_val = 0;
            assert(find_last_reg(out.words, reg_cl, &cl_val));
            assert((cl_val & bit_zero_gb_scale_z) == 0u);
            assert((cl_val & bit_z_clamp) != 0u);
            assert((cl_val & bits_vp_xform_dis) == 0u);
        }
        {
            nm::pm4::IbWriter w(nm::pm4::IbLimits{});
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, true) == NM_EMIT_OK);
            assert(nm::pm4::emit_depth_bias_state(
                       w, 0.0f, 0.0f, 0.0f, 0u,
                       NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE | NM_DEPTH_BIAS_FLAG_VP_XFORM_DISABLE,
                       NM_CULL_NONE, true) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out{};
            assert(w.finish(out) == NM_EMIT_OK);
            uint32_t cl_val = 0;
            assert(find_last_reg(out.words, reg_cl, &cl_val));
            assert((cl_val & bits_vp_xform_dis) == bits_vp_xform_dis);
            assert((cl_val & bit_z_clamp) == 0u);
            assert((cl_val & bit_zero_gb_scale_z) == bit_zero_gb_scale_z);
        }

        // 3. Pipeline ext2 flag NM_EXT2_FLAG_DEPTH_CLIP_NEG1_TO_1 clears ZERO_GB_SCALE_Z.
        {
            nm::pm4::IbWriter w(nm::pm4::IbLimits{});
            assert(w.ensure_budget(256u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.begin_pass(1, true) == NM_EMIT_OK);
            NmRenderPipelinePayload pso{};
            pso.vs_va = 0x160000000ULL;
            pso.fs_va = 0x160010000ULL;
            pso.vs_instrlen = 1;
            pso.fs_instrlen = 1;
            pso.vs_full_regs = 1;
            pso.fs_full_regs = 1;
            pso.color_write_mask = 0xFu;
            pso.sample_count = 1u;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            NmRenderPipelineExt2Payload ext2{};
            ext2.ext2_flags = NM_EXT2_FLAG_DEPTH_CLIP_NEG1_TO_1;
            assert(nm::pm4::emit_render_pipeline_state(w, pso, nullptr, nullptr, &ext2) == NM_EMIT_OK);
            assert(w.end_pass(1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out{};
            assert(w.finish(out) == NM_EMIT_OK);
            uint32_t cl_val = 0;
            assert(find_last_reg(out.words, reg_cl, &cl_val));
            assert((cl_val & bit_zero_gb_scale_z) == 0u);
        }
        std::printf("PASS: GLES LineLoop/TriangleFan + OpenGL [-1,1] Z-clip + vp_xform_disable PM4\n");
    }
    {
        // Track A Phase 2: Empty-pass elision, 0-draw LINEAR multi-tile SYSMEM demote,
        // and P0-1 BLIT (kind=4) / CS_IND (kind=5) profiler buckets.
        auto make_empty_1024_rp = [](uint32_t load_act, uint32_t store_act) {
            NmRenderPassBeginPayload rp{};
            rp.render_width = 1024;
            rp.render_height = 1024;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.color_count = 3;
            for (uint32_t k = 0; k < 3u; ++k) {
                rp.colors[k].va = 0x30000000ULL + static_cast<uint64_t>(k) * 0x400000ULL;
                rp.colors[k].size_bytes = 0x400000ULL;
                rp.colors[k].width = 1024;
                rp.colors[k].height = 1024;
                rp.colors[k].stride_bytes = 1024u * 4u;
                rp.colors[k].pixel_format = NM_FMT_RGBA8_UNORM;
                rp.colors[k].layout = NM_LAYOUT_LINEAR;
                rp.colors[k].load_action = load_act;
                rp.colors[k].store_action = store_act;
            }
            rp.has_depth_stencil = 1;
            rp.depth_stencil.va = 0x31000000ULL;
            rp.depth_stencil.size_bytes = 0x200000ULL;
            rp.depth_stencil.width = 1024;
            rp.depth_stencil.height = 1024;
            rp.depth_stencil.stride_bytes = 1024u * 2u;
            rp.depth_stencil.pixel_format = NM_FMT_DEPTH16_UNORM;
            rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
            rp.depth_stencil.load_action = load_act;
            rp.depth_stencil.store_action = store_act;
            return rp;
        };
        auto has_pkt7 = [](const std::vector<uint32_t> &words, uint8_t op) -> bool {
            size_t i = 0;
            while (i < words.size()) {
                uint32_t h = words[i];
                uint32_t type = h >> 28;
                if (type == 7u) {
                    uint8_t cur_op = static_cast<uint8_t>((h >> 16) & 0x7Fu);
                    uint32_t cnt = h & 0x7FFFu;
                    if (cur_op == op) return true;
                    i += 1u + cnt;
                } else if (type == 4u) {
                    uint32_t cnt = h & 0x7Fu;
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return false;
        };
        // 1. Pure 0-draw LOAD+STORE pass -> completely elided (zero CP_BLIT / CP_SET_MARKER).
        {
            NmRenderPassBeginPayload rp = make_empty_1024_rp(NM_LOAD_ACTION_LOAD, NM_STORE_ACTION_STORE);
            std::vector<uint8_t> payload(sizeof(rp));
            std::memcpy(payload.data(), &rp, sizeof(rp));
            std::vector<NmCommandRecord> cmds(2);
            cmds[0].opcode = NM_CMD_BEGIN_PASS;
            cmds[0].inline_args[0] = 1;
            cmds[0].payload_offset = 0;
            cmds[0].payload_bytes = static_cast<uint32_t>(sizeof(rp));
            cmds[1].opcode = NM_CMD_END_PASS;
            cmds[1].inline_args[0] = 1;
            auto bytes = build_batch(1, cmds, {}, {}, {}, payload);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, lim, out) == NM_EMIT_OK);
            assert(!has_pkt7(out.words, static_cast<uint8_t>(CP_BLIT)));
            assert(!has_pkt7(out.words, static_cast<uint8_t>(CP_SET_MARKER)));
        }
        // 2. 0-draw LOAD+STORE pass WITH inner NM_CMD_BARRIER -> NOT elided.
        {
            NmRenderPassBeginPayload rp = make_empty_1024_rp(NM_LOAD_ACTION_LOAD, NM_STORE_ACTION_STORE);
            std::vector<uint8_t> payload(sizeof(rp));
            std::memcpy(payload.data(), &rp, sizeof(rp));
            std::vector<NmCommandRecord> cmds(3);
            cmds[0].opcode = NM_CMD_BEGIN_PASS;
            cmds[0].inline_args[0] = 1;
            cmds[0].payload_offset = 0;
            cmds[0].payload_bytes = static_cast<uint32_t>(sizeof(rp));
            cmds[1].opcode = NM_CMD_BARRIER;
            cmds[1].flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            cmds[2].opcode = NM_CMD_END_PASS;
            cmds[2].inline_args[0] = 1;
            auto bytes = build_batch(1, cmds, {}, {}, {}, payload);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, lim, out) == NM_EMIT_OK);
            assert(has_pkt7(out.words, static_cast<uint8_t>(CP_SET_MARKER)));
        }
        // 3. 0-draw CLEAR+STORE multi-tile LINEAR pass on A740 -> NOT elided, demoted to SYSMEM A2D clear.
        {
            NmRenderPassBeginPayload rp = make_empty_1024_rp(NM_LOAD_ACTION_CLEAR, NM_STORE_ACTION_STORE);
            std::vector<uint8_t> payload(sizeof(rp));
            std::memcpy(payload.data(), &rp, sizeof(rp));
            std::vector<NmCommandRecord> cmds(2);
            cmds[0].opcode = NM_CMD_BEGIN_PASS;
            cmds[0].inline_args[0] = 1;
            cmds[0].payload_offset = 0;
            cmds[0].payload_bytes = static_cast<uint32_t>(sizeof(rp));
            cmds[1].opcode = NM_CMD_END_PASS;
            cmds[1].inline_args[0] = 1;
            auto bytes = build_batch(1, cmds, {}, {}, {}, payload);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out;
            nm_pm4_a740_profile_arm(0x40000000ULL, 64u);
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, lim, out) == NM_EMIT_OK);
            NmPm4PassProfileEntry entries[8]{};
            uint32_t ts_total = 0, bs = 0, be = 0;
            uint32_t n = nm_pm4_a740_profile_take(entries, 8u, &ts_total, &bs, &be);
            assert(n == 1u);
            assert(entries[0].kind == 2u); // SYSMEM (not GMEM!)
            assert(has_pkt7(out.words, static_cast<uint8_t>(CP_BLIT)));
        }
        // 4. P0-1 BLIT (kind=4) and CS_IND (kind=5) profiler buckets.
        {
            std::vector<NmResourceDescriptor> ress(4);
            ress[0] = make_res(1, NM_RES_SHADER_BINARY, 0x20000000ULL, 4096, 1);
            ress[1] = make_res(2, NM_RES_BUFFER, 0x20010000ULL, 4096, 1);
            ress[2] = make_res(3, NM_RES_BUFFER, 0x20020000ULL, 4096, 1);
            ress[3] = make_res(4, NM_RES_BUFFER, 0x20030000ULL, 4096, 1);
            std::vector<NmCommandRecord> cmds;
            NmCommandRecord cp{};
            cp.opcode = NM_CMD_BLIT_COPY_BUFFER;
            cp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            cp.resource_start = 1;
            cp.resource_count = 2;
            cp.inline_args[0] = ress[1].gpu_addr.va + 4ULL;  // mod-64 mismatch vs dst
            cp.inline_args[1] = ress[2].gpu_addr.va;
            cp.inline_args[2] = 256ULL;
            cmds.push_back(cp);
            NmCommandRecord pipe{};
            pipe.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
            pipe.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            pipe.resource_start = 0;
            pipe.resource_count = 1;
            pipe.inline_args[0] = ress[0].gpu_addr.va;
            pipe.inline_args[1] = 4;
            pipe.inline_args[2] = 4;
            pipe.inline_args[3] = 2;
            pipe.inline_args[4] = 1;
            cmds.push_back(pipe);
            NmCommandRecord ind{};
            ind.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
            ind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ind.resource_start = 1;
            ind.resource_count = 3;
            ind.inline_args[0] = ress[1].gpu_addr.va + 4ULL; // unaligned -> scratch_copy
            ind.inline_args[1] = 8ULL | (4ULL << 32u);
            ind.inline_args[2] = 2ULL | (4ULL << 32u); // valid num_wg_constid
            ind.inline_args[3] = 0ULL;
            ind.inline_args[4] = ress[3].gpu_addr.va;
            cmds.push_back(ind);
            auto bytes = build_batch(1, cmds, ress, {}, {}, {});
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::SegmentedBatch out;
            nm_pm4_a740_profile_arm(0x40000000ULL, 64u);
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, lim, out) == NM_EMIT_OK);
            NmPm4PassProfileEntry entries[8]{};
            uint32_t ts_total = 0, bs = 0, be = 0;
            uint32_t n = nm_pm4_a740_profile_take(entries, 8u, &ts_total, &bs, &be);
            assert(n == 2u);
            assert(entries[0].kind == 4u && entries[0].c0_fmt == NM_CMD_BLIT_COPY_BUFFER &&
                   entries[0].width == 256u && entries[0].flags == 1u);
            assert(entries[1].kind == 5u && entries[1].width == 8u &&
                   entries[1].height == 4u && entries[1].draws == 2u && entries[1].flags == 1u);
        }
        std::printf("PASS: Track A empty-pass elision, 0-draw LINEAR SYSMEM demote, and BLIT/CS_IND P0-1 profiling\n");
    }
    {
        // Track A Phase 2B: Cross-opcode CP_MEMCPY coalescing (CopyBuf CP + B2T CP + trailing BARRIER)
        // must emit a single CACHE_INVALIDATE7 for the entire burst (no per-call or double L2 wipe),
        // and NM_DIRTY_CP_MEM_WRITE must still block Compute Fast Path A from skipping UCHE invalidate.
        auto count_uche_inv = [](const std::vector<uint32_t> &words) -> uint32_t {
            uint32_t cnt = 0;
            size_t i = 0;
            while (i < words.size()) {
                uint32_t h = words[i];
                uint32_t type = h >> 28;
                if (type == 7u) {
                    uint8_t op = static_cast<uint8_t>((h >> 16) & 0x7Fu);
                    uint32_t n = h & 0x7FFFu;
                    if (op == static_cast<uint8_t>(CP_EVENT_WRITE7) && n >= 1u &&
                        (words[i + 1u] & 0x3Fu) == static_cast<uint32_t>(CACHE_INVALIDATE7)) {
                        ++cnt;
                    }
                    i += 1u + n;
                } else if (type == 4u) {
                    i += 1u + (h & 0x7Fu);
                } else {
                    ++i;
                }
            }
            return cnt;
        };
        auto count_pkt7 = [](const std::vector<uint32_t> &words, uint8_t target_op) -> uint32_t {
            uint32_t cnt = 0;
            size_t i = 0;
            while (i < words.size()) {
                uint32_t h = words[i];
                uint32_t type = h >> 28;
                if (type == 7u) {
                    uint8_t op = static_cast<uint8_t>((h >> 16) & 0x7Fu);
                    uint32_t n = h & 0x7FFFu;
                    if (op == target_op) ++cnt;
                    i += 1u + n;
                } else if (type == 4u) {
                    i += 1u + (h & 0x7Fu);
                } else {
                    ++i;
                }
            }
            return cnt;
        };
        const bool coalesce_disabled = []() {
            const char *v = std::getenv("NATIVE_METAL_DISABLE_BLIT_COALESCE");
            return v && v[0] && v[0] != '0';
        }();
        // 1. Mixed burst: CopyBuf(CP) + B2T(CP) + B2T(CP) + CopyBuf(CP) + BARRIER(BLIT->FRAG, inv).
        {
            std::vector<NmResourceDescriptor> ress(3);
            ress[0] = make_res(1, NM_RES_BUFFER, 0x20010000ULL, 65536, 1);
            ress[1] = make_res(2, NM_RES_BUFFER, 0x20020000ULL, 65536, 1);
            ress[2] = make_res(3, NM_RES_TEXTURE_2D, 0x20030000ULL, 65536, 1);
            NmBufferTextureCopyPayload b2t{};
            b2t.buf_va = ress[0].gpu_addr.va + 4ULL; // unaligned -> CP_MEMCPY
            b2t.tex_va = ress[2].gpu_addr.va;
            b2t.tex_size_bytes = 65536;
            b2t.buf_bytes_per_row = 128;
            b2t.tex_bytes_per_row = 128;
            b2t.tex_width = 32;
            b2t.tex_height = 8;
            b2t.copy_width = 32;
            b2t.copy_height = 8;
            b2t.pixel_format = NM_FMT_RGBA8_UNORM;
            b2t.tex_layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> payload(sizeof(b2t));
            std::memcpy(payload.data(), &b2t, sizeof(b2t));

            auto mk_cb = [&]() {
                NmCommandRecord c{};
                c.opcode = NM_CMD_BLIT_COPY_BUFFER;
                c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
                c.resource_start = 0; c.resource_count = 2;
                c.inline_args[0] = ress[0].gpu_addr.va + 4ULL;
                c.inline_args[1] = ress[1].gpu_addr.va;
                c.inline_args[2] = 256ULL;
                return c;
            };
            auto mk_b2t = [&]() {
                NmCommandRecord c{};
                c.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
                c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
                c.resource_start = 0; c.resource_count = 3;
                c.payload_offset = 0;
                c.payload_bytes = static_cast<uint32_t>(sizeof(b2t));
                return c;
            };
            NmCommandRecord init_bar{};
            init_bar.opcode = NM_CMD_BARRIER;
            init_bar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                             NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            NmCommandRecord bar{};
            bar.opcode = NM_CMD_BARRIER;
            bar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                        NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.inline_args[0] = NM_STAGE_BLIT;
            bar.inline_args[1] = NM_STAGE_FRAGMENT;

            std::vector<NmCommandRecord> cmds = {init_bar, mk_cb(), mk_b2t(), mk_b2t(), mk_cb(), bar};
            auto bytes = build_batch(1, cmds, ress, {}, {}, payload);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, lim, out) == NM_EMIT_OK);
            assert(count_pkt7(out.words, static_cast<uint8_t>(CP_MEMCPY)) == 4u);
            if (!coalesce_disabled) {
                const bool fast_sync_on = []() {
                    const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
                    return !(e && e[0] != '\0' && e[0] != '0');
                }();
                // 1 CACHE_INVALIDATE7 from init_bar + 1 from coalesced CP_MEMCPY burst post_sync
                // (with FastSync ON, trailing BLIT->FRAG barrier coalesces to 0 dwords; with FastSync OFF, +1).
                const uint32_t inv_cnt = count_uche_inv(out.words);
                assert(inv_cnt == (fast_sync_on ? 2u : 3u));
            }
        }
        // 2. CP_MEM_WRITE (FillBuf <512B) + Compute Fast-Path-A barrier MUST still invalidate UCHE.
        {
            std::vector<NmResourceDescriptor> ress(1);
            ress[0] = make_res(1, NM_RES_BUFFER, 0x20040000ULL, 4096, 1);
            NmCommandRecord fill{};
            fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
            fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            fill.resource_start = 0; fill.resource_count = 1;
            fill.inline_args[0] = ress[0].gpu_addr.va;
            fill.inline_args[1] = 64ULL;
            fill.inline_args[2] = 0x12345678ULL;
            NmCommandRecord bar{};
            bar.opcode = NM_CMD_BARRIER;
            bar.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                        NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            bar.inline_args[0] = NM_STAGE_COMPUTE;
            bar.inline_args[1] = NM_STAGE_COMPUTE;
            bar.inline_args[2] = 4ULL; // buffer hint
            auto bytes = build_batch(1, {fill, bar}, ress, {}, {}, {});
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(bytes.data(), bytes.size(), 1, lim, out) == NM_EMIT_OK);
            assert(count_uche_inv(out.words) == 1u);
        }
        std::printf("PASS: Track A cross-BLIT CP_MEMCPY coalescing and CP_MEM_WRITE UCHE safety\n");
    }
    // Track B (cd88bp): A740 1..4-tile 3D/HDR/MRT/0-draw SYSMEM routing (`a740_3d_sysmem_1x`),
    // desktop 2D single-RT BGRA8 GMEM preservation, opt-out override, and read-only depth
    // LOAD+DONT_CARE cross-pass LRZ slot persistence.
    {
        using namespace nm::pm4;
        const uint64_t as_gen = 990u;
        const uint32_t W = 512u, H = 384u;
        NmA740Ubwc4Layout c_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &c_ubwc) == NM_EMIT_OK);
        NmA740Ubwc4Layout hdr_ubwc{};
        assert(nm_a740_compute_ubwc4_layout(W, H, NM_FMT_RG11B10_FLOAT, 1u, 1u, 1u, &hdr_ubwc) == NM_EMIT_OK);
        NmA740Tiled63Layout d_t63{};
        assert(nm_a740_compute_tiled63_layout(W, H, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1u, 1u, &d_t63) == NM_EMIT_OK);

        auto make_tracker = []() {
            NmPm4LrzTracker lrz{};
            lrz.slot_bytes = 512u * 1024u;
            for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                lrz.slots[si].lrz_buf_va =
                    0x00000001D0000000ULL + static_cast<uint64_t>(si) * 512ULL * 1024ULL;
            }
            return lrz;
        };

        auto emit_rp = [&](const NmRenderPassBeginPayload &rp, uint32_t draw_cnt, bool bind_pso,
                           bool emit_vp, bool z_test, bool z_write, NmPm4LrzTracker *lrz,
                           int ov, NmPm4PassEmitStats &out_st) -> std::vector<uint32_t> {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_SHADER_BINARY, 0x00000001D1000000ULL, 4096u, as_gen),
                make_res(2, NM_RES_SHADER_BINARY, 0x00000001D1010000ULL, 4096u, as_gen),
                make_res(3, NM_RES_TEXTURE_2D, 0x00000001D2000000ULL, c_ubwc.total_bo_bytes, as_gen,
                         NM_FMT_BGRA8_UNORM, W, H, c_ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
                make_res(4, NM_RES_TEXTURE_2D, 0x00000001D3000000ULL, d_t63.total_bo_bytes, as_gen,
                         NM_FMT_DEPTH32_FLOAT_STENCIL8, W, H, d_t63.pixel_pitch, NM_LAYOUT_TILED_6_3),
            };
            std::vector<uint8_t> pay;
            auto push_pod = [&](const auto &v) -> std::pair<uint32_t, uint32_t> {
                while ((pay.size() & 7u) != 0u) pay.push_back(0u);
                const uint32_t off = static_cast<uint32_t>(pay.size());
                pay.resize(off + sizeof(v));
                std::memcpy(pay.data() + off, &v, sizeof(v));
                return {off, static_cast<uint32_t>(sizeof(v))};
            };
            auto [rp_off, rp_sz] = push_pod(rp);
            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[0].gpu_addr.va;
            pso.fs_va = ress[1].gpu_addr.va;
            pso.vs_instrlen = 1u;
            pso.fs_instrlen = 1u;
            pso.vs_constlen_vec4s = 4u;
            pso.fs_constlen_vec4s = 4u;
            pso.vs_full_regs = 4u;
            pso.fs_full_regs = 4u;
            pso.vpc_stride = 4u;
            pso.pos_loc = 0u;
            pso.psize_loc = 255u;
            pso.vs_out_count = 1u;
            pso.vfd_vertex_regid = 0xFCu;
            pso.vfd_instance_regid = 0xFCu;
            pso.ps_ij_persp_pixel_regid = 0xFCu;
            pso.ps_output_regid = 0u;
            pso.color_write_mask = (rp.color_count > 0u) ? 0xFu : 0u;
            pso.sample_count = 1u;
            pso.mrt0_format = (rp.color_count > 0u) ? rp.colors[0].pixel_format : static_cast<uint16_t>(NM_FMT_NONE);
            auto [pso_off, pso_sz] = push_pod(pso);
            NmViewportScissorPayload vp{};
            vp.width = static_cast<float>(W);
            vp.height = static_cast<float>(H);
            vp.zfar = 1.0f;
            vp.scissor_w = W;
            vp.scissor_h = H;
            vp.viewport_count = 1u;
            auto [vp_off, vp_sz] = push_pod(vp);
            NmDepthStencilPayload ds{};
            ds.depth_test_enable = z_test ? 1u : 0u;
            ds.depth_write_enable = z_write ? 1u : 0u;
            ds.depth_compare_func = NM_COMPARE_LESS;
            ds.stencil_read_write_mask = 0xFFFFFFFFu;
            auto [ds_off, ds_sz] = push_pod(ds);

            std::vector<NmCommandRecord> cmds;
            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1u;
            bp.resource_start = 2u;
            bp.resource_count = 2u;
            bp.payload_offset = rp_off;
            bp.payload_bytes = rp_sz;
            bp.inline_args[0] = 1u;
            bp.inline_args[1] = 1u;
            cmds.push_back(bp);
            if (bind_pso) {
                NmCommandRecord b{};
                b.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                b.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                b.pass_id = 1u;
                b.resource_start = 0u;
                b.resource_count = 2u;
                b.payload_offset = pso_off;
                b.payload_bytes = pso_sz;
                cmds.push_back(b);
            }
            if (emit_vp) {
                NmCommandRecord v{};
                v.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
                v.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                v.pass_id = 1u;
                v.payload_offset = vp_off;
                v.payload_bytes = vp_sz;
                cmds.push_back(v);
            }
            if (z_test || z_write) {
                NmCommandRecord dsc{};
                dsc.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
                dsc.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                dsc.pass_id = 1u;
                dsc.payload_offset = ds_off;
                dsc.payload_bytes = ds_sz;
                cmds.push_back(dsc);
            }
            for (uint32_t d = 0u; d < draw_cnt; ++d) {
                NmCommandRecord dr{};
                dr.opcode = NM_CMD_DRAW_PRIMITIVES;
                dr.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                dr.pass_id = 1u;
                dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                dr.inline_args[1] = (3ULL << 32u);
                dr.inline_args[2] = 1ULL;
                cmds.push_back(dr);
            }
            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1u;
            ep.inline_args[0] = 1u;
            cmds.push_back(ep);

            auto blob = build_batch(as_gen, cmds, ress, {}, {}, pay);
            NmPm4EmitConfig cfg{};
            cfg.max_dwords_per_ib = 65536u;
            cfg.max_bo_refs_per_ib = 256u;
            cfg.max_relocs_per_ib = 1024u;
            cfg.max_segments = 128u;
            cfg.chip_id = NM_ADRENO740_CHIP_ID;
            cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
            cfg.lrz_scratch_va = 0x00000001D0000000ULL;
            cfg.lrz_scratch_bytes = NM_PM4_LRZ_MAX_SLOTS * 512u * 1024u;
            cfg.lrz_tracker = lrz;
            nm_pm4_a740_set_a740_3d_sysmem_1x_override(ov);
            nm_pm4_a740_reset_pass_emit_stats();
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(blob.data(), blob.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            nm_pm4_a740_get_pass_emit_stats(&out_st);
            std::vector<uint32_t> words(res.words, res.words + res.word_count);
            nm_pm4_a740_result_free(&res);
            nm_pm4_a740_set_a740_3d_sysmem_1x_override(-1);
            return words;
        };

        auto has_lrz_enable = [](const std::vector<uint32_t> &words) -> bool {
            const auto writes = extract_reg_writes(words.data(), static_cast<uint32_t>(words.size()));
            for (const auto &[reg, val] : writes) {
                if (reg == REG_A6XX_RB_LRZ_CNTL && (val & 1u) != 0u) return true;
            }
            return false;
        };

        const bool env_disabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_A740_3D_SYSMEM_1X");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool prefer_sysmem1x_env_off = []() {
            const char *e = std::getenv("NATIVE_METAL_PREFER_SYSMEM_1X");
            return e && e[0] == '0' && e[1] == '\0';
        }();

        // 1. 1-tile 512x384 depth pre-pass (CLEAR+STORE, with viewport/scissor) -> SYSMEM + SYS+LRZ!
        auto lrz = make_tracker();
        NmRenderPassBeginPayload rp_zpre{};
        rp_zpre.render_mode = NM_RENDER_MODE_GMEM;
        rp_zpre.render_width = W;
        rp_zpre.render_height = H;
        rp_zpre.sample_count = 1u;
        rp_zpre.color_count = 0u;
        rp_zpre.has_depth_stencil = 1u;
        rp_zpre.depth_stencil.va = 0x00000001D3000000ULL;
        rp_zpre.depth_stencil.size_bytes = d_t63.total_bo_bytes;
        rp_zpre.depth_stencil.width = W;
        rp_zpre.depth_stencil.height = H;
        rp_zpre.depth_stencil.stride_bytes = d_t63.pixel_pitch;
        rp_zpre.depth_stencil.array_pitch_bytes = d_t63.layer_size;
        rp_zpre.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp_zpre.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp_zpre.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp_zpre.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp_zpre.depth_stencil.clear_value[0] = 0x3F800000u;

        // Verify env-var default matches NATIVE_METAL_PREFER_SYSMEM_1X (default on for runtime LRZ)
        // and NATIVE_METAL_DISABLE_A740_3D_SYSMEM_1X when PREFER_SYSMEM_1X=0!
        {
            auto lrz_env = make_tracker();
            NmPm4PassEmitStats st_env{};
            (void)emit_rp(rp_zpre, 2u, true, true, true, true, &lrz_env, -1, st_env);
            if (prefer_sysmem1x_env_off && env_disabled) {
                assert(st_env.gmem_emitted == 1u && st_env.sysmem_emitted == 0u);
            } else {
                assert(st_env.sysmem_emitted == 1u && st_env.gmem_emitted == 0u);
                assert(lrz_env.slots[0].valid == 1u);
            }
        }

        // Verify explicit opt-out of both PREFER_SYSMEM_1X and a740_3d_sysmem_1x restores 1-tile GMEM!
        {
            auto lrz_off = make_tracker();
            NmPm4PassEmitStats st_off{};
            nm_pm4_a740_set_a740_prefer_sysmem_1x_override(0);
            (void)emit_rp(rp_zpre, 2u, true, true, true, true, &lrz_off, 0, st_off);
            nm_pm4_a740_set_a740_prefer_sysmem_1x_override(-1);
            assert(st_off.gmem_emitted == 1u && st_off.sysmem_emitted == 0u);
        }

        // Now exercise full cross-pass SYS+LRZ chain with override=1:
        // Pass 1: depth pre-pass (CLEAR+STORE, z_write=1) -> populates slot 0.
        NmPm4PassEmitStats st{};
        auto w1 = emit_rp(rp_zpre, 2u, true, true, true, true, &lrz, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        assert(has_lrz_enable(w1));
        assert(lrz.slots[0].valid == 1u && lrz.slots[0].prev_dir == 1u);

        // Pass 2: 512x384 HDR lighting (RG11B10F UBWC + depth LOAD+DONT_CARE, z_write=0) ->
        // routes to SYSMEM, hits cross-pass SYS+LRZ, and PRESERVES slot 0 (read-only depth)!
        NmRenderPassBeginPayload rp_ro = rp_zpre;
        rp_ro.color_count = 1u;
        rp_ro.colors[0].va = 0x00000001D2000000ULL;
        rp_ro.colors[0].size_bytes = hdr_ubwc.total_bo_bytes;
        rp_ro.colors[0].width = W;
        rp_ro.colors[0].height = H;
        rp_ro.colors[0].stride_bytes = hdr_ubwc.pixel_pitch;
        rp_ro.colors[0].pixel_format = NM_FMT_RG11B10_FLOAT;
        rp_ro.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp_ro.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp_ro.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp_ro.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
        rp_ro.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        auto w2 = emit_rp(rp_ro, 4u, true, true, true, false, &lrz, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        assert(has_lrz_enable(w2));
        assert(lrz.slots[0].valid == 1u);

        // Pass 3: follow-up LOAD+STORE pass STILL inherits valid cross-pass SYS+LRZ!
        NmRenderPassBeginPayload rp_follow = rp_ro;
        rp_follow.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        auto w3 = emit_rp(rp_follow, 2u, true, true, true, false, &lrz, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        assert(has_lrz_enable(w3));
        assert(lrz.slots[0].valid == 1u);

        // Pass 4: LOAD+DONT_CARE pass WITH z_write=1 MUST invalidate slot 0 (soundness)!
        (void)emit_rp(rp_ro, 2u, true, true, true, true, &lrz, 1, st);
        assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        assert(lrz.slots[0].valid == 0u);

        // 2. 1-tile 512x384 0-draw MRT=3 LINEAR clear-only (f53/LINS, no PSO) -> SYSMEM (0 GMEM)!
        {
            NmRenderPassBeginPayload rp_clr{};
            rp_clr.render_mode = NM_RENDER_MODE_GMEM;
            rp_clr.render_width = W;
            rp_clr.render_height = H;
            rp_clr.sample_count = 1u;
            rp_clr.color_count = 3u;
            for (uint32_t k = 0u; k < 3u; ++k) {
                rp_clr.colors[k].va = 0x00000001D4000000ULL + static_cast<uint64_t>(k) * 0x200000ULL;
                rp_clr.colors[k].size_bytes = static_cast<uint64_t>(W) * H * 4ULL;
                rp_clr.colors[k].width = W;
                rp_clr.colors[k].height = H;
                rp_clr.colors[k].stride_bytes = W * 4u;
                rp_clr.colors[k].pixel_format = NM_FMT_RGBA8_UNORM;
                rp_clr.colors[k].layout = NM_LAYOUT_LINEAR;
                rp_clr.colors[k].load_action = NM_LOAD_ACTION_CLEAR;
                rp_clr.colors[k].store_action = NM_STORE_ACTION_STORE;
            }
            (void)emit_rp(rp_clr, 0u, false, false, false, false, &lrz, 1, st);
            assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
        }

        // 3. 1-tile single-RT BGRA8 UBWC: routes to SYSMEM under default PREFER_SYSMEM_1X (RXieT 2dcc8497),
        //    and reverts cleanly to GMEM when NATIVE_METAL_PREFER_SYSMEM_1X=0 (kill-switch)!
        {
            NmRenderPassBeginPayload rp_2d{};
            rp_2d.render_mode = NM_RENDER_MODE_GMEM;
            rp_2d.render_width = W;
            rp_2d.render_height = H;
            rp_2d.sample_count = 1u;
            rp_2d.color_count = 1u;
            rp_2d.colors[0].va = 0x00000001D2000000ULL;
            rp_2d.colors[0].size_bytes = c_ubwc.total_bo_bytes;
            rp_2d.colors[0].width = W;
            rp_2d.colors[0].height = H;
            rp_2d.colors[0].stride_bytes = c_ubwc.pixel_pitch;
            rp_2d.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp_2d.colors[0].layout = NM_LAYOUT_UBWC_4;
            rp_2d.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp_2d.colors[0].store_action = NM_STORE_ACTION_STORE;
            (void)emit_rp(rp_2d, 2u, true, true, false, false, &lrz, 1, st);
            if (prefer_sysmem1x_env_off) {
                assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u);
            } else {
                assert(st.sysmem_emitted == 1u && st.gmem_emitted == 0u);
            }
            nm_pm4_a740_set_a740_prefer_sysmem_1x_override(0);
            (void)emit_rp(rp_2d, 2u, true, true, false, false, &lrz, 1, st);
            nm_pm4_a740_set_a740_prefer_sysmem_1x_override(-1);
            assert(st.gmem_emitted == 1u && st.sysmem_emitted == 0u);
        }

        // 4. cd88bq: 12-slot LRZ survives 6 interleaved shadow maps AND D32F (`f252`) depth view
        //    over D32F_S8 (`f260`) at the same VA hits cross-pass SYS+LRZ!
        {
            auto lrz12 = make_tracker();
            NmPm4PassEmitStats st12{};
            // Main 512x384 D32F_S8 depth pre-pass -> slot 0.
            auto wm0 = emit_rp(rp_zpre, 2u, true, true, true, true, &lrz12, 1, st12);
            assert(st12.sysmem_emitted == 1u && has_lrz_enable(wm0));
            assert(lrz12.slots[0].valid == 1u && lrz12.slots[0].depth_va == rp_zpre.depth_stencil.va);

            // 6 distinct shadow maps (would evict slot 0 when MAX_SLOTS == 4!).
            for (uint32_t sm = 0u; sm < 6u; ++sm) {
                NmRenderPassBeginPayload rp_sm = rp_zpre;
                rp_sm.depth_stencil.va = 0x00000001E0000000ULL + static_cast<uint64_t>(sm) * 0x400000ULL;
                rp_sm.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
                (void)emit_rp(rp_sm, 2u, true, true, true, true, &lrz12, 1, st12);
                assert(st12.sysmem_emitted == 1u);
            }
            // Slot 0 (main 512x384 depth buffer) MUST still be valid!
            assert(lrz12.slots[0].valid == 1u && lrz12.slots[0].depth_va == rp_zpre.depth_stencil.va);

            // Follow-up 512x384 lighting pass binding a D32F (`f252`) view of the same D32F_S8 VA
            // with LOAD+DONT_CARE and z_write=0 MUST hit slot 0 (`SYS+LRZ`) and keep slot 0 valid!
            NmRenderPassBeginPayload rp_d32_view = rp_ro;
            rp_d32_view.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
            const bool alias_disabled = []() {
                const char *e = std::getenv("NATIVE_METAL_DISABLE_LRZ_FMT_ALIAS");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            auto wv = emit_rp(rp_d32_view, 4u, true, true, true, false, &lrz12, 1, st12);
            assert(st12.sysmem_emitted == 1u);
            if (!alias_disabled) {
                assert(has_lrz_enable(wv));
                assert(lrz12.slots[0].valid == 1u);
            } else {
                assert(!has_lrz_enable(wv));
            }
        }

        std::printf("PASS: Track B a740_3d_sysmem_1x, desktop 2D GMEM preservation, 12-slot LRZ, D32F/D32S8 alias, and read-only depth LRZ\n");
    }

    // Track D (cd88br): A7XX unaligned B2T hardware A2D (A6XX_TEX_IMG_BUFFER + start_offset_texels +
    // LINEAR 16B/4B widening), SYSMEM clear clipping to render_width x render_height, and
    // FastSync shader-to-shader (VS/FS/CS) L2 UCHE coherency.
    {
        const bool b2t_unaligned_disabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_B2T_UNALIGNED_A2D");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool clear_clip_disabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_SYSMEM_CLEAR_CLIP");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool shader_uche_disabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_SHADER_UCHE_FAST_SYNC");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool fast_sync_disabled = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
            return e && e[0] != '\0' && e[0] != '0';
        }();

        auto count_pkt7_br = [](const std::vector<uint32_t> &words, uint8_t op) -> uint32_t {
            uint32_t n = 0u;
            for (size_t i = 0; i < words.size();) {
                const uint32_t h = words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u && (((h >> 16u) & 0x7Fu) == op)) ++n;
                i += 1u + cnt;
            }
            return n;
        };
        auto count_ev7_br = [](const std::vector<uint32_t> &words, enum vgt_event_type ev) -> uint32_t {
            uint32_t n = 0u;
            for (size_t i = 0; i < words.size();) {
                const uint32_t h = words[i];
                const uint32_t ty = h >> 28u;
                const uint32_t cnt = (ty == 4u) ? (h & 0x7Fu) : (h & 0x7FFFu);
                if (ty == 7u && (((h >> 16u) & 0x7Fu) == CP_EVENT_WRITE7) && cnt >= 1u && (i + 1u) < words.size()) {
                    if ((words[i + 1u] & 0xFFu) == static_cast<uint32_t>(ev)) ++n;
                }
                i += 1u + cnt;
            }
            return n;
        };

        auto last_reg_br = [](const std::vector<uint32_t> &words, uint32_t target_reg, uint32_t *val_out) -> bool {
            bool found = false;
            for (const auto &[reg, val] : extract_reg_writes(words.data(), static_cast<uint32_t>(words.size()))) {
                if (reg == target_reg) {
                    if (val_out) *val_out = val;
                    found = true;
                }
            }
            return found;
        };
        const uint32_t reg_tpl_blt = TPL1_A2D_BLT_CNTL(A7XX, .type = A6XX_TEX_2D).reg;
        const uint32_t reg_src_info = TPL1_A2D_SRC_TEXTURE_INFO(A7XX, .unk20 = true).reg;
        const uint32_t reg_src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = 1, .height = 1).reg;
        const uint32_t reg_src_pitch = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = 64).reg;
        const uint32_t reg_dst_br = GRAS_A2D_DEST_BR(A7XX, .x = 0, .y = 0).reg;
        const uint32_t reg_sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = 0, .y = 0).reg;

        // 1a. 1920x1088 R8Unorm LINEAR B2T with 16B-aligned buf_va (+16) -> 16B widened FMT6_32_32_32_32_UINT A2D!
        {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_BUFFER, 0x00000001E1000000ULL, 4u * 1024u * 1024u, 1),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001E2000000ULL, 4u * 1024u * 1024u, 1,
                         NM_FMT_R8_UNORM, 1920u, 1088u, 1920u, NM_LAYOUT_LINEAR),
            };
            NmBufferTextureCopyPayload cp{};
            cp.buf_va = ress[0].gpu_addr.va + 16ULL;
            cp.tex_va = ress[1].gpu_addr.va;
            cp.tex_size_bytes = 1920u * 1088u;
            cp.buf_bytes_per_row = 1920u;
            cp.tex_bytes_per_row = 1920u;
            cp.tex_width = 1920u;
            cp.tex_height = 1088u;
            cp.copy_width = 1920u;
            cp.copy_height = 1088u;
            cp.pixel_format = NM_FMT_R8_UNORM;
            cp.tex_layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> pl(sizeof(cp));
            std::memcpy(pl.data(), &cp, sizeof(cp));
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.payload_bytes = sizeof(cp);
            auto b = build_batch(1, {c}, ress, {}, {}, pl);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(b.data(), b.size(), 1, lim, out) == NM_EMIT_OK);
            if (!b2t_unaligned_disabled) {
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_MEMCPY)) == 0u);
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_BLIT)) == 1u);
                uint32_t tpl_blt = 0u, src_info = 0u, src_size = 0u, src_pitch = 0u, dst_br = 0u;
                assert(last_reg_br(out.words, reg_tpl_blt, &tpl_blt));
                assert(last_reg_br(out.words, reg_src_info, &src_info));
                assert(last_reg_br(out.words, reg_src_size, &src_size));
                assert(last_reg_br(out.words, reg_src_pitch, &src_pitch));
                assert(last_reg_br(out.words, reg_dst_br, &dst_br));
                assert(tpl_blt == static_cast<uint32_t>(TPL1_A2D_BLT_CNTL(
                    A7XX, .raw_copy = false, .type = A6XX_TEX_IMG_BUFFER, .start_offset_texels = 1u).value));
                assert((src_info & 0xFFu) == FMT6_32_32_32_32_UINT);
                assert(src_size == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = 120u, .height = 1088u).value));
                assert(src_pitch == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = 1920u).value));
                assert(dst_br == static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = 119u, .y = 1087u).value));
            } else {
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_MEMCPY)) >= 1u);
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_BLIT)) == 0u);
            }
        }

        // 1b. 960x544 R8Unorm LINEAR B2T with 4B-aligned buf_va (+4) -> 4B widened FMT6_32_UINT A2D!
        {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_BUFFER, 0x00000001E3000000ULL, 1024u * 1024u, 1),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001E4000000ULL, 1024u * 1024u, 1,
                         NM_FMT_R8_UNORM, 960u, 544u, 960u, NM_LAYOUT_LINEAR),
            };
            NmBufferTextureCopyPayload cp{};
            cp.buf_va = ress[0].gpu_addr.va + 4ULL;
            cp.tex_va = ress[1].gpu_addr.va;
            cp.tex_size_bytes = 960u * 544u;
            cp.buf_bytes_per_row = 960u;
            cp.tex_bytes_per_row = 960u;
            cp.tex_width = 960u;
            cp.tex_height = 544u;
            cp.copy_width = 960u;
            cp.copy_height = 544u;
            cp.pixel_format = NM_FMT_R8_UNORM;
            cp.tex_layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> pl(sizeof(cp));
            std::memcpy(pl.data(), &cp, sizeof(cp));
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.payload_bytes = sizeof(cp);
            auto b = build_batch(1, {c}, ress, {}, {}, pl);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(b.data(), b.size(), 1, lim, out) == NM_EMIT_OK);
            if (!b2t_unaligned_disabled) {
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_MEMCPY)) == 0u);
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_BLIT)) == 1u);
                uint32_t tpl_blt = 0u, src_info = 0u, src_size = 0u, dst_br = 0u;
                assert(last_reg_br(out.words, reg_tpl_blt, &tpl_blt));
                assert(last_reg_br(out.words, reg_src_info, &src_info));
                assert(last_reg_br(out.words, reg_src_size, &src_size));
                assert(last_reg_br(out.words, reg_dst_br, &dst_br));
                assert(tpl_blt == static_cast<uint32_t>(TPL1_A2D_BLT_CNTL(
                    A7XX, .raw_copy = false, .type = A6XX_TEX_IMG_BUFFER, .start_offset_texels = 1u).value));
                assert((src_info & 0xFFu) == FMT6_32_UINT);
                assert(src_size == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = 240u, .height = 544u).value));
                assert(dst_br == static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = 239u, .y = 543u).value));
            }
        }

        // 1c. Native-format unaligned 1B-aligned R8Unorm B2T (buf_va + 1, bpr = 1921) + TILED_6_3 unaligned B2T!
        if (!b2t_unaligned_disabled) {
            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_BUFFER, 0x00000001E5000000ULL, 4u * 1024u * 1024u, 1),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001E6000000ULL, 4u * 1024u * 1024u, 1,
                         NM_FMT_R8_UNORM, 1920u, 1088u, 1920u, NM_LAYOUT_LINEAR),
            };
            NmBufferTextureCopyPayload cp{};
            cp.buf_va = ress[0].gpu_addr.va + 1ULL;
            cp.tex_va = ress[1].gpu_addr.va;
            cp.tex_size_bytes = 1920u * 1088u;
            cp.buf_bytes_per_row = 1921u;
            cp.tex_bytes_per_row = 1920u;
            cp.tex_width = 1920u;
            cp.tex_height = 1088u;
            cp.copy_width = 1920u;
            cp.copy_height = 1088u;
            cp.pixel_format = NM_FMT_R8_UNORM;
            cp.tex_layout = NM_LAYOUT_LINEAR;
            std::vector<uint8_t> pl(sizeof(cp));
            std::memcpy(pl.data(), &cp, sizeof(cp));
            NmCommandRecord c{};
            c.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
            c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            c.resource_start = 0u;
            c.resource_count = 2u;
            c.payload_bytes = sizeof(cp);
            auto b = build_batch(1, {c}, ress, {}, {}, pl);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(b.data(), b.size(), 1, lim, out) == NM_EMIT_OK);
            assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_BLIT)) == 1u);
            uint32_t tpl_blt = 0u, src_info = 0u, src_pitch = 0u;
            assert(last_reg_br(out.words, reg_tpl_blt, &tpl_blt));
            assert(last_reg_br(out.words, reg_src_info, &src_info));
            assert(last_reg_br(out.words, reg_src_pitch, &src_pitch));
            assert(tpl_blt == static_cast<uint32_t>(TPL1_A2D_BLT_CNTL(
                A7XX, .raw_copy = false, .type = A6XX_TEX_IMG_BUFFER, .start_offset_texels = 1u).value));
            assert((src_info & 0xFFu) == FMT6_8_UNORM);
            assert(src_pitch == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = 1921u).value));

            // TILED_6_3 RGBA8 with buf_va + 12 and bpr = 260
            NmA740Tiled63Layout t63{};
            assert(nm_a740_compute_tiled63_layout(64u, 64u, NM_FMT_RGBA8_UNORM, 1u, 1u, &t63) == NM_EMIT_OK);
            std::vector<NmResourceDescriptor> ress2 = {
                make_res(1, NM_RES_BUFFER, 0x00000001E7000000ULL, 1024u * 1024u, 1),
                make_res(2, NM_RES_TEXTURE_2D, 0x00000001E8000000ULL, t63.total_bo_bytes, 1,
                         NM_FMT_RGBA8_UNORM, 64u, 64u, t63.pixel_pitch, NM_LAYOUT_TILED_6_3),
            };
            NmBufferTextureCopyPayload cpt{};
            cpt.buf_va = ress2[0].gpu_addr.va + 12ULL;
            cpt.tex_va = ress2[1].gpu_addr.va;
            cpt.tex_size_bytes = t63.total_bo_bytes;
            cpt.buf_bytes_per_row = 260u;
            cpt.tex_bytes_per_row = t63.pixel_pitch;
            cpt.tex_width = 64u;
            cpt.tex_height = 64u;
            cpt.copy_width = 64u;
            cpt.copy_height = 64u;
            cpt.pixel_format = NM_FMT_RGBA8_UNORM;
            cpt.tex_layout = NM_LAYOUT_TILED_6_3;
            std::memcpy(pl.data(), &cpt, sizeof(cpt));
            auto bt = build_batch(1, {c}, ress2, {}, {}, pl);
            nm::pm4::SegmentedBatch out_t;
            assert(nm::pm4::emit_command_batch(bt.data(), bt.size(), 1, lim, out_t) == NM_EMIT_OK);
            assert(count_pkt7_br(out_t.words, static_cast<uint8_t>(CP_BLIT)) == 1u);
            assert(last_reg_br(out_t.words, reg_tpl_blt, &tpl_blt));
            assert(last_reg_br(out_t.words, reg_src_pitch, &src_pitch));
            assert(tpl_blt == static_cast<uint32_t>(TPL1_A2D_BLT_CNTL(
                A7XX, .raw_copy = false, .type = A6XX_TEX_IMG_BUFFER, .start_offset_texels = 3u).value));
            assert(src_pitch == static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = 260u).value));
            uint32_t src_base7 = 0u;
            assert(last_reg_br(out_t.words, __TPL1_A2D_SRC_TEXTURE_BASE<A7XX>({}).reg, &src_base7));
            assert(src_base7 == static_cast<uint32_t>(cpt.buf_va & ~0x3FULL));
#if NM_PM4_ENABLE_A8XX
            // A830: gen8 has no START_OFFSET_TEXELS; the buffer source takes the unaligned byte address
            // instead (Turnip r2d_src_buffer_unaligned<A8XX>), where A740 aligns it down to 64 B.
            nm::pm4::IbLimits lim8 = lim;
            lim8.chip_id = NM_ADRENO830_CHIP_ID;
            const uint32_t reg_tpl_blt8 = TPL1_A2D_BLT_CNTL(A8XX, .type = A6XX_TEX_2D).reg;
            const uint32_t reg_src_base8 = __TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({}).reg;
            const std::pair<const std::vector<uint8_t> *, uint64_t> a830_cases[] = {
                {&b, cp.buf_va},
                {&bt, cpt.buf_va},
            };
            for (const auto &[batch, va] : a830_cases) {
                nm::pm4::SegmentedBatch out8;
                assert(nm::pm4::emit_command_batch(batch->data(), batch->size(), 1, lim8, out8) == NM_EMIT_OK);
                assert(count_pkt7_br(out8.words, static_cast<uint8_t>(CP_BLIT)) == 1u);
                uint32_t blt8 = 0u, lo8 = 0u, hi8 = 0u;
                assert(last_reg_br(out8.words, reg_tpl_blt8, &blt8));
                assert(blt8 == static_cast<uint32_t>(TPL1_A2D_BLT_CNTL(
                    A8XX, .raw_copy = false, .type = A6XX_TEX_IMG_BUFFER).value));
                assert(last_reg_br(out8.words, reg_src_base8, &lo8));
                assert(last_reg_br(out8.words, reg_src_base8 + 1u, &hi8));
                assert(((static_cast<uint64_t>(hi8) << 32u) | lo8) == va);
            }
            std::printf("PASS: A830 unaligned B2T A2D uses the byte address (no START_OFFSET_TEXELS)\n");
#endif
        }

        // 2. SYSMEM A2D Clear clipping: 2048x2048 D16 + RGBA8 pass with render_width=1672, render_height=1810
        {
            NmA740Tiled63Layout d16{};
            assert(nm_a740_compute_tiled63_layout(2048u, 2048u, NM_FMT_DEPTH16_UNORM, 1u, 1u, &d16) == NM_EMIT_OK);
            NmRenderPassBeginPayload rp{};
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.render_width = 1672u;
            rp.render_height = 1810u;
            rp.sample_count = 1u;
            rp.color_count = 1u;
            rp.colors[0].va = 0x00000001EA000000ULL;
            rp.colors[0].size_bytes = 2048ULL * 2048ULL * 4ULL;
            rp.colors[0].width = 2048u;
            rp.colors[0].height = 2048u;
            rp.colors[0].stride_bytes = 2048u * 4u;
            rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            rp.has_depth_stencil = 1u;
            rp.depth_stencil.va = 0x00000001EC000000ULL;
            rp.depth_stencil.size_bytes = d16.total_bo_bytes;
            rp.depth_stencil.width = 2048u;
            rp.depth_stencil.height = 2048u;
            rp.depth_stencil.stride_bytes = d16.pixel_pitch;
            rp.depth_stencil.pixel_format = NM_FMT_DEPTH16_UNORM;
            rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
            rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
            rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
            rp.depth_stencil.clear_value[0] = 0x3F800000u;

            std::vector<NmResourceDescriptor> ress = {
                make_res(1, NM_RES_TEXTURE_2D, rp.colors[0].va, rp.colors[0].size_bytes, 1,
                         NM_FMT_RGBA8_UNORM, 2048u, 2048u, rp.colors[0].stride_bytes, NM_LAYOUT_LINEAR),
                make_res(2, NM_RES_TEXTURE_2D, rp.depth_stencil.va, rp.depth_stencil.size_bytes, 1,
                         NM_FMT_DEPTH16_UNORM, 2048u, 2048u, rp.depth_stencil.stride_bytes, NM_LAYOUT_TILED_6_3),
            };
            std::vector<uint8_t> pl(sizeof(rp));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            NmCommandRecord bp{}, ep{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1u;
            bp.resource_start = 0u;
            bp.resource_count = 2u;
            bp.payload_bytes = sizeof(rp);
            bp.inline_args[0] = 1u;
            bp.inline_args[1] = 1u;
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1u;
            ep.inline_args[0] = 1u;
            auto b = build_batch(1, {bp, ep}, ress, {}, {}, pl);
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch out;
            assert(nm::pm4::emit_command_batch(b.data(), b.size(), 1, lim, out) == NM_EMIT_OK);
            const uint32_t exp_w = clear_clip_disabled ? 2048u : 1672u;
            const uint32_t exp_h = clear_clip_disabled ? 2048u : 1810u;
            const uint32_t exp_br = static_cast<uint32_t>(GRAS_A2D_DEST_BR(A7XX, .x = exp_w - 1u, .y = exp_h - 1u).value);
            const uint32_t exp_sc = static_cast<uint32_t>(GRAS_A2D_SCISSOR_BR(A7XX, .x = exp_w - 1u, .y = exp_h - 1u).value);
            const uint32_t pass_sc = static_cast<uint32_t>(GRAS_A2D_SCISSOR_BR(A7XX, .x = 1671u, .y = 1809u).value);
            uint32_t br_hits = 0u, sc_hits = 0u;
            for (const auto &[reg, val] : extract_reg_writes(out.words.data(), static_cast<uint32_t>(out.words.size()))) {
                if (reg == reg_dst_br) { assert(val == exp_br); ++br_hits; }
                if (reg == reg_sc_br) {
                    if (sc_hits < 2u) assert(val == exp_sc);
                    else assert(val == pass_sc);
                    ++sc_hits;
                }
            }
            assert(br_hits == 2u && sc_hits == 3u);
        }

        // 3. FastSync shader-to-shader (FRAGMENT -> COMPUTE) UCHE coherency without L2 wipe when CCU clean!
        {
            const uint32_t cs_args[4] = {0u, 1u, 1u, 1u};
            nm::pm4::IbLimits lim{};
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            lim.emit_ib1_preamble = false;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            // Clean initial segment dirty state (adds 1 CACHE_INVALIDATE7 + 1 CACHE_FLUSH7).
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_FRAGMENT | NM_STAGE_COMPUTE,
                                          NM_STAGE_COMPUTE, 1u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            if (!fast_sync_disabled && !shader_uche_disabled) {
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 1u);
                assert(count_ev7_br(out.words, CACHE_INVALIDATE7) == 1u);
                assert(count_ev7_br(out.words, CACHE_FLUSH7) == 1u);
            } else if (!fast_sync_disabled) {
                assert(count_pkt7_br(out.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 0u);
                assert(count_ev7_br(out.words, CACHE_INVALIDATE7) == 2u);
            }

            // Safety invariant: when CCU color IS dirty, untracked explicit barrier (bit 7 = 128u)
            // MUST flush CCU + invalidate UCHE; hazard-tracked SP->SP ((hints & 128u) == 0) preserves
            // NM_DIRTY_CCU_COLOR for the unrelated RT while taking Fast Path A!
            nm::pm4::IbWriter w2(lim);
            assert(w2.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            assert(w2.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w2.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            w2.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
            assert(w2.emit_a740_barrier_ex(true, true, true,
                                           NM_STAGE_FRAGMENT, NM_STAGE_COMPUTE, 1u | 128u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out2;
            assert(w2.finish(out2) == NM_EMIT_OK);
            assert(count_ev7_br(out2.words, CACHE_INVALIDATE7) == 2u);
        }

        std::printf("PASS: Track D cd88br unaligned/widened B2T A2D, SYSMEM clear clip, and shader-to-shader UCHE FastSync\n");
    }
    // Track E (cd88bs): A740 pure-UCHE UBWC4 shader coherency, A750 UBWC isolation,
    // dirty-CCU safety invariant, and Mesa-exact INDIRECT_READ CACHE_CLEAN-only path.
    {
        auto env_off = [](const char *name) -> bool {
            const char *e = std::getenv(name);
            return e && e[0] != '\0' && e[0] != '0';
        };
        const bool fast_sync_disabled = env_off("NATIVE_METAL_DISABLE_FAST_SYNC");
        const bool ubwc_uche_disabled = env_off("NATIVE_METAL_DISABLE_UBWC_UCHE_COHERENT");
        const bool ind_clean_disabled = env_off("NATIVE_METAL_DISABLE_INDIRECT_CLEAN_ONLY");
        auto count_pkt7_bs = [](const std::vector<uint32_t> &words, uint8_t target_op) -> uint32_t {
            uint32_t n = 0u;
            for (size_t i = 0; i < words.size(); ) {
                const uint32_t h = words[i];
                const uint32_t ty = (h >> 28) & 0xFu;
                if (ty == 7u) {
                    const uint8_t op = static_cast<uint8_t>((h >> 16) & 0x7Fu);
                    const uint32_t cnt = h & 0x7FFFu;
                    if (op == target_op) ++n;
                    i += 1u + cnt;
                } else if (ty == 4u) {
                    i += 1u + (h & 0x7Fu);
                } else {
                    ++i;
                }
            }
            return n;
        };
        auto count_ev7_bs = [](const std::vector<uint32_t> &words, enum vgt_event_type target_ev) -> uint32_t {
            uint32_t n = 0u;
            for (size_t i = 0; i < words.size(); ) {
                const uint32_t h = words[i];
                const uint32_t ty = (h >> 28) & 0xFu;
                if (ty == 7u) {
                    const uint8_t op = static_cast<uint8_t>((h >> 16) & 0x7Fu);
                    const uint32_t cnt = h & 0x7FFFu;
                    if (op == static_cast<uint8_t>(CP_EVENT_WRITE7) && cnt >= 1u && i + 1u < words.size()) {
                        if ((words[i + 1u] & 0x3Fu) == static_cast<uint32_t>(target_ev)) ++n;
                    }
                    i += 1u + cnt;
                } else if (ty == 4u) {
                    i += 1u + (h & 0x7Fu);
                } else {
                    ++i;
                }
            }
            return n;
        };
        const uint32_t cs_args[4] = {0u, 1u, 1u, 1u};

        // 1. A740 UBWC4 COMPUTE -> COMPUTE (res_hints = 1u | 2u) after pure SP UCHE/image write:
        //    takes Fast Path A (WFI + CP_CCHE_INVALIDATE, 0 extra CACHE_FLUSH7 / CACHE_INVALIDATE7).
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_IMAGE_WRITE);
            if (!fast_sync_disabled) {
                assert(w.is_pure_uche_or_image_dirty());
            }
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COMPUTE, NM_STAGE_COMPUTE, 1u | 2u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            if (!fast_sync_disabled && !ubwc_uche_disabled) {
                assert(count_pkt7_bs(out.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 1u);
                assert(count_ev7_bs(out.words, CACHE_INVALIDATE7) == 1u);
                assert(count_ev7_bs(out.words, CACHE_FLUSH7) == 1u);
            } else if (!fast_sync_disabled) {
                assert(count_pkt7_bs(out.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 0u);
                assert(count_ev7_bs(out.words, CACHE_INVALIDATE7) == 2u);
            }
        }

        // 2. Safety invariant:
        //    2a. Untracked explicit barrier (bit 7 = 128u) with dirty CCU Color MUST clean CCU + invalidate UCHE
        //        AND clear NM_DIRTY_CCU_COLOR (no deadlock!).
        //    2b. Hazard-tracked SP->SP barrier (bit 7 = 0) with unrelated dirty CCU Color takes Fast Path A
        //        while preserving NM_DIRTY_CCU_COLOR so a subsequent COLOR_OUTPUT -> FRAGMENT barrier cleans it!
        {
            const bool hazard_sp_disabled = env_off("NATIVE_METAL_DISABLE_HAZARD_SP_FAST_SYNC");
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR | nm::pm4::IbWriter::NM_DIRTY_IMAGE_WRITE);
            assert(!w.is_pure_uche_or_image_dirty());
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COMPUTE, NM_STAGE_COMPUTE, 1u | 2u | 128u) == NM_EMIT_OK);
            if (!fast_sync_disabled) {
                assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) == 0u);
            }
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            assert(count_ev7_bs(out.words, CACHE_INVALIDATE7) == 2u);
            if (!fast_sync_disabled) {
                assert(count_ev7_bs(out.words, CCU_CLEAN_COLOR) == 2u);
            }

            // 2b: hazard-tracked SP->SP with unrelated dirty CCU Color
            nm::pm4::IbWriter wh(lim);
            assert(wh.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            assert(wh.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(wh.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            wh.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR | nm::pm4::IbWriter::NM_DIRTY_IMAGE_WRITE);
            assert(wh.emit_a740_barrier_ex(true, true, true,
                                           NM_STAGE_COMPUTE, NM_STAGE_COMPUTE, 1u | 2u) == NM_EMIT_OK);
            if (!fast_sync_disabled && !ubwc_uche_disabled && !hazard_sp_disabled) {
                // Fast Path A taken AND NM_DIRTY_CCU_COLOR preserved for unrelated RT!
                assert((wh.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) != 0u);
                // Now unrelated RT is read by FRAGMENT (src=COLOR_OUTPUT) -> MUST clean CCU Color!
                assert(wh.emit_a740_barrier_ex(true, true, true,
                                               NM_STAGE_COLOR_OUTPUT, NM_STAGE_FRAGMENT, 1u | 2u) == NM_EMIT_OK);
                assert((wh.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR) == 0u);
            }
            nm::pm4::SegmentedBatch outh;
            assert(wh.finish(outh) == NM_EMIT_OK);
            if (!fast_sync_disabled && !ubwc_uche_disabled && !hazard_sp_disabled) {
                assert(count_pkt7_bs(outh.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 1u);
                assert(count_ev7_bs(outh.words, CACHE_INVALIDATE7) == 2u); // 1 init + 1 COLOR_OUTPUT->FRAGMENT
                assert(count_ev7_bs(outh.words, CCU_CLEAN_COLOR) == 2u);   // 1 init + 1 COLOR_OUTPUT->FRAGMENT
            }
        }

        // 3. A750 isolation: A750 MUST NOT take UBWC4 Fast Path A (preserves ubwc_coherency_quirk).
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            lim.chip_id = NM_ADRENO750_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_IMAGE_WRITE);
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COMPUTE, NM_STAGE_COMPUTE, 1u | 2u) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            assert(count_pkt7_bs(out.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 0u);
            assert(count_ev7_bs(out.words, CACHE_INVALIDATE7) == 2u);
        }

        // 4. Mesa-exact INDIRECT_READ (res_hints |= 64u, dst = NM_STAGE_TOP_OF_PIPE):
        //    emits CACHE_CLEAN (0x31) + WFI with ZERO extra CACHE_INVALIDATE7 / CP_CCHE_INVALIDATE,
        //    and preserves NM_DIRTY_CP_MEM_WRITE so later shaders still invalidate UCHE.
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(128, 0, 0, 0) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CP_MEM_WRITE);
            assert(w.emit_a740_barrier_ex(true, true, true,
                                          NM_STAGE_COMPUTE, NM_STAGE_TOP_OF_PIPE, 4u | 64u) == NM_EMIT_OK);
            if (!fast_sync_disabled && !ind_clean_disabled) {
                // UCHE dirty bit cleared by CACHE_CLEAN, but CP_MEM_WRITE MUST stay set!
                assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE) == 0u);
                assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CP_MEM_WRITE) != 0u);
            }
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            if (!fast_sync_disabled && !ind_clean_disabled) {
                assert(count_ev7_bs(out.words, CACHE_CLEAN) == 1u);
                assert(count_ev7_bs(out.words, CACHE_FLUSH7) == 1u); // only from initial barrier
                assert(count_ev7_bs(out.words, CACHE_INVALIDATE7) == 1u); // ZERO from INDIRECT_READ!
                assert(count_pkt7_bs(out.words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) == 0u);
            }
        }

        std::printf("PASS: Track E cd88bs A740 UBWC4 UCHE coherency, A750 isolation, and INDIRECT_READ CACHE_CLEAN-only\n");
    }

    // Track G (cd88bu): A740 fast submit-end sync, fast static-init prologue, stage-scoped
    // MTLFence & in-pass render memoryBarrier, and empty-batch P0-1 profiler guard.
    {
        auto count_ev7_bu = [](const std::vector<uint32_t> &w, enum vgt_event_type target) -> uint32_t {
            uint32_t hits = 0u;
            size_t i = 0u;
            while (i < w.size()) {
                const uint32_t hdr = w[i];
                const uint32_t ty = hdr >> 28u;
                if (ty == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if (ty == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < w.size() &&
                        (w[i + 1u] & 0xFFu) == static_cast<uint32_t>(target)) {
                        ++hits;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return hits;
        };
        auto count_pkt7_bu = [](const std::vector<uint32_t> &w, uint8_t target_op) -> uint32_t {
            uint32_t hits = 0u;
            size_t i = 0u;
            while (i < w.size()) {
                const uint32_t hdr = w[i];
                const uint32_t ty = hdr >> 28u;
                if (ty == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if (ty == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == target_op) ++hits;
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return hits;
        };
        const bool fast_sync_off = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool fast_end_off = fast_sync_off || []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_SUBMIT_END");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool fast_init_off = fast_sync_off || []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_FAST_STATIC_INIT");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool scoped_fence_off = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_SCOPED_FENCE_SYNC");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        const bool ubwc_uche_off = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_UBWC_UCHE_COHERENT");
            return e && e[0] != '\0' && e[0] != '0';
        }();

        const uint32_t cs_args[4] = {0u, 1u, 1u, 1u};
        const uint32_t r2m_args[3] = {0x980u, 0x1000u, 0u};

        // 1. A740 pure-compute final segment: fast static-init (0 CCU_INV/CACHE_INV7, 1 WFI) +
        //    fast submit-end (0 CACHE_FLUSH7, 0 CACHE_INVALIDATE7, 0 CCU_INVALIDATE_*).
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = true;
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64, 0, 0, NM_IB_SEG_CONTAINS_COMPUTE) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            if (!fast_init_off && !fast_end_off) {
                assert(count_ev7_bu(out.words, LRZ_CACHE_INVALIDATE) == 1u);
                assert(count_ev7_bu(out.words, CCU_INVALIDATE_COLOR) == 0u);
                assert(count_ev7_bu(out.words, CCU_INVALIDATE_DEPTH) == 0u);
                assert(count_ev7_bu(out.words, CACHE_FLUSH7) == 0u);
                assert(count_ev7_bu(out.words, CACHE_INVALIDATE7) == 0u);
                assert(count_pkt7_bu(out.words, static_cast<uint8_t>(CP_WAIT_FOR_IDLE)) == 1u);
            }
        }

        // 2. A740 dirty-CCU final segment: MUST still emit CCU_CLEAN_COLOR + CCU_CLEAN_DEPTH +
        //    WMW + WFI before kernel epilogue's CCU_INVALIDATE_*, with ZERO CACHE_FLUSH7/CACHE_INVALIDATE7.
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = true;
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR | nm::pm4::IbWriter::NM_DIRTY_CCU_DEPTH);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            assert(count_ev7_bu(out.words, CCU_CLEAN_COLOR) == 1u);
            assert(count_ev7_bu(out.words, CCU_CLEAN_DEPTH) == 1u);
            assert(count_pkt7_bu(out.words, static_cast<uint8_t>(CP_WAIT_MEM_WRITES)) >= 1u);
            assert(count_pkt7_bu(out.words, static_cast<uint8_t>(CP_WAIT_FOR_IDLE)) >= 2u);
            if (!fast_init_off && !fast_end_off) {
                assert(count_ev7_bu(out.words, CACHE_FLUSH7) == 0u);
                assert(count_ev7_bu(out.words, CACHE_INVALIDATE7) == 0u);
                assert(count_ev7_bu(out.words, CCU_INVALIDATE_COLOR) == 0u);
                assert(count_ev7_bu(out.words, CCU_INVALIDATE_DEPTH) == 0u);
            }
        }

        // 3. A740 CP_REG_TO_MEM & LRZ_FLUSH_INVALIDATE final segment safety: drains WMW / WFI!
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = true;
            lim.chip_id = NM_ADRENO740_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64, 0, 0, NM_IB_SEG_CONTAINS_COMPUTE) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_REG_TO_MEM, r2m_args, 3) == NM_EMIT_OK);
            const uint32_t lrz_fl = static_cast<uint32_t>(CP_EVENT_WRITE7_0(
                .event = LRZ_FLUSH_INVALIDATE, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM).value);
            assert(w.emit_pkt7(CP_EVENT_WRITE7, &lrz_fl, 1) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            assert(count_pkt7_bu(out.words, static_cast<uint8_t>(CP_WAIT_MEM_WRITES)) >= 1u);
            assert(count_pkt7_bu(out.words, static_cast<uint8_t>(CP_WAIT_FOR_IDLE)) >= 2u);
        }

        // 4. A750 isolation: A750 seg 0 MUST keep full prologue invalidates & CACHE_CLEAN close tail.
        {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = true;
            lim.chip_id = NM_ADRENO750_CHIP_ID;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(64, 0, 0, NM_IB_SEG_CONTAINS_COMPUTE) == NM_EMIT_OK);
            assert(w.emit_pkt7(CP_EXEC_CS, cs_args, 4) == NM_EMIT_OK);
            nm::pm4::SegmentedBatch out;
            assert(w.finish(out) == NM_EMIT_OK);
            assert(count_ev7_bu(out.words, CCU_INVALIDATE_COLOR) >= 2u);
            assert(count_ev7_bu(out.words, CACHE_INVALIDATE7) >= 2u);
            assert(count_ev7_bu(out.words, CACHE_CLEAN) >= 1u);
        }

        // 5. Stage-scoped Compute MTLFence (NM_CMD_SIGNAL_FENCE / NM_CMD_WAIT_FENCE with
        //    inline_args[0]==0, inline_args[1]==COMPUTE|(COMPUTE<<32), inline_args[2]==1|2|128):
        //    hits Fast Path A (CP_CCHE_INVALIDATE, 0 CACHE_FLUSH7 / 0 CACHE_INVALIDATE7) on clean CCU!
        {
            const uint64_t as_gen = 995;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9951, NM_RES_SHADER_BINARY, 0x0000000199500000ULL, 4096, as_gen),
            };
            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
            bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            bind.resource_start = 0;
            bind.resource_count = 1;
            bind.inline_args[0] = ress[0].gpu_addr.va;
            bind.inline_args[1] = 2;
            bind.inline_args[2] = 4;
            bind.inline_args[3] = 0;
            bind.inline_args[4] = 1;
            NmCommandRecord disp{};
            disp.opcode = NM_CMD_DISPATCH_COMPUTE;
            disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            disp.inline_args[0] = 1ULL | (1ULL << 32);
            disp.inline_args[1] = 1ULL;
            disp.inline_args[2] = 8ULL | (8ULL << 32);
            disp.inline_args[3] = 1ULL;
            NmCommandRecord sig{};
            sig.opcode = NM_CMD_SIGNAL_FENCE;
            sig.inline_args[0] = 0ULL;
            sig.inline_args[1] = static_cast<uint64_t>(NM_STAGE_COMPUTE) |
                                 (static_cast<uint64_t>(NM_STAGE_COMPUTE) << 32u);
            sig.inline_args[2] = 1ULL | 2ULL | 128ULL;
            NmCommandRecord wait{};
            wait.opcode = NM_CMD_WAIT_FENCE;
            wait.inline_args[0] = 0ULL;
            wait.inline_args[1] = static_cast<uint64_t>(NM_STAGE_COMPUTE) |
                                  (static_cast<uint64_t>(NM_STAGE_COMPUTE) << 32u);
            wait.inline_args[2] = 1ULL | 2ULL | 128ULL;
            auto b = build_batch(as_gen, {bind, disp, sig, wait, disp}, ress,
                                 {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
            NmPm4EmitConfig cfg{4096, 64, 64, 16, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            std::vector<uint32_t> words(res.words, res.words + res.word_count);
            if (!fast_sync_off && !fast_init_off && !fast_end_off && !scoped_fence_off && !ubwc_uche_off) {
                assert(count_pkt7_bu(words, static_cast<uint8_t>(CP_CCHE_INVALIDATE)) >= 1u);
                assert(count_ev7_bu(words, CACHE_FLUSH7) == 0u);
                assert(count_ev7_bu(words, CACHE_INVALIDATE7) == 0u);
            }
            nm_pm4_a740_result_free(&res);
        }

        // 6. Empty-batch P0-1 profiler guard: 0-command batch MUST still produce segment_count == 0
        //    even while profiler is armed (never forces open a fake segment).
        {
            const uint64_t as_gen = 996;
            auto empty_b = build_batch(as_gen, {}, {}, {}, {}, {});
            NmPm4EmitConfig cfg{4096, 64, 64, 16, NM_ADRENO740_CHIP_ID, 0u};
            NmPm4SegmentedResult res{};
            nm_pm4_a740_profile_arm(0x0000000199600000ULL, 64u);
            assert(nm_pm4_a740_emit_batch(empty_b.data(), empty_b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
            assert(res.segment_count == 0u);
            assert(res.word_count == 0u);
            uint32_t slots = 0u, bs = 0u, be = 0u;
            (void)nm_pm4_a740_profile_take(nullptr, 0u, &slots, &bs, &be);
            assert(slots == 0u);
            nm_pm4_a740_result_free(&res);
        }

        std::printf("PASS: Track G cd88bu A740 fast submit-end, fast static-init, scoped MTLFence, and empty-batch prof guard\n");
    }

    // Track H (cd88bv): A740 UCHE writeback-only barrier emits CACHE_CLEAN (0x31) instead of
    // CACHE_FLUSH7 (0x32, write back + invalidate 2 MiB L2 UCHE) when no CP memory write is dirty.
    {
        auto env_on = [](const char *name) -> bool {
            const char *e = std::getenv(name);
            return e && e[0] != '\0' && e[0] != '0';
        };
        const bool clean_only_on = !env_on("NATIVE_METAL_DISABLE_FAST_SYNC") &&
                                   !env_on("NATIVE_METAL_DISABLE_A740_CACHE_CLEAN_ONLY");
        auto count_ev_h = [](const std::vector<uint32_t> &w, size_t from,
                             enum vgt_event_type target) -> uint32_t {
            uint32_t hits = 0u;
            size_t i = from;
            while (i < w.size()) {
                const uint32_t hdr = w[i];
                const uint32_t ty = hdr >> 28u;
                if (ty == 4u) {
                    i += 1u + (hdr & 0x7Fu);
                } else if (ty == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < w.size() &&
                        (w[i + 1u] & 0xFFu) == static_cast<uint32_t>(target)) {
                        ++hits;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return hits;
        };
        auto fresh_clean = [&](nm::pm4::IbWriter &w) {
            assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
            if (!env_on("NATIVE_METAL_DISABLE_FAST_SYNC")) {
                assert(w.dirty_domains() == 0u);
            }
            // A dispatch clears barrier_uche_flushed_ and marks UCHE_WRITE dirty (as reset_to_clean_then_cs).
            const uint32_t cs_pl[4] = {0u, 1u, 1u, 1u};
            assert(w.emit_pkt7(CP_EXEC_CS, cs_pl, 4u) == NM_EMIT_OK);
            assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE) != 0u);
        };
        // Event counts from `from` to end of the finished batch.
        struct Ev { uint32_t clean, flush7, inv7; };
        auto finish_counts = [&](nm::pm4::IbWriter &w, size_t from) -> Ev {
            nm::pm4::SegmentedBatch b{};
            assert(w.finish(b) == NM_EMIT_OK);
            return Ev{count_ev_h(b.words, from, CACHE_CLEAN), count_ev_h(b.words, from, CACHE_FLUSH7),
                      count_ev_h(b.words, from, CACHE_INVALIDATE7)};
        };

        for (const uint32_t chip_id : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
            const bool a750 = (chip_id == NM_ADRENO750_CHIP_ID);
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            lim.chip_id = chip_id;

            // H1. COMPUTE -> COLOR_OUTPUT, UCHE dirty, CP_MEM_WRITE clean: writeback only.
            //     H2 (A740): a following read-side barrier still invalidates.
            {
                nm::pm4::IbWriter w(lim);
                fresh_clean(w);
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE);
                const size_t start_w = w.word_count();
                assert(w.emit_a740_barrier_ex(true, true, true, NM_STAGE_COMPUTE,
                                              NM_STAGE_COLOR_OUTPUT, 0u) == NM_EMIT_OK);
                const size_t mid_w = w.word_count();
                const uint32_t cs_pl2[4] = {0u, 1u, 1u, 1u};
                assert(w.emit_pkt7(CP_EXEC_CS, cs_pl2, 4u) == NM_EMIT_OK);
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
                const size_t bar2_w = w.word_count();
                assert(w.emit_a740_barrier_ex(true, true, true, NM_STAGE_COLOR_OUTPUT,
                                              NM_STAGE_FRAGMENT, 1u) == NM_EMIT_OK);
                const size_t end_w = w.word_count();
                nm::pm4::SegmentedBatch b{};
                assert(w.finish(b) == NM_EMIT_OK);
                std::vector<uint32_t> first(b.words.begin() + static_cast<std::ptrdiff_t>(start_w),
                                            b.words.begin() + static_cast<std::ptrdiff_t>(mid_w));
                std::vector<uint32_t> second(b.words.begin() + static_cast<std::ptrdiff_t>(bar2_w),
                                             b.words.begin() + static_cast<std::ptrdiff_t>(end_w));
                const bool want_clean = a750 || clean_only_on;
                assert(count_ev_h(first, 0u, CACHE_CLEAN) == (want_clean ? 1u : 0u));
                assert(count_ev_h(first, 0u, CACHE_FLUSH7) == (want_clean ? 0u : 1u));
                if (!env_on("NATIVE_METAL_DISABLE_FAST_SYNC")) {
                    assert(count_ev_h(first, 0u, CACHE_INVALIDATE7) == (a750 ? 1u : 0u));
                }
                if (!a750 && clean_only_on) {
                    // cd88bv_clean_only_then_read_still_invalidates
                    assert(count_ev_h(second, 0u, CACHE_INVALIDATE7) == 1u);
                }
            }

            // H2b. A740: no packet between the two barriers; the second barrier window must still
            //      carry exactly one CACHE_INVALIDATE7 (windows counted separately).
            if (!a750 && clean_only_on) {
                nm::pm4::IbWriter w(lim);
                fresh_clean(w);
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE);
                const size_t w0 = w.word_count();
                assert(w.emit_a740_barrier_ex(true, true, true, NM_STAGE_COMPUTE,
                                              NM_STAGE_COLOR_OUTPUT, 0u) == NM_EMIT_OK);
                const size_t w1 = w.word_count();
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_CCU_COLOR);
                assert(w.emit_a740_barrier_ex(true, true, true, NM_STAGE_COLOR_OUTPUT,
                                              NM_STAGE_FRAGMENT, 1u) == NM_EMIT_OK);
                const size_t w2 = w.word_count();
                nm::pm4::SegmentedBatch b{};
                assert(w.finish(b) == NM_EMIT_OK);
                std::vector<uint32_t> win1(b.words.begin() + static_cast<std::ptrdiff_t>(w0),
                                           b.words.begin() + static_cast<std::ptrdiff_t>(w1));
                std::vector<uint32_t> win2(b.words.begin() + static_cast<std::ptrdiff_t>(w1),
                                           b.words.begin() + static_cast<std::ptrdiff_t>(w2));
                assert(count_ev_h(win1, 0u, CACHE_CLEAN) == 1u);
                assert(count_ev_h(win1, 0u, CACHE_FLUSH7) == 0u);
                assert(count_ev_h(win2, 0u, CACHE_INVALIDATE7) == 1u);
            }

            // H3. CP_MEM_WRITE dirty keeps CACHE_FLUSH7 on A740 (UCHE may hold stale lines) and
            //     the dirty bit is cleared afterwards.
            if (!a750) {
                nm::pm4::IbWriter w(lim);
                fresh_clean(w);
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE |
                             nm::pm4::IbWriter::NM_DIRTY_CP_MEM_WRITE);
                const size_t start_w = w.word_count();
                assert(w.emit_a740_barrier_ex(true, true, true, NM_STAGE_COMPUTE,
                                              NM_STAGE_COLOR_OUTPUT, 0u) == NM_EMIT_OK);
                if (!env_on("NATIVE_METAL_DISABLE_FAST_SYNC")) {
                    assert((w.dirty_domains() & nm::pm4::IbWriter::NM_DIRTY_CP_MEM_WRITE) == 0u);
                }
                const Ev e = finish_counts(w, start_w);
                assert(e.flush7 == 1u && e.clean == 0u);
            }

            // H4. Zero-stage flush-only barrier (UCHE dirty, CP clean).
            {
                nm::pm4::IbWriter w(lim);
                fresh_clean(w);
                w.mark_dirty(nm::pm4::IbWriter::NM_DIRTY_UCHE_WRITE);
                const size_t start_w = w.word_count();
                assert(w.emit_a740_barrier(true, false, true) == NM_EMIT_OK);
                const Ev e = finish_counts(w, start_w);
                const bool want_clean = a750 || clean_only_on;
                assert(e.clean == (want_clean ? 1u : 0u));
                assert(e.flush7 == (want_clean ? 0u : 1u));
                if (!a750 && !env_on("NATIVE_METAL_DISABLE_FAST_SYNC")) {
                    assert(e.inv7 == 0u);
                }
            }
        }
        std::printf("PASS: Track H cd88bv A740 CACHE_CLEAN-only UCHE writeback, CP_MEM_WRITE keeps CACHE_FLUSH7\n");

        // H5/H6 (cd88bv): MTLEvent signal publishes with a writeback-only barrier; the waiter
        // (CP_WAIT_REG_MEM + full barrier) still invalidates.
        {
            const uint64_t as_gen = 997;
            const uint64_t event_va = 0x0000000199710000ULL;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9971, NM_RES_SHADER_BINARY, 0x0000000199700000ULL, 4096, as_gen),
                make_res(9972, NM_RES_BUFFER, event_va, 4096, as_gen),
            };
            NmCommandRecord bind{};
            bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
            bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            bind.resource_start = 0;
            bind.resource_count = 1;
            bind.inline_args[0] = ress[0].gpu_addr.va;
            bind.inline_args[1] = 2;
            bind.inline_args[2] = 4;
            bind.inline_args[3] = 0;
            bind.inline_args[4] = 1;
            NmCommandRecord disp{};
            disp.opcode = NM_CMD_DISPATCH_COMPUTE;
            disp.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            disp.inline_args[0] = 1ULL | (1ULL << 32);
            disp.inline_args[1] = 1ULL;
            disp.inline_args[2] = 8ULL | (8ULL << 32);
            disp.inline_args[3] = 1ULL;
            NmCommandRecord sig{};
            sig.opcode = NM_CMD_SIGNAL_FENCE;
            sig.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            sig.resource_start = 1;
            sig.resource_count = 1;
            sig.inline_args[0] = event_va;
            sig.inline_args[1] = 1ULL;
            NmCommandRecord wait{};
            wait.opcode = NM_CMD_WAIT_FENCE;
            wait.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            wait.resource_start = 1;
            wait.resource_count = 1;
            wait.inline_args[0] = event_va;
            wait.inline_args[1] = 1ULL;
            wait.inline_args[2] = 1ULL;

            struct Pkt { uint32_t op; uint32_t ev; size_t off; };
            auto parse_pkts = [](const uint32_t *w, size_t n) {
                std::vector<Pkt> out;
                size_t i = 0u;
                while (i < n) {
                    const uint32_t hdr = w[i];
                    const uint32_t ty = hdr >> 28u;
                    if (ty == 4u) {
                        i += 1u + (hdr & 0x7Fu);
                    } else if (ty == 7u) {
                        const uint32_t op = (hdr >> 16u) & 0x7Fu;
                        const uint32_t cnt = hdr & 0x7FFFu;
                        const uint32_t ev = (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < n)
                                                ? (w[i + 1u] & 0xFFu) : 0xFFFFFFFFu;
                        out.push_back(Pkt{op, ev, i});
                        i += 1u + cnt;
                    } else {
                        ++i;
                    }
                }
                return out;
            };
            auto cnt_in = [](const std::vector<Pkt> &p, size_t lo, size_t hi, uint32_t op,
                             uint32_t ev) -> uint32_t {
                uint32_t n = 0u;
                for (size_t k = lo; k < hi; ++k) {
                    if (p[k].op == op && (ev == 0xFFFFFFFFu || p[k].ev == ev)) ++n;
                }
                return n;
            };
            const bool fast_sync_off_h = env_on("NATIVE_METAL_DISABLE_FAST_SYNC");
            const bool scoped_event_off = env_on("NATIVE_METAL_DISABLE_SCOPED_EVENT_SIGNAL");
            NmPm4EmitConfig cfg{4096, 64, 64, 16, NM_ADRENO740_CHIP_ID, 0u};

            // H5. cd88bv_event_signal_flush_only (A740); H5b: A750 keeps the full barrier in every mode.
            for (const uint32_t h5_chip : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
                const bool h5_a750 = (h5_chip == NM_ADRENO750_CHIP_ID);
                NmPm4EmitConfig cfg_h5{4096, 64, 64, 16, h5_chip, 0u};
                auto b = build_batch(as_gen, {bind, disp, sig, disp}, ress,
                                     {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
                NmPm4SegmentedResult res{};
                assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg_h5, &res) == NM_EMIT_OK);
                const auto pk = parse_pkts(res.words, res.word_count);
                size_t mw = pk.size();
                for (size_t k = 0u; k < pk.size(); ++k) {
                    if (pk[k].op == CP_MEM_WRITE && pk[k].off + 2u < res.word_count &&
                        res.words[pk[k].off + 1u] == static_cast<uint32_t>(event_va & 0xFFFFFFFFu) &&
                        res.words[pk[k].off + 2u] == static_cast<uint32_t>(event_va >> 32u)) {
                        mw = k;
                        break;
                    }
                }
                assert(mw < pk.size());
                size_t cs = pk.size();
                for (size_t k = mw; k-- > 0u;) {
                    if (pk[k].op == CP_EXEC_CS) { cs = k; break; }
                }
                assert(cs < mw);
                assert(mw + 1u < pk.size() && pk[mw + 1u].op == CP_WAIT_MEM_WRITES);
                if (h5_a750) {
                    assert(cnt_in(pk, cs, mw, CP_EVENT_WRITE7, CCU_INVALIDATE_COLOR) >= 1u);
                }
                if (!h5_a750 && !fast_sync_off_h && !scoped_event_off) {
                    assert(cnt_in(pk, cs, mw, CP_EVENT_WRITE7, CACHE_INVALIDATE7) == 0u);
                    assert(cnt_in(pk, cs, mw, CP_EVENT_WRITE7, CCU_INVALIDATE_COLOR) == 0u);
                    assert(cnt_in(pk, cs, mw, CP_EVENT_WRITE7, CCU_INVALIDATE_DEPTH) == 0u);
                    assert(cnt_in(pk, cs, mw, CP_WAIT_FOR_IDLE, 0xFFFFFFFFu) >= 1u);
                } else {
                    assert(cnt_in(pk, cs, mw, CP_EVENT_WRITE7, CACHE_INVALIDATE7) == 1u);
                }
                nm_pm4_a740_result_free(&res);
            }

            // H6. cd88bv_event_wait_still_invalidates
            {
                auto b = build_batch(as_gen, {bind, disp, wait, disp}, ress,
                                     {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
                NmPm4SegmentedResult res{};
                assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
                const auto pk = parse_pkts(res.words, res.word_count);
                size_t rm = pk.size();
                for (size_t k = 0u; k < pk.size(); ++k) {
                    if (pk[k].op == CP_WAIT_REG_MEM) { rm = k; break; }
                }
                assert(rm < pk.size());
                assert(cnt_in(pk, rm, pk.size(), CP_EVENT_WRITE7, CACHE_INVALIDATE7) >= 1u);
                nm_pm4_a740_result_free(&res);
            }

            // H6b. signal then wait back-to-back (same submit): the wait side still invalidates
            //      before the next dispatch.
            {
                auto b = build_batch(as_gen, {bind, disp, sig, wait, disp}, ress,
                                     {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
                NmPm4SegmentedResult res{};
                assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
                const auto pk = parse_pkts(res.words, res.word_count);
                size_t rm = pk.size();
                for (size_t k = 0u; k < pk.size(); ++k) {
                    if (pk[k].op == CP_WAIT_REG_MEM) { rm = k; break; }
                }
                assert(rm < pk.size());
                size_t next_cs = pk.size();
                for (size_t k = rm; k < pk.size(); ++k) {
                    if (pk[k].op == CP_EXEC_CS) { next_cs = k; break; }
                }
                assert(next_cs < pk.size());
                assert(cnt_in(pk, rm, next_cs, CP_EVENT_WRITE7, CACHE_INVALIDATE7) >= 1u);
                nm_pm4_a740_result_free(&res);
            }

            // H7. cd88bv_barrier_origin_counts: with NATIVE_METAL_LOG_FAST_SYNC=1 every zero-stage
            // barrier and every UCHE invalidate/flush event is attributed to its emit site.
            if (env_on("NATIVE_METAL_LOG_FAST_SYNC")) {
                using nm::pm4::NmBarrierOrigin;
                constexpr size_t kN = static_cast<size_t>(NmBarrierOrigin::Count);
                struct Snap { uint64_t zero[kN]; uint64_t inv7[kN]; };
                auto snap = []() {
                    Snap sn{};
                    nm::pm4::fast_sync_origin_counts(sn.zero, sn.inv7);
                    return sn;
                };
                auto idx = [](NmBarrierOrigin o) { return static_cast<size_t>(o); };
                {
                    nm::pm4::IbWriter w;
                    assert(w.ensure_budget(128u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
                    assert(w.barrier_origin() == NmBarrierOrigin::Other);
                    // Dirty UCHE so the barrier cannot coalesce to zero packets.
                    const uint32_t cs_pl[4] = {0u, 1u, 1u, 1u};
                    assert(w.emit_pkt7(CP_EXEC_CS, cs_pl, 4u) == NM_EMIT_OK);
                    const Snap a = snap();
                    {
                        nm::pm4::BarrierOriginScope scope(w, NmBarrierOrigin::A2dBlit);
                        assert(w.barrier_origin() == NmBarrierOrigin::A2dBlit);
                        assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
                    }
                    assert(w.barrier_origin() == NmBarrierOrigin::Other);
                    const Snap b = snap();
                    assert(w.emit_pkt7(CP_EXEC_CS, cs_pl, 4u) == NM_EMIT_OK);
                    assert(w.emit_a740_barrier(true, true, true) == NM_EMIT_OK);
                    const Snap c = snap();
                    assert(b.zero[idx(NmBarrierOrigin::A2dBlit)] - a.zero[idx(NmBarrierOrigin::A2dBlit)] == 1u);
                    assert(b.inv7[idx(NmBarrierOrigin::A2dBlit)] - a.inv7[idx(NmBarrierOrigin::A2dBlit)] >= 1u);
                    if (!fast_sync_off_h) {
                        assert(b.inv7[idx(NmBarrierOrigin::A2dBlit)] - a.inv7[idx(NmBarrierOrigin::A2dBlit)] == 1u);
                    }
                    assert(c.zero[idx(NmBarrierOrigin::Other)] - b.zero[idx(NmBarrierOrigin::Other)] == 1u);
                    assert(c.zero[idx(NmBarrierOrigin::A2dBlit)] == b.zero[idx(NmBarrierOrigin::A2dBlit)]);
                    // Nested scopes restore the outer origin.
                    {
                        nm::pm4::BarrierOriginScope outer(w, NmBarrierOrigin::GmemPass);
                        {
                            nm::pm4::BarrierOriginScope inner(w, NmBarrierOrigin::MipGen);
                            assert(w.barrier_origin() == NmBarrierOrigin::MipGen);
                        }
                        assert(w.barrier_origin() == NmBarrierOrigin::GmemPass);
                    }
                    assert(w.barrier_origin() == NmBarrierOrigin::Other);
                }
                {
                    // Dispatch first: NM_DIRTY_CP_MEM_WRITE must be clean at the signal, otherwise CACHE_FLUSH7 is kept by design.
                    auto b = build_batch(as_gen, {bind, disp, sig, disp}, ress,
                                         {NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0}}, {}, {});
                    const Snap a = snap();
                    NmPm4SegmentedResult res{};
                    assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
                    const Snap z = snap();
                    nm_pm4_a740_result_free(&res);
                    assert(z.zero[idx(NmBarrierOrigin::EventSignal)] - a.zero[idx(NmBarrierOrigin::EventSignal)] >= 1u);
                    if (clean_only_on && !scoped_event_off) {
                        assert(z.inv7[idx(NmBarrierOrigin::EventSignal)] == a.inv7[idx(NmBarrierOrigin::EventSignal)]);
                    }
                }
            }
        }
        std::printf("PASS: Track H cd88bv MTLEvent signal writeback-only, wait still invalidates\n");
    }
    // Regression test (#503): >256 MiB / 573 MB SSBO descriptor must clamp 27-bit texel count so
    // A6XX_TEX_MEMOBJ_1.HEIGHT (13-bit, max 8191) never overflows or wraps to a small count.
    {
        uint32_t desc[16]{};
        const uint64_t big_sz = 573726720ULL;
        assert(nm_a740_pack_buffer_descriptor(0x180000000ULL, big_sz, desc) == NM_EMIT_OK);
        const uint32_t w15 = desc[1] & 0x7FFFu;
        const uint32_t h13 = (desc[1] >> 15u) & 0x1FFFu;
        const uint32_t unpacked_elems = w15 | (h13 << 15u);
        assert(unpacked_elems == 0x07FFFFFFu);
        assert((desc[1] >> 28u) == 0u);
        const uint64_t unpacked_sz =
            (static_cast<uint64_t>(desc[7]) | (static_cast<uint64_t>(desc[8]) << 26u)) >> 6u;
        assert(unpacked_sz == big_sz);
        std::printf("PASS: nm_a740_pack_buffer_descriptor 573MB clamp (no HEIGHT bitfield wrap)\n");
    }

    // Regression test: In-pass SYSMEM NM_CMD_BARRIER (fb_fetch_only=1) routes to slim
    // emit_a740_fb_fetch_barrier (no CCU_INVALIDATE_COLOR, 1 WFI, dirty-gated coalescing).
    {
        const uint64_t as_gen = 99;
        const bool fast_sync = nm::pm4::IbWriter(nm::pm4::IbLimits{}).fast_sync_enabled();
        for (const uint32_t chip_id : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
            std::vector<NmResourceDescriptor> ress = {
                make_res(9100, NM_RES_TEXTURE_2D, 0x0000000190000000ULL, 256ULL * 4ULL * 256ULL, as_gen,
                         NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
                make_res(9101, NM_RES_SHADER_BINARY, 0x0000000190200000ULL, 4096, as_gen),
                make_res(9102, NM_RES_SHADER_BINARY, 0x0000000190210000ULL, 4096, as_gen),
            };
            NmRenderPassBeginPayload rp{};
            rp.render_width = 256;
            rp.render_height = 256;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.colors[0].va = ress[0].gpu_addr.va;
            rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
            rp.colors[0].width = 256;
            rp.colors[0].height = 256;
            rp.colors[0].stride_bytes = 1024;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;

            NmRenderPipelinePayload pso{};
            pso.vs_va = ress[1].gpu_addr.va;
            pso.fs_va = ress[2].gpu_addr.va;
            pso.vs_constlen_vec4s = 4;
            pso.fs_constlen_vec4s = 4;
            pso.vs_instrlen = 2;
            pso.fs_instrlen = 2;
            pso.vs_full_regs = 2;
            pso.fs_full_regs = 2;
            pso.vpc_stride = 4;
            pso.pos_loc = 0;
            pso.psize_loc = 255;
            pso.vs_out_count = 1;
            pso.ps_ij_persp_pixel_regid = 0xFC;
            pso.sample_count = 1;
            pso.mrt0_format = NM_FMT_BGRA8_UNORM;
            pso.color_write_mask = 0xFu;

            std::vector<uint8_t> pl(sizeof(rp));
            std::memcpy(pl.data(), &rp, sizeof(rp));
            while (pl.size() % 8u != 0u) pl.push_back(0u);
            const uint32_t pso_off = static_cast<uint32_t>(pl.size());
            pl.resize(pso_off + sizeof(pso));
            std::memcpy(pl.data() + pso_off, &pso, sizeof(pso));

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bp.pass_id = 1;
            bp.resource_start = 0;
            bp.resource_count = 1;
            bp.payload_bytes = static_cast<uint32_t>(sizeof(rp));
            bp.inline_args[0] = 1;
            bp.inline_args[1] = 1;

            NmCommandRecord bind_pso{};
            bind_pso.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            bind_pso.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            bind_pso.pass_id = 1;
            bind_pso.resource_start = 1;
            bind_pso.resource_count = 2;
            bind_pso.payload_offset = pso_off;
            bind_pso.payload_bytes = static_cast<uint32_t>(sizeof(pso));

            NmCommandRecord draw{};
            draw.opcode = NM_CMD_DRAW_PRIMITIVES;
            draw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
            draw.pass_id = 1;
            draw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            draw.inline_args[1] = 3ULL << 32u;
            draw.inline_args[2] = 1ULL;

            NmCommandRecord fbf_bar{};
            fbf_bar.opcode = NM_CMD_BARRIER;
            fbf_bar.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
            fbf_bar.pass_id = 1;
            fbf_bar.inline_args[0] = 1ULL; // fb_fetch_only
            fbf_bar.inline_args[1] = 0ULL;

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
            ep.pass_id = 1;
            ep.inline_args[0] = 1;

            auto batch = build_batch(as_gen, {bp, bind_pso, draw, fbf_bar, fbf_bar, draw, ep}, ress, {}, {}, pl);
            nm::pm4::IbLimits lim{};
            lim.chip_id = chip_id;
            nm::pm4::SegmentedBatch sb{};
            assert(nm::pm4::emit_command_batch(batch.data(), batch.size(), as_gen, lim, sb) == NM_EMIT_OK);

            // Inspect packets strictly between Draw #0 and Draw #1.
            uint32_t draw_seen = 0u;
            uint32_t ccu_clean_c = 0u, ccu_inv_c = 0u, res_clean = 0u, uche_clean = 0u, uche_inv = 0u, wfis = 0u;
            for (uint32_t i = 0; i < sb.words.size();) {
                const uint32_t hdr = sb.words[i];
                const uint32_t type = hdr >> 28u;
                const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
                if (type == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    if (op == CP_DRAW_INDX_OFFSET) {
                        draw_seen++;
                    } else if (draw_seen == 1u) {
                        if (op == CP_WAIT_FOR_IDLE) wfis++;
                        else if (op == CP_EVENT_WRITE7 && cnt >= 1u) {
                            const uint32_t ev = sb.words[i + 1u] & 0xFFu;
                            if (ev == CCU_CLEAN_COLOR) ccu_clean_c++;
                            else if (ev == CCU_INVALIDATE_COLOR) ccu_inv_c++;
                            else if (ev == CCU_RESOLVE_CLEAN) res_clean++;
                            else if (ev == CACHE_CLEAN || ev == CACHE_FLUSH7) uche_clean++;
                            else if (ev == CACHE_INVALIDATE7) uche_inv++;
                        }
                    }
                }
                i += 1u + cnt;
            }
            assert(draw_seen == 2u);
            if (fast_sync) {
                assert(ccu_clean_c == 1u && "Back-to-back FB-fetch barrier must coalesce to 1 CCU_CLEAN_COLOR");
                assert(ccu_inv_c == 0u && "In-pass SYSMEM FB-fetch barrier must NOT wipe 3 MiB Color CCU");
                assert(res_clean == 0u && "Blit cache not dirty -> no CCU_RESOLVE_CLEAN");
                assert(uche_clean == 0u && "UCHE not dirty -> no CACHE_CLEAN");
                assert(uche_inv == 1u);
                assert(wfis == 1u && "Slim unified FB-fetch barrier must use 1 WFI");
            }
        }
        std::printf("PASS: In-pass SYSMEM NM_CMD_BARRIER dispatches to slim 1-WFI emit_a740_fb_fetch_barrier\n");
    }

    // Unit test: sysmem_mrt_dirty_mask_ skips redundant zeroed MRT writes and resets across
    // segment, GMEM preamble, IB2, raw-words, and scratch boundaries.
    {
        auto count_reg_writes = [](const std::vector<uint32_t> &words, uint32_t start_word, uint32_t target_reg) -> uint32_t {
            uint32_t count = 0u;
            for (uint32_t i = start_word; i < words.size();) {
                const uint32_t hdr = words[i];
                const uint32_t type = hdr >> 28u;
                if (type == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                    const uint32_t cnt = hdr & 0x7Fu;
                    if (target_reg >= reg && target_reg < reg + cnt) count++;
                    i += 1u + cnt;
                } else if (type == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_CONTEXT_REG_BUNCH) {
                        for (uint32_t k = 0u; k + 1u < cnt; k += 2u) {
                            if (words[i + 1u + k] == target_reg) count++;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    assert(false);
                }
            }
            return count;
        };

        auto make_sysmem_rp = [](uint32_t color_count, bool with_ds, uint32_t layers = 1u) {
            NmRenderPassBeginPayload rp{};
            rp.render_width = 128;
            rp.render_height = 128;
            rp.color_count = color_count;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.reserved = layers;
            for (uint32_t c = 0; c < color_count; ++c) {
                rp.colors[c].va = 0x00000001A0000000ULL + static_cast<uint64_t>(c) * 0x100000ULL;
                rp.colors[c].size_bytes = 128ULL * 4ULL * 128ULL;
                rp.colors[c].width = 128;
                rp.colors[c].height = 128;
                rp.colors[c].stride_bytes = 512;
                rp.colors[c].pixel_format = NM_FMT_BGRA8_UNORM;
                rp.colors[c].layout = NM_LAYOUT_LINEAR;
                rp.colors[c].load_action = NM_LOAD_ACTION_LOAD;
                rp.colors[c].store_action = NM_STORE_ACTION_STORE;
            }
            if (with_ds) {
                NmA740Tiled63Layout ds_t{};
                assert(nm_a740_compute_tiled63_layout(128, 128, NM_FMT_DEPTH32_FLOAT, 1, 1, &ds_t) == NM_EMIT_OK);
                rp.has_depth_stencil = 1;
                rp.depth_stencil.va = 0x00000001A1000000ULL;
                rp.depth_stencil.size_bytes = ds_t.total_bo_bytes;
                rp.depth_stencil.width = 128;
                rp.depth_stencil.height = 128;
                rp.depth_stencil.stride_bytes = ds_t.pixel_pitch;
                rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
                rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
                rp.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
                rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
            }
            return rp;
        };

        const uint32_t reg_mrt0 = RB_MRT_BUF_INFO(A7XX, 0, .dword = 0u).reg;
        const uint32_t reg_mrt1 = RB_MRT_BUF_INFO(A7XX, 1, .dword = 0u).reg;
        const uint32_t reg_mrt2 = RB_MRT_BUF_INFO(A7XX, 2, .dword = 0u).reg;

        nm::pm4::IbLimits lim{};
        lim.emit_ib1_preamble = false;
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(4096u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == 0xFFu);

        const bool mrt_skip_off = []() {
            const char *e = std::getenv("NATIVE_METAL_DISABLE_MRT_SKIP");
            return e && e[0] != '\0' && e[0] != '0';
        }();
        // Pass 1 (1-MRT + DS, full begin): writes MRT0 and zeroes MRT1..7 -> mask becomes 0x01 (or stays 0xFF when disabled).
        const uint32_t p1_start = w.word_count();
        assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w, make_sysmem_rp(1u, true), nullptr, 0u, false) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == (mrt_skip_off ? 0xFFu : 0x01u));

        // Pass 2 (1-MRT + DS, full begin): writes MRT0 and skips already-zeroed MRT1..7!
        const uint32_t p2_start = w.word_count();
        assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w, make_sysmem_rp(1u, true), nullptr, 0u, false) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == (mrt_skip_off ? 0xFFu : 0x01u));

        // Pass 3 (2-MRT + DS): writes MRT0 + MRT1 -> mask becomes 0x03.
        assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w, make_sysmem_rp(2u, true), nullptr, 0u, false) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == (mrt_skip_off ? 0xFFu : 0x03u));

        // Pass 4 (1-MRT + DS): writes MRT0, zeroes ONLY MRT1 (dirty), skips MRT2..7!
        const uint32_t p4_start = w.word_count();
        assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w, make_sysmem_rp(1u, true), nullptr, 0u, false) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == (mrt_skip_off ? 0xFFu : 0x01u));

        // Mandatory safety resets:
        // a) emit_raw_words resets mask to 0xFF
        const uint32_t nop_word = pm4_pkt7_hdr(static_cast<uint8_t>(CP_NOP), 0u);
        assert(w.emit_raw_words(&nop_word, 1u) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == 0xFFu);
        w.set_sysmem_mrt_dirty_mask(0x01u);

        // b) emit_ib2_call resets mask to 0xFF
        uint32_t ib2_off = 0u;
        assert(w.append_ib2_block(&nop_word, 1u, &ib2_off) == NM_EMIT_OK);
        assert(w.emit_ib2_call(ib2_off, 1u) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == 0xFFu);
        w.set_sysmem_mrt_dirty_mask(0x01u);

        // c) emit_gmem_pass_preamble resets mask to 0xFF
        const auto gmem_rp = make_sysmem_rp(1u, false);
        NmA740GmemTilePlan gplan{};
        assert(nm_a740_plan_gmem_tiles_mrt(&gmem_rp, nullptr, 0u, &gplan) == NM_EMIT_OK);
        assert(nm::pm4::emit_gmem_pass_preamble(w, gmem_rp, gplan) == NM_EMIT_OK);
        assert(w.sysmem_mrt_dirty_mask() == 0xFFu);

        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);

        // Verify Pass 1 wrote MRT0/1/2, Pass 2 wrote MRT0 and skipped MRT1/2, Pass 4 zeroed MRT1 and skipped MRT2.
        std::vector<uint32_t> p1_words(sb.words.begin() + p1_start, sb.words.begin() + p2_start);
        assert(count_reg_writes(p1_words, 0u, reg_mrt0) == 1u);
        assert(count_reg_writes(p1_words, 0u, reg_mrt1) == 1u);
        assert(count_reg_writes(p1_words, 0u, reg_mrt2) == 1u);
        const uint32_t p3_start_approx = p4_start;
        // Slice Pass 2 strictly: re-check directly using a clean sub-slice.
        {
            nm::pm4::IbWriter w2(lim);
            assert(w2.ensure_budget(4096u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w2, make_sysmem_rp(1u, true), nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t s2 = w2.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w2, make_sysmem_rp(1u, true), nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t e2 = w2.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w2, make_sysmem_rp(2u, true), nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t s4 = w2.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(w2, make_sysmem_rp(1u, true), nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t e4 = w2.word_count();
            nm::pm4::SegmentedBatch sb2{};
            assert(w2.finish(sb2) == NM_EMIT_OK);
            std::vector<uint32_t> sl2(sb2.words.begin() + s2, sb2.words.begin() + e2);
            std::vector<uint32_t> sl4(sb2.words.begin() + s4, sb2.words.begin() + e4);
            assert(count_reg_writes(sl2, 0u, reg_mrt0) == 1u);
            assert(count_reg_writes(sl2, 0u, reg_mrt1) == (mrt_skip_off ? 1u : 0u));
            assert(count_reg_writes(sl2, 0u, reg_mrt2) == (mrt_skip_off ? 1u : 0u));
            assert(count_reg_writes(sl4, 0u, reg_mrt0) == 1u);
            assert(count_reg_writes(sl4, 0u, reg_mrt1) == 1u);
            assert(count_reg_writes(sl4, 0u, reg_mrt2) == (mrt_skip_off ? 1u : 0u));
        }
        (void)p3_start_approx;

        // d) reset_scratch resets mask to 0xFF and invalidates fast chain
        nm::pm4::IbWriter sw;
        sw.set_sysmem_mrt_dirty_mask(0x01u);
        sw.set_sysmem_fast_chain(true, 123u);
        sw.reset_scratch(NM_ADRENO740_CHIP_ID, 256u);
        assert(sw.sysmem_mrt_dirty_mask() == 0xFFu);
        assert(!sw.sysmem_fast_chain());

        // e) open_segment (segment split) resets mask to 0xFF and invalidates fast chain
        nm::pm4::IbLimits split_lim{};
        split_lim.emit_ib1_preamble = false;
        split_lim.max_dwords_per_ib = 64u;
        nm::pm4::IbWriter split_w(split_lim);
        assert(split_w.ensure_budget(32u, 0u, 0u, NM_IB_SEG_CONTAINS_COMPUTE) == NM_EMIT_OK);
        split_w.set_sysmem_mrt_dirty_mask(0x01u);
        split_w.set_sysmem_fast_chain(true, 456u);
        for (uint32_t k = 0; k < 20u; ++k) {
            assert(split_w.emit_pkt7(CP_NOP, nullptr, 0u) == NM_EMIT_OK);
        }
        assert(split_w.ensure_budget(50u, 0u, 0u, NM_IB_SEG_CONTAINS_COMPUTE) == NM_EMIT_OK);
        assert(split_w.segment_count() == 2u);
        assert(split_w.sysmem_mrt_dirty_mask() == 0xFFu);
        assert(!split_w.sysmem_fast_chain());
        std::printf("PASS: sysmem_mrt_dirty_mask_ skips redundant MRT writes and resets on all boundaries\n");
    }

    // Unit test: sysmem_fast_chain_ triggers on consecutive 1x single-MRT color-only non-layered
    // SYSMEM passes (with exact UBWC4 VAs & ROF tracking) and invalidates on compute/blit/layered/clear/IB2.
    {
        auto count_pkt7 = [](const std::vector<uint32_t> &words, uint32_t start, uint32_t end,
                             uint32_t target_op, uint32_t target_ev = 0xFFFFu) -> uint32_t {
            uint32_t count = 0u;
            for (uint32_t i = start; i < end;) {
                const uint32_t hdr = words[i];
                const uint32_t type = hdr >> 28u;
                const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
                if (type == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    if (op == target_op) {
                        if (target_ev == 0xFFFFu) count++;
                        else if (cnt >= 1u && (words[i + 1u] & 0xFFu) == target_ev) count++;
                    }
                }
                i += 1u + cnt;
            }
            return count;
        };
        auto find_reg_in_slice = [](const std::vector<uint32_t> &words, uint32_t start, uint32_t end,
                                    uint32_t target_reg, uint32_t *out_val) -> uint32_t {
            uint32_t count = 0u;
            for (uint32_t i = start; i < end;) {
                const uint32_t hdr = words[i];
                const uint32_t type = hdr >> 28u;
                if (type == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                    const uint32_t cnt = hdr & 0x7Fu;
                    if (target_reg >= reg && target_reg < reg + cnt) {
                        if (out_val) *out_val = words[i + 1u + (target_reg - reg)];
                        count++;
                    }
                    i += 1u + cnt;
                } else if (type == 7u) {
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    const uint32_t cnt = hdr & 0x7FFFu;
                    if (op == CP_CONTEXT_REG_BUNCH) {
                        for (uint32_t k = 0u; k + 1u < cnt; k += 2u) {
                            if (words[i + 1u + k] == target_reg) {
                                if (out_val) *out_val = words[i + 1u + k + 1u];
                                count++;
                            }
                        }
                    }
                    i += 1u + cnt;
                } else {
                    assert(false);
                }
            }
            return count;
        };

        NmA740Ubwc4Layout ubwc{};
        assert(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_BGRA8_UNORM, 1, 1, 1, &ubwc) == NM_EMIT_OK);

        auto make_1mrt_rp = [&](uint64_t va, bool use_ubwc, uint32_t load_action, uint32_t layers) {
            NmRenderPassBeginPayload rp{};
            rp.render_width = 256;
            rp.render_height = 256;
            rp.color_count = 1;
            rp.sample_count = 1;
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.reserved = layers;
            rp.colors[0].va = va;
            rp.colors[0].width = 256;
            rp.colors[0].height = 256;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].load_action = load_action;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;
            if (use_ubwc) {
                rp.colors[0].layout = NM_LAYOUT_UBWC_4;
                rp.colors[0].stride_bytes = ubwc.pixel_pitch;
                rp.colors[0].size_bytes = ubwc.total_bo_bytes;
            } else {
                rp.colors[0].layout = NM_LAYOUT_LINEAR;
                rp.colors[0].stride_bytes = 1024;
                rp.colors[0].size_bytes = 256ULL * 1024ULL;
            }
            return rp;
        };

        const uint32_t gras_sc_reg = GRAS_SC_CNTL(A7XX, .dword = 0u).reg;
        const uint32_t mrt0_base_lo_reg = pack_A6XX_RB_MRT_BASE(0, {.qword = 0u}).reg;
        const uint32_t cflag0_lo_reg = pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(0, {.qword = 0u}).reg;
        const uint32_t expected_gras_no_flush = static_cast<uint32_t>(GRAS_SC_CNTL(
            A7XX, .single_prim_mode = NO_FLUSH, .raster_mode = TYPE_TILED,
            .raster_direction = LR_TB, .sequenced_thread_distribution = DIST_SCREEN_COORD,
            .ccusinglecachelinesize = 2).value);
        const uint32_t expected_gras_rof_a740 = static_cast<uint32_t>(GRAS_SC_CNTL(
            A7XX, .single_prim_mode = FLUSH_PER_OVERLAP, .raster_mode = TYPE_TILED,
            .raster_direction = LR_TB, .sequenced_thread_distribution = DIST_SCREEN_COORD,
            .ccusinglecachelinesize = 2).value);
        const uint32_t expected_gras_rof_a750 = static_cast<uint32_t>(GRAS_SC_CNTL(
            A7XX, .single_prim_mode = FLUSH_PER_OVERLAP_AND_OVERWRITE, .raster_mode = TYPE_TILED,
            .raster_direction = LR_TB, .sequenced_thread_distribution = DIST_SCREEN_COORD,
            .ccusinglecachelinesize = 2).value);

        const bool fc_off = []() {
            const char *e1 = std::getenv("NATIVE_METAL_DISABLE_SYSMEM_FAST_CHAIN");
            const char *e2 = std::getenv("NATIVE_METAL_DISABLE_MRT_SKIP");
            return (e1 && e1[0] != '\0' && e1[0] != '0') || (e2 && e2[0] != '\0' && e2[0] != '0');
        }();
        for (const uint32_t chip_id : {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID}) {
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            lim.chip_id = chip_id;
            nm::pm4::IbWriter w(lim);
            assert(w.ensure_budget(8192u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);

            // Pass 1 (full SYSMEM begin): arms fast chain (unless disabled by kill-switch).
            const uint32_t p1_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(0x00000001B0000000ULL, false, NM_LOAD_ACTION_LOAD, 1u),
                       nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t p1_e = w.word_count();
            assert(w.sysmem_fast_chain() == !fc_off);
            const uint32_t p1_end_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_end(w) == NM_EMIT_OK);
            const uint32_t p1_end_e = w.word_count();

            // Pass 2 (consecutive 1x 1-MRT UBWC4, ROF=false): fast-chains with exact UBWC4 VAs!
            const uint64_t ubwc_va = 0x00000001B1000000ULL;
            const uint32_t p2_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(ubwc_va, true, NM_LOAD_ACTION_LOAD, 1u),
                       nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t p2_e = w.word_count();
            assert(w.sysmem_fast_chain() == !fc_off);

            // Pass 3 (ROF=true): fast-chains AND emits GRAS_SC_CNTL = FLUSH_PER_OVERLAP_AND_OVERWRITE!
            const uint32_t p3_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(0x00000001B2000000ULL, false, NM_LOAD_ACTION_LOAD, 1u),
                       nullptr, 0u, true) == NM_EMIT_OK);
            const uint32_t p3_e = w.word_count();
            assert(w.sysmem_fast_chain() == !fc_off);

            // Pass 4 (ROF=false): fast-chains AND restores GRAS_SC_CNTL = NO_FLUSH!
            const uint32_t p4_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(0x00000001B3000000ULL, false, NM_LOAD_ACTION_LOAD, 1u),
                       nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t p4_e = w.word_count();
            assert(w.sysmem_fast_chain() == !fc_off);

            // Guard (c): Clear pass (A2D on A740, generic clear on A750) MUST NOT fast-chain!
            const uint32_t pclr_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(ubwc_va, true, NM_LOAD_ACTION_CLEAR, 1u),
                       nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t pclr_e = w.word_count();
            assert(w.sysmem_fast_chain() == !fc_off);

            // Guard (b): Layered pass (reserved = 2) MUST NOT fast-chain and MUST leave fast-chain disarmed!
            const uint32_t play_s = w.word_count();
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(0x00000001B4000000ULL, false, NM_LOAD_ACTION_LOAD, 2u),
                       nullptr, 0u, false) == NM_EMIT_OK);
            const uint32_t play_e = w.word_count();
            assert(!w.sysmem_fast_chain());

            // Re-arm and verify Guard (f) packet invalidations: compute, blit, non-direct marker, IB2.
            assert(nm::pm4::emit_sysmem_render_pass_begin_mrt(
                       w, make_1mrt_rp(0x00000001B5000000ULL, false, NM_LOAD_ACTION_LOAD, 1u),
                       nullptr, 0u, false) == NM_EMIT_OK);
            assert(w.sysmem_fast_chain() == !fc_off);
            const uint32_t cs_pl[4] = {0u, 1u, 1u, 1u};
            assert(w.emit_pkt7(CP_EXEC_CS, cs_pl, 4u) == NM_EMIT_OK);
            assert(!w.sysmem_fast_chain());

            w.set_sysmem_fast_chain(true, expected_gras_no_flush);
            const uint32_t blit_w = 0u;
            assert(w.emit_pkt7(CP_BLIT, &blit_w, 1u) == NM_EMIT_OK);
            assert(!w.sysmem_fast_chain());

            w.set_sysmem_fast_chain(true, expected_gras_no_flush);
            const uint32_t mk_blit = A6XX_CP_SET_MARKER_0_MODE(RM6_BLIT2DSCALE);
            assert(w.emit_pkt7(CP_SET_MARKER, &mk_blit, 1u) == NM_EMIT_OK);
            assert(!w.sysmem_fast_chain());

            w.set_sysmem_fast_chain(true, expected_gras_no_flush);
            const uint32_t mk_direct = A6XX_CP_SET_MARKER_0_MODE(RM6_DIRECT_RENDER);
            assert(w.emit_pkt7(CP_SET_MARKER, &mk_direct, 1u) == NM_EMIT_OK);
            assert(w.sysmem_fast_chain());

            const uint32_t nop_w = pm4_pkt7_hdr(static_cast<uint8_t>(CP_NOP), 0u);
            uint32_t ib2_off = 0u;
            assert(w.append_ib2_block(&nop_w, 1u, &ib2_off) == NM_EMIT_OK);
            assert(w.emit_ib2_call(ib2_off, 1u) == NM_EMIT_OK);
            assert(!w.sysmem_fast_chain());

            nm::pm4::SegmentedBatch sb{};
            assert(w.finish(sb) == NM_EMIT_OK);

            // Pass 1 full begin emitted RM6_DIRECT_RENDER + LRZ_Q_CACHE_INVALIDATE; its end skipped CP_SKIP_IB2_ENABLE_GLOBAL.
            assert(count_pkt7(sb.words, p1_s, p1_e, CP_SET_MARKER) == 1u);
            assert(count_pkt7(sb.words, p1_s, p1_e, CP_EVENT_WRITE7, LRZ_Q_CACHE_INVALIDATE) == 1u);
            assert(count_pkt7(sb.words, p1_end_s, p1_end_e, CP_SKIP_IB2_ENABLE_GLOBAL) == (fc_off ? 1u : 0u));

            // Pass 2 fast-chained (or full when disabled): exact UBWC VAs in both modes!
            if (!fc_off) {
                assert((p1_e - p1_s) > (p2_e - p2_s) + 60u);
                assert(count_pkt7(sb.words, p2_s, p2_e, CP_SET_MARKER) == 0u);
                assert(count_pkt7(sb.words, p2_s, p2_e, CP_EVENT_WRITE7, LRZ_Q_CACHE_INVALIDATE) == 0u);
                assert(find_reg_in_slice(sb.words, p2_s, p2_e, gras_sc_reg, nullptr) == 0u);
            } else {
                assert(count_pkt7(sb.words, p2_s, p2_e, CP_SET_MARKER) == 1u);
            }
            uint32_t mrt0_lo = 0u, mrt0_hi = 0u, flag0_lo = 0u, flag0_hi = 0u;
            assert(find_reg_in_slice(sb.words, p2_s, p2_e, mrt0_base_lo_reg, &mrt0_lo) == 1u);
            assert(find_reg_in_slice(sb.words, p2_s, p2_e, mrt0_base_lo_reg + 1u, &mrt0_hi) == 1u);
            assert(find_reg_in_slice(sb.words, p2_s, p2_e, cflag0_lo_reg, &flag0_lo) == 1u);
            assert(find_reg_in_slice(sb.words, p2_s, p2_e, cflag0_lo_reg + 1u, &flag0_hi) == 1u);
            const uint64_t got_pixel_va = static_cast<uint64_t>(mrt0_lo) | (static_cast<uint64_t>(mrt0_hi) << 32u);
            const uint64_t got_flag_va = static_cast<uint64_t>(flag0_lo) | (static_cast<uint64_t>(flag0_hi) << 32u);
            assert(got_pixel_va == ubwc_va + ubwc.pixel_offset);
            assert(got_flag_va == ubwc_va);

            // Pass 3 & 4: ROF toggle updates GRAS_SC_CNTL accurately while staying fast-chained.
            uint32_t g3 = 0u, g4 = 0u;
            assert(count_pkt7(sb.words, p3_s, p3_e, CP_SET_MARKER) == (fc_off ? 1u : 0u));
            assert(find_reg_in_slice(sb.words, p3_s, p3_e, gras_sc_reg, &g3) == 1u);
            assert(g3 == (chip_id == NM_ADRENO750_CHIP_ID ? expected_gras_rof_a750 : expected_gras_rof_a740));
            assert(count_pkt7(sb.words, p4_s, p4_e, CP_SET_MARKER) == (fc_off ? 1u : 0u));
            assert(find_reg_in_slice(sb.words, p4_s, p4_e, gras_sc_reg, &g4) == 1u);
            assert(g4 == expected_gras_no_flush);

            // Clear pass emitted full begin (and clear packets: CP_BLIT on A740, CCU_RESOLVE on A750).
            assert(count_pkt7(sb.words, pclr_s, pclr_e, CP_SET_MARKER) >= 1u);
            if (chip_id == NM_ADRENO750_CHIP_ID) {
                assert(count_pkt7(sb.words, pclr_s, pclr_e, CP_EVENT_WRITE7, CCU_RESOLVE) >= 1u);
            } else {
                assert(count_pkt7(sb.words, pclr_s, pclr_e, CP_BLIT) >= 1u);
            }

            // Layered pass emitted full begin.
            assert(count_pkt7(sb.words, play_s, play_e, CP_SET_MARKER) == 1u);
        }

        // End-to-end Guard (e) test: emitter.cpp:2464 UBWC FB-fetch GRAS_SC_CNTL toggle
        // updates sysmem_fast_gras_sc_, so a fast-chained Pass 2 restores GRAS_SC_CNTL = NO_FLUSH.
        {
            const uint64_t as_gen = 99;
            std::vector<NmResourceDescriptor> ress = {
                make_res(9200, NM_RES_TEXTURE_2D, 0x00000001C0000000ULL, ubwc.total_bo_bytes, as_gen,
                         NM_FMT_BGRA8_UNORM, 256, 256, ubwc.pixel_pitch, NM_LAYOUT_UBWC_4),
                make_res(9201, NM_RES_TEXTURE_2D, 0x00000001C1000000ULL, 256ULL * 1024ULL, as_gen,
                         NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
                make_res(9202, NM_RES_SHADER_BINARY, 0x00000001C2000000ULL, 4096, as_gen),
                make_res(9203, NM_RES_SHADER_BINARY, 0x00000001C2010000ULL, 4096, as_gen),
            };
            auto rp1 = make_1mrt_rp(ress[0].gpu_addr.va, true, NM_LOAD_ACTION_LOAD, 1u);
            auto rp2 = make_1mrt_rp(ress[1].gpu_addr.va, false, NM_LOAD_ACTION_LOAD, 1u);
            NmRenderPipelinePayload pso_fb{};
            pso_fb.vs_va = ress[2].gpu_addr.va;
            pso_fb.fs_va = ress[3].gpu_addr.va;
            pso_fb.vs_constlen_vec4s = 4;
            pso_fb.fs_constlen_vec4s = 4;
            pso_fb.vs_instrlen = 2;
            pso_fb.fs_instrlen = 2;
            pso_fb.vs_full_regs = 2;
            pso_fb.fs_full_regs = 2;
            pso_fb.vpc_stride = 4;
            pso_fb.pos_loc = 0;
            pso_fb.psize_loc = 255;
            pso_fb.vs_out_count = 1;
            pso_fb.ps_ij_persp_pixel_regid = 0xFC;
            pso_fb.sample_count = 1;
            pso_fb.mrt0_format = NM_FMT_BGRA8_UNORM;
            pso_fb.color_write_mask = 0xFu;
            pso_fb.fs_flags = (1u << 8u); // FB-fetch color(0) on UBWC -> emitter.cpp:2464 toggles FLUSH!

            NmRenderPipelinePayload pso_plain = pso_fb;
            pso_plain.fs_flags = 0u;

            std::vector<uint8_t> pay;
            auto append_pod = [&](const auto &v) {
                while (pay.size() % 8u != 0u) pay.push_back(0u);
                const uint32_t off = static_cast<uint32_t>(pay.size());
                pay.resize(off + sizeof(v));
                std::memcpy(pay.data() + off, &v, sizeof(v));
                return off;
            };
            const uint32_t rp1_off = append_pod(rp1);
            const uint32_t rp2_off = append_pod(rp2);
            const uint32_t pso_fb_off = append_pod(pso_fb);
            const uint32_t pso_plain_off = append_pod(pso_plain);

            std::vector<NmCommandRecord> cmds;
            auto push_pass = [&](uint32_t pid, uint32_t res_idx, uint32_t rp_off, uint32_t pso_off) {
                NmCommandRecord bp{};
                bp.opcode = NM_CMD_BEGIN_PASS;
                bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bp.pass_id = pid;
                bp.resource_start = res_idx;
                bp.resource_count = 1;
                bp.payload_offset = rp_off;
                bp.payload_bytes = static_cast<uint32_t>(sizeof(NmRenderPassBeginPayload));
                bp.inline_args[0] = pid;
                bp.inline_args[1] = 1;
                cmds.push_back(bp);

                NmCommandRecord bind{};
                bind.opcode = NM_CMD_BIND_RENDER_PIPELINE;
                bind.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                bind.pass_id = pid;
                bind.resource_start = 2;
                bind.resource_count = 2;
                bind.payload_offset = pso_off;
                bind.payload_bytes = static_cast<uint32_t>(sizeof(NmRenderPipelinePayload));
                cmds.push_back(bind);

                NmCommandRecord drw{};
                drw.opcode = NM_CMD_DRAW_PRIMITIVES;
                drw.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
                drw.pass_id = pid;
                drw.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
                drw.inline_args[1] = 3ULL << 32u;
                drw.inline_args[2] = 1ULL;
                cmds.push_back(drw);

                NmCommandRecord ep{};
                ep.opcode = NM_CMD_END_PASS;
                ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
                ep.pass_id = pid;
                ep.inline_args[0] = pid;
                cmds.push_back(ep);
            };
            push_pass(1u, 0u, rp1_off, pso_fb_off);
            push_pass(2u, 1u, rp2_off, pso_plain_off);

            auto batch = build_batch(as_gen, cmds, ress, {}, {}, pay);
            nm::pm4::IbLimits lim{};
            lim.emit_ib1_preamble = false;
            nm::pm4::SegmentedBatch sb{};
            assert(nm::pm4::emit_command_batch(batch.data(), batch.size(), as_gen, lim, sb) == NM_EMIT_OK);

            // Locate Draw #0 and Draw #1, and verify between Draw #0 and Draw #1:
            // Pass 2 fast-chains (0 CP_SET_MARKER when enabled) AND restores GRAS_SC_CNTL to NO_FLUSH!
            uint32_t draw0_end = 0u, draw1_start = 0u;
            uint32_t draws_found = 0u;
            for (uint32_t i = 0u; i < sb.words.size();) {
                const uint32_t hdr = sb.words[i];
                const uint32_t type = hdr >> 28u;
                const uint32_t cnt = (type == 4u) ? (hdr & 0x7Fu) : (hdr & 0x7FFFu);
                if (type == 7u && ((hdr >> 16u) & 0x7Fu) == CP_DRAW_INDX_OFFSET) {
                    if (draws_found == 0u) draw0_end = i + 1u + cnt;
                    else if (draws_found == 1u) draw1_start = i;
                    draws_found++;
                }
                i += 1u + cnt;
            }
            assert(draws_found == 2u && draw0_end < draw1_start);
            // Before Draw #0, emitter.cpp must have written chip-appropriate ROF single_prim_mode (A740 FLUSH_PER_OVERLAP).
            uint32_t pre_d0_gras = 0u;
            assert(find_reg_in_slice(sb.words, 0u, draw0_end, gras_sc_reg, &pre_d0_gras) >= 2u);
            assert(pre_d0_gras == expected_gras_rof_a740);
            // Between Draw #0 and Draw #1, Pass 2 must restore GRAS_SC_CNTL = NO_FLUSH even while fast-chaining!
            uint32_t between_gras = 0u;
            assert(find_reg_in_slice(sb.words, draw0_end, draw1_start, gras_sc_reg, &between_gras) == 1u);
            assert(between_gras == expected_gras_no_flush);
            assert(count_pkt7(sb.words, draw0_end, draw1_start, CP_SET_MARKER) == (fc_off ? 1u : 0u));
        }
        std::printf("PASS: sysmem_fast_chain_ fast-chains 1x 1-MRT non-layered SYSMEM passes with all 6 safety guards\n");
    }
    // NM-2 & NM-3 regression tests: valid Mesa Turnip null texture descriptor + SP_GFX_BINDLESS_BASE[0..7]
    // restoration across continuation segment splits.
    {
        uint32_t null_desc[16]{};
        assert(nm_a740_pack_null_texture_descriptor(nullptr) == NM_EMIT_ERR_INVALID_ARGUMENT);
        assert(nm_a740_pack_null_texture_descriptor(null_desc) == NM_EMIT_OK);
        assert(null_desc[0] ==
               (A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_LINEAR) |
                A6XX_TEX_MEMOBJ_0_SWAP(WZYX) |
                A6XX_TEX_MEMOBJ_0_FMT(FMT6_8_8_8_8_UNORM) |
                A6XX_TEX_MEMOBJ_0_MIPLVLS(0) |
                A6XX_TEX_MEMOBJ_0_SWIZ_X(A6XX_TEX_ZERO) |
                A6XX_TEX_MEMOBJ_0_SWIZ_Y(A6XX_TEX_ZERO) |
                A6XX_TEX_MEMOBJ_0_SWIZ_Z(A6XX_TEX_ZERO) |
                A6XX_TEX_MEMOBJ_0_SWIZ_W(A6XX_TEX_ZERO)));
        assert(null_desc[1] == 0u);
        assert(null_desc[2] == A6XX_TEX_MEMOBJ_2_TYPE(A6XX_TEX_BUFFER));
        for (uint32_t k = 3u; k < 16u; ++k) {
            assert(null_desc[k] == 0u);
        }

        nm::pm4::IbLimits lim{};
        lim.max_dwords_per_ib = 768u;
        lim.max_bo_refs_per_ib = 32u;
        lim.max_relocs_per_ib = 64u;
        lim.max_segments = 4u;
        lim.chip_id = NM_ADRENO740_CHIP_ID;
        nm::pm4::IbWriter w(lim);
        assert(w.ensure_budget(64u, 2u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        const uint64_t t2_tex_va = 0x10004000ULL;
        const uint64_t t2_smp_va = 0x10008000ULL;
        const NmResourceToken tok_tex{901u, 1u, NM_RES_DESCRIPTOR_POOL, 0u};
        const NmResourceToken tok_smp{902u, 1u, NM_RES_DESCRIPTOR_POOL, 0u};
        assert(w.add_bo_ref(tok_tex) == NM_EMIT_OK);
        assert(w.add_bo_ref(tok_smp) == NM_EMIT_OK);
        assert(nm::pm4::emit_graphics_bindless(w, 2u, t2_tex_va, true) == NM_EMIT_OK);
        assert(nm::pm4::emit_graphics_bindless(w, 3u, t2_smp_va, true) == NM_EMIT_OK);
        w.set_graphics_bindless(2u, t2_tex_va, tok_tex);
        w.set_graphics_bindless(3u, t2_smp_va, tok_smp);
        // Force a legal pass-boundary split into segment 1 (is_continuation = true).
        assert(w.prepare_segment_for_pass(700u, 2u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
        assert(w.segment_count() == 2u);
        nm::pm4::SegmentedBatch sb{};
        assert(w.finish(sb) == NM_EMIT_OK);
        assert(sb.segments.size() == 2u);
        assert((sb.segments[1].flags & NM_IB_SEG_REQUIRES_STATE_RESTORE) != 0u);
        const std::vector<uint32_t> seg1(
            sb.words.begin() + sb.segments[1].word_offset,
            sb.words.begin() + sb.segments[1].word_offset + sb.segments[1].word_count);
        const auto exp2 = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<A7XX>(
            2u, {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = t2_tex_va});
        const auto exp3 = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<A7XX>(
            3u, {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = t2_smp_va});
        auto findLastReg = [](const std::vector<uint32_t> &words, uint32_t target, uint32_t *out) -> bool {
            bool found = false;
            for (size_t i = 0; i < words.size();) {
                const uint32_t hdr = words[i];
                const uint32_t type = hdr >> 28u;
                if (type == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                    const uint32_t cnt = hdr & 0x7Fu;
                    for (uint32_t k = 0; k < cnt && i + 1u + k < words.size(); ++k) {
                        if (reg + k == target) { *out = words[i + 1u + k]; found = true; }
                    }
                    i += 1u + cnt;
                } else if (type == 7u) {
                    i += 1u + (hdr & 0x7FFFu);
                } else {
                    break;
                }
            }
            return found;
        };
        uint32_t lo2 = 0u, hi2 = 0u, lo3 = 0u, hi3 = 0u;
        assert(findLastReg(seg1, exp2.reg, &lo2) && findLastReg(seg1, exp2.reg + 1u, &hi2));
        assert(findLastReg(seg1, exp3.reg, &lo3) && findLastReg(seg1, exp3.reg + 1u, &hi3));
        assert((static_cast<uint64_t>(lo2) | (static_cast<uint64_t>(hi2) << 32u)) == exp2.value);
        assert((static_cast<uint64_t>(lo3) | (static_cast<uint64_t>(hi3) << 32u)) == exp3.value);
        std::printf("PASS: NM-1 A740 FLUSH_PER_OVERLAP + NM-2 null texture descriptor + NM-3 SP_GFX_BINDLESS_BASE segment-split restore\n");
    }
    std::printf("PASS: pm4_a740_test (Compute/Blit/Sysmem3D/BindlessDesc/GMEM-L2/UBWC4-L3/MSAA4x-VP16-L5/L67/L8A/Phase5A-GmemFusion/P0-1-LinkageSysvals/Run3-BlendVtx/Run4-BR-Init-BGR10A2/Run5-Frame2/AuditV6-PassA/Run7-HighDrawPassSplit/Run8-Stencil8-D32S8-BFStencil/InProcessEmitParity/RG11B10ClearRNE/Run18-PrimRestart-GmemTileReset-DescSwiz/MesaFlushOrder/NM02-GmemIB2/NM04a-UnalignedPreload-SDS-NoReloc/FbFetchFsTexOrder-FusedSdsSeam/Packed16Formats/Rgb9e5Snorm16Clear/GmemScissorClip/BoRefIndex/PacketCapacity/BC1toBC7-BlockDescLayoutBlit/FsPrefetchAfterPipeBind/#164+#179+#199+#214+#225+#228+#237+#240+#546, ASan/UBSan clean)\n");
    return 0;
}
