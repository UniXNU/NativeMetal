// SPDX-License-Identifier: BSD-2-Clause-Patent
// Unit tests for the independent Adreno 830 (Gen8 / 0x44050001) Compute + 2D Blit PM4 emitter.
// Verifies:
//   1. 48-entry Sm8750Gpu CP_PROTECT_GLOBAL packet scanner (0 write violations, 0 no-access reads)
//   2. QCTDD10982019 (a8xx_gen1) 2x per-wave private memory sizing & 6-SP BO bounds enforcement
//   3. Full Gen8 Compute (bindless, push constants, pvtmem, direct & indirect dispatch) +
//      2D Blit (buffer fill/copy, texture clear/copy/fmt-conv/BC-alias, buf<->tex A2D & M2M,
//      bilinear mipmap gen) + sync/fences + A8XX_CP_ALWAYS_ON_COUNTER (0x08e7) timestamp
//   4. Auto-segmentation across tight IB budgets with full A830 compute & bindless state restore
//   5. Contract 7 strict rejection of Phase 3-5 opcodes (3D/GMEM/Present) and UBWC_4 surfaces
//   6. Mesa .rd capture export tagged with RD_CHIP_ID = 0x44050001 for live cffdump verification.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "native_metal/command_batch.h"
#include "pm4_a740/emitter_a830.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/pm4_a830_cabi.h"

namespace {

using namespace nm::pm4;

bool odd_parity_ok(uint32_t field) {
    return (__builtin_popcount(field) & 1) == 1;
}

// Exhaustive PM4 packet parser & 48-range Sm8750Gpu CP_PROTECT verifier.
struct ScanStats {
    uint32_t pkt4_count = 0;
    uint32_t pkt7_count = 0;
    uint32_t reg_writes = 0;
    uint32_t reg_reads = 0;
    uint32_t exec_cs_count = 0;
    uint32_t exec_cs_indirect_count = 0;
    uint32_t cp_blit_count = 0;
    uint32_t cp_m2m_count = 0;
    uint32_t cp_reg_to_mem_count = 0;
    uint32_t cp_event_write7_count = 0;
    bool saw_load_state6_indirect = false;
    bool saw_always_on_a8xx = false;
    bool saw_always_on_a6xx = false;
    bool saw_ccu_cache_cntl_sysmem = false;
    bool saw_sp_ps_wave_cntl_zero = false;
    bool saw_sp_update_cntl_cs = false;
    bool saw_bindless_invalidate = false;
    bool saw_gras_a2d_8500 = false;
    bool saw_gras_a2d_8400 = false;
    bool saw_sp_cs_base = false;
    uint32_t sp_cs_base_writes = 0;
    bool saw_tiled63_wxyz_bug = false;
};

ScanStats scan_a830_ib_stream(const uint32_t *words, uint32_t word_count) {
    ScanStats st{};
    uint32_t i = 0;
    while (i < word_count) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t cnt = hdr & 0x7Fu;
            const uint32_t cnt_parity = (hdr >> 7u) & 1u;
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            const uint32_t base_parity = (hdr >> 27u) & 1u;
            assert(odd_parity_ok(cnt | (cnt_parity << 7u)));
            assert(odd_parity_ok(base | (base_parity << 18u)));
            assert(i + 1u + cnt <= word_count);
            st.pkt4_count += 1u;
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t reg = base + k;
                const uint32_t val = words[i + 1u + k];
                assert(!nm::pm4::a830::is_reg_write_protected(reg));
                st.reg_writes += 1u;
                if (reg == 0x88e5u && val == nm::pm4::a830::kSysmemRbCcuCacheCntl) {
                    st.saw_ccu_cache_cntl_sysmem = true;
                }
                if (reg == 0xa9c6u && val == 0u) {
                    st.saw_sp_ps_wave_cntl_zero = true;
                }
                if (reg == 0xa9c0u && val == 1u) {
                    st.saw_bindless_invalidate = true;
                }
                if (reg == 0x8500u) {
                    st.saw_gras_a2d_8500 = true;
                }
                if (reg == 0x8400u) {
                    st.saw_gras_a2d_8400 = true;
                }
                if (reg == REG_A6XX_SP_CS_BASE) {
                    st.saw_sp_cs_base = true;
                    st.sp_cs_base_writes += 1u;
                }
                if (reg == REG_A6XX_RB_A2D_DEST_BUFFER_INFO) {
                    const uint32_t tile = (val >> 8u) & 3u;
                    const uint32_t swap = (val >> 10u) & 3u;
                    if (tile == TILE6_3 && swap == WXYZ) {
                        st.saw_tiled63_wxyz_bug = true;
                    }
                }
            }
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t cnt = hdr & 0x7FFFu;
            const uint32_t cnt_parity = (hdr >> 15u) & 1u;
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t op_parity = (hdr >> 23u) & 1u;
            assert(odd_parity_ok(cnt | (cnt_parity << 15u)));
            assert(odd_parity_ok(op | (op_parity << 7u)));
            assert(i + 1u + cnt <= word_count);
            st.pkt7_count += 1u;
            if (op == CP_CONTEXT_REG_BUNCH) {
                assert((cnt & 1u) == 0u);
                for (uint32_t k = 0; k < cnt; k += 2u) {
                    const uint32_t reg = words[i + 1u + k];
                    const uint32_t val = words[i + 2u + k];
                    assert(!nm::pm4::a830::is_reg_write_protected(reg));
                    st.reg_writes += 1u;
                    if (reg == 0x88e5u && val == nm::pm4::a830::kSysmemRbCcuCacheCntl) {
                        st.saw_ccu_cache_cntl_sysmem = true;
                    }
                    if (reg == 0xa9c6u && val == 0u) {
                        st.saw_sp_ps_wave_cntl_zero = true;
                    }
                    if (reg == SP_UPDATE_CNTL(A8XX, .cs_state = true).reg &&
                        val == static_cast<uint32_t>(SP_UPDATE_CNTL(A8XX, .cs_state = true).value)) {
                        st.saw_sp_update_cntl_cs = true;
                    }
                    if (reg == REG_A6XX_SP_CS_BASE) {
                        st.saw_sp_cs_base = true;
                        st.sp_cs_base_writes += 1u;
                    }
                }
            } else if (op == CP_REG_TO_MEM) {
                assert(cnt >= 3u);
                const uint32_t w0 = words[i + 1u];
                const uint32_t reg = w0 & 0x3FFFFu;
                const uint32_t rcnt_raw = (w0 >> 18u) & 0xFFFu;
                const uint32_t rcnt = rcnt_raw ? rcnt_raw : 1u;
                for (uint32_t k = 0; k < rcnt; ++k) {
                    assert(!nm::pm4::a830::is_reg_read_protected(reg + k));
                    st.reg_reads += 1u;
                }
                if (reg == REG_A8XX_CP_ALWAYS_ON_COUNTER) st.saw_always_on_a8xx = true;
                if (reg == REG_A6XX_CP_ALWAYS_ON_COUNTER) st.saw_always_on_a6xx = true;
                st.cp_reg_to_mem_count += 1u;
            } else if (op == CP_EXEC_CS) {
                st.exec_cs_count += 1u;
            } else if (op == CP_EXEC_CS_INDIRECT) {
                st.exec_cs_indirect_count += 1u;
            } else if (op == CP_BLIT) {
                st.cp_blit_count += 1u;
            } else if (op == CP_MEM_TO_MEM) {
                st.cp_m2m_count += 1u;
            } else if (op == CP_EVENT_WRITE7) {
                st.cp_event_write7_count += 1u;
            } else if (op == CP_LOAD_STATE6_FRAG && cnt >= 3u) {
                const uint32_t ls0 = words[i + 1u];
                const uint32_t src =
                    (ls0 & CP_LOAD_STATE6_0_STATE_SRC__MASK) >> CP_LOAD_STATE6_0_STATE_SRC__SHIFT;
                if (src == SS6_INDIRECT) {
                    st.saw_load_state6_indirect = true;
                }
            }
            i += 1u + cnt;
        } else {
            assert(!"Unexpected PM4 packet type in A830 IB stream");
        }
    }
    assert(i == word_count);
    return st;
}

bool last_reg_val(const uint32_t *words, uint32_t word_count, uint32_t target_reg, uint32_t *out) {
    bool found = false;
    for (uint32_t i = 0; i < word_count;) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t cnt = hdr & 0x7Fu;
            const uint32_t base = (hdr >> 8u) & 0x3FFFFu;
            for (uint32_t k = 0; k < cnt; ++k) {
                if (base + k == target_reg) {
                    *out = words[i + 1u + k];
                    found = true;
                }
            }
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t cnt = hdr & 0x7FFFu;
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0; k + 1u < cnt; k += 2u) {
                    if (words[i + 1u + k] == target_reg) {
                        *out = words[i + 2u + k];
                        found = true;
                    }
                }
            }
            i += 1u + cnt;
        } else {
            break;
        }
    }
    return found;
}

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
    hdr.backend_kind = NM_BACKEND_XNU_ADRENO;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = as_gen;
    hdr.batch_id = 830;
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

    const uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}

void append_payload(std::vector<uint8_t> &payload, const void *data, size_t len,
                    uint32_t *out_off, uint32_t *out_len) {
    while ((payload.size() & 3u) != 0u) payload.push_back(0u);
    *out_off = static_cast<uint32_t>(payload.size());
    *out_len = static_cast<uint32_t>(len);
    const auto *p = static_cast<const uint8_t *>(data);
    payload.insert(payload.end(), p, p + len);
}

void test_cp_protect_and_pvtmem_helpers() {
    size_t count = 0;
    const auto *ranges = nm::pm4::a830::cp_protect_ranges(&count);
    assert(ranges != nullptr && count == 48u);

    // A8XX_CP_ALWAYS_ON_COUNTER (0x08e7..0x08e8): read-only (not readable-protected, write-protected).
    assert(nm::pm4::a830::is_reg_write_protected(REG_A8XX_CP_ALWAYS_ON_COUNTER));
    assert(!nm::pm4::a830::is_reg_read_protected(REG_A8XX_CP_ALWAYS_ON_COUNTER));
    assert(!nm::pm4::a830::is_reg_read_protected(REG_A8XX_CP_ALWAYS_ON_COUNTER + 1u));

    // Legacy A6XX/A7XX CP_ALWAYS_ON_COUNTER (0x0980): NO ACCESS on A830!
    assert(nm::pm4::a830::is_reg_write_protected(REG_A6XX_CP_ALWAYS_ON_COUNTER));
    assert(nm::pm4::a830::is_reg_read_protected(REG_A6XX_CP_ALWAYS_ON_COUNTER));

    // A8XX GRAS A2D regs (0x8500..0x8508) are writable; 0x8600..0x87ff are NO ACCESS.
    for (uint32_t r = 0x8500u; r <= 0x8508u; ++r) {
        assert(!nm::pm4::a830::is_reg_write_protected(r));
    }
    assert(nm::pm4::a830::is_reg_write_protected(0x8600u));
    assert(nm::pm4::a830::is_reg_read_protected(0x8600u));

    // QCTDD10982019 (a8xx_gen1): per-wave doubles per-SP pvtmem size.
    assert(nm::pm4::a830::min_pvtmem_per_sp_bytes(0u, false) == 0u);
    assert(nm::pm4::a830::min_pvtmem_per_sp_bytes(512u, false) == 2097152u);  // 2 MiB
    assert(nm::pm4::a830::min_pvtmem_per_sp_bytes(512u, true) == 4194304u);   // 4 MiB (2x)
    assert(nm::pm4::a830::min_pvtmem_per_sp_bytes(1024u, false) == 4194304u); // 4 MiB
    assert(nm::pm4::a830::min_pvtmem_per_sp_bytes(1024u, true) == 8388608u);  // 8 MiB (2x -> 48 MiB across 6 SPs)
    std::printf("PASS: test_cp_protect_and_pvtmem_helpers\n");
}

void test_full_compute_and_blit(const char *rd_out_path) {
    constexpr uint64_t kGen = 42ULL;
    std::vector<NmResourceDescriptor> ress;
    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    std::vector<uint8_t> payload;

    constexpr uint64_t kShaderVa = 0x100100000ULL;
    constexpr uint64_t kPvtmemVa = 0x104000000ULL;
    constexpr uint64_t kPvtmemSize = 48ULL * 1024ULL * 1024ULL; // 6 SPs * 8 MiB
    constexpr uint64_t kBindless0Va = 0x100200000ULL;
    constexpr uint64_t kBindless1Va = 0x100210000ULL;
    constexpr uint64_t kIndirectVa = 0x100220000ULL;
    constexpr uint64_t kIndirectUnalignedVa = 0x100220004ULL;
    constexpr uint64_t kScratchVa = 0x100230000ULL;
    constexpr uint64_t kBufAVa = 0x100300000ULL;
    constexpr uint64_t kBufBVa = 0x100400000ULL;
    constexpr uint64_t kTexRgba8Va = 0x100500000ULL;
    constexpr uint64_t kTexRgba16fVa = 0x100600000ULL;
    constexpr uint64_t kTexBgraTiledVa = 0x100700000ULL;
    constexpr uint64_t kTexBc7SrcVa = 0x100800000ULL;
    constexpr uint64_t kTexBc7DstVa = 0x100900000ULL;
    constexpr uint64_t kTexMipVa = 0x100A00000ULL;
    constexpr uint64_t kEventVa = 0x100B00000ULL;
    constexpr uint64_t kTsVa = 0x100B01000ULL;

    ress.push_back(make_res(1, NM_RES_BUFFER, kShaderVa, 4096, kGen));
    ress.push_back(make_res(2, NM_RES_BUFFER, kPvtmemVa, kPvtmemSize, kGen));
    ress.push_back(make_res(3, NM_RES_BUFFER, kBindless0Va, 4096, kGen));
    ress.push_back(make_res(4, NM_RES_BUFFER, kBindless1Va, 4096, kGen));
    ress.push_back(make_res(5, NM_RES_BUFFER, kIndirectVa, 4096, kGen));
    ress.push_back(make_res(6, NM_RES_BUFFER, kScratchVa, 4096, kGen));
    ress.push_back(make_res(7, NM_RES_BUFFER, kBufAVa, 65536, kGen));
    ress.push_back(make_res(8, NM_RES_BUFFER, kBufBVa, 65536, kGen));
    ress.push_back(make_res(9, NM_RES_TEXTURE_2D, kTexRgba8Va, 65536, kGen,
                            NM_FMT_RGBA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR));
    ress.push_back(make_res(10, NM_RES_TEXTURE_2D, kTexRgba16fVa, 65536, kGen,
                            NM_FMT_RGBA16_FLOAT, 64, 64, 512, NM_LAYOUT_LINEAR));
    ress.push_back(make_res(11, NM_RES_TEXTURE_2D, kTexBgraTiledVa, 65536, kGen,
                            NM_FMT_BGRA8_UNORM, 64, 64, 256, NM_LAYOUT_TILED_6_3));
    ress.push_back(make_res(12, NM_RES_TEXTURE_2D, kTexBc7SrcVa, 65536, kGen,
                            NM_FMT_BC7_RGBA_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR));
    ress.push_back(make_res(13, NM_RES_TEXTURE_2D, kTexBc7DstVa, 65536, kGen,
                            NM_FMT_BC7_RGBA_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR));
    ress.push_back(make_res(14, NM_RES_TEXTURE_2D, kTexMipVa, 65536, kGen,
                            NM_FMT_RGBA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR));
    ress.push_back(make_res(15, NM_RES_BUFFER, kEventVa, 4096, kGen));
    ress.push_back(make_res(16, NM_RES_BUFFER, kTsVa, 4096, kGen));

    // 1. Set compute bindless slots 0 and 1
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_COMPUTE_BINDLESS;
        c.resource_start = 2;
        c.resource_count = 1;
        c.inline_args[0] = 0;
        c.inline_args[1] = kBindless0Va;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_COMPUTE_BINDLESS;
        c.resource_start = 3;
        c.resource_count = 1;
        c.inline_args[0] = 1;
        c.inline_args[1] = kBindless1Va;
        cmds.push_back(c);
    }

    // 2. Bind compute pipeline with QCTDD10982019 per-wave pvtmem
    {
        NmComputePipelineReflection refl{};
        refl.instrlen = 4;
        refl.shared_size_bytes = 4096;
        refl.flags = NM_CS_REFLECT_EARLY_PREAMBLE | NM_CS_REFLECT_BINDLESS_TEX |
                     NM_CS_REFLECT_BINDLESS_SAMP | NM_CS_REFLECT_BINDLESS_UAV |
                     NM_CS_REFLECT_BINDLESS_UBO | NM_CS_REFLECT_WI_TILED |
                     NM_CS_REFLECT_PVT_PER_WAVE;
        refl.local_id_regid = 0;
        refl.linear_local_id_regid = 4;
        refl.wgid_constid = 0xC0;
        refl.wgsize_constid = 0xC4;
        refl.wgoffset_constid = 0xFC;
        refl.wg_tile_width = 4;
        refl.wg_tile_height = 4;
        refl.ntex_nsamp_nuav = 1u | (1u << 8u) | (2u << 16u);
        refl.pvtmem_va = kPvtmemVa;
        refl.pvtmem_size_per_item = 1024u;
        refl.pvtmem_hw_stack_size = 0u;
        refl.pvtmem_total_size = 8u * 1024u * 1024u; // 2x QCTDD10982019 per SP
        refl.pvtmem_stack_offset = 8u * 1024u * 1024u;

        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        c.resource_start = 0;
        c.resource_count = 2;
        c.inline_args[0] = kShaderVa;
        c.inline_args[1] = 16; // constlen_vec4s
        c.inline_args[2] = 8;  // full_regs
        c.inline_args[3] = 4;  // half_regs
        c.inline_args[4] = 2;  // branchstack
        append_payload(payload, &refl, sizeof(refl), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // 2b. Compute-stage (SB6_CS_SHADER = 5) immediate constants + embedded constant-data UBO
    {
        const uint32_t imm[4] = {0x3E003800u, 0x3F800000u, 0x40000000u, 0x0u};
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        c.inline_args[0] = 5u; // SB6_CS_SHADER
        c.inline_args[1] = 4u; // dst_off_vec4s
        append_payload(payload, imm, sizeof(imm), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);

        NmCommandRecord u{};
        u.opcode = NM_CMD_SET_SHADER_UBO;
        u.resource_start = 0;
        u.resource_count = 1;
        u.inline_args[0] = 5u; // SB6_CS_SHADER
        u.inline_args[1] = 0u; // ubo_idx
        u.inline_args[2] = kShaderVa + 256u;
        u.inline_args[3] = 64u;
        cmds.push_back(u);
    }

    // 3. Direct compute dispatch with inline push constants
    {
        const uint32_t push_consts[8] = {1u, 2u, 3u, 4u, 0x3F800000u, 0x40000000u, 0x40400000u, 0x40800000u};
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE;
        c.resource_start = 6;
        c.resource_count = 2;
        c.inline_args[0] = 64ULL | (1ULL << 32u);    // gx=64, gy=1
        c.inline_args[1] = 1ULL;                     // gz=1, raw_llx=0, raw_lly=0
        c.inline_args[2] = 64ULL | (1ULL << 32u);    // lx=64, ly=1
        c.inline_args[3] = 1ULL;                     // lz=1, raw_llz=0
        c.inline_args[4] = kBindless0Va;
        append_payload(payload, push_consts, sizeof(push_consts), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // 4. Indirect compute dispatch (16B aligned + unaligned scratch copy)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        c.resource_start = 4;
        c.resource_count = 2;
        c.inline_args[0] = kIndirectVa;
        c.inline_args[1] = 64ULL | (1ULL << 32u);
        c.inline_args[2] = 1ULL;
        c.inline_args[3] = 0ULL;
        c.inline_args[4] = kScratchVa;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE_INDIRECT;
        c.resource_start = 4;
        c.resource_count = 2;
        c.inline_args[0] = kIndirectUnalignedVa;
        c.inline_args[1] = 32ULL | (2ULL << 32u);
        c.inline_args[2] = 1ULL;
        c.inline_args[3] = 0ULL;
        c.inline_args[4] = kScratchVa;
        cmds.push_back(c);
    }

    // 5. Barrier
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BARRIER;
        c.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        cmds.push_back(c);
    }

    // 6. Buffer fills: small (<512B CP_MEM_WRITE), large (4096B A2D), unaligned (17B A2D)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_FILL_BUFFER;
        c.resource_start = 6;
        c.resource_count = 1;
        c.inline_args[0] = kBufAVa;
        c.inline_args[1] = 64;
        c.inline_args[2] = 0xDEADBEEFu;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_FILL_BUFFER;
        c.resource_start = 6;
        c.resource_count = 1;
        c.inline_args[0] = kBufAVa;
        c.inline_args[1] = 4096;
        c.inline_args[2] = 0xCAFEBABEu;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_FILL_BUFFER;
        c.resource_start = 6;
        c.resource_count = 1;
        c.inline_args[0] = kBufAVa + 3u;
        c.inline_args[1] = 17;
        c.inline_args[2] = 0x5Au;
        cmds.push_back(c);
    }

    // 7. Buffer copies: small M2M, large 64B-aligned A2D, unaligned 1B A2D
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_BUFFER;
        c.resource_start = 6;
        c.resource_count = 2;
        c.inline_args[0] = kBufAVa;
        c.inline_args[1] = kBufBVa;
        c.inline_args[2] = 128;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_BUFFER;
        c.resource_start = 6;
        c.resource_count = 2;
        c.inline_args[0] = kBufAVa;
        c.inline_args[1] = kBufBVa;
        c.inline_args[2] = 8192;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_BUFFER;
        c.resource_start = 6;
        c.resource_count = 2;
        c.inline_args[0] = kBufAVa + 1u;
        c.inline_args[1] = kBufBVa + 5u;
        c.inline_args[2] = 33;
        cmds.push_back(c);
    }

    // 8. Texture clear: Linear RGBA8 + Tiled63 BGRA8 (verifies TILE6_3 -> WZYX invariant)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.resource_start = 8;
        c.resource_count = 1;
        c.inline_args[0] = kTexRgba8Va;
        c.inline_args[1] = 64ULL | (64ULL << 32u);
        c.inline_args[2] = 256ULL | (static_cast<uint64_t>(NM_FMT_RGBA8_UNORM) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        c.inline_args[3] = 0x3F800000ULL | (0x3F000000ULL << 32u);
        c.inline_args[4] = 0x3E800000ULL | (0x3F800000ULL << 32u);
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.resource_start = 10;
        c.resource_count = 1;
        c.inline_args[0] = kTexBgraTiledVa;
        c.inline_args[1] = 64ULL | (64ULL << 32u);
        c.inline_args[2] = 256ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_TILED_6_3) << 48u);
        c.inline_args[3] = 0x3F800000ULL;
        c.inline_args[4] = 0x3F800000ULL << 32u;
        cmds.push_back(c);
    }

    // 9. Texture copy: RGBA8 -> RGBA16F format conversion + BC7 raw block copy
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.resource_start = 8;
        c.resource_count = 2;
        c.inline_args[0] = kTexRgba8Va;
        c.inline_args[1] = kTexRgba16fVa;
        c.inline_args[2] = 64ULL | (64ULL << 32u);
        c.inline_args[3] = 256ULL | (512ULL << 32u);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_RGBA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_RGBA16_FLOAT) << 16u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.resource_start = 11;
        c.resource_count = 2;
        c.inline_args[0] = kTexBc7SrcVa;
        c.inline_args[1] = kTexBc7DstVa;
        c.inline_args[2] = 64ULL | (64ULL << 32u);
        c.inline_args[3] = 256ULL | (256ULL << 32u);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BC7_RGBA_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BC7_RGBA_UNORM) << 16u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        cmds.push_back(c);
    }

    // 10. Buffer <-> Texture copies: 64B-aligned A2D + 4B-aligned M2M fallback
    {
        NmBufferTextureCopyPayload cp{};
        cp.buf_va = kBufAVa;
        cp.tex_va = kTexRgba8Va;
        cp.buf_bytes_per_row = 256;
        cp.tex_bytes_per_row = 256;
        cp.tex_width = 64;
        cp.tex_height = 64;
        cp.origin_x = 0;
        cp.origin_y = 0;
        cp.copy_width = 32;
        cp.copy_height = 32;
        cp.pixel_format = NM_FMT_RGBA8_UNORM;
        cp.tex_layout = NM_LAYOUT_LINEAR;

        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
        c.resource_start = 6;
        c.resource_count = 3;
        append_payload(payload, &cp, sizeof(cp), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }
    {
        NmBufferTextureCopyPayload cp{};
        cp.buf_va = kBufBVa + 4u; // non-64B aligned -> M2M fallback
        cp.tex_va = kTexRgba8Va;
        cp.buf_bytes_per_row = 64;
        cp.tex_bytes_per_row = 256;
        cp.tex_width = 64;
        cp.tex_height = 64;
        cp.origin_x = 4;
        cp.origin_y = 2;
        cp.copy_width = 8;
        cp.copy_height = 4;
        cp.pixel_format = NM_FMT_RGBA8_UNORM;
        cp.tex_layout = NM_LAYOUT_LINEAR;

        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER;
        c.resource_start = 7;
        c.resource_count = 2;
        append_payload(payload, &cp, sizeof(cp), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // 11. Bilinear mipmap generation (64x64 -> 32x32 -> 16x16)
    {
        NmMipmapGenPayload mp{};
        mp.base_va = kTexMipVa;
        mp.width0 = 64;
        mp.height0 = 64;
        mp.pixel_format = NM_FMT_RGBA8_UNORM;
        mp.layout = NM_LAYOUT_LINEAR;
        mp.mip_levels = 3;
        mp.array_layers = 1;
        mp.pitch0 = 256;

        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
        c.resource_start = 13;
        c.resource_count = 1;
        append_payload(payload, &mp, sizeof(mp), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // 12. GPU event signal + wait + A8XX timestamp
    {
        NmCommandRecord sig{};
        sig.opcode = NM_CMD_SIGNAL_FENCE;
        sig.resource_start = 14;
        sig.resource_count = 1;
        sig.inline_args[0] = kEventVa;
        sig.inline_args[1] = 0x1234u;
        cmds.push_back(sig);

        NmCommandRecord wait{};
        wait.opcode = NM_CMD_WAIT_FENCE;
        wait.resource_start = 14;
        wait.resource_count = 1;
        wait.inline_args[0] = kEventVa;
        wait.inline_args[1] = 0x1234u;
        wait.inline_args[2] = 1ULL; // gpu_poll
        cmds.push_back(wait);

        NmCommandRecord ts{};
        ts.opcode = NM_CMD_WRITE_TIMESTAMP;
        ts.resource_start = 15;
        ts.resource_count = 1;
        ts.inline_args[0] = kTsVa;
        cmds.push_back(ts);
    }

    const auto batch = build_batch(kGen, cmds, ress, rels, {}, payload);
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    NmPm4SegmentedResult res{};
    const NmEmitStatus st = nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res);
    if (st != NM_EMIT_OK) {
        char site[128] = {};
        uint32_t fail_ci = 0, fail_op = 0;
        nm_pm4_a740_take_last_failure(site, sizeof(site), &fail_ci, &fail_op);
        std::fprintf(stderr, "test_full_compute_and_blit failed: st=%d ci=%u op=%u site=%s\n",
                     static_cast<int>(st), fail_ci, fail_op, site);
    }
    assert(st == NM_EMIT_OK);
    assert(res.segment_count >= 1u);
    assert(res.word_count > 100u);

    // Scan every segment for CP_PROTECT cleanliness and key A8XX invariants.
    ScanStats total{};
    for (uint32_t s = 0; s < res.segment_count; ++s) {
        const auto &seg = res.segments[s];
        const ScanStats ss = scan_a830_ib_stream(res.words + seg.word_offset, seg.word_count);
        total.pkt4_count += ss.pkt4_count;
        total.pkt7_count += ss.pkt7_count;
        total.reg_writes += ss.reg_writes;
        total.reg_reads += ss.reg_reads;
        total.exec_cs_count += ss.exec_cs_count;
        total.exec_cs_indirect_count += ss.exec_cs_indirect_count;
        total.cp_blit_count += ss.cp_blit_count;
        total.cp_m2m_count += ss.cp_m2m_count;
        total.cp_reg_to_mem_count += ss.cp_reg_to_mem_count;
        total.cp_event_write7_count += ss.cp_event_write7_count;
        total.saw_load_state6_indirect |= ss.saw_load_state6_indirect;
        total.saw_always_on_a8xx |= ss.saw_always_on_a8xx;
        total.saw_always_on_a6xx |= ss.saw_always_on_a6xx;
        total.saw_ccu_cache_cntl_sysmem |= ss.saw_ccu_cache_cntl_sysmem;
        total.saw_sp_ps_wave_cntl_zero |= ss.saw_sp_ps_wave_cntl_zero;
        total.saw_sp_update_cntl_cs |= ss.saw_sp_update_cntl_cs;
        total.saw_bindless_invalidate |= ss.saw_bindless_invalidate;
        total.saw_gras_a2d_8500 |= ss.saw_gras_a2d_8500;
        total.saw_gras_a2d_8400 |= ss.saw_gras_a2d_8400;
        total.saw_sp_cs_base |= ss.saw_sp_cs_base;
        total.sp_cs_base_writes += ss.sp_cs_base_writes;
        total.saw_tiled63_wxyz_bug |= ss.saw_tiled63_wxyz_bug;
    }

    assert(total.saw_ccu_cache_cntl_sysmem);
    assert(total.saw_sp_ps_wave_cntl_zero);
    assert(total.saw_sp_update_cntl_cs);
    assert(total.saw_bindless_invalidate);
    assert(total.saw_gras_a2d_8500);
    assert(!total.saw_gras_a2d_8400); // A6XX/A7XX 0x8400 must NEVER be emitted on A830!
    assert(total.saw_always_on_a8xx);
    assert(!total.saw_always_on_a6xx); // A6XX/A7XX 0x0980 is NO ACCESS on A830!
    assert(total.saw_load_state6_indirect);
    assert(!total.saw_tiled63_wxyz_bug);
    assert(total.exec_cs_count == 1u);
    assert(total.exec_cs_indirect_count == 2u);
    assert(total.cp_blit_count >= 9u);
    assert(total.cp_m2m_count >= 4u);
    assert(total.cp_reg_to_mem_count == 1u);

    // Verify THREAD128 programmed in SP_CS_CNTL_0, SP_CS_WGE_CNTL, SP_CS_WIE_CNTL_1.
    uint32_t v = 0;
    assert(last_reg_val(res.words, res.word_count, REG_A6XX_SP_CS_CNTL_0, &v));
    assert(((v & A6XX_SP_CS_CNTL_0_THREADSIZE__MASK) >> A6XX_SP_CS_CNTL_0_THREADSIZE__SHIFT) == THREAD128);
    assert(last_reg_val(res.words, res.word_count, REG_A7XX_SP_CS_WGE_CNTL, &v));
    assert(((v & A7XX_SP_CS_WGE_CNTL_THREADSIZE__MASK) >> A7XX_SP_CS_WGE_CNTL_THREADSIZE__SHIFT) == THREAD128);
    assert(last_reg_val(res.words, res.word_count, REG_A7XX_SP_CS_WIE_CNTL_1, &v));
    assert(((v & A7XX_SP_CS_WIE_CNTL_1_THREADSIZE__MASK) >> A7XX_SP_CS_WIE_CNTL_1_THREADSIZE__SHIFT) == THREAD128);
    assert(last_reg_val(res.words, res.word_count, REG_A6XX_SP_CS_PVT_MEM_SIZE, &v));
    assert((v & A6XX_SP_CS_PVT_MEM_SIZE_PERWAVEMEMLAYOUT) != 0u);

    // Verify .rd serialization contains RD_CHIP_ID = 0x44050001.
    nm::pm4::SegmentedBatch sb{};
    sb.words.assign(res.words, res.words + res.word_count);
    sb.segments.assign(res.segments, res.segments + res.segment_count);
    std::vector<uint8_t> rd_bytes;
    assert(nm::pm4::a830::serialize_segmented_batch_to_rd(sb, 0x101000000ULL, rd_bytes) == NM_EMIT_OK);
    assert(rd_bytes.size() >= 16u);
    uint32_t rd_type = 0, rd_size = 0;
    uint64_t rd_chip = 0;
    std::memcpy(&rd_type, rd_bytes.data(), 4);
    std::memcpy(&rd_size, rd_bytes.data() + 4, 4);
    std::memcpy(&rd_chip, rd_bytes.data() + 8, 8);
    assert(rd_type == 14u && rd_size == 8u && rd_chip == NM_ADRENO830_CHIP_ID);

    if (rd_out_path && rd_out_path[0] != '\0') {
        assert(nm_pm4_a830_write_rd(&res, 0x101000000ULL, rd_out_path) == NM_EMIT_OK);
    }

    nm_pm4_a740_result_free(&res);
    std::printf("PASS: test_full_compute_and_blit (%u pkt4, %u pkt7, %u reg_writes, %u blits, 0 CP_PROTECT violations)\n",
                total.pkt4_count, total.pkt7_count, total.reg_writes, total.cp_blit_count);
}

void test_auto_segmentation_state_restore(const char *rd_split_path) {
    constexpr uint64_t kGen = 7ULL;
    constexpr uint64_t kShaderVa = 0x102000000ULL;
    constexpr uint64_t kBl0Va = 0x102100000ULL;
    constexpr uint64_t kBl1Va = 0x102200000ULL;

    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_BUFFER, kShaderVa, 4096, kGen),
        make_res(2, NM_RES_BUFFER, kBl0Va, 4096, kGen),
        make_res(3, NM_RES_BUFFER, kBl1Va, 4096, kGen),
    };
    std::vector<NmCommandRecord> cmds;

    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_COMPUTE_BINDLESS;
        c.resource_start = 1;
        c.resource_count = 1;
        c.inline_args[0] = 0;
        c.inline_args[1] = kBl0Va;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_COMPUTE_BINDLESS;
        c.resource_start = 2;
        c.resource_count = 1;
        c.inline_args[0] = 1;
        c.inline_args[1] = kBl1Va;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        c.resource_start = 0;
        c.resource_count = 1;
        c.inline_args[0] = kShaderVa;
        c.inline_args[1] = 8;
        c.inline_args[2] = 4;
        c.inline_args[3] = 2;
        c.inline_args[4] = 1;
        cmds.push_back(c);
    }
    for (int k = 0; k < 6; ++k) {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE;
        c.inline_args[0] = 8ULL | (1ULL << 32u);
        c.inline_args[1] = 1ULL;
        c.inline_args[2] = 64ULL | (1ULL << 32u);
        c.inline_args[3] = 1ULL;
        cmds.push_back(c);
    }

    const auto batch = build_batch(kGen, cmds, ress, {}, {}, {});
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    cfg.max_dwords_per_ib = 220;
    cfg.max_segments = 16;

    NmPm4SegmentedResult res{};
    assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) == NM_EMIT_OK);
    assert(res.segment_count >= 2u);

    uint32_t total_exec = 0;
    uint32_t total_sp_cs_base = 0;
    for (uint32_t s = 0; s < res.segment_count; ++s) {
        const auto &seg = res.segments[s];
        const ScanStats ss = scan_a830_ib_stream(res.words + seg.word_offset, seg.word_count);
        assert(ss.saw_sp_cs_base);
        total_sp_cs_base += ss.sp_cs_base_writes;
        total_exec += ss.exec_cs_count;
        if (s > 0) {
            assert((seg.flags & NM_IB_SEG_HAS_PRE_BARRIER) != 0u);
            assert((seg.flags & NM_IB_SEG_REQUIRES_STATE_RESTORE) != 0u);
            assert(ss.saw_bindless_invalidate);
        }
    }
    assert(total_exec == 6u);
    assert(total_sp_cs_base >= res.segment_count);

    if (rd_split_path && rd_split_path[0] != '\0') {
        assert(nm_pm4_a830_write_rd(&res, 0x103000000ULL, rd_split_path) == NM_EMIT_OK);
    }
    const uint32_t seg_count = res.segment_count;
    nm_pm4_a740_result_free(&res);
    std::printf("PASS: test_auto_segmentation_state_restore (%u segments, %u dispatches restored)\n",
                seg_count, total_exec);
}

void test_qctdd10982019_pvtmem_validation() {
    constexpr uint64_t kGen = 9ULL;
    constexpr uint64_t kShaderVa = 0x104000000ULL;
    constexpr uint64_t kPvtVa = 0x108000000ULL;

    auto run_pvt = [&](bool per_wave, uint32_t per_item, uint32_t per_sp_total, uint64_t bo_bytes) {
        std::vector<NmResourceDescriptor> ress = {
            make_res(1, NM_RES_BUFFER, kShaderVa, 4096, kGen),
            make_res(2, NM_RES_BUFFER, kPvtVa, bo_bytes, kGen),
        };
        NmComputePipelineReflection refl{};
        refl.instrlen = 2;
        refl.flags = per_wave ? NM_CS_REFLECT_PVT_PER_WAVE : 0u;
        refl.local_id_regid = 0xFC;
        refl.linear_local_id_regid = 0xFC;
        refl.wgid_constid = 0xFC;
        refl.wgsize_constid = 0xFC;
        refl.wgoffset_constid = 0xFC;
        refl.pvtmem_va = kPvtVa;
        refl.pvtmem_size_per_item = per_item;
        refl.pvtmem_total_size = per_sp_total;
        refl.pvtmem_stack_offset = per_sp_total;

        std::vector<uint8_t> payload;
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        c.resource_start = 0;
        c.resource_count = 2;
        c.inline_args[0] = kShaderVa;
        c.inline_args[1] = 4;
        c.inline_args[2] = 4;
        c.inline_args[3] = 0;
        c.inline_args[4] = 1;
        append_payload(payload, &refl, sizeof(refl), &c.payload_offset, &c.payload_bytes);

        const auto batch = build_batch(kGen, {c}, ress, {}, {}, payload);
        NmPm4EmitConfig cfg{};
        cfg.chip_id = NM_ADRENO830_CHIP_ID;
        NmPm4SegmentedResult res{};
        const NmEmitStatus st = nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res);
        nm_pm4_a740_result_free(&res);
        return st;
    };

    // Per-wave 1024 B/item requires 2 * 4 MiB = 8 MiB per SP -> 48 MiB BO.
    assert(run_pvt(true, 1024u, 4u * 1024u * 1024u, 48ULL * 1024ULL * 1024ULL) == NM_EMIT_ERR_BOUNDS_OVERFLOW);
    assert(run_pvt(true, 1024u, 8u * 1024u * 1024u, 24ULL * 1024ULL * 1024ULL) == NM_EMIT_ERR_BOUNDS_OVERFLOW);
    assert(run_pvt(true, 1024u, 8u * 1024u * 1024u, 48ULL * 1024ULL * 1024ULL) == NM_EMIT_OK);

    // Per-fiber 1024 B/item requires 4 MiB per SP -> 24 MiB BO.
    assert(run_pvt(false, 1024u, 4u * 1024u * 1024u, 24ULL * 1024ULL * 1024ULL) == NM_EMIT_OK);
    assert(run_pvt(false, 1024u, 4u * 1024u * 1024u, 20ULL * 1024ULL * 1024ULL) == NM_EMIT_ERR_BOUNDS_OVERFLOW);
    std::printf("PASS: test_qctdd10982019_pvtmem_validation\n");
}

void test_contract7_and_negative_validation() {
    constexpr uint64_t kGen = 11ULL;
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;

    // Every Phase 3-5 opcode must be explicitly rejected with NM_EMIT_ERR_UNSUPPORTED_FEATURE.
    const uint16_t rejected_opcodes[] = {
        NM_CMD_BEGIN_PASS,
        NM_CMD_END_PASS,
        NM_CMD_DRAW_PRIMITIVES,
        NM_CMD_DRAW_INDEXED_PRIMITIVES,
        NM_CMD_BIND_RENDER_PIPELINE,
        NM_CMD_SET_VIEWPORT_SCISSOR,
        NM_CMD_SET_VERTEX_BUFFERS,
        NM_CMD_SET_DEPTH_STENCIL_STATE,
        NM_CMD_SET_BLEND_COLOR,
        NM_CMD_SET_GRAPHICS_CONSTANTS, // stage=0 (VS) rejected; stage=5 (CS) tested above
        NM_CMD_SET_GRAPHICS_BINDLESS,
        NM_CMD_SET_SHADER_UBO,         // stage=0 (VS) rejected; stage=5 (CS) tested above
        NM_CMD_PRESENT_SCANOUT,
        NM_CMD_SET_FS_PREFETCH,
        NM_CMD_DRAW_PRIMITIVES_INDIRECT,
        NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT,
        NM_CMD_SET_DEPTH_BIAS,
        NM_CMD_SET_VISIBILITY_RESULT,
    };
    for (uint16_t op : rejected_opcodes) {
        NmCommandRecord c{};
        c.opcode = op;
        const auto batch = build_batch(kGen, {c}, {}, {}, {}, {});
        NmPm4SegmentedResult res{};
        const NmEmitStatus st = nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res);
        assert(st == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        nm_pm4_a740_result_free(&res);
    }

    // UBWC_4 surfaces must be rejected in Phase 2 (UBWC 5.0 is Phase 4).
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.inline_args[0] = 0x100500000ULL;
        c.inline_args[1] = 64ULL | (64ULL << 32u);
        c.inline_args[2] = 256ULL | (static_cast<uint64_t>(NM_FMT_RGBA8_UNORM) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48u);
        const auto batch = build_batch(kGen, {c}, {}, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        nm_pm4_a740_result_free(&res);
    }

    // Wait fence 64-bit GPU poll value > UINT32_MAX rejected.
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_WAIT_FENCE;
        c.inline_args[0] = 0x100500000ULL;
        c.inline_args[1] = 0x100000001ULL;
        c.inline_args[2] = 1ULL;
        const auto batch = build_batch(kGen, {c}, {}, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        nm_pm4_a740_result_free(&res);
    }

    // Checksum check vs trusted in-process path & stale generation check.
    {
        NmCommandRecord nop{};
        nop.opcode = NM_CMD_NOP;
        auto batch = build_batch(kGen, {nop}, {}, {}, {}, {});
        batch[offsetof(NmCommandBatchHeader, checksum)] ^= 0xFFu;
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_CHECKSUM_MISMATCH);
        assert(nm_pm4_a830_emit_batch_inprocess(batch.data(), batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_OK);
        nm_pm4_a740_result_free(&res);
        assert(nm_pm4_a830_emit_batch_inprocess(batch.data(), batch.size(), kGen + 1u, &cfg, &res) ==
               NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH);
        nm_pm4_a740_result_free(&res);
    }

    std::printf("PASS: test_contract7_and_negative_validation\n");
}

} // namespace

int main(int argc, char **argv) {
    const char *full_rd = (argc >= 2) ? argv[1] : nullptr;
    const char *split_rd = (argc >= 3) ? argv[2] : nullptr;

    test_cp_protect_and_pvtmem_helpers();
    test_full_compute_and_blit(full_rd);
    test_auto_segmentation_state_restore(split_rd);
    test_qctdd10982019_pvtmem_validation();
    test_contract7_and_negative_validation();

    std::printf("ALL PM4 A830 TESTS PASSED\n");
    return 0;
}
