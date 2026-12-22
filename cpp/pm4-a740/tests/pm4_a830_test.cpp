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
#include "pm4_a740/gmem_a830.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/pm4_a830_cabi.h"
#include "pm4_a740/ubwc_a740.h"
#include "pm4_a740/ubwc_a830.h"
#include "../src/gen8_ib_writer.hpp"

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
    uint32_t draw_indx_offset_count = 0;
    uint32_t draw_indirect_multi_count = 0;
    uint32_t set_draw_state_count = 0;
    uint32_t cp_barrier_count = 0;
    uint32_t load_state6_geom_count = 0;
    bool saw_load_state6_indirect = false;
    bool saw_always_on_a8xx = false;
    bool saw_always_on_a6xx = false;
    bool saw_ccu_cache_cntl_sysmem = false;
    bool saw_sp_ps_wave_cntl_zero = false;
    bool saw_sp_update_cntl_cs = false;
    bool saw_bindless_invalidate = false;
    bool saw_gfx_bindless_invalidate = false;
    bool saw_gras_a2d_8500 = false;
    bool saw_gras_a2d_8400 = false;
    bool saw_sp_cs_base = false;
    uint32_t sp_cs_base_writes = 0;
    bool saw_tiled63_wxyz_bug = false;
    bool saw_rb_ps_cntl = false;
    bool saw_rb_lb_param_limit = false;
    bool saw_sp_mrt_blend_cntl = false;
    bool saw_pc_vs_input_cntl = false;
    uint32_t last_pc_vs_input_cntl = 0;
    bool saw_gras_rast_cntl = false;
    bool saw_gras_su_stereo_cntl = false;
    bool saw_rb_viewport_zclamp = false;
    bool saw_vpc_attr_gmem_base = false;
    bool saw_vpc_pos_gmem_base = false;
    bool saw_o_depth_01_clamp = false;
    bool saw_a7xx_v2_reg_bug = false;
    bool saw_direct_render_marker = false;
    bool saw_ccu_cache_cntl_gmem = false;
    bool saw_vpc_attr_gmem_mode = false;
    bool saw_vpc_pos_gmem_mode = false;
    bool saw_vpc_bv_pos_gmem_mode = false;
    bool saw_tpl1_bin_size = false;
    bool saw_rb_mrt_gmem_dim = false;
    bool saw_rb_depth_gmem_dim = false;
    bool saw_gras_lrz_slice_pitch = false;
    bool saw_vsc_bin_size = false;
    bool saw_tile62_a2d_src = false;
    bool saw_tile62_gmem_base_bug = false;
    bool last_a2d_src_is_tile62 = false;
    uint32_t cp_indirect_buffer_count = 0;
    uint32_t cp_set_bin_data5_offset_count = 0;
    uint32_t cp_mem_to_oc_mem_count = 0;
    uint32_t cp_cond_reg_exec_count = 0;
    uint32_t bin_visibility_count = 0;
    uint32_t bin_render_start_gmem_count = 0;
    uint32_t bin_resolve_count = 0;
    uint32_t bin_render_end_count = 0;
    // Phase 4B UBWC 5.0 assertions
    bool saw_a2d_dst_ubwc_flags = false;
    bool saw_a2d_src_ubwc_flags = false;
    bool saw_a2d_dst_flag_base_nz = false;
    bool saw_a2d_src_flag_base_nz = false;
    bool saw_a2d_src_flag_pitch_hi_bug = false;
    bool saw_rb_mrt_lossless = false;
    bool saw_rb_depth_lossless = false;
    bool saw_rb_color_flag_addr_nz = false;
    bool saw_rb_depth_flag_base_nz = false;
    bool saw_rb_resolve_sys_flags = false;
    bool saw_rb_resolve_sys_flag_base_nz = false;
    bool saw_cache_clean_event = false;
};

ScanStats scan_a830_ib_stream(const uint32_t *words, uint32_t word_count) {
    ScanStats st{};
    uint32_t i = 0;
    auto record_reg_write = [&](uint32_t reg, uint32_t val) {
        assert(!nm::pm4::a830::is_reg_write_protected(reg));
        st.reg_writes += 1u;
        if (reg == 0x88e5u && val == nm::pm4::a830::kSysmemRbCcuCacheCntl) {
            st.saw_ccu_cache_cntl_sysmem = true;
        }
        if (reg == 0x88e5u && val == 0x09cccb4cu) {
            st.saw_ccu_cache_cntl_gmem = true;
        }
        if (reg == 0xa9c6u && val == 0u) {
            st.saw_sp_ps_wave_cntl_zero = true;
        }
        if (reg == 0xa9c0u && val == 1u) {
            st.saw_bindless_invalidate = true;
        }
        if (reg == 0xab08u && val == 1u) {
            st.saw_gfx_bindless_invalidate = true;
        }
        if (reg == 0x8500u) st.saw_gras_a2d_8500 = true;
        if (reg == 0x8400u) st.saw_gras_a2d_8400 = true;
        if (reg == REG_A6XX_SP_CS_BASE) {
            st.saw_sp_cs_base = true;
            st.sp_cs_base_writes += 1u;
        }
        if (reg == SP_UPDATE_CNTL(A8XX, .cs_state = true).reg &&
            val == static_cast<uint32_t>(SP_UPDATE_CNTL(A8XX, .cs_state = true).value)) {
            st.saw_sp_update_cntl_cs = true;
        }
        if (reg == REG_A6XX_RB_A2D_DEST_BUFFER_INFO) {
            const uint32_t tile = (val >> 8u) & 3u;
            const uint32_t swap = (val >> 10u) & 3u;
            if (tile == TILE6_3 && swap == WXYZ) {
                st.saw_tiled63_wxyz_bug = true;
            }
            if ((val & A6XX_RB_A2D_DEST_BUFFER_INFO_FLAGS) != 0u) {
                st.saw_a2d_dst_ubwc_flags = true;
            }
        }
        if (reg == REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE && val != 0u) {
            st.saw_a2d_dst_flag_base_nz = true;
        }
        if (reg == __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg && val != 0u) {
            st.saw_a2d_src_flag_base_nz = true;
        }
        if (reg == (__TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg + 2u)) {
            // TPL1_A2D_SRC_TEXTURE_FLAG_PITCH (0xb2cc) is 8-bit on A8XX (bits [31:8] MUST be 0).
            if ((val & 0xFFFFFF00u) != 0u) {
                st.saw_a2d_src_flag_pitch_hi_bug = true;
            }
        }
        const uint32_t kMrtLosslessBit =
            static_cast<uint32_t>(RB_MRT_BUF_INFO(A8XX, 0u, .losslesscompen = true).value);
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (reg == RB_MRT_BUF_INFO(A8XX, m, .dword = 0u).reg &&
                (val & kMrtLosslessBit) != 0u) {
                st.saw_rb_mrt_lossless = true;
            }
            if (reg == REG_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(m) && val != 0u) {
                st.saw_rb_color_flag_addr_nz = true;
            }
        }
        const uint32_t kDepthLosslessBit =
            static_cast<uint32_t>(RB_DEPTH_BUFFER_INFO(A8XX, .losslesscompen = true).value);
        if (reg == RB_DEPTH_BUFFER_INFO(A8XX, .dword = 0u).reg &&
            (val & kDepthLosslessBit) != 0u) {
            st.saw_rb_depth_lossless = true;
        }
        if (reg == REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE && val != 0u) {
            st.saw_rb_depth_flag_base_nz = true;
        }
        if (reg == REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO &&
            (val & A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_FLAGS) != 0u) {
            st.saw_rb_resolve_sys_flags = true;
        }
        if (reg == REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE && val != 0u) {
            st.saw_rb_resolve_sys_flag_base_nz = true;
        }
        if (reg == 0x881fu) st.saw_rb_ps_cntl = true;
        if (reg == 0x8866u && val == 7u) st.saw_rb_lb_param_limit = true;
        if (reg >= 0xaa04u && reg <= 0xaa0bu) st.saw_sp_mrt_blend_cntl = true;
        if (reg == 0x9b0cu) {
            st.saw_pc_vs_input_cntl = true;
            st.last_pc_vs_input_cntl = val;
        }
        if (reg == 0x8211u) st.saw_gras_rast_cntl = true;
        if (reg == 0x820cu) st.saw_gras_su_stereo_cntl = true;
        if (reg >= 0x88b0u && reg <= 0x88cfu) st.saw_rb_viewport_zclamp = true;
        if (reg == 0x9314u && val != 0x20000u && val != NM_A830_GMEM_VPC_ATTR_SIZE) {
            // 0x9314 is A8XX VPC_ATTR_BUF_GMEM_SIZE (was A7XX VPC_VS_SIV_CNTL_V2).
            st.saw_a7xx_v2_reg_bug = true;
        }
        if (reg == 0x9315u) {
            if (val == 0xB10000u) {
                st.saw_vpc_attr_gmem_base = true;
            } else if (val == NM_A830_GMEM_VPC_ATTR_OFFSET) {
                st.saw_vpc_attr_gmem_mode = true;
            } else {
                st.saw_a7xx_v2_reg_bug = true;
            }
        }
        if (reg == 0x9317u) {
            if (val == 0xAB0000u) {
                st.saw_vpc_pos_gmem_base = true;
            } else if (val == NM_A830_GMEM_VPC_POS_OFFSET) {
                st.saw_vpc_pos_gmem_mode = true;
            } else {
                // Must NEVER be written as A7XX VPC_RAST_STREAM_CNTL_V2 on A8XX!
                st.saw_a7xx_v2_reg_bug = true;
            }
        }
        if (reg == VPC_BV_POS_BUF_GMEM_BASE(A8XX, .dword = 0u).reg &&
            val == NM_A830_GMEM_VPC_BV_POS_OFFSET) {
            st.saw_vpc_bv_pos_gmem_mode = true;
        }
        if (reg == 0x9311u) {
            // A7XX-only VPC_VS_CLIP_CULL_CNTL_V2 must never be emitted on A8XX.
            st.saw_a7xx_v2_reg_bug = true;
        }
        if (reg == TPL1_BIN_SIZE(A8XX, .dword = 0u).reg && val != 0u) st.saw_tpl1_bin_size = true;
        if (reg >= RB_MRT_GMEM_DIMENSION_REG(A8XX, 0u, .dword = 0u).reg &&
            reg <= RB_MRT_GMEM_DIMENSION_REG(A8XX, 7u, .dword = 0u).reg && val != 0u) {
            st.saw_rb_mrt_gmem_dim = true;
        }
        if (reg == RB_DEPTH_GMEM_DIMENSION(A8XX, .dword = 0u).reg && val != 0u) {
            st.saw_rb_depth_gmem_dim = true;
        }
        if (reg == GRAS_LRZ_BUFFER_SLICE_PITCH(A8XX, .dword = 0u).reg && val != 0u) {
            st.saw_gras_lrz_slice_pitch = true;
        }
        if (reg == VSC_BIN_SIZE(A8XX, .dword = 0u).reg && val != 0u) st.saw_vsc_bin_size = true;
        if (reg == __TPL1_A2D_SRC_TEXTURE_INFO<A8XX>({}).reg) {
            const uint32_t tile = (val >> 8u) & 3u;
            st.last_a2d_src_is_tile62 = (tile == TILE6_2);
            if (st.last_a2d_src_is_tile62) st.saw_tile62_a2d_src = true;
            const uint32_t kSrcFlagsBit =
                static_cast<uint32_t>(TPL1_A2D_SRC_TEXTURE_INFO(A8XX, .flags = true).value);
            if ((val & kSrcFlagsBit) != 0u) {
                st.saw_a2d_src_ubwc_flags = true;
            }
        }
        if (reg == __TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({}).reg && st.last_a2d_src_is_tile62) {
            // Gen8 TILE6_2 GMEM source must use raw gmem_offset WITHOUT gmem_base (0x04000000)!
            if (val >= NM_A830_GMEM_USABLE_BYTES) {
                st.saw_tile62_gmem_base_bug = true;
            }
        }
        if (reg == REG_A6XX_RB_DEPTH_CNTL && (val & A6XX_RB_DEPTH_CNTL_O_DEPTH_01_CLAMP_EN) != 0u) {
            st.saw_o_depth_01_clamp = true;
        }
    };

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
                record_reg_write(base + k, words[i + 1u + k]);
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
                    record_reg_write(words[i + 1u + k], words[i + 2u + k]);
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
                if (cnt >= 1u && (words[i + 1u] & 0xFFu) == static_cast<uint32_t>(CACHE_CLEAN)) {
                    st.saw_cache_clean_event = true;
                }
            } else if (op == CP_DRAW_INDX_OFFSET) {
                st.draw_indx_offset_count += 1u;
            } else if (op == CP_DRAW_INDIRECT_MULTI) {
                st.draw_indirect_multi_count += 1u;
            } else if (op == CP_SET_DRAW_STATE) {
                st.set_draw_state_count += 1u;
            } else if (op == CP_BARRIER) {
                st.cp_barrier_count += 1u;
            } else if (op == CP_INDIRECT_BUFFER) {
                st.cp_indirect_buffer_count += 1u;
            } else if (op == CP_SET_BIN_DATA5_OFFSET) {
                st.cp_set_bin_data5_offset_count += 1u;
            } else if (op == CP_MEM_TO_OC_MEM) {
                st.cp_mem_to_oc_mem_count += 1u;
            } else if (op == CP_COND_REG_EXEC) {
                st.cp_cond_reg_exec_count += 1u;
            } else if (op == CP_SET_MARKER && cnt >= 1u) {
                const uint32_t m_mode = words[i + 1u] & 0x1Fu;
                const bool uses_gmem = (words[i + 1u] & A8XX_CP_SET_MARKER_0_USES_GMEM) != 0u;
                if (m_mode == static_cast<uint32_t>(RM6_DIRECT_RENDER)) {
                    st.saw_direct_render_marker = true;
                } else if (m_mode == static_cast<uint32_t>(RM6_BIN_VISIBILITY)) {
                    st.bin_visibility_count += 1u;
                } else if (m_mode == static_cast<uint32_t>(RM6_BIN_RENDER_START) && uses_gmem) {
                    st.bin_render_start_gmem_count += 1u;
                } else if (m_mode == static_cast<uint32_t>(RM6_BIN_RESOLVE) && uses_gmem) {
                    st.bin_resolve_count += 1u;
                } else if (m_mode == static_cast<uint32_t>(RM6_BIN_RENDER_END)) {
                    st.bin_render_end_count += 1u;
                }
            } else if (op == CP_LOAD_STATE6_GEOM) {
                st.load_state6_geom_count += 1u;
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

void test_sysmem_3d_full_and_export_rd(const char *rd_3d_path) {
    constexpr uint64_t kGen = 33ULL;
    constexpr uint64_t kRt0Va = 0x110000000ULL;       // 64x64 Linear RGBA8
    constexpr uint64_t kRt1Va = 0x110100000ULL;       // 64x64 Linear RGBA16F
    constexpr uint64_t kRt3Va = 0x110200000ULL;       // 64x64 TILE6_3 RGBA8_SRGB (sparse slot 3)
    constexpr uint64_t kD32S8Va = 0x110300000ULL;     // 64x64 TILE6_3 D32F
    constexpr uint64_t kSepStenVa = 0x110400000ULL;   // 64x64 TILE6_3 S8
    constexpr uint64_t kVsVa = 0x110500000ULL;
    constexpr uint64_t kFsVa = 0x110510000ULL;
    constexpr uint64_t kVsPvtVa = 0x114000000ULL;     // 48 MiB (QCTDD10982019 2x per-wave)
    constexpr uint64_t kFsPvtVa = 0x118000000ULL;     // 24 MiB (per-fiber)
    constexpr uint64_t kVboVa = 0x110520000ULL;
    constexpr uint64_t kIboVa = 0x110530000ULL;
    constexpr uint64_t kIndVa = 0x110540000ULL;
    constexpr uint64_t kIndIdxVa = 0x110550000ULL;
    constexpr uint64_t kBlVa = 0x110560000ULL;
    constexpr uint64_t kUboVa = 0x110570000ULL;
    constexpr uint64_t kVisVa = 0x110580000ULL;
    constexpr uint64_t kOqScratchVa = 0x110590000ULL;
    constexpr uint64_t kSdsVa = 0x1105A0000ULL;
    constexpr uint64_t kMsaaColorVa = 0x110600000ULL; // 64x64 4x TILE6_3 RGBA8
    constexpr uint64_t kMsaaDepthVa = 0x110700000ULL; // 64x64 4x TILE6_3 D32F
    constexpr uint64_t kResolveDstVa = 0x110800000ULL;// 64x64 1x Linear RGBA8

    NmA740Tiled63Layout t_srgb{}, t_d32s8{}, t_s8{}, t_msaa_c{}, t_msaa_d{};
    assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_RGBA8_UNORM_SRGB, 1, 1, &t_srgb) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, &t_d32s8) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_STENCIL8, 1, 1, &t_s8) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_RGBA8_UNORM, 4, 1, &t_msaa_c) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(64, 64, NM_FMT_DEPTH32_FLOAT, 4, 1, &t_msaa_d) == NM_EMIT_OK);

    std::vector<NmResourceDescriptor> ress = {
        make_res(101, NM_RES_TEXTURE_2D, kRt0Va, 65536, kGen, NM_FMT_RGBA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
        make_res(102, NM_RES_TEXTURE_2D, kRt1Va, 65536, kGen, NM_FMT_RGBA16_FLOAT, 64, 64, 512, NM_LAYOUT_LINEAR),
        make_res(103, NM_RES_TEXTURE_2D, kRt3Va, t_srgb.total_bo_bytes, kGen, NM_FMT_RGBA8_UNORM_SRGB, 64, 64, t_srgb.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(104, NM_RES_TEXTURE_2D, kD32S8Va, t_d32s8.total_bo_bytes, kGen, NM_FMT_DEPTH32_FLOAT_STENCIL8, 64, 64, t_d32s8.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(105, NM_RES_TEXTURE_2D, kSepStenVa, t_s8.total_bo_bytes, kGen, NM_FMT_STENCIL8, 64, 64, t_s8.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(106, NM_RES_BUFFER, kVsVa, 4096, kGen),
        make_res(107, NM_RES_BUFFER, kFsVa, 4096, kGen),
        make_res(108, NM_RES_BUFFER, kVsPvtVa, 48ULL * 1024ULL * 1024ULL, kGen),
        make_res(109, NM_RES_BUFFER, kFsPvtVa, 24ULL * 1024ULL * 1024ULL, kGen),
        make_res(110, NM_RES_BUFFER, kVboVa, 4096, kGen),
        make_res(111, NM_RES_BUFFER, kIboVa, 4096, kGen),
        make_res(112, NM_RES_BUFFER, kIndVa, 4096, kGen),
        make_res(113, NM_RES_BUFFER, kIndIdxVa, 4096, kGen),
        make_res(114, NM_RES_BUFFER, kBlVa, 4096, kGen),
        make_res(115, NM_RES_BUFFER, kUboVa, 4096, kGen),
        make_res(116, NM_RES_BUFFER, kVisVa, 4096, kGen),
        make_res(117, NM_RES_BUFFER, kSdsVa, 4096, kGen),
        make_res(118, NM_RES_TEXTURE_2D, kMsaaColorVa, t_msaa_c.total_bo_bytes, kGen, NM_FMT_RGBA8_UNORM, 64, 64, t_msaa_c.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(119, NM_RES_TEXTURE_2D, kMsaaDepthVa, t_msaa_d.total_bo_bytes, kGen, NM_FMT_DEPTH32_FLOAT, 64, 64, t_msaa_d.pixel_pitch, NM_LAYOUT_TILED_6_3),
        make_res(120, NM_RES_TEXTURE_2D, kResolveDstVa, 65536, kGen, NM_FMT_RGBA8_UNORM, 64, 64, 256, NM_LAYOUT_LINEAR),
    };

    // Helper to build a valid A830 render pipeline payload (with MRT + Linkage + Ext2).
    NmRenderPipelinePayload pso{};
    pso.vs_va = kVsVa;
    pso.vs_constlen_vec4s = 8;
    pso.vs_instrlen = 2;
    pso.vs_full_regs = 4;
    pso.vs_half_regs = 0;
    pso.vs_branchstack = 0;
    pso.vs_flags = NM_CS_REFLECT_BINDLESS_TEX | NM_CS_REFLECT_BINDLESS_SAMP |
                   NM_CS_REFLECT_BINDLESS_UBO | NM_CS_REFLECT_EARLY_PREAMBLE;
    pso.fs_va = kFsVa;
    pso.fs_constlen_vec4s = 8;
    pso.fs_instrlen = 2;
    pso.fs_full_regs = 4;
    pso.fs_half_regs = 2;
    pso.fs_branchstack = 1;
    pso.fs_flags = NM_CS_REFLECT_BINDLESS_TEX | NM_CS_REFLECT_BINDLESS_SAMP |
                   NM_CS_REFLECT_BINDLESS_UBO | NM_CS_REFLECT_EARLY_PREAMBLE;
    pso.vpc_stride = 8;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.num_nonpos_var = 4;
    pso.vs_out_count = 2;
    pso.vfd_vertex_regid = 0;     // vertex_id enabled -> sideband_cnt = 1
    pso.vfd_instance_regid = 0xFC;
    pso.ps_ij_persp_pixel_regid = 0;
    pso.vs_out_reg[0] = (0u << 0u) | (0xFu << 8u) | (4u << 16u) | (0xFu << 24u);
    pso.vs_vpc_dst[0] = (0u << 0u) | (4u << 8u);
    pso.cull_mode = NM_CULL_BACK;
    pso.front_facing_cw = 0;
    pso.fill_mode = 0; // solid fill
    pso.sample_count = 1;
    pso.color_write_mask = 0xFu;
    pso.blend_enable = 1;
    pso.src_rgb_factor = NM_BLEND_SRC_ALPHA;
    pso.dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pso.rgb_blend_op = NM_BLEND_OP_ADD;
    pso.src_alpha_factor = NM_BLEND_ONE;
    pso.dst_alpha_factor = NM_BLEND_ZERO;
    pso.alpha_blend_op = NM_BLEND_OP_ADD;
    pso.mrt0_format = NM_FMT_RGBA8_UNORM;
    pso.ps_output_regid = 0;
    pso.ps_sysval_regs = 0;

    NmRenderPipelineMrtExtPayload mrt_ext{};
    mrt_ext.mrt_count = 4;
    mrt_ext.fs_depth_regid = 0xFC;
    mrt_ext.fs_smask_regid = 0xFC;
    mrt_ext.mrts[0].pixel_format = NM_FMT_RGBA8_UNORM;
    mrt_ext.mrts[0].color_write_mask = 0xFu;
    mrt_ext.mrts[0].blend_enable = 1u;
    mrt_ext.mrts[0].src_rgb_factor = NM_BLEND_SRC_ALPHA;
    mrt_ext.mrts[0].dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    mrt_ext.mrts[0].rgb_blend_op = NM_BLEND_OP_ADD;
    mrt_ext.mrts[0].src_alpha_factor = NM_BLEND_ONE;
    mrt_ext.mrts[0].dst_alpha_factor = NM_BLEND_ZERO;
    mrt_ext.mrts[0].alpha_blend_op = NM_BLEND_OP_ADD;
    mrt_ext.mrts[0].ps_output_regid = 0;
    mrt_ext.mrts[1].pixel_format = NM_FMT_RGBA16_FLOAT;
    mrt_ext.mrts[1].color_write_mask = 0xFu;
    mrt_ext.mrts[1].ps_output_regid = 4;
    mrt_ext.mrts[1].ps_output_half = 1;
    mrt_ext.mrts[2].pixel_format = NM_FMT_NONE; // sparse slot 2
    mrt_ext.mrts[3].pixel_format = NM_FMT_RGBA8_UNORM_SRGB;
    mrt_ext.mrts[3].color_write_mask = 0xFu;
    mrt_ext.mrts[3].ps_output_regid = 8;

    NmRenderPipelineLinkageExtPayload link_ext{};
    link_ext.flags = NM_LINK_FLAG_HAS_VARMASK | NM_LINK_FLAG_FRAG_FACE;
    link_ext.sp_out_reg_count = 1;
    link_ext.sp_vpc_dst_count = 1;
    link_ext.layer_loc = 255;
    link_ext.viewport_loc = 255;
    link_ext.primid_loc = 255;
    link_ext.viewid_loc = 255;
    link_ext.fs_face_regid = 12;
    link_ext.fs_sample_id_regid = 0xFC;
    link_ext.fs_sample_mask_in_regid = 0xFC;
    link_ext.fs_coord_xy_regid = 0xFC;
    link_ext.fs_coord_zw_regid = 0xFC;
    link_ext.fs_stencilref_regid = 0xFC;
    for (uint32_t k = 0; k < 7; ++k) link_ext.fs_ij_regid[k] = 0xFC;
    link_ext.fs_ij_regid[0] = 0;
    link_ext.vs_out_reg[0] = pso.vs_out_reg[0];
    link_ext.vs_vpc_dst[0] = pso.vs_vpc_dst[0];
    link_ext.varmask[0] = 0xFu;

    NmRenderPipelineExt2Payload ext2{};
    ext2.vs_pvtmem_va = kVsPvtVa;
    ext2.vs_pvtmem_size_per_item = 1024;
    ext2.vs_pvtmem_total_size = 8u * 1024u * 1024u; // QCTDD10982019 2x per-wave
    ext2.fs_pvtmem_va = kFsPvtVa;
    ext2.fs_pvtmem_size_per_item = 1024;
    ext2.fs_pvtmem_total_size = 4u * 1024u * 1024u; // per-fiber
    ext2.vs_driver_param_offset_vec4 = 4;
    ext2.vs_driver_param_dwords = 4;
    ext2.clip_dist_03_loc = 255;
    ext2.clip_dist_47_loc = 255;
    ext2.ext2_flags = NM_EXT2_FLAG_VS_PVT_PER_WAVE;

    // Verify prebaked PSO SDS compiles cleanly and contains zero CP_PROTECT violations,
    // and never clobbers VFD_CNTL_0 or PC_VS_INPUT_CNTL.
    uint32_t sds_words[512]{};
    uint32_t sds_count = 0u;
    assert(nm_pm4_a830_compile_pso_draw_state(&pso, &mrt_ext, &link_ext, &ext2,
                                              sds_words, 512u, &sds_count) == NM_EMIT_OK);
    assert(sds_count > 40u && sds_count < 400u);
    {
        const ScanStats sds_ss = scan_a830_ib_stream(sds_words, sds_count);
        assert(!sds_ss.saw_a7xx_v2_reg_bug);
        assert(!sds_ss.saw_pc_vs_input_cntl); // Must stay dynamic so SDS never clobbers attr_count!
        assert(sds_ss.saw_rb_ps_cntl);
        assert(sds_ss.saw_sp_mrt_blend_cntl);
        uint32_t dummy = 0u;
        assert(!last_reg_val(sds_words, sds_count, REG_A6XX_VFD_CNTL_0, &dummy));
    }

    std::vector<NmCommandRecord> cmds;
    std::vector<uint8_t> payload;

    // ---- Pass 1: Multi-MRT (Linear + TILE6_3 + sparse) + D32S8/SepStencil + OQ + all draws ----
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 4;
        rp.has_depth_stencil = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.stencil_clear_value = 0x5Au;

        rp.colors[0].va = kRt0Va;
        rp.colors[0].size_bytes = 65536;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = 256;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[0].clear_value[0] = 0x3E800000u; // 0.25f
        rp.colors[0].clear_value[3] = 0x3F800000u; // 1.0f
        rp.colors[0].sample_count = 1;

        rp.colors[1].va = kRt1Va;
        rp.colors[1].size_bytes = 65536;
        rp.colors[1].width = 64;
        rp.colors[1].height = 64;
        rp.colors[1].stride_bytes = 512;
        rp.colors[1].pixel_format = NM_FMT_RGBA16_FLOAT;
        rp.colors[1].layout = NM_LAYOUT_LINEAR;
        rp.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[1].store_action = NM_STORE_ACTION_STORE;
        rp.colors[1].clear_value[1] = 0x3F000000u; // 0.5f
        rp.colors[1].sample_count = 1;

        rp.colors[2].pixel_format = NM_FMT_NONE;

        rp.colors[3].va = kRt3Va;
        rp.colors[3].size_bytes = t_srgb.total_bo_bytes;
        rp.colors[3].width = 64;
        rp.colors[3].height = 64;
        rp.colors[3].stride_bytes = t_srgb.pixel_pitch;
        rp.colors[3].pixel_format = NM_FMT_RGBA8_UNORM_SRGB;
        rp.colors[3].layout = NM_LAYOUT_TILED_6_3;
        rp.colors[3].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[3].store_action = NM_STORE_ACTION_STORE;
        rp.colors[3].sample_count = 1;

        rp.depth_stencil.va = kD32S8Va;
        rp.depth_stencil.size_bytes = t_d32s8.total_bo_bytes;
        rp.depth_stencil.width = 64;
        rp.depth_stencil.height = 64;
        rp.depth_stencil.stride_bytes = t_d32s8.pixel_pitch;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u; // 1.0f
        rp.depth_stencil.sample_count = 1;
        rp.depth_stencil.flags = NM_ATT_FLAG_HAS_SEPARATE_STENCIL;

        NmRenderPassAttachmentDesc sep_sten{};
        sep_sten.va = kSepStenVa;
        sep_sten.size_bytes = t_s8.total_bo_bytes;
        sep_sten.width = 64;
        sep_sten.height = 64;
        sep_sten.stride_bytes = t_s8.pixel_pitch;
        sep_sten.pixel_format = NM_FMT_STENCIL8;
        sep_sten.layout = NM_LAYOUT_TILED_6_3;
        sep_sten.load_action = NM_LOAD_ACTION_CLEAR;
        sep_sten.store_action = NM_STORE_ACTION_STORE;
        sep_sten.sample_count = 1;

        std::vector<uint8_t> rp_blob(sizeof(rp) + sizeof(sep_sten));
        std::memcpy(rp_blob.data(), &rp, sizeof(rp));
        std::memcpy(rp_blob.data() + sizeof(rp), &sep_sten, sizeof(sep_sten));

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.resource_start = 0;
        bp.resource_count = 5;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1; // unsplittable
        bp.inline_args[2] = 0;
        bp.inline_args[3] = kVisVa;
        bp.inline_args[4] = 64;
        append_payload(payload, rp_blob.data(), rp_blob.size(), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);
    }

    // Bind full inline pipeline (with MRT + Linkage + Ext2)
    {
        std::vector<uint8_t> pblob(sizeof(pso) + sizeof(mrt_ext) + sizeof(link_ext) + sizeof(ext2));
        uint8_t *dst = pblob.data();
        std::memcpy(dst, &pso, sizeof(pso)); dst += sizeof(pso);
        std::memcpy(dst, &mrt_ext, sizeof(mrt_ext)); dst += sizeof(mrt_ext);
        std::memcpy(dst, &link_ext, sizeof(link_ext)); dst += sizeof(link_ext);
        std::memcpy(dst, &ext2, sizeof(ext2));

        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        c.pass_id = 1;
        c.resource_start = 5;
        c.resource_count = 4;
        append_payload(payload, pblob.data(), pblob.size(), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // 2 viewports + scissors (verifies per-viewport A8XX RB_VIEWPORT_ZCLAMP_MIN/MAX_REG)
    {
        NmViewportScissorPayload vps[2]{};
        for (uint32_t v = 0; v < 2u; ++v) {
            vps[v].origin_x = static_cast<float>(v * 32u);
            vps[v].origin_y = 0.0f;
            vps[v].width = 32.0f;
            vps[v].height = 64.0f;
            vps[v].znear = 0.0f;
            vps[v].zfar = 1.0f;
            vps[v].scissor_x = v * 32u;
            vps[v].scissor_y = 0u;
            vps[v].scissor_w = 32u;
            vps[v].scissor_h = 64u;
            vps[v].viewport_index = v;
            vps[v].viewport_count = 2u;
            vps[v].guardband_horz = 167u;
            vps[v].guardband_vert = 167u;
        }
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        c.pass_id = 1;
        append_payload(payload, vps, sizeof(vps), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // Vertex buffers: 2 attributes (verifies PC_VS_INPUT_CNTL.instr_cnt = 2, sideband_cnt = 1)
    {
        NmVertexInputPayload vi{};
        vi.binding_count = 1;
        vi.attr_count = 2;
        vi.bindings[0].va = kVboVa;
        vi.bindings[0].size_bytes = 4096;
        vi.bindings[0].stride = 32;
        vi.bindings[0].step_function = 0;
        vi.attrs[0].buffer_index = 0;
        vi.attrs[0].offset = 0;
        vi.attrs[0].vertex_format = NM_VTX_FMT_FLOAT4;
        vi.attrs[0].dst_regid = 4;
        vi.attrs[1].buffer_index = 0;
        vi.attrs[1].offset = 16;
        vi.attrs[1].vertex_format = NM_VTX_FMT_FLOAT4;
        vi.attrs[1].dst_regid = 8;

        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        c.pass_id = 1;
        c.resource_start = 9;
        c.resource_count = 1;
        append_payload(payload, &vi, sizeof(vi), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    }

    // Depth-stencil + depth bias + blend color + bindless + VS/FS consts + UBO + FS prefetch
    {
        NmDepthStencilPayload ds{};
        ds.depth_test_enable = 1;
        ds.depth_write_enable = 1;
        ds.depth_compare_func = NM_COMPARE_LESS;
        ds.stencil_enable = 1;
        ds.stencil_front_word = 0x000000FFu;
        ds.stencil_back_word = 0x000000FFu;
        ds.stencil_read_write_mask = 0xFFFFFFFFu;
        ds.stencil_ref = 0x0101u;
        NmCommandRecord cds{};
        cds.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
        cds.pass_id = 1;
        append_payload(payload, &ds, sizeof(ds), &cds.payload_offset, &cds.payload_bytes);
        cmds.push_back(cds);

        const float bias = 1.0f, slope = 2.0f, clamp = 0.0f;
        uint32_t bu = 0, su = 0, cu = 0;
        std::memcpy(&bu, &bias, 4);
        std::memcpy(&su, &slope, 4);
        std::memcpy(&cu, &clamp, 4);
        NmCommandRecord cdb{};
        cdb.opcode = NM_CMD_SET_DEPTH_BIAS;
        cdb.pass_id = 1;
        cdb.inline_args[0] = static_cast<uint64_t>(bu) | (static_cast<uint64_t>(su) << 32u);
        cdb.inline_args[1] = static_cast<uint64_t>(cu);
        cdb.inline_args[2] = NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN | NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE;
        cmds.push_back(cdb);

        NmCommandRecord cbc{};
        cbc.opcode = NM_CMD_SET_BLEND_COLOR;
        cbc.pass_id = 1;
        cbc.inline_args[0] = 0x3F000000ULL | (0x3F400000ULL << 32u);
        cbc.inline_args[1] = 0x3E800000ULL | (0x3F800000ULL << 32u);
        cmds.push_back(cbc);

        NmCommandRecord cbl{};
        cbl.opcode = NM_CMD_SET_GRAPHICS_BINDLESS;
        cbl.pass_id = 1;
        cbl.resource_start = 13;
        cbl.resource_count = 1;
        cbl.inline_args[0] = 0;
        cbl.inline_args[1] = kBlVa;
        cmds.push_back(cbl);

        const float vs_c[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        NmCommandRecord cvc{};
        cvc.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        cvc.pass_id = 1;
        cvc.inline_args[0] = 0; // VS
        cvc.inline_args[1] = 0;
        append_payload(payload, vs_c, sizeof(vs_c), &cvc.payload_offset, &cvc.payload_bytes);
        cmds.push_back(cvc);

        NmCommandRecord cfc{};
        cfc.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        cfc.pass_id = 1;
        cfc.resource_start = 14;
        cfc.resource_count = 1;
        cfc.inline_args[0] = 4; // FS indirect
        cfc.inline_args[1] = 0;
        cfc.inline_args[2] = kUboVa;
        cfc.inline_args[3] = 4; // 4 vec4s (64B-aligned indirect load)
        cmds.push_back(cfc);

        NmCommandRecord cubo{};
        cubo.opcode = NM_CMD_SET_SHADER_UBO;
        cubo.pass_id = 1;
        cubo.resource_start = 14;
        cubo.resource_count = 1;
        cubo.inline_args[0] = 4; // FS UBO 0
        cubo.inline_args[1] = 0;
        cubo.inline_args[2] = kUboVa;
        cubo.inline_args[3] = 256;
        cmds.push_back(cubo);

        NmFsPrefetchPayload pf{};
        pf.count = 1;
        pf.end_of_quad = 1;
        pf.cmds[0].bindless = 1;
        pf.cmds[0].tex_bindless_id = 0;
        pf.cmds[0].samp_bindless_id = 1;
        pf.cmds[0].src = 0;
        pf.cmds[0].dst = 0;
        pf.cmds[0].wrmask = 0xFu;
        pf.cmds[0].cmd = 1;
        NmCommandRecord cpf{};
        cpf.opcode = NM_CMD_SET_FS_PREFETCH;
        cpf.pass_id = 1;
        append_payload(payload, &pf, sizeof(pf), &cpf.payload_offset, &cpf.payload_bytes);
        cmds.push_back(cpf);
    }

    // OQ COUNTING + direct draw + indexed draw + in-pass FB-fetch barrier + OQ BOOLEAN + indirect draws
    {
        NmCommandRecord oq1{};
        oq1.opcode = NM_CMD_SET_VISIBILITY_RESULT;
        oq1.pass_id = 1;
        oq1.inline_args[0] = NM_VISIBILITY_RESULT_COUNTING;
        oq1.inline_args[1] = 0;
        cmds.push_back(oq1);

        NmCommandRecord d1{};
        d1.opcode = NM_CMD_DRAW_PRIMITIVES;
        d1.pass_id = 1;
        d1.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d1.inline_args[1] = 0ULL | (3ULL << 32u);
        d1.inline_args[2] = 1ULL | (0ULL << 32u);
        cmds.push_back(d1);

        NmCommandRecord d2{};
        d2.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES;
        d2.pass_id = 1;
        d2.resource_start = 10;
        d2.resource_count = 1;
        d2.inline_args[0] = kIboVa;
        d2.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) |
                            (static_cast<uint64_t>(NM_INDEX_TYPE_UINT16) << 32u);
        d2.inline_args[2] = 6ULL | (1ULL << 32u);
        d2.inline_args[3] = 0ULL;
        d2.inline_args[4] = 12ULL;
        cmds.push_back(d2);

        NmCommandRecord bar{};
        bar.opcode = NM_CMD_BARRIER;
        bar.pass_id = 1;
        cmds.push_back(bar);

        NmCommandRecord oq2{};
        oq2.opcode = NM_CMD_SET_VISIBILITY_RESULT;
        oq2.pass_id = 1;
        oq2.inline_args[0] = NM_VISIBILITY_RESULT_BOOLEAN;
        oq2.inline_args[1] = 8;
        cmds.push_back(oq2);

        NmCommandRecord di1{};
        di1.opcode = NM_CMD_DRAW_PRIMITIVES_INDIRECT;
        di1.pass_id = 1;
        di1.resource_start = 11;
        di1.resource_count = 1;
        di1.inline_args[0] = kIndVa;
        di1.inline_args[1] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) | (2ULL << 32u);
        di1.inline_args[2] = 16ULL;
        cmds.push_back(di1);

        NmCommandRecord di2{};
        di2.opcode = NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT;
        di2.pass_id = 1;
        di2.resource_start = 10;
        di2.resource_count = 3;
        di2.inline_args[0] = kIboVa;
        di2.inline_args[1] = kIndIdxVa;
        di2.inline_args[2] = static_cast<uint64_t>(NM_PRIM_TRIANGLE_LIST) |
                             (static_cast<uint64_t>(NM_INDEX_TYPE_UINT32) << 32u);
        di2.inline_args[3] = 12ULL | (1ULL << 32u);
        di2.inline_args[4] = 20ULL;
        cmds.push_back(di2);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }

    // ---- Pass 2: Prebaked PSO SDS (CP_SET_DRAW_STATE group 0) + standalone S8 LATE_Z ----
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.colors[0].va = kRt0Va;
        rp.colors[0].size_bytes = 65536;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = 256;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[0].sample_count = 1;
        rp.depth_stencil.va = kSepStenVa;
        rp.depth_stencil.size_bytes = t_s8.total_bo_bytes;
        rp.depth_stencil.width = 64;
        rp.depth_stencil.height = 64;
        rp.depth_stencil.stride_bytes = t_s8.pixel_pitch;
        rp.depth_stencil.pixel_format = NM_FMT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.sample_count = 1;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 2;
        bp.resource_start = 0;
        bp.resource_count = 5;
        bp.inline_args[0] = 2;
        bp.inline_args[1] = 1;
        append_payload(payload, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);

        NmCommandRecord bind_sds{};
        bind_sds.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind_sds.pass_id = 2;
        bind_sds.resource_start = 16;
        bind_sds.resource_count = 1;
        bind_sds.inline_args[2] = kSdsVa;
        bind_sds.inline_args[3] = sds_count;
        append_payload(payload, &pso, sizeof(pso), &bind_sds.payload_offset, &bind_sds.payload_bytes);
        cmds.push_back(bind_sds);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 2;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 3ULL << 32u;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 2;
        ep.inline_args[0] = 2;
        cmds.push_back(ep);
    }

    // ---- Pass 3: MSAA 4x TILE6_3 BLIT_EVENT_CLEAR + post-pass 4x->1x A2D resolve ----
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        rp.sample_count = 4;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;

        rp.colors[0].va = kMsaaColorVa;
        rp.colors[0].size_bytes = t_msaa_c.total_bo_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = t_msaa_c.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_TILED_6_3;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
        rp.colors[0].clear_value[2] = 0x3F800000u;
        rp.colors[0].clear_value[3] = 0x3F800000u;
        rp.colors[0].sample_count = 4;
        rp.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;

        rp.depth_stencil.va = kMsaaDepthVa;
        rp.depth_stencil.size_bytes = t_msaa_d.total_bo_bytes;
        rp.depth_stencil.width = 64;
        rp.depth_stencil.height = 64;
        rp.depth_stencil.stride_bytes = t_msaa_d.pixel_pitch;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;
        rp.depth_stencil.sample_count = 4;

        NmRenderPassAttachmentDesc resolve_dst{};
        resolve_dst.va = kResolveDstVa;
        resolve_dst.size_bytes = 65536;
        resolve_dst.width = 64;
        resolve_dst.height = 64;
        resolve_dst.stride_bytes = 256;
        resolve_dst.pixel_format = NM_FMT_RGBA8_UNORM;
        resolve_dst.layout = NM_LAYOUT_LINEAR;
        resolve_dst.sample_count = 1;

        std::vector<uint8_t> rp_blob(sizeof(rp) + sizeof(resolve_dst));
        std::memcpy(rp_blob.data(), &rp, sizeof(rp));
        std::memcpy(rp_blob.data() + sizeof(rp), &resolve_dst, sizeof(resolve_dst));

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 3;
        bp.resource_start = 17;
        bp.resource_count = 3;
        bp.inline_args[0] = 3;
        bp.inline_args[1] = 1;
        append_payload(payload, rp_blob.data(), rp_blob.size(), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);

        NmRenderPipelinePayload pso4 = pso;
        pso4.sample_count = 4;
        pso4.blend_enable = 0;
        NmCommandRecord bind4{};
        bind4.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bind4.pass_id = 3;
        bind4.resource_start = 5;
        bind4.resource_count = 2;
        append_payload(payload, &pso4, sizeof(pso4), &bind4.payload_offset, &bind4.payload_bytes);
        cmds.push_back(bind4);

        NmCommandRecord dr4{};
        dr4.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr4.pass_id = 3;
        dr4.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr4.inline_args[1] = 3ULL << 32u;
        dr4.inline_args[2] = 1ULL;
        cmds.push_back(dr4);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 3;
        ep.inline_args[0] = 3;
        cmds.push_back(ep);

        // Trailing scanout present barrier (exercises NM_CMD_PRESENT_SCANOUT in rd_3d cffdump).
        NmCommandRecord pres{};
        pres.opcode = NM_CMD_PRESENT_SCANOUT;
        pres.resource_start = 0;
        pres.resource_count = 1;
        cmds.push_back(pres);
    }

    const auto batch = build_batch(kGen, cmds, ress, {}, {}, payload);
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    NmPm4OqConfig oq_cfg{};
    oq_cfg.scratch_va = kOqScratchVa;
    oq_cfg.scratch_bytes = 4096u;
    oq_cfg.scratch_token.id = 999ULL;
    oq_cfg.scratch_token.generation = 1u;
    oq_cfg.scratch_token.kind = NM_RES_BUFFER;
    NmPm4SegmentedResult res{};
    const NmEmitStatus st = nm_pm4_a830_emit_batch_with_oq(
        batch.data(), batch.size(), kGen, &cfg, &oq_cfg, &res);
    if (st != NM_EMIT_OK) {
        char site[128] = {};
        uint32_t fail_ci = 0, fail_op = 0;
        nm_pm4_a740_take_last_failure(site, sizeof(site), &fail_ci, &fail_op);
        std::fprintf(stderr, "test_sysmem_3d_full failed: st=%d ci=%u op=%u site=%s\n",
                     static_cast<int>(st), fail_ci, fail_op, site);
    }
    assert(st == NM_EMIT_OK);
    assert(res.segment_count >= 1u);
    assert(res.word_count > 300u);

    ScanStats total{};
    for (uint32_t s = 0; s < res.segment_count; ++s) {
        const auto &seg = res.segments[s];
        const ScanStats ss = scan_a830_ib_stream(res.words + seg.word_offset, seg.word_count);
        assert(!ss.saw_a7xx_v2_reg_bug);
        assert(!ss.saw_tiled63_wxyz_bug);
        total.pkt4_count += ss.pkt4_count;
        total.pkt7_count += ss.pkt7_count;
        total.reg_writes += ss.reg_writes;
        total.draw_indx_offset_count += ss.draw_indx_offset_count;
        total.draw_indirect_multi_count += ss.draw_indirect_multi_count;
        total.set_draw_state_count += ss.set_draw_state_count;
        total.cp_barrier_count += ss.cp_barrier_count;
        total.load_state6_geom_count += ss.load_state6_geom_count;
        total.cp_blit_count += ss.cp_blit_count;
        total.saw_ccu_cache_cntl_sysmem |= ss.saw_ccu_cache_cntl_sysmem;
        total.saw_gfx_bindless_invalidate |= ss.saw_gfx_bindless_invalidate;
        total.saw_rb_ps_cntl |= ss.saw_rb_ps_cntl;
        total.saw_rb_lb_param_limit |= ss.saw_rb_lb_param_limit;
        total.saw_sp_mrt_blend_cntl |= ss.saw_sp_mrt_blend_cntl;
        total.saw_pc_vs_input_cntl |= ss.saw_pc_vs_input_cntl;
        total.saw_gras_rast_cntl |= ss.saw_gras_rast_cntl;
        total.saw_gras_su_stereo_cntl |= ss.saw_gras_su_stereo_cntl;
        total.saw_rb_viewport_zclamp |= ss.saw_rb_viewport_zclamp;
        total.saw_vpc_attr_gmem_base |= ss.saw_vpc_attr_gmem_base;
        total.saw_vpc_pos_gmem_base |= ss.saw_vpc_pos_gmem_base;
        total.saw_o_depth_01_clamp |= ss.saw_o_depth_01_clamp;
        total.saw_direct_render_marker |= ss.saw_direct_render_marker;
    }

    assert(total.saw_ccu_cache_cntl_sysmem);
    assert(total.saw_direct_render_marker);
    assert(total.saw_gfx_bindless_invalidate);
    assert(total.saw_rb_ps_cntl);
    assert(total.saw_rb_lb_param_limit);
    assert(total.saw_sp_mrt_blend_cntl);
    assert(total.saw_pc_vs_input_cntl);
    assert(total.saw_gras_rast_cntl);
    assert(total.saw_gras_su_stereo_cntl);
    assert(total.saw_rb_viewport_zclamp);
    assert(total.saw_vpc_attr_gmem_base);
    assert(total.saw_vpc_pos_gmem_base);
    assert(total.saw_o_depth_01_clamp);
    assert(total.draw_indx_offset_count == 4u);    // Pass1(direct+indexed) + Pass2 + Pass3
    assert(total.draw_indirect_multi_count == 2u); // Pass1(direct_ind + indexed_ind)
    assert(total.set_draw_state_count >= 2u);      // DISABLE_ALL_GROUPS + group 0 SDS
    assert(total.cp_barrier_count >= 2u);          // A8XX OQ counter barrier (2 OQ slots)
    assert(total.load_state6_geom_count >= 1u);
    assert(total.cp_blit_count >= 5u);             // 1x clears + MSAA 4x generic clears + 4x->1x resolve

    // Verify in-process emit parity produces identical dwords.
    NmPm4SegmentedResult res_ip{};
    assert(nm_pm4_a830_emit_batch_inprocess_with_oq(
               batch.data(), batch.size(), kGen, &cfg, &oq_cfg, &res_ip) ==
           NM_EMIT_OK);
    assert(res_ip.word_count == res.word_count);
    assert(std::memcmp(res_ip.words, res.words, res.word_count * sizeof(uint32_t)) == 0);
    nm_pm4_a740_result_free(&res_ip);

    if (rd_3d_path && rd_3d_path[0] != '\0') {
        assert(nm_pm4_a830_write_rd(&res, 0x105000000ULL, rd_3d_path) == NM_EMIT_OK);
    }

    const uint32_t total_words = res.word_count;
    const uint32_t segs = res.segment_count;
    nm_pm4_a740_result_free(&res);
    std::printf("PASS: test_sysmem_3d_full_and_export_rd (%u words, %u segs, %u reg_writes, %u draws, %u ind_draws, %u blits, %u oq_barriers)\n",
                total_words, segs, total.reg_writes, total.draw_indx_offset_count,
                total.draw_indirect_multi_count, total.cp_blit_count, total.cp_barrier_count);
}

void test_contract7_and_negative_validation() {
    constexpr uint64_t kGen = 11ULL;
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;

    // Present scanout (CAMetalLayer / MTKView presentDrawable:) emits a full CCU/resolve/UCHE
    // clean + WAIT_MEM_WRITES + WFI post-barrier, attaches the drawable BO ref, and avoids
    // emitting a duplicate segment-end barrier. Also handles in-pass presentDrawable: before
    // endEncoding by demoting backed GMEM passes cleanly to SYSMEM.
    {
        NmResourceDescriptor drw{};
        drw.token.id = 701ULL;
        drw.token.generation = 1u;
        drw.token.kind = NM_RES_TEXTURE_2D;
        drw.gpu_addr.va = 0x118000000ULL;
        drw.gpu_addr.address_space_generation = kGen;
        drw.gpu_addr.size_bytes = 256u * 64u * 4u;
        drw.gpu_addr.align_bytes = 4096u;
        drw.width = 256u;
        drw.height = 64u;
        drw.stride_bytes = 256u * 4u;
        drw.pixel_format = NM_FMT_BGRA8_UNORM;
        drw.layout = NM_LAYOUT_LINEAR;

        NmCommandRecord c{};
        c.opcode = NM_CMD_PRESENT_SCANOUT;
        c.resource_start = 0u;
        c.resource_count = 1u;
        const auto batch = build_batch(kGen, {c}, {drw}, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) == NM_EMIT_OK);
        assert(res.segment_count == 1u && res.word_count > 0u);
        assert((res.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0u);
        assert(res.bo_ref_count == 1u && res.bo_refs[0].id == 701ULL);
        // Verify exact present barrier events (CCU_CLEAN_COLOR, CCU_RESOLVE_CLEAN, CACHE_CLEAN)
        // plus CP_WAIT_MEM_WRITES & CP_WAIT_FOR_IDLE, with no duplicate trailing barrier.
        const uint32_t *w = res.words;
        const uint32_t nw = res.word_count;
        uint32_t ccu_clean_cnt = 0u, ccu_resolve_cnt = 0u, cache_clean_cnt = 0u;
        uint32_t wait_mem_cnt = 0u, wfi_cnt = 0u;
        for (uint32_t i = 0u; i < nw; ) {
            const uint32_t hdr = w[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7Fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7Fu;
                const uint32_t cnt = hdr & 0x7FFFu;
                if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < nw) {
                    const uint32_t ev = w[i + 1u] & 0xFFu;
                    if (ev == CCU_CLEAN_COLOR) ++ccu_clean_cnt;
                    else if (ev == CCU_RESOLVE_CLEAN) ++ccu_resolve_cnt;
                    else if (ev == CACHE_CLEAN) ++cache_clean_cnt;
                } else if (op == CP_WAIT_MEM_WRITES) {
                    ++wait_mem_cnt;
                } else if (op == CP_WAIT_FOR_IDLE) {
                    ++wfi_cnt;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        assert(ccu_clean_cnt == 1u && ccu_resolve_cnt == 1u && cache_clean_cnt == 1u);
        assert(wait_mem_cnt == 1u && wfi_cnt >= 1u);
        nm_pm4_a740_result_free(&res);

        // Also verify in-pass NM_CMD_PRESENT_SCANOUT inside a backed GMEM pass cleanly demotes
        // to SYSMEM and succeeds (Metal allows [cb presentDrawable:] before [enc endEncoding]).
        NmRenderPassBeginPayload rp_in{};
        rp_in.color_count = 1u;
        rp_in.render_width = 256u;
        rp_in.render_height = 64u;
        rp_in.sample_count = 1u;
        rp_in.render_mode = NM_RENDER_MODE_GMEM;
        rp_in.colors[0].va = drw.gpu_addr.va;
        rp_in.colors[0].size_bytes = drw.gpu_addr.size_bytes;
        rp_in.colors[0].width = 256u;
        rp_in.colors[0].height = 64u;
        rp_in.colors[0].stride_bytes = 256u * 4u;
        rp_in.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp_in.colors[0].layout = NM_LAYOUT_LINEAR;
        rp_in.colors[0].sample_count = 1u;
        rp_in.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp_in.colors[0].store_action = NM_STORE_ACTION_STORE;
        std::vector<uint8_t> pl_in;
        NmCommandRecord bp_in{};
        bp_in.opcode = NM_CMD_BEGIN_PASS;
        bp_in.pass_id = 1u;
        bp_in.inline_args[0] = 1u;
        append_payload(pl_in, &rp_in, sizeof(rp_in), &bp_in.payload_offset, &bp_in.payload_bytes);
        NmCommandRecord ep_in{};
        ep_in.opcode = NM_CMD_END_PASS;
        ep_in.pass_id = 1u;
        ep_in.inline_args[0] = 1u;
        const auto in_pass_batch = build_batch(kGen, {bp_in, c, ep_in}, {drw}, {}, {}, pl_in);
        NmPm4SegmentedResult res_in{};
        assert(nm_pm4_a740_emit_batch(in_pass_batch.data(), in_pass_batch.size(), kGen, &cfg, &res_in) ==
               NM_EMIT_OK);
        assert(res_in.segment_count == 1u && res_in.word_count > 0u);
        nm_pm4_a740_result_free(&res_in);
    }

    // Contract 7 (Phase 4): Public dispatcher (nm_pm4_a740_emit_batch with chip_id=A830)
    // dispatches valid GMEM + UBWC 5.0 batches directly to the isolated Gen8 emitter,
    // while ineligible 8bpp STENCIL8 UBWC remains rejected.
    {
        NmA830Ubwc5Layout u_lay{};
        assert(nm_a830_compute_ubwc5_layout(192u, 64u, NM_FMT_RGBA8_UNORM, 1u, 1u, 1u, &u_lay) ==
               NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.render_width = 192;
        rp.render_height = 64;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = 0x110000000ULL;
        rp.colors[0].size_bytes = u_lay.total_bo_bytes;
        rp.colors[0].width = 192;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = u_lay.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].sample_count = 1;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        std::vector<uint8_t> pl;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.inline_args[0] = 1;
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        const auto batch = build_batch(kGen, {bp, ep}, {}, {}, {}, pl);
        NmPm4SegmentedResult pub_res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), kGen, &cfg, &pub_res) ==
               NM_EMIT_OK);
        assert(pub_res.word_count > 0u && pub_res.segment_count == 1u);
        nm_pm4_a740_result_free(&pub_res);

        // Both public and isolated A830 GMEM emitters reject 8bpp STENCIL8 UBWC.
        rp.has_depth_stencil = 1;
        rp.depth_stencil.va = 0x112000000ULL;
        rp.depth_stencil.size_bytes = 256u * 1024u;
        rp.depth_stencil.width = 192;
        rp.depth_stencil.height = 64;
        rp.depth_stencil.stride_bytes = 256;
        rp.depth_stencil.pixel_format = NM_FMT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_UBWC_4;
        rp.depth_stencil.sample_count = 1;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        std::vector<uint8_t> bad_pl;
        NmCommandRecord bad_bp = bp;
        append_payload(bad_pl, &rp, sizeof(rp), &bad_bp.payload_offset, &bad_bp.payload_bytes);
        const auto bad_batch = build_batch(kGen, {bad_bp, ep}, {}, {}, {}, bad_pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(bad_batch.data(), bad_batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        nm_pm4_a740_result_free(&res);
        assert(nm_pm4_a740_emit_batch(bad_batch.data(), bad_batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        // Verify public dispatcher preserves both tag=a8xx_unsupported_feature and exact fail site.
        const char *detail = nm_pm4_a740_last_error_detail();
        assert(detail != nullptr);
        assert(std::strstr(detail, "a8xx_unsupported_feature") != nullptr);
        assert(std::strstr(detail, "site=emitter_a830.cpp:") != nullptr);
        nm_pm4_a740_result_free(&res);
    }

    // Contract 3 + Phase 5 fallback: Backed multi-tile GMEM pass exceeding max_dwords_per_ib
    // cleanly auto-demotes to SYSMEM; memoryless (va == 0, DONT_CARE) GMEM pass cannot fall
    // back to SYSMEM and must still fail cleanly with NM_EMIT_ERR_UNSPLITTABLE_PASS.
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.render_width = 2048;
        rp.render_height = 1536;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = 0x110000000ULL;
        rp.colors[0].size_bytes = 16u * 1024u * 1024u;
        rp.colors[0].width = 2048;
        rp.colors[0].height = 1536;
        rp.colors[0].stride_bytes = 2048u * 4u;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[0].sample_count = 1;

        std::vector<uint8_t> pl;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        const auto backed_batch = build_batch(kGen, {bp, ep}, {}, {}, {}, pl);

        NmPm4EmitConfig tiny_gmem{};
        tiny_gmem.chip_id = NM_ADRENO830_CHIP_ID;
        tiny_gmem.max_dwords_per_ib = 1200u;
        NmPm4SegmentedResult fb_res{};
        assert(nm_pm4_a830_emit_batch(
                   backed_batch.data(), backed_batch.size(), kGen, &tiny_gmem, &fb_res) ==
               NM_EMIT_OK);
        assert(fb_res.segment_count == 1u && fb_res.word_count <= tiny_gmem.max_dwords_per_ib);
        nm_pm4_a740_result_free(&fb_res);

        rp.colors[0].va = 0ULL;
        rp.colors[0].size_bytes = 0u;
        rp.colors[0].store_action = NM_STORE_ACTION_DONT_CARE;
        std::vector<uint8_t> ml_pl;
        NmCommandRecord ml_bp = bp;
        append_payload(ml_pl, &rp, sizeof(rp), &ml_bp.payload_offset, &ml_bp.payload_bytes);
        const auto memless_batch = build_batch(kGen, {ml_bp, ep}, {}, {}, {}, ml_pl);

        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(
                   memless_batch.data(), memless_batch.size(), kGen, &tiny_gmem, &res) ==
               NM_EMIT_ERR_UNSPLITTABLE_PASS);
        nm_pm4_a740_result_free(&res);
    }

    // Contract 7 (Phase 4): Public dispatcher (nm_pm4_a740_emit_batch with chip_id=A830)
    // dispatches valid Sysmem UBWC 5.0 batches cleanly now that UBWC_DIRECT is enabled,
    // while ineligible UBWC 5.0 formats (8bpp R8_UNORM) remain rejected.
    {
        NmA830Ubwc5Layout u_lay{};
        assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGBA8_UNORM, 1u, 1u, 1u, &u_lay) ==
               NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.colors[0].va = 0x110000000ULL;
        rp.colors[0].size_bytes = u_lay.total_bo_bytes;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = u_lay.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].sample_count = 1;

        std::vector<uint8_t> pl;
        NmCommandRecord c{};
        c.opcode = NM_CMD_BEGIN_PASS;
        c.inline_args[0] = 1;
        append_payload(pl, &rp, sizeof(rp), &c.payload_offset, &c.payload_bytes);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.inline_args[0] = 1;
        const auto batch = build_batch(kGen, {c, ep}, {}, {}, {}, pl);

        NmPm4SegmentedResult pub_res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), kGen, &cfg, &pub_res) ==
               NM_EMIT_OK);
        assert(pub_res.word_count > 0u && pub_res.segment_count == 1u);
        nm_pm4_a740_result_free(&pub_res);

        // Both public and isolated A830 emitters reject ineligible UBWC 5.0 formats (8bpp R8_UNORM).
        rp.colors[0].pixel_format = NM_FMT_R8_UNORM;
        std::vector<uint8_t> bad_pl;
        NmCommandRecord bad_c{};
        bad_c.opcode = NM_CMD_BEGIN_PASS;
        bad_c.inline_args[0] = 1;
        append_payload(bad_pl, &rp, sizeof(rp), &bad_c.payload_offset, &bad_c.payload_bytes);
        const auto bad_batch = build_batch(kGen, {bad_c, ep}, {}, {}, {}, bad_pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(bad_batch.data(), bad_batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        nm_pm4_a740_result_free(&res);
        assert(nm_pm4_a740_emit_batch(bad_batch.data(), bad_batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        // Verify public dispatcher preserves command opcode and tag=a8xx_unsupported_feature.
        const char *detail = nm_pm4_a740_last_error_detail();
        assert(detail != nullptr);
        char expected_op[32]{};
        std::snprintf(expected_op, sizeof(expected_op), "op=%u ", static_cast<unsigned>(NM_CMD_BEGIN_PASS));
        assert(std::strstr(detail, "a8xx_unsupported_feature") != nullptr);
        assert(std::strstr(detail, expected_op) != nullptr);
        nm_pm4_a740_result_free(&res);
    }

    // Contract 3: Unsplittable render pass exceeding max_dwords_per_ib must fail deterministically.
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.render_width = 64;
        rp.render_height = 64;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.colors[0].va = 0x110000000ULL;
        rp.colors[0].size_bytes = 65536;
        rp.colors[0].width = 64;
        rp.colors[0].height = 64;
        rp.colors[0].stride_bytes = 256;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[0].sample_count = 1;

        std::vector<uint8_t> pl;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1; // unsplittable
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);

        std::vector<uint32_t> big_consts(256u, 0x3F800000u); // 64 vec4s = 256 dwords per call
        NmCommandRecord cconst{};
        cconst.opcode = NM_CMD_SET_GRAPHICS_CONSTANTS;
        cconst.pass_id = 1;
        cconst.inline_args[0] = 0; // VS
        cconst.inline_args[1] = 0;
        append_payload(pl, big_consts.data(), big_consts.size() * 4u,
                       &cconst.payload_offset, &cconst.payload_bytes);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        const auto batch = build_batch(kGen, {bp, cconst, cconst, cconst, ep}, {}, {}, {}, pl);

        NmPm4EmitConfig tiny_cfg{};
        tiny_cfg.chip_id = NM_ADRENO830_CHIP_ID;
        tiny_cfg.max_dwords_per_ib = 700u; // enough to open pass, overflows mid-pass
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &tiny_cfg, &res) ==
               NM_EMIT_ERR_UNSPLITTABLE_PASS);
        nm_pm4_a740_result_free(&res);
    }

    // QCTDD10982019: VS per-wave pvtmem under-allocation in 3D pipeline must be rejected.
    {
        NmRenderPipelinePayload bad_pso{};
        bad_pso.vs_va = 0x110500000ULL;
        bad_pso.vs_instrlen = 1;
        bad_pso.fs_va = 0x110510000ULL;
        bad_pso.fs_instrlen = 1;
        bad_pso.sample_count = 1;
        bad_pso.mrt0_format = NM_FMT_RGBA8_UNORM;
        NmRenderPipelineMrtExtPayload empty_mrt{};
        empty_mrt.mrt_count = 1;
        empty_mrt.fs_depth_regid = 0xFC;
        empty_mrt.fs_smask_regid = 0xFC;
        empty_mrt.mrts[0].pixel_format = NM_FMT_RGBA8_UNORM;
        NmRenderPipelineLinkageExtPayload empty_link{};
        NmRenderPipelineExt2Payload bad_ext2{};
        bad_ext2.vs_pvtmem_va = 0x114000000ULL;
        bad_ext2.vs_pvtmem_size_per_item = 1024;
        bad_ext2.vs_pvtmem_total_size = 4u * 1024u * 1024u; // Too small for 2x per-wave (needs 8 MiB/SP)!
        bad_ext2.ext2_flags = NM_EXT2_FLAG_VS_PVT_PER_WAVE;
        uint32_t out_w[256]{};
        uint32_t out_n = 0u;
        assert(nm_pm4_a830_compile_pso_draw_state(&bad_pso, &empty_mrt, &empty_link, &bad_ext2,
                                                  out_w, 256u, &out_n) == NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }

    // Contract 7 (Phase 4): Public dispatcher routes valid A830 UBWC 5.0 2D blits cleanly,
    // while both isolated and public emitters reject narrow (< 16px) UBWC 5.0 blits.
    {
        NmA830Ubwc5Layout u_lay{};
        assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGBA8_UNORM, 1u, 1u, 1u, &u_lay) ==
               NM_EMIT_OK);
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.inline_args[0] = 0x100500000ULL;
        c.inline_args[1] = 64ULL | (64ULL << 32u);
        c.inline_args[2] = static_cast<uint64_t>(u_lay.pixel_pitch) |
                           (static_cast<uint64_t>(NM_FMT_RGBA8_UNORM) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48u);
        const auto batch = build_batch(kGen, {c}, {}, {}, {}, {});
        NmPm4SegmentedResult pub_res{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), kGen, &cfg, &pub_res) ==
               NM_EMIT_OK);
        assert(pub_res.word_count > 0u && pub_res.segment_count == 1u);
        nm_pm4_a740_result_free(&pub_res);

        // Width < 16 UBWC rejected by both isolated and public emitters.
        c.inline_args[1] = 8ULL | (64ULL << 32u);
        const auto narrow_batch = build_batch(kGen, {c}, {}, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch(narrow_batch.data(), narrow_batch.size(), kGen, &cfg, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        nm_pm4_a740_result_free(&res);
        assert(nm_pm4_a740_emit_batch(narrow_batch.data(), narrow_batch.size(), kGen, &cfg, &res) ==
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

void test_gmem_a830_planner_vsc_and_lrz() {
    // 1. 1080p RGBA8 + D32F fits in a SINGLE tile on Adreno 830's 12 MiB GMEM (0x9CC000 usable)!
    {
        NmA740Tiled63Layout d32_lay{};
        assert(nm_a740_compute_tiled63_layout(1920, 1080, NM_FMT_DEPTH32_FLOAT, 1, 1, &d32_lay) == NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 1920;
        rp.render_height = 1080;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = 0x120000000ULL;
        rp.colors[0].width = 1920;
        rp.colors[0].height = 1080;
        rp.colors[0].stride_bytes = 1920u * 4u;
        rp.colors[0].size_bytes = static_cast<uint64_t>(rp.colors[0].stride_bytes) * 1088u;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = 0x124000000ULL;
        rp.depth_stencil.width = 1920;
        rp.depth_stencil.height = 1080;
        rp.depth_stencil.stride_bytes = d32_lay.pixel_pitch;
        rp.depth_stencil.size_bytes = d32_lay.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;

        NmA740GmemTilePlan plan{};
        assert(nm_a830_plan_gmem_tiles_mrt_ex(&rp, nullptr, 0u, nullptr, &plan) == NM_EMIT_OK);
        assert(plan.total_tiles == 2u || plan.total_tiles == 1u);
        assert((plan.bin_w % NM_A830_TILE_ALIGN_W) == 0u);
        assert((plan.bin_h % NM_A830_TILE_ALIGN_H) == 0u);
        assert(plan.gmem_bytes_used <= NM_A830_GMEM_USABLE_BYTES);
    }

    // 2. OPD2413 native 3392x2400 RGBA8 + D32F multi-tile + VSC pipe planner.
    {
        NmA740Tiled63Layout c_lay{};
        NmA740Tiled63Layout d_lay{};
        assert(nm_a740_compute_tiled63_layout(3392, 2400, NM_FMT_RGBA8_UNORM, 1, 1, &c_lay) == NM_EMIT_OK);
        assert(nm_a740_compute_tiled63_layout(3392, 2400, NM_FMT_DEPTH32_FLOAT, 1, 1, &d_lay) == NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 3392;
        rp.render_height = 2400;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = 0x130000000ULL;
        rp.colors[0].width = 3392;
        rp.colors[0].height = 2400;
        rp.colors[0].stride_bytes = c_lay.pixel_pitch;
        rp.colors[0].size_bytes = c_lay.layer_size;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_TILED_6_3;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = 0x134000000ULL;
        rp.depth_stencil.width = 3392;
        rp.depth_stencil.height = 2400;
        rp.depth_stencil.stride_bytes = d_lay.pixel_pitch;
        rp.depth_stencil.size_bytes = d_lay.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;

        NmA740GmemTilePlan plan{};
        assert(nm_a830_plan_gmem_tiles_mrt_ex(&rp, nullptr, 0u, nullptr, &plan) == NM_EMIT_OK);
        assert(plan.total_tiles >= 6u && plan.total_tiles <= 12u);
        assert(plan.gmem_bytes_used <= NM_A830_GMEM_USABLE_BYTES);

        NmA740VscPlan vsc{};
        assert(nm_a830_plan_vsc_pipes(&plan, NM_A830_VSC_MIN_BO_BYTES, &vsc) == 1);
        assert(vsc.used_pipes >= 2u && vsc.used_pipes <= NM_A830_VSC_MAX_PIPES);
        assert(vsc.pipe_w * vsc.pipe_h <= 32u);
        assert(vsc.prim_strm_pitch > NM_A830_VSC_PAD_BYTES);
        assert(vsc.draw_strm_pitch > NM_A830_VSC_PAD_BYTES);
    }

    // 3. 1bpp Stencil8 doubles tile_align_w from 96 -> 192.
    {
        NmA740Tiled63Layout s_lay{};
        assert(nm_a740_compute_tiled63_layout(768, 512, NM_FMT_STENCIL8, 1, 1, &s_lay) == NM_EMIT_OK);
        NmRenderPassBeginPayload rp{};
        rp.has_depth_stencil = 1;
        rp.render_width = 768;
        rp.render_height = 512;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.depth_stencil.va = 0x138000000ULL;
        rp.depth_stencil.width = 768;
        rp.depth_stencil.height = 512;
        rp.depth_stencil.stride_bytes = s_lay.pixel_pitch;
        rp.depth_stencil.size_bytes = s_lay.layer_size;
        rp.depth_stencil.pixel_format = NM_FMT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;

        NmA740GmemTilePlan plan{};
        assert(nm_a830_plan_gmem_tiles_mrt_ex(&rp, nullptr, 0u, nullptr, &plan) == NM_EMIT_OK);
        assert((plan.bin_w % 192u) == 0u);
    }

    // 4. A830 3-slice LRZ layout exact checks (1x, 2x, 4x MSAA).
    {
        NmA830LrzLayout l1{}, l2{}, l4{};
        assert(nm_a830_compute_lrz_layout(1920, 1080, 1, 1, &l1) == NM_EMIT_OK);
        assert(nm_a830_compute_lrz_layout(1920, 1080, 2, 1, &l2) == NM_EMIT_OK);
        assert(nm_a830_compute_lrz_layout(1920, 1080, 4, 1, &l4) == NM_EMIT_OK);
        assert(l1.lrz_pitch == 96u); // ceil(1920/192)*8 = 80 -> align 32 = 96
        assert(l1.lrz_height == 3u * 9u * 16u); // 3 slices * ceil(1080/128)=9 * 16 = 432
        assert(l1.lrz_slice_pitch * 3u == l1.lrz_layer_size);
        assert(l1.lrz_total_size == l1.lrz_buffer_size * 2u + NM_A830_LRZ_FC_LAYOUT_BYTES);
        assert(l1.fc_fully_covered == 1u);
        assert(l2.lrz_height > l1.lrz_height);
        assert(l4.lrz_pitch > l1.lrz_pitch);
        assert(l4.fc_fully_covered == 1u);
    }

    std::printf("PASS: test_gmem_a830_planner_vsc_and_lrz\n");
}

void test_gmem_a830_full_vsc_lrz_ib2_and_export_rd(const char *rd_gmem_path) {
    constexpr uint64_t kGen = 19ULL;

    // 1. Precompile both normal and VS-only binning PSO SDS for Adreno 830.
    NmRenderPipelinePayload pso{};
    pso.vs_va = 0x110500000ULL;
    pso.vs_instrlen = 2;
    pso.vs_constlen_vec4s = 8;
    pso.vs_full_regs = 4;
    pso.vs_half_regs = 2;
    pso.vs_branchstack = 1;
    pso.fs_va = 0x110510000ULL;
    pso.fs_instrlen = 3;
    pso.fs_constlen_vec4s = 8;
    pso.fs_full_regs = 4;
    pso.fs_half_regs = 4;
    pso.fs_branchstack = 1;
    pso.vfd_vertex_regid = 0x00;
    pso.vfd_instance_regid = 0xFC;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 2;
    pso.vpc_stride = 8;
    pso.num_nonpos_var = 4;
    pso.ps_ij_persp_pixel_regid = 0x00;
    pso.ps_sysval_regs = 2;
    pso.ps_output_regid = 0x04;
    pso.mrt0_format = NM_FMT_RGBA8_UNORM;
    pso.color_write_mask = 0xFu;
    pso.sample_count = 1;
    pso.cull_mode = NM_CULL_BACK;
    pso.front_facing_cw = 1;

    NmRenderPipelineMrtExtPayload mrt_ext{};
    mrt_ext.mrt_count = 2;
    mrt_ext.fs_depth_regid = 0xFC;
    mrt_ext.fs_smask_regid = 0xFC;
    mrt_ext.mrts[0].pixel_format = NM_FMT_RGBA8_UNORM;
    mrt_ext.mrts[0].color_write_mask = 0xFu;
    mrt_ext.mrts[0].ps_output_regid = 0x04;
    mrt_ext.mrts[1].pixel_format = NM_FMT_RGBA16_FLOAT;
    mrt_ext.mrts[1].color_write_mask = 0xFu;
    mrt_ext.mrts[1].ps_output_regid = 0x08;

    NmRenderPipelineLinkageExtPayload link_ext{};
    link_ext.sp_out_reg_count = 1;
    link_ext.sp_vpc_dst_count = 1;
    link_ext.vs_out_reg[0] = 0x000F000Fu;
    link_ext.vs_vpc_dst[0] = 0x00000400u;
    for (uint32_t k = 0; k < 7; ++k) link_ext.fs_ij_regid[k] = 0xFCu;
    link_ext.fs_ij_regid[0] = 0x00u;
    link_ext.fs_face_regid = 0xFCu;
    link_ext.fs_sample_id_regid = 0xFCu;
    link_ext.fs_sample_mask_in_regid = 0xFCu;
    link_ext.fs_coord_xy_regid = 0xFCu;
    link_ext.fs_coord_zw_regid = 0xFCu;
    link_ext.fs_stencilref_regid = 0xFCu;
    link_ext.layer_loc = 255u;
    link_ext.viewport_loc = 255u;
    link_ext.primid_loc = 255u;
    link_ext.viewid_loc = 255u;

    NmRenderPipelineExt2Payload ext2{};
    ext2.clip_dist_03_loc = 255u;
    ext2.clip_dist_47_loc = 255u;

    uint32_t pso_sds_words[512]{};
    uint32_t pso_sds_n = 0u;
    assert(nm_pm4_a830_compile_pso_draw_state(&pso, &mrt_ext, &link_ext, &ext2,
                                              pso_sds_words, 512u, &pso_sds_n) == NM_EMIT_OK);
    assert(pso_sds_n > 16u);
    const ScanStats pso_scan = scan_a830_ib_stream(pso_sds_words, pso_sds_n);
    assert(!pso_scan.saw_a7xx_v2_reg_bug);

    uint32_t bin_sds_words[512]{};
    uint32_t bin_sds_n = 0u;
    assert(nm_pm4_a830_compile_pso_draw_state_binning(&pso, &mrt_ext, &link_ext, &ext2,
                                                      bin_sds_words, 512u, &bin_sds_n) == NM_EMIT_OK);
    assert(bin_sds_n > 8u && bin_sds_n < pso_sds_n);
    const ScanStats bin_scan = scan_a830_ib_stream(bin_sds_words, bin_sds_n);
    assert(!bin_scan.saw_a7xx_v2_reg_bug);

    // 2. Build a 3-pass GMEM CommandBatch covering:
    //    Pass 1: 2048x1536 multi-tile MRT0(RGBA8 TILE6_3) + MRT1(RGBA16F Linear) + D32S8(TILE6_3)
    //            Clear+Store + HW VSC + 3-slice LRZ + IB2 + binning SDS (inline_args[4])
    //    Pass 2: 2048x1536 multi-tile Load+Store -> cross-pass LRZ tracker reuse + partial_cond_skip
    //    Pass 3: 1024x768 MSAA 4x MRT0(RGBA8 fast resolve) + MRT1(RGBA16F store_cp_blit raw offset)
    //            + D32F + OQ counting
    NmA740Tiled63Layout c0_lay{};
    NmA740Tiled63Layout ds_lay{};
    uint64_t st_off = 0ULL;
    NmA740Tiled63Layout st_lay{};
    assert(nm_a740_compute_tiled63_layout(2048, 1536, NM_FMT_RGBA8_UNORM, 1, 1, &c0_lay) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(2048, 1536, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, &ds_lay) == NM_EMIT_OK);
    assert(nm_a740_compute_d32s8_stencil_plane(2048, 1536, ds_lay.pixel_pitch, 1, &st_off, &st_lay) == NM_EMIT_OK);

    NmRenderPassBeginPayload rp1{};
    rp1.color_count = 2;
    rp1.has_depth_stencil = 1;
    rp1.render_width = 2048;
    rp1.render_height = 1536;
    rp1.sample_count = 1;
    rp1.render_mode = NM_RENDER_MODE_GMEM;
    rp1.colors[0].va = 0x140000000ULL;
    rp1.colors[0].width = 2048;
    rp1.colors[0].height = 1536;
    rp1.colors[0].stride_bytes = c0_lay.pixel_pitch;
    rp1.colors[0].size_bytes = c0_lay.layer_size;
    rp1.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
    rp1.colors[0].layout = NM_LAYOUT_TILED_6_3;
    rp1.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp1.colors[0].store_action = NM_STORE_ACTION_STORE;
    rp1.colors[0].clear_value[3] = 0x3F800000u;
    // Align width/height to 96x32 for Pass 1 MRT1 linear so Pass 1 has 0 cp_blit_store,
    // exercising fast BLIT_EVENT_STORE + HW VSC + IB2.
    const uint32_t p1_w = 2112u; // multiple of 96 (22 * 96)
    const uint32_t p1_h = 1536u; // multiple of 32 (48 * 32)
    assert(nm_a740_compute_tiled63_layout(p1_w, p1_h, NM_FMT_RGBA8_UNORM, 1, 1, &c0_lay) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(p1_w, p1_h, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, &ds_lay) == NM_EMIT_OK);
    assert(nm_a740_compute_d32s8_stencil_plane(p1_w, p1_h, ds_lay.pixel_pitch, 1, &st_off, &st_lay) == NM_EMIT_OK);
    rp1.render_width = p1_w;
    rp1.render_height = p1_h;
    rp1.colors[0].width = p1_w;
    rp1.colors[0].height = p1_h;
    rp1.colors[0].stride_bytes = c0_lay.pixel_pitch;
    rp1.colors[0].size_bytes = c0_lay.layer_size;
    rp1.colors[1].va = 0x144000000ULL;
    rp1.colors[1].width = p1_w;
    rp1.colors[1].height = p1_h;
    rp1.colors[1].stride_bytes = p1_w * 8u;
    rp1.colors[1].size_bytes = static_cast<uint64_t>(rp1.colors[1].stride_bytes) * p1_h;
    rp1.colors[1].pixel_format = NM_FMT_RGBA16_FLOAT;
    rp1.colors[1].layout = NM_LAYOUT_LINEAR;
    rp1.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
    rp1.colors[1].store_action = NM_STORE_ACTION_STORE;
    rp1.depth_stencil.va = 0x148000000ULL;
    rp1.depth_stencil.width = p1_w;
    rp1.depth_stencil.height = p1_h;
    rp1.depth_stencil.stride_bytes = ds_lay.pixel_pitch;
    rp1.depth_stencil.size_bytes = st_off + st_lay.layer_size;
    rp1.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
    rp1.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp1.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp1.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp1.depth_stencil.clear_value[0] = 0x3F800000u;
    rp1.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                              (NM_LOAD_ACTION_CLEAR << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                              (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
    rp1.stencil_clear_value = 0x11u;

    NmRenderPassBeginPayload rp2 = rp1;
    rp2.colors[0].load_action = NM_LOAD_ACTION_LOAD;
    rp2.colors[1].load_action = NM_LOAD_ACTION_LOAD;
    rp2.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
    rp2.depth_stencil.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                              (NM_LOAD_ACTION_LOAD << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                              (NM_STORE_ACTION_STORE << NM_ATT_FLAG_STENCIL_STORE_SHIFT);

    // Pass 3: MSAA 4x 1024x768 with MRT0 RGBA8 fast resolve + MRT1 RGBA16F store_cp_blit resolve + OQ.
    NmA740Tiled63Layout ms0_lay{}, ms1_lay{}, msd_lay{};
    assert(nm_a740_compute_tiled63_layout(1024, 768, NM_FMT_RGBA8_UNORM, 4, 1, &ms0_lay) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(1024, 768, NM_FMT_RGBA16_FLOAT, 4, 1, &ms1_lay) == NM_EMIT_OK);
    assert(nm_a740_compute_tiled63_layout(1024, 768, NM_FMT_DEPTH32_FLOAT, 4, 1, &msd_lay) == NM_EMIT_OK);
    NmRenderPassBeginPayload rp3{};
    rp3.color_count = 2;
    rp3.has_depth_stencil = 1;
    rp3.render_width = 1024;
    rp3.render_height = 768;
    rp3.sample_count = 4;
    rp3.render_mode = NM_RENDER_MODE_GMEM;
    rp3.colors[0].va = 0x150000000ULL;
    rp3.colors[0].width = 1024;
    rp3.colors[0].height = 768;
    rp3.colors[0].stride_bytes = ms0_lay.pixel_pitch;
    rp3.colors[0].size_bytes = ms0_lay.layer_size;
    rp3.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
    rp3.colors[0].layout = NM_LAYOUT_TILED_6_3;
    rp3.colors[0].sample_count = 4;
    rp3.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp3.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
    rp3.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;
    rp3.colors[1].va = 0x154000000ULL;
    rp3.colors[1].width = 1024;
    rp3.colors[1].height = 768;
    rp3.colors[1].stride_bytes = ms1_lay.pixel_pitch;
    rp3.colors[1].size_bytes = ms1_lay.layer_size;
    rp3.colors[1].pixel_format = NM_FMT_RGBA16_FLOAT;
    rp3.colors[1].layout = NM_LAYOUT_TILED_6_3;
    rp3.colors[1].sample_count = 4;
    rp3.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
    rp3.colors[1].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
    rp3.colors[1].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;
    rp3.depth_stencil.va = 0x158000000ULL;
    rp3.depth_stencil.width = 1024;
    rp3.depth_stencil.height = 768;
    rp3.depth_stencil.stride_bytes = msd_lay.pixel_pitch;
    rp3.depth_stencil.size_bytes = msd_lay.layer_size;
    rp3.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp3.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp3.depth_stencil.sample_count = 4;
    rp3.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp3.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
    rp3.depth_stencil.clear_value[0] = 0x3F800000u;

    NmRenderPassAttachmentDesc res0{};
    res0.va = 0x15C000000ULL;
    res0.width = 1056; // >= align_up(1024, 96) so fast BLIT_EVENT_STORE resolve applies
    res0.height = 768;
    res0.stride_bytes = 1056u * 4u;
    res0.size_bytes = static_cast<uint64_t>(res0.stride_bytes) * 768u;
    res0.pixel_format = NM_FMT_RGBA8_UNORM;
    res0.layout = NM_LAYOUT_LINEAR;
    res0.sample_count = 1;

    NmRenderPassAttachmentDesc res1{};
    res1.va = 0x15E000000ULL;
    res1.width = 1024;
    res1.height = 768;
    res1.stride_bytes = 1024u * 8u;
    res1.size_bytes = static_cast<uint64_t>(res1.stride_bytes) * 768u;
    res1.pixel_format = NM_FMT_RGBA16_FLOAT; // forces Gen8 TILE6_2 store_cp_blit!
    res1.layout = NM_LAYOUT_LINEAR;
    res1.sample_count = 1;

    std::vector<uint8_t> pl;
    std::vector<NmCommandRecord> cmds;

    auto push_pipe = [&](uint32_t pid, bool use_sds) {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bp.pass_id = pid;
        if (use_sds) {
            bp.inline_args[2] = 0x110600000ULL;
            bp.inline_args[3] = pso_sds_n;
            bp.inline_args[4] = bin_sds_n;
        }
        uint32_t off = static_cast<uint32_t>(pl.size());
        auto append_raw = [&](const void *src, size_t sz) {
            const size_t cur = pl.size();
            pl.resize(cur + sz);
            std::memcpy(pl.data() + cur, src, sz);
        };
        append_raw(&pso, sizeof(pso));
        append_raw(&mrt_ext, sizeof(mrt_ext));
        append_raw(&link_ext, sizeof(link_ext));
        append_raw(&ext2, sizeof(ext2));
        bp.payload_offset = off;
        bp.payload_bytes = static_cast<uint32_t>(pl.size() - off);
        cmds.push_back(bp);
    };

    auto push_vp = [&](uint32_t pid, uint32_t w, uint32_t h) {
        NmViewportScissorPayload vp{};
        vp.width = static_cast<float>(w);
        vp.height = static_cast<float>(h);
        vp.znear = 0.0f;
        vp.zfar = 1.0f;
        vp.scissor_w = w;
        vp.scissor_h = h;
        vp.viewport_count = 1;
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        c.pass_id = pid;
        append_payload(pl, &vp, sizeof(vp), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    };

    auto push_ds = [&](uint32_t pid, bool z_write, bool sten) {
        NmDepthStencilPayload ds{};
        ds.depth_test_enable = 1;
        ds.depth_write_enable = z_write ? 1u : 0u;
        ds.depth_compare_func = NM_COMPARE_LESS;
        if (sten) {
            ds.stencil_enable = 1;
            ds.stencil_front_word = (1u << 16u) | NM_COMPARE_ALWAYS | (2u << 8u);
            ds.stencil_back_word = ds.stencil_front_word;
            ds.stencil_read_write_mask = 0xFFFFFFFFu;
            ds.stencil_ref = 0x5A5Au;
        }
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
        c.pass_id = pid;
        append_payload(pl, &ds, sizeof(ds), &c.payload_offset, &c.payload_bytes);
        cmds.push_back(c);
    };

    auto push_draw = [&](uint32_t pid, uint32_t vcnt) {
        NmCommandRecord d{};
        d.opcode = NM_CMD_DRAW_PRIMITIVES;
        d.pass_id = pid;
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = static_cast<uint64_t>(vcnt) << 32u;
        d.inline_args[2] = 1ULL;
        cmds.push_back(d);
    };

    // Pass 1 (CLEAR + VSC + 3-slice LRZ + IB2 + Binning SDS)
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1;
        bp.inline_args[0] = 1;
        bp.inline_args[1] = 1;
        append_payload(pl, &rp1, sizeof(rp1), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);
        push_pipe(1, true);
        push_vp(1, p1_w, p1_h);
        push_ds(1, true, true);
        push_draw(1, 36);
        push_draw(1, 72);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1;
        ep.inline_args[0] = 1;
        cmds.push_back(ep);
    }

    // Separate Pass 1 and Pass 2 with a barrier so Pass 2 explicitly exercises cross-pass
    // LRZ tracker reuse rather than fusing into Pass 1 via OPT-C.
    {
        NmCommandRecord bar{};
        bar.opcode = NM_CMD_BARRIER;
        bar.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        cmds.push_back(bar);
    }

    // Pass 2 (LOAD + cross-pass LRZ tracker reuse + partial_cond_skip)
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 2;
        bp.inline_args[0] = 2;
        bp.inline_args[1] = 1;
        append_payload(pl, &rp2, sizeof(rp2), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);
        push_pipe(2, false);
        push_vp(2, p1_w, p1_h);
        push_ds(2, false, false);
        push_draw(2, 18);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 2;
        ep.inline_args[0] = 2;
        cmds.push_back(ep);
    }

    // Pass 3 (MSAA 4x fast resolve + RGBA16F store_cp_blit + OQ)
    {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 3;
        bp.inline_args[0] = 3;
        bp.inline_args[1] = 1;
        bp.inline_args[3] = 0x160000000ULL;
        bp.inline_args[4] = 64ULL;
        uint32_t off = static_cast<uint32_t>(pl.size());
        auto append_raw = [&](const void *src, size_t sz) {
            const size_t cur = pl.size();
            pl.resize(cur + sz);
            std::memcpy(pl.data() + cur, src, sz);
        };
        append_raw(&rp3, sizeof(rp3));
        append_raw(&res0, sizeof(res0));
        append_raw(&res1, sizeof(res1));
        bp.payload_offset = off;
        bp.payload_bytes = static_cast<uint32_t>(pl.size() - off);
        cmds.push_back(bp);
        push_pipe(3, false);
        push_vp(3, 1024, 768);
        push_ds(3, true, false);
        NmCommandRecord oq_on{};
        oq_on.opcode = NM_CMD_SET_VISIBILITY_RESULT;
        oq_on.pass_id = 3;
        oq_on.inline_args[0] = NM_VISIBILITY_RESULT_COUNTING;
        oq_on.inline_args[1] = 0ULL;
        cmds.push_back(oq_on);
        push_draw(3, 6);
        NmCommandRecord oq_off{};
        oq_off.opcode = NM_CMD_SET_VISIBILITY_RESULT;
        oq_off.pass_id = 3;
        oq_off.inline_args[0] = NM_VISIBILITY_RESULT_DISABLED;
        cmds.push_back(oq_off);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 3;
        ep.inline_args[0] = 3;
        cmds.push_back(ep);
    }

    const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);

    NmPm4LrzTracker tracker{};
    tracker.slot_bytes = 512u * 1024u;
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    cfg.max_dwords_per_ib = 32768u;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2;
    cfg.lrz_scratch_va = 0x170000000ULL;
    cfg.lrz_scratch_bytes = 4u * 1024u * 1024u;
    cfg.lrz_tracker = &tracker;
    cfg.vsc_bo_va = 0x180000000ULL;
    cfg.vsc_bo_bytes = NM_A830_VSC_MIN_BO_BYTES;

    NmPm4OqConfig oq_cfg{};
    oq_cfg.scratch_va = 0x190000000ULL;
    oq_cfg.scratch_bytes = 1024u;

    NmPm4SegmentedResult res{};
    assert(nm_pm4_a830_emit_batch_with_oq(batch.data(), batch.size(), kGen, &cfg, &oq_cfg, &res) ==
           NM_EMIT_OK);
    assert(res.segment_count >= 1u);
    assert(res.word_count > 1000u);
    assert(res.ib2_word_count > 0u);
    assert(res.ib2_patch_count > 0u);

    // Cross-pass LRZ tracker slot 0 must stay valid after Pass 1 CLEAR+STORE + Pass 2 LOAD+STORE.
    assert(tracker.slots[0].valid == 1u);
    assert(tracker.slots[0].depth_va == rp1.depth_stencil.va);

    // Exhaustive CP_PROTECT + A8XX register scan across IB1 segments AND IB2 streams!
    ScanStats total{};
    for (uint32_t s = 0u; s < res.segment_count; ++s) {
        const auto &seg = res.segments[s];
        const ScanStats ss = scan_a830_ib_stream(res.words + seg.word_offset, seg.word_count);
        assert(!ss.saw_a7xx_v2_reg_bug);
        assert(!ss.saw_tiled63_wxyz_bug);
        assert(!ss.saw_tile62_gmem_base_bug);
        total.reg_writes += ss.reg_writes;
        total.cp_indirect_buffer_count += ss.cp_indirect_buffer_count;
        total.cp_set_bin_data5_offset_count += ss.cp_set_bin_data5_offset_count;
        total.cp_mem_to_oc_mem_count += ss.cp_mem_to_oc_mem_count;
        total.cp_cond_reg_exec_count += ss.cp_cond_reg_exec_count;
        total.bin_visibility_count += ss.bin_visibility_count;
        total.bin_render_start_gmem_count += ss.bin_render_start_gmem_count;
        total.bin_resolve_count += ss.bin_resolve_count;
        total.bin_render_end_count += ss.bin_render_end_count;
        total.cp_blit_count += ss.cp_blit_count;
        total.saw_ccu_cache_cntl_sysmem |= ss.saw_ccu_cache_cntl_sysmem;
        total.saw_ccu_cache_cntl_gmem |= ss.saw_ccu_cache_cntl_gmem;
        total.saw_vpc_attr_gmem_mode |= ss.saw_vpc_attr_gmem_mode;
        total.saw_vpc_pos_gmem_mode |= ss.saw_vpc_pos_gmem_mode;
        total.saw_vpc_bv_pos_gmem_mode |= ss.saw_vpc_bv_pos_gmem_mode;
        total.saw_tpl1_bin_size |= ss.saw_tpl1_bin_size;
        total.saw_rb_mrt_gmem_dim |= ss.saw_rb_mrt_gmem_dim;
        total.saw_rb_depth_gmem_dim |= ss.saw_rb_depth_gmem_dim;
        total.saw_gras_lrz_slice_pitch |= ss.saw_gras_lrz_slice_pitch;
        total.saw_vsc_bin_size |= ss.saw_vsc_bin_size;
        total.saw_tile62_a2d_src |= ss.saw_tile62_a2d_src;
    }
    const ScanStats ib2_scan = scan_a830_ib_stream(res.ib2_words, res.ib2_word_count);
    assert(!ib2_scan.saw_a7xx_v2_reg_bug);
    assert(ib2_scan.draw_indx_offset_count >= 4u);

    assert(total.saw_ccu_cache_cntl_gmem);
    assert(total.saw_ccu_cache_cntl_sysmem);
    assert(total.saw_vpc_attr_gmem_mode);
    assert(total.saw_vpc_pos_gmem_mode);
    assert(total.saw_vpc_bv_pos_gmem_mode);
    assert(total.saw_tpl1_bin_size);
    assert(total.saw_rb_mrt_gmem_dim);
    assert(total.saw_rb_depth_gmem_dim);
    assert(total.saw_gras_lrz_slice_pitch);
    assert(total.saw_vsc_bin_size);
    assert(total.saw_tile62_a2d_src);
    assert(total.cp_indirect_buffer_count >= 6u);
    assert(total.cp_set_bin_data5_offset_count >= 6u);
    assert(total.cp_mem_to_oc_mem_count >= 3u);
    assert(total.cp_cond_reg_exec_count >= 4u);
    assert(total.bin_visibility_count >= 3u);
    assert(total.bin_render_start_gmem_count >= 6u);
    assert(total.bin_resolve_count >= 6u);
    assert(total.bin_render_end_count >= 6u);
    assert(total.cp_blit_count >= 2u); // Pass 3 RGBA16F MSAA 4x store_cp_blit across tiles!

    if (rd_gmem_path && rd_gmem_path[0] != '\0') {
        assert(nm_pm4_a830_write_rd(&res, 0x106000000ULL, rd_gmem_path) == NM_EMIT_OK);
    }

    const uint32_t words_n = res.word_count;
    const uint32_t ib2_n = res.ib2_word_count;
    const uint32_t patches_n = res.ib2_patch_count;
    nm_pm4_a740_result_free(&res);
    std::printf("PASS: test_gmem_a830_full_vsc_lrz_ib2_and_export_rd (ib1=%u dw, ib2=%u dw, patches=%u, tiles=%u, cond_exec=%u, cp_blits=%u)\n",
                words_n, ib2_n, patches_n, total.bin_render_start_gmem_count,
                total.cp_cond_reg_exec_count, total.cp_blit_count);
}

void test_gmem_a830_oq_disables_lrz() {
    // Regression test for live Adreno 830 silicon behavior:
    // In GMEM binning mode, the binning pass writes depth for all draws in the pass into LRZ,
    // which would early-reject fragments of an earlier OQ-counted draw during tile replay and
    // under-count ZPASS_DONE. Verify LRZ is disabled (and any cached tracker slot invalidated)
    // whenever a GMEM pass has active occlusion queries, while remaining enabled without OQ.
    constexpr uint64_t kGen = 41ULL;
    NmA740Tiled63Layout d_lay{};
    assert(nm_a740_compute_tiled63_layout(1056u, 768u, NM_FMT_DEPTH32_FLOAT, 4u, 1u, &d_lay) == NM_EMIT_OK);
    NmA740Tiled63Layout c_lay{};
    assert(nm_a740_compute_tiled63_layout(1056u, 768u, NM_FMT_RGBA8_UNORM, 4u, 1u, &c_lay) == NM_EMIT_OK);

    NmRenderPassBeginPayload rp{};
    rp.color_count = 1u;
    rp.has_depth_stencil = 1u;
    rp.render_width = 1056u;
    rp.render_height = 768u;
    rp.sample_count = 4u;
    rp.render_mode = NM_RENDER_MODE_GMEM;
    rp.colors[0].va = 0x160000000ULL;
    rp.colors[0].width = 1056u;
    rp.colors[0].height = 768u;
    rp.colors[0].stride_bytes = c_lay.pixel_pitch;
    rp.colors[0].size_bytes = c_lay.layer_size;
    rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_TILED_6_3;
    rp.colors[0].sample_count = 4u;
    rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
    rp.colors[0].store_action = NM_STORE_ACTION_DONT_CARE;
    rp.depth_stencil.va = 0x164000000ULL;
    rp.depth_stencil.width = 1056u;
    rp.depth_stencil.height = 768u;
    rp.depth_stencil.stride_bytes = d_lay.pixel_pitch;
    rp.depth_stencil.size_bytes = d_lay.layer_size;
    rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
    rp.depth_stencil.layout = NM_LAYOUT_TILED_6_3;
    rp.depth_stencil.sample_count = 4u;
    rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
    rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
    rp.depth_stencil.clear_value[0] = 0x3F800000u;

    NmRenderPipelinePayload pso{};
    pso.vs_va = 0x168000000ULL;
    pso.vs_instrlen = 2u;
    pso.vs_constlen_vec4s = 4u;
    pso.vs_full_regs = 2u;
    pso.vs_branchstack = 1u;
    pso.fs_va = 0x168010000ULL;
    pso.fs_instrlen = 2u;
    pso.fs_constlen_vec4s = 4u;
    pso.fs_full_regs = 2u;
    pso.fs_branchstack = 1u;
    pso.vfd_vertex_regid = 0x00u;
    pso.vfd_instance_regid = 0xFCu;
    pso.pos_loc = 0u;
    pso.psize_loc = 255u;
    pso.vs_out_count = 1u;
    pso.vpc_stride = 4u;
    pso.ps_ij_persp_pixel_regid = 0xFCu;
    pso.ps_output_regid = 0x00u;
    pso.mrt0_format = NM_FMT_RGBA8_UNORM;
    pso.sample_count = 4u;
    pso.color_write_mask = 0xFu;

    NmViewportScissorPayload vp{};
    vp.width = 1056.0f;
    vp.height = 768.0f;
    vp.znear = 0.0f;
    vp.zfar = 1.0f;
    vp.scissor_w = 1056u;
    vp.scissor_h = 768u;
    vp.viewport_count = 1u;

    NmDepthStencilPayload ds{};
    ds.depth_test_enable = 1u;
    ds.depth_write_enable = 1u;
    ds.depth_compare_func = NM_COMPARE_LESS;

    auto run_case = [&](bool with_oq, bool *out_saw_lrz, uint8_t *out_slot_valid) {
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.inline_args[1] = 1u;
        if (with_oq) {
            bp.inline_args[3] = 0x16C000000ULL;
            bp.inline_args[4] = 64ULL;
        }
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);

        NmCommandRecord sp{};
        sp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        sp.pass_id = 1u;
        append_payload(pl, &pso, sizeof(pso), &sp.payload_offset, &sp.payload_bytes);
        cmds.push_back(sp);

        NmCommandRecord sv{};
        sv.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        sv.pass_id = 1u;
        append_payload(pl, &vp, sizeof(vp), &sv.payload_offset, &sv.payload_bytes);
        cmds.push_back(sv);

        NmCommandRecord sd{};
        sd.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
        sd.pass_id = 1u;
        append_payload(pl, &ds, sizeof(ds), &sd.payload_offset, &sd.payload_bytes);
        cmds.push_back(sd);

        if (with_oq) {
            NmCommandRecord oq_on{};
            oq_on.opcode = NM_CMD_SET_VISIBILITY_RESULT;
            oq_on.pass_id = 1u;
            oq_on.inline_args[0] = NM_VISIBILITY_RESULT_COUNTING;
            oq_on.inline_args[1] = 0ULL;
            cmds.push_back(oq_on);
        }
        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 1u;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = 6ULL << 32u;
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);
        if (with_oq) {
            NmCommandRecord oq_off{};
            oq_off.opcode = NM_CMD_SET_VISIBILITY_RESULT;
            oq_off.pass_id = 1u;
            oq_off.inline_args[0] = NM_VISIBILITY_RESULT_DISABLED;
            cmds.push_back(oq_off);
            cmds.push_back(dr);
        }
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);

        NmPm4LrzTracker tracker{};
        tracker.slot_bytes = 512u * 1024u;
        // Pre-seed slot 0 with depth_stencil.va to verify OQ invalidates stale cross-pass LRZ.
        tracker.slots[0].valid = 1u;
        tracker.slots[0].depth_va = rp.depth_stencil.va;
        tracker.slots[0].lrz_buf_va = 0x170000000ULL;
        tracker.slots[0].width = rp.render_width;
        tracker.slots[0].height = rp.render_height;
        tracker.slots[0].pixel_format = rp.depth_stencil.pixel_format;

        NmPm4EmitConfig cfg{};
        cfg.chip_id = NM_ADRENO830_CHIP_ID;
        cfg.max_dwords_per_ib = 32768u;
        cfg.lrz_scratch_va = 0x170000000ULL;
        cfg.lrz_scratch_bytes = 4u * 1024u * 1024u;
        cfg.lrz_tracker = &tracker;
        cfg.vsc_bo_va = 0x180000000ULL;
        cfg.vsc_bo_bytes = NM_A830_VSC_MIN_BO_BYTES;

        NmPm4OqConfig oq_cfg{};
        oq_cfg.scratch_va = 0x190000000ULL;
        oq_cfg.scratch_bytes = 1024u;

        NmPm4SegmentedResult res{};
        assert(nm_pm4_a830_emit_batch_with_oq(batch.data(), batch.size(), kGen, &cfg, &oq_cfg, &res) ==
               NM_EMIT_OK);
        bool saw_lrz = false;
        for (uint32_t s = 0u; s < res.segment_count; ++s) {
            const ScanStats ss =
                scan_a830_ib_stream(res.words + res.segments[s].word_offset, res.segments[s].word_count);
            assert(!ss.saw_a7xx_v2_reg_bug);
            saw_lrz |= ss.saw_gras_lrz_slice_pitch;
        }
        *out_saw_lrz = saw_lrz;
        *out_slot_valid = tracker.slots[0].valid;
        nm_pm4_a740_result_free(&res);
    };

    bool saw_lrz_with_oq = true;
    uint8_t slot_valid_with_oq = 1u;
    run_case(true, &saw_lrz_with_oq, &slot_valid_with_oq);
    assert(!saw_lrz_with_oq);
    assert(slot_valid_with_oq == 0u);

    bool saw_lrz_no_oq = false;
    uint8_t slot_valid_no_oq = 0u;
    run_case(false, &saw_lrz_no_oq, &slot_valid_no_oq);
    assert(saw_lrz_no_oq);
    assert(slot_valid_no_oq == 1u);

    std::printf("PASS: test_gmem_a830_oq_disables_lrz (OQ disables GMEM binning LRZ & invalidates tracker; non-OQ enables LRZ)\n");
}

void test_ubwc5_a830_layout_matrix() {
    NmA830Ubwc5Config cfg{};
    nm_a830_ubwc5_default_config(&cfg);
    assert(cfg.ubwc_version == 5u);
    assert(cfg.highest_bank_bit == 16u);
    assert(cfg.ubwc_swizzle == 6u);
    assert(cfg.macrotile_mode == 1u);
    assert(cfg.min_access_length == 32u);

    // 1. OPD2413 native 3392x2400 BGRA8 UBWC 5.0
    NmA830Ubwc5Layout disp{};
    assert(nm_a830_compute_ubwc5_layout(3392u, 2400u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &disp) ==
           NM_EMIT_OK);
    assert(disp.block_width == 16u && disp.block_height == 4u && disp.cpp == 4u);
    assert(disp.pitchalign_rel == 2u);
    assert(disp.pixel_pitch == 13568u);
    assert(disp.pixel_height_aligned == 2400u);
    assert(disp.flag_pitch == 256u);
    assert(disp.flag_height_aligned == 608u);
    assert(disp.flag_layer_size == 155648u);
    assert(disp.pixel_offset == 155648u);
    assert(disp.flag_logw == 8u && disp.flag_logh == 10u);
    assert((disp.tpl_flag_pitch_reg_val & 0xFFFFFF00u) == 0u);
    assert(disp.tpl_flag_pitch_reg_val == (256u >> 6u));
    assert(disp.flag_pitch_reg_val != disp.tpl_flag_pitch_reg_val);

    // 2. RG8 2-component special 16x8 block + height_align=32, pitchalign_rel=1
    NmA830Ubwc5Layout rg8{};
    assert(nm_a830_compute_ubwc5_layout(128u, 64u, NM_FMT_RG8_UNORM, 1u, 1u, 1u, &rg8) == NM_EMIT_OK);
    assert(rg8.block_width == 16u && rg8.block_height == 8u && rg8.cpp == 2u);
    assert(rg8.pitchalign_rel == 1u && rg8.pixel_pitch == 256u && rg8.pixel_height_aligned == 64u);

    // 3. A830 UBWC 5.0 enables SNORM + RGB565 + MSAA 4x; rejects 8bpp (R8/A8/S8), RGB9E5, width<16, 64B cpp.
    NmA830Ubwc5Layout tmp{};
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGBA8_SNORM, 1u, 1u, 1u, &tmp) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_B5G6R5_UNORM, 1u, 1u, 1u, &tmp) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGBA16_FLOAT, 4u, 1u, 1u, &tmp) == NM_EMIT_OK);
    assert(tmp.block_width == 4u && tmp.block_height == 2u && tmp.cpp == 32u);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_R8_UNORM, 1u, 1u, 1u, &tmp) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_A8_UNORM, 1u, 1u, 1u, &tmp) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_STENCIL8, 1u, 1u, 1u, &tmp) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGB9E5_FLOAT, 1u, 1u, 1u, &tmp) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    assert(nm_a830_compute_ubwc5_layout(64u, 64u, NM_FMT_RGBA32_FLOAT, 4u, 1u, 1u, &tmp) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    assert(nm_a830_compute_ubwc5_layout(8u, 64u, NM_FMT_RGBA8_UNORM, 1u, 1u, 1u, &tmp) ==
           NM_EMIT_ERR_UNSUPPORTED_FEATURE);

    // 4. Multi-mip + multi-layer UBWC 5.0 (300x200 5 mips, 2 layers)
    NmA830Ubwc5MipLayout mip{};
    assert(nm_a830_compute_ubwc5_mip_layout(300u, 200u, NM_FMT_RGBA8_UNORM, 1u, 5u, 2u, &mip) ==
           NM_EMIT_OK);
    assert(mip.mip_levels == 5u && mip.layers == 2u);
    assert(mip.base.flag_pitch == 64u);
    assert(mip.base.flag_height_aligned == 64u);
    assert(mip.flag_level_offset[0] == 0u && mip.flag_level_offset[1] == 4096u);
    assert(mip.base.flag_layer_size == 5u * 4096u);
    assert(mip.base.flag_total_bytes == 10u * 4096u);
    assert(mip.base.pixel_offset == 10u * 4096u);

    // 5. Combined D32F_S8 UBWC 5.0 layout includes trailing TILE6_3 stencil plane.
    NmA830Ubwc5Layout d32s8{};
    assert(nm_a830_compute_ubwc5_layout(256u, 256u, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1u, 1u, 1u, &d32s8) ==
           NM_EMIT_OK);
    uint64_t st_off = 0ULL;
    NmA740Tiled63Layout st_lay{};
    assert(nm_a830_compute_d32s8_stencil_plane_ubwc5(256u, 256u, 1u, &st_off, &st_lay) == NM_EMIT_OK);
    assert(st_off == d32s8.pixel_offset + d32s8.pixel_layer_size);
    assert(d32s8.total_bo_bytes == st_off + st_lay.layer_size);

    // 5. Chip-dispatched UBWC wrappers route A830 -> UBWC 5.0 (SNORM/RGB565 OK), A740 -> UBWC 4.0,
    //    and reject unknown chips.
    {
        NmA740Ubwc4Layout u_chip830{}, u_chip740{};
        assert(nm_compute_ubwc_layout_for_chip(NM_ADRENO830_CHIP_ID, 128u, 128u, NM_FMT_RGBA8_SNORM,
                                               1u, 1u, 1u, &u_chip830) == NM_EMIT_OK);
        assert(u_chip830.pixel_pitch > 0u && u_chip830.total_bo_bytes > 0u);
        assert(nm_compute_ubwc_layout_for_chip(NM_ADRENO740_CHIP_ID, 128u, 128u, NM_FMT_RGBA8_SNORM,
                                               1u, 1u, 1u, &u_chip740) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        assert(nm_compute_ubwc_layout_for_chip(0xDEADBEEFu, 128u, 128u, NM_FMT_BGRA8_UNORM,
                                               1u, 1u, 1u, &u_chip740) == NM_EMIT_ERR_UNSUPPORTED_FEATURE);
        NmA740Ubwc4MipLayout m_chip830{};
        assert(nm_compute_ubwc_mip_layout_for_chip(NM_ADRENO830_CHIP_ID, 300u, 200u, NM_FMT_RGBA8_UNORM,
                                                   1u, 5u, 2u, &m_chip830) == NM_EMIT_OK);
        assert(m_chip830.base.total_bo_bytes == mip.base.total_bo_bytes);
        uint64_t st_off830 = 0ULL;
        NmA740Tiled63Layout st_lay830{};
        assert(nm_compute_d32s8_stencil_plane_ubwc_for_chip(NM_ADRENO830_CHIP_ID, 256u, 256u, 1u,
                                                            &st_off830, &st_lay830) == NM_EMIT_OK);
        assert(st_off830 > 0ULL && st_lay830.layer_size > 0u);
    }

    std::printf("PASS: test_ubwc5_a830_layout_matrix\n");
}

void test_ubwc5_a830_full_and_export_rd(const char *rd_ubwc_path) {
    constexpr uint64_t kGen = 45ULL;

    // Layouts for all UBWC 5.0 test surfaces.
    NmA830Ubwc5Layout u_bgra{}, u_f16{}, u_snorm{}, u_565{}, u_d32s8{};
    NmA830Ubwc5Layout u_msaa_c{}, u_msaa_f16{}, u_msaa_d{}, u_res_c{}, u_res_f16{};
    NmA830Ubwc5MipLayout u_mip{};
    assert(nm_a830_compute_ubwc5_layout(192u, 128u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u_bgra) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(192u, 128u, NM_FMT_RGBA16_FLOAT, 1u, 1u, 1u, &u_f16) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(192u, 128u, NM_FMT_RGBA8_SNORM, 1u, 1u, 1u, &u_snorm) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(192u, 128u, NM_FMT_B5G6R5_UNORM, 1u, 1u, 1u, &u_565) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(192u, 128u, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1u, 1u, 1u, &u_d32s8) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_mip_layout(128u, 128u, NM_FMT_RGBA8_UNORM, 1u, 4u, 2u, &u_mip) == NM_EMIT_OK);

    // GMEM multi-tile UBWC 5.0 surfaces (2112x1536 -> multiple 96x32-aligned tiles)
    NmA830Ubwc5Layout g_bgra{}, g_f16{}, g_d32s8{};
    assert(nm_a830_compute_ubwc5_layout(2112u, 1536u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &g_bgra) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(2112u, 1536u, NM_FMT_RGBA16_FLOAT, 1u, 1u, 1u, &g_f16) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(2112u, 1536u, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1u, 1u, 1u, &g_d32s8) == NM_EMIT_OK);

    // MSAA 4x UBWC 5.0 -> 1x UBWC 5.0 resolve surfaces (192x128 Sysmem + 1056x768 GMEM)
    assert(nm_a830_compute_ubwc5_layout(1056u, 768u, NM_FMT_RGBA8_UNORM, 4u, 1u, 1u, &u_msaa_c) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(1056u, 768u, NM_FMT_RGBA16_FLOAT, 4u, 1u, 1u, &u_msaa_f16) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(1056u, 768u, NM_FMT_DEPTH32_FLOAT, 4u, 1u, 1u, &u_msaa_d) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(1056u, 768u, NM_FMT_RGBA8_UNORM, 1u, 1u, 1u, &u_res_c) == NM_EMIT_OK);
    assert(nm_a830_compute_ubwc5_layout(1056u, 768u, NM_FMT_RGBA16_FLOAT, 1u, 1u, 1u, &u_res_f16) == NM_EMIT_OK);

    constexpr uint64_t kLinBufVa = 0x1A0000000ULL;
    constexpr uint64_t kLinTexVa = 0x1A1000000ULL;
    constexpr uint64_t kUbwcBgraVa = 0x1A2000000ULL;
    constexpr uint64_t kUbwcF16Va = 0x1A3000000ULL;
    constexpr uint64_t kUbwcSnormVa = 0x1A4000000ULL;
    constexpr uint64_t kUbwc565Va = 0x1A5000000ULL;
    constexpr uint64_t kUbwcD32S8Va = 0x1A6000000ULL;
    constexpr uint64_t kUbwcMipVa = 0x1A7000000ULL;
    constexpr uint64_t kGmemBgraVa = 0x1B0000000ULL;
    constexpr uint64_t kGmemF16Va = 0x1B4000000ULL;
    constexpr uint64_t kGmemD32S8Va = 0x1B8000000ULL;
    constexpr uint64_t kMsaaCVa = 0x1C0000000ULL;
    constexpr uint64_t kMsaaF16Va = 0x1C4000000ULL;
    constexpr uint64_t kMsaaDVa = 0x1C8000000ULL;
    constexpr uint64_t kResCVa = 0x1CC000000ULL;
    constexpr uint64_t kResF16Va = 0x1CE000000ULL;

    std::vector<NmCommandRecord> cmds;
    std::vector<uint8_t> pl;

    // 1. A2D Solid Clears to UBWC 5.0 (BGRA8, RGBA16F, B5G6R5)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.inline_args[0] = kUbwcBgraVa;
        c.inline_args[1] = 192ULL | (128ULL << 32u);
        c.inline_args[2] = static_cast<uint64_t>(u_bgra.pixel_pitch) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48u);
        c.inline_args[3] = 0x3F800000ULL | (0x3F000000ULL << 32u);
        c.inline_args[4] = 0x3E800000ULL | (0x3F800000ULL << 32u);
        cmds.push_back(c);

        c.inline_args[0] = kUbwc565Va;
        c.inline_args[2] = static_cast<uint64_t>(u_565.pixel_pitch) |
                           (static_cast<uint64_t>(NM_FMT_B5G6R5_UNORM) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48u);
        cmds.push_back(c);
    }

    // 2. A2D Copy: Linear BGRA8 -> UBWC 5.0 -> Linear BGRA8 (decompress) + ExplicitCopyUbwc mip0->mip0
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.inline_args[0] = kLinTexVa;
        c.inline_args[1] = kUbwcBgraVa;
        c.inline_args[2] = 192ULL | (128ULL << 32u);
        c.inline_args[3] = (192ULL * 4ULL) | (static_cast<uint64_t>(u_bgra.pixel_pitch) << 32u);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48u);
        cmds.push_back(c);

        // UBWC 5.0 BGRA8 -> Linear BGRA8 decompress (verifies TILE6_3 WZYX -> LINEAR WXYZ + 8-bit TPL1 flag pitch)
        c.inline_args[0] = kUbwcBgraVa;
        c.inline_args[1] = kLinTexVa;
        c.inline_args[3] = static_cast<uint64_t>(u_bgra.pixel_pitch) | ((192ULL * 4ULL) << 32u);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16u) |
                           (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        cmds.push_back(c);

        // ExplicitCopyUbwc UBWC 5.0 -> UBWC 5.0 (mip 1 -> mip 1)
        struct ExplicitCopyUbwc {
            uint64_t src_pixel_va, src_flag_va, dst_pixel_va, dst_flag_va;
            uint32_t src_flag_pitch, src_flag_layer_size, dst_flag_pitch, dst_flag_layer_size;
        };
        ExplicitCopyUbwc ex{};
        ex.src_pixel_va = kUbwcMipVa + u_mip.base.pixel_offset + u_mip.pixel_level_offset[1];
        ex.src_flag_va = kUbwcMipVa + u_mip.flag_level_offset[1];
        ex.dst_pixel_va = kUbwcMipVa + u_mip.base.pixel_offset + u_mip.base.pixel_layer_size +
                          u_mip.pixel_level_offset[1];
        ex.dst_flag_va = kUbwcMipVa + u_mip.base.flag_layer_size + u_mip.flag_level_offset[1];
        ex.src_flag_pitch = u_mip.flag_level_pitch[1];
        ex.src_flag_layer_size = u_mip.base.flag_layer_size;
        ex.dst_flag_pitch = u_mip.flag_level_pitch[1];
        ex.dst_flag_layer_size = u_mip.base.flag_layer_size;
        NmCommandRecord ce{};
        ce.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        ce.inline_args[0] = kUbwcMipVa;
        ce.inline_args[1] = kUbwcMipVa;
        ce.inline_args[2] = 64ULL | (64ULL << 32u);
        ce.inline_args[3] = static_cast<uint64_t>(u_mip.pixel_level_pitch[1]) |
                            (static_cast<uint64_t>(u_mip.pixel_level_pitch[1]) << 32u);
        ce.inline_args[4] = static_cast<uint64_t>(NM_FMT_RGBA8_UNORM) |
                            (static_cast<uint64_t>(NM_FMT_RGBA8_UNORM) << 16u) |
                            (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 32u) |
                            (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48u);
        append_payload(pl, &ex, sizeof(ex), &ce.payload_offset, &ce.payload_bytes);
        cmds.push_back(ce);
    }

    // 3. A2D B2T (implicit UBWC 5.0) + T2B (explicit mip1 UBWC 5.0 via cp.flags & 1)
    {
        NmBufferTextureCopyPayload b2t{};
        b2t.buf_va = kLinBufVa;
        b2t.tex_va = kUbwcBgraVa;
        b2t.buf_bytes_per_row = 192u * 4u;
        b2t.tex_bytes_per_row = u_bgra.pixel_pitch;
        b2t.tex_width = 192u;
        b2t.tex_height = 128u;
        b2t.copy_width = 192u;
        b2t.copy_height = 128u;
        b2t.pixel_format = NM_FMT_BGRA8_UNORM;
        b2t.tex_layout = NM_LAYOUT_UBWC_4;
        b2t.tex_size_bytes = u_bgra.total_bo_bytes;
        NmCommandRecord c1{};
        c1.opcode = NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE;
        append_payload(pl, &b2t, sizeof(b2t), &c1.payload_offset, &c1.payload_bytes);
        cmds.push_back(c1);

        NmBufferTextureCopyPayload t2b{};
        t2b.buf_va = kLinBufVa;
        t2b.tex_va = kUbwcMipVa;
        t2b.buf_bytes_per_row = 64u * 4u;
        t2b.tex_bytes_per_row = u_mip.pixel_level_pitch[1];
        t2b.tex_width = 64u;
        t2b.tex_height = 64u;
        t2b.copy_width = 64u;
        t2b.copy_height = 64u;
        t2b.pixel_format = NM_FMT_RGBA8_UNORM;
        t2b.tex_layout = NM_LAYOUT_UBWC_4;
        t2b.flags = 1u;
        NmCommandRecord c2{};
        c2.opcode = NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER;
        c2.inline_args[2] = kUbwcMipVa + u_mip.base.pixel_offset + u_mip.pixel_level_offset[1];
        c2.inline_args[3] = kUbwcMipVa + u_mip.flag_level_offset[1];
        c2.inline_args[4] = static_cast<uint64_t>(u_mip.flag_level_pitch[1]) |
                            (static_cast<uint64_t>(u_mip.base.flag_layer_size) << 32u);
        append_payload(pl, &t2b, sizeof(t2b), &c2.payload_offset, &c2.payload_bytes);
        cmds.push_back(c2);
    }

    // 4. A2D Bilinear MipmapGen on 4-mip 2-layer UBWC 5.0 texture
    {
        NmMipmapGenPayload mp{};
        mp.base_va = kUbwcMipVa;
        mp.width0 = 128u;
        mp.height0 = 128u;
        mp.pixel_format = NM_FMT_RGBA8_UNORM;
        mp.layout = NM_LAYOUT_UBWC_4;
        mp.mip_levels = 4u;
        mp.array_layers = 2u;
        mp.pitch0 = u_mip.base.pixel_pitch;
        mp.total_size_bytes = u_mip.base.total_bo_bytes;
        NmCommandRecord cm{};
        cm.opcode = NM_CMD_BLIT_GENERATE_MIPMAPS;
        append_payload(pl, &mp, sizeof(mp), &cm.payload_offset, &cm.payload_bytes);
        cmds.push_back(cm);
    }

    // Shared simple PSO for Sysmem + GMEM UBWC 5.0 render passes
    NmRenderPipelinePayload pso{};
    pso.vs_va = 0x110500000ULL;
    pso.vs_instrlen = 2;
    pso.vs_constlen_vec4s = 8;
    pso.vs_full_regs = 4;
    pso.vs_half_regs = 2;
    pso.vs_branchstack = 1;
    pso.fs_va = 0x110510000ULL;
    pso.fs_instrlen = 3;
    pso.fs_constlen_vec4s = 8;
    pso.fs_full_regs = 4;
    pso.fs_half_regs = 4;
    pso.fs_branchstack = 1;
    pso.vfd_vertex_regid = 0x00;
    pso.vfd_instance_regid = 0xFC;
    pso.pos_loc = 0;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.vpc_stride = 4;
    pso.num_nonpos_var = 0;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.ps_output_regid = 0x04;
    pso.mrt0_format = NM_FMT_BGRA8_UNORM;
    pso.color_write_mask = 0xFu;
    pso.sample_count = 1;

    NmRenderPipelineMrtExtPayload mrt_ext{};
    mrt_ext.mrt_count = 2;
    mrt_ext.fs_depth_regid = 0xFC;
    mrt_ext.fs_smask_regid = 0xFC;
    mrt_ext.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
    mrt_ext.mrts[0].color_write_mask = 0xFu;
    mrt_ext.mrts[0].ps_output_regid = 0x04;
    mrt_ext.mrts[1].pixel_format = NM_FMT_RGBA16_FLOAT;
    mrt_ext.mrts[1].color_write_mask = 0xFu;
    mrt_ext.mrts[1].ps_output_regid = 0x08;

    auto push_simple_draw = [&](uint32_t pid, uint32_t w, uint32_t h, bool with_barrier) {
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bp.pass_id = pid;
        const uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(off + sizeof(pso) + sizeof(mrt_ext));
        std::memcpy(pl.data() + off, &pso, sizeof(pso));
        std::memcpy(pl.data() + off + sizeof(pso), &mrt_ext, sizeof(mrt_ext));
        bp.payload_offset = off;
        bp.payload_bytes = static_cast<uint32_t>(sizeof(pso) + sizeof(mrt_ext));
        cmds.push_back(bp);

        NmViewportScissorPayload vp{};
        vp.width = static_cast<float>(w);
        vp.height = static_cast<float>(h);
        vp.zfar = 1.0f;
        vp.scissor_w = w;
        vp.scissor_h = h;
        vp.viewport_count = 1;
        NmCommandRecord cvp{};
        cvp.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        cvp.pass_id = pid;
        append_payload(pl, &vp, sizeof(vp), &cvp.payload_offset, &cvp.payload_bytes);
        cmds.push_back(cvp);

        NmDepthStencilPayload ds{};
        ds.depth_test_enable = 1;
        ds.depth_write_enable = 1;
        ds.depth_compare_func = NM_COMPARE_LESS;
        NmCommandRecord cds{};
        cds.opcode = NM_CMD_SET_DEPTH_STENCIL_STATE;
        cds.pass_id = pid;
        append_payload(pl, &ds, sizeof(ds), &cds.payload_offset, &cds.payload_bytes);
        cmds.push_back(cds);

        NmCommandRecord d{};
        d.opcode = NM_CMD_DRAW_PRIMITIVES;
        d.pass_id = pid;
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 3ULL << 32u;
        d.inline_args[2] = 1ULL;
        cmds.push_back(d);

        if (with_barrier) {
            NmCommandRecord b{};
            b.opcode = NM_CMD_BARRIER;
            b.pass_id = pid;
            cmds.push_back(b);
            cmds.push_back(d);
        }
    };

    // 5. Sysmem 3D Render Pass with UBWC 5.0 MRT (BGRA8 + RGBA16F + RGBA8_SNORM) + UBWC 5.0 D32F_S8
    //    + in-pass feedback barrier (CACHE_CLEAN + CACHE_INVALIDATE7 ubwc_coherency_quirk)
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 3;
        rp.has_depth_stencil = 1;
        rp.render_width = 192u;
        rp.render_height = 128u;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.colors[0].va = kUbwcBgraVa;
        rp.colors[0].width = 192u;
        rp.colors[0].height = 128u;
        rp.colors[0].stride_bytes = u_bgra.pixel_pitch;
        rp.colors[0].size_bytes = u_bgra.total_bo_bytes;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[1].va = kUbwcF16Va;
        rp.colors[1].width = 192u;
        rp.colors[1].height = 128u;
        rp.colors[1].stride_bytes = u_f16.pixel_pitch;
        rp.colors[1].size_bytes = u_f16.total_bo_bytes;
        rp.colors[1].pixel_format = NM_FMT_RGBA16_FLOAT;
        rp.colors[1].layout = NM_LAYOUT_UBWC_4;
        rp.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[1].store_action = NM_STORE_ACTION_STORE;
        rp.colors[2].va = kUbwcSnormVa;
        rp.colors[2].width = 192u;
        rp.colors[2].height = 128u;
        rp.colors[2].stride_bytes = u_snorm.pixel_pitch;
        rp.colors[2].size_bytes = u_snorm.total_bo_bytes;
        rp.colors[2].pixel_format = NM_FMT_RGBA8_SNORM;
        rp.colors[2].layout = NM_LAYOUT_UBWC_4;
        rp.colors[2].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[2].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = kUbwcD32S8Va;
        rp.depth_stencil.width = 192u;
        rp.depth_stencil.height = 128u;
        rp.depth_stencil.stride_bytes = u_d32s8.pixel_pitch;
        rp.depth_stencil.size_bytes = u_d32s8.total_bo_bytes;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_UBWC_4;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 10;
        bp.inline_args[0] = 10;
        bp.inline_args[1] = 1;
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);
        push_simple_draw(10, 192u, 128u, true);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 10;
        ep.inline_args[0] = 10;
        cmds.push_back(ep);
    }

    // 6. Sysmem MSAA 4x UBWC 5.0 -> 1x UBWC 5.0 Generic Clear & A2D Resolve
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 1056u;
        rp.render_height = 768u;
        rp.sample_count = 4;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.colors[0].va = kMsaaCVa;
        rp.colors[0].width = 1056u;
        rp.colors[0].height = 768u;
        rp.colors[0].stride_bytes = u_msaa_c.pixel_pitch;
        rp.colors[0].size_bytes = u_msaa_c.total_bo_bytes;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].sample_count = 4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
        rp.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;
        rp.depth_stencil.va = kMsaaDVa;
        rp.depth_stencil.width = 1056u;
        rp.depth_stencil.height = 768u;
        rp.depth_stencil.stride_bytes = u_msaa_d.pixel_pitch;
        rp.depth_stencil.size_bytes = u_msaa_d.total_bo_bytes;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_UBWC_4;
        rp.depth_stencil.sample_count = 4;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;

        NmRenderPassAttachmentDesc res_c{};
        res_c.va = kResCVa;
        res_c.width = 1056u;
        res_c.height = 768u;
        res_c.stride_bytes = u_res_c.pixel_pitch;
        res_c.size_bytes = u_res_c.total_bo_bytes;
        res_c.pixel_format = NM_FMT_RGBA8_UNORM;
        res_c.layout = NM_LAYOUT_UBWC_4;
        res_c.sample_count = 1;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 11;
        bp.inline_args[0] = 11;
        bp.inline_args[1] = 1;
        const uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(off + sizeof(rp) + sizeof(res_c));
        std::memcpy(pl.data() + off, &rp, sizeof(rp));
        std::memcpy(pl.data() + off + sizeof(rp), &res_c, sizeof(res_c));
        bp.payload_offset = off;
        bp.payload_bytes = static_cast<uint32_t>(sizeof(rp) + sizeof(res_c));
        cmds.push_back(bp);
        push_simple_draw(11, 1056u, 768u, false);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 11;
        ep.inline_args[0] = 11;
        cmds.push_back(ep);
    }

    // 7. GMEM 12 MiB Multi-Tile UBWC 5.0 MRT + UBWC 5.0 D32F_S8 + HW VSC + 3-Slice LRZ + IB2
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 2;
        rp.has_depth_stencil = 1;
        rp.render_width = 2112u;
        rp.render_height = 1536u;
        rp.sample_count = 1;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = kGmemBgraVa;
        rp.colors[0].width = 2112u;
        rp.colors[0].height = 1536u;
        rp.colors[0].stride_bytes = g_bgra.pixel_pitch;
        rp.colors[0].size_bytes = g_bgra.total_bo_bytes;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        rp.colors[1].va = kGmemF16Va;
        rp.colors[1].width = 2112u;
        rp.colors[1].height = 1536u;
        rp.colors[1].stride_bytes = g_f16.pixel_pitch;
        rp.colors[1].size_bytes = g_f16.total_bo_bytes;
        rp.colors[1].pixel_format = NM_FMT_RGBA16_FLOAT;
        rp.colors[1].layout = NM_LAYOUT_UBWC_4;
        rp.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[1].store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.va = kGmemD32S8Va;
        rp.depth_stencil.width = 2112u;
        rp.depth_stencil.height = 1536u;
        rp.depth_stencil.stride_bytes = g_d32s8.pixel_pitch;
        rp.depth_stencil.size_bytes = g_d32s8.total_bo_bytes;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT_STENCIL8;
        rp.depth_stencil.layout = NM_LAYOUT_UBWC_4;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_STORE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 12;
        bp.inline_args[0] = 12;
        bp.inline_args[1] = 1;
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);
        push_simple_draw(12, 2112u, 1536u, false);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 12;
        ep.inline_args[0] = 12;
        cmds.push_back(ep);
    }

    // 8. GMEM 12 MiB MSAA 4x UBWC 5.0 Dual Resolve:
    //    MRT0 (RGBA8 -> BLIT_EVENT_STORE UBWC 5.0) + MRT1 (RGBA16F -> store_cp_blit TILE6_2 -> UBWC 5.0)
    {
        NmRenderPassBeginPayload rp{};
        rp.color_count = 2;
        rp.has_depth_stencil = 1;
        rp.render_width = 1056u;
        rp.render_height = 768u;
        rp.sample_count = 4;
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.colors[0].va = kMsaaCVa;
        rp.colors[0].width = 1056u;
        rp.colors[0].height = 768u;
        rp.colors[0].stride_bytes = u_msaa_c.pixel_pitch;
        rp.colors[0].size_bytes = u_msaa_c.total_bo_bytes;
        rp.colors[0].pixel_format = NM_FMT_RGBA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].sample_count = 4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
        rp.colors[0].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;
        rp.colors[1].va = kMsaaF16Va;
        rp.colors[1].width = 1056u;
        rp.colors[1].height = 768u;
        rp.colors[1].stride_bytes = u_msaa_f16.pixel_pitch;
        rp.colors[1].size_bytes = u_msaa_f16.total_bo_bytes;
        rp.colors[1].pixel_format = NM_FMT_RGBA16_FLOAT;
        rp.colors[1].layout = NM_LAYOUT_UBWC_4;
        rp.colors[1].sample_count = 4;
        rp.colors[1].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[1].store_action = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
        rp.colors[1].flags = NM_ATT_FLAG_HAS_RESOLVE_TARGET;
        rp.depth_stencil.va = kMsaaDVa;
        rp.depth_stencil.width = 1056u;
        rp.depth_stencil.height = 768u;
        rp.depth_stencil.stride_bytes = u_msaa_d.pixel_pitch;
        rp.depth_stencil.size_bytes = u_msaa_d.total_bo_bytes;
        rp.depth_stencil.pixel_format = NM_FMT_DEPTH32_FLOAT;
        rp.depth_stencil.layout = NM_LAYOUT_UBWC_4;
        rp.depth_stencil.sample_count = 4;
        rp.depth_stencil.load_action = NM_LOAD_ACTION_CLEAR;
        rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
        rp.depth_stencil.clear_value[0] = 0x3F800000u;

        NmRenderPassAttachmentDesc res0{};
        res0.va = kResCVa;
        res0.width = 1056u;
        res0.height = 768u;
        res0.stride_bytes = u_res_c.pixel_pitch;
        res0.size_bytes = u_res_c.total_bo_bytes;
        res0.pixel_format = NM_FMT_RGBA8_UNORM;
        res0.layout = NM_LAYOUT_UBWC_4;
        res0.sample_count = 1;

        NmRenderPassAttachmentDesc res1{};
        res1.va = kResF16Va;
        res1.width = 1056u;
        res1.height = 768u;
        res1.stride_bytes = u_res_f16.pixel_pitch;
        res1.size_bytes = u_res_f16.total_bo_bytes;
        res1.pixel_format = NM_FMT_RGBA16_FLOAT;
        res1.layout = NM_LAYOUT_UBWC_4;
        res1.sample_count = 1;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 13;
        bp.inline_args[0] = 13;
        bp.inline_args[1] = 1;
        const uint32_t off = static_cast<uint32_t>(pl.size());
        pl.resize(off + sizeof(rp) + sizeof(res0) + sizeof(res1));
        std::memcpy(pl.data() + off, &rp, sizeof(rp));
        std::memcpy(pl.data() + off + sizeof(rp), &res0, sizeof(res0));
        std::memcpy(pl.data() + off + sizeof(rp) + sizeof(res0), &res1, sizeof(res1));
        bp.payload_offset = off;
        bp.payload_bytes = static_cast<uint32_t>(sizeof(rp) + sizeof(res0) + sizeof(res1));
        cmds.push_back(bp);
        push_simple_draw(13, 1056u, 768u, false);
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 13;
        ep.inline_args[0] = 13;
        cmds.push_back(ep);
    }

    const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    cfg.max_dwords_per_ib = 32768u;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2;
    cfg.lrz_scratch_va = 0x1D0000000ULL;
    cfg.lrz_scratch_bytes = 4u * 1024u * 1024u;
    cfg.vsc_bo_va = 0x1D4000000ULL;
    cfg.vsc_bo_bytes = NM_A830_VSC_MIN_BO_BYTES;

    NmPm4SegmentedResult res{};
    assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) == NM_EMIT_OK);
    assert(res.segment_count >= 1u && res.word_count > 1000u);

    ScanStats total{};
    for (uint32_t s = 0u; s < res.segment_count; ++s) {
        const auto &seg = res.segments[s];
        const ScanStats ss = scan_a830_ib_stream(res.words + seg.word_offset, seg.word_count);
        assert(!ss.saw_a7xx_v2_reg_bug);
        assert(!ss.saw_tiled63_wxyz_bug);
        assert(!ss.saw_tile62_gmem_base_bug);
        assert(!ss.saw_a2d_src_flag_pitch_hi_bug);
        total.cp_blit_count += ss.cp_blit_count;
        total.bin_render_start_gmem_count += ss.bin_render_start_gmem_count;
        total.saw_a2d_dst_ubwc_flags |= ss.saw_a2d_dst_ubwc_flags;
        total.saw_a2d_src_ubwc_flags |= ss.saw_a2d_src_ubwc_flags;
        total.saw_a2d_dst_flag_base_nz |= ss.saw_a2d_dst_flag_base_nz;
        total.saw_a2d_src_flag_base_nz |= ss.saw_a2d_src_flag_base_nz;
        total.saw_rb_mrt_lossless |= ss.saw_rb_mrt_lossless;
        total.saw_rb_depth_lossless |= ss.saw_rb_depth_lossless;
        total.saw_rb_color_flag_addr_nz |= ss.saw_rb_color_flag_addr_nz;
        total.saw_rb_depth_flag_base_nz |= ss.saw_rb_depth_flag_base_nz;
        total.saw_rb_resolve_sys_flags |= ss.saw_rb_resolve_sys_flags;
        total.saw_rb_resolve_sys_flag_base_nz |= ss.saw_rb_resolve_sys_flag_base_nz;
        total.saw_tile62_a2d_src |= ss.saw_tile62_a2d_src;
        total.saw_cache_clean_event |= ss.saw_cache_clean_event;
    }

    assert(total.saw_a2d_dst_ubwc_flags);
    assert(total.saw_a2d_src_ubwc_flags);
    assert(total.saw_a2d_dst_flag_base_nz);
    assert(total.saw_a2d_src_flag_base_nz);
    assert(total.saw_rb_mrt_lossless);
    assert(total.saw_rb_depth_lossless);
    assert(total.saw_rb_color_flag_addr_nz);
    assert(total.saw_rb_depth_flag_base_nz);
    assert(total.saw_rb_resolve_sys_flags);
    assert(total.saw_rb_resolve_sys_flag_base_nz);
    assert(total.saw_tile62_a2d_src);
    assert(total.saw_cache_clean_event);
    assert(total.bin_render_start_gmem_count >= 4u);
    assert(total.cp_blit_count >= 12u);

    if (rd_ubwc_path && rd_ubwc_path[0] != '\0') {
        assert(nm_pm4_a830_write_rd(&res, 0x107000000ULL, rd_ubwc_path) == NM_EMIT_OK);
    }
    const uint32_t words_n = res.word_count;
    const uint32_t segs_n = res.segment_count;
    nm_pm4_a740_result_free(&res);
    std::printf("PASS: test_ubwc5_a830_full_and_export_rd (segs=%u, ib1=%u dw, blits=%u, gmem_tiles=%u)\n",
                segs_n, words_n, total.cp_blit_count, total.bin_render_start_gmem_count);
}

void test_a830_fb_fetch_gmem_fallback_and_short_circuit(const char *rd_fb_path) {
    constexpr uint64_t kGen = 46ULL;
    auto scan_has_sb6_fs_tex = [](const NmPm4SegmentedResult &res, uint32_t &out_loads,
                                  uint32_t &out_base_writes, uint32_t &out_tsize_writes) {
        out_loads = 0u;
        out_base_writes = 0u;
        out_tsize_writes = 0u;
        for (uint32_t s = 0u; s < res.segment_count; ++s) {
            const uint32_t *w = res.words + res.segments[s].word_offset;
            const uint32_t n = res.segments[s].word_count;
            uint32_t i = 0u;
            while (i < n) {
                const uint32_t hdr = w[i];
                const uint32_t type = hdr >> 28u;
                if (type == 4u) {
                    const uint32_t cnt = hdr & 0x7Fu;
                    const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        if (reg + k == REG_A6XX_SP_PS_TEXMEMOBJ_BASE) ++out_base_writes;
                        if (reg + k == REG_A6XX_SP_PS_TSIZE) ++out_tsize_writes;
                    }
                    i += 1u + cnt;
                } else if (type == 7u) {
                    const uint32_t cnt = hdr & 0x7FFFu;
                    const uint32_t op = (hdr >> 16u) & 0x7Fu;
                    if (op == CP_LOAD_STATE6_FRAG && cnt >= 3u && i + 1u < n) {
                        const uint32_t st0 = w[i + 1u];
                        const uint32_t blk = (st0 >> 18u) & 0x7u;
                        if (blk == SB6_FS_TEX) ++out_loads;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
        }
    };

    auto make_fb_pipe = [](uint32_t fb_mask) {
        NmRenderPipelinePayload p{};
        p.vs_va = 0x110000000ULL;
        p.fs_va = 0x110010000ULL;
        p.vs_instrlen = 2u;
        p.fs_instrlen = 3u;
        p.vs_constlen_vec4s = 4u;
        p.fs_constlen_vec4s = 4u;
        p.vs_full_regs = 4u;
        p.fs_full_regs = 4u;
        p.vs_out_count = 1u;
        p.mrt0_format = NM_FMT_BGRA8_UNORM;
        p.color_write_mask = 0xFu;
        p.fs_flags = (fb_mask & 0xFFu) << 8u;
        return p;
    };

    // 1. GMEM FB-fetch (multi-tile 1536x1024 BGRA8 UBWC 5.0 + FB-fetch barrier + SB6_FS_TEX)
    //    AND SYSMEM FB-fetch (MSAA 4x auto-demoted from GMEM -> SYSMEM + SB6_FS_TEX)
    //    AND GMEM -> SYSMEM auto-fallback on multi-tile general barrier
    //    AND 2-draw persistent-surface light-pass SYSMEM short-circuit.
    std::vector<uint8_t> pl;
    std::vector<NmCommandRecord> cmds;
    auto push_payload = [&](const void *data, size_t bytes) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(pl.size());
        const auto *b = static_cast<const uint8_t *>(data);
        pl.insert(pl.end(), b, b + bytes);
        return off;
    };
    auto add_pass_body = [&](uint32_t pid, uint32_t w, uint32_t h, uint32_t fb_mask,
                             bool add_fb_barrier, bool add_general_barrier, uint32_t draw_count) {
        NmRenderPipelinePayload pipe = make_fb_pipe(fb_mask);
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        bp.pass_id = pid;
        bp.payload_offset = push_payload(&pipe, sizeof(pipe));
        bp.payload_bytes = sizeof(pipe);
        cmds.push_back(bp);

        NmViewportScissorPayload vp{};
        vp.width = static_cast<float>(w);
        vp.height = static_cast<float>(h);
        vp.zfar = 1.0f;
        vp.scissor_w = w;
        vp.scissor_h = h;
        vp.viewport_count = 1u;
        NmCommandRecord vc{};
        vc.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        vc.pass_id = pid;
        vc.payload_offset = push_payload(&vp, sizeof(vp));
        vc.payload_bytes = sizeof(vp);
        cmds.push_back(vc);

        for (uint32_t d = 0u; d < draw_count; ++d) {
            if (d > 0u && add_fb_barrier) {
                NmCommandRecord br{};
                br.opcode = NM_CMD_BARRIER;
                br.pass_id = pid;
                br.inline_args[0] = 1ULL;
                br.inline_args[1] = 0ULL;
                cmds.push_back(br);
            }
            if (d > 0u && add_general_barrier) {
                NmCommandRecord br{};
                br.opcode = NM_CMD_BARRIER;
                br.pass_id = pid;
                br.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
                cmds.push_back(br);
            }
            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = (3ULL << 32u);
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);
        }
        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = pid;
        ep.inline_args[0] = pid;
        cmds.push_back(ep);
    };

    NmA830Ubwc5Layout u_col{};
    assert(nm_a830_compute_ubwc5_layout(1536u, 1024u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u_col) == NM_EMIT_OK);
    NmA830Ubwc5Layout u_msaa{};
    assert(nm_a830_compute_ubwc5_layout(256u, 256u, NM_FMT_BGRA8_UNORM, 4u, 1u, 1u, &u_msaa) == NM_EMIT_OK);

    // Pass 1: GMEM multi-tile FB-fetch (color 0 + color 1, 2 draws + OPT-NM1 FB barrier)
    {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 1536u;
        rp.render_height = 1024u;
        rp.color_count = 2u;
        rp.sample_count = 1u;
        for (uint32_t i = 0u; i < 2u; ++i) {
            rp.colors[i].va = 0x120000000ULL + static_cast<uint64_t>(i) * 0x1000000ULL;
            rp.colors[i].size_bytes = u_col.total_bo_bytes;
            rp.colors[i].width = 1536u;
            rp.colors[i].height = 1024u;
            rp.colors[i].stride_bytes = u_col.pixel_pitch;
            rp.colors[i].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[i].layout = NM_LAYOUT_UBWC_4;
            rp.colors[i].load_action = NM_LOAD_ACTION_CLEAR;
            rp.colors[i].store_action = NM_STORE_ACTION_STORE;
        }
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = push_payload(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);
        add_pass_body(1u, 1536u, 1024u, 0x3u, true, false, 3u);
    }

    // Pass 2: GMEM requested + MSAA 4x FB-fetch -> auto-demotes to SYSMEM FB-fetch (SB6_FS_TEX!)
    {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 256u;
        rp.render_height = 256u;
        rp.color_count = 1u;
        rp.sample_count = 4u;
        rp.colors[0].va = 0x124000000ULL;
        rp.colors[0].size_bytes = u_msaa.total_bo_bytes;
        rp.colors[0].width = 256u;
        rp.colors[0].height = 256u;
        rp.colors[0].stride_bytes = u_msaa.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 2u;
        bp.inline_args[0] = 2u;
        bp.payload_offset = push_payload(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);
        add_pass_body(2u, 256u, 256u, 0x1u, true, false, 2u);
    }

    // Pass 3: GMEM multi-tile + general mid-pass barrier -> auto-demotes to SYSMEM cleanly
    {
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 3392u;
        rp.render_height = 2400u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x130000000ULL;
        rp.colors[0].size_bytes = 3392ULL * 4ULL * 2400ULL;
        rp.colors[0].width = 3392u;
        rp.colors[0].height = 2400u;
        rp.colors[0].stride_bytes = 3392u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 3u;
        bp.inline_args[0] = 3u;
        bp.payload_offset = push_payload(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);
        add_pass_body(3u, 3392u, 2400u, 0x0u, false, true, 4u);
    }

    const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    cfg.max_dwords_per_ib = 32768u;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2;
    cfg.vsc_bo_va = 0x180000000ULL;
    cfg.vsc_bo_bytes = NM_A830_VSC_MIN_BO_BYTES;

    NmPm4SegmentedResult res{};
    assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &res) == NM_EMIT_OK);
    uint32_t fb_loads = 0u, fb_bases = 0u, fb_tsizes = 0u;
    scan_has_sb6_fs_tex(res, fb_loads, fb_bases, fb_tsizes);
    // Pass 1 (GMEM, >=1 tile) + Pass 2 (SYSMEM MSAA FB-fetch) -> at least 2 SB6_FS_TEX loads!
    assert(fb_loads >= 2u);
    assert(fb_bases == fb_loads);
    assert(fb_tsizes == fb_loads);
    assert(res.ib2_word_count >= 48u); // GMEM (2 desc=32 dw) + SYSMEM (1 desc=16 dw)

    // Verify first GMEM descriptor in IB2 uses TILE6_2 + raw gmem_offset 0 (NOT gmem_base!).
    bool saw_gmem_tile62_desc = false;
    for (uint32_t p = 0u; p < res.ib2_patch_count; ++p) {
        const auto &pt = res.ib2_patches[p];
        if (pt.ib2_word_count == 32u && pt.ib2_word_offset + 32u <= res.ib2_word_count) {
            const uint32_t *d0 = res.ib2_words + pt.ib2_word_offset;
            const uint32_t tile_mode = (d0[4] & A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK) >>
                                       A8XX_TEX_MEMOBJ_4_TILE_MODE__SHIFT;
            if (tile_mode == TILE6_2 && d0[0] == 0u && (d0[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) == 0u) {
                saw_gmem_tile62_desc = true;
            }
        }
    }
    assert(saw_gmem_tile62_desc);

    for (uint32_t s = 0u; s < res.segment_count; ++s) {
        const ScanStats ss =
            scan_a830_ib_stream(res.words + res.segments[s].word_offset, res.segments[s].word_count);
        assert(!ss.saw_a7xx_v2_reg_bug);
    }
    if (rd_fb_path && rd_fb_path[0] != '\0') {
        assert(nm_pm4_a830_write_rd(&res, 0x108000000ULL, rd_fb_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);

    // 2. Verify 2-draw persistent-surface multi-tile GMEM pass short-circuits to SYSMEM
    //    (0 GMEM BIN_RENDER_START markers) unless prefer_gmem_1x is set.
    {
        std::vector<uint8_t> pl2;
        std::vector<NmCommandRecord> cmds2;
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 3392u;
        rp.render_height = 2400u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x130000000ULL;
        rp.colors[0].size_bytes = 3392ULL * 4ULL * 2400ULL;
        rp.colors[0].width = 3392u;
        rp.colors[0].height = 2400u;
        rp.colors[0].stride_bytes = 3392u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = 0u;
        bp.payload_bytes = sizeof(rp);
        pl2.assign(reinterpret_cast<const uint8_t *>(&rp), reinterpret_cast<const uint8_t *>(&rp) + sizeof(rp));
        cmds2.push_back(bp);

        NmRenderPipelinePayload pipe = make_fb_pipe(0u);
        NmCommandRecord pp{};
        pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        pp.pass_id = 1u;
        pp.payload_offset = static_cast<uint32_t>(pl2.size());
        pp.payload_bytes = sizeof(pipe);
        pl2.insert(pl2.end(), reinterpret_cast<const uint8_t *>(&pipe),
                   reinterpret_cast<const uint8_t *>(&pipe) + sizeof(pipe));
        cmds2.push_back(pp);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 1u;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = (3ULL << 32u);
        dr.inline_args[2] = 1ULL;
        cmds2.push_back(dr);
        cmds2.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds2.push_back(ep);

        const auto b2 = build_batch(kGen, cmds2, {}, {}, {}, pl2);
        NmPm4SegmentedResult r2{};
        assert(nm_pm4_a830_emit_batch(b2.data(), b2.size(), kGen, &cfg, &r2) == NM_EMIT_OK);
        uint32_t gmem_starts = 0u;
        for (uint32_t s = 0u; s < r2.segment_count; ++s) {
            const ScanStats ss =
                scan_a830_ib_stream(r2.words + r2.segments[s].word_offset, r2.segments[s].word_count);
            gmem_starts += ss.bin_render_start_gmem_count;
        }
        assert(gmem_starts == 0u);
        nm_pm4_a740_result_free(&r2);
    }

    std::printf("PASS: test_a830_fb_fetch_gmem_fallback_and_short_circuit (sb6_loads=%u, GMEM TILE6_2 + SYSMEM fallback + 2-draw short-circuit)\n",
                fb_loads);
}

void test_a830_branchstack64_1tile_fence_bin_vfd_and_diagnostics() {
    constexpr uint64_t kGen = 0x5055ULL;
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    cfg.max_dwords_per_ib = 32768u;
    cfg.max_bo_refs_per_ib = 512u;
    cfg.max_relocs_per_ib = 512u;
    cfg.max_segments = 16u;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2;
    cfg.vsc_bo_va = 0x200000000ULL;
    cfg.vsc_bo_bytes = 8u * 1024u * 1024u;

    auto make_pipe = [](uint32_t vs_bs, uint32_t fs_bs) {
        NmRenderPipelinePayload p{};
        p.vs_va = 0x110000000ULL;
        p.fs_va = 0x110010000ULL;
        p.vs_instrlen = 4u;
        p.fs_instrlen = 2848u;
        p.vs_constlen_vec4s = 16u;
        p.fs_constlen_vec4s = 384u;
        p.vs_full_regs = 12u;
        p.fs_full_regs = 48u;
        p.vs_branchstack = vs_bs;
        p.fs_branchstack = fs_bs;
        p.vs_out_count = 1u;
        p.mrt0_format = NM_FMT_BGRA8_UNORM;
        p.color_write_mask = 0xFu;
        return p;
    };

    // 1. BRANCHSTACK == 64 (Mesa ir3_shader_branchstack_hw max on A6xx/A7xx/A8xx) succeeds on
    //    VS, FS, and CS + PSO SDS pre-compilation; 1-tile GMEM WAIT_FENCE / SIGNAL_FENCE emits
    //    cleanly instead of returning INVALID_COMMAND_OPCODE (-9); pass emit stats increment.
    {
        NmRenderPipelinePayload p64 = make_pipe(64u, 64u);
        uint32_t sds_words[512]{};
        uint32_t sds_cnt = 0u;
        assert(nm_pm4_a830_compile_pso_draw_state(
                   &p64, nullptr, nullptr, nullptr, sds_words, 512u, &sds_cnt) == NM_EMIT_OK);
        assert(sds_cnt > 0u);
        uint32_t bin_sds_cnt = 0u;
        assert(nm_pm4_a830_compile_pso_draw_state_binning(
                   &p64, nullptr, nullptr, nullptr, sds_words, 512u, &bin_sds_cnt) == NM_EMIT_OK);
        assert(bin_sds_cnt > 0u);

        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        std::vector<NmResourceDescriptor> res;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };

        // 1-tile GMEM pass (256x256 fits in 1 tile of 12 MiB GMEM) with fs_branchstack=64 + MTLFence
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 256u;
        rp.render_height = 256u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x140000000ULL;
        rp.colors[0].size_bytes = 256ULL * 256ULL * 4ULL;
        rp.colors[0].width = 256u;
        rp.colors[0].height = 256u;
        rp.colors[0].stride_bytes = 256u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = push_pl(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);

        NmCommandRecord pp{};
        pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        pp.pass_id = 1u;
        pp.payload_offset = push_pl(&p64, sizeof(p64));
        pp.payload_bytes = sizeof(p64);
        cmds.push_back(pp);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 1u;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = (3ULL << 32u);
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord sf{};
        sf.opcode = NM_CMD_SIGNAL_FENCE;
        sf.pass_id = 1u;
        cmds.push_back(sf);

        NmCommandRecord wf{};
        wf.opcode = NM_CMD_WAIT_FENCE;
        wf.pass_id = 1u;
        cmds.push_back(wf);

        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        // Compute pipeline with branchstack=64
        res.push_back(make_res(77u, NM_RES_BUFFER, 0x150000000ULL, 512ULL, kGen));
        const auto &cs_shader = res.back();

        NmCommandRecord bcs{};
        bcs.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bcs.resource_start = 0u;
        bcs.resource_count = 1u;
        bcs.inline_args[0] = cs_shader.gpu_addr.va;
        bcs.inline_args[1] = 16ULL; // constlen
        bcs.inline_args[2] = 16ULL; // full_regs
        bcs.inline_args[3] = 0ULL;  // half_regs
        bcs.inline_args[4] = 64ULL; // branchstack = 64
        cmds.push_back(bcs);

        NmCommandRecord dcs{};
        dcs.opcode = NM_CMD_DISPATCH_COMPUTE;
        dcs.inline_args[0] = 64ULL | (1ULL << 32u); // gx=64, gy=1
        dcs.inline_args[1] = 1ULL;                  // gz=1
        dcs.inline_args[2] = 64ULL | (1ULL << 32u); // lx=64, ly=1
        dcs.inline_args[3] = 1ULL;                  // lz=1
        dcs.inline_args[4] = 0ULL;
        cmds.push_back(dcs);

        nm_pm4_a740_reset_pass_emit_stats();
        const auto batch = build_batch(kGen, cmds, res, {}, {}, pl);
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        NmPm4PassEmitStats pstats{};
        nm_pm4_a740_get_pass_emit_stats(&pstats);
        assert(pstats.gmem_emitted == 1ULL);
        nm_pm4_a740_result_free(&out);
    }

    // 2. BRANCHSTACK == 65 MUST still be rejected with NM_EMIT_ERR_INVALID_ARGUMENT and populate
    //    nm_pm4_a740_last_error_detail() with the exact A830 failure site and command index.
    {
        NmRenderPipelinePayload p65 = make_pipe(0u, 65u);
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.render_width = 128u;
        rp.render_height = 128u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x140000000ULL;
        rp.colors[0].size_bytes = 128ULL * 128ULL * 4ULL;
        rp.colors[0].width = 128u;
        rp.colors[0].height = 128u;
        rp.colors[0].stride_bytes = 128u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = push_pl(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);

        NmCommandRecord pp{};
        pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        pp.pass_id = 1u;
        pp.payload_offset = push_pl(&p65, sizeof(p65));
        pp.payload_bytes = sizeof(p65);
        cmds.push_back(pp);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
        const char *detail = nm_pm4_a740_last_error_detail();
        assert(detail != nullptr);
        assert(std::strstr(detail, "ci=1 op=42") != nullptr);
        assert(std::strstr(detail, "site=sysmem_3d_a830.cpp:") != nullptr);
        nm_pm4_a740_result_free(&out);
    }

    // 3. Multi-tile GMEM VSC BINNING_PASS remaps VFD dst_regid and VS driver params from
    //    NmRenderPipelineBinningExtPayload (Bug #3B).
    {
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 2112u;
        rp.render_height = 1536u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x160000000ULL;
        rp.colors[0].size_bytes = 2112ULL * 1536ULL * 4ULL;
        rp.colors[0].width = 2112u;
        rp.colors[0].height = 1536u;
        rp.colors[0].stride_bytes = 2112u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;
        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = push_pl(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);

        NmRenderPipelinePayload p = make_pipe(2u, 2u);
        NmRenderPipelineMrtExtPayload mrt{};
        mrt.mrt_count = 1u;
        mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
        mrt.mrts[0].color_write_mask = 0xFu;
        mrt.fs_depth_regid = 0xFCu;
        mrt.fs_smask_regid = 0xFCu;
        NmRenderPipelineLinkageExtPayload link{};
        link.fs_face_regid = 0xFCu;
        link.fs_sample_id_regid = 0xFCu;
        link.fs_sample_mask_in_regid = 0xFCu;
        link.fs_coord_xy_regid = 0xFCu;
        link.fs_coord_zw_regid = 0xFCu;
        link.fs_stencilref_regid = 0xFCu;
        for (int i = 0; i < 7; ++i) link.fs_ij_regid[i] = 0xFCu;
        NmRenderPipelineExt2Payload ext2{};
        ext2.vs_driver_param_offset_vec4 = 4u;
        ext2.vs_driver_param_dwords = 4u;
        NmRenderPipelineBinningExtPayload bin_ext{};
        bin_ext.binning_sds_va = 0x170000000ULL;
        bin_ext.binning_sds_dwords = 32u;
        bin_ext.binning_vs_dp_offset = 10u; // distinct from render pass offset 4
        bin_ext.binning_vs_dp_dwords = 4u;
        bin_ext.binning_vfd_attr_count = 2u;
        bin_ext.binning_vfd_dst_regid[0] = 0x0F04u; // r1.x (remapped from 0x0F00)
        bin_ext.binning_vfd_dst_regid[1] = 0x00FCu; // stripped attribute

        const uint32_t p_off = push_pl(&p, sizeof(p));
        push_pl(&mrt, sizeof(mrt));
        push_pl(&link, sizeof(link));
        push_pl(&ext2, sizeof(ext2));
        push_pl(&bin_ext, sizeof(bin_ext));
        NmCommandRecord pp{};
        pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        pp.pass_id = 1u;
        pp.payload_offset = p_off;
        pp.payload_bytes = static_cast<uint32_t>(
            sizeof(p) + sizeof(mrt) + sizeof(link) + sizeof(ext2) + sizeof(bin_ext));
        cmds.push_back(pp);

        NmVertexInputPayload vi{};
        vi.binding_count = 1u;
        vi.attr_count = 2u;
        vi.bindings[0].va = 0x180000000ULL;
        vi.bindings[0].size_bytes = 256u;
        vi.bindings[0].stride = 32u;
        vi.attrs[0].buffer_index = 0u;
        vi.attrs[0].offset = 0u;
        vi.attrs[0].vertex_format = NM_VTX_FMT_FLOAT4;
        vi.attrs[0].dst_regid = 0x0F00u;
        vi.attrs[1].buffer_index = 0u;
        vi.attrs[1].offset = 16u;
        vi.attrs[1].vertex_format = NM_VTX_FMT_FLOAT4;
        vi.attrs[1].dst_regid = 0x0F08u;
        NmCommandRecord vc{};
        vc.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        vc.pass_id = 1u;
        vc.payload_offset = push_pl(&vi, sizeof(vi));
        vc.payload_bytes = sizeof(vi);
        cmds.push_back(vc);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 1u;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = (3ULL << 32u);
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        // Verify remapped VFD_DECODE_DEST_REGID (0x04) and VS driver param dst_off (10) appear
        // in the emitted stream (BINNING_PASS) alongside original render-pass values (0x00 and 4).
        bool saw_bin_dp_off10 = false;
        bool saw_bin_dest_reg4 = false;
        const uint32_t expected_bin_dest0 = static_cast<uint32_t>(
            A6XX_VFD_DEST_CNTL_INSTR(0, .writemask = 0xFu, .regid = 0x04u).value);
        auto scan_stream = [&](const uint32_t *w, uint32_t n) {
            for (uint32_t i = 0u; i + 2u < n; ++i) {
                if ((w[i] >> 28u) == 7u && (((w[i] >> 16u) & 0x7Fu) == CP_LOAD_STATE6_GEOM)) {
                    const uint32_t st0 = w[i + 1u];
                    const uint32_t dst_off = st0 & 0x3FFFu;
                    const uint32_t blk = (st0 >> 18u) & 0xFu;
                    if (blk == SB6_VS_SHADER && dst_off == 10u) {
                        saw_bin_dp_off10 = true;
                    }
                }
                if ((w[i] >> 28u) == 4u) {
                    const uint32_t reg = (w[i] >> 8u) & 0x3FFFFu;
                    const uint32_t cnt = w[i] & 0x7Fu;
                    if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(0) && cnt >= 1u &&
                        w[i + 1u] == expected_bin_dest0) {
                        saw_bin_dest_reg4 = true;
                    }
                }
                if (w[i] == REG_A6XX_VFD_DEST_CNTL_INSTR(0) && w[i + 1u] == expected_bin_dest0) {
                    saw_bin_dest_reg4 = true;
                }
            }
        };
        scan_stream(out.words, out.word_count);
        scan_stream(out.ib2_words, out.ib2_word_count);
        assert(saw_bin_dp_off10);
        assert(saw_bin_dest_reg4);
        nm_pm4_a740_result_free(&out);
    }

    std::printf("PASS: test_a830_branchstack64_1tile_fence_bin_vfd_and_diagnostics (branchstack=64/65, 1-tile fence, bin VFD/DP remap, failure site & pass telemetry)\n");
}

void test_a830_optc_fusion_clip_concurrent_resolve_and_fast_chain(const char *rd_opt_path) {
    constexpr uint64_t kGen = 8306ULL;
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;
    cfg.max_dwords_per_ib = 65536u;
    cfg.max_bo_refs_per_ib = 256u;
    cfg.max_relocs_per_ib = 1024u;
    cfg.max_segments = 8u;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2;
    cfg.vsc_bo_va = 0x1A0000000ULL;
    cfg.vsc_bo_bytes = NM_A830_VSC_MIN_BO_BYTES;

    auto make_simple_pipe = [&](uint32_t fs_flags = 0u) -> NmRenderPipelinePayload {
        NmRenderPipelinePayload p{};
        p.vs_va = 0x110000000ULL;
        p.fs_va = 0x110010000ULL;
        p.vs_instrlen = 4u;
        p.fs_instrlen = 4u;
        p.vs_constlen_vec4s = 16u;
        p.fs_constlen_vec4s = 16u;
        p.vs_full_regs = 12u;
        p.fs_full_regs = 12u;
        p.vs_branchstack = 2u;
        p.fs_branchstack = 2u;
        p.vs_out_count = 1u;
        p.mrt0_format = NM_FMT_BGRA8_UNORM;
        p.color_write_mask = 0xFu;
        p.fs_flags = fs_flags;
        return p;
    };

    auto count_markers_and_events = [&](const NmPm4SegmentedResult &out,
                                        uint32_t &bin_starts,
                                        uint32_t &bin_ends,
                                        uint32_t &direct_renders,
                                        uint32_t &lrz_q_invs,
                                        uint32_t &wfi_before_bin_end,
                                        uint32_t &cond_reg_execs,
                                        uint32_t &ccu_clean_colors,
                                        uint32_t &ccu_clean_depths) {
        bin_starts = bin_ends = direct_renders = lrz_q_invs = 0u;
        wfi_before_bin_end = cond_reg_execs = ccu_clean_colors = ccu_clean_depths = 0u;
        const uint32_t *w = out.words;
        const uint32_t n = out.word_count;
        uint32_t prev_pkt7_op = 0xFFu;
        for (uint32_t i = 0u; i < n;) {
            const uint32_t h = w[i];
            const uint32_t type = h >> 28u;
            if (type == 7u) {
                const uint32_t op = (h >> 16u) & 0x7Fu;
                const uint32_t cnt = h & 0x7FFFu;
                if (op == CP_SET_MARKER && cnt >= 1u && i + 1u < n) {
                    const uint32_t mode = w[i + 1u] & 0xFu;
                    if (mode == RM6_BIN_RENDER_START) ++bin_starts;
                    if (mode == RM6_BIN_RENDER_END) {
                        ++bin_ends;
                        if (prev_pkt7_op == CP_WAIT_FOR_IDLE) ++wfi_before_bin_end;
                    }
                    if (mode == RM6_DIRECT_RENDER) ++direct_renders;
                } else if (op == CP_EVENT_WRITE7 && cnt >= 1u && i + 1u < n) {
                    const uint32_t ev = w[i + 1u] & 0xFFu;
                    if (ev == LRZ_Q_CACHE_INVALIDATE) ++lrz_q_invs;
                    if (ev == CCU_CLEAN_COLOR) ++ccu_clean_colors;
                    if (ev == CCU_CLEAN_DEPTH) ++ccu_clean_depths;
                } else if (op == CP_COND_REG_EXEC) {
                    ++cond_reg_execs;
                }
                prev_pkt7_op = op;
                i += 1u + cnt;
            } else if (type == 4u) {
                const uint32_t cnt = h & 0x7Fu;
                prev_pkt7_op = 0xFFu;
                i += 1u + cnt;
            } else {
                prev_pkt7_op = 0xFFu;
                ++i;
            }
        }
    };

    // 1. A830 OPT-C GMEM Render Pass Fusion (4 passes on 1024x1024 UBWC5: Clear+Store then
    //    3x Load+Store, 1 draw each, matching pass_fusion_plain_1k): MUST fuse into ONE single
    //    1-tile GMEM pass (1 bin_start, 1 bin_end, 1 gmem emitted, 0 sysmem emitted) AND export
    //    .rd for Mesa 6faf5977 cffdump!
    {
        NmA830Ubwc5Layout u5{};
        assert(nm_a830_compute_ubwc5_layout(1024u, 1024u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u5) == NM_EMIT_OK);
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        const NmRenderPipelinePayload pipe = make_simple_pipe(0u);
        for (uint32_t pid = 1u; pid <= 4u; ++pid) {
            NmRenderPassBeginPayload rp{};
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.render_width = 1024u;
            rp.render_height = 1024u;
            rp.color_count = 1u;
            rp.sample_count = 1u;
            rp.colors[0].va = 0x160000000ULL;
            rp.colors[0].size_bytes = u5.total_bo_bytes;
            rp.colors[0].width = 1024u;
            rp.colors[0].height = 1024u;
            rp.colors[0].stride_bytes = u5.pixel_pitch;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_UBWC_4;
            rp.colors[0].load_action = (pid == 1u) ? NM_LOAD_ACTION_CLEAR : NM_LOAD_ACTION_LOAD;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.pass_id = pid;
            bp.inline_args[0] = pid;
            bp.payload_offset = push_pl(&rp, sizeof(rp));
            bp.payload_bytes = sizeof(rp);
            cmds.push_back(bp);

            NmCommandRecord pp{};
            pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            pp.pass_id = pid;
            pp.payload_offset = push_pl(&pipe, sizeof(pipe));
            pp.payload_bytes = sizeof(pipe);
            cmds.push_back(pp);

            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = (3ULL << 32u);
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        }

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        nm_pm4_a740_reset_pass_emit_stats();
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        NmPm4PassEmitStats stats{};
        nm_pm4_a740_get_pass_emit_stats(&stats);
        assert(stats.gmem_emitted == 1ULL);
        assert(stats.sysmem_emitted == 0ULL);

        uint32_t bstarts = 0u, bends = 0u, directs = 0u, lrz_q = 0u, wfi_end = 0u;
        uint32_t conds = 0u, ccu_c = 0u, ccu_d = 0u;
        count_markers_and_events(out, bstarts, bends, directs, lrz_q, wfi_end, conds, ccu_c, ccu_d);
        assert(bstarts == 1u && bends == 1u);
        // Hardware CONCURRENT_RESOLVE_MODE_2: zero per-tile WFI before RM6_BIN_RENDER_END!
        assert(wfi_end == 0u);
        const ScanStats sc = scan_a830_ib_stream(out.words, out.word_count);
        assert(!sc.saw_a7xx_v2_reg_bug);
        assert(sc.draw_indx_offset_count == 4u);
        if (rd_opt_path) {
            assert(nm_pm4_a830_write_rd(&out, 0x220000000ULL, rd_opt_path) == NM_EMIT_OK);
        }
        nm_pm4_a740_result_free(&out);
    }

    // 2. OPT-C Negative Guard: P2 with CLEAR must NEVER fuse into P1 (must emit 2 GMEM passes).
    {
        NmA830Ubwc5Layout u5{};
        assert(nm_a830_compute_ubwc5_layout(1024u, 1024u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u5) == NM_EMIT_OK);
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        const NmRenderPipelinePayload pipe = make_simple_pipe(0u);
        for (uint32_t pid = 1u; pid <= 2u; ++pid) {
            NmRenderPassBeginPayload rp{};
            rp.render_mode = NM_RENDER_MODE_GMEM;
            rp.render_width = 1024u;
            rp.render_height = 1024u;
            rp.color_count = 1u;
            rp.sample_count = 1u;
            rp.colors[0].va = 0x160000000ULL;
            rp.colors[0].size_bytes = u5.total_bo_bytes;
            rp.colors[0].width = 1024u;
            rp.colors[0].height = 1024u;
            rp.colors[0].stride_bytes = u5.pixel_pitch;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_UBWC_4;
            rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR; // P2 clears -> cannot fuse!
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.pass_id = pid;
            bp.inline_args[0] = pid;
            bp.payload_offset = push_pl(&rp, sizeof(rp));
            bp.payload_bytes = sizeof(rp);
            cmds.push_back(bp);

            NmCommandRecord pp{};
            pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            pp.pass_id = pid;
            pp.payload_offset = push_pl(&pipe, sizeof(pipe));
            pp.payload_bytes = sizeof(pipe);
            cmds.push_back(pp);

            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = (3ULL << 32u);
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);
        }
        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        nm_pm4_a740_reset_pass_emit_stats();
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        NmPm4PassEmitStats stats{};
        nm_pm4_a740_get_pass_emit_stats(&stats);
        assert(stats.gmem_emitted == 2ULL);
        nm_pm4_a740_result_free(&out);
    }

    // 3. A830 GmemScissorClip + VSC empty-tile skip on 3392x2400 UBWC5 FB-fetch pass (Liquid Glass):
    //    Full surface is 4 tiles; a 128x128 scissor in the top-left corner MUST clip to 1 tile
    //    (1 bin_start / 1 bin_end instead of 4) and tighten RB_RESOLVE_CNTL_2!
    {
        NmA830Ubwc5Layout u5{};
        assert(nm_a830_compute_ubwc5_layout(3392u, 2400u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u5) == NM_EMIT_OK);
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 3392u;
        rp.render_height = 2400u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x170000000ULL;
        rp.colors[0].size_bytes = u5.total_bo_bytes;
        rp.colors[0].width = 3392u;
        rp.colors[0].height = 2400u;
        rp.colors[0].stride_bytes = u5.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        NmA740GmemTilePlan full_plan{};
        assert(nm_a830_plan_gmem_tiles_mrt_ex(&rp, nullptr, 0u, nullptr, &full_plan) == NM_EMIT_OK);
        assert(full_plan.total_tiles >= 4u);

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = push_pl(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);

        // Bind FB-fetch pipeline (reads [[color(0)]])
        const NmRenderPipelinePayload pipe = make_simple_pipe(1u << 8u);
        NmCommandRecord pp{};
        pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        pp.pass_id = 1u;
        pp.payload_offset = push_pl(&pipe, sizeof(pipe));
        pp.payload_bytes = sizeof(pipe);
        cmds.push_back(pp);

        NmViewportScissorPayload vp{};
        vp.viewport_index = 0u;
        vp.viewport_count = 1u;
        vp.origin_x = 0.0f; vp.origin_y = 0.0f; vp.width = 3392.0f; vp.height = 2400.0f;
        vp.znear = 0.0f; vp.zfar = 1.0f;
        vp.scissor_x = 32u; vp.scissor_y = 16u; vp.scissor_w = 128u; vp.scissor_h = 128u;
        NmCommandRecord vpc{};
        vpc.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        vpc.pass_id = 1u;
        vpc.payload_offset = push_pl(&vp, sizeof(vp));
        vpc.payload_bytes = sizeof(vp);
        cmds.push_back(vpc);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 1u;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = (3ULL << 32u);
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        uint32_t bstarts = 0u, bends = 0u, directs = 0u, lrz_q = 0u, wfi_end = 0u;
        uint32_t conds = 0u, ccu_c = 0u, ccu_d = 0u;
        count_markers_and_events(out, bstarts, bends, directs, lrz_q, wfi_end, conds, ccu_c, ccu_d);
        assert(bstarts == 1u && bends == 1u);
        assert(wfi_end == 0u);
        const ScanStats sc = scan_a830_ib_stream(out.words, out.word_count);
        assert(!sc.saw_a7xx_v2_reg_bug);
        // Verify zero non-context A2D blit registers (0x8400..0x85FF) inside CP_CONTEXT_REG_BUNCH!
        for (uint32_t wi = 0u; wi < out.word_count;) {
            const uint32_t w = out.words[wi];
            const uint32_t type = w >> 28u;
            if (type == 7u) {
                const uint32_t opc = (w >> 16u) & 0x7Fu;
                const uint32_t cnt = w & 0x7FFFu;
                if (opc == static_cast<uint32_t>(CP_CONTEXT_REG_BUNCH)) {
                    for (uint32_t k = 0u; k + 1u < cnt && (wi + 1u + k) < out.word_count; k += 2u) {
                        const uint32_t reg = out.words[wi + 1u + k];
                        assert(!(reg >= 0x8400u && reg <= 0x85FFu));
                    }
                }
                wi += 1u + cnt;
            } else if (type == 4u) {
                const uint32_t cnt = w & 0x7Fu;
                wi += 1u + cnt;
            } else {
                ++wi;
            }
        }
        nm_pm4_a740_result_free(&out);
    }

    // 4. Multi-tile FB-fetch LOAD+STORE WITHOUT scissor: MUST activate VSC full empty-tile skip
    //    (CP_COND_REG_EXEC count == total_tiles) while keeping wfi_before_bin_end == 0!
    {
        NmA830Ubwc5Layout u5{};
        assert(nm_a830_compute_ubwc5_layout(3392u, 2400u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u5) == NM_EMIT_OK);
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_GMEM;
        rp.render_width = 3392u;
        rp.render_height = 2400u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x170000000ULL;
        rp.colors[0].size_bytes = u5.total_bo_bytes;
        rp.colors[0].width = 3392u;
        rp.colors[0].height = 2400u;
        rp.colors[0].stride_bytes = u5.pixel_pitch;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_UBWC_4;
        rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        NmA740GmemTilePlan full_plan{};
        assert(nm_a830_plan_gmem_tiles_mrt_ex(&rp, nullptr, 0u, nullptr, &full_plan) == NM_EMIT_OK);

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        bp.payload_offset = push_pl(&rp, sizeof(rp));
        bp.payload_bytes = sizeof(rp);
        cmds.push_back(bp);

        const NmRenderPipelinePayload pipe = make_simple_pipe(1u << 8u);
        NmCommandRecord pp{};
        pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        pp.pass_id = 1u;
        pp.payload_offset = push_pl(&pipe, sizeof(pipe));
        pp.payload_bytes = sizeof(pipe);
        cmds.push_back(pp);

        NmCommandRecord dr{};
        dr.opcode = NM_CMD_DRAW_PRIMITIVES;
        dr.pass_id = 1u;
        dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        dr.inline_args[1] = (3ULL << 32u);
        dr.inline_args[2] = 1ULL;
        cmds.push_back(dr);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        uint32_t bstarts = 0u, bends = 0u, directs = 0u, lrz_q = 0u, wfi_end = 0u;
        uint32_t conds = 0u, ccu_c = 0u, ccu_d = 0u;
        count_markers_and_events(out, bstarts, bends, directs, lrz_q, wfi_end, conds, ccu_c, ccu_d);
        assert(bstarts == full_plan.total_tiles);
        assert(conds == full_plan.total_tiles);
        assert(wfi_end == 0u);
        nm_pm4_a740_result_free(&out);
    }

    // 5. A830 sysmem_fast_chain + domain-aware inter-pass barrier:
    //    4 consecutive 1x single-MRT color-only SYSMEM passes with inter-pass color-only barriers
    //    MUST emit ONLY 1 RM6_DIRECT_RENDER, ONLY 1 LRZ_Q_CACHE_INVALIDATE, and ZERO
    //    CCU_CLEAN_DEPTH events!
    {
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;
        auto push_pl = [&](const void *data, size_t bytes) -> uint32_t {
            const uint32_t off = static_cast<uint32_t>(pl.size());
            const auto *b = static_cast<const uint8_t *>(data);
            pl.insert(pl.end(), b, b + bytes);
            return off;
        };
        const NmRenderPipelinePayload pipe = make_simple_pipe(0u);
        for (uint32_t pid = 1u; pid <= 4u; ++pid) {
            NmRenderPassBeginPayload rp{};
            rp.render_mode = NM_RENDER_MODE_SYSMEM;
            rp.render_width = 512u;
            rp.render_height = 512u;
            rp.color_count = 1u;
            rp.sample_count = 1u;
            rp.colors[0].va = 0x180000000ULL + static_cast<uint64_t>(pid) * 0x200000ULL;
            rp.colors[0].size_bytes = 512ULL * 512ULL * 4ULL;
            rp.colors[0].width = 512u;
            rp.colors[0].height = 512u;
            rp.colors[0].stride_bytes = 512u * 4u;
            rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
            rp.colors[0].layout = NM_LAYOUT_LINEAR;
            rp.colors[0].load_action = NM_LOAD_ACTION_LOAD;
            rp.colors[0].store_action = NM_STORE_ACTION_STORE;

            NmCommandRecord bp{};
            bp.opcode = NM_CMD_BEGIN_PASS;
            bp.pass_id = pid;
            bp.inline_args[0] = pid;
            bp.payload_offset = push_pl(&rp, sizeof(rp));
            bp.payload_bytes = sizeof(rp);
            cmds.push_back(bp);

            NmCommandRecord pp{};
            pp.opcode = NM_CMD_BIND_RENDER_PIPELINE;
            pp.pass_id = pid;
            pp.payload_offset = push_pl(&pipe, sizeof(pipe));
            pp.payload_bytes = sizeof(pipe);
            cmds.push_back(pp);

            NmCommandRecord dr{};
            dr.opcode = NM_CMD_DRAW_PRIMITIVES;
            dr.pass_id = pid;
            dr.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            dr.inline_args[1] = (3ULL << 32u);
            dr.inline_args[2] = 1ULL;
            cmds.push_back(dr);

            NmCommandRecord ep{};
            ep.opcode = NM_CMD_END_PASS;
            ep.pass_id = pid;
            ep.inline_args[0] = pid;
            cmds.push_back(ep);

            if (pid < 4u) {
                NmCommandRecord br{};
                br.opcode = NM_CMD_BARRIER;
                br.flags = NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
                br.inline_args[0] = NM_STAGE_FRAGMENT;
                br.inline_args[1] = NM_STAGE_FRAGMENT;
                cmds.push_back(br);
            }
        }
        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        uint32_t bstarts = 0u, bends = 0u, directs = 0u, lrz_q = 0u, wfi_end = 0u;
        uint32_t conds = 0u, ccu_c = 0u, ccu_d = 0u;
        count_markers_and_events(out, bstarts, bends, directs, lrz_q, wfi_end, conds, ccu_c, ccu_d);
        assert(directs == 1u);
        assert(lrz_q == 1u);
        assert(ccu_c >= 3u);
        assert(ccu_d == 0u); // Zero Depth CCU cleans on color-only SYSMEM passes!
        const ScanStats sc = scan_a830_ib_stream(out.words, out.word_count);
        assert(!sc.saw_a7xx_v2_reg_bug);
        // Verify zero non-context A2D blit registers (0x8400..0x85FF) inside CP_CONTEXT_REG_BUNCH!
        for (uint32_t wi = 0u; wi < out.word_count;) {
            const uint32_t w = out.words[wi];
            const uint32_t type = w >> 28u;
            if (type == 7u) {
                const uint32_t opc = (w >> 16u) & 0x7Fu;
                const uint32_t cnt = w & 0x7FFFu;
                if (opc == static_cast<uint32_t>(CP_CONTEXT_REG_BUNCH)) {
                    for (uint32_t k = 0u; k + 1u < cnt && (wi + 1u + k) < out.word_count; k += 2u) {
                        const uint32_t reg = out.words[wi + 1u + k];
                        assert(!(reg >= 0x8400u && reg <= 0x85FFu));
                    }
                }
                wi += 1u + cnt;
            } else if (type == 4u) {
                const uint32_t cnt = w & 0x7Fu;
                wi += 1u + cnt;
            } else {
                ++wi;
            }
        }
        nm_pm4_a740_result_free(&out);
    }

    // 6. Negative guard: Gen8IbWriter::emit_context_reg_bunch MUST reject A2D blit regs (0x8507).
    {
        nm::pm4::IbLimits wlim{};
        nm::pm4::a830::Gen8IbWriter gw(wlim);
        const std::pair<uint32_t, uint32_t> bad_pair[1] = {{0x8507u, 0u}};
        assert(gw.emit_context_reg_bunch(bad_pair, 1u) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 7. A2D texture copy GPU rotation (90 deg: 128x64 -> 64x128) emits ROTATE_90 + swapped DEST_BR.
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = static_cast<uint16_t>(1u << NM_CMD_FLAG_BLIT_ROTATE_SHIFT);
        c.inline_args[0] = 0x160000000ULL;
        c.inline_args[1] = 0x160100000ULL;
        c.inline_args[2] = 128ULL | (64ULL << 32u);
        c.inline_args[3] = (128ULL * 4ULL) | ((64ULL * 4ULL) << 32u);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 32u) |
                           (static_cast<uint64_t>(NM_LAYOUT_LINEAR) << 48u);
        const auto batch = build_batch(kGen, {c}, {}, {}, {}, {});
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == NM_EMIT_OK);
        const uint32_t rb_blt_reg = A6XX_RB_A2D_BLT_CNTL().reg;
        const uint32_t rb_rot_mask = static_cast<uint32_t>(A6XX_RB_A2D_BLT_CNTL(.rotate = ROTATE_270).value);
        const uint32_t rb_rot_exp = static_cast<uint32_t>(A6XX_RB_A2D_BLT_CNTL(.rotate = ROTATE_90).value);
        const uint32_t gras_blt_reg = GRAS_A2D_BLT_CNTL(A8XX).reg;
        const uint32_t gras_rot_mask = static_cast<uint32_t>(GRAS_A2D_BLT_CNTL(A8XX, .rotate = ROTATE_270).value);
        const uint32_t gras_rot_exp = static_cast<uint32_t>(GRAS_A2D_BLT_CNTL(A8XX, .rotate = ROTATE_90).value);
        const uint32_t dst_br_reg = GRAS_A2D_DEST_BR(A8XX).reg;
        const uint32_t sc_br_reg = GRAS_A2D_SCISSOR_BR(A8XX).reg;
        const uint32_t exp_br = static_cast<uint32_t>(GRAS_A2D_DEST_BR(A8XX, .x = 63u, .y = 127u).value);
        const uint32_t exp_sc = static_cast<uint32_t>(GRAS_A2D_SCISSOR_BR(A8XX, .x = 63u, .y = 127u).value);
        assert(rb_rot_mask != 0u && gras_rot_mask != 0u);
        bool saw_rb_rot90 = false, saw_gras_rot90 = false, saw_dst_br = false, saw_sc_br = false;
        for (uint32_t wi = 0u; wi < out.word_count;) {
            const uint32_t w = out.words[wi];
            const uint32_t type = w >> 28u;
            if (type == 4u) {
                const uint32_t reg0 = (w >> 8u) & 0x3FFFFu;
                const uint32_t cnt = w & 0x7Fu;
                for (uint32_t k = 0u; k < cnt && (wi + 1u + k) < out.word_count; ++k) {
                    const uint32_t reg = reg0 + k;
                    const uint32_t val = out.words[wi + 1u + k];
                    if (reg == rb_blt_reg && (val & rb_rot_mask) == rb_rot_exp) {
                        saw_rb_rot90 = true;
                    }
                    if (reg == gras_blt_reg && (val & gras_rot_mask) == gras_rot_exp) {
                        saw_gras_rot90 = true;
                    }
                    if (reg == dst_br_reg && val == exp_br) saw_dst_br = true;
                    if (reg == sc_br_reg && val == exp_sc) saw_sc_br = true;
                }
                wi += 1u + cnt;
            } else if (type == 7u) {
                wi += 1u + (w & 0x7FFFu);
            } else {
                ++wi;
            }
        }
        assert(saw_rb_rot90 && saw_gras_rot90 && saw_dst_br && saw_sc_br);
        nm_pm4_a740_result_free(&out);
    }

    std::printf("PASS: test_a830_optc_fusion_clip_concurrent_resolve_and_fast_chain (OPT-C 4->1 fusion, P2-clear negative, 3392x2400 GmemScissorClip 4->1 tile, VSC empty-tile skip, CONCURRENT_RESOLVE_MODE_2 0 tile-end WFI, sysmem_fast_chain 4->1 direct render & 0 depth CCU flush, A2D ROTATE_90)\n");
}

void test_a830_vfd_int_to_float_convert() {
    constexpr uint64_t kGen = 41ULL;
    NmPm4EmitConfig cfg{};
    cfg.chip_id = NM_ADRENO830_CHIP_ID;

    auto emit_vfd_batch = [&](const NmVertexInputPayload &vi, NmEmitStatus expected_st,
                              NmPm4SegmentedResult &out) {
        std::vector<uint8_t> pl;
        std::vector<NmCommandRecord> cmds;

        NmRenderPassBeginPayload rp{};
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.render_width = 64u;
        rp.render_height = 64u;
        rp.color_count = 1u;
        rp.sample_count = 1u;
        rp.colors[0].va = 0x150000000ULL;
        rp.colors[0].size_bytes = 64ULL * 64ULL * 4ULL;
        rp.colors[0].width = 64u;
        rp.colors[0].height = 64u;
        rp.colors[0].stride_bytes = 64u * 4u;
        rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
        rp.colors[0].layout = NM_LAYOUT_LINEAR;
        rp.colors[0].load_action = NM_LOAD_ACTION_CLEAR;
        rp.colors[0].store_action = NM_STORE_ACTION_STORE;

        NmCommandRecord bp{};
        bp.opcode = NM_CMD_BEGIN_PASS;
        bp.pass_id = 1u;
        bp.inline_args[0] = 1u;
        append_payload(pl, &rp, sizeof(rp), &bp.payload_offset, &bp.payload_bytes);
        cmds.push_back(bp);

        NmCommandRecord vb{};
        vb.opcode = NM_CMD_SET_VERTEX_BUFFERS;
        vb.pass_id = 1u;
        append_payload(pl, &vi, sizeof(vi), &vb.payload_offset, &vb.payload_bytes);
        cmds.push_back(vb);

        NmCommandRecord ep{};
        ep.opcode = NM_CMD_END_PASS;
        ep.pass_id = 1u;
        ep.inline_args[0] = 1u;
        cmds.push_back(ep);

        const auto batch = build_batch(kGen, cmds, {}, {}, {}, pl);
        assert(nm_pm4_a830_emit_batch(batch.data(), batch.size(), kGen, &cfg, &out) == expected_st);
    };

    NmVertexInputPayload vi{};
    vi.binding_count = 1u;
    vi.attr_count = 3u;
    vi.bindings[0].va = 0x151000000ULL;
    vi.bindings[0].size_bytes = 4096u;
    vi.bindings[0].stride = 16u;
    vi.attrs[0] = {0u, 0u, NM_VTX_FMT_UCHAR2, NM_VTX_DST_REGID_FLOAT_CONVERT | (0x3u << 8u) | 0u};
    vi.attrs[1] = {0u, 4u, NM_VTX_FMT_SHORT2, NM_VTX_DST_REGID_FLOAT_CONVERT | (0x3u << 8u) | 4u};
    vi.attrs[2] = {0u, 8u, NM_VTX_FMT_UINT, (0x1u << 8u) | 8u};

    NmPm4SegmentedResult out{};
    emit_vfd_batch(vi, NM_EMIT_OK, out);
    uint32_t instr[3] = {0u, 0u, 0u};
    uint32_t dest[3] = {0u, 0u, 0u};
    uint32_t seen_i = 0u, seen_d = 0u;
    for (uint32_t wi = 0u; wi < out.word_count;) {
        const uint32_t w = out.words[wi];
        const uint32_t type = w >> 28u;
        if (type == 4u) {
            const uint32_t reg0 = (w >> 8u) & 0x3FFFFu;
            const uint32_t cnt = w & 0x7Fu;
            for (uint32_t k = 0u; k < cnt && (wi + 1u + k) < out.word_count; ++k) {
                const uint32_t reg = reg0 + k;
                const uint32_t val = out.words[wi + 1u + k];
                if (reg == REG_A6XX_VFD_FETCH_INSTR_INSTR(0)) { instr[0] = val; seen_i |= 1u; }
                if (reg == REG_A6XX_VFD_FETCH_INSTR_INSTR(1)) { instr[1] = val; seen_i |= 2u; }
                if (reg == REG_A6XX_VFD_FETCH_INSTR_INSTR(2)) { instr[2] = val; seen_i |= 4u; }
                if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(0)) { dest[0] = val; seen_d |= 1u; }
                if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(1)) { dest[1] = val; seen_d |= 2u; }
                if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(2)) { dest[2] = val; seen_d |= 4u; }
            }
            wi += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t op = (w >> 16u) & 0x7Fu;
            const uint32_t cnt = w & 0x7FFFu;
            if (op == CP_CONTEXT_REG_BUNCH) {
                for (uint32_t k = 0u; k + 1u < cnt && (wi + 2u + k) < out.word_count; k += 2u) {
                    const uint32_t reg = out.words[wi + 1u + k];
                    const uint32_t val = out.words[wi + 2u + k];
                    if (reg == REG_A6XX_VFD_FETCH_INSTR_INSTR(0)) { instr[0] = val; seen_i |= 1u; }
                    if (reg == REG_A6XX_VFD_FETCH_INSTR_INSTR(1)) { instr[1] = val; seen_i |= 2u; }
                    if (reg == REG_A6XX_VFD_FETCH_INSTR_INSTR(2)) { instr[2] = val; seen_i |= 4u; }
                    if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(0)) { dest[0] = val; seen_d |= 1u; }
                    if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(1)) { dest[1] = val; seen_d |= 2u; }
                    if (reg == REG_A6XX_VFD_DEST_CNTL_INSTR(2)) { dest[2] = val; seen_d |= 4u; }
                }
            }
            wi += 1u + cnt;
        } else {
            ++wi;
        }
    }
    assert(seen_i == 7u && seen_d == 7u);
    assert((instr[0] & A6XX_VFD_FETCH_INSTR_INSTR_FLOAT) != 0u);
    assert((instr[1] & A6XX_VFD_FETCH_INSTR_INSTR_FLOAT) != 0u);
    assert((instr[2] & A6XX_VFD_FETCH_INSTR_INSTR_FLOAT) == 0u);
    assert(dest[0] == static_cast<uint32_t>(A6XX_VFD_DEST_CNTL_INSTR(0, .writemask = 0x3u, .regid = 0u).value));
    assert(dest[1] == static_cast<uint32_t>(A6XX_VFD_DEST_CNTL_INSTR(1, .writemask = 0x3u, .regid = 4u).value));
    assert(dest[2] == static_cast<uint32_t>(A6XX_VFD_DEST_CNTL_INSTR(2, .writemask = 0x1u, .regid = 8u).value));
    nm_pm4_a740_result_free(&out);

    // Negative: bits above [12:0] must be rejected.
    NmVertexInputPayload bad_vi = vi;
    bad_vi.attrs[0].dst_regid = 0x2000u;
    NmPm4SegmentedResult bad_out{};
    emit_vfd_batch(bad_vi, NM_EMIT_ERR_INVALID_ARGUMENT, bad_out);
    nm_pm4_a740_result_free(&bad_out);

    std::printf("PASS: test_a830_vfd_int_to_float_convert (UChar2/Short2 USCALED/SSCALED _float=1, UInt raw _float=0, 0x2000 rejected)\n");
}

} // namespace

int main(int argc, char **argv) {
    const char *full_rd = (argc >= 2) ? argv[1] : nullptr;
    const char *split_rd = (argc >= 3) ? argv[2] : nullptr;
    const char *rd_3d = (argc >= 4) ? argv[3] : nullptr;
    const char *rd_gmem = (argc >= 5) ? argv[4] : nullptr;
    const char *rd_ubwc = (argc >= 6) ? argv[5] : nullptr;
    const char *rd_fb = (argc >= 7) ? argv[6] : nullptr;
    const char *rd_opt = (argc >= 8) ? argv[7] : nullptr;
    test_cp_protect_and_pvtmem_helpers();
    test_full_compute_and_blit(full_rd);
    test_auto_segmentation_state_restore(split_rd);
    test_qctdd10982019_pvtmem_validation();
    test_sysmem_3d_full_and_export_rd(rd_3d);
    test_contract7_and_negative_validation();
    test_gmem_a830_planner_vsc_and_lrz();
    test_gmem_a830_full_vsc_lrz_ib2_and_export_rd(rd_gmem);
    test_gmem_a830_oq_disables_lrz();
    test_ubwc5_a830_layout_matrix();
    test_ubwc5_a830_full_and_export_rd(rd_ubwc);
    test_a830_fb_fetch_gmem_fallback_and_short_circuit(rd_fb);
    test_a830_branchstack64_1tile_fence_bin_vfd_and_diagnostics();
    test_a830_optc_fusion_clip_concurrent_resolve_and_fast_chain(rd_opt);
    test_a830_vfd_int_to_float_convert();
    std::printf("PASS: pm4_a830_test (all Phase 2 + Phase 3 + Phase 4A + Phase 4B + Phase 5 + Pre-PR OPT-C/clip/concurrent-resolve/fast-chain Gen8 assertions passed)\n");
    return 0;
}
