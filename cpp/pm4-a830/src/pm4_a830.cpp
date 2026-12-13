// SPDX-License-Identifier: MIT
// Adreno 830 (0x44050000, Gen8 a8xx_gen1) PM4 Emitter Implementation.
// All register addresses, bitfields, and packet layouts come exclusively from pinned Mesa
// 85fda3b36405 generated headers (`a6xx-pack.xml.h`, `adreno-pm4-pack.xml.h`, `a8xx_*.xml.h`).

#include "pm4_a830/pm4_a830.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace nm::pm4_a830 {
namespace {

uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

enum a6xx_format map_color_fmt(uint16_t fmt, enum a3xx_color_swap &swap_out,
                               enum a6xx_2d_ifmt &ifmt_out, bool &srgb_out) {
    swap_out = WZYX;
    ifmt_out = R2D_UNORM8;
    srgb_out = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:          return FMT6_A8_UNORM;
        case NM_FMT_R8_UNORM:          return FMT6_8_UNORM;
        case NM_FMT_R16_FLOAT:         ifmt_out = R2D_FLOAT16; return FMT6_16_FLOAT;
        case NM_FMT_RG8_UNORM:         return FMT6_8_8_UNORM;
        case NM_FMT_R32_FLOAT:         ifmt_out = R2D_FLOAT32; return FMT6_32_FLOAT;
        case NM_FMT_RG16_FLOAT:        ifmt_out = R2D_FLOAT16; return FMT6_16_16_FLOAT;
        case NM_FMT_RGBA8_UNORM:       return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_UNORM_SRGB:  ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM:       swap_out = WXYZ; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM_SRGB:  swap_out = WXYZ; ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGB10A2_UNORM:     ifmt_out = R2D_FLOAT16; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_BGR10A2_UNORM:     swap_out = WXYZ; ifmt_out = R2D_FLOAT16; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RG11B10_FLOAT:     ifmt_out = R2D_FLOAT16; return FMT6_11_11_10_FLOAT;
        case NM_FMT_RGBA16_FLOAT:      ifmt_out = R2D_FLOAT16; return FMT6_16_16_16_16_FLOAT;
        case NM_FMT_RGBA32_FLOAT:      ifmt_out = R2D_FLOAT32; return FMT6_32_32_32_32_FLOAT;
        default:                       return FMT6_NONE;
    }
}

bool is_a2d_half_precision(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT ||
           fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

enum a6xx_tile_mode map_tile_mode(uint16_t layout, bool &ubwc_out) {
    ubwc_out = (layout == NM_LAYOUT_UBWC_4);
    if (layout == NM_LAYOUT_UBWC_4 || layout == NM_LAYOUT_TILED_6_3) return TILE6_3;
    if (layout == NM_LAYOUT_GMEM) return TILE6_2;
    return TILE6_LINEAR;
}

enum a3xx_msaa_samples map_samples(uint32_t samples) {
    switch (samples) {
        case 2u: return MSAA_TWO;
        case 4u: return MSAA_FOUR;
        case 8u: return MSAA_EIGHT;
        default: return MSAA_ONE;
    }
}

void append_rd_section(std::vector<uint8_t> &out, uint32_t type, const void *data, uint32_t size) {
    const uint32_t hdr[2] = {type, size};
    const size_t off = out.size();
    out.resize(off + sizeof(hdr) + size);
    std::memcpy(out.data() + off, hdr, sizeof(hdr));
    if (size > 0 && data) {
        std::memcpy(out.data() + off + sizeof(hdr), data, size);
    }
}

} // namespace

A830GmemCacheConfig compute_a830_gmem_cache_config(bool gmem_mode) {
    // Exact Mesa 85fda3b36405 freedreno_devices.py (a8xx_gen1, A830: 12 MiB GMEM, 6 CCUs, 3 slices)
    // + fd6_gmem_cache.h (__calc_gmem_cache_offsets).
    constexpr uint32_t kGmemBytes = NM_ADRENO830_GMEM_BYTES; // 12 MiB = 0x00C00000
    constexpr uint32_t kNumCcu = NM_ADRENO830_NUM_CCU;       // 6

    A830GmemCacheConfig cfg{};
    if (gmem_mode) {
        cfg.vpc_bv_pos_buf_size = 32u * 1024u;
        cfg.vpc_attr_buf_size = 48u * 1024u;
        cfg.vpc_pos_buf_size = 24u * 1024u;
        cfg.color_cache_fraction = CCU_CACHE_SIZE_EIGHTH;
        cfg.depth_cache_fraction = CCU_CACHE_SIZE_FULL;
        const uint32_t color_per_ccu = 16u * 1024u;
        const uint32_t depth_per_ccu = 256u * 1024u;

        uint32_t off = kGmemBytes;
        off -= kNumCcu * cfg.vpc_bv_pos_buf_size; cfg.vpc_bv_pos_buf_offset = off;
        off -= kNumCcu * cfg.vpc_attr_buf_size;   cfg.vpc_attr_buf_offset = off;
        off -= kNumCcu * cfg.vpc_pos_buf_size;    cfg.vpc_pos_buf_offset = off;
        off -= kNumCcu * color_per_ccu;           cfg.color_ccu_offset = off;
        off -= kNumCcu * depth_per_ccu;           cfg.depth_ccu_offset = off;
        cfg.usable_gmem_bytes = off;
    } else {
        cfg.vpc_bv_pos_buf_size = 32u * 1024u;
        cfg.vpc_attr_buf_size = 128u * 1024u;
        cfg.vpc_pos_buf_size = 64u * 1024u;
        cfg.color_cache_fraction = CCU_CACHE_SIZE_FULL;
        cfg.depth_cache_fraction = CCU_CACHE_SIZE_FULL;
        const uint32_t color_per_ccu = 128u * 1024u;
        const uint32_t depth_per_ccu = 256u * 1024u;

        uint32_t off = kGmemBytes;
        off -= kNumCcu * cfg.vpc_bv_pos_buf_size; cfg.vpc_bv_pos_buf_offset = off;
        off -= kNumCcu * cfg.vpc_attr_buf_size;   cfg.vpc_attr_buf_offset = off;
        off -= kNumCcu * cfg.vpc_pos_buf_size;    cfg.vpc_pos_buf_offset = off;
        off -= kNumCcu * color_per_ccu;           cfg.color_ccu_offset = off;
        off -= kNumCcu * depth_per_ccu;           cfg.depth_ccu_offset = off;
        cfg.usable_gmem_bytes = off;
    }
    return cfg;
}

A830IbBuilder::A830IbBuilder(uint32_t max_dwords) : max_dwords_(max_dwords) {
    words_.reserve(std::min<uint32_t>(max_dwords, 4096u));
}

NmEmitStatus A830IbBuilder::push_word(uint32_t w) {
    if (words_.size() >= max_dwords_) return NM_EMIT_ERR_OUT_OF_CAPACITY;
    words_.push_back(w);
    return NM_EMIT_OK;
}

NmEmitStatus A830IbBuilder::emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
    if (reg == 0u || reg > 0xFFFFu || count == 0u || count >= 0x7Fu || !values) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = push_word(pm4_pkt4_hdr(static_cast<uint16_t>(reg), static_cast<uint16_t>(count)));
    if (st != NM_EMIT_OK) return st;
    for (uint32_t i = 0u; i < count; ++i) {
        st = push_word(values[i]);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus A830IbBuilder::emit_reg32(struct fd_reg_pair reg) {
    const uint32_t v = static_cast<uint32_t>(reg.value & 0xFFFFFFFFULL);
    return emit_pkt4(reg.reg, &v, 1u);
}

NmEmitStatus A830IbBuilder::emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
    const uint64_t combined = value | reg_lo.value;
    const uint32_t dw[2] = {
        static_cast<uint32_t>(combined & 0xFFFFFFFFULL),
        static_cast<uint32_t>((combined >> 32u) & 0xFFFFFFFFULL),
    };
    return emit_pkt4(reg_lo.reg, dw, 2u);
}

NmEmitStatus A830IbBuilder::emit_pkt7(enum adreno_pm4_type3_packets opcode,
                                      const uint32_t *payload, uint32_t count) {
    if (count > 0x3FFFu || (count > 0u && !payload)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = push_word(pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
    if (st != NM_EMIT_OK) return st;
    for (uint32_t i = 0u; i < count; ++i) {
        st = push_word(payload[i]);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus A830IbBuilder::emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals) {
    if (reg_vals.empty() || reg_vals.size() * 2u > 0x3FFFu) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::vector<uint32_t> payload;
    payload.reserve(reg_vals.size() * 2u);
    for (const auto &[reg, val] : reg_vals) {
        if (reg == 0u || reg > 0xFFFFu) return NM_EMIT_ERR_INVALID_ARGUMENT;
        payload.push_back(reg);
        payload.push_back(val);
    }
    return emit_pkt7(CP_CONTEXT_REG_BUNCH, payload.data(), static_cast<uint32_t>(payload.size()));
}

NmEmitStatus A830IbBuilder::emit_wfi() {
    return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0u);
}

NmEmitStatus A830IbBuilder::emit_set_marker(enum a6xx_marker mode, bool uses_gmem) {
    // Exact Mesa 85fda3b36405 tu_cmd_buffer.cc:314-316 (CHIP >= A8XX):
    const uint32_t w0 = A8XX_CP_SET_MARKER_0_MODE(mode) |
                        (uses_gmem ? A8XX_CP_SET_MARKER_0_USES_GMEM : 0u);
    return emit_pkt7(CP_SET_MARKER, &w0, 1u);
}

NmEmitStatus A830IbBuilder::emit_bindless_invalidate(bool cs, bool gfx) {
    // Exact Elden turnip-r35b / Mesa A8XX: drop SP_UPDATE_CNTL, emit SP_*_BINDLESS_INVALIDATE(1).
    NmEmitStatus st = NM_EMIT_OK;
    if (cs) {
        st = emit_reg32(A6XX_SP_CS_BINDLESS_INVALIDATE(1u));
        if (st != NM_EMIT_OK) return st;
    }
    if (gfx) {
        st = emit_reg32(A6XX_SP_GFX_BINDLESS_INVALIDATE(1u));
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus A830IbBuilder::emit_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu) {
    auto emit_ev7 = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto w = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t dw = static_cast<uint32_t>(w.value);
        return emit_pkt7(CP_EVENT_WRITE7, &dw, 1u);
    };

    NmEmitStatus st = NM_EMIT_OK;
    if (clean_ccu) {
        if ((st = emit_ev7(CCU_CLEAN_COLOR)) != NM_EMIT_OK) return st;
        if ((st = emit_ev7(CCU_CLEAN_DEPTH)) != NM_EMIT_OK) return st;
        if (invalidate_reads) {
            if ((st = emit_ev7(CCU_INVALIDATE_COLOR)) != NM_EMIT_OK) return st;
            if ((st = emit_ev7(CCU_INVALIDATE_DEPTH)) != NM_EMIT_OK) return st;
        }
    }
    if (flush_writes) {
        if ((st = emit_ev7(CACHE_FLUSH7)) != NM_EMIT_OK) return st;
        if ((st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u)) != NM_EMIT_OK) return st;
    }
    if (invalidate_reads) {
        if ((st = emit_ev7(CACHE_INVALIDATE7)) != NM_EMIT_OK) return st;
    }
    return emit_wfi();
}

NmEmitStatus A830IbBuilder::emit_reg_rmw_wfi(uint32_t dst_reg, uint32_t and_mask, uint32_t add_val) {
    // Elden turnip-r35b A830 erratum: CP_REG_RMW may read stale register state without a preceding WFI.
    NmEmitStatus st = emit_wfi();
    if (st != NM_EMIT_OK) return st;
    const uint32_t rmw[3] = {
        CP_REG_RMW_0_DST_REG(dst_reg) | CP_REG_RMW_0_SRC1_ADD,
        and_mask,
        add_val,
    };
    return emit_pkt7(CP_REG_RMW, rmw, 3u);
}

NmEmitStatus A830IbBuilder::emit_timestamp_write(uint64_t dst_va) {
    if (dst_va == 0ULL || (dst_va & 0x7ULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    // A8XX CP_ALWAYS_ON_COUNTER moved from 0x0980 -> 0x08e7.
    const auto aon = __CP_ALWAYS_ON_COUNTER<A8XX>({});
    const uint32_t payload[3] = {
        CP_REG_TO_MEM_0_REG(aon.reg) | CP_REG_TO_MEM_0_CNT(2u) | CP_REG_TO_MEM_0_IS_64B,
        static_cast<uint32_t>(dst_va & 0xFFFFFFFFULL),
        static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFULL),
    };
    return emit_pkt7(CP_REG_TO_MEM, payload, 3u);
}

NmEmitStatus A830IbBuilder::emit_ib1_preamble() {
    NmEmitStatus st = NM_EMIT_OK;
    const uint32_t mode0 = 0u;
    if ((st = emit_pkt7(CP_SET_MODE, &mode0, 1u)) != NM_EMIT_OK) return st;

    const uint32_t both_threads = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
    if ((st = emit_pkt7(CP_THREAD_CONTROL, &both_threads, 1u)) != NM_EMIT_OK) return st;

    // Invalidate caches & LRZ on IB1 entry
    auto emit_ev7 = [&](enum vgt_event_type ev) -> NmEmitStatus {
        const auto w = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t dw = static_cast<uint32_t>(w.value);
        return emit_pkt7(CP_EVENT_WRITE7, &dw, 1u);
    };
    if ((st = emit_ev7(CCU_INVALIDATE_COLOR)) != NM_EMIT_OK) return st;
    if ((st = emit_ev7(CCU_INVALIDATE_DEPTH)) != NM_EMIT_OK) return st;
    if ((st = emit_ev7(CACHE_INVALIDATE7)) != NM_EMIT_OK) return st;
    if ((st = emit_ev7(LRZ_CACHE_INVALIDATE)) != NM_EMIT_OK) return st;
    if ((st = emit_wfi()) != NM_EMIT_OK) return st;

    // Exact Mesa 85fda3b36405 `a8xx_base_raw_magic_regs` (freedreno_devices.py):
    for (int i = 0; i < 6; ++i) {
        if ((st = emit_reg32(GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, i, .dword = 0u))) != NM_EMIT_OK) return st;
    }
    const std::pair<uint32_t, uint32_t> magic_regs[] = {
        {REG_A6XX_RB_UNKNOWN_8818,                    0x00000000u},
        {REG_A6XX_RB_UNKNOWN_8819,                    0x00000000u},
        {REG_A6XX_RB_UNKNOWN_881A,                    0x00000000u},
        {REG_A6XX_RB_UNKNOWN_881B,                    0x00000000u},
        {REG_A6XX_RB_UNKNOWN_881C,                    0x00000000u},
        {REG_A6XX_RB_UNKNOWN_881D,                    0x00000000u},
        {REG_A6XX_RB_UNKNOWN_881E,                    0x00000000u},
        {REG_A7XX_RB_LRZ_CNTL2,                       0x00000000u},
        {REG_A8XX_RB_RESOLVE_CNTL_5,                  0x00000001u},
        {REG_A7XX_SP_UNKNOWN_AB01,                    0x00000000u},
        {REG_A7XX_SP_HLSQ_MODE_CNTL,                  0x00000000u},
        {REG_A8XX_SP_UNKNOWN_AB23,                    0x00000000u},
        {REG_A6XX_TPL1_PS_ROTATION_CNTL,              0x00000004u},
        {REG_A6XX_TPL1_PS_SWIZZLE_CNTL,               0x00000000u},
        {REG_A8XX_PC_UNKNOWN_980B,                    0x00800280u},
        {REG_A8XX_PC_MODE_CNTL,                       0x00003f00u},
    };
    for (const auto &[reg, val] : magic_regs) {
        if ((st = emit_pkt4(reg, &val, 1u)) != NM_EMIT_OK) return st;
    }

    // Core static regs matching Mesa 85fda3b36405 `tu6_init_static_regs<A8XX>`
    // (dropping SP_NC_MODE_CNTL_2, VPC_LB_MODE_CNTL, PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE, UCHE_UNKNOWN_0E10).
    const uint32_t perf_mask = 0x3fu;
    const uint32_t rb_mode = 0x00000010u;
    const uint32_t zero = 0u;
    if ((st = emit_pkt4(REG_A6XX_SP_PERFCTR_SHADER_MASK, &perf_mask, 1u)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(SP_GFX_USIZE(A8XX))) != NM_EMIT_OK) return st;
    if ((st = emit_pkt4(REG_A6XX_SP_UNKNOWN_A9A8, &zero, 1u)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_SP_MODE_CNTL(
             .constant_demotion_enable = true,
             .isammode = ISAMMODE_GL,
             .shared_consts_enable = false))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true))) != NM_EMIT_OK) return st;
    if ((st = emit_pkt4(REG_A6XX_RB_MODE_CNTL, &rb_mode, 1u)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_MODE_CNTL(A8XX, .dword = 0x2u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(VPC_REPLACE_MODE_CNTL(A8XX, .invert = false))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(VPC_ROTATION_CNTL(A8XX))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(VPC_SO_OVERRIDE(A8XX, .disable = true))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(RB_LB_PARAM_LIMIT(A8XX, .primallocthreshold = 7u))) != NM_EMIT_OK) return st;

    // Disable all SDS draw state groups and set visibility override
    const uint32_t sds_disable[3] = {
        CP_SET_DRAW_STATE__0_COUNT(0u) | CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS,
        0u,
        0u,
    };
    if ((st = emit_pkt7(CP_SET_DRAW_STATE, sds_disable, 3u)) != NM_EMIT_OK) return st;
    const uint32_t vis_override = 1u;
    if ((st = emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &vis_override, 1u)) != NM_EMIT_OK) return st;

    // Switch to BR thread with concurrent binning disabled (matches Turnip single-thread path)
    const uint32_t br_thread =
        CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) | CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
    return emit_pkt7(CP_THREAD_CONTROL, &br_thread, 1u);
}

NmEmitStatus A830IbBuilder::emit_compute_pipeline(const A830ComputePipelineDesc &desc) {
    // Mesa tu6_emit_xs(): "binary_iova should be aligned to 1 instrlen unit (128 bytes)".
    if (desc.shader_va == 0ULL || (desc.shader_va & 0x7FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    // QCTDD10982019 (A830 a8xx_gen1): double per-SP private memory size in per-wave layout!
    uint32_t per_fiber = align_up_u32(desc.pvtmem_per_fiber_bytes, 512u);
    uint32_t per_sp = 0u;
    if (per_fiber > 0u && desc.pvtmem_va != 0ULL) {
        per_sp = align_up_u32(per_fiber * desc.fibers_per_sp, 4096u);
        if (desc.pvtmem_per_wave) {
            per_sp *= 2u; // QCTDD10982019_double_pvtmem_size = True
        }
    }

    // Mesa tu6_emit_cs_config(): shared_size = MAX2((v->shared_size - 1) / 1024, 1).
    // NOTE: the minimum is 1 even when the shader declares no shared memory.
    const uint32_t shared_blocks =
        (desc.shared_size_bytes == 0u)
            ? 1u
            : std::min<uint32_t>(31u, std::max<uint32_t>(1u, (desc.shared_size_bytes - 1u) / 1024u));

    // Mesa tu6_emit_cs_config(): constant RAM mode from v->constlen.
    const enum a6xx_const_ram_mode const_ram_mode =
        desc.constlen_vec4s > 256 ? CONSTLEN_512 :
        (desc.constlen_vec4s > 192 ? CONSTLEN_256 :
        (desc.constlen_vec4s > 128 ? CONSTLEN_192 : CONSTLEN_128));

    std::vector<std::pair<uint32_t, uint32_t>> crb;
    auto add32 = [&](struct fd_reg_pair r) {
        crb.emplace_back(r.reg, static_cast<uint32_t>(r.value & 0xFFFFFFFFULL));
    };
    auto add64 = [&](struct fd_reg_pair r, uint64_t val) {
        const uint64_t c = r.value | val;
        crb.emplace_back(r.reg, static_cast<uint32_t>(c & 0xFFFFFFFFULL));
        crb.emplace_back(r.reg + 1u, static_cast<uint32_t>((c >> 32u) & 0xFFFFFFFFULL));
    };

    // ---- crb #1: tu6_emit_cs_config() first bunch (SP_UPDATE_CNTL .. SP_CS_VGS_CNTL) ----
    // SP_UPDATE_CNTL must be emitted before the CS state. On A8XX only the *_state
    // bits exist (cs_uav / cs_bindless are dropped by __SP_UPDATE_CNTL<A8XX>).
    add32(SP_UPDATE_CNTL(A8XX, .cs_state = true, .cs_uav = true));
    add32(A6XX_SP_MODE_CNTL(
        .constant_demotion_enable = true,
        .isammode = ISAMMODE_GL,
        .shared_consts_enable = false));
    // tu6_emit_xs_config(): SP_CS_CONST_CONFIG then SP_CS_CONFIG.
    add32(SP_CS_CONST_CONFIG(A8XX,
                             .constlen = desc.constlen_vec4s,
                             .enabled = true,
                             .read_imm_shared_consts = desc.push_consts_shared_preamble));
    add32(A6XX_SP_CS_CONFIG(
        .bindless_tex = desc.bindless_tex,
        .bindless_samp = desc.bindless_samp,
        .bindless_uav = desc.bindless_uav,
        .bindless_ubo = desc.bindless_ubo,
        .enabled = true,
        .ntex = desc.ntex,
        .nsamp = desc.nsamp,
        .nuav = desc.nuav));
    // tu6_emit_xs(MESA_SHADER_COMPUTE): devices WITHOUT supports_double_threadsize
    // force SP_CS_CNTL_0.threadsize = THREAD128 (THREAD64 only applies to
    // SP_PS_WAVE_CNTL). The previous THREAD64 here was wrong.
    add32(A6XX_SP_CS_CNTL_0(
        .halfregfootprint = desc.half_regs,
        .fullregfootprint = desc.full_regs,
        .branchstack = desc.branchstack,
        .threadsize = THREAD128,
        .computerrmodeen = desc.round_robin_mode,
        .earlypreamble = desc.early_preamble,
        .mergedregs = desc.merged_regs));
    add32(A6XX_SP_CS_INSTR_SIZE(desc.instrlen_blocks));
    add32(A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(0u));
    add64(pack_A6XX_SP_CS_BASE({.qword = desc.shader_va}), 0ULL);
    add32(A6XX_SP_CS_PVT_MEM_PARAM(.memsizeperitem = per_fiber));
    add64(pack_A6XX_SP_CS_PVT_MEM_BASE({.qword = desc.pvtmem_va}), 0ULL);
    add32(A6XX_SP_CS_PVT_MEM_SIZE(
        .totalpvtmemsize = per_sp,
        .perwavememlayout = (per_sp > 0u) && desc.pvtmem_per_wave));
    add32(A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = per_sp));
    add32(SP_CS_VGS_CNTL(A8XX, .dword = 0u));

    NmEmitStatus st = emit_context_reg_bunch(crb);
    if (st != NM_EMIT_OK) return st;

    // ---- crb #2: tu6_emit_cs_config() second bunch (SP_CS_CNTL_1 .. SP_CS_HYSTERESIS) ----
    crb.clear();
    add32(A6XX_SP_CS_CNTL_1(.shared_size = shared_blocks,
                            .constantrammode = const_ram_mode));
    // CHIP != A6XX path of tu6_emit_cs_config(): wgtileheight comes from local_size[1].
    add32(SP_CS_WGE_CNTL(
        A8XX,
        .linearlocalidregid = 0xFCu,
        .threadsize = THREAD128,
        .workgrouprastorderzfirsten = true,
        .wgtilewidth = 4u,
        .wgtileheight = desc.wgtile_height));
    add32(SP_PS_WAVE_CNTL(A8XX, .threadsize = THREAD64));
    add32(A6XX_SP_CS_WIE_CNTL_0(
        .wgidconstid = desc.wgid_constid,
        .wgsizeconstid = 0xFCu,
        .wgoffsetconstid = 0xFCu,
        .localidregid = desc.local_id_regid));
    add32(SP_CS_WIE_CNTL_1(
        A8XX,
        .linearlocalidregid = 0xFCu,
        .threadsize = THREAD128,
        .workitemrastorder = WORKITEMRASTORDER_TILED));
    add32(SP_CS_HYSTERESIS(A8XX, .dword = 0u));

    return emit_context_reg_bunch(crb);
}

NmEmitStatus A830IbBuilder::emit_compute_bindless_base(uint32_t slot, uint64_t desc_table_va) {
    if (slot >= 8u || desc_table_va == 0ULL || (desc_table_va & 0x3FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const auto bl = __SP_CS_BINDLESS_BASE_DESCRIPTOR<A8XX>(
        static_cast<int>(slot), {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = desc_table_va});
    NmEmitStatus st = emit_reg64(bl);
    if (st != NM_EMIT_OK) return st;
    return emit_bindless_invalidate(true, false);
}

NmEmitStatus A830IbBuilder::emit_compute_dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                                  uint32_t local_x, uint32_t local_y, uint32_t local_z) {
    if (groups_x == 0u || groups_y == 0u || groups_z == 0u ||
        local_x == 0u || local_y == 0u || local_z == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = emit_set_marker(RM6_COMPUTE, false);
    if (st != NM_EMIT_OK) return st;

    const uint32_t nd0 = static_cast<uint32_t>(SP_CS_NDRANGE_0(
        A8XX,
        .kerneldim = 3u,
        .localsizex = local_x - 1u,
        .localsizey = local_y - 1u,
        .localsizez = local_z - 1u).value);
    // A8XX SP_CS_NDRANGE_0..6 occupy 0xa9d4..0xa9da (7 dwords; 0xa9db is SP_CS_WGE_CNTL!).
    // SP_CS_NDRANGE_7 sits separately at 0xa9df.
    const uint32_t nd[7] = {
        nd0,
        groups_x * local_x,
        0u,
        groups_y * local_y,
        0u,
        groups_z * local_z,
        0u,
    };
    const auto nd0_reg = SP_CS_NDRANGE_0(A8XX, .dword = 0u);
    if ((st = emit_pkt4(nd0_reg.reg, nd, 7u)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(SP_CS_NDRANGE_7(
             A8XX,
             .localsizex = local_x - 1u,
             .localsizey = local_y - 1u,
             .localsizez = local_z - 1u))) != NM_EMIT_OK) return st;

    const uint32_t exec_cs[4] = {0u, groups_x, groups_y, groups_z};
    return emit_pkt7(CP_EXEC_CS, exec_cs, 4u);
}

NmEmitStatus A830IbBuilder::emit_compute_dispatch_indirect(uint64_t indirect_va,
                                                           uint32_t local_x, uint32_t local_y, uint32_t local_z) {
    if (indirect_va == 0ULL || (indirect_va & 0x3ULL) != 0ULL ||
        local_x == 0u || local_y == 0u || local_z == 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    NmEmitStatus st = emit_set_marker(RM6_COMPUTE, false);
    if (st != NM_EMIT_OK) return st;

    const auto nd0 = SP_CS_NDRANGE_0(
        A8XX,
        .kerneldim = 3u,
        .localsizex = local_x - 1u,
        .localsizey = local_y - 1u,
        .localsizez = local_z - 1u);
    if ((st = emit_reg32(nd0)) != NM_EMIT_OK) return st;

    // A830 WFI + WAIT_FOR_ME before indirect dispatch
    if ((st = emit_wfi()) != NM_EMIT_OK) return st;
    if ((st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u)) != NM_EMIT_OK) return st;

    const uint32_t payload[4] = {
        0u,
        static_cast<uint32_t>(indirect_va & 0xFFFFFFFFULL),
        static_cast<uint32_t>((indirect_va >> 32u) & 0xFFFFFFFFULL),
        A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(local_x - 1u) |
            A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(local_y - 1u) |
            A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(local_z - 1u),
    };
    return emit_pkt7(CP_EXEC_CS_INDIRECT, payload, 4u);
}

NmEmitStatus A830IbBuilder::emit_copy_buffer(uint64_t src_va, uint64_t dst_va, uint32_t byte_len) {
    if (src_va == 0ULL || dst_va == 0ULL || byte_len == 0u ||
        (src_va & 0x3ULL) != 0ULL || (dst_va & 0x3ULL) != 0ULL || (byte_len & 0x3u) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const uint32_t dwords = byte_len / 4u;
    for (uint32_t i = 0u; i < dwords; ++i) {
        const uint64_t s = src_va + static_cast<uint64_t>(i) * 4ULL;
        const uint64_t d = dst_va + static_cast<uint64_t>(i) * 4ULL;
        const uint32_t p[5] = {
            0u,
            static_cast<uint32_t>(d & 0xFFFFFFFFULL),
            static_cast<uint32_t>((d >> 32u) & 0xFFFFFFFFULL),
            static_cast<uint32_t>(s & 0xFFFFFFFFULL),
            static_cast<uint32_t>((s >> 32u) & 0xFFFFFFFFULL),
        };
        NmEmitStatus st = emit_pkt7(CP_MEM_TO_MEM, p, 5u);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

NmEmitStatus A830IbBuilder::emit_fill_buffer_u32(uint64_t dst_va, uint32_t value, uint32_t dword_count) {
    if (dst_va == 0ULL || (dst_va & 0x3ULL) != 0ULL || dword_count == 0u || dword_count > 1024u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::vector<uint32_t> payload;
    payload.reserve(2u + dword_count);
    payload.push_back(static_cast<uint32_t>(dst_va & 0xFFFFFFFFULL));
    payload.push_back(static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFULL));
    for (uint32_t i = 0u; i < dword_count; ++i) payload.push_back(value);
    return emit_pkt7(CP_MEM_WRITE, payload.data(), static_cast<uint32_t>(payload.size()));
}

NmEmitStatus A830IbBuilder::emit_a2d_clear(const A830A2dSurfaceDesc &dst, const uint32_t clear_dw[4]) {
    if (dst.gpu_va == 0ULL || (dst.gpu_va & 0x3FULL) != 0ULL ||
        dst.width == 0u || dst.height == 0u || dst.stride_bytes == 0u || (dst.stride_bytes & 0x3Fu) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    enum a3xx_color_swap swap = WZYX;
    enum a6xx_2d_ifmt ifmt = R2D_UNORM8;
    bool srgb = false;
    const enum a6xx_format hw_fmt = map_color_fmt(dst.pixel_format, swap, ifmt, srgb);
    if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;

    bool ubwc = false;
    const enum a6xx_tile_mode tile = map_tile_mode(dst.layout, ubwc);
    const enum a3xx_color_swap eff_swap = (tile != TILE6_LINEAR) ? WZYX : swap;

    NmEmitStatus st = emit_set_marker(RM6_BLIT2DSCALE, false);
    if (st != NM_EMIT_OK) return st;

    if ((st = emit_reg32(A6XX_RB_A2D_BLT_CNTL(
             .solid_color = true,
             .color_format = hw_fmt,
             .scissor = true,
             .mask = 0xFu,
             .ifmt = ifmt))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_BLT_CNTL(
             A8XX,
             .solid_color = true,
             .color_format = hw_fmt,
             .scissor = true,
             .mask = 0xFu,
             .ifmt = ifmt))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_A2D_DEST_BUFFER_INFO(
             .color_format = hw_fmt,
             .tile_mode = tile,
             .color_swap = eff_swap,
             .flags = ubwc,
             .srgb = srgb))) != NM_EMIT_OK) return st;
    if ((st = emit_reg64(pack_A6XX_RB_A2D_DEST_BUFFER_BASE({.qword = dst.gpu_va}))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_A2D_DEST_BUFFER_PITCH(dst.stride_bytes))) != NM_EMIT_OK) return st;
    if (ubwc) {
        if ((st = emit_reg64(pack_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE({.qword = dst.flag_va}))) != NM_EMIT_OK) return st;
        if ((st = emit_reg32(A6XX_RB_A2D_DEST_FLAG_BUFFER_PITCH(
                 .pitch = dst.flag_pitch,
                 .array_pitch = dst.flag_array_pitch))) != NM_EMIT_OK) return st;
    }
    if ((st = emit_pkt4(REG_A6XX_RB_A2D_CLEAR_COLOR_DW0, clear_dw, 4u)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SCISSOR_BR(A8XX, .x = dst.width - 1u, .y = dst.height - 1u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_DEST_TL(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_DEST_BR(A8XX, .x = dst.width - 1u, .y = dst.height - 1u))) != NM_EMIT_OK) return st;

    const uint32_t blit_op = CP_BLIT_0_OP(BLIT_OP_SCALE);
    return emit_pkt7(CP_BLIT, &blit_op, 1u);
}

NmEmitStatus A830IbBuilder::emit_a2d_copy(const A830A2dSurfaceDesc &src, const A830A2dSurfaceDesc &dst) {
    if (src.gpu_va == 0ULL || dst.gpu_va == 0ULL ||
        (src.gpu_va & 0x3FULL) != 0ULL || (dst.gpu_va & 0x3FULL) != 0ULL ||
        src.width == 0u || src.height == 0u || dst.width == 0u || dst.height == 0u ||
        (src.stride_bytes & 0x3Fu) != 0u || (dst.stride_bytes & 0x3Fu) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    enum a3xx_color_swap s_swap = WZYX, d_swap = WZYX;
    enum a6xx_2d_ifmt s_ifmt = R2D_UNORM8, d_ifmt = R2D_UNORM8;
    bool s_srgb = false, d_srgb = false;
    const enum a6xx_format s_fmt = map_color_fmt(src.pixel_format, s_swap, s_ifmt, s_srgb);
    const enum a6xx_format d_fmt = map_color_fmt(dst.pixel_format, d_swap, d_ifmt, d_srgb);
    if (s_fmt == FMT6_NONE || d_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;

    bool s_ubwc = false, d_ubwc = false;
    const enum a6xx_tile_mode s_tile = map_tile_mode(src.layout, s_ubwc);
    const enum a6xx_tile_mode d_tile = map_tile_mode(dst.layout, d_ubwc);
    const enum a3xx_color_swap s_eff_swap = (s_tile != TILE6_LINEAR) ? WZYX : s_swap;
    const enum a3xx_color_swap d_eff_swap = (d_tile != TILE6_LINEAR) ? WZYX : d_swap;

    NmEmitStatus st = emit_set_marker(RM6_BLIT2DSCALE, false);
    if (st != NM_EMIT_OK) return st;

    if ((st = emit_reg32(A6XX_RB_A2D_BLT_CNTL(
             .color_format = d_fmt,
             .scissor = true,
             .mask = 0xFu,
             .ifmt = d_ifmt,
             .copy = true))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_BLT_CNTL(
             A8XX,
             .color_format = d_fmt,
             .scissor = true,
             .mask = 0xFu,
             .ifmt = d_ifmt,
             .copy = true))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(SP_A2D_OUTPUT_INFO(
             A8XX,
             .half_precision = is_a2d_half_precision(dst.pixel_format),
             .ifmt_type = OUTPUT_IFMT_2D_FLOAT,
             .color_format = (d_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : d_fmt,
             .srgb = d_srgb,
             .mask = 0xFu))) != NM_EMIT_OK) return st;

    if ((st = emit_reg32(A6XX_RB_A2D_DEST_BUFFER_INFO(
             .color_format = d_fmt,
             .tile_mode = d_tile,
             .color_swap = d_eff_swap,
             .flags = d_ubwc,
             .srgb = d_srgb))) != NM_EMIT_OK) return st;
    if ((st = emit_reg64(pack_A6XX_RB_A2D_DEST_BUFFER_BASE({.qword = dst.gpu_va}))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_A2D_DEST_BUFFER_PITCH(dst.stride_bytes))) != NM_EMIT_OK) return st;
    if (d_ubwc) {
        if ((st = emit_reg64(pack_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE({.qword = dst.flag_va}))) != NM_EMIT_OK) return st;
        if ((st = emit_reg32(A6XX_RB_A2D_DEST_FLAG_BUFFER_PITCH(
                 .pitch = dst.flag_pitch,
                 .array_pitch = dst.flag_array_pitch))) != NM_EMIT_OK) return st;
    }

    if ((st = emit_reg32(TPL1_A2D_SRC_TEXTURE_INFO(
             A8XX,
             .color_format = (s_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : s_fmt,
             .tile_mode = s_tile,
             .color_swap = s_eff_swap,
             .flags = s_ubwc,
             .srgb = s_srgb,
             .unk20 = true,
             .unk22 = true))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(TPL1_A2D_SRC_TEXTURE_SIZE(
             A8XX,
             .width = src.width,
             .height = src.height))) != NM_EMIT_OK) return st;
    if ((st = emit_reg64(__TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({.qword = src.gpu_va}))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = src.stride_bytes))) != NM_EMIT_OK) return st;
    if (s_ubwc) {
        if ((st = emit_reg64(__TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({.qword = src.flag_va}))) != NM_EMIT_OK) return st;
        if ((st = emit_reg32(TPL1_A2D_SRC_TEXTURE_FLAG_PITCH(A8XX, src.flag_pitch))) != NM_EMIT_OK) return st;
    }

    if ((st = emit_reg32(GRAS_A2D_SCISSOR_TL(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SCISSOR_BR(A8XX, .x = dst.width - 1u, .y = dst.height - 1u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_DEST_TL(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_DEST_BR(A8XX, .x = dst.width - 1u, .y = dst.height - 1u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SRC_XMIN(A8XX, 0))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SRC_XMAX(A8XX, static_cast<int32_t>(src.width - 1u)))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SRC_YMIN(A8XX, 0))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_A2D_SRC_YMAX(A8XX, static_cast<int32_t>(src.height - 1u)))) != NM_EMIT_OK) return st;

    const uint32_t blit_op = CP_BLIT_0_OP(BLIT_OP_SCALE);
    return emit_pkt7(CP_BLIT, &blit_op, 1u);
}

NmEmitStatus A830IbBuilder::emit_ccu_and_vpc_config(bool gmem_mode) {
    const A830GmemCacheConfig cfg = compute_a830_gmem_cache_config(gmem_mode);

    // Exact Mesa 85fda3b36405 `emit_rb_ccu_cntl<A8XX>` + `emit_vpc_attr_buf<A8XX>`:
    NmEmitStatus st = emit_reg32(RB_CCU_CACHE_CNTL(
        A8XX,
        .depth_cache_size = cfg.depth_cache_fraction,
        .depth_offset = cfg.depth_ccu_offset,
        .color_cache_size = cfg.color_cache_fraction,
        .color_offset = cfg.color_ccu_offset));
    if (st != NM_EMIT_OK) return st;

    std::vector<std::pair<uint32_t, uint32_t>> vpc_crb;
    auto add = [&](struct fd_reg_pair r) {
        vpc_crb.emplace_back(r.reg, static_cast<uint32_t>(r.value & 0xFFFFFFFFULL));
    };
    add(VPC_ATTR_BUF_GMEM_SIZE(A8XX, cfg.vpc_attr_buf_size));
    add(VPC_ATTR_BUF_GMEM_BASE(A8XX, cfg.vpc_attr_buf_offset));
    add(PC_ATTR_BUF_GMEM_SIZE(A8XX, cfg.vpc_attr_buf_size));
    add(VPC_POS_BUF_GMEM_SIZE(A8XX, cfg.vpc_pos_buf_size));
    add(VPC_POS_BUF_GMEM_BASE(A8XX, cfg.vpc_pos_buf_offset));
    add(PC_POS_BUF_GMEM_SIZE(A8XX, cfg.vpc_pos_buf_size));
    add(VPC_BV_POS_BUF_GMEM_BASE(A8XX, cfg.vpc_bv_pos_buf_offset));
    add(VPC_BV_POS_BUF_GMEM_SIZE(A8XX, cfg.vpc_bv_pos_buf_size));
    add(PC_BV_POS_BUF_GMEM_SIZE(A8XX, cfg.vpc_bv_pos_buf_size));
    return emit_context_reg_bunch(vpc_crb);
}

NmEmitStatus A830IbBuilder::emit_bin_geometry(uint32_t bin_w, uint32_t bin_h, bool gmem_mode,
                                              uint32_t mrt_mask, bool has_depth, bool has_stencil) {
    NmEmitStatus st = NM_EMIT_OK;
    if ((st = emit_reg32(GRAS_SC_BIN_CNTL(
             A8XX,
             .binw = bin_w,
             .binh = bin_h,
             .render_mode = RENDERING_PASS,
             .buffers_location = gmem_mode ? BUFFERS_IN_GMEM : BUFFERS_IN_SYSMEM))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(RB_CNTL(
             A8XX,
             .binw = bin_w,
             .binh = bin_h,
             .render_mode = RENDERING_PASS,
             .buffers_location = gmem_mode ? BUFFERS_IN_GMEM : BUFFERS_IN_SYSMEM))) != NM_EMIT_OK) return st;

    // Mandatory A8XX per-stage bin size & GMEM dimension registers (Mesa tu_cmd_buffer.cc:974-998).
    // Note: RB_RENDER_CNTL / GRAS_SU_RENDER_CNTL / SP_RENDER_CNTL are REMOVED on A8XX!
    std::vector<std::pair<uint32_t, uint32_t>> crb;
    auto add = [&](struct fd_reg_pair r) {
        crb.emplace_back(r.reg, static_cast<uint32_t>(r.value & 0xFFFFFFFFULL));
    };
    add(TPL1_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h));
    add(TPL1_A2D_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h));
    add(SP_BIN_SIZE(A8XX, .binw = bin_w, .binh = bin_h));
    for (int i = 0; i < 8; ++i) {
        const bool active = ((mrt_mask & (1u << i)) != 0u);
        add(RB_MRT_GMEM_DIMENSION_REG(A8XX, i,
                                      .width = active ? bin_w : 0u,
                                      .height = active ? bin_h : 0u));
    }
    add(RB_DEPTH_GMEM_DIMENSION(A8XX, .width = has_depth ? bin_w : 0u, .height = has_depth ? bin_h : 0u));
    add(RB_STENCIL_GMEM_DIMENSION(A8XX, .width = (has_depth || has_stencil) ? bin_w : 0u,
                                  .height = (has_depth || has_stencil) ? bin_h : 0u));
    return emit_context_reg_bunch(crb);
}

NmEmitStatus A830IbBuilder::emit_sysmem_pass_begin(uint32_t width, uint32_t height,
                                                   const A830RenderTargetDesc *rts, uint32_t rt_count) {
    if (width == 0u || height == 0u || rt_count > 8u || (rt_count > 0u && !rts)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    NmEmitStatus st = emit_set_marker(RM6_DIRECT_RENDER, false);
    if (st != NM_EMIT_OK) return st;

    if ((st = emit_ccu_and_vpc_config(false)) != NM_EMIT_OK) return st;

    uint32_t mrt_mask = 0u;
    for (uint32_t i = 0u; i < rt_count; ++i) mrt_mask |= (1u << i);
    if ((st = emit_bin_geometry(0u, 0u, false, mrt_mask, false, false)) != NM_EMIT_OK) return st;

    // Mark all active RTs as sysmem in RB_BUFFER_CNTL
    if ((st = emit_reg32(RB_BUFFER_CNTL(
             A8XX,
             .rt0_sysmem = (rt_count > 0u),
             .rt1_sysmem = (rt_count > 1u),
             .rt2_sysmem = (rt_count > 2u),
             .rt3_sysmem = (rt_count > 3u),
             .rt4_sysmem = (rt_count > 4u),
             .rt5_sysmem = (rt_count > 5u),
             .rt6_sysmem = (rt_count > 6u),
             .rt7_sysmem = (rt_count > 7u)))) != NM_EMIT_OK) return st;

    if ((st = emit_reg32(GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_SC_WINDOW_SCISSOR_BR(A8XX, .x = width - 1u, .y = height - 1u))) != NM_EMIT_OK) return st;

    uint32_t srgb_mask = 0u;
    for (uint32_t i = 0u; i < rt_count; ++i) {
        enum a3xx_color_swap swap = WZYX;
        enum a6xx_2d_ifmt ifmt = R2D_UNORM8;
        bool srgb = false;
        const enum a6xx_format hw_fmt = map_color_fmt(rts[i].pixel_format, swap, ifmt, srgb);
        if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
        bool ubwc = false;
        const enum a6xx_tile_mode tile = map_tile_mode(rts[i].layout, ubwc);
        const enum a3xx_color_swap eff_swap = (tile != TILE6_LINEAR) ? WZYX : swap;
        if (srgb) srgb_mask |= (1u << i);

        if ((st = emit_reg32(RB_MRT_BUF_INFO(
                 A8XX, static_cast<int>(i),
                 .color_format = hw_fmt,
                 .color_tile_mode = tile,
                 .color_swap = eff_swap,
                 .losslesscompen = ubwc))) != NM_EMIT_OK) return st;
        if ((st = emit_reg32(A6XX_RB_MRT_PITCH(static_cast<int>(i), rts[i].stride_bytes))) != NM_EMIT_OK) return st;
        if ((st = emit_reg64(pack_A6XX_RB_MRT_BASE(static_cast<int>(i), {.qword = rts[i].gpu_va}))) != NM_EMIT_OK) return st;
        if (ubwc) {
            if ((st = emit_reg64(pack_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(static_cast<int>(i), {.qword = rts[i].flag_va}))) != NM_EMIT_OK) return st;
            if ((st = emit_reg32(A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
                     static_cast<int>(i),
                     .pitch = rts[i].flag_pitch,
                     .array_pitch = rts[i].flag_array_pitch))) != NM_EMIT_OK) return st;
        }
    }
    if ((st = emit_reg32(A6XX_RB_SRGB_CNTL(.dword = srgb_mask))) != NM_EMIT_OK) return st;
    return emit_reg32(A6XX_SP_SRGB_CNTL(.dword = srgb_mask));
}

NmEmitStatus A830IbBuilder::emit_sysmem_pass_end() {
    return emit_barrier(true, true, true);
}

NmEmitStatus A830IbBuilder::emit_gmem_tile_pass(uint32_t width, uint32_t height,
                                                uint32_t bin_w, uint32_t bin_h,
                                                const A830RenderTargetDesc &rt0,
                                                uint32_t clear_rgba_unorm8[4]) {
    if (width == 0u || height == 0u || bin_w == 0u || bin_h == 0u ||
        (bin_w % NM_ADRENO830_TILE_ALIGN_W) != 0u || (bin_h % NM_ADRENO830_TILE_ALIGN_H) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    enum a3xx_color_swap swap = WZYX;
    enum a6xx_2d_ifmt ifmt = R2D_UNORM8;
    bool srgb = false;
    const enum a6xx_format hw_fmt = map_color_fmt(rt0.pixel_format, swap, ifmt, srgb);
    if (hw_fmt == FMT6_NONE) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    bool ubwc = false;
    const enum a6xx_tile_mode tile = map_tile_mode(rt0.layout, ubwc);
    const enum a3xx_color_swap eff_swap = (tile != TILE6_LINEAR) ? WZYX : swap;

    NmEmitStatus st = NM_EMIT_OK;
    // 1. Clean & invalidate CCU, program 12 MiB GMEM / 6-CCU / 3-slice / VPC config
    if ((st = emit_barrier(false, true, true)) != NM_EMIT_OK) return st;
    if ((st = emit_ccu_and_vpc_config(true)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(RB_BUFFER_CNTL(A8XX))) != NM_EMIT_OK) return st; // All RTs in GMEM
    if ((st = emit_bin_geometry(bin_w, bin_h, true, 0x1u, false, false)) != NM_EMIT_OK) return st;

    // 2. Tile (0,0) render start marker with A8XX USES_GMEM
    if ((st = emit_set_marker(RM6_BIN_RENDER_START, true)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_WINDOW_OFFSET(.x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(SP_WINDOW_OFFSET(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_TPL1_WINDOW_OFFSET(.x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = 0u, .y = 0u))) != NM_EMIT_OK) return st;

    const uint32_t tile_x2 = std::min<uint32_t>(width, bin_w) - 1u;
    const uint32_t tile_y2 = std::min<uint32_t>(height, bin_h) - 1u;
    if ((st = emit_reg32(GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(GRAS_SC_WINDOW_SCISSOR_BR(A8XX, .x = tile_x2, .y = tile_y2))) != NM_EMIT_OK) return st;

    // 3. GMEM tile clear (BLIT_EVENT_CLEAR) + A8XX RB_RESOLVE_GMEM_{DIMENSION,PARTITION,BUFFER_CNTL}
    if ((st = emit_reg32(RB_RESOLVE_GMEM_DIMENSION(A8XX, .width = bin_w, .height = bin_h))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(RB_RESOLVE_GMEM_PARTITION(A8XX, .dword = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(RB_RESOLVE_GMEM_BUFFER_CNTL(A8XX, .full_in_gmem = false))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(.samples = map_samples(rt0.sample_count)))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(rt0.gmem_offset))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_CNTL_1(.x = 0u, .y = 0u))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_CNTL_2(.x = tile_x2, .y = tile_y2))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(RB_CLEAR_TARGET(A8XX, .clear_mode = CLEAR_MODE_GMEM))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_OPERATION(
             .type = BLIT_EVENT_CLEAR,
             .clear_mask = 0xFu))) != NM_EMIT_OK) return st;
    if ((st = emit_pkt4(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, clear_rgba_unorm8, 4u)) != NM_EMIT_OK) return st;

    const auto ev_res = CP_EVENT_WRITE7_0(
        .event = CCU_RESOLVE, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
    const uint32_t ev_res_dw = static_cast<uint32_t>(ev_res.value);
    if ((st = emit_pkt7(CP_EVENT_WRITE7, &ev_res_dw, 1u)) != NM_EMIT_OK) return st;

    // 4. Bind GMEM RT0 for draw
    if ((st = emit_reg32(RB_MRT_BUF_INFO(
             A8XX, 0,
             .color_format = hw_fmt,
             .color_tile_mode = TILE6_2,
             .color_swap = WZYX))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_MRT_BASE_GMEM(0, rt0.gmem_offset))) != NM_EMIT_OK) return st;

    // 5. Store tile from GMEM -> sysmem (BLIT_EVENT_STORE + RM6_BIN_RESOLVE + RM6_BIN_RENDER_END)
    if ((st = emit_set_marker(RM6_BIN_RESOLVE, true)) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
             .tile_mode = tile,
             .flags = ubwc,
             .samples = map_samples(rt0.sample_count),
             .color_swap = eff_swap,
             .color_format = hw_fmt))) != NM_EMIT_OK) return st;
    if ((st = emit_reg64(pack_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE({.qword = rt0.gpu_va}))) != NM_EMIT_OK) return st;
    if ((st = emit_reg32(A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH(rt0.stride_bytes))) != NM_EMIT_OK) return st;
    if (ubwc) {
        if ((st = emit_reg64(pack_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE({.qword = rt0.flag_va}))) != NM_EMIT_OK) return st;
        if ((st = emit_reg32(A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH(
                 .pitch = rt0.flag_pitch,
                 .array_pitch = rt0.flag_array_pitch))) != NM_EMIT_OK) return st;
    }
    if ((st = emit_reg32(A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_STORE))) != NM_EMIT_OK) return st;
    if ((st = emit_pkt7(CP_EVENT_WRITE7, &ev_res_dw, 1u)) != NM_EMIT_OK) return st;

    const auto ev_end = CP_EVENT_WRITE7_0(
        .event = CCU_END_RESOLVE_GROUP, .write_src = EV_WRITE_USER_32B, .write_dst = EV_DST_RAM);
    const uint32_t ev_end_dw = static_cast<uint32_t>(ev_end.value);
    if ((st = emit_pkt7(CP_EVENT_WRITE7, &ev_end_dw, 1u)) != NM_EMIT_OK) return st;

    if ((st = emit_set_marker(RM6_BIN_RENDER_END, true)) != NM_EMIT_OK) return st;
    return emit_barrier(true, true, true);
}

NmEmitStatus A830IbBuilder::emit_3d_pipeline(const A830Pipeline3dDesc &desc,
                                             const A830RenderTargetDesc *rts, uint32_t rt_count) {
    if (desc.vs_va == 0ULL || (desc.vs_va & 0x1FULL) != 0ULL ||
        (desc.ps_va != 0ULL && (desc.ps_va & 0x1FULL) != 0ULL) ||
        rt_count > 8u || (rt_count > 0u && !rts)) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }

    std::vector<std::pair<uint32_t, uint32_t>> crb;
    auto add32 = [&](struct fd_reg_pair r) {
        crb.emplace_back(r.reg, static_cast<uint32_t>(r.value & 0xFFFFFFFFULL));
    };
    auto add64 = [&](struct fd_reg_pair r, uint64_t val = 0ULL) {
        const uint64_t c = r.value | val;
        crb.emplace_back(r.reg, static_cast<uint32_t>(c & 0xFFFFFFFFULL));
        crb.emplace_back(r.reg + 1u, static_cast<uint32_t>((c >> 32u) & 0xFFFFFFFFULL));
    };

    // Vertex stage
    add32(A6XX_SP_VS_CONFIG(.bindless_tex = true, .bindless_samp = true,
                            .bindless_uav = true, .bindless_ubo = true, .enabled = true));
    add32(SP_VS_CONST_CONFIG(A8XX,
                             .constlen = std::max<uint32_t>(8u, align_up_u32(desc.vs_constlen, 4u)),
                             .enabled = true));
    add32(A6XX_SP_VS_CNTL_0(
        .halfregfootprint = 0u,
        .fullregfootprint = desc.vs_full_regs,
        .branchstack = desc.vs_branchstack,
        .mergedregs = true));
    add32(A6XX_SP_VS_INSTR_SIZE(desc.vs_instrlen));
    add32(A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(0u));
    add64(pack_A6XX_SP_VS_BASE({.qword = desc.vs_va}));

    // Mandatory A8XX erratum (`turnip-r35b`): explicitly zero disabled HS/DS/GS stage bases!
    add64(pack_A6XX_SP_HS_BASE({.qword = 0ULL}));
    add64(pack_A6XX_SP_DS_BASE({.qword = 0ULL}));
    add64(pack_A6XX_SP_GS_BASE({.qword = 0ULL}));

    // Fragment stage (or zeroed SP_PS_BASE for fragmentless depth-only pipeline)
    if (desc.ps_va != 0ULL) {
        add32(A6XX_SP_PS_CONFIG(.bindless_tex = true, .bindless_samp = true,
                                .bindless_uav = true, .bindless_ubo = true, .enabled = true));
        add32(SP_PS_CONST_CONFIG(A8XX,
                                 .constlen = std::max<uint32_t>(4u, align_up_u32(desc.ps_constlen, 4u)),
                                 .enabled = true));
        add32(A6XX_SP_PS_CNTL_0(
            .halfregfootprint = desc.ps_half_regs,
            .fullregfootprint = desc.ps_full_regs,
            .branchstack = desc.ps_branchstack,
            .threadsize = THREAD64, // A830 supports_double_threadsize = false
            .varying = (desc.ps_total_in != 0u),
            .lodpixmask = desc.ps_need_full_quad,
            .inoutregoverlap = true,
            .pixlodenable = desc.ps_need_pixlod,
            .earlypreamble = desc.ps_early_preamble,
            .mergedregs = true));
        // Mandatory A8XX RB_PS_CNTL mirroring pixlodenable/lodpixmask
        add32(RB_PS_CNTL(A8XX, .pixlodenable = desc.ps_need_pixlod, .lodpixmask = desc.ps_need_full_quad));
        add32(A6XX_SP_PS_INSTR_SIZE(desc.ps_instrlen));
        add32(A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(0u));
        add64(pack_A6XX_SP_PS_BASE({.qword = desc.ps_va}));
    } else {
        add32(A6XX_SP_PS_CONFIG(.enabled = false));
        add64(pack_A6XX_SP_PS_BASE({.qword = 0ULL}));
        add32(RB_PS_CNTL(A8XX));
    }

    // VFD + A8XX PC_VS_INPUT_CNTL
    add32(A6XX_VFD_CNTL_0(.fetch_cnt = desc.vs_attr_in, .decode_cnt = desc.vs_attr_in));
    add32(PC_VS_INPUT_CNTL(A8XX, .instr_cnt = desc.vs_attr_in, .sideband_cnt = desc.vs_sideband_cnt));

    // VPC / PC linkage summary (0xFF disables unused VPC sysval slots)
    add32(VPC_VS_CNTL(A8XX, .stride_in_vpc = desc.stride_in_vpc, .positionloc = 0u, .psizeloc = 0xFFu));
    add32(VPC_PS_CNTL(
        A8XX,
        .numnonposvar = desc.ps_total_in,
        .primidloc = 0xFFu,
        .varying = (desc.ps_total_in != 0u),
        .viewidloc = 0xFFu));
    add32(PC_VS_CNTL(A8XX, .stride_in_vpc = desc.stride_in_vpc));

    // Rasterization: A8XX adds GRAS_RAST_CNTL & GRAS_SU_STEREO_CNTL
    add32(GRAS_SU_CNTL(A8XX, .cull_back = desc.cull_back, .front_cw = desc.front_cw));
    add32(GRAS_SU_STEREO_CNTL(A8XX, .rendertargetindexincr = false, .viewportindexincr = false));
    add32(GRAS_CL_CNTL(A8XX, .vp_clip_code_ignore = true));
    add32(VPC_RAST_CNTL(A8XX, .mode = POLYMODE6_TRIANGLES));
    add32(PC_DGEN_RAST_CNTL(A8XX, .mode = POLYMODE6_TRIANGLES));
    add32(GRAS_RAST_CNTL(A8XX, .mode = POLYMODE6_TRIANGLES));
    add32(VPC_PS_RAST_CNTL(A8XX, .mode = POLYMODE6_TRIANGLES));

    // Depth: A8XX sets O_DEPTH_01_CLAMP_EN = 1!
    const bool z_read = desc.depth_test_enable && desc.depth_func != FUNC_NEVER && desc.depth_func != FUNC_ALWAYS;
    add32(A6XX_RB_DEPTH_CNTL(
        .z_test_enable = desc.depth_test_enable,
        .z_write_enable = desc.depth_test_enable && desc.depth_write_enable,
        .zfunc = desc.depth_func,
        .z_clamp_enable = true,
        .z_read_enable = z_read,
        .o_depth_01_clamp_en = true));

    // Blend + Mandatory A8XX SP_MRT_BLEND_CNTL mirroring RB_MRT_BLEND_CONTROL on every RT!
    uint32_t blend_mask = 0u;
    uint32_t out_mask = 0u;
    for (uint32_t i = 0u; i < rt_count; ++i) {
        const bool ben = rts[i].blend_enable;
        const uint32_t wmask = rts[i].write_mask & 0xFu;
        if (ben) blend_mask |= (1u << i);
        out_mask |= (wmask << (i * 4u));
        add32(A6XX_RB_MRT_CONTROL(
            static_cast<int>(i),
            .color_blend_en = ben,
            .alpha_blend_en = ben,
            .rop_code = ROP_COPY,
            .component_enable = wmask));
        add32(A6XX_RB_MRT_BLEND_CONTROL(
            static_cast<int>(i),
            .rgb_src_factor = FACTOR_SRC_ALPHA,
            .rgb_blend_opcode = BLEND_DST_PLUS_SRC,
            .rgb_dest_factor = FACTOR_ONE_MINUS_SRC_ALPHA,
            .alpha_src_factor = FACTOR_ONE,
            .alpha_blend_opcode = BLEND_DST_PLUS_SRC,
            .alpha_dest_factor = FACTOR_ONE_MINUS_SRC_ALPHA));
        add32(SP_MRT_BLEND_CNTL_REG(
            A8XX, static_cast<int>(i),
            .color_blend_en = ben,
            .alpha_blend_en = ben,
            .component_write_mask = wmask));
    }
    add32(A6XX_SP_PS_MRT_CNTL(.mrt = desc.mrt_count));
    add32(A6XX_RB_PS_MRT_CNTL(.mrt = desc.mrt_count));
    add32(A6XX_SP_PS_OUTPUT_MASK(.dword = out_mask));
    add32(A6XX_RB_PS_OUTPUT_MASK(.dword = out_mask));
    add32(SP_BLEND_CNTL(A8XX, .enable_blend = blend_mask, .independent_blend_en = true));
    add32(A6XX_RB_BLEND_CNTL(.blend_reads_dest = blend_mask, .independent_blend = true, .sample_mask = 0xFFFFu));

    return emit_context_reg_bunch(crb);
}

NmEmitStatus A830IbBuilder::emit_graphics_bindless_base(uint32_t slot, uint64_t desc_table_va) {
    if (slot >= 8u || desc_table_va == 0ULL || (desc_table_va & 0x3FULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    const auto bl = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<A8XX>(
        static_cast<int>(slot), {.desc_size = BINDLESS_DESCRIPTOR_64B, .qword = desc_table_va});
    NmEmitStatus st = emit_reg64(bl);
    if (st != NM_EMIT_OK) return st;
    return emit_bindless_invalidate(false, true);
}

NmEmitStatus A830IbBuilder::emit_viewport_scissor(uint32_t vp_idx, float x, float y, float w, float h,
                                                  float zmin, float zmax,
                                                  uint32_t sc_x, uint32_t sc_y, uint32_t sc_w, uint32_t sc_h) {
    if (vp_idx >= 16u || w <= 0.0f || h <= 0.0f || sc_w == 0u || sc_h == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const int idx = static_cast<int>(vp_idx);
    std::vector<std::pair<uint32_t, uint32_t>> crb;
    auto add = [&](struct fd_reg_pair r) {
        crb.emplace_back(r.reg, static_cast<uint32_t>(r.value & 0xFFFFFFFFULL));
    };
    add(GRAS_CL_VIEWPORT_XOFFSET(A8XX, idx, x + w * 0.5f));
    add(GRAS_CL_VIEWPORT_XSCALE(A8XX, idx, w * 0.5f));
    add(GRAS_CL_VIEWPORT_YOFFSET(A8XX, idx, y + h * 0.5f));
    add(GRAS_CL_VIEWPORT_YSCALE(A8XX, idx, -h * 0.5f));
    add(GRAS_CL_VIEWPORT_ZOFFSET(A8XX, idx, zmin));
    add(GRAS_CL_VIEWPORT_ZSCALE(A8XX, idx, zmax - zmin));
    add(GRAS_CL_VIEWPORT_ZCLAMP_MIN(A8XX, idx, std::min(zmin, zmax)));
    add(GRAS_CL_VIEWPORT_ZCLAMP_MAX(A8XX, idx, std::max(zmin, zmax)));
    // A8XX per-viewport RB_VIEWPORT_ZCLAMP_{MIN,MAX}[0..15]
    add(RB_VIEWPORT_ZCLAMP_MIN_REG(A8XX, idx, std::min(zmin, zmax)));
    add(RB_VIEWPORT_ZCLAMP_MAX_REG(A8XX, idx, std::max(zmin, zmax)));
    add(GRAS_SC_SCREEN_SCISSOR_TL(A8XX, idx, .x = sc_x, .y = sc_y));
    add(GRAS_SC_SCREEN_SCISSOR_BR(A8XX, idx, .x = sc_x + sc_w - 1u, .y = sc_y + sc_h - 1u));
    return emit_context_reg_bunch(crb);
}

NmEmitStatus A830IbBuilder::emit_draw_direct(enum pc_di_primtype prim, uint32_t vertex_count,
                                             uint32_t instance_count) {
    if (vertex_count == 0u || instance_count == 0u) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const uint32_t init =
        CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
        CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
        CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);
    const uint32_t payload[3] = {init, instance_count, vertex_count};
    return emit_pkt7(CP_DRAW_INDX_OFFSET, payload, 3u);
}

NmEmitStatus A830IbBuilder::emit_draw_indexed(enum pc_di_primtype prim, uint64_t index_va,
                                              enum a4xx_index_size index_size, uint32_t index_count,
                                              uint32_t instance_count, uint32_t max_indices) {
    if (index_va == 0ULL || index_count == 0u || instance_count == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const uint32_t init =
        CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
        CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
        CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(index_size) |
        CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);
    const uint32_t payload[7] = {
        init,
        instance_count,
        index_count,
        0u,
        static_cast<uint32_t>(index_va & 0xFFFFFFFFULL),
        static_cast<uint32_t>((index_va >> 32u) & 0xFFFFFFFFULL),
        max_indices,
    };
    return emit_pkt7(CP_DRAW_INDX_OFFSET, payload, 7u);
}

NmEmitStatus A830IbBuilder::emit_draw_indirect(enum pc_di_primtype prim, uint64_t indirect_va,
                                               uint32_t draw_count, uint32_t stride_bytes,
                                               uint32_t vs_params_dst_off) {
    if (indirect_va == 0ULL || (indirect_va & 0x3ULL) != 0ULL || draw_count == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    // Exact Elden turnip-r35b A8XX indirect draw splitting:
    // HW fetch size limit is ((1 << 20) - 1) * 4 bytes per CP_DRAW_INDIRECT_MULTI packet!
    constexpr uint32_t kMaxFetchBytes = ((1u << 20u) - 1u) * 4u;
    const uint32_t chunk_limit =
        (stride_bytes == 0u) ? UINT32_MAX : std::max<uint32_t>(kMaxFetchBytes / stride_bytes, 1u);

    const uint32_t init =
        CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
        CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
        CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY);

    uint32_t remaining = draw_count;
    uint64_t cur_va = indirect_va;
    while (remaining > 0u) {
        const uint32_t chunk = std::min<uint32_t>(remaining, chunk_limit);
        const uint32_t payload[6] = {
            init,
            A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_NORMAL) |
                A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(vs_params_dst_off),
            chunk,
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFULL),
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFULL),
            stride_bytes,
        };
        NmEmitStatus st = emit_pkt7(CP_DRAW_INDIRECT_MULTI, payload, 6u);
        if (st != NM_EMIT_OK) return st;
        remaining -= chunk;
        cur_va += static_cast<uint64_t>(chunk) * stride_bytes;
    }
    return NM_EMIT_OK;
}

NmEmitStatus serialize_a830_ibs_to_rd(const std::vector<std::vector<uint32_t>> &ibs,
                                      uint64_t base_ib_va,
                                      std::vector<uint8_t> &rd_out) {
    if (base_ib_va == 0ULL || (base_ib_va & 0xFFFULL) != 0ULL) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    rd_out.clear();

    // RD_CHIP_ID = 14 (uint64_t 0x44050000 = Adreno 830!)
    const uint64_t chip_id = NM_ADRENO830_CHIP_ID;
    append_rd_section(rd_out, 14u, &chip_id, sizeof(chip_id));

    // RD_CMD = 2 (ASCII tag)
    const char tag[] = "NativeMetal-pm4-a830";
    append_rd_section(rd_out, 2u, tag, static_cast<uint32_t>(sizeof(tag)));

    uint64_t cur_va = base_ib_va;
    std::vector<std::pair<uint64_t, uint32_t>> cs_entries;
    for (const auto &ib : ibs) {
        if (ib.empty()) continue;
        const uint32_t byte_len = static_cast<uint32_t>(ib.size() * 4u);
        const uint32_t aligned_len = (byte_len + 4095u) & ~4095u;

        // RD_GPUADDR = 3 (lo, size, hi)
        const uint32_t gpuaddr[3] = {
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFULL),
            aligned_len,
            static_cast<uint32_t>((cur_va >> 32u) & 0xFFFFFFFFULL),
        };
        append_rd_section(rd_out, 3u, gpuaddr, sizeof(gpuaddr));

        // RD_BUFFER_CONTENTS = 12
        std::vector<uint8_t> bo(aligned_len, 0u);
        std::memcpy(bo.data(), ib.data(), byte_len);
        append_rd_section(rd_out, 12u, bo.data(), aligned_len);

        cs_entries.emplace_back(cur_va, static_cast<uint32_t>(ib.size()));
        cur_va += aligned_len;
    }

    // RD_CMDSTREAM_ADDR = 6 (lo, sizedwords, hi)
    for (const auto &[va, dwords] : cs_entries) {
        const uint32_t cs_addr[3] = {
            static_cast<uint32_t>(va & 0xFFFFFFFFULL),
            dwords,
            static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFULL),
        };
        append_rd_section(rd_out, 6u, cs_addr, sizeof(cs_addr));
    }
    return NM_EMIT_OK;
}

NmEmitStatus write_a830_rd_file(const std::vector<std::vector<uint32_t>> &ibs,
                                uint64_t base_ib_va,
                                const char *out_path) {
    if (!out_path) return NM_EMIT_ERR_INVALID_ARGUMENT;
    std::vector<uint8_t> rd;
    NmEmitStatus st = serialize_a830_ibs_to_rd(ibs, base_ib_va, rd);
    if (st != NM_EMIT_OK) return st;
    std::FILE *fp = std::fopen(out_path, "wb");
    if (!fp) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const size_t written = std::fwrite(rd.data(), 1u, rd.size(), fp);
    std::fclose(fp);
    return (written == rd.size()) ? NM_EMIT_OK : NM_EMIT_ERR_OUT_OF_CAPACITY;
}

} // namespace nm::pm4_a830
