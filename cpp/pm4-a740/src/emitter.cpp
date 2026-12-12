// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/ubwc_a740.h"

#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unistd.h>
#include <vector>

namespace {
thread_local char g_pm4_err_detail[256] = "";
thread_local uint32_t g_pm4_last_ci = 0u;
thread_local uint32_t g_pm4_last_op = 0u;
thread_local const char *g_pm4_last_tag = "none";
thread_local NmRenderPassBeginPayload g_pm4_last_rp{};
thread_local bool g_pm4_has_rp = false;
} // namespace

namespace nm::pm4 {
namespace {

// Order-preserving set of BO tokens (matched on id and generation) used to size whole passes
// against the IB limits; TokenIndex keeps inserts O(1) for passes with thousands of BOs.
struct PassTokenList {
    std::vector<NmResourceToken> items;
    TokenIndex index;

    void add(const NmResourceToken &tok) {
        if (index.find(items.data(), size(), tok) != UINT32_MAX) return;
        items.push_back(tok);
        index.note_appended(items.data(), size());
    }
    [[nodiscard]] uint32_t size() const { return static_cast<uint32_t>(items.size()); }
};

// Whether GMEM tile (tx, ty) overlaps a scissor clip rectangle (NmA740GmemClipRect).
bool gmem_tile_hits_clip(const NmA740GmemTilePlan &plan, const NmA740GmemClipRect &clip,
                         uint32_t tx, uint32_t ty) {
    const uint64_t tile_x0 = static_cast<uint64_t>(tx) * plan.bin_w;
    const uint64_t tile_y0 = static_cast<uint64_t>(ty) * plan.bin_h;
    return tile_x0 < clip.x1 && tile_x0 + plan.bin_w > clip.x0 &&
           tile_y0 < clip.y1 && tile_y0 + plan.bin_h > clip.y0;
}

std::atomic<uint64_t> g_fb_guard_gmem_kept{0};
std::atomic<uint64_t> g_fb_guard_sysmem_demoted{0};
std::atomic<uint64_t> g_fb_guard_max_tiles{0};
std::atomic<uint64_t> g_fb_guard_max_draws{0};
std::atomic<uint64_t> g_fb_guard_max_barriers{0};
std::atomic<uint64_t> g_pm4_gmem_emitted{0};
std::atomic<uint64_t> g_pm4_sysmem_emitted{0};
std::atomic<uint64_t> g_pm4_a740_high_tile_demoted{0};
std::atomic<uint64_t> g_pm4_msaa_gmem_emitted{0};

void atomic_update_max(std::atomic<uint64_t> &slot, uint64_t val) {
    uint64_t cur = slot.load(std::memory_order_relaxed);
    while (val > cur && !slot.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

bool pre_vsc_fb_guard_disabled() {
    static const bool disabled = []() {
        const char *env = std::getenv("NM_DISABLE_PRE_VSC_FB_GUARD");
        return env && env[0] == '1';
    }();
    return disabled;
}

bool hw_vsc_disabled(uint32_t chip_id) {
    // Explicit override: NATIVE_METAL_DISABLE_HW_VSC=0 enables HW-VSC on any chip;
    // any other non-empty value disables it. Default: enabled on Adreno 750 (validated on OPD2404),
    // disabled on Adreno 740 (not yet hardware-validated on SM8550).
    static const int override_state = []() {
        const char *env = std::getenv("NATIVE_METAL_DISABLE_HW_VSC");
        if (!env || env[0] == '\0') return -1;
        return (env[0] == '0') ? 0 : 1;
    }();
    if (override_state >= 0) return override_state != 0;
    return chip_id != NM_ADRENO750_CHIP_ID;
}

std::atomic<int> g_a740_gmem_clear_ubwc_override{-1};
std::atomic<int> g_a740_3d_sysmem_1x_override{-1};
std::atomic<int> g_a740_prefer_sysmem_1x_override{-1};

bool a740_gmem_clear_ubwc_enabled() {
    const int ov = g_a740_gmem_clear_ubwc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char *env = std::getenv("NATIVE_METAL_ENABLE_A740_GMEM_CLEAR_UBWC");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

bool a740_3d_sysmem_1x_enabled() {
    const int ov = g_a740_3d_sysmem_1x_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool disabled = []() {
        const char *env = std::getenv("NATIVE_METAL_DISABLE_A740_3D_SYSMEM_1X");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    return !disabled;
}

// A740 1x SYSMEM default (adopted from RXieT 2dcc8497 / breezeczz fca69623, hardware-verified on
// sheng CP2077 1024x768 at 19.44 Avg FPS / P50 49.17 ms). Enabled by default for production
// runtime clients (which supply an LRZ tracker), with NATIVE_METAL_PREFER_SYSMEM_1X=0 kill-switch.
// Synthetic unit tests with cfg/lrz_tracker == nullptr keep GMEM unless explicitly opted in (=1).
bool a740_prefer_sysmem_1x_active(bool has_runtime_lrz) {
    const int ov = g_a740_prefer_sysmem_1x_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int sEnvState = []() -> int {
        const char *env = std::getenv("NATIVE_METAL_PREFER_SYSMEM_1X");
        if (!env || env[0] == '\0') return -1;
        if (env[0] == '0' && env[1] == '\0') return 0;
        return 1;
    }();
    if (sEnvState >= 0) return sEnvState != 0;
    return has_runtime_lrz;
}

// D32F (`f252`) views over D32F_S8 (`f260`) share the identical TILE6_3 DEPTH6_32 depth plane
// at `ds.va` and identical GRAS_LRZ_* hardware state (stencil lives in a separate plane).
// Opt out via NATIVE_METAL_DISABLE_LRZ_FMT_ALIAS=1.
bool lrz_depth_formats_compatible(uint32_t fmt_a, uint32_t fmt_b) {
    if (fmt_a == fmt_b) return true;
    static const bool sDisableAlias = []() {
        const char *env = std::getenv("NATIVE_METAL_DISABLE_LRZ_FMT_ALIAS");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    if (sDisableAlias) return false;
    const bool a_d32 = (fmt_a == NM_FMT_DEPTH32_FLOAT || fmt_a == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    const bool b_d32 = (fmt_b == NM_FMT_DEPTH32_FLOAT || fmt_b == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    return a_d32 && b_d32;
}

bool vsc_gmem_tiled_1x_enabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("NATIVE_METAL_VSC_GMEM_TILED_1X");
        if (!env || env[0] == '\0') return true;
        return env[0] != '0';
    }();
    return enabled;
}

uint32_t vsc_max_draws_limit() {
    static const uint32_t lim = []() -> uint32_t {
        const char *env = std::getenv("NATIVE_METAL_VSC_MAX_DRAWS");
        if (!env || env[0] == '\0') return 1024u;
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v < 64ul) return 64u;
        if (v > 2048ul) return 2048u;
        return static_cast<uint32_t>(v);
    }();
    return lim;
}

bool a740_vsc_promote_enabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("NATIVE_METAL_A740_VSC_PROMOTE");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

uint32_t a740_vsc_promote_min_draws() {
    static const uint32_t md = []() -> uint32_t {
        const char *env = std::getenv("NATIVE_METAL_A740_VSC_PROMOTE_MIN_DRAWS");
        if (!env || env[0] == '\0') return 12u;
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v < 1ul) return 1u;
        if (v > 256ul) return 256u;
        return static_cast<uint32_t>(v);
    }();
    return md;
}

bool a740_demote_linear_mrt_ls_enabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("NATIVE_METAL_A740_DEMOTE_LINEAR_MRT_LS");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

bool log_vsc_enabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("NATIVE_METAL_LOG_VSC");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

std::atomic<uint64_t> g_hw_vsc_passes{0};
std::atomic<uint64_t> g_hw_vsc_tiles{0};
std::atomic<uint64_t> g_hw_vsc_promoted_3d{0};
std::atomic<uint64_t> g_hw_vsc_non_vsc_gmem{0};
std::atomic<uint64_t> g_vsc_diag_total_gmem{0};
std::atomic<uint64_t> g_vsc_diag_no_bo{0};
std::atomic<uint64_t> g_vsc_diag_no_ib2{0};
std::atomic<uint64_t> g_vsc_diag_tile1{0};
std::atomic<uint64_t> g_vsc_diag_few_draws{0};
std::atomic<uint64_t> g_vsc_diag_fb_fetch{0};

struct PassProfileState {
    bool armed = false;
    uint64_t ts_bo_va = 0ULL;
    uint32_t max_slots = 0u;
    uint32_t next_slot = 0u;
    uint32_t batch_start_slot = UINT32_MAX;
    uint32_t batch_end_slot = UINT32_MAX;
    uint32_t cur_barriers = 0u;
    int32_t open_sysmem_idx = -1;
    std::vector<NmPm4PassProfileEntry> entries;
};

thread_local PassProfileState t_prof;

NmEmitStatus emit_prof_ts(IbWriter &writer, uint32_t &slot_out) {
    slot_out = UINT32_MAX;
    if (!t_prof.armed || t_prof.ts_bo_va == 0ULL || t_prof.next_slot >= t_prof.max_slots) {
        return NM_EMIT_OK;
    }
    const uint32_t slot = t_prof.next_slot++;
    const uint64_t dst_va = t_prof.ts_bo_va + static_cast<uint64_t>(slot) * 8ULL;
    NmEmitStatus st = writer.ensure_budget(6u, 0u, 0u, 0u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    const auto r2m0 = CP_REG_TO_MEM_0(
        .reg = REG_A6XX_CP_ALWAYS_ON_COUNTER,
        .cnt = 2,
        ._64b = true,
    );
    const uint32_t pkt[3] = {
        static_cast<uint32_t>(r2m0.value),
        static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
        static_cast<uint32_t>((dst_va >> 32) & 0xFFFFFFFFu),
    };
    st = writer.emit_pkt7(CP_REG_TO_MEM, pkt, 3);
    if (st != NM_EMIT_OK) return st;
    slot_out = slot;
    return NM_EMIT_OK;
}

uint16_t pack_rp_prof_flags(const NmRenderPassBeginPayload &rp, bool vsc, bool lrz) {
    uint16_t f = 0u;
    if (vsc) f |= (1u << 0);
    if (lrz) f |= (1u << 1);
    if (rp.has_depth_stencil) {
        f |= (1u << 2);
        if (rp.depth_stencil.layout == NM_LAYOUT_UBWC_4) f |= (1u << 5);
        if (rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD) f |= (1u << 6);
        if (rp.depth_stencil.store_action == NM_STORE_ACTION_STORE) f |= (1u << 7);
    }
    if (rp.color_count > 0u) {
        const auto &c0 = rp.colors[0];
        if (c0.layout == NM_LAYOUT_UBWC_4) f |= (1u << 3);
        else if (c0.layout == NM_LAYOUT_TILED_6_3) f |= (1u << 4);
        if (c0.load_action == NM_LOAD_ACTION_LOAD) f |= (1u << 8);
        if (c0.store_action == NM_STORE_ACTION_STORE) f |= (1u << 9);
    }
    return f;
}
std::atomic<uint64_t> g_pm4_empty_pass_elided{0};
std::atomic<uint64_t> g_vsc_diag_pipes{0};
std::atomic<uint64_t> g_vsc_diag_unsafe_mt{0};
std::atomic<uint64_t> g_vsc_diag_over_budget{0};

// OPT-NM1 (Mesa Turnip tu_cmd_buffer.cc:2919-2965): Build 1..8 non-bindless SB6_FS_TEX
// descriptors for [[color(0..7)]] framebuffer fetch, either patched for on-chip GMEM
// (TILE6_2 @ NM_ADRENO740_GMEM_BASE + gmem_offset, WZYX, pitch = bin_w * cpp, ubwc = 0)
// or direct SYSMEM backing.
bool pack_fb_fetch_descriptors(const NmRenderPassBeginPayload &rp,
                               const NmA740GmemTilePlan *gmem_plan,
                               uint32_t fb_fetch_mask,
                               std::vector<uint32_t> &out_words,
                               uint32_t &out_num_tex) {
    out_words.clear();
    out_num_tex = 0u;
    if (fb_fetch_mask == 0u || rp.color_count == 0u) {
        return false;
    }
    uint32_t num_tex = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((fb_fetch_mask & (1u << i)) != 0u) {
            if (i < rp.color_count && rp.colors[i].pixel_format != NM_FMT_NONE) {
                num_tex = i + 1u;
            }
        }
    }
    if (num_tex == 0u || num_tex > 8u) {
        g_pm4_last_tag = "fb_no_bound_rt";
        return false;
    }
    if (rp.reserved > 1u) {
        // Layered framebuffer fetch requires gl_Layer + 2D-array descriptors (not yet wired).
        g_pm4_last_tag = "fb_layered";
        return false;
    }
    const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
    if (gmem_plan && samples > 1u) {
        g_pm4_last_tag = "fb_gmem_msaa";
        return false;
    }
    out_words.assign(num_tex * NM_A740_BINDLESS_DESC_DWORDS, 0u);
    for (uint32_t i = 0u; i < num_tex; ++i) {
        if ((fb_fetch_mask & (1u << i)) == 0u) {
            continue;
        }
        if (i >= rp.color_count || rp.colors[i].pixel_format == NM_FMT_NONE) {
            continue; // Unbound sparse color(i): leave descriptor zeroed (reads 0,0,0,0)
        }
        const auto &att = rp.colors[i];
        NmA740TextureDescParams tp{};
        if (gmem_plan) {
            const uint32_t cpp = gmem_plan->color_cpp[i];
            const uint32_t gmem_pitch = gmem_plan->bin_w * cpp;
            if (cpp == 0u || gmem_pitch == 0u || (gmem_pitch & 0x3Fu) != 0u) {
                g_pm4_last_tag = "fb_gmem_pitch";
                return false;
            }
            tp.gpu_va = NM_ADRENO740_GMEM_BASE + static_cast<uint64_t>(gmem_plan->color_gmem_offset[i]);
            tp.width = rp.render_width;
            tp.height = rp.render_height;
            tp.depth_or_layers = 1u;
            tp.stride_bytes = gmem_pitch;
            tp.array_pitch_bytes = 0u;
            tp.mip_levels = 1u;
            tp.sample_count = 1u;
            tp.pixel_format = att.pixel_format;
            tp.layout = NM_LAYOUT_LINEAR;
            tp.tex_type = NM_A740_TEX_2D;
        } else {
            tp.gpu_va = att.va;
            tp.width = att.width ? att.width : rp.render_width;
            tp.height = att.height ? att.height : rp.render_height;
            tp.depth_or_layers = 1u;
            tp.stride_bytes = att.stride_bytes;
            tp.array_pitch_bytes = 0u; // single-layer FB-fetch: let descriptor packer derive exact UBWC/TILED/LINEAR pitch
            tp.mip_levels = 1u;
            tp.sample_count = samples;
            tp.pixel_format = att.pixel_format;
            tp.layout = att.layout;
            tp.tex_type = (samples > 1u) ? NM_A740_TEX_2D_MS : NM_A740_TEX_2D;
        }
        uint32_t *dst = out_words.data() + i * NM_A740_BINDLESS_DESC_DWORDS;
        const NmEmitStatus pst = nm_a740_pack_texture_descriptor(&tp, dst);
        if (pst != NM_EMIT_OK) {
            g_pm4_last_tag = (i == 0u) ? "fb_pack_c0" : "fb_pack_c1";
            return false;
        }
        if (gmem_plan) {
            // Patch word 0 for GMEM (TILE6_2 + WZYX; UBWC already 0 via NM_LAYOUT_LINEAR) and
            // clear DW3 array_pitch for 1-layer GMEM (matching Mesa tu_cmd_buffer.cc:2953).
            dst[0] = (dst[0] & ~(A6XX_TEX_MEMOBJ_0_TILE_MODE__MASK | A6XX_TEX_MEMOBJ_0_SWAP__MASK)) |
                     A6XX_TEX_MEMOBJ_0_TILE_MODE(TILE6_2) |
                     A6XX_TEX_MEMOBJ_0_SWAP(WZYX);
            if (att.pixel_format == NM_FMT_A1BGR5_UNORM) {
                dst[0] = (dst[0] & ~A6XX_TEX_MEMOBJ_0_FMT__MASK) | A6XX_TEX_MEMOBJ_0_FMT(FMT6_5_5_5_1_UNORM);
            }
            dst[3] = 0u;
        }
    }
    out_num_tex = num_tex;
    return true;
}

enum a6xx_format map_pixel_format(uint16_t fmt, enum a3xx_color_swap &swap_out,
                                  enum a6xx_2d_ifmt &ifmt_out, bool &srgb_out) {
    swap_out = WZYX;
    ifmt_out = R2D_UNORM8;
    srgb_out = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:
            return FMT6_A8_UNORM;
        case NM_FMT_R8_UNORM:
            return FMT6_8_UNORM;
        case NM_FMT_R8_UNORM_SRGB:
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_UNORM;
        case NM_FMT_R8_SNORM:
            // Mesa tu_clear_blit.cc:196-197 (#240.4): SNORM8 uses R2D_UNORM8 (never R2D_SNORM8).
            return FMT6_8_SNORM;
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:
            ifmt_out = R2D_INT8;
            return FMT6_8_UINT;
        case NM_FMT_R8_SINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_SINT;
        case NM_FMT_R16_UNORM:
        case NM_FMT_DEPTH16_UNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_UNORM;
        case NM_FMT_R16_SNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_SNORM;
        case NM_FMT_R16_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_UINT;
        case NM_FMT_R16_SINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_SINT;
        case NM_FMT_R16_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_16_FLOAT;
        case NM_FMT_RG8_UNORM:
            return FMT6_8_8_UNORM;
        case NM_FMT_RG8_UNORM_SRGB:
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_8_UNORM;
        case NM_FMT_RG8_SNORM:
            return FMT6_8_8_SNORM;
        case NM_FMT_RG8_UINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_UINT;
        case NM_FMT_RG8_SINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_SINT;
        case NM_FMT_B5G6R5_UNORM:
            swap_out = WXYZ;
            return FMT6_5_6_5_UNORM;
        case NM_FMT_A1BGR5_UNORM:
            swap_out = XYZW;
            return FMT6_5_5_5_1_UNORM;
        case NM_FMT_ABGR4_UNORM:
            swap_out = XYZW;
            return FMT6_4_4_4_4_UNORM;
        case NM_FMT_BGR5A1_UNORM:
            swap_out = WXYZ;
            return FMT6_5_5_5_1_UNORM;
        case NM_FMT_R32_UINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_UINT;
        case NM_FMT_R32_SINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_SINT;
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_32_FLOAT;
        case NM_FMT_RG16_UNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_UNORM;
        case NM_FMT_RG16_SNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_SNORM;
        case NM_FMT_RG16_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_UINT;
        case NM_FMT_RG16_SINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_SINT;
        case NM_FMT_RG16_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_16_16_FLOAT;
        case NM_FMT_RGBA8_UNORM:
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_UNORM_SRGB:
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_SNORM:
            return FMT6_8_8_8_8_SNORM;
        case NM_FMT_RGBA8_UINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_8_8_UINT;
        case NM_FMT_RGBA8_SINT:
            ifmt_out = R2D_INT8;
            return FMT6_8_8_8_8_SINT;
        case NM_FMT_BGRA8_UNORM:
            swap_out = WXYZ;
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM_SRGB:
            swap_out = WXYZ;
            ifmt_out = R2D_UNORM8_SRGB;
            srgb_out = true;
            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGB10A2_UNORM:
            ifmt_out = R2D_FLOAT16;
            return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RGB10A2_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_10_10_10_2_UINT;
        case NM_FMT_BGR10A2_UNORM:
            swap_out = WXYZ;
            ifmt_out = R2D_FLOAT16;
            return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RG11B10_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_11_11_10_FLOAT;
        case NM_FMT_RGB9E5_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_9_9_9_E5_FLOAT;
        case NM_FMT_RG32_UINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_UINT;
        case NM_FMT_RG32_SINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_SINT;
        case NM_FMT_RG32_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_32_32_FLOAT;
        case NM_FMT_RGBA16_UNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_16_16_UNORM;
        case NM_FMT_RGBA16_SNORM:
            ifmt_out = R2D_FLOAT32;
            return FMT6_16_16_16_16_SNORM;
        case NM_FMT_RGBA16_UINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_16_16_UINT;
        case NM_FMT_RGBA16_SINT:
            ifmt_out = R2D_INT16;
            return FMT6_16_16_16_16_SINT;
        case NM_FMT_RGBA16_FLOAT:
            ifmt_out = R2D_FLOAT16;
            return FMT6_16_16_16_16_FLOAT;
        case NM_FMT_RGBA32_UINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_32_32_UINT;
        case NM_FMT_RGBA32_SINT:
            ifmt_out = R2D_INT32;
            return FMT6_32_32_32_32_SINT;
        case NM_FMT_RGBA32_FLOAT:
            ifmt_out = R2D_FLOAT32;
            return FMT6_32_32_32_32_FLOAT;
        default:
            return FMT6_NONE;
    }
}

uint16_t bc_raw_copy_alias_format(uint16_t fmt, uint32_t &bw_out, uint32_t &bh_out) {
    bw_out = 1u;
    bh_out = 1u;
    switch (fmt) {
        case NM_FMT_BC1_RGBA:
        case NM_FMT_BC1_RGBA_SRGB:
        case NM_FMT_BC4_R_UNORM:
        case NM_FMT_BC4_R_SNORM:
        case NM_FMT_EAC_R11_UNORM:
        case NM_FMT_EAC_R11_SNORM:
        case NM_FMT_ETC2_RGB8:
        case NM_FMT_ETC2_RGB8_SRGB:
        case NM_FMT_ETC2_RGB8A1:
        case NM_FMT_ETC2_RGB8A1_SRGB:
            bw_out = 4u; bh_out = 4u;
            return NM_FMT_RG32_UINT; // 8 bytes per 4x4 block
        case NM_FMT_BC2_RGBA:
        case NM_FMT_BC2_RGBA_SRGB:
        case NM_FMT_BC3_RGBA:
        case NM_FMT_BC3_RGBA_SRGB:
        case NM_FMT_BC5_RG_UNORM:
        case NM_FMT_BC5_RG_SNORM:
        case NM_FMT_BC6H_RGB_FLOAT:
        case NM_FMT_BC6H_RGB_UFLOAT:
        case NM_FMT_BC7_RGBA_UNORM:
        case NM_FMT_BC7_RGBA_UNORM_SRGB:
        case NM_FMT_EAC_RG11_UNORM:
        case NM_FMT_EAC_RG11_SNORM:
        case NM_FMT_EAC_RGBA8:
        case NM_FMT_EAC_RGBA8_SRGB:
        case NM_FMT_ASTC_4X4_SRGB:
        case NM_FMT_ASTC_4X4_LDR:
        case NM_FMT_ASTC_4X4_HDR:
            bw_out = 4u; bh_out = 4u;
            return NM_FMT_RGBA32_UINT; // 16 bytes per 4x4 block
        case NM_FMT_ASTC_5X4_SRGB:
        case NM_FMT_ASTC_5X4_LDR:
        case NM_FMT_ASTC_5X4_HDR:
            bw_out = 5u; bh_out = 4u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_5X5_SRGB:
        case NM_FMT_ASTC_5X5_LDR:
        case NM_FMT_ASTC_5X5_HDR:
            bw_out = 5u; bh_out = 5u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_6X5_SRGB:
        case NM_FMT_ASTC_6X5_LDR:
        case NM_FMT_ASTC_6X5_HDR:
            bw_out = 6u; bh_out = 5u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_6X6_SRGB:
        case NM_FMT_ASTC_6X6_LDR:
        case NM_FMT_ASTC_6X6_HDR:
            bw_out = 6u; bh_out = 6u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_8X5_SRGB:
        case NM_FMT_ASTC_8X5_LDR:
        case NM_FMT_ASTC_8X5_HDR:
            bw_out = 8u; bh_out = 5u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_8X6_SRGB:
        case NM_FMT_ASTC_8X6_LDR:
        case NM_FMT_ASTC_8X6_HDR:
            bw_out = 8u; bh_out = 6u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_8X8_SRGB:
        case NM_FMT_ASTC_8X8_LDR:
        case NM_FMT_ASTC_8X8_HDR:
            bw_out = 8u; bh_out = 8u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_10X5_SRGB:
        case NM_FMT_ASTC_10X5_LDR:
        case NM_FMT_ASTC_10X5_HDR:
            bw_out = 10u; bh_out = 5u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_10X6_SRGB:
        case NM_FMT_ASTC_10X6_LDR:
        case NM_FMT_ASTC_10X6_HDR:
            bw_out = 10u; bh_out = 6u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_10X8_SRGB:
        case NM_FMT_ASTC_10X8_LDR:
        case NM_FMT_ASTC_10X8_HDR:
            bw_out = 10u; bh_out = 8u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_10X10_SRGB:
        case NM_FMT_ASTC_10X10_LDR:
        case NM_FMT_ASTC_10X10_HDR:
            bw_out = 10u; bh_out = 10u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_12X10_SRGB:
        case NM_FMT_ASTC_12X10_LDR:
        case NM_FMT_ASTC_12X10_HDR:
            bw_out = 12u; bh_out = 10u; return NM_FMT_RGBA32_UINT;
        case NM_FMT_ASTC_12X12_SRGB:
        case NM_FMT_ASTC_12X12_LDR:
        case NM_FMT_ASTC_12X12_HDR:
            bw_out = 12u; bh_out = 12u; return NM_FMT_RGBA32_UINT;
        default:
            return NM_FMT_NONE;
    }
}

// Format for a byte-exact blit copy. 4:2:2 textures (MTLPixelFormatGBGR422 / BGRG422) have no A2D render format
// and are always linear, like Turnip's 4:2:2 images (tu_image.cc tiling_possible), so their 2 bytes per pixel are
// copied as R8G8; every other format copies with its own format.
enum a6xx_format map_copy_pixel_format(uint16_t fmt, enum a3xx_color_swap &swap_out,
                                       enum a6xx_2d_ifmt &ifmt_out, bool &srgb_out) {
    if (fmt == NM_FMT_GBGR422 || fmt == NM_FMT_BGRG422) {
        swap_out = WZYX;
        ifmt_out = R2D_UNORM8;
        srgb_out = false;
        return FMT6_8_8_UNORM;
    }
    return map_pixel_format(fmt, swap_out, ifmt_out, srgb_out);
}

uint32_t pixel_format_bpp(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:          return 1u;
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_SNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_GBGR422:
        case NM_FMT_BGRG422:
        case NM_FMT_B5G6R5_UNORM:
        case NM_FMT_A1BGR5_UNORM:
        case NM_FMT_ABGR4_UNORM:
        case NM_FMT_BGR5A1_UNORM:
        case NM_FMT_DEPTH16_UNORM:     return 2u;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_SNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_RGBA8_SNORM:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_RGB9E5_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:     return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:      return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:      return 16u;
        default:                       return 0u;
    }
}

enum a6xx_sp_a2d_output_ifmt_type map_a2d_output_ifmt_type(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:
        case NM_FMT_R16_UINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_R32_UINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA32_UINT:
            return OUTPUT_IFMT_2D_UINT;
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_SINT:
            return OUTPUT_IFMT_2D_SINT;
        default:
            return OUTPUT_IFMT_2D_FLOAT;
    }
}

// Mesa 85fda3b36405 tu_clear_blit.cc:798 (#240.4): half_precision is strictly fp16 / rg11b10f
// (false for RGB10A2_UNORM).
bool map_a2d_is_half_precision(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT ||
           fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

// Mesa 85fda3b36405 tu_clear_blit.cc:2289-2294 (#240.4): raw A2D copies must reinterpret SNORM8
// as UNORM8 so hardware does not clamp 0x80 (-128) -> 0x81 (-127).
enum a6xx_format map_a2d_raw_copy_fmt(enum a6xx_format hw_fmt) {
    switch (hw_fmt) {
        case FMT6_8_SNORM:         return FMT6_8_UNORM;
        case FMT6_8_8_SNORM:       return FMT6_8_8_UNORM;
        case FMT6_8_8_8_8_SNORM:   return FMT6_8_8_8_8_UNORM;
        default:                   return hw_fmt;
    }
}

enum a6xx_format map_a2d_src_fmt(uint16_t nm_fmt, enum a6xx_tile_mode tile, enum a6xx_format hw_fmt,
                                 enum a3xx_color_swap &swap) {
    if (nm_fmt == NM_FMT_A1BGR5_UNORM && tile == TILE6_LINEAR && hw_fmt == FMT6_5_5_5_1_UNORM) {
        swap = WXYZ;
        return FMT6_1_5_5_5_UNORM;
    }
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : hw_fmt;
}

enum a6xx_format map_a2d_sp_fmt(enum a6xx_format hw_fmt) {
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : hw_fmt;
}

enum a6xx_tile_mode map_tile_mode(uint16_t layout, bool &ubwc_flags_out) {
    ubwc_flags_out = (layout == NM_LAYOUT_UBWC_4);
    if (layout == NM_LAYOUT_UBWC_4 || layout == NM_LAYOUT_TILED_6_3) {
        return TILE6_3;
    }
    return TILE6_LINEAR;
}

struct B2tA2dPlan {
    bool use_a2d = false;
    bool unaligned_src = false;
    bool widened = false;
    uint32_t eff_origin_x = 0u;
    uint32_t eff_copy_w = 0u;
    uint32_t start_offset_texels = 0u;
    uint64_t src_va_aligned = 0ULL;
    enum a6xx_format copy_hw_fmt = FMT6_NONE;
    enum a6xx_2d_ifmt raw_ifmt = R2D_UNORM8;
    enum a6xx_format sp_fmt = FMT6_NONE;
    enum a6xx_sp_a2d_output_ifmt_type sp_ifmt_type = OUTPUT_IFMT_2D_FLOAT;
    bool sp_half_precision = false;
    enum a3xx_color_swap fmt_swap = WZYX;
};

// Decide whether a validated (post-BC-alias) Buffer <-> Texture copy uses A2D hardware
// (including Mesa Turnip A7XX r2d_src_buffer_unaligned via A6XX_TEX_IMG_BUFFER +
// start_offset_texels and LINEAR 16B/4B texel widening) or falls back to CP_MEMCPY/M2M.
bool plan_b2t_t2b_a2d(bool b2t,
                      const NmBufferTextureCopyPayload &cp,
                      enum a6xx_format hw_fmt,
                      enum a3xx_color_swap fmt_swap,
                      enum a6xx_2d_ifmt fmt_ifmt,
                      uint32_t bpp,
                      bool disable_unaligned_a2d,
                      uint64_t unaligned_min_bytes,
                      B2tA2dPlan &out) {
    out = B2tA2dPlan{};
    const uint64_t row_bytes = static_cast<uint64_t>(cp.copy_width) * static_cast<uint64_t>(bpp);
    const uint64_t total_bytes = row_bytes * static_cast<uint64_t>(cp.copy_height);
    const bool a2d_aligned =
        ((cp.buf_va & 0x3FULL) == 0ULL) &&
        ((cp.tex_va & 0x3FULL) == 0ULL) &&
        ((cp.buf_bytes_per_row & 0x3Fu) == 0u) &&
        ((cp.tex_bytes_per_row & 0x3Fu) == 0u);

    const enum a6xx_2d_ifmt default_raw_ifmt = (fmt_ifmt == R2D_UNORM8_SRGB) ? R2D_UNORM8 : fmt_ifmt;
    const enum a6xx_format default_copy_fmt = map_a2d_raw_copy_fmt(hw_fmt);

    if (!b2t) {
        if (!a2d_aligned) return false;
        out.use_a2d = true;
        out.eff_origin_x = cp.origin_x;
        out.eff_copy_w = cp.copy_width;
        out.src_va_aligned = cp.buf_va;
        out.copy_hw_fmt = default_copy_fmt;
        out.raw_ifmt = default_raw_ifmt;
        out.sp_fmt = map_a2d_sp_fmt(default_copy_fmt);
        out.sp_ifmt_type = map_a2d_output_ifmt_type(cp.pixel_format);
        out.sp_half_precision = map_a2d_is_half_precision(cp.pixel_format);
        out.fmt_swap = fmt_swap;
        return true;
    }

    const bool tex_ok =
        ((cp.tex_va & 0x3FULL) == 0ULL) &&
        ((cp.tex_bytes_per_row & 0x3Fu) == 0u);
    const uint64_t x_off_bytes = static_cast<uint64_t>(cp.origin_x) * static_cast<uint64_t>(bpp);

    // 1. LINEAR 16B widening (FMT6_32_32_32_32_UINT): turns e.g. 1920x1088 R8Unorm video uploads
    //    into 120x1088 16B/px hardware A2D blits (~35 GB/s instead of ~0.73 GB/s CP_MEMCPY).
    if (!disable_unaligned_a2d && tex_ok && cp.tex_layout == NM_LAYOUT_LINEAR &&
        total_bytes >= unaligned_min_bytes && (bpp <= 2u || !a2d_aligned) &&
        (cp.buf_va & 15ULL) == 0ULL && (x_off_bytes & 15ULL) == 0ULL &&
        (row_bytes & 15ULL) == 0ULL && (cp.buf_bytes_per_row & 15u) == 0u &&
        cp.buf_bytes_per_row <= 0x1FFFFFu &&
        (row_bytes / 16ULL) >= 1ULL && (row_bytes / 16ULL) <= 0x7FFFu &&
        cp.copy_height <= 0x7FFFu &&
        (x_off_bytes + row_bytes) <= cp.tex_bytes_per_row) {
        const uint32_t off_tex = static_cast<uint32_t>((cp.buf_va & 0x3FULL) / 16ULL);
        out.use_a2d = true;
        out.widened = true;
        out.eff_origin_x = static_cast<uint32_t>(x_off_bytes / 16ULL);
        out.eff_copy_w = static_cast<uint32_t>(row_bytes / 16ULL);
        out.src_va_aligned = cp.buf_va & ~0x3FULL;
        out.start_offset_texels = off_tex;
        out.unaligned_src = (off_tex != 0u) || ((cp.buf_bytes_per_row & 0x3Fu) != 0u);
        out.copy_hw_fmt = FMT6_32_32_32_32_UINT;
        out.raw_ifmt = R2D_INT32;
        out.sp_fmt = FMT6_32_32_32_32_UINT;
        out.sp_ifmt_type = OUTPUT_IFMT_2D_UINT;
        out.sp_half_precision = false;
        out.fmt_swap = WZYX;
        return true;
    }

    // 2. LINEAR 4B widening (FMT6_32_UINT): covers 4B-aligned R8/RG8/R16 and 4B-unaligned 8B/16B formats.
    if (!disable_unaligned_a2d && tex_ok && cp.tex_layout == NM_LAYOUT_LINEAR &&
        total_bytes >= unaligned_min_bytes && (bpp <= 2u || !a2d_aligned) &&
        (cp.buf_va & 3ULL) == 0ULL && (x_off_bytes & 3ULL) == 0ULL &&
        (row_bytes & 3ULL) == 0ULL && (cp.buf_bytes_per_row & 3u) == 0u &&
        cp.buf_bytes_per_row <= 0x1FFFFFu &&
        (row_bytes / 4ULL) >= 1ULL && (row_bytes / 4ULL) <= 0x7FFFu &&
        cp.copy_height <= 0x7FFFu &&
        (x_off_bytes + row_bytes) <= cp.tex_bytes_per_row) {
        const uint32_t off_tex = static_cast<uint32_t>((cp.buf_va & 0x3FULL) / 4ULL);
        out.use_a2d = true;
        out.widened = true;
        out.eff_origin_x = static_cast<uint32_t>(x_off_bytes / 4ULL);
        out.eff_copy_w = static_cast<uint32_t>(row_bytes / 4ULL);
        out.src_va_aligned = cp.buf_va & ~0x3FULL;
        out.start_offset_texels = off_tex;
        out.unaligned_src = (off_tex != 0u) || ((cp.buf_bytes_per_row & 0x3Fu) != 0u);
        out.copy_hw_fmt = FMT6_32_UINT;
        out.raw_ifmt = R2D_INT32;
        out.sp_fmt = FMT6_32_UINT;
        out.sp_ifmt_type = OUTPUT_IFMT_2D_UINT;
        out.sp_half_precision = false;
        out.fmt_swap = WZYX;
        return true;
    }

    // 3. Standard 64B-aligned A2D path (A6XX_TEX_2D).
    if (a2d_aligned) {
        out.use_a2d = true;
        out.eff_origin_x = cp.origin_x;
        out.eff_copy_w = cp.copy_width;
        out.src_va_aligned = cp.buf_va;
        out.copy_hw_fmt = default_copy_fmt;
        out.raw_ifmt = default_raw_ifmt;
        out.sp_fmt = map_a2d_sp_fmt(default_copy_fmt);
        out.sp_ifmt_type = map_a2d_output_ifmt_type(cp.pixel_format);
        out.sp_half_precision = map_a2d_is_half_precision(cp.pixel_format);
        out.fmt_swap = fmt_swap;
        return true;
    }

    // 4. Native-format Mesa Turnip A7XX r2d_src_buffer_unaligned (A6XX_TEX_IMG_BUFFER + start_offset_texels):
    //    covers unaligned TILED_6_3/UBWC_4 (all sizes), LINEAR >= min_bytes, and non-4B-aligned LINEAR.
    const bool cp_m2m_possible =
        (cp.tex_layout == NM_LAYOUT_LINEAR) &&
        (((cp.buf_va | cp.tex_va | x_off_bytes | row_bytes |
           static_cast<uint64_t>(cp.buf_bytes_per_row) |
           static_cast<uint64_t>(cp.tex_bytes_per_row)) & 3ULL) == 0ULL);
    if (!disable_unaligned_a2d && tex_ok &&
        ((cp.buf_va & 0x3FULL) % bpp) == 0ULL &&
        (cp.buf_bytes_per_row % bpp) == 0u &&
        cp.buf_bytes_per_row <= 0x1FFFFFu &&
        cp.copy_width <= 0x7FFFu && cp.copy_height <= 0x7FFFu &&
        (cp.tex_layout != NM_LAYOUT_LINEAR || total_bytes >= unaligned_min_bytes || !cp_m2m_possible)) {
        const uint32_t off_tex = static_cast<uint32_t>((cp.buf_va & 0x3FULL) / bpp);
        out.use_a2d = true;
        out.unaligned_src = true;
        out.eff_origin_x = cp.origin_x;
        out.eff_copy_w = cp.copy_width;
        out.src_va_aligned = cp.buf_va & ~0x3FULL;
        out.start_offset_texels = off_tex;
        out.copy_hw_fmt = default_copy_fmt;
        out.raw_ifmt = default_raw_ifmt;
        out.sp_fmt = map_a2d_sp_fmt(default_copy_fmt);
        out.sp_ifmt_type = map_a2d_output_ifmt_type(cp.pixel_format);
        out.sp_half_precision = map_a2d_is_half_precision(cp.pixel_format);
        out.fmt_swap = fmt_swap;
        return true;
    }

    return false;
}

uint32_t pack_set_marker(enum a6xx_marker mode) {
    // Mesa adreno_pm4.xml: CP_SET_MARKER dword 0 = A6XX_CP_SET_MARKER_0_MODE(mode)
    return A6XX_CP_SET_MARKER_0_MODE(mode);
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

static NmEmitStatus emit_command_batch_opts(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation, const IbLimits &limits,
                                            int verify_checksum, SegmentedBatch &out) {
    NmEmitStatus st = nm_command_batch_validate_opts(batch_bytes, batch_len, expected_as_generation,
                                                     verify_checksum);
    if (st != NM_EMIT_OK) {
        return st;
    }

    NmCommandBatchHeader hdr{};
    std::memcpy(&hdr, batch_bytes, sizeof(hdr));

    // Zero-copy aligned span view into validated `batch_bytes` (falls back to vector copy only if unaligned).
    auto make_aligned_view = []<typename T>(const uint8_t *base, uint32_t offset, uint32_t count,
                                            uint32_t bytes, std::vector<T> &storage) -> const T * {
        if (count == 0) return nullptr;
        const uint8_t *ptr = base + offset;
        if ((reinterpret_cast<uintptr_t>(ptr) % alignof(T)) == 0u) {
            return reinterpret_cast<const T *>(ptr);
        }
        storage.resize(count);
        std::memcpy(storage.data(), ptr, bytes);
        return storage.data();
    };
    std::vector<NmCommandRecord> commands_storage;
    std::vector<NmResourceDescriptor> resources_storage;
    std::vector<NmRelocEntry> relocs_storage;
    std::vector<NmFenceDependency> fences_storage;
    const NmCommandRecord *commands =
        make_aligned_view.template operator()<NmCommandRecord>(
            batch_bytes, hdr.commands_offset, hdr.command_count, hdr.commands_bytes, commands_storage);
    const NmResourceDescriptor *resources =
        make_aligned_view.template operator()<NmResourceDescriptor>(
            batch_bytes, hdr.resources_offset, hdr.resource_count, hdr.resources_bytes, resources_storage);
    const NmRelocEntry *relocs =
        make_aligned_view.template operator()<NmRelocEntry>(
            batch_bytes, hdr.relocs_offset, hdr.reloc_count, hdr.relocs_bytes, relocs_storage);
    const NmFenceDependency *fences =
        make_aligned_view.template operator()<NmFenceDependency>(
            batch_bytes, hdr.fences_offset, hdr.fence_count, hdr.fences_bytes, fences_storage);

    // Flat CSR index for relocs grouped by command_index (eliminates N per-command heap vectors).
    struct RelocSpan {
        const NmRelocEntry *ptr;
        uint32_t len;
        const NmRelocEntry *begin() const { return ptr; }
        const NmRelocEntry *end() const { return ptr + len; }
        size_t size() const { return len; }
        bool empty() const { return len == 0; }
    };
    // R16-0: Keep CSR reloc index built via thread-local scratch (zero heap allocs) even
    // under `skip_reloc_tables` so GMEM UAV write & pass-fusion overlap checks (`L2225`/`L2253`/`L2347`)
    // stay 100% exact while `IbWriter` still skips output `bo_refs`/`relocs` table construction.
    static thread_local std::vector<uint32_t> tls_reloc_offsets;
    static thread_local std::vector<NmRelocEntry> tls_reloc_sorted;
    static thread_local std::vector<uint32_t> tls_reloc_cursor;
    const NmRelocEntry *reloc_base = nullptr;
    const uint32_t *reloc_offsets_ptr = nullptr;
    if (hdr.reloc_count > 0 && hdr.command_count > 0) {
        const size_t offset_len = static_cast<size_t>(hdr.command_count) + 1u;
        if (tls_reloc_offsets.capacity() > 65536u && offset_len <= 16384u) {
            std::vector<uint32_t>().swap(tls_reloc_offsets);
        }
        tls_reloc_offsets.assign(offset_len, 0u);
        reloc_base = relocs;
        bool relocs_monotonic = true;
        for (uint32_t i = 0; i < hdr.reloc_count; ++i) {
            const uint32_t ci = relocs[i].command_index;
            tls_reloc_offsets[ci + 1u] += 1u;
            if (i > 0 && ci < relocs[i - 1u].command_index) {
                relocs_monotonic = false;
            }
        }
        for (uint32_t c = 0; c < hdr.command_count; ++c) {
            tls_reloc_offsets[c + 1u] += tls_reloc_offsets[c];
        }
        if (!relocs_monotonic) {
            if (tls_reloc_sorted.capacity() > 65536u && hdr.reloc_count <= 16384u) {
                std::vector<NmRelocEntry>().swap(tls_reloc_sorted);
            }
            tls_reloc_sorted.resize(hdr.reloc_count);
            tls_reloc_cursor.assign(tls_reloc_offsets.begin(), tls_reloc_offsets.begin() + hdr.command_count);
            for (uint32_t i = 0; i < hdr.reloc_count; ++i) {
                const uint32_t ci = relocs[i].command_index;
                tls_reloc_sorted[tls_reloc_cursor[ci]++] = relocs[i];
            }
            reloc_base = tls_reloc_sorted.data();
        }
        reloc_offsets_ptr = tls_reloc_offsets.data();
    }
    struct RelocsByCmd {
        const NmRelocEntry *base;
        const uint32_t *offsets;
        RelocSpan operator[](uint32_t idx) const {
            if (!offsets) return RelocSpan{nullptr, 0u};
            const uint32_t start = offsets[idx];
            const uint32_t end = offsets[idx + 1u];
            return RelocSpan{base ? (base + start) : nullptr, end - start};
        }
    } relocs_by_cmd{reloc_base, reloc_offsets_ptr};

    IbWriter writer(limits, std::move(out));
    writer.reserve_words(std::min<size_t>(
        std::max<size_t>(4096u, static_cast<size_t>(hdr.command_count) * 24u), 65536u));
    for (uint32_t fi = 0; fi < hdr.fence_count; ++fi) {
        writer.add_fence(fences[fi]);
    }

    // Adreno 7xx Compute->Compute L2 UCHE coherency lookahead (Mesa tu_cmd_buffer.cc:5863-6128):
    // When the only dirty GPU writes since the last clean are non-UBWC compute shader writes
    // (dirty_domains_ == NM_DIRTY_UCHE_WRITE) and the next GPU execution command in this batch is
    // a direct non-UBWC NM_CMD_DISPATCH_COMPUTE, all SP/TP reads & writes share L2 UCHE coherently
    // and only need WFI + CP_CCHE_INVALIDATE (preserving NM_DIRTY_UCHE_WRITE until the next CCU /
    // indirect / blit / cross-CB / end-of-CB boundary flushes to DRAM).
    static const bool sDisableCsUcheLookahead = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_CS_UCHE_LOOKAHEAD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableUbwcUcheCoherent = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_UBWC_UCHE_COHERENT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableScopedFenceSync = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_SCOPED_FENCE_SYNC");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sDisableScopedEventSignal = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_SCOPED_EVENT_SIGNAL");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static const bool sLogLrzMiss = []() {
        const char *e = getenv("NATIVE_METAL_LOG_LRZ_MISS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    static std::atomic<uint32_t> g_lrz_miss_log_cnt{0};
    const bool a740_ubwc_uche_ok =
        (limits.chip_id == NM_ADRENO740_CHIP_ID) && !sDisableUbwcUcheCoherent;
    auto cs_cmd_touches_ubwc = [&](uint32_t idx) -> bool {
        const auto rspan = relocs_by_cmd[idx];
        for (const auto &rel : rspan) {
            if ((rel.access_flags & 2u) != 0u &&
                rel.resource_index < hdr.resource_count &&
                resources[rel.resource_index].layout == NM_LAYOUT_UBWC_4) {
                return true;
            }
        }
        return false;
    };
    auto next_work_is_direct_compute = [&](uint32_t from_ci) -> bool {
        for (uint32_t j = from_ci + 1u; j < hdr.command_count; ++j) {
            const NmCommandRecord &nc = commands[j];
            switch (nc.opcode) {
                case NM_CMD_NOP:
                case NM_CMD_BIND_COMPUTE_PIPELINE:
                case NM_CMD_SET_COMPUTE_BINDLESS:
                    continue;
                case NM_CMD_SET_SHADER_UBO:
                case NM_CMD_SET_GRAPHICS_CONSTANTS:
                    if (static_cast<uint32_t>(nc.inline_args[0]) == 5u) {
                        continue;
                    }
                    return false;
                case NM_CMD_BARRIER: {
                    const uint32_t rh = static_cast<uint32_t>(nc.inline_args[2] & 0xFFFFFFFFu);
                    if ((rh & 16u) != 0u) return false;
                    if (!a740_ubwc_uche_ok && (rh & 2u) != 0u) return false;
                    continue;
                }
                case NM_CMD_SIGNAL_FENCE:
                case NM_CMD_WAIT_FENCE:
                    if (nc.inline_args[0] == 0ULL) {
                        continue;
                    }
                    return false;
                case NM_CMD_DISPATCH_COMPUTE:
                    return a740_ubwc_uche_ok || !cs_cmd_touches_ubwc(j);
                default:
                    return false;
            }
        }
        return false;
    };
    struct PassInnerState {
        bool pipe_bound = false;
        uint32_t cull_mode = NM_CULL_NONE;
        bool front_cw = true;
        uint32_t vs_dp_offset = 0u;
        uint32_t vs_dp_dwords = 0u;
        uint32_t rt_w = 0u;
        uint32_t rt_h = 0u;
        bool has_depth_plane = false;
        bool has_stencil_plane = false;
        bool ds_is_s8_only = false;
        uint32_t color_count = 0u;
        uint32_t draw_idx = 0u;
        // Phase A intra-pass redundant state skip cache (zero heap allocations).
        bool last_pipe_valid = false;
        uint32_t last_pipe_off = 0u;
        uint32_t last_pipe_len = 0u;
        uint64_t last_sds_va = 0ULL;
        uint32_t last_sds_dwords = 0u;
        bool last_vp_valid = false;
        uint32_t last_vp_off = 0u;
        uint32_t last_vp_len = 0u;
        bool last_ds_valid = false;
        NmDepthStencilPayload last_ds{};
        bool last_blend_valid = false;
        uint64_t last_blend_a0 = 0ULL;
        uint64_t last_blend_a1 = 0ULL;
        bool last_dbias_valid = false;
        uint64_t last_dbias_a0 = 0ULL;
        uint64_t last_dbias_a1 = 0ULL;
        uint64_t last_dbias_a2 = 0ULL;
        bool last_pf_valid = false;
        uint32_t last_pf_off = 0u;
        uint32_t last_pf_len = 0u;
        bool last_vi_valid = false;
        uint32_t last_vi_off = 0u;
        uint32_t last_vi_len = 0u;
        bool last_bl_valid[8]{};
        uint64_t last_bl_va[8]{};
        bool gfx_bindless_dirty = false;
        bool last_pr_valid = false;
        bool last_pr_en = false;
        uint32_t last_pr_idx = 0u;
        uint32_t prof_fs_stats = 0u;
        // Framebuffer-fetch SB6_FS_TEX placement. The SP_UPDATE_CNTL(.fs_state = 1) written by
        // every emitted pipeline bind drops a CP_LOAD_STATE6_FRAG(SB6_FS_TEX) queued before it
        // (Mesa a6xx.xml SP_UPDATE_CNTL), so the load must follow each framebuffer-fetch bind.
        // SYSMEM: emit it right after the bind from the descriptors at `fb_tex_desc_off`.
        // GMEM recording: note the body word offset after the bind; the tile loop splits the
        // body there and emits the load from IB1 on every tile.
        uint32_t fb_tex_desc_off = 0u;
        uint32_t fb_tex_count = 0u;
        std::vector<uint32_t> *fb_load_offsets = nullptr;
        bool indirect_wfm_done = false;
        bool binning_only = false;
        NmSysmemLrzState lrz{};
        bool pipe_has_a2c_or_sample_shading = false;
        bool pipe_base_late_z = false;
        uint64_t oq_vis_buf_va = 0ULL;
        uint64_t oq_vis_buf_size = 0ULL;
        uint64_t oq_scratch_va = 0ULL;
        std::vector<NmOqSlotDesc> *oq_slots = nullptr;
        uint32_t oq_mode = NM_VISIBILITY_RESULT_DISABLED;
        uint64_t oq_offset = 0ULL;
        int32_t oq_slot_idx = -1;
        bool oq_hw_open = false;
    };
    struct PassOqState {
        uint64_t vis_buf_va = 0ULL;
        uint64_t vis_buf_size = 0ULL;
        bool vis_accumulate = false;
        std::vector<NmOqSlotDesc> slots;
        int32_t find_slot(uint64_t off) const {
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].offset == off) return static_cast<int32_t>(i);
            }
            return -1;
        }
        uint32_t extra_host_dwords() const {
            if (slots.empty()) return 0u;
            // Init (5/slot + 1) + Epilogue (2 + 5/slot + 1 + 18/slot + 6) <= 16 + 32*slots.
            return 16u + 32u * static_cast<uint32_t>(slots.size());
        }
    };
    PassOqState cur_pass_oq{};
    PassInnerState cur_pass_state{};
    bool gmem_ccu_active = false;
    uint64_t batch_gmem_emitted = 0ULL;
    uint64_t batch_sysmem_emitted = 0ULL;
    uint64_t batch_a740_high_tile_demoted = 0ULL;
    uint64_t batch_msaa_gmem_emitted = 0ULL;
    auto invalidate_lrz_va = [&](uint64_t va) {
        if (!limits.lrz_tracker || va == 0ULL) return;
        for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
            if (limits.lrz_tracker->slots[si].valid && limits.lrz_tracker->slots[si].depth_va == va) {
                limits.lrz_tracker->slots[si].valid = 0u;
            }
        }
    };
    auto invalidate_lrz_cmd_resources = [&](const NmCommandRecord &c) {
        if (!limits.lrz_tracker || c.resource_count == 0u) return;
        for (uint32_t r = 0u; r < c.resource_count; ++r) {
            const auto &rd = resources[c.resource_start + r];
            if (rd.gpu_addr.va == 0ULL || rd.gpu_addr.size_bytes == 0ULL) continue;
            // Read-only blit sources (e.g. copying depth texture for SSR/refraction) do not alter depth.
            if (rd.visibility.gpu_access_mask != 0u && (rd.visibility.gpu_access_mask & 2u) == 0u) continue;
            const uint64_t lo = rd.gpu_addr.va;
            const uint64_t hi = lo + rd.gpu_addr.size_bytes;
            for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                const uint64_t dva = limits.lrz_tracker->slots[si].depth_va;
                if (limits.lrz_tracker->slots[si].valid && dva >= lo && dva < hi) {
                    if (sLogLrzMiss &&
                        limits.lrz_tracker->slots[si].width == 512u &&
                        limits.lrz_tracker->slots[si].height == 384u) {
                        const uint32_t n = g_lrz_miss_log_cnt.fetch_add(1u, std::memory_order_relaxed);
                        if (n < 120u) {
                            std::fprintf(stderr,
                                         "[NM-LRZ] INVAL_CMD op=%u slot=%u dva=0x%llx fmt=%u %ux%u by va=0x%llx sz=0x%llx acc=%u\n",
                                         c.opcode, si, static_cast<unsigned long long>(dva),
                                         limits.lrz_tracker->slots[si].pixel_format,
                                         limits.lrz_tracker->slots[si].width,
                                         limits.lrz_tracker->slots[si].height,
                                         static_cast<unsigned long long>(lo),
                                         static_cast<unsigned long long>(rd.gpu_addr.size_bytes),
                                         rd.visibility.gpu_access_mask);
                        }
                    }
                    limits.lrz_tracker->slots[si].valid = 0u;
                }
            }
        }
    };
    auto ensure_sysmem_ccu_mode = [&]() -> NmEmitStatus {
        if (!gmem_ccu_active) {
            return NM_EMIT_OK;
        }
        NmEmitStatus es = writer.ensure_budget(72, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (es != NM_EMIT_OK) return es;
        es = emit_gmem_pass_epilogue(writer);
        if (es != NM_EMIT_OK) return es;
        gmem_ccu_active = false;
        return NM_EMIT_OK;
    };
    auto bind_fb_fetch_mask = [&](const NmCommandRecord &c) -> uint32_t {
        if (c.opcode != NM_CMD_BIND_RENDER_PIPELINE || c.payload_bytes < sizeof(NmRenderPipelinePayload)) {
            return 0u;
        }
        NmRenderPipelinePayload p{};
        std::memcpy(&p, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(p));
        return (p.fs_flags >> 8u) & 0xFFu;
    };
    auto scan_pass_fb_fetch_mask = [&](uint32_t b_ci, uint32_t e_ci) -> uint32_t {
        uint32_t mask = 0u;
        for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
            mask |= bind_fb_fetch_mask(commands[j]);
        }
        return mask;
    };
    uint32_t active_sysmem_resolve_mask = 0u;
    NmRenderPassAttachmentDesc active_sysmem_src[8]{};
    NmRenderPassAttachmentDesc active_sysmem_dst[8]{};
    uint32_t active_sysmem_w = 0u;
    uint32_t active_sysmem_h = 0u;
    uint32_t active_sysmem_samples = 1u;

    auto find_token_for_va = [&](uint32_t idx, uint64_t va) -> NmResourceToken {
        NmResourceToken empty{};
        if (limits.skip_reloc_tables || va == 0ULL) return empty;
        const auto &c = commands[idx];
        for (uint32_t r = 0; r < c.resource_count; ++r) {
            const auto &rd = resources[c.resource_start + r];
            if (rd.gpu_addr.va != 0ULL && va >= rd.gpu_addr.va &&
                va < rd.gpu_addr.va + rd.gpu_addr.size_bytes) {
                return rd.token;
            }
        }
        for (const auto &rel : relocs_by_cmd[idx]) {
            const auto &rd = resources[rel.resource_index];
            if (rd.gpu_addr.va != 0ULL && va >= rd.gpu_addr.va &&
                va < rd.gpu_addr.va + rd.gpu_addr.size_bytes) {
                return rd.token;
            }
        }
        return empty;
    };

    auto attach_refs_for = [&](uint32_t idx) -> NmEmitStatus {
        if (limits.skip_reloc_tables) {
            return NM_EMIT_OK;
        }
        const auto &c = commands[idx];
        const auto &c_relocs = relocs_by_cmd[idx];
        for (uint32_t r = 0; r < c.resource_count; ++r) {
            NmEmitStatus rs = writer.add_bo_ref(resources[c.resource_start + r].token);
            if (rs != NM_EMIT_OK) return rs;
        }
        for (const auto &rel : c_relocs) {
            NmEmitStatus rs = writer.add_bo_ref(resources[rel.resource_index].token);
            if (rs != NM_EMIT_OK) return rs;
            rs = writer.add_reloc(rel);
            if (rs != NM_EMIT_OK) return rs;
        }
        return NM_EMIT_OK;
    };

    // Exact count of unique BO tokens referenced by commands[idx] that are NOT yet
    // tracked on `dst_writer`'s current open segment (prevents double-counting relocs
    // and already-present BOs in ensure_budget inside high-draw render passes).
    auto count_new_bos_for = [&](const IbWriter &dst_writer, uint32_t idx) -> uint32_t {
        if (limits.skip_reloc_tables) {
            return 0u;
        }
        const auto &c = commands[idx];
        const auto c_relocs = relocs_by_cmd[idx];
        std::pair<uint64_t, uint32_t> stack_added[32];
        uint32_t stack_n = 0u;
        std::vector<std::pair<uint64_t, uint32_t>> heap_added;
        auto note = [&](const NmResourceToken &tok) {
            if (tok.id == 0 || dst_writer.has_bo_ref(tok)) return;
            for (uint32_t i = 0; i < stack_n; ++i) {
                if (stack_added[i].first == tok.id && stack_added[i].second == tok.generation) return;
            }
            for (const auto &p : heap_added) {
                if (p.first == tok.id && p.second == tok.generation) return;
            }
            if (stack_n < 32u) {
                stack_added[stack_n++] = {tok.id, tok.generation};
            } else {
                heap_added.push_back({tok.id, tok.generation});
            }
        };
        for (uint32_t r = 0; r < c.resource_count; ++r) {
            note(resources[c.resource_start + r].token);
        }
        for (const auto &rel : c_relocs) {
            note(resources[rel.resource_index].token);
        }
        return stack_n + static_cast<uint32_t>(heap_added.size());
    };

    auto estimate_inner_cmd_dwords = [&](uint32_t idx) -> uint32_t {
        const auto &c = commands[idx];
        switch (c.opcode) {
            case NM_CMD_NOP: return 2u;
            case NM_CMD_BIND_RENDER_PIPELINE:
                // + SYSMEM SB6_FS_TEX load (9 dwords) after a framebuffer-fetch pipeline.
                return ((c.inline_args[2] != 0ULL && c.inline_args[3] != 0ULL) ? 64u : 400u) +
                       ((bind_fb_fetch_mask(c) != 0u) ? 12u : 0u);
            case NM_CMD_SET_VIEWPORT_SCISSOR: {
                const uint32_t cnt = (c.payload_bytes >= sizeof(NmViewportScissorPayload))
                    ? (c.payload_bytes / static_cast<uint32_t>(sizeof(NmViewportScissorPayload)))
                    : 1u;
                return 28u * cnt + 16u;
            }
            case NM_CMD_SET_VERTEX_BUFFERS: return 200u;
            case NM_CMD_SET_DEPTH_STENCIL_STATE: return 24u;
            case NM_CMD_SET_DEPTH_BIAS: return 16u;
            case NM_CMD_SET_VISIBILITY_RESULT: return 16u;
            case NM_CMD_SET_BLEND_COLOR: return 8u;
            case NM_CMD_SET_GRAPHICS_CONSTANTS:
                return (c.payload_bytes == 0u && c.inline_args[2] != 0ULL)
                    ? 8u
                    : (8u + ((c.payload_bytes + 15u) / 16u) * 4u);
            case NM_CMD_SET_GRAPHICS_BINDLESS: return 8u;
            case NM_CMD_SET_SHADER_UBO: return 8u;
            case NM_CMD_SET_FS_PREFETCH: return 16u;
            case NM_CMD_DRAW_PRIMITIVES: return 38u;
            case NM_CMD_DRAW_INDEXED_PRIMITIVES: return 46u;
            case NM_CMD_DRAW_PRIMITIVES_INDIRECT: return 32u;
            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT: return 38u;
            case NM_CMD_WAIT_FENCE:
            case NM_CMD_SIGNAL_FENCE:
            case NM_CMD_BARRIER: return 32u;
            default: return 16u;
        }
    };

    // Shared render-pass inner command emitter used for both direct Sysmem emission
    // and single-pass GMEM draw-body recording (replayed across tiles without duplication).
    auto emit_render_pass_inner_cmd = [&](IbWriter &dst_writer, uint32_t idx, bool record_only,
                                          PassInnerState &pstate) -> NmEmitStatus {
        const auto &c = commands[idx];
        const auto &c_relocs = relocs_by_cmd[idx];
        const uint32_t n_rel = static_cast<uint32_t>(c_relocs.size());
        const uint32_t n_new_bo = record_only ? 0u : count_new_bos_for(dst_writer, idx);
        NmEmitStatus rs = NM_EMIT_OK;

        auto sync_oq_z_mode = [&](IbWriter &w, bool oq_on, bool was_on) -> NmEmitStatus {
            if (oq_on == was_on || !pstate.pipe_bound || !pstate.pipe_has_a2c_or_sample_shading ||
                pstate.pipe_base_late_z) {
                return NM_EMIT_OK;
            }
            const auto zmode = oq_on ? A6XX_LATE_Z : A6XX_EARLY_Z;
            NmEmitStatus zs = w.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode));
            if (zs != NM_EMIT_OK) return zs;
            return w.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A7XX, .z_mode = zmode));
        };
        auto ensure_oq_open_for_draw = [&](IbWriter &w) -> NmEmitStatus {
            if (pstate.oq_slot_idx < 0 || pstate.oq_hw_open || !pstate.oq_slots) return NM_EMIT_OK;
            auto &slot = (*pstate.oq_slots)[static_cast<size_t>(pstate.oq_slot_idx)];
            const uint64_t slot_va =
                pstate.oq_scratch_va + static_cast<uint64_t>(pstate.oq_slot_idx) * 32ULL;
            const NmEmitStatus os = emit_oq_begin(w, slot_va, slot.closed_in_pass);
            if (os == NM_EMIT_OK) pstate.oq_hw_open = true;
            return os;
        };
        auto close_oq_if_open = [&](IbWriter &w) -> NmEmitStatus {
            if (!pstate.oq_hw_open || pstate.oq_slot_idx < 0 || !pstate.oq_slots) return NM_EMIT_OK;
            auto &slot = (*pstate.oq_slots)[static_cast<size_t>(pstate.oq_slot_idx)];
            const uint64_t slot_va =
                pstate.oq_scratch_va + static_cast<uint64_t>(pstate.oq_slot_idx) * 32ULL;
            const NmEmitStatus os = emit_oq_end(w, slot_va);
            if (os == NM_EMIT_OK) {
                pstate.oq_hw_open = false;
                slot.closed_in_pass = true;
            }
            return os;
        };

        switch (c.opcode) {
            case NM_CMD_NOP: {
                if (!record_only) {
                    rs = dst_writer.ensure_budget(2, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const uint32_t nop_word = 0;
                return dst_writer.emit_pkt7(CP_NOP, &nop_word, 1);
            }
            case NM_CMD_BIND_RENDER_PIPELINE: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmRenderPipelinePayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t sds_va = c.inline_args[2];
                const uint64_t sds_dw_raw = c.inline_args[3];
                const uint64_t bin_sds_dw_raw = c.inline_args[4];
                if ((sds_va != 0ULL || sds_dw_raw != 0ULL) &&
                    (sds_va == 0ULL || (sds_va & 0xFULL) != 0ULL ||
                     sds_dw_raw == 0ULL || sds_dw_raw > 0xFFFFULL)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (bin_sds_dw_raw > 0xFFFFULL || (bin_sds_dw_raw != 0ULL && sds_va == 0ULL)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t sds_dwords = static_cast<uint32_t>(sds_dw_raw);
                const uint32_t bin_sds_dwords = static_cast<uint32_t>(bin_sds_dw_raw);
                const uint64_t bin_sds_va = (sds_va != 0ULL && bin_sds_dwords > 0u)
                    ? (sds_va + static_cast<uint64_t>((sds_dwords + 3u) & ~3u) * 4ULL)
                    : 0ULL;
                const uint64_t eff_sds_va = pstate.binning_only ? bin_sds_va : sds_va;
                const uint32_t eff_sds_dwords = pstate.binning_only ? bin_sds_dwords : sds_dwords;
                const uint8_t *cur_pipe_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (pstate.last_pipe_valid &&
                    c.payload_bytes == pstate.last_pipe_len &&
                    pstate.last_sds_va == eff_sds_va &&
                    pstate.last_sds_dwords == eff_sds_dwords &&
                    std::memcmp(cur_pipe_ptr, batch_bytes + hdr.payload_offset + pstate.last_pipe_off,
                                c.payload_bytes) == 0) {
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                NmRenderPipelinePayload rp_pl{};
                std::memcpy(&rp_pl, cur_pipe_ptr, sizeof(rp_pl));
                NmRenderPipelineMrtExtPayload mrt_ext{};
                const NmRenderPipelineMrtExtPayload *mrt_ext_ptr = nullptr;
                NmRenderPipelineLinkageExtPayload link_ext{};
                const NmRenderPipelineLinkageExtPayload *link_ext_ptr = nullptr;
                NmRenderPipelineExt2Payload ext2{};
                const NmRenderPipelineExt2Payload *ext2_ptr = nullptr;
                const uint32_t off_mrt = static_cast<uint32_t>(sizeof(NmRenderPipelinePayload));
                const uint32_t off_link = off_mrt + static_cast<uint32_t>(sizeof(NmRenderPipelineMrtExtPayload));
                const uint32_t off_ext2 = off_link + static_cast<uint32_t>(sizeof(NmRenderPipelineLinkageExtPayload));
                if (c.payload_bytes >= off_link) {
                    std::memcpy(&mrt_ext, cur_pipe_ptr + off_mrt, sizeof(mrt_ext));
                    mrt_ext_ptr = &mrt_ext;
                }
                if (c.payload_bytes >= off_ext2) {
                    std::memcpy(&link_ext, cur_pipe_ptr + off_link, sizeof(link_ext));
                    link_ext_ptr = &link_ext;
                }
                if (c.payload_bytes >= off_ext2 + sizeof(NmRenderPipelineExt2Payload)) {
                    std::memcpy(&ext2, cur_pipe_ptr + off_ext2, sizeof(ext2));
                    ext2_ptr = &ext2;
                }
                const bool reads_fb = ((rp_pl.fs_flags >> 8u) & 0xFFu) != 0u;
                if (!record_only) {
                    const uint32_t fb_load_budget = (reads_fb && pstate.fb_tex_count > 0u) ? 12u : 0u;
                    const uint32_t oq_z_budget = (pstate.oq_slot_idx >= 0) ? 4u : 0u;
                    const uint32_t pipe_budget = ((eff_sds_va != 0ULL) ? 96u : 404u) + fb_load_budget + oq_z_budget;
                    rs = dst_writer.ensure_budget(pipe_budget, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.binning_only) {
                    // BINNING_PASS (CP_SET_MODE=1): NEVER bind combined VS+FS SDS or enable
                    // SP_PS_CONFIG / SP_PS_CNTL_0 / SP_UPDATE_CNTL(.fs_state=1). Prefer pre-baked
                    // VS-only binning SDS (Mesa TU_DRAW_STATE_VS_BINNING) paired with compact inline
                    // dynamic state; fall back to full VS-only inline when bin_sds_va == 0.
                    if (bin_sds_va != 0ULL) {
                        if (pstate.last_sds_va != bin_sds_va || pstate.last_sds_dwords != bin_sds_dwords) {
                            rs = dst_writer.emit_draw_state_group(0u, bin_sds_va, bin_sds_dwords);
                            if (rs != NM_EMIT_OK) return rs;
                        }
                        rs = emit_render_pipeline_state_binning_dynamic(
                            dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                        if (rs != NM_EMIT_OK) return rs;
                        pstate.last_sds_va = bin_sds_va;
                        pstate.last_sds_dwords = bin_sds_dwords;
                    } else {
                        if (pstate.last_sds_va != 0ULL) {
                            rs = dst_writer.emit_disable_all_draw_states();
                            if (rs != NM_EMIT_OK) return rs;
                            pstate.last_sds_va = 0ULL;
                            pstate.last_sds_dwords = 0u;
                        }
                        rs = emit_render_pipeline_state_binning_vs_only(
                            dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                } else if (sds_va != 0ULL) {
                    if (pstate.last_sds_va != sds_va || pstate.last_sds_dwords != sds_dwords) {
                        rs = dst_writer.emit_draw_state_group(0u, sds_va, sds_dwords);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    rs = emit_render_pipeline_state_dynamic(dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.last_sds_va = sds_va;
                    pstate.last_sds_dwords = sds_dwords;
                } else {
                    if (pstate.last_sds_va != 0ULL) {
                        rs = dst_writer.emit_disable_all_draw_states();
                        if (rs != NM_EMIT_OK) return rs;
                        pstate.last_sds_va = 0ULL;
                        pstate.last_sds_dwords = 0u;
                    }
                    rs = emit_render_pipeline_state(dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (rs != NM_EMIT_OK) return rs;
                }
                // Mesa tu_cmd_buffer.cc:8306: standalone STENCIL8 (implemented as DEPTH6_32 + separate S8)
                // forces A6XX_LATE_Z so early-Z never consults the dummy Z32 depth plane!
                if (pstate.ds_is_s8_only) {
                    rs = dst_writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A7XX, .z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                }
                const auto valid_r = [](uint32_t r) { return r < 0xFCu; };
                const uint32_t pipe_d_reg = mrt_ext_ptr ? mrt_ext_ptr->fs_depth_regid : 0xFCu;
                const uint32_t pipe_m_reg = mrt_ext_ptr ? mrt_ext_ptr->fs_smask_regid : 0xFCu;
                const uint32_t pipe_s_reg = link_ext_ptr ? link_ext_ptr->fs_stencilref_regid : 0xFCu;
                const bool pipe_has_a2c_or_ss =
                    (ext2_ptr && ((ext2_ptr->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u)) ||
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_SAMPLE_SHADING) != 0u));
                const bool pipe_base_lz =
                    pstate.ds_is_s8_only ||
                    (link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_FORCE_LATE_Z) != 0u)) ||
                    valid_r(pipe_d_reg) || valid_r(pipe_m_reg) || valid_r(pipe_s_reg);
                pstate.pipe_has_a2c_or_sample_shading = pipe_has_a2c_or_ss;
                pstate.pipe_base_late_z = pipe_base_lz;
                if (t_prof.armed && !pstate.binning_only) {
                    const uint32_t f_reg = std::min<uint32_t>(rp_pl.fs_full_regs, 63u);
                    const uint32_t h_reg = std::min<uint32_t>(rp_pl.fs_half_regs, 63u);
                    const uint32_t ilen = std::min<uint32_t>(rp_pl.fs_instrlen, 255u);
                    const uint32_t old_f = pstate.prof_fs_stats & 0x3Fu;
                    const uint32_t old_h = (pstate.prof_fs_stats >> 6u) & 0x3Fu;
                    const uint32_t old_i = (pstate.prof_fs_stats >> 17u) & 0xFFu;
                    uint32_t fl = pstate.prof_fs_stats & ~((0x3Fu) | (0x3Fu << 6u) | (0xFFu << 17u));
                    if (ext2_ptr && ext2_ptr->fs_pvtmem_size_per_item > 0u) fl |= (1u << 12u);
                    const bool is_w128 = link_ext_ptr
                        ? ((rp_pl.fs_flags & (1u << 1u)) != 0u)
                        : ((rp_pl.fs_flags & (1u << 1u)) != 0u || rp_pl.fs_full_regs <= 12u);
                    if (!is_w128) fl |= (1u << 13u);
                    const bool is_kill =
                        (link_ext_ptr && (link_ext_ptr->flags & NM_LINK_FLAG_FS_HAS_KILL) != 0u) ||
                        valid_r(pipe_m_reg);
                    if (pipe_base_lz || is_kill || (ext2_ptr && (ext2_ptr->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u)) {
                        fl |= (1u << 14u);
                    }
                    if (is_kill) fl |= (1u << 15u);
                    if (reads_fb) fl |= (1u << 25u);
                    pstate.prof_fs_stats = fl | std::max(old_f, f_reg) |
                                           (std::max(old_h, h_reg) << 6u) |
                                           (std::max(old_i, ilen) << 17u);
                }
                if (pstate.oq_slot_idx >= 0 && pipe_has_a2c_or_ss && !pipe_base_lz) {
                    rs = dst_writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A7XX, .z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                }
                // The SP_UPDATE_CNTL(.fs_state = 1) just written (inline in both the SDS and the
                // full path) dropped any earlier SB6_FS_TEX load, so reload it after this bind.
                if (reads_fb && !pstate.binning_only) {
                    if (pstate.fb_load_offsets != nullptr) {
                        pstate.fb_load_offsets->push_back(dst_writer.word_count());
                    } else if (pstate.fb_tex_count > 0u) {
                        rs = dst_writer.emit_fs_tex_indirect_load(pstate.fb_tex_desc_off, pstate.fb_tex_count);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                }
                pstate.pipe_bound = true;
                pstate.cull_mode = rp_pl.cull_mode;
                pstate.front_cw = (rp_pl.front_facing_cw != 0u);
                pstate.vs_dp_offset = ext2_ptr ? ext2_ptr->vs_driver_param_offset_vec4 : 0u;
                pstate.vs_dp_dwords = ext2_ptr ? ext2_ptr->vs_driver_param_dwords : 0u;
                pstate.last_pipe_valid = true;
                pstate.last_pipe_off = c.payload_offset;
                pstate.last_pipe_len = c.payload_bytes;
                // emit_render_pipeline_state[_dynamic] overwrites GRAS_SU_CNTL, VFD_CNTL_0, and SP_PS_INITIAL_TEX_LOAD_CNTL.
                pstate.last_dbias_valid = false;
                pstate.last_pf_valid = false;
                pstate.last_vi_valid = false;
                if (pstate.lrz.active || (pstate.has_depth_plane && !pstate.ds_is_s8_only)) {
                    pstate.lrz.pipe_force_late_z =
                        pstate.pipe_base_late_z || (pstate.oq_slot_idx >= 0 && pipe_has_a2c_or_ss);
                    pstate.lrz.pipe_fs_kill_fragments =
                        (link_ext_ptr && (link_ext_ptr->flags & NM_LINK_FLAG_FS_HAS_KILL) != 0u) ||
                        valid_r(pipe_m_reg);
                    pstate.lrz.pipe_sample_shading =
                        link_ext_ptr && ((link_ext_ptr->flags & NM_LINK_FLAG_SAMPLE_SHADING) != 0u);
                    pstate.lrz.pipe_alpha_to_coverage =
                        ext2_ptr && ((ext2_ptr->ext2_flags & NM_EXT2_FLAG_ALPHA_TO_COVERAGE) != 0u);
                    pstate.lrz.has_depth_plane = pstate.has_depth_plane;
                    pstate.lrz.ds_is_s8_only = pstate.ds_is_s8_only;
                    pstate.lrz.last_z_mode_valid = true;
                    pstate.lrz.last_z_mode = static_cast<uint32_t>(
                        (pstate.ds_is_s8_only || pstate.lrz.pipe_force_late_z ||
                         pstate.lrz.pipe_fs_kill_fragments || pstate.lrz.pipe_alpha_to_coverage)
                            ? A6XX_LATE_Z
                            : A6XX_EARLY_Z);
                    if (pstate.has_depth_plane && !pstate.ds_is_s8_only) {
                        pstate.lrz.zmode_dirty = true;
                    }
                    if (pstate.lrz.active) {
                        bool blend_or_partial = false;
                        bool any_color_written = false;
                        if (mrt_ext_ptr && mrt_ext_ptr->mrt_count > 0u) {
                            const uint32_t mc = std::min<uint32_t>(mrt_ext_ptr->mrt_count, 8u);
                            for (uint32_t mi = 0u; mi < mc; ++mi) {
                                const auto &m = mrt_ext_ptr->mrts[mi];
                                if (m.pixel_format == NM_FMT_NONE) continue;
                                const uint8_t wm = m.color_write_mask & 0xFu;
                                if (wm != 0u) {
                                    any_color_written = true;
                                    if (m.blend_enable != 0u || wm != 0xFu) {
                                        blend_or_partial = true;
                                    }
                                }
                            }
                        } else if (rp_pl.mrt0_format != NM_FMT_NONE) {
                            const uint32_t wm = rp_pl.color_write_mask & 0xFu;
                            if (wm != 0u) {
                                any_color_written = true;
                                if (rp_pl.blend_enable != 0u || wm != 0xFu) {
                                    blend_or_partial = true;
                                }
                            }
                        }
                        pstate.lrz.pipe_blend_reads_or_partial = blend_or_partial;
                        pstate.lrz.pipe_all_color_writes_skipped = !any_color_written;
                        pstate.lrz.dirty = true;
                    }
                }
                return NM_EMIT_OK;
            }
            case NM_CMD_SET_VIEWPORT_SCISSOR: {
                if (!dst_writer.in_pass() ||
                    c.payload_bytes < sizeof(NmViewportScissorPayload) ||
                    (c.payload_bytes % sizeof(NmViewportScissorPayload)) != 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *cur_vp_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (pstate.last_vp_valid &&
                    c.payload_bytes == pstate.last_vp_len &&
                    std::memcmp(cur_vp_ptr, batch_bytes + hdr.payload_offset + pstate.last_vp_off,
                                c.payload_bytes) == 0) {
                    return NM_EMIT_OK;
                }
                const uint32_t count = c.payload_bytes / static_cast<uint32_t>(sizeof(NmViewportScissorPayload));
                if (count == 0u || count > 16u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmViewportScissorPayload vps[16]{};
                std::memcpy(vps, cur_vp_ptr, c.payload_bytes);
                if (!record_only) {
                    rs = dst_writer.ensure_budget(28u * count + 16u, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_viewports_scissors_state(dst_writer, vps, count, pstate.rt_w, pstate.rt_h);
                if (rs == NM_EMIT_OK) {
                    pstate.last_vp_valid = true;
                    pstate.last_vp_off = c.payload_offset;
                    pstate.last_vp_len = c.payload_bytes;
                }
                return rs;
            }
            case NM_CMD_SET_VERTEX_BUFFERS: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmVertexInputPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint8_t *cur_vi_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (pstate.last_vi_valid &&
                    c.payload_bytes == pstate.last_vi_len &&
                    std::memcmp(cur_vi_ptr, batch_bytes + hdr.payload_offset + pstate.last_vi_off,
                                c.payload_bytes) == 0) {
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                NmVertexInputPayload vi{};
                std::memcpy(&vi, cur_vi_ptr, sizeof(vi));
                if (!record_only) {
                    rs = dst_writer.ensure_budget(200, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_vertex_input_state(dst_writer, vi);
                if (rs == NM_EMIT_OK) {
                    pstate.last_vi_valid = true;
                    pstate.last_vi_off = c.payload_offset;
                    pstate.last_vi_len = c.payload_bytes;
                }
                return rs;
            }
            case NM_CMD_SET_DEPTH_STENCIL_STATE: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmDepthStencilPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmDepthStencilPayload ds{};
                std::memcpy(&ds, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(ds));
                // Metal semantics + A740 S8-only DEPTH6_32 safety: when the pass has no depth plane
                // (e.g. standalone STENCIL8 or color-only pass), force depth test/write disabled so
                // RB never reads or writes the dummy Z32 plane.
                if (!pstate.has_depth_plane) {
                    ds.depth_test_enable = 0u;
                    ds.depth_write_enable = 0u;
                }
                // Metal semantics + A740/A750 RB safety: when the pass has no stencil plane
                // (color-only or depth-only pass), force stencil test/read/write disabled so
                // RB never reads from an unbound RB_STENCIL_BUFFER_INFO=0 plane (fixes Cyberpunk 2077 3D hang!).
                if (!pstate.has_stencil_plane) {
                    ds.stencil_enable = 0u;
                    ds.stencil_front_word = 0u;
                    ds.stencil_back_word = 0u;
                    ds.stencil_read_write_mask = 0u;
                }
                if (pstate.last_ds_valid && std::memcmp(&ds, &pstate.last_ds, sizeof(ds)) == 0) {
                    return NM_EMIT_OK;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(24, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_depth_stencil_state(dst_writer, ds);
                if (rs == NM_EMIT_OK) {
                    pstate.last_ds_valid = true;
                    pstate.last_ds = ds;
                    if (pstate.lrz.active) {
                        pstate.lrz.dirty = true;
                    }
                    if (pstate.has_depth_plane && !pstate.ds_is_s8_only) {
                        pstate.lrz.zmode_dirty = true;
                    }
                }
                return rs;
            }
            case NM_CMD_SET_DEPTH_BIAS: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (pstate.last_dbias_valid &&
                    pstate.last_dbias_a0 == c.inline_args[0] &&
                    pstate.last_dbias_a1 == c.inline_args[1] &&
                    pstate.last_dbias_a2 == c.inline_args[2]) {
                    return NM_EMIT_OK;
                }
                const uint32_t bias_u = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t slope_u = static_cast<uint32_t>(c.inline_args[0] >> 32);
                const uint32_t clamp_u = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t clip_clamp = static_cast<uint32_t>(c.inline_args[1] >> 32);
                const uint32_t db_flags = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                float bias{}, slope{}, clamp{};
                std::memcpy(&bias, &bias_u, 4);
                std::memcpy(&slope, &slope_u, 4);
                std::memcpy(&clamp, &clamp_u, 4);
                if ((db_flags & NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE) != 0u) {
                    pstate.cull_mode = (db_flags >> NM_DEPTH_BIAS_CULL_SHIFT) & NM_DEPTH_BIAS_CULL_MASK;
                    pstate.front_cw = (db_flags & NM_DEPTH_BIAS_FLAG_FRONT_CW) != 0u;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(16, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_depth_bias_state(dst_writer, bias, slope, clamp, clip_clamp, db_flags,
                                           pstate.cull_mode, pstate.front_cw);
                if (rs == NM_EMIT_OK) {
                    pstate.last_dbias_valid = true;
                    pstate.last_dbias_a0 = c.inline_args[0];
                    pstate.last_dbias_a1 = c.inline_args[1];
                    pstate.last_dbias_a2 = c.inline_args[2];
                    pstate.last_pipe_valid = false;
                }
                return rs;
            }
            case NM_CMD_SET_VISIBILITY_RESULT: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (pstate.binning_only) return NM_EMIT_OK;
                const uint32_t new_mode = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                const uint64_t new_offset = c.inline_args[1];
                if (new_mode > NM_VISIBILITY_RESULT_COUNTING) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (new_mode != NM_VISIBILITY_RESULT_DISABLED) {
                    if (pstate.oq_vis_buf_va == 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    if ((new_offset & 7ULL) != 0ULL) return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    if (new_offset > pstate.oq_vis_buf_size ||
                        pstate.oq_vis_buf_size - new_offset < 8ULL) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                }
                if (new_mode == pstate.oq_mode &&
                    (new_mode == NM_VISIBILITY_RESULT_DISABLED || new_offset == pstate.oq_offset)) {
                    return NM_EMIT_OK;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(12u, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const bool was_active = (pstate.oq_slot_idx >= 0);
                if (pstate.oq_hw_open &&
                    (new_mode == NM_VISIBILITY_RESULT_DISABLED || new_offset != pstate.oq_offset)) {
                    rs = close_oq_if_open(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                int32_t new_slot_idx = -1;
                if (new_mode != NM_VISIBILITY_RESULT_DISABLED) {
                    if (!pstate.oq_slots) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                    for (size_t si = 0; si < pstate.oq_slots->size(); ++si) {
                        if ((*pstate.oq_slots)[si].offset == new_offset) {
                            new_slot_idx = static_cast<int32_t>(si);
                            break;
                        }
                    }
                    if (new_slot_idx < 0) return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const bool now_active = (new_slot_idx >= 0);
                pstate.oq_mode = new_mode;
                pstate.oq_offset = new_offset;
                pstate.oq_slot_idx = new_slot_idx;
                rs = sync_oq_z_mode(dst_writer, now_active, was_active);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.lrz.active && pstate.pipe_has_a2c_or_sample_shading && now_active != was_active) {
                    pstate.lrz.pipe_force_late_z =
                        pstate.pipe_base_late_z || (now_active && pstate.pipe_has_a2c_or_sample_shading);
                    pstate.lrz.dirty = true;
                }
                return NM_EMIT_OK;
            }
            case NM_CMD_SET_BLEND_COLOR: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (pstate.binning_only) return NM_EMIT_OK;
                if (pstate.last_blend_valid &&
                    pstate.last_blend_a0 == c.inline_args[0] &&
                    pstate.last_blend_a1 == c.inline_args[1]) {
                    return NM_EMIT_OK;
                }
                const uint32_t r_u = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t g_u = static_cast<uint32_t>(c.inline_args[0] >> 32);
                const uint32_t b_u = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t a_u = static_cast<uint32_t>(c.inline_args[1] >> 32);
                float r{}, g{}, b{}, a{};
                std::memcpy(&r, &r_u, 4);
                std::memcpy(&g, &g_u, 4);
                std::memcpy(&b, &b_u, 4);
                std::memcpy(&a, &a_u, 4);
                if (!record_only) {
                    rs = dst_writer.ensure_budget(8, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_blend_color_state(dst_writer, r, g, b, a);
                if (rs == NM_EMIT_OK) {
                    pstate.last_blend_valid = true;
                    pstate.last_blend_a0 = c.inline_args[0];
                    pstate.last_blend_a1 = c.inline_args[1];
                }
                return rs;
            }
            case NM_CMD_SET_GRAPHICS_CONSTANTS: {
                const uint32_t stage = static_cast<uint32_t>(c.inline_args[0]);
                const uint32_t dst_off = static_cast<uint32_t>(c.inline_args[1]);
                const bool is_indirect = (c.payload_bytes == 0u && c.inline_args[2] != 0ULL && c.inline_args[3] != 0ULL);
                if (record_only && stage == 5u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (stage != 5u && !dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                // Adreno 7XX BINNING_PASS forbids CP_LOAD_STATE6_FRAG (FS stage == 4); skip FS constants in VSC binning IB!
                if (pstate.binning_only && stage == 4u) return NM_EMIT_OK;
                if (is_indirect) {
                    const uint64_t src_va = c.inline_args[2];
                    const uint32_t num_vec4s = static_cast<uint32_t>(c.inline_args[3]);
                    if (!record_only) {
                        const uint32_t seg_flag = (stage == 5u)
                            ? NM_IB_SEG_CONTAINS_COMPUTE
                            : NM_IB_SEG_CONTAINS_RENDER_PASS;
                        rs = dst_writer.ensure_budget(10u, n_new_bo, n_rel, seg_flag);
                        if (rs != NM_EMIT_OK) return rs;
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    if (stage != 5u && pstate.gfx_bindless_dirty) {
                        rs = emit_graphics_bindless_update(dst_writer);
                        if (rs != NM_EMIT_OK) return rs;
                        pstate.gfx_bindless_dirty = false;
                    }
                    return emit_graphics_constants_indirect(dst_writer, stage, dst_off, src_va, num_vec4s);
                }
                const uint32_t vec4s = (c.payload_bytes + 15u) / 16u;
                if (!record_only) {
                    const uint32_t seg_flag = (stage == 5u)
                        ? NM_IB_SEG_CONTAINS_COMPUTE
                        : NM_IB_SEG_CONTAINS_RENDER_PASS;
                    rs = dst_writer.ensure_budget(10u + vec4s * 4u, 0, 0, seg_flag);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (stage != 5u && pstate.gfx_bindless_dirty) {
                    rs = emit_graphics_bindless_update(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.gfx_bindless_dirty = false;
                }
                return emit_graphics_constants(dst_writer, stage, dst_off,
                                               batch_bytes + hdr.payload_offset + c.payload_offset,
                                               c.payload_bytes);
            }
            case NM_CMD_SET_GRAPHICS_BINDLESS: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t slot = static_cast<uint32_t>(c.inline_args[0]);
                const uint64_t bl_va = c.inline_args[1];
                if (pstate.binning_only && slot == 1u) return NM_EMIT_OK;
                if (slot < 8u && pstate.last_bl_valid[slot] && pstate.last_bl_va[slot] == bl_va) {
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                if (!record_only) {
                    rs = dst_writer.ensure_budget(8, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                // Defer SP_UPDATE_CNTL until the next draw so VS+FS bindless slot updates coalesce into 1 write.
                rs = emit_graphics_bindless(dst_writer, slot, bl_va, false);
                if (rs == NM_EMIT_OK && slot < 8u) {
                    pstate.last_bl_valid[slot] = true;
                    pstate.last_bl_va[slot] = bl_va;
                    pstate.gfx_bindless_dirty = true;
                }
                return rs;
            }
            case NM_CMD_SET_SHADER_UBO: {
                const uint32_t stage = static_cast<uint32_t>(c.inline_args[0]);
                const uint32_t ubo_idx = static_cast<uint32_t>(c.inline_args[1]);
                const uint64_t ubo_va = c.inline_args[2];
                const uint64_t ubo_bytes = c.inline_args[3];
                if (record_only && stage == 5u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                if (stage != 5u && !dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                // Adreno 7XX BINNING_PASS forbids CP_LOAD_STATE6_FRAG (FS stage == 4); skip FS UBOs in VSC binning IB!
                if (pstate.binning_only && stage == 4u) return NM_EMIT_OK;
                if (!record_only) {
                    const uint32_t seg_flag = (stage == 5u)
                        ? NM_IB_SEG_CONTAINS_COMPUTE
                        : NM_IB_SEG_CONTAINS_RENDER_PASS;
                    rs = dst_writer.ensure_budget(10, n_new_bo, n_rel, seg_flag);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (stage != 5u && pstate.gfx_bindless_dirty) {
                    rs = emit_graphics_bindless_update(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.gfx_bindless_dirty = false;
                }
                return emit_shader_ubo_state(dst_writer, stage, ubo_idx, ubo_va, ubo_bytes);
            }
            case NM_CMD_SET_FS_PREFETCH: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmFsPrefetchPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (pstate.binning_only) return NM_EMIT_OK;
                const uint8_t *cur_pf_ptr = batch_bytes + hdr.payload_offset + c.payload_offset;
                if (pstate.last_pf_valid &&
                    c.payload_bytes == pstate.last_pf_len &&
                    std::memcmp(cur_pf_ptr, batch_bytes + hdr.payload_offset + pstate.last_pf_off,
                                c.payload_bytes) == 0) {
                    return NM_EMIT_OK;
                }
                NmFsPrefetchPayload pf{};
                std::memcpy(&pf, cur_pf_ptr, sizeof(pf));
                if (!record_only) {
                    rs = dst_writer.ensure_budget(16, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                rs = emit_fs_prefetch_state(dst_writer, pf);
                if (rs == NM_EMIT_OK) {
                    if (t_prof.armed && pf.count > 0u) {
                        pstate.prof_fs_stats |= (1u << 16u);
                    }
                    pstate.last_pf_valid = true;
                    pstate.last_pf_off = c.payload_offset;
                    pstate.last_pf_len = c.payload_bytes;
                }
                return rs;
            }
            case NM_CMD_DRAW_PRIMITIVES: {
                if (!dst_writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[0]);
                const uint32_t vstart = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t vcount = static_cast<uint32_t>(c.inline_args[1] >> 32);
                const uint32_t icount = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t binst = static_cast<uint32_t>(c.inline_args[2] >> 32);
                if (!record_only) {
                    const uint32_t oq_dw = (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) ? 8u : 0u;
                    rs = dst_writer.ensure_budget(38u + oq_dw, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.gfx_bindless_dirty) {
                    rs = emit_graphics_bindless_update(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.gfx_bindless_dirty = false;
                }
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.lrz.depth_written_in_pass = true;
                }
                if ((pstate.lrz.active && pstate.lrz.dirty) || pstate.lrz.zmode_dirty) {
                    rs = emit_sysmem_lrz_update_for_draw(dst_writer, pstate.lrz, pstate.last_ds, pstate.last_ds_valid);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const bool emit_pr = !pstate.last_pr_valid || pstate.last_pr_en;
                pstate.last_pr_valid = true;
                pstate.last_pr_en = false;
                return emit_draw_primitives(dst_writer, prim_type, vstart, vcount, icount, binst,
                                            pstate.vs_dp_offset, pstate.vs_dp_dwords, emit_pr);
            }
            case NM_CMD_DRAW_INDEXED_PRIMITIVES: {
                if (!dst_writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t idx_va = c.inline_args[0];
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t idx_type = static_cast<uint32_t>(c.inline_args[1] >> 32);
                const uint32_t icount = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t inst_cnt = static_cast<uint32_t>(c.inline_args[2] >> 32);
                const int32_t voff = static_cast<int32_t>(c.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t binst = static_cast<uint32_t>(c.inline_args[3] >> 32);
                const uint64_t idx_bytes = c.inline_args[4];
                bool pr_enable = true;
                bool pr_has_custom = false;
                uint32_t pr_custom_idx = 0u;
                if (c.payload_bytes > 0u) {
                    if (c.payload_bytes < 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    uint32_t pr_words[2]{};
                    std::memcpy(pr_words, batch_bytes + hdr.payload_offset + c.payload_offset, 8u);
                    pr_enable = (pr_words[0] & NM_PRIM_RESTART_FLAG_DISABLE) == 0u;
                    pr_has_custom = (pr_words[0] & NM_PRIM_RESTART_FLAG_CUSTOM_INDEX) != 0u;
                    pr_custom_idx = pr_words[1];
                }
                if (!record_only) {
                    const uint32_t oq_dw = (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) ? 8u : 0u;
                    rs = dst_writer.ensure_budget(46u + oq_dw, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.gfx_bindless_dirty) {
                    rs = emit_graphics_bindless_update(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.gfx_bindless_dirty = false;
                }
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.lrz.depth_written_in_pass = true;
                }
                if ((pstate.lrz.active && pstate.lrz.dirty) || pstate.lrz.zmode_dirty) {
                    rs = emit_sysmem_lrz_update_for_draw(dst_writer, pstate.lrz, pstate.last_ds, pstate.last_ds_valid);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const bool is_u32 = (idx_type == NM_INDEX_TYPE_UINT32);
                const uint32_t eff_pr_idx = pr_enable
                    ? (pr_has_custom
                           ? (is_u32 ? pr_custom_idx : (pr_custom_idx & 0xFFFFu))
                           : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu))
                    : 0u;
                const bool emit_pr = !pstate.last_pr_valid ||
                                     pstate.last_pr_en != pr_enable ||
                                     (pr_enable && pstate.last_pr_idx != eff_pr_idx);
                pstate.last_pr_valid = true;
                pstate.last_pr_en = pr_enable;
                if (pr_enable) pstate.last_pr_idx = eff_pr_idx;
                return emit_draw_indexed_primitives(dst_writer, prim_type, idx_va, idx_type,
                                                    icount, inst_cnt, voff, binst, idx_bytes,
                                                    pstate.vs_dp_offset, pstate.vs_dp_dwords,
                                                    pr_enable, pr_has_custom, pr_custom_idx, emit_pr);
            }
            case NM_CMD_DRAW_PRIMITIVES_INDIRECT: {
                if (!dst_writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t indirect_va = c.inline_args[0];
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t draw_count = static_cast<uint32_t>(c.inline_args[1] >> 32);
                const uint32_t stride = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                if (!record_only) {
                    const uint32_t oq_dw = (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) ? 8u : 0u;
                    rs = dst_writer.ensure_budget(32u + oq_dw, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.gfx_bindless_dirty) {
                    rs = emit_graphics_bindless_update(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.gfx_bindless_dirty = false;
                }
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.lrz.depth_written_in_pass = true;
                }
                if ((pstate.lrz.active && pstate.lrz.dirty) || pstate.lrz.zmode_dirty) {
                    rs = emit_sysmem_lrz_update_for_draw(dst_writer, pstate.lrz, pstate.last_ds, pstate.last_ds_valid);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const uint32_t dst_off = pstate.vs_dp_dwords > 0u ? pstate.vs_dp_offset : 0u;
                const bool need_wfm = !pstate.indirect_wfm_done;
                pstate.indirect_wfm_done = true;
                const bool emit_pr = !pstate.last_pr_valid || pstate.last_pr_en;
                pstate.last_pr_valid = true;
                pstate.last_pr_en = false;
                return emit_draw_primitives_indirect(dst_writer, prim_type, indirect_va, draw_count, stride, dst_off, need_wfm, emit_pr);
            }
            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT: {
                if (!dst_writer.in_pass() || !pstate.pipe_bound) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t idx_va = c.inline_args[0];
                const uint64_t indirect_va = c.inline_args[1];
                const uint32_t prim_type = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t idx_type = static_cast<uint32_t>(c.inline_args[2] >> 32);
                const uint32_t max_indices = static_cast<uint32_t>(c.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t draw_count = static_cast<uint32_t>(c.inline_args[3] >> 32);
                const uint32_t stride = static_cast<uint32_t>(c.inline_args[4] & 0xFFFFFFFFu);
                bool pr_enable = true;
                bool pr_has_custom = false;
                uint32_t pr_custom_idx = 0u;
                if (c.payload_bytes > 0u) {
                    if (c.payload_bytes < 8u) return NM_EMIT_ERR_INVALID_ARGUMENT;
                    uint32_t pr_words[2]{};
                    std::memcpy(pr_words, batch_bytes + hdr.payload_offset + c.payload_offset, 8u);
                    pr_enable = (pr_words[0] & NM_PRIM_RESTART_FLAG_DISABLE) == 0u;
                    pr_has_custom = (pr_words[0] & NM_PRIM_RESTART_FLAG_CUSTOM_INDEX) != 0u;
                    pr_custom_idx = pr_words[1];
                }
                if (!record_only) {
                    const uint32_t oq_dw = (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) ? 8u : 0u;
                    rs = dst_writer.ensure_budget(38u + oq_dw, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.gfx_bindless_dirty) {
                    rs = emit_graphics_bindless_update(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.gfx_bindless_dirty = false;
                }
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.lrz.depth_written_in_pass = true;
                }
                if ((pstate.lrz.active && pstate.lrz.dirty) || pstate.lrz.zmode_dirty) {
                    rs = emit_sysmem_lrz_update_for_draw(dst_writer, pstate.lrz, pstate.last_ds, pstate.last_ds_valid);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const uint32_t dst_off = pstate.vs_dp_dwords > 0u ? pstate.vs_dp_offset : 0u;
                const bool need_wfm = !pstate.indirect_wfm_done;
                pstate.indirect_wfm_done = true;
                const bool is_u32 = (idx_type == NM_INDEX_TYPE_UINT32);
                const uint32_t eff_pr_idx = pr_enable
                    ? (pr_has_custom
                           ? (is_u32 ? pr_custom_idx : (pr_custom_idx & 0xFFFFu))
                           : (is_u32 ? 0xFFFFFFFFu : 0xFFFFu))
                    : 0u;
                const bool emit_pr = !pstate.last_pr_valid ||
                                     pstate.last_pr_en != pr_enable ||
                                     (pr_enable && pstate.last_pr_idx != eff_pr_idx);
                pstate.last_pr_valid = true;
                pstate.last_pr_en = pr_enable;
                if (pr_enable) pstate.last_pr_idx = eff_pr_idx;
                return emit_draw_indexed_primitives_indirect(
                    dst_writer, prim_type, idx_va, idx_type, max_indices, indirect_va, draw_count, stride, dst_off,
                    pr_enable, pr_has_custom, pr_custom_idx, need_wfm, emit_pr);
            }
            case NM_CMD_WAIT_FENCE:
            case NM_CMD_SIGNAL_FENCE: {
                BarrierOriginScope origin(dst_writer, NmBarrierOrigin::Fence);
                pstate.indirect_wfm_done = false;
                if (pstate.binning_only) {
                    // Skip in-pass fence barriers inside VSC BINNING_PASS (CP_SET_MODE=1,
                    // VSC_BINNING_START..END) so CACHE_INVALIDATE7 never discards dirty VSC
                    // visibility streams in UCHE before VSC_BINNING_END + CACHE_CLEAN.
                    return NM_EMIT_OK;
                }
                // In-pass MTLFence updateFence:/waitForFence: synchronization (safe in Sysmem & GMEM replay).
                if (!record_only) {
                    rs = dst_writer.ensure_budget(24, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (!sDisableScopedFenceSync && c.inline_args[0] == 0ULL && c.inline_args[1] != 0ULL) {
                    const uint32_t f_src = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                    const uint32_t f_dst = static_cast<uint32_t>((c.inline_args[1] >> 32u) & 0xFFFFFFFFu);
                    const uint32_t f_hints = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                    return dst_writer.emit_a740_barrier_ex(true, true, !record_only, f_src, f_dst, f_hints);
                }
                return dst_writer.emit_a740_barrier(true, true, !record_only);
            }
            case NM_CMD_BARRIER: {
                BarrierOriginScope origin(dst_writer, NmBarrierOrigin::Planner);
                pstate.indirect_wfm_done = false;
                const bool flush = (c.flags & NM_CMD_FLAG_REQUIRES_CACHE_FLUSH) != 0;
                const bool inv = (c.flags & NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE) != 0;
                const bool fb_fetch_only = (c.inline_args[0] == 1ULL && c.inline_args[1] == 0ULL);
                if (!record_only) {
                    if (fb_fetch_only) {
                        rs = dst_writer.ensure_budget(32, 0, 0, NM_IB_SEG_HAS_POST_BARRIER);
                        if (rs != NM_EMIT_OK) return rs;
                        return dst_writer.emit_a740_fb_fetch_barrier();
                    }
                    rs = dst_writer.ensure_budget(32, 0, 0, NM_IB_SEG_HAS_POST_BARRIER);
                    if (rs != NM_EMIT_OK) return rs;
                    if (!sDisableScopedFenceSync && c.inline_args[0] != 0ULL && c.inline_args[1] != 0ULL) {
                        const uint32_t b_src = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                        const uint32_t b_dst = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                        const uint32_t b_hints = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                        return dst_writer.emit_a740_barrier_ex(flush, inv, flush || inv, b_src, b_dst, b_hints);
                    }
                    return dst_writer.emit_a740_barrier(flush, inv, flush || inv);
                }
                // OPT-NM1: Inside a GMEM tile replay, FB-fetch coherency needs only on-chip
                // WFI + UCHE invalidate + WFI (zero CCU clean, zero DDR roundtrip!).
                if (fb_fetch_only) {
                    return dst_writer.emit_a740_gmem_fb_fetch_barrier();
                }
                if (!sDisableScopedFenceSync && c.inline_args[0] != 0ULL && c.inline_args[1] != 0ULL) {
                    const uint32_t b_src = static_cast<uint32_t>(c.inline_args[0] & 0xFFFFFFFFu);
                    const uint32_t b_dst = static_cast<uint32_t>(c.inline_args[1] & 0xFFFFFFFFu);
                    const uint32_t b_hints = static_cast<uint32_t>(c.inline_args[2] & 0xFFFFFFFFu);
                    return dst_writer.emit_a740_barrier_ex(flush, inv, false, b_src, b_dst, b_hints);
                }
                // Inside a GMEM tile replay: sync UCHE/WFI without flushing CCU to SYSMEM mid-tile.
                return dst_writer.emit_a740_barrier(flush, inv, false);
            }
            default:
                return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    };

    uint32_t batch_cs_dispatch_idx = 0u;
    static const int32_t env_cs_dispatch_max = []() -> int32_t {
        const char *v = getenv("NATIVE_METAL_CS_DISPATCH_MAX");
        return (v && v[0]) ? atoi(v) : -1;
    }();
    static const int32_t env_cs_dispatch_skip = []() -> int32_t {
        const char *v = getenv("NATIVE_METAL_CS_DISPATCH_SKIP");
        return (v && v[0]) ? atoi(v) : -1;
    }();

    static const bool sDisableBlitCoalesce = []() {
        const char *v = getenv("NATIVE_METAL_DISABLE_BLIT_COALESCE");
        return v && v[0] && v[0] != '0';
    }();
    static const bool sDisableCpMemcpy = []() {
        const char *v = getenv("NATIVE_METAL_DISABLE_CP_MEMCPY");
        return v && v[0] && v[0] != '0';
    }();
    static const bool sDisableA2dCopyBuf = []() {
        const char *v = getenv("NATIVE_METAL_DISABLE_A2D_COPY_BUF");
        return v && v[0] && v[0] != '0';
    }();
    static const bool sDisableB2tUnalignedA2d = []() {
        const char *v = getenv("NATIVE_METAL_DISABLE_B2T_UNALIGNED_A2D");
        return v && v[0] && v[0] != '0';
    }();
    static const uint64_t sB2tUnalignedA2dMinBytes = []() -> uint64_t {
        const char *v = getenv("NATIVE_METAL_B2T_UNALIGNED_A2D_MIN_BYTES");
        if (!v || !v[0]) return 4096ULL;
        long long x = strtoll(v, nullptr, 10);
        return (x >= 0LL) ? static_cast<uint64_t>(x) : 4096ULL;
    }();
    static const uint64_t sA2dCopyMinBytes = []() -> uint64_t {
        const char *v = getenv("NATIVE_METAL_A2D_COPY_MIN_BYTES");
        if (!v || !v[0]) return 65536ULL;
        long long x = strtoll(v, nullptr, 10);
        return (x >= 4096LL) ? static_cast<uint64_t>(x) : 65536ULL;
    }();
    auto is_a2d_copy_buf_rec = [&](const NmCommandRecord &c) -> bool {
        if (sDisableA2dCopyBuf || c.opcode != NM_CMD_BLIT_COPY_BUFFER) return false;
        const uint64_t s = c.inline_args[0], d = c.inline_args[1], sz = c.inline_args[2];
        if (s == 0 || d == 0 || sz < sA2dCopyMinBytes || ((s | d | sz) & 3u) != 0u) return false;
        if (((s & 63u) != (d & 63u))) return false;
        return (d >= s + sz) || (s >= d + sz);
    };
    auto is_b2t_a2d_rec = [&](const NmCommandRecord &c) -> bool {
        if (c.opcode != NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE &&
            c.opcode != NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER) return false;
        if (c.payload_bytes < sizeof(NmBufferTextureCopyPayload)) return false;
        NmBufferTextureCopyPayload cp{};
        std::memcpy(&cp, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(cp));
        if (cp.buf_va == 0ULL || cp.tex_va == 0ULL ||
            cp.tex_width == 0u || cp.tex_height == 0u ||
            cp.copy_width == 0u || cp.copy_height == 0u ||
            cp.buf_bytes_per_row == 0u || cp.tex_bytes_per_row == 0u) return false;
        uint32_t bc_bw = 1u, bc_bh = 1u;
        const uint16_t bc_alias = bc_raw_copy_alias_format(cp.pixel_format, bc_bw, bc_bh);
        if (bc_alias != NM_FMT_NONE) {
            if (cp.tex_layout == NM_LAYOUT_UBWC_4 ||
                (cp.origin_x % bc_bw) != 0u || (cp.origin_y % bc_bh) != 0u) return false;
            cp.pixel_format = bc_alias;
            cp.tex_width = (cp.tex_width + bc_bw - 1u) / bc_bw;
            cp.tex_height = (cp.tex_height + bc_bh - 1u) / bc_bh;
            cp.origin_x /= bc_bw;
            cp.origin_y /= bc_bh;
            cp.copy_width = (cp.copy_width + bc_bw - 1u) / bc_bw;
            cp.copy_height = (cp.copy_height + bc_bh - 1u) / bc_bh;
        }
        enum a3xx_color_swap sw{};
        enum a6xx_2d_ifmt ifmt{};
        bool srgb = false;
        const enum a6xx_format hw_fmt = map_copy_pixel_format(cp.pixel_format, sw, ifmt, srgb);
        const uint32_t bpp = pixel_format_bpp(cp.pixel_format);
        if (hw_fmt == FMT6_NONE || bpp == 0u) return false;
        B2tA2dPlan plan{};
        return plan_b2t_t2b_a2d(c.opcode == NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE, cp, hw_fmt, sw, ifmt, bpp,
                                sDisableB2tUnalignedA2d, sB2tUnalignedA2dMinBytes, plan);
    };
    auto is_cp_memcpy_blit_rec = [&](const NmCommandRecord &c) -> bool {
        if (sDisableCpMemcpy) return false;
        if (c.opcode == NM_CMD_BLIT_COPY_BUFFER) {
            if (is_a2d_copy_buf_rec(c)) return false;
            const uint64_t s = c.inline_args[0], d = c.inline_args[1], sz = c.inline_args[2];
            if (s == 0 || d == 0 || sz < 64ULL || ((s | d | sz) & 3u) != 0u) return false;
            return (d >= s + sz) || (s >= d + sz);
        }
        if (c.opcode == NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE ||
            c.opcode == NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER) {
            if (is_b2t_a2d_rec(c)) return false;
            if (c.payload_bytes < sizeof(NmBufferTextureCopyPayload)) return false;
            NmBufferTextureCopyPayload cp{};
            std::memcpy(&cp, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(cp));
            if (cp.tex_layout != NM_LAYOUT_LINEAR ||
                cp.buf_va == 0ULL || cp.tex_va == 0ULL ||
                cp.copy_width == 0u || cp.copy_height == 0u ||
                cp.buf_bytes_per_row == 0u || cp.tex_bytes_per_row == 0u) return false;
            uint32_t bc_bw = 1u, bc_bh = 1u;
            const uint16_t bc_alias = bc_raw_copy_alias_format(cp.pixel_format, bc_bw, bc_bh);
            uint16_t eff_fmt = cp.pixel_format;
            uint32_t eff_cw = cp.copy_width, eff_ch = cp.copy_height;
            uint32_t eff_ox = cp.origin_x, eff_oy = cp.origin_y;
            if (bc_alias != NM_FMT_NONE) {
                if ((cp.origin_x % bc_bw) != 0u || (cp.origin_y % bc_bh) != 0u) return false;
                eff_fmt = bc_alias;
                eff_ox /= bc_bw; eff_oy /= bc_bh;
                eff_cw = (eff_cw + bc_bw - 1u) / bc_bw;
                eff_ch = (eff_ch + bc_bh - 1u) / bc_bh;
            }
            const uint32_t bpp = pixel_format_bpp(eff_fmt);
            if (bpp == 0u) return false;
            const uint64_t rb = static_cast<uint64_t>(eff_cw) * static_cast<uint64_t>(bpp);
            const uint64_t xoff = static_cast<uint64_t>(eff_ox) * static_cast<uint64_t>(bpp);
            if ((cp.buf_va & 3ULL) != 0ULL || (cp.tex_va & 3ULL) != 0ULL ||
                (xoff & 3ULL) != 0ULL || (rb & 3ULL) != 0ULL ||
                (cp.buf_bytes_per_row & 3u) != 0u || (cp.tex_bytes_per_row & 3u) != 0u) return false;
            const uint64_t bspan = (eff_ch > 1u) ? (static_cast<uint64_t>(eff_ch - 1u) * cp.buf_bytes_per_row + rb) : rb;
            const uint64_t tbase = cp.tex_va + static_cast<uint64_t>(eff_oy) * cp.tex_bytes_per_row + xoff;
            const uint64_t tspan = (eff_ch > 1u) ? (static_cast<uint64_t>(eff_ch - 1u) * cp.tex_bytes_per_row + rb) : rb;
            if (!((tbase >= cp.buf_va + bspan) || (cp.buf_va >= tbase + tspan))) return false;
            const bool contig = (eff_ch == 1u) || (cp.buf_bytes_per_row == rb && cp.tex_bytes_per_row == rb);
            const uint64_t cdw = (rb * static_cast<uint64_t>(eff_ch)) / 4ULL;
            const uint64_t rdw = rb / 4ULL;
            return (contig && cdw >= 8ULL) || (!contig && rdw >= 8ULL);
        }
        return false;
    };
    auto prev_in_cp_memcpy_run = [&](uint32_t idx) -> bool {
        if (sDisableBlitCoalesce) return false;
        for (uint32_t j = idx; j > 0u; --j) {
            const uint16_t op = commands[j - 1u].opcode;
            if (op == NM_CMD_NOP) continue;
            return is_cp_memcpy_blit_rec(commands[j - 1u]);
        }
        return false;
    };
    auto next_in_cp_memcpy_run = [&](uint32_t idx) -> bool {
        if (sDisableBlitCoalesce) return false;
        for (uint32_t j = idx + 1u; j < hdr.command_count; ++j) {
            const uint16_t op = commands[j].opcode;
            if (op == NM_CMD_NOP) continue;
            return is_cp_memcpy_blit_rec(commands[j]);
        }
        return false;
    };

    struct ProfDisarmGuard {
        ~ProfDisarmGuard() { t_prof.armed = false; }
    } prof_disarm_guard;
    if (t_prof.armed && hdr.command_count > 0u) {
        st = emit_prof_ts(writer, t_prof.batch_start_slot);
        if (st != NM_EMIT_OK) return st;
    }

    for (uint32_t ci = 0; ci < hdr.command_count; ++ci) {
        const auto &cmd = commands[ci];
        g_pm4_last_ci = ci;
        g_pm4_last_op = cmd.opcode;
        g_pm4_last_tag = "cmd";
        if (gmem_ccu_active && cmd.opcode != NM_CMD_BEGIN_PASS) {
            st = ensure_sysmem_ccu_mode();
            if (st != NM_EMIT_OK) return st;
        }
        const auto &cmd_relocs = relocs_by_cmd[ci];
        const uint32_t n_relocs = limits.skip_reloc_tables ? 0u : static_cast<uint32_t>(cmd_relocs.size());
        const uint32_t n_bos = limits.skip_reloc_tables ? 0u : (cmd.resource_count + n_relocs);

        auto attach_cmd_refs = [&]() -> NmEmitStatus {
            return attach_refs_for(ci);
        };

        const bool is_blit_op =
            (cmd.opcode >= NM_CMD_BLIT_FILL_BUFFER && cmd.opcode <= NM_CMD_BLIT_GENERATE_MIPMAPS);
        uint32_t prof_blit_start = UINT32_MAX;
        if (t_prof.armed && is_blit_op && t_prof.entries.size() < 512u) {
            st = emit_prof_ts(writer, prof_blit_start);
            if (st != NM_EMIT_OK) return st;
        }

        switch (cmd.opcode) {
            case NM_CMD_NOP: {
                st = writer.ensure_budget(2, 0, 0, 0);
                if (st != NM_EMIT_OK) return st;
                const uint32_t nop_word = 0;
                st = writer.emit_pkt7(CP_NOP, &nop_word, 1);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BEGIN_PASS: {
                const uint32_t pass_id = static_cast<uint32_t>(cmd.inline_args[0]);
                const bool unsplittable = (cmd.inline_args[1] != 0) ||
                                          ((cmd.flags & NM_CMD_FLAG_IN_UNSPLITTABLE_PASS) != 0);
                // inline_args[2] bit 0: framebuffer fetch; bit 1: visibilityResultType == Accumulate.
                // inline_args[3..4]: visibilityResultBuffer VA & byte length (0 when unused).
                const bool raster_order_feedback = (cmd.inline_args[2] & NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK) != 0ULL;
                const bool oq_vis_accum = (cmd.inline_args[2] & NM_BEGIN_PASS_FLAG_VISIBILITY_ACCUMULATE) != 0ULL;
                const uint64_t oq_vis_va = cmd.inline_args[3];
                const uint64_t oq_vis_bytes = cmd.inline_args[4];
                cur_pass_oq = PassOqState{};
                cur_pass_state = PassInnerState{};
                active_sysmem_resolve_mask = 0u;
                if (cmd.payload_bytes > 0) {
                    if (cmd.payload_bytes < sizeof(NmRenderPassBeginPayload)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmRenderPassBeginPayload rp{};
                    std::memcpy(&rp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(rp));
                    g_pm4_last_rp = rp;
                    g_pm4_has_rp = true;
                    g_pm4_last_tag = "begin_pass";
                    if (rp.color_count > 8u) {
                        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                    }

                    // Parse trailing resolve targets ordered by ascending color attachment index
                    // for all MRTs with NM_ATT_FLAG_HAS_RESOLVE_TARGET set (Layer 7 Multi-MRT 1..8).
                    NmRenderPassAttachmentDesc resolve_colors[8]{};
                    uint32_t resolve_mask = 0u;
                    uint32_t resolve_cursor = static_cast<uint32_t>(sizeof(NmRenderPassBeginPayload));
                    for (uint32_t i = 0; i < rp.color_count; ++i) {
                        if (rp.colors[i].pixel_format != NM_FMT_NONE &&
                            (rp.colors[i].flags & NM_ATT_FLAG_HAS_RESOLVE_TARGET) != 0u) {
                            if (cmd.payload_bytes < resolve_cursor + sizeof(NmRenderPassAttachmentDesc)) {
                                return NM_EMIT_ERR_INVALID_ARGUMENT;
                            }
                            std::memcpy(&resolve_colors[i],
                                        batch_bytes + hdr.payload_offset + cmd.payload_offset + resolve_cursor,
                                        sizeof(NmRenderPassAttachmentDesc));
                            resolve_cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                            resolve_mask |= (1u << i);
                        }
                    }
                    NmRenderPassAttachmentDesc sep_stencil{};
                    bool has_sep_stencil = false;
                    if (rp.has_depth_stencil &&
                        (rp.depth_stencil.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u) {
                        if (cmd.payload_bytes < resolve_cursor + sizeof(NmRenderPassAttachmentDesc)) {
                            return NM_EMIT_ERR_INVALID_ARGUMENT;
                        }
                        std::memcpy(&sep_stencil,
                                    batch_bytes + hdr.payload_offset + cmd.payload_offset + resolve_cursor,
                                    sizeof(NmRenderPassAttachmentDesc));
                        resolve_cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                        has_sep_stencil = true;
                    }
                    const NmRenderPassAttachmentDesc *sep_stencil_ptr =
                        has_sep_stencil ? &sep_stencil : nullptr;

                    // Pre-scan active occlusion query offsets ONLY when visibilityResultBuffer is bound
                    // (`oq_vis_va != 0`); passes without OQ skip this loop completely (zero overhead).
                    if (oq_vis_va != 0ULL) {
                        if ((oq_vis_va & 7ULL) != 0ULL) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        if (oq_vis_bytes < 8ULL || oq_vis_va > UINT64_MAX - oq_vis_bytes) {
                            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                        }
                        cur_pass_oq.vis_buf_va = oq_vis_va;
                        cur_pass_oq.vis_buf_size = oq_vis_bytes;
                        cur_pass_oq.vis_accumulate = oq_vis_accum;
                        for (uint32_t j = ci + 1u; j < hdr.command_count; ++j) {
                            const auto &oc = commands[j];
                            if (oc.opcode == NM_CMD_BEGIN_PASS) {
                                return NM_EMIT_ERR_INVALID_ARGUMENT;
                            }
                            if (oc.opcode == NM_CMD_END_PASS) {
                                if (static_cast<uint32_t>(oc.inline_args[0]) != pass_id) {
                                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                                }
                                break;
                            }
                            if (oc.opcode == NM_CMD_SET_VISIBILITY_RESULT) {
                                const uint32_t om = static_cast<uint32_t>(oc.inline_args[0] & 0xFFFFFFFFu);
                                const uint64_t ooff = oc.inline_args[1];
                                if (om > NM_VISIBILITY_RESULT_COUNTING) {
                                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                                }
                                if (om != NM_VISIBILITY_RESULT_DISABLED) {
                                    if ((ooff & 7ULL) != 0ULL) {
                                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                                    }
                                    if (ooff > oq_vis_bytes || oq_vis_bytes - ooff < 8ULL) {
                                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                                    }
                                    const int32_t ex = cur_pass_oq.find_slot(ooff);
                                    if (ex >= 0) {
                                        cur_pass_oq.slots[static_cast<size_t>(ex)].mode = om;
                                    } else {
                                        NmOqSlotDesc sd{};
                                        sd.offset = ooff;
                                        sd.mode = om;
                                        cur_pass_oq.slots.push_back(sd);
                                    }
                                }
                            }
                        }
                        if (!cur_pass_oq.slots.empty()) {
                            if (limits.oq_scratch_va == 0ULL) {
                                return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
                            }
                            if ((limits.oq_scratch_va & 31ULL) != 0ULL) {
                                return NM_EMIT_ERR_INVALID_ALIGNMENT;
                            }
                            const uint64_t need_oq_bytes =
                                static_cast<uint64_t>(cur_pass_oq.slots.size()) * 32ULL;
                            if (need_oq_bytes > static_cast<uint64_t>(limits.oq_scratch_bytes) ||
                                limits.oq_scratch_va > UINT64_MAX - need_oq_bytes) {
                                return NM_EMIT_ERR_OUT_OF_CAPACITY;
                            }
                        }
                    }

                    struct NmMsaaSysmemClearPrepassPlan {
                        bool needed = false;
                        NmRenderPassBeginPayload rp{};
                        bool has_sep_stencil = false;
                        NmRenderPassAttachmentDesc sep_stencil{};
                        NmA740GmemTilePlan tile_plan{};
                        uint32_t est_dwords = 0u;
                    };
                    auto plan_msaa_sysmem_clear_prepass =
                        [&limits, sep_stencil_ptr](const NmRenderPassBeginPayload &src_rp,
                                                   NmMsaaSysmemClearPrepassPlan *out) -> NmEmitStatus {
                        *out = NmMsaaSysmemClearPrepassPlan{};
                        if ((src_rp.sample_count ? src_rp.sample_count : 1u) <= 1u) {
                            return NM_EMIT_OK;
                        }
                        uint32_t cleared_atts = 0u;
                        out->rp = src_rp;
                        out->rp.render_mode = NM_RENDER_MODE_GMEM;
                        for (uint32_t i = 0; i < out->rp.color_count; ++i) {
                            auto &catt = out->rp.colors[i];
                            catt.flags &= ~NM_ATT_FLAG_HAS_RESOLVE_TARGET;
                            if (catt.pixel_format != NM_FMT_NONE &&
                                catt.load_action == NM_LOAD_ACTION_CLEAR) {
                                catt.store_action = NM_STORE_ACTION_STORE;
                                cleared_atts += 1u;
                                out->needed = true;
                            } else {
                                catt.load_action = NM_LOAD_ACTION_DONT_CARE;
                                catt.store_action = NM_STORE_ACTION_DONT_CARE;
                            }
                        }
                        if (out->rp.has_depth_stencil) {
                            auto &ds = out->rp.depth_stencil;
                            const bool is_s8 = (ds.pixel_format == NM_FMT_STENCIL8);
                            const bool has_sep = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                            const bool has_s =
                                is_s8 || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) || has_sep;
                            const bool d_clr = !is_s8 && (ds.load_action == NM_LOAD_ACTION_CLEAR);
                            const uint32_t s_load = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                ? ((ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) &
                                   NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                : ds.load_action;
                            const bool s_clr = has_s && (s_load == NM_LOAD_ACTION_CLEAR);
                            if (d_clr) {
                                ds.store_action = NM_STORE_ACTION_STORE;
                                cleared_atts += 1u;
                                out->needed = true;
                            } else {
                                ds.load_action = NM_LOAD_ACTION_DONT_CARE;
                                ds.store_action = NM_STORE_ACTION_DONT_CARE;
                            }
                            if (has_s) {
                                const uint32_t ns_load =
                                    s_clr ? NM_LOAD_ACTION_CLEAR : NM_LOAD_ACTION_DONT_CARE;
                                const uint32_t ns_store =
                                    s_clr ? NM_STORE_ACTION_STORE : NM_STORE_ACTION_DONT_CARE;
                                ds.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                                           ((ns_load & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                            << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                                           ((ns_store & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                            << NM_ATT_FLAG_STENCIL_STORE_SHIFT) |
                                           (has_sep ? NM_ATT_FLAG_HAS_SEPARATE_STENCIL : 0u);
                                if (has_sep && sep_stencil_ptr) {
                                    out->has_sep_stencil = true;
                                    out->sep_stencil = *sep_stencil_ptr;
                                    out->sep_stencil.load_action = static_cast<uint16_t>(ns_load);
                                    out->sep_stencil.store_action = static_cast<uint16_t>(ns_store);
                                }
                                if (s_clr) {
                                    cleared_atts += 1u;
                                    out->needed = true;
                                }
                            }
                        }
                        if (!out->needed) {
                            return NM_EMIT_OK;
                        }
                        const NmEmitStatus plan_st = nm_a740_plan_gmem_tiles_mrt_for_chip_ex(
                            limits.chip_id, &out->rp, nullptr, 0u,
                            out->has_sep_stencil ? &out->sep_stencil : nullptr, &out->tile_plan);
                        if (plan_st != NM_EMIT_OK) {
                            return plan_st;
                        }
                        const uint64_t per_att_dw =
                            ((src_rp.render_width % NM_A740_GMEM_ALIGN_W) != 0u ||
                             (src_rp.render_height % NM_A740_GMEM_ALIGN_H) != 0u)
                                ? 86ULL
                                : 56ULL;
                        const uint64_t pre_dw =
                            640ULL +
                            static_cast<uint64_t>(out->tile_plan.total_tiles) *
                                (64ULL + per_att_dw * static_cast<uint64_t>(cleared_atts)) +
                            128ULL;
                        if (pre_dw > limits.max_dwords_per_ib) {
                            return NM_EMIT_ERR_OUT_OF_CAPACITY;
                        }
                        out->est_dwords = static_cast<uint32_t>(pre_dw);
                        return NM_EMIT_OK;
                    };

                    auto can_fallback_to_sysmem = [&resolve_colors, resolve_mask, sep_stencil_ptr,
                                                   &plan_msaa_sysmem_clear_prepass](
                                                      const NmRenderPassBeginPayload &r) -> bool {
                        const uint32_t eff_samples = r.sample_count ? r.sample_count : 1u;
                        for (uint32_t i = 0; i < r.color_count; ++i) {
                            const auto &att = r.colors[i];
                            if (att.pixel_format == NM_FMT_NONE) continue;
                            if (att.va == 0 || (att.va & 0x3Fu) != 0 ||
                                att.stride_bytes == 0 || (att.stride_bytes & 0x3Fu) != 0) {
                                return false;
                            }
                            const bool wants_resolve =
                                (att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                                 att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
                            if (wants_resolve) {
                                if (eff_samples <= 1u || ((resolve_mask & (1u << i)) == 0u)) {
                                    return false;
                                }
                                const auto &res = resolve_colors[i];
                                if (res.va == 0 || (res.va & 0x3Fu) != 0 ||
                                    res.stride_bytes == 0 || (res.stride_bytes & 0x3Fu) != 0) {
                                    return false;
                                }
                            }
                        }
                        if (r.has_depth_stencil) {
                            const auto &ds = r.depth_stencil;
                            const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
                            const bool has_sep = ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                            const bool ds_embedded_stencil =
                                is_s8_only || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
                            // Contract 7 (#228.1 & #228.2 + Stage B Run #8): Sysmem supports TILE6_3/UBWC4
                            // D16/D32F and TILE6_3 STENCIL8 / DEPTH32_FLOAT_STENCIL8; MSAA clears use the
                            // shared empty-body GMEM Clear+Store pre-pass planner below.
                            if ((ds.pixel_format != NM_FMT_DEPTH32_FLOAT &&
                                 ds.pixel_format != NM_FMT_DEPTH16_UNORM &&
                                 ds.pixel_format != NM_FMT_STENCIL8 &&
                                 ds.pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                ds.layout == NM_LAYOUT_LINEAR ||
                                (ds_embedded_stencil && ds.layout == NM_LAYOUT_UBWC_4)) {
                                return false;
                            }
                            if (ds.va == 0 || (ds.va & 0x3Fu) != 0 ||
                                ds.stride_bytes == 0 || (ds.stride_bytes & 0x3Fu) != 0) {
                                return false;
                            }
                            if (ds_embedded_stencil &&
                                nm_a740_validate_tiled63_surface(
                                    ds.va, ds.size_bytes, 1u, ds.width, ds.height,
                                    ds.stride_bytes, ds.pixel_format, eff_samples, 1u, nullptr) != NM_EMIT_OK) {
                                return false;
                            }
                            if (has_sep) {
                                if (!sep_stencil_ptr || is_s8_only ||
                                    (sep_stencil_ptr->pixel_format != NM_FMT_STENCIL8 &&
                                     sep_stencil_ptr->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                    sep_stencil_ptr->layout != NM_LAYOUT_TILED_6_3 ||
                                    sep_stencil_ptr->va == 0 || (sep_stencil_ptr->va & 0x3Fu) != 0 ||
                                    sep_stencil_ptr->stride_bytes == 0 || (sep_stencil_ptr->stride_bytes & 0x3Fu) != 0 ||
                                    nm_a740_validate_tiled63_surface(
                                        sep_stencil_ptr->va, sep_stencil_ptr->size_bytes, 1u,
                                        sep_stencil_ptr->width, sep_stencil_ptr->height,
                                        sep_stencil_ptr->stride_bytes, sep_stencil_ptr->pixel_format,
                                        eff_samples, 1u, nullptr) != NM_EMIT_OK) {
                                    return false;
                                }
                            }
                        }
                        NmMsaaSysmemClearPrepassPlan pre{};
                        if (plan_msaa_sysmem_clear_prepass(r, &pre) != NM_EMIT_OK) {
                            return false;
                        }
                        return true;
                    };

                    NmA740GmemTilePlan plan{};
                    uint32_t gmem_end_ci = hdr.command_count;
                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        // Phase 3 Layer 2/5/7: A740 GMEM Binning & Resolve multi-tile pass (1..8 MRTs,
                        // MSAA 2x/4x with BLIT_EVENT_STORE fast resolve OR Mesa store_cp_blit)!
                        st = nm_a740_plan_gmem_tiles_mrt_for_chip_ex(
                            limits.chip_id, &rp, resolve_colors, resolve_mask, sep_stencil_ptr, &plan);
                        if (st == NM_EMIT_ERR_UNSUPPORTED_FEATURE && can_fallback_to_sysmem(rp)) {
                            // E.g. 8-MRT GMEM block budget exceeded -> cleanly use Sysmem if legal.
                            rp.render_mode = NM_RENDER_MODE_SYSMEM;
                        } else if (st != NM_EMIT_OK) {
                            return st;
                        }
                    }

                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        // Locate matching NM_CMD_END_PASS.
                        for (uint32_t j = ci + 1u; j < hdr.command_count; ++j) {
                            if (commands[j].opcode == NM_CMD_BEGIN_PASS) {
                                return NM_EMIT_ERR_INVALID_ARGUMENT;
                            }
                            if (commands[j].opcode == NM_CMD_END_PASS) {
                                if (static_cast<uint32_t>(commands[j].inline_args[0]) != pass_id) {
                                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                                }
                                gmem_end_ci = j;
                                break;
                            }
                        }
                        if (gmem_end_ci >= hdr.command_count) {
                            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
                        }

                        // Zero-draw multi-tile GMEM no-op render pass elision (after tile planning &
                        // validation): a multi-tile GMEM pass with no draws, no clear, no resolve,
                        // no visibility query, and no in-pass barrier/fence/visibility command only
                        // loads and stores identical pixels across tiles (e.g. Cyberpunk 2077's
                        // `1024x1024 mrt=3 tiles=4 draws=0 c0=LIN/LS ds=TILED/LS`, ~0.78 ms/frame).
                        // Opt out with NATIVE_METAL_DISABLE_EMPTY_PASS_ELIDE=1.
                        {
                            static const bool sDisableEmptyPassElide = []() {
                                const char *e = getenv("NATIVE_METAL_DISABLE_EMPTY_PASS_ELIDE");
                                return e && e[0] != '\0' && e[0] != '0';
                            }();
                            if (!sDisableEmptyPassElide && plan.total_tiles > 1u &&
                                cur_pass_oq.slots.empty() && oq_vis_va == 0ULL &&
                                !raster_order_feedback && resolve_mask == 0u) {
                                const auto att_noop = [](uint32_t l, uint32_t s) -> bool {
                                    if (s == NM_STORE_ACTION_DONT_CARE) return true;
                                    return (l == NM_LOAD_ACTION_LOAD && s == NM_STORE_ACTION_STORE);
                                };
                                bool elide = true;
                                for (uint32_t k = 0; k < rp.color_count && elide; ++k) {
                                    const auto &att = rp.colors[k];
                                    if (att.pixel_format == NM_FMT_NONE) continue;
                                    if (!att_noop(att.load_action, att.store_action) ||
                                        (att.flags & NM_ATT_FLAG_HAS_RESOLVE_TARGET) != 0u) {
                                        elide = false;
                                    }
                                }
                                if (elide && rp.has_depth_stencil) {
                                    const auto &ds = rp.depth_stencil;
                                    if (!att_noop(ds.load_action, ds.store_action)) {
                                        elide = false;
                                    }
                                    if ((ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u) {
                                        const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) &
                                                            NM_ATT_FLAG_STENCIL_LOAD_MASK;
                                        const uint32_t ss = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) &
                                                            NM_ATT_FLAG_STENCIL_STORE_MASK;
                                        if (!att_noop(sl, ss)) elide = false;
                                    }
                                }
                                if (elide && has_sep_stencil &&
                                    !att_noop(sep_stencil.load_action, sep_stencil.store_action)) {
                                    elide = false;
                                }
                                for (uint32_t j = ci + 1u; elide && j < gmem_end_ci; ++j) {
                                    switch (commands[j].opcode) {
                                        case NM_CMD_NOP:
                                        case NM_CMD_BIND_RENDER_PIPELINE:
                                        case NM_CMD_SET_VIEWPORT_SCISSOR:
                                        case NM_CMD_SET_VERTEX_BUFFERS:
                                        case NM_CMD_SET_DEPTH_STENCIL_STATE:
                                        case NM_CMD_SET_DEPTH_BIAS:
                                        case NM_CMD_SET_BLEND_COLOR:
                                        case NM_CMD_SET_GRAPHICS_CONSTANTS:
                                        case NM_CMD_SET_GRAPHICS_BINDLESS:
                                        case NM_CMD_SET_SHADER_UBO:
                                        case NM_CMD_SET_FS_PREFETCH:
                                            break;
                                        default:
                                            elide = false;
                                            break;
                                    }
                                }
                                if (elide) {
                                    const uint64_t n_elided =
                                        g_pm4_empty_pass_elided.fetch_add(1u, std::memory_order_relaxed) + 1u;
                                    if (n_elided == 1u || (n_elided % 20000u) == 0u) {
                                        std::fprintf(stderr,
                                                     "[NM-V2 pid=%d] empty-pass elide: elided=%llu last=%ux%u mrt=%u tiles=%u ds=%u\n",
                                                     static_cast<int>(::getpid()),
                                                     static_cast<unsigned long long>(n_elided),
                                                     rp.render_width, rp.render_height, rp.color_count,
                                                     plan.total_tiles, rp.has_depth_stencil ? 1u : 0u);
                                    }
                                    ci = gmem_end_ci;
                                    break;
                                }
                            }
                        }

                        // Pre-VSC early SYSMEM short-circuit (BEFORE recording GMEM preamble/body
                        // scratch IBs or O(N^2) BO dedup): without HW VSC tile-visibility culling,
                        // keep 1-tile TILED/UBWC, tight-scissored, MSAA, memoryless/transient, and
                        // FB-fetch passes in GMEM, while routing multi-tile (>4) persistent color,
                        // all-TILE6_3 multi-tile, heavy multi-tile 3D depth (>=16 draws), multi-tile
                        // HDR float, and A750 / NATIVE_METAL_PREFER_SYSMEM_1X=1 passes directly to SYSMEM.
                        static const bool sPreferGmemTiled1xEarly = []() {
                            const char *e = getenv("NATIVE_METAL_PREFER_GMEM_1X");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        const bool a740_prefer_sysmem_1x =
                            (limits.chip_id == NM_ADRENO740_CHIP_ID) &&
                            a740_prefer_sysmem_1x_active(limits.lrz_tracker != nullptr);
                        if (!sPreferGmemTiled1xEarly &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !raster_order_feedback &&
                            can_fallback_to_sysmem(rp)) {
                            const bool is_a750_chip = (limits.chip_id == NM_ADRENO750_CHIP_ID);
                            bool has_fb_fetch = (scan_pass_fb_fetch_mask(ci, gmem_end_ci) != 0u);
                            bool has_scissor_cmd = false;
                            bool early_has_pipe_bind = false;
                            uint32_t early_draw_count = 0u;
                            for (uint32_t j = ci + 1u; j < gmem_end_ci; ++j) {
                                const uint32_t op = commands[j].opcode;
                                if (op == NM_CMD_BARRIER && commands[j].inline_args[0] == 1ULL && commands[j].inline_args[1] == 0ULL) {
                                    has_fb_fetch = true;
                                    break;
                                }
                                if (op == NM_CMD_SET_VIEWPORT_SCISSOR) {
                                    has_scissor_cmd = true;
                                }
                                if (op == NM_CMD_BIND_RENDER_PIPELINE) {
                                    early_has_pipe_bind = true;
                                }
                                if (op == NM_CMD_DRAW_PRIMITIVES ||
                                    op == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                                    op == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                    op == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                    ++early_draw_count;
                                }
                            }
                            if (!has_fb_fetch) {
                                bool any_att = false;
                                bool all_persistent_tiled63 = true;
                                bool any_persistent_color = false;
                                bool has_transient_color = false;
                                bool has_transient_ds_backed = false;
                                bool has_memoryless_ds = false;
                                bool has_transient_att = false;
                                bool has_tiled_or_ubwc = false;
                                bool has_hdr_float_color = false;
                                bool any_load = false;
                                bool any_clear = false;
                                for (uint32_t k = 0; k < rp.color_count; ++k) {
                                    const auto &att = rp.colors[k];
                                    if (att.pixel_format == NM_FMT_NONE) continue;
                                    any_att = true;
                                    const bool has_io = (att.load_action == NM_LOAD_ACTION_LOAD) ||
                                                        (att.store_action == NM_STORE_ACTION_STORE);
                                    if (!has_io) {
                                        has_transient_att = true;
                                        has_transient_color = true;
                                    }
                                    if (has_io && att.va != 0ULL) any_persistent_color = true;
                                    if (att.load_action == NM_LOAD_ACTION_LOAD) any_load = true;
                                    if (att.load_action == NM_LOAD_ACTION_CLEAR) any_clear = true;
                                    if (att.layout == NM_LAYOUT_TILED_6_3 ||
                                        att.layout == NM_LAYOUT_UBWC_4) {
                                        has_tiled_or_ubwc = true;
                                    }
                                    if (att.pixel_format == NM_FMT_RGBA16_FLOAT ||
                                        att.pixel_format == NM_FMT_RG11B10_FLOAT ||
                                        att.pixel_format == NM_FMT_RGBA32_FLOAT ||
                                        att.pixel_format == NM_FMT_RG16_FLOAT ||
                                        att.pixel_format == NM_FMT_R16_FLOAT ||
                                        att.pixel_format == NM_FMT_RG32_FLOAT ||
                                        att.pixel_format == NM_FMT_R32_FLOAT) {
                                        has_hdr_float_color = true;
                                    }
                                    if (att.layout != NM_LAYOUT_TILED_6_3 || !has_io || att.va == 0ULL) {
                                        all_persistent_tiled63 = false;
                                    }
                                }
                                if (rp.has_depth_stencil) {
                                    const auto &ds = rp.depth_stencil;
                                    any_att = true;
                                    bool has_io = (ds.load_action == NM_LOAD_ACTION_LOAD) ||
                                                  (ds.store_action == NM_STORE_ACTION_STORE);
                                    if (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) {
                                        const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u;
                                        const uint32_t ss = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u;
                                        if (sl == NM_LOAD_ACTION_LOAD || ss == NM_STORE_ACTION_STORE) has_io = true;
                                        if (sl == NM_LOAD_ACTION_LOAD) any_load = true;
                                    }
                                    if (!has_io) {
                                        has_transient_att = true;
                                        if (ds.va != 0ULL) {
                                            has_transient_ds_backed = true;
                                        } else {
                                            has_memoryless_ds = true;
                                        }
                                    }
                                    if (ds.load_action == NM_LOAD_ACTION_LOAD) any_load = true;
                                    if (ds.layout != NM_LAYOUT_TILED_6_3 || !has_io || ds.va == 0ULL) {
                                        all_persistent_tiled63 = false;
                                    }
                                    if (has_sep_stencil) {
                                        if (sep_stencil.va == 0ULL) {
                                            has_memoryless_ds = true;
                                            has_transient_att = true;
                                        }
                                        if (sep_stencil.layout != NM_LAYOUT_TILED_6_3 || sep_stencil.va == 0ULL) {
                                            all_persistent_tiled63 = false;
                                        }
                                    }
                                }
                                if (!has_tiled_or_ubwc && rp.has_depth_stencil &&
                                    (rp.depth_stencil.layout == NM_LAYOUT_TILED_6_3 ||
                                     rp.depth_stencil.layout == NM_LAYOUT_UBWC_4)) {
                                    has_tiled_or_ubwc = true;
                                }
                                all_persistent_tiled63 = any_att && all_persistent_tiled63 && !has_scissor_cmd && (plan.total_tiles > 1u);
                                (void)any_load;
                                bool has_indirect_draw = false;
                                for (uint32_t j = ci + 1u; j < gmem_end_ci; ++j) {
                                    const uint16_t op = commands[j].opcode;
                                    if (op == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                        op == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                        has_indirect_draw = true;
                                        break;
                                    }
                                }
                                const bool has_transient_depth =
                                    rp.has_depth_stencil &&
                                    rp.depth_stencil.load_action != NM_LOAD_ACTION_LOAD &&
                                    rp.depth_stencil.store_action == NM_STORE_ACTION_DONT_CARE;
                                static const bool sDisableA750VscGmem = []() {
                                    const char *e = getenv("NATIVE_METAL_DISABLE_A750_VSC_GMEM");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                // v174 A750 Smart GMEM+HW-VSC Policy (mirrors Android Qualcomm Vulkan / Turnip):
                                // 1. Keep multi-draw 3D passes (UBWC4/TILED6_3 G-buffer, lighting, shadow, UI)
                                //    in on-chip 3 MiB GMEM + HW-VSC + LRZ (~40-55% less LPDDR5X traffic).
                                // 2. Keep cleared non-loaded UBWC4/TILED6_3 passes (even 1..3 draws, e.g. HDR
                                //    MRT=2 lighting/post targets) in GMEM so clears stay on-chip (zero DDR clear
                                //    writes, single compressed UBWC store — verified -2.6 GB/s & -0.2 ms!).
                                //    Keep LINEAR unpadded surfaces (e.g. WindowServer 3000x2120 stride=12000 < 12032)
                                //    in SYSMEM so they never hit slow per-tile A2D store_cp_blit.
                                bool has_stored_linear_color = false;
                                for (uint32_t k = 0; k < rp.color_count; ++k) {
                                    const auto &att = rp.colors[k];
                                    if (att.pixel_format == NM_FMT_NONE) continue;
                                    if (att.layout == NM_LAYOUT_LINEAR &&
                                        att.store_action == NM_STORE_ACTION_STORE &&
                                        att.va != 0ULL) {
                                        has_stored_linear_color = true;
                                        break;
                                    }
                                }
                                const bool a750_gmem_clear_ubwc =
                                    is_a750_chip && !sDisableA750VscGmem &&
                                    has_tiled_or_ubwc && any_clear && !any_load &&
                                    !has_indirect_draw && early_draw_count <= 2048u;
                                // Wave 1 P2-1: Opt-in A740 Clear+Store UBWC4/TILED6_3 GMEM path
                                // (default OFF via NATIVE_METAL_ENABLE_A740_GMEM_CLEAR_UBWC=0 so Wave 0
                                // baseline stays bit-identical and Wave 1 A/B runs with zero rebuild).
                                // Restricted to <=4 tiles or <=8 draws with no stored LINEAR color targets
                                // so non-VSC A740 avoids N*tiles replay blowup and slow LINEAR store_cp_blit.
                                const bool a740_gmem_clear_ubwc =
                                    (limits.chip_id == NM_ADRENO740_CHIP_ID) &&
                                    a740_gmem_clear_ubwc_enabled() &&
                                    has_tiled_or_ubwc && !has_stored_linear_color &&
                                    any_clear && !any_load && !has_indirect_draw &&
                                    ((plan.total_tiles <= 4u && early_draw_count <= 2048u) ||
                                     (early_draw_count <= 8u));
                                const bool keep_a750_vsc_transient =
                                    a750_gmem_clear_ubwc ||
                                    a740_gmem_clear_ubwc ||
                                    (!hw_vsc_disabled(limits.chip_id) &&
                                     vsc_gmem_tiled_1x_enabled() &&
                                     limits.vsc_bo_va != 0ULL &&
                                     limits.vsc_bo_bytes >= NM_A740_VSC_MIN_BO_BYTES &&
                                     !has_indirect_draw &&
                                     early_draw_count <= 2048u &&
                                     ((plan.total_tiles >= 2u && has_transient_depth &&
                                       early_draw_count >= 4u && early_draw_count <= 512u) ||
                                      (is_a750_chip && !sDisableA750VscGmem &&
                                       ((plan.total_tiles >= 3u && early_draw_count >= 4u) ||
                                        (plan.total_tiles == 2u && early_draw_count >= 8u) ||
                                        (plan.total_tiles == 1u && early_draw_count >= 8u)))));
                                const bool multi_tile_heavy =
                                    !has_scissor_cmd && (plan.total_tiles > 4u) &&
                                    any_persistent_color && !has_transient_att &&
                                    (early_draw_count >= 4u);
                                // Goal 5 (#169 P2): heavy 3D chunk passes (e.g. Minecraft) use Clear+DontCare
                                // backed depth with >=32 draws across >4 tiles; pre-VSC GMEM replays every draw
                                // per tile, whereas SYSMEM + 3 MiB CCU + HW LRZ avoids N*tiles amplification.
                                const bool heavy_3d_transient_ds =
                                    !has_scissor_cmd && (plan.total_tiles > 4u) &&
                                    any_persistent_color && !has_transient_color &&
                                    has_transient_ds_backed && !has_memoryless_ds &&
                                    (early_draw_count >= 32u);
                                // Upstream PR #64: early-demote multi-tile 3D depth passes (>=16 draws) and
                                // multi-tile HDR float passes on A740 (when persistent, non-scissored, non-memoryless).
                                const bool a740_hdr_or_heavy_depth =
                                    !is_a750_chip && !has_scissor_cmd && (plan.total_tiles > 1u) &&
                                    any_persistent_color && !has_transient_color && !has_memoryless_ds &&
                                    ((rp.has_depth_stencil && early_draw_count >= 16u) ||
                                     has_hdr_float_color);
                                // R6 pre-VSC A740 high-tile demotion: without HW VSC tile culling,
                                // 1x non-FB-fetch passes over >4 tiles with persistent color and no
                                // memoryless/transient color attachment run faster in SYSMEM + 3 MiB CCU
                                // than replaying across 5..30+ GMEM tiles (closes R5 barrier-hoist gap).
                                const bool a740_high_tile_color_early =
                                    limits.chip_id == NM_ADRENO740_CHIP_ID &&
                                    !has_scissor_cmd && (plan.total_tiles > 4u) &&
                                    (early_draw_count >= 1u) &&
                                    any_persistent_color && !has_transient_color &&
                                    !has_memoryless_ds;
                                // Zero-draw multi-tile passes that store a LINEAR color target (e.g. clear-only
                                // `1024x1024 mrt=3 tiles=4 draws=0 c0=LIN/S` passes that survive empty-pass
                                // elision) do nothing but clear+store: on A740 the per-tile LINEAR store_cp_blit
                                // is slower than a single SYSMEM A2D clear of the whole surface.
                                // Opt out with NATIVE_METAL_DISABLE_ZERO_DRAW_SYSMEM=1.
                                static const bool sDisableZeroDrawSysmem = []() {
                                    const char *e = getenv("NATIVE_METAL_DISABLE_ZERO_DRAW_SYSMEM");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                const bool a740_zero_draw_linear_multi_tile =
                                    limits.chip_id == NM_ADRENO740_CHIP_ID && !sDisableZeroDrawSysmem &&
                                    early_draw_count == 0u && plan.total_tiles > 1u &&
                                    has_stored_linear_color;
                                // Pre-VSC A740 1..4-tile 3D/HDR/MRT/0-draw SYSMEM routing:
                                // Empirically verified on A740 (Cyberpunk 2077 512x384 / 1024x768):
                                // - Routes 1-tile depth pre-pass & G-buffer passes to SYSMEM so cross-pass
                                //   SYS+LRZ persists across Depth Pre-Pass -> G-Buffer -> Lighting;
                                // - Avoids GMEM DDR<->GMEM UBWC decompression/recompression + CCU switch on
                                //   1-tile HDR float lighting & 0-draw clear passes (fits in 3 MiB CCU);
                                // - Strictly keeps 2D/Desktop single-RT BGRA8/RGBA8 passes (mrt==1, no DS,
                                //   non-HDR, draws>=1) in GMEM. Opt out via NATIVE_METAL_DISABLE_A740_3D_SYSMEM_1X=1.
                                const bool a740_3d_sysmem_1x =
                                    (limits.chip_id == NM_ADRENO740_CHIP_ID) &&
                                    a740_3d_sysmem_1x_enabled() &&
                                    (limits.lrz_tracker != nullptr) &&
                                    (plan.total_tiles <= 4u) &&
                                    !has_transient_color && !has_memoryless_ds &&
                                    (!has_transient_att || has_hdr_float_color) &&
                                    ((rp.has_depth_stencil && rp.depth_stencil.va != 0ULL) ||
                                     has_hdr_float_color ||
                                     (rp.color_count >= 2u && has_tiled_or_ubwc) ||
                                     (early_draw_count == 0u && !early_has_pipe_bind &&
                                      (rp.color_count >= 2u || rp.has_depth_stencil ||
                                       has_tiled_or_ubwc || has_stored_linear_color)));
                                if ((is_a750_chip || a740_prefer_sysmem_1x) &&
                                    !keep_a750_vsc_transient &&
                                    (has_tiled_or_ubwc || plan.total_tiles > 1u)) {
                                    rp.render_mode = NM_RENDER_MODE_SYSMEM;
                                } else if (!keep_a750_vsc_transient &&
                                           (all_persistent_tiled63 || multi_tile_heavy ||
                                            heavy_3d_transient_ds || a740_hdr_or_heavy_depth ||
                                            a740_high_tile_color_early ||
                                            a740_zero_draw_linear_multi_tile ||
                                            a740_3d_sysmem_1x)) {
                                    if (a740_high_tile_color_early &&
                                        !(all_persistent_tiled63 || multi_tile_heavy ||
                                          heavy_3d_transient_ds || a740_hdr_or_heavy_depth)) {
                                        batch_a740_high_tile_demoted += 1ULL;
                                    }
                                    rp.render_mode = NM_RENDER_MODE_SYSMEM;
                                }
                            }
                        }
                    }

                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        const uint32_t end_ci = gmem_end_ci;

                        // Record preamble and inner draw body once into bounded scratch IbWriters.
                        IbLimits scratch_lim = limits;
                        scratch_lim.max_segments = 1;
                        scratch_lim.emit_ib1_preamble = false;

                        // R16-4: Reuse thread-local SegmentedBatch scratch for GMEM preamble &
                        // draw body (zero per-pass operator new/delete; trimmed if > 262144 words).
                        static thread_local SegmentedBatch tls_gmem_preamble_batch;
                        static thread_local SegmentedBatch tls_gmem_body_batch;
                        static thread_local std::vector<uint32_t> tls_body_fb_load_offsets;
                        if (tls_gmem_preamble_batch.words.capacity() > 65536u) {
                            std::vector<uint32_t>().swap(tls_gmem_preamble_batch.words);
                        }
                        if (tls_gmem_body_batch.words.capacity() > 262144u) {
                            std::vector<uint32_t>().swap(tls_gmem_body_batch.words);
                        }
                        IbWriter preamble_scratch(scratch_lim, std::move(tls_gmem_preamble_batch));
                        st = preamble_scratch.ensure_budget(640, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (st != NM_EMIT_OK) return st;
                        st = emit_gmem_pass_preamble(preamble_scratch, rp, plan, false, false, sep_stencil_ptr);
                        if (st != NM_EMIT_OK) return st;
                        st = preamble_scratch.finish(tls_gmem_preamble_batch);
                        if (st != NM_EMIT_OK) return st;
                        SegmentedBatch &preamble_batch = tls_gmem_preamble_batch;

                        IbWriter body_scratch(scratch_lim, std::move(tls_gmem_body_batch));
                        st = body_scratch.ensure_budget(
                            scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                            0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                        if (st != NM_EMIT_OK) return st;
                        st = body_scratch.begin_pass(pass_id, true);
                        if (st != NM_EMIT_OK) return st;
                        // Body word offsets right after each framebuffer-fetch pipeline bind
                        // (SB6_FS_TEX reload points for the tile loop).
                        tls_body_fb_load_offsets.clear();
                        std::vector<uint32_t> &body_fb_load_offsets = tls_body_fb_load_offsets;
                        PassInnerState gmem_pstate{};
                        gmem_pstate.rt_w = rp.render_width;
                        gmem_pstate.rt_h = rp.render_height;
                        gmem_pstate.ds_is_s8_only =
                            rp.has_depth_stencil && (rp.depth_stencil.pixel_format == NM_FMT_STENCIL8);
                        gmem_pstate.has_depth_plane =
                            rp.has_depth_stencil && !gmem_pstate.ds_is_s8_only;
                        gmem_pstate.fb_load_offsets = &body_fb_load_offsets;
                        gmem_pstate.has_stencil_plane =
                            rp.has_depth_stencil &&
                            (rp.depth_stencil.pixel_format == NM_FMT_STENCIL8 ||
                             rp.depth_stencil.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
                             has_sep_stencil);
                        gmem_pstate.color_count = rp.color_count;
                        gmem_pstate.fb_load_offsets = &body_fb_load_offsets;
                        // v163 GMEM+VSC Hardware LRZ eligibility check (read-only peek into lrz_tracker;
                        // actual tracker mutation happens only after committing to GMEM).
                        static const bool sDisableLrzGmem = []() {
                            const char *e1 = getenv("NATIVE_METAL_DISABLE_LRZ");
                            const char *e2 = getenv("NATIVE_METAL_DISABLE_GMEM_LRZ");
                            return (e1 && e1[0] != '\0' && e1[0] != '0') ||
                                   (e2 && e2[0] != '\0' && e2[0] != '0');
                        }();
                        static const bool sDisableCrossPassLrzGmem = []() {
                            const char *e = getenv("NATIVE_METAL_DISABLE_CROSS_PASS_LRZ");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        bool gmem_lrz_eligible = false;
                        bool gmem_lrz_is_reuse = false;
                        int32_t gmem_lrz_reuse_slot = -1;
                        uint8_t gmem_lrz_init_prev_dir = 0u;
                        if (!sDisableLrzGmem &&
                            !raster_order_feedback &&
                            (rp.sample_count <= 1u) &&
                            (rp.reserved <= 1u) &&
                            plan.total_tiles >= 2u &&
                            !hw_vsc_disabled(limits.chip_id) &&
                            limits.vsc_bo_va != 0ULL &&
                            limits.vsc_bo_bytes >= NM_A740_VSC_MIN_BO_BYTES &&
                            limits.lrz_tracker &&
                            limits.lrz_tracker->slot_bytes >= 0x2000u &&
                            rp.has_depth_stencil &&
                            rp.depth_stencil.va != 0ULL &&
                            rp.depth_stencil.pixel_format != NM_FMT_STENCIL8 &&
                            scan_pass_fb_fetch_mask(ci, end_ci) == 0u) {
                            const auto &ds = rp.depth_stencil;
                            if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                                gmem_lrz_eligible = true;
                            } else if (ds.load_action == NM_LOAD_ACTION_LOAD &&
                                       !sDisableCrossPassLrzGmem &&
                                       (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u) {
                                for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                    const auto &s = limits.lrz_tracker->slots[si];
                                    if (s.valid && s.depth_va == ds.va &&
                                        s.width == rp.render_width && s.height == rp.render_height &&
                                        lrz_depth_formats_compatible(s.pixel_format, ds.pixel_format)) {
                                        gmem_lrz_eligible = true;
                                        gmem_lrz_is_reuse = true;
                                        gmem_lrz_reuse_slot = static_cast<int32_t>(si);
                                        gmem_lrz_init_prev_dir = s.prev_dir;
                                        break;
                                    }
                                }
                            }
                        }
                        if (gmem_lrz_eligible) {
                            gmem_pstate.lrz.active = true;
                            gmem_pstate.lrz.valid = true;
                            gmem_pstate.lrz.dirty = true;
                            gmem_pstate.lrz.disable_write_for_rp = true;
                            gmem_pstate.lrz.prev_dir = gmem_lrz_init_prev_dir;
                        }
                        std::vector<NmOqSlotDesc> gmem_oq_slots = cur_pass_oq.slots;
                        if (!gmem_oq_slots.empty()) {
                            gmem_pstate.oq_vis_buf_va = cur_pass_oq.vis_buf_va;
                            gmem_pstate.oq_vis_buf_size = cur_pass_oq.vis_buf_size;
                            gmem_pstate.oq_scratch_va = limits.oq_scratch_va;
                            gmem_pstate.oq_slots = &gmem_oq_slots;
                        }
                        // Hoist leading WAIT_FENCE (before first draw/barrier) and trailing SIGNAL_FENCE
                        // (after last draw/barrier) out of GMEM per-tile body replay so they execute once
                        // around GMEM load/store instead of stalling every tile.
                        uint32_t first_work_ci = end_ci;
                        uint32_t last_work_ci = ci;
                        for (uint32_t j = ci + 1u; j < end_ci; ++j) {
                            const uint16_t op = commands[j].opcode;
                            if (op == NM_CMD_DRAW_PRIMITIVES ||
                                op == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                                op == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                op == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT ||
                                op == NM_CMD_BARRIER ||
                                op == NM_CMD_WRITE_TIMESTAMP) {
                                if (first_work_ci == end_ci) first_work_ci = j;
                                last_work_ci = j;
                            }
                        }
                        bool gmem_hoisted_wait_fence = false;
                        bool gmem_hoisted_signal_fence = false;
                        for (uint32_t j = ci + 1u; j < end_ci; ++j) {
                            const uint16_t op = commands[j].opcode;
                            if (op == NM_CMD_WAIT_FENCE && commands[j].inline_args[0] == 0ULL &&
                                j < first_work_ci) {
                                gmem_hoisted_wait_fence = true;
                                continue;
                            }
                            if (op == NM_CMD_SIGNAL_FENCE && commands[j].inline_args[0] == 0ULL &&
                                j > last_work_ci) {
                                gmem_hoisted_signal_fence = true;
                                continue;
                            }
                            st = emit_render_pass_inner_cmd(body_scratch, j, true, gmem_pstate);
                            if (st != NM_EMIT_OK) return st;
                        }
                        if (gmem_pstate.oq_hw_open && gmem_pstate.oq_slot_idx >= 0) {
                            const uint64_t close_va = limits.oq_scratch_va +
                                static_cast<uint64_t>(gmem_pstate.oq_slot_idx) * 32ULL;
                            st = emit_oq_end(body_scratch, close_va);
                            if (st != NM_EMIT_OK) return st;
                            gmem_pstate.oq_hw_open = false;
                        }
                        // Whether the recorded body so far leaves an SDS draw-state group enabled.
                        bool body_sds_active = (gmem_pstate.last_sds_va != 0ULL);
                        st = body_scratch.end_pass(pass_id);
                        if (st != NM_EMIT_OK) return st;
                        st = body_scratch.finish(tls_gmem_body_batch);
                        if (st != NM_EMIT_OK) return st;
                        SegmentedBatch &body_batch = tls_gmem_body_batch;

                        // Deduplicate BO refs & sum relocs across [ci .. end_ci] for exact budgeting.
                        PassTokenList unique_bos;
                        uint32_t total_pass_relocs = 0u;
                        auto note_bo = [&](const NmResourceToken &tok) { unique_bos.add(tok); };
                        for (uint32_t j = ci; j <= end_ci; ++j) {
                            const auto &c = commands[j];
                            for (uint32_t r = 0; r < c.resource_count; ++r) {
                                note_bo(resources[c.resource_start + r].token);
                            }
                            for (const auto &rel : relocs_by_cmd[j]) {
                                note_bo(resources[rel.resource_index].token);
                                total_pass_relocs += 1u;
                            }
                        }
                        if (!cur_pass_oq.slots.empty() && limits.oq_scratch_token.id != 0u) {
                            note_bo(limits.oq_scratch_token);
                        }

                        // Exact dynamic-state categories mutated inside the GMEM pass body (across all
                        // fused spans) that MUST be reset to Metal defaults before replaying body_batch
                        // on tiles k >= 1 (Tile 0 is already covered by NM_DYN_RESET_ALL in preamble).
                        auto compute_tile_reset_mask = [&](const std::vector<std::pair<uint32_t, uint32_t>> &spans,
                                                           const std::pair<uint32_t, uint32_t> *extra_span) -> uint32_t {
                            uint32_t mask = 0u;
                            bool any_vp = false;
                            bool vp0_before_first_draw = false;
                            bool seen_first_draw = false;
                            auto scan_span = [&](uint32_t b_ci, uint32_t e_ci, bool is_first_span) {
                                for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                    const auto &c = commands[j];
                                    switch (c.opcode) {
                                        case NM_CMD_SET_DEPTH_STENCIL_STATE:
                                            mask |= NM_DYN_RESET_DEPTH_STENCIL;
                                            break;
                                        case NM_CMD_SET_BLEND_COLOR:
                                            mask |= NM_DYN_RESET_BLEND_COLOR;
                                            break;
                                        case NM_CMD_SET_DEPTH_BIAS:
                                            mask |= NM_DYN_RESET_DEPTH_BIAS;
                                            break;
                                        case NM_CMD_SET_FS_PREFETCH:
                                            mask |= NM_DYN_RESET_FS_PREFETCH;
                                            break;
                                        case NM_CMD_SET_VIEWPORT_SCISSOR: {
                                            any_vp = true;
                                            if (is_first_span && !seen_first_draw &&
                                                c.payload_bytes >= sizeof(NmViewportScissorPayload)) {
                                                const uint32_t n_vp =
                                                    c.payload_bytes / static_cast<uint32_t>(sizeof(NmViewportScissorPayload));
                                                for (uint32_t vi = 0u; vi < n_vp; ++vi) {
                                                    NmViewportScissorPayload vp{};
                                                    std::memcpy(
                                                        &vp,
                                                        batch_bytes + hdr.payload_offset + c.payload_offset +
                                                            vi * sizeof(NmViewportScissorPayload),
                                                        sizeof(vp));
                                                    if (vp.viewport_index == 0u) {
                                                        vp0_before_first_draw = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            break;
                                        }
                                        case NM_CMD_DRAW_PRIMITIVES:
                                        case NM_CMD_DRAW_INDEXED_PRIMITIVES:
                                        case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
                                        case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                                            seen_first_draw = true;
                                            break;
                                        default:
                                            break;
                                    }
                                }
                            };
                            for (size_t si = 0; si < spans.size(); ++si) {
                                scan_span(spans[si].first, spans[si].second, si == 0u);
                            }
                            if (extra_span) {
                                scan_span(extra_span->first, extra_span->second, spans.empty());
                            }
                            if (any_vp && !vp0_before_first_draw) {
                                mask |= NM_DYN_RESET_VIEWPORT;
                            }
                            return mask;
                        };
                        auto tile_reset_dwords = [](uint32_t mask) -> uint64_t {
                            uint64_t dw = 0ULL;
                            if (mask & NM_DYN_RESET_DEPTH_STENCIL) dw += 12ULL;
                            if (mask & NM_DYN_RESET_BLEND_COLOR)   dw += 5ULL;
                            if (mask & NM_DYN_RESET_DEPTH_BIAS)    dw += 10ULL;
                            if (mask & NM_DYN_RESET_VIEWPORT)      dw += 30ULL;
                            if (mask & NM_DYN_RESET_FS_PREFETCH)   dw += 2ULL;
                            if (mask & NM_DYN_RESET_PRIM_RESTART)  dw += 4ULL;
                            return dw;
                        };

                        // Exact safe upper-bound word budget helper for a GMEM pass (1..8 MRTs + store_cp_blit
                        // + per-aspect depth/stencil load/store + per-tile mutated dynamic-state reset on tiles k >= 1).
                        // When `limits.enable_gmem_ib2` is active on a multi-tile pass with > 8 body dwords,
                        // the draw body is outlined ONCE into an intra-BO IB2 and called via a 4-dword
                        // `CP_INDIRECT_BUFFER` (0x3f) per tile instead of copying `body_words` inline N times.
                        struct GmemBudget {
                            uint64_t ib1_words = 0ULL;
                            uint64_t ib2_words = 0ULL;
                            uint64_t combined_words = 0ULL;
                            bool use_ib2 = false;
                        };
                        auto compute_gmem_budget = [&](const NmRenderPassBeginPayload &r,
                                                       const NmA740GmemTilePlan &p,
                                                       uint32_t tiles,
                                                       size_t preamble_words,
                                                       size_t body_words,
                                                       uint32_t reset_mask) -> GmemBudget {
                            auto needs_unaligned_preload = [&](const NmRenderPassAttachmentDesc &att,
                                                               uint32_t load_act,
                                                               uint32_t store_act) -> bool {
                                if (att.va == 0ULL) return false;
                                const bool stores =
                                    (store_act == NM_STORE_ACTION_STORE ||
                                     store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
                                if (!stores || load_act == NM_LOAD_ACTION_LOAD) return false;
                                return ((p.resolve_w_aligned > r.render_width) && (att.width > r.render_width)) ||
                                       ((p.resolve_h_aligned > r.render_height) && (att.height > r.render_height));
                            };
                            // Fixed emit_gmem_tile_begin (35) + emit_gmem_tile_end_mrt (12) = 47 dwords (+17 headroom).
                            uint64_t tile_ctrl_words = 64ULL;
                            for (uint32_t k = 0; k < r.color_count; ++k) {
                                const auto &att = r.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                const bool cp_blit_store = nm_a740_gmem_color_store_uses_cp_blit(
                                    &att, r.sample_count, r.render_width, r.render_height) != 0;
                                if (att.load_action != NM_LOAD_ACTION_DONT_CARE) tile_ctrl_words += 28ULL;
                                if (!cp_blit_store && needs_unaligned_preload(att, att.load_action, att.store_action)) {
                                    tile_ctrl_words += 30ULL;
                                }
                                if (att.store_action == NM_STORE_ACTION_STORE ||
                                    att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                    tile_ctrl_words += cp_blit_store ? 64ULL : 28ULL;
                                }
                                if (att.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                                    att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                    // Resolve targets are not known here and may need store_cp_blit (64 dwords).
                                    tile_ctrl_words += 64ULL;
                                }
                            }
                            if (r.has_depth_stencil) {
                                const auto &ds = r.depth_stencil;
                                const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
                                if (!is_s8_only) {
                                    if (ds.load_action != NM_LOAD_ACTION_DONT_CARE) tile_ctrl_words += 28ULL;
                                    if (needs_unaligned_preload(ds, ds.load_action, ds.store_action)) {
                                        tile_ctrl_words += 30ULL;
                                    }
                                    if (ds.store_action == NM_STORE_ACTION_STORE) tile_ctrl_words += 28ULL;
                                }
                                if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
                                    (ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u) {
                                    const auto &st_att =
                                        ((ds.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u && sep_stencil_ptr)
                                            ? *sep_stencil_ptr
                                            : ds;
                                    const uint32_t s_load = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u)
                                        : ds.load_action;
                                    const uint32_t s_store = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u)
                                        : ds.store_action;
                                    if (s_load != NM_LOAD_ACTION_DONT_CARE) tile_ctrl_words += 28ULL;
                                    if (needs_unaligned_preload(st_att, s_load, s_store)) {
                                        tile_ctrl_words += 30ULL;
                                    }
                                    if (s_store == NM_STORE_ACTION_STORE) tile_ctrl_words += 28ULL;
                                }
                            }
                            const bool use_ib2 =
                                limits.enable_gmem_ib2 &&
                                tiles > 1u &&
                                body_words > 8u &&
                                body_words <= 0xFFFFFu;
                            const uint64_t per_tile_words =
                                tile_ctrl_words + (use_ib2 ? 4ULL : static_cast<uint64_t>(body_words));
                            const uint64_t extra_reset_words =
                                (tiles > 1u)
                                    ? static_cast<uint64_t>(tiles - 1u) * tile_reset_dwords(reset_mask)
                                    : 0ULL;
                            // Static A740 init is emitted in open_segment() and already accounted
                            // for by IbWriter::kIb1PreambleDwords inside ensure_budget().
                            GmemBudget b{};
                            b.use_ib2 = use_ib2;
                            b.ib1_words = static_cast<uint64_t>(preamble_words) +
                                          static_cast<uint64_t>(tiles) * per_tile_words +
                                          extra_reset_words + 64ULL;
                            if (use_ib2) {
                                b.ib2_words = static_cast<uint64_t>(body_words);
                                const uint64_t ib2_pad = (b.ib2_words + 15ULL) & ~15ULL;
                                b.combined_words = ((b.ib1_words + 15ULL) & ~15ULL) + ib2_pad;
                            } else {
                                b.ib2_words = 0ULL;
                                b.combined_words = b.ib1_words;
                            }
                            return b;
                        };

                        std::vector<std::pair<uint32_t, uint32_t>> fused_spans = {{ci, end_ci}};
                        uint32_t tile_reset_mask = compute_tile_reset_mask(fused_spans, nullptr);
                        GmemBudget gmem_budget = compute_gmem_budget(
                            rp, plan, plan.total_tiles, preamble_batch.words.size(), body_batch.words.size(), tile_reset_mask);

                        // Phase 5A: Legal Intra-CB GMEM Pass Fusion (Emitter-level lookahead).
                        // Fuse immediately consecutive GMEM passes targeting identical attachments,
                        // dimensions, and sampleCount (P1 STORE -> P2 LOAD) with zero intervening ops,
                        // zero internal syncs/UAV writes, zero self-feedback/resolve-WAR overlap,
                        // exact Metal default state resets at every seam, and strict IB budget guard
                        // so fusion NEVER forces a GMEM -> Sysmem downgrade!
                        const uint32_t preamble_guard_dw =
                            (limits.chip_id == NM_ADRENO750_CHIP_ID) ? 392u : 344u;
                        const uint32_t eff_dw_limit =
                            (limits.max_dwords_per_ib > preamble_guard_dw)
                                ? (limits.max_dwords_per_ib - preamble_guard_dw)
                                : 0u;
                        auto pass_body_has_sync_or_uav_write = [&](uint32_t b_ci, uint32_t e_ci) -> bool {
                            if (commands[b_ci].inline_args[3] != 0ULL) {
                                return true;
                            }
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const uint16_t op = commands[j].opcode;
                                if (op == NM_CMD_WAIT_FENCE || op == NM_CMD_SIGNAL_FENCE ||
                                    op == NM_CMD_BARRIER || op == NM_CMD_WRITE_TIMESTAMP ||
                                    (op == NM_CMD_SET_VISIBILITY_RESULT &&
                                     commands[j].inline_args[0] != NM_VISIBILITY_RESULT_DISABLED)) {
                                    return true;
                                }
                                if (op == NM_CMD_BIND_RENDER_PIPELINE) {
                                    // Private per-fiber PVT_MEM scratch BO relocs are not cross-pass UAV writes.
                                    continue;
                                }
                                for (const auto &rel : relocs_by_cmd[j]) {
                                    // bit 1 = ACCESS_WRITE (prevents cross-tile RAW/WAW/WAR UAV hazards)
                                    if ((rel.access_flags & 2u) != 0u) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };

                        // Pass A P1 (Mesa tu_cmd_buffer.cc:3733-3744): commands that have cross-tile
                        // side-effects if replayed once per GMEM tile (VS/FS UAV writes/atomics,
                        // timestamps, or GPU event memory writes). Idempotent in-pass MTLFence
                        // cache barriers (inline_args[0] == 0), NM_CMD_BARRIER, and private per-fiber
                        // PVT_MEM spill scratch relocs on BIND_RENDER_PIPELINE remain GMEM-safe.
                        auto pass_body_unsafe_for_multitile_gmem = [&](uint32_t b_ci, uint32_t e_ci) -> bool {
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const uint16_t op = commands[j].opcode;
                                if (op == NM_CMD_WRITE_TIMESTAMP) {
                                    return true;
                                }
                                if ((op == NM_CMD_WAIT_FENCE || op == NM_CMD_SIGNAL_FENCE) &&
                                    commands[j].inline_args[0] != 0ULL) {
                                    return true;
                                }
                                if (op == NM_CMD_BIND_RENDER_PIPELINE) {
                                    continue;
                                }
                                for (const auto &rel : relocs_by_cmd[j]) {
                                    if ((rel.access_flags & 2u) != 0u) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };

                        // #250.3A: Seam resets viewport 0 only; detect any pass touching viewports 1..15.
                        auto pass_body_uses_multi_viewport = [&](uint32_t b_ci, uint32_t e_ci) -> bool {
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const auto &c = commands[j];
                                if (c.opcode == NM_CMD_SET_VIEWPORT_SCISSOR &&
                                    c.payload_bytes >= sizeof(NmViewportScissorPayload)) {
                                    if (c.payload_bytes > sizeof(NmViewportScissorPayload)) {
                                        return true;
                                    }
                                    NmViewportScissorPayload vp{};
                                    std::memcpy(&vp, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(vp));
                                    if (vp.viewport_index != 0u || vp.viewport_count > 1u) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };

                        // #250.3B: Never silently skip active attachments with va != 0 && size_bytes == 0;
                        // fall back to max(stride_bytes * height, 4096) or decline fusion if size is unknowable.
                        auto collect_target_ranges = [sep_stencil_ptr](const NmRenderPassBeginPayload &r,
                                                        const NmRenderPassAttachmentDesc *res_cols,
                                                        uint32_t res_mask,
                                                        std::vector<std::pair<uint64_t, uint64_t>> &out_ranges) -> bool {
                            auto add_att = [&](const NmRenderPassAttachmentDesc &att) -> bool {
                                if (att.va == 0ULL) return true;
                                uint64_t sz = att.size_bytes;
                                if (sz == 0ULL) {
                                    if (att.stride_bytes == 0u || att.height == 0u) {
                                        return false;
                                    }
                                    const uint64_t est =
                                        static_cast<uint64_t>(att.stride_bytes) * static_cast<uint64_t>(att.height);
                                    sz = (est > 4096ULL) ? est : 4096ULL;
                                }
                                const uint64_t end = (UINT64_MAX - att.va < sz) ? UINT64_MAX : (att.va + sz);
                                out_ranges.push_back({att.va, end});
                                return true;
                            };
                            for (uint32_t k = 0; k < r.color_count; ++k) {
                                if (r.colors[k].pixel_format == NM_FMT_NONE) continue;
                                if (!add_att(r.colors[k])) return false;
                                if (res_cols && (res_mask & (1u << k)) != 0u) {
                                    if (!add_att(res_cols[k])) return false;
                                }
                            }
                            if (r.has_depth_stencil) {
                                if (!add_att(r.depth_stencil)) return false;
                                if ((r.depth_stencil.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u && sep_stencil_ptr) {
                                    if (!add_att(*sep_stencil_ptr)) return false;
                                }
                            }
                            return true;
                        };

                        auto range_overlaps_any = [](uint64_t va, uint64_t sz,
                                                     const std::vector<std::pair<uint64_t, uint64_t>> &ranges) -> bool {
                            if (va == 0ULL || sz == 0ULL) return false;
                            const uint64_t end = (UINT64_MAX - va < sz) ? UINT64_MAX : (va + sz);
                            for (const auto &rng : ranges) {
                                if (va < rng.second && rng.first < end) {
                                    return true;
                                }
                            }
                            return false;
                        };

                        auto res_eff_size = [](const NmResourceDescriptor &rd) -> uint64_t {
                            if (rd.gpu_addr.size_bytes > 0ULL) return rd.gpu_addr.size_bytes;
                            if (rd.gpu_addr.va == 0ULL) return 0ULL;
                            const uint64_t est =
                                static_cast<uint64_t>(rd.stride_bytes) * static_cast<uint64_t>(rd.height);
                            return (est > 4096ULL) ? est : 4096ULL;
                        };

                        auto pass_body_overlaps_ranges =
                            [&](uint32_t b_ci, uint32_t e_ci,
                                const std::vector<std::pair<uint64_t, uint64_t>> &ranges) -> bool {
                            if (ranges.empty()) return false;
                            for (uint32_t j = b_ci + 1u; j < e_ci; ++j) {
                                const auto &c = commands[j];
                                for (uint32_t r = 0; r < c.resource_count; ++r) {
                                    const auto &rd = resources[c.resource_start + r];
                                    if (range_overlaps_any(rd.gpu_addr.va, res_eff_size(rd), ranges)) {
                                        return true;
                                    }
                                }
                                for (const auto &rel : relocs_by_cmd[j]) {
                                    const auto &rd = resources[rel.resource_index];
                                    if (range_overlaps_any(rd.gpu_addr.va, res_eff_size(rd), ranges)) {
                                        return true;
                                    }
                                }
                                if (c.opcode == NM_CMD_SET_SHADER_UBO) {
                                    if (range_overlaps_any(c.inline_args[2], c.inline_args[3] ? c.inline_args[3] : 1ULL, ranges)) {
                                        return true;
                                    }
                                } else if (c.opcode == NM_CMD_SET_VERTEX_BUFFERS &&
                                           c.payload_bytes >= sizeof(NmVertexInputPayload)) {
                                    NmVertexInputPayload vi{};
                                    std::memcpy(&vi, batch_bytes + hdr.payload_offset + c.payload_offset, sizeof(vi));
                                    const uint32_t bc = (vi.binding_count <= 16u) ? vi.binding_count : 16u;
                                    for (uint32_t b = 0; b < bc; ++b) {
                                        if (range_overlaps_any(vi.bindings[b].va, vi.bindings[b].size_bytes, ranges)) {
                                            return true;
                                        }
                                    }
                                } else if (c.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) {
                                    if (range_overlaps_any(c.inline_args[0], c.inline_args[4] ? c.inline_args[4] : 1ULL, ranges)) {
                                        return true;
                                    }
                                } else if (c.opcode == NM_CMD_DRAW_PRIMITIVES_INDIRECT) {
                                    if (range_overlaps_any(c.inline_args[0], 16ULL, ranges)) {
                                        return true;
                                    }
                                } else if (c.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                    if (range_overlaps_any(c.inline_args[0], 16ULL, ranges) ||
                                        range_overlaps_any(c.inline_args[1], 20ULL, ranges)) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };

                        auto att_geom_eq = [](const NmRenderPassAttachmentDesc &a,
                                              const NmRenderPassAttachmentDesc &b) -> bool {
                            return a.va == b.va && a.size_bytes == b.size_bytes &&
                                   a.width == b.width && a.height == b.height &&
                                   a.stride_bytes == b.stride_bytes &&
                                   a.array_pitch_bytes == b.array_pitch_bytes &&
                                   a.pixel_format == b.pixel_format &&
                                   a.layout == b.layout &&
                                   a.sample_count == b.sample_count;
                        };

                        auto try_merge_gmem_rp = [&](const NmRenderPassBeginPayload &r1, uint32_t rm1,
                                                     const NmRenderPassBeginPayload &r2, uint32_t rm2,
                                                     NmRenderPassBeginPayload &out_rp) -> bool {
                            const uint32_t s1 = r1.sample_count ? r1.sample_count : 1u;
                            const uint32_t s2 = r2.sample_count ? r2.sample_count : 1u;
                            if (r1.render_width != r2.render_width ||
                                r1.render_height != r2.render_height ||
                                s1 != s2 ||
                                r1.color_count != r2.color_count ||
                                r1.has_depth_stencil != r2.has_depth_stencil) {
                                return false;
                            }
                            out_rp = r1;
                            out_rp.render_mode = NM_RENDER_MODE_GMEM;
                            bool saw_store_to_load = false;
                            for (uint32_t k = 0; k < r1.color_count; ++k) {
                                const auto &a1 = r1.colors[k];
                                const auto &a2 = r2.colors[k];
                                if (a1.pixel_format == NM_FMT_NONE && a2.pixel_format == NM_FMT_NONE) {
                                    continue;
                                }
                                if (a1.pixel_format == NM_FMT_NONE || a2.pixel_format == NM_FMT_NONE ||
                                    !att_geom_eq(a1, a2)) {
                                    return false;
                                }
                                // P1 must STORE with zero intermediate MSAA resolve; P2 must LOAD (never drop Clear!).
                                if ((rm1 & (1u << k)) != 0u ||
                                    a1.store_action != NM_STORE_ACTION_STORE ||
                                    a2.load_action != NM_LOAD_ACTION_LOAD) {
                                    return false;
                                }
                                saw_store_to_load = true;
                                out_rp.colors[k].store_action = a2.store_action;
                                out_rp.colors[k].flags =
                                    (a1.flags & ~NM_ATT_FLAG_HAS_RESOLVE_TARGET) |
                                    ((rm2 & (1u << k)) ? NM_ATT_FLAG_HAS_RESOLVE_TARGET : 0u);
                            }
                            if (r1.has_depth_stencil) {
                                const auto &d1 = r1.depth_stencil;
                                const auto &d2 = r2.depth_stencil;
                                if (!att_geom_eq(d1, d2) ||
                                    (d1.flags & (NM_ATT_FLAG_HAS_RESOLVE_TARGET | NM_ATT_FLAG_HAS_SEPARATE_STENCIL)) != 0u ||
                                    (d2.flags & (NM_ATT_FLAG_HAS_RESOLVE_TARGET | NM_ATT_FLAG_HAS_SEPARATE_STENCIL)) != 0u) {
                                    return false;
                                }
                                if (d1.store_action == NM_STORE_ACTION_STORE &&
                                    d2.load_action == NM_LOAD_ACTION_LOAD) {
                                    saw_store_to_load = true;
                                } else if (!(d1.store_action == NM_STORE_ACTION_DONT_CARE &&
                                             d2.load_action == NM_LOAD_ACTION_DONT_CARE)) {
                                    return false;
                                }
                                if (d1.pixel_format == NM_FMT_STENCIL8 ||
                                    d1.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                                    const uint32_t s_load1 = (d1.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d1.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                        : d1.load_action;
                                    const uint32_t s_store1 = (d1.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d1.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                        : d1.store_action;
                                    const uint32_t s_load2 = (d2.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d2.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                        : d2.load_action;
                                    const uint32_t s_store2 = (d2.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                        ? ((d2.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                        : d2.store_action;
                                    if (s_store1 == NM_STORE_ACTION_STORE &&
                                        s_load2 == NM_LOAD_ACTION_LOAD) {
                                        saw_store_to_load = true;
                                    } else if (!(s_store1 == NM_STORE_ACTION_DONT_CARE &&
                                                 s_load2 == NM_LOAD_ACTION_DONT_CARE)) {
                                        return false;
                                    }
                                    out_rp.depth_stencil.flags =
                                        NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                                        ((s_load1 & NM_ATT_FLAG_STENCIL_LOAD_MASK) << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                                        ((s_store2 & NM_ATT_FLAG_STENCIL_STORE_MASK) << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
                                }
                                out_rp.depth_stencil.store_action = d2.store_action;
                            }
                            return saw_store_to_load;
                        };

                        // Record fused pass command spans [begin_ci, end_ci] (initial span is P1).
                        uint32_t cur_end_ci = end_ci;
                        bool cur_unsplittable = unsplittable;
                        if (oq_vis_va == 0ULL && cur_pass_oq.slots.empty() &&
                            gmem_budget.combined_words + 64ULL <= eff_dw_limit &&
                            unique_bos.size() <= limits.max_bo_refs_per_ib &&
                            total_pass_relocs <= limits.max_relocs_per_ib &&
                            !pass_body_has_sync_or_uav_write(ci, end_ci) &&
                            !pass_body_uses_multi_viewport(ci, end_ci)) {
                            std::vector<std::pair<uint64_t, uint64_t>> p1_ranges;
                            if (collect_target_ranges(rp, resolve_colors, resolve_mask, p1_ranges) &&
                                !pass_body_overlaps_ranges(ci, end_ci, p1_ranges)) {
                                while (cur_end_ci + 1u < hdr.command_count &&
                                       commands[cur_end_ci + 1u].opcode == NM_CMD_BEGIN_PASS) {
                                    const uint32_t next_ci = cur_end_ci + 1u;
                                    const auto &next_cmd = commands[next_ci];
                                    if (next_cmd.payload_bytes < sizeof(NmRenderPassBeginPayload) ||
                                        next_cmd.inline_args[3] != 0ULL) {
                                        break;
                                    }
                                    const uint32_t next_pid = static_cast<uint32_t>(next_cmd.inline_args[0]);
                                    const bool next_unspl = (next_cmd.inline_args[1] != 0) ||
                                        ((next_cmd.flags & NM_CMD_FLAG_IN_UNSPLITTABLE_PASS) != 0);
                                    NmRenderPassBeginPayload rp2{};
                                    std::memcpy(&rp2,
                                                batch_bytes + hdr.payload_offset + next_cmd.payload_offset,
                                                sizeof(rp2));
                                    if (rp2.render_mode != NM_RENDER_MODE_GMEM || rp2.color_count > 8u) {
                                        break;
                                    }
                                    NmRenderPassAttachmentDesc resolve2[8]{};
                                    uint32_t resolve_mask2 = 0u;
                                    uint32_t rc2 = static_cast<uint32_t>(sizeof(NmRenderPassBeginPayload));
                                    bool res2_ok = true;
                                    for (uint32_t i = 0; i < rp2.color_count; ++i) {
                                        if (rp2.colors[i].pixel_format != NM_FMT_NONE &&
                                            (rp2.colors[i].flags & NM_ATT_FLAG_HAS_RESOLVE_TARGET) != 0u) {
                                            if (next_cmd.payload_bytes < rc2 + sizeof(NmRenderPassAttachmentDesc)) {
                                                res2_ok = false;
                                                break;
                                            }
                                            std::memcpy(&resolve2[i],
                                                        batch_bytes + hdr.payload_offset + next_cmd.payload_offset + rc2,
                                                        sizeof(NmRenderPassAttachmentDesc));
                                            rc2 += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                                            resolve_mask2 |= (1u << i);
                                        }
                                    }
                                    if (!res2_ok) break;

                                    uint32_t end2 = hdr.command_count;
                                    for (uint32_t j = next_ci + 1u; j < hdr.command_count; ++j) {
                                        if (commands[j].opcode == NM_CMD_BEGIN_PASS) {
                                            end2 = hdr.command_count;
                                            break;
                                        }
                                        if (commands[j].opcode == NM_CMD_END_PASS) {
                                            if (static_cast<uint32_t>(commands[j].inline_args[0]) == next_pid) {
                                                end2 = j;
                                            }
                                            break;
                                        }
                                    }
                                    if (end2 >= hdr.command_count) break;
                                    if (pass_body_has_sync_or_uav_write(next_ci, end2)) break;

                                    NmRenderPassBeginPayload cand_rp{};
                                    if (!try_merge_gmem_rp(rp, resolve_mask, rp2, resolve_mask2, cand_rp)) {
                                        break;
                                    }

                                    // Check zero self-feedback in P2 AND zero WAR hazard between earlier
                                    // fused bodies and any resolve target introduced by P2!
                                    std::vector<std::pair<uint64_t, uint64_t>> cand_ranges;
                                    if (!collect_target_ranges(cand_rp, resolve2, resolve_mask2, cand_ranges) ||
                                        pass_body_overlaps_ranges(next_ci, end2, cand_ranges)) {
                                        break;
                                    }
                                    bool prev_overlaps_res2 = false;
                                    if (resolve_mask2 != 0u) {
                                        std::vector<std::pair<uint64_t, uint64_t>> res2_ranges;
                                        for (uint32_t k = 0; k < cand_rp.color_count; ++k) {
                                            if ((resolve_mask2 & (1u << k)) != 0u && resolve2[k].va != 0ULL) {
                                                const uint64_t v = resolve2[k].va;
                                                uint64_t s = resolve2[k].size_bytes;
                                                if (s == 0ULL) {
                                                    if (resolve2[k].stride_bytes == 0u || resolve2[k].height == 0u) {
                                                        prev_overlaps_res2 = true;
                                                        break;
                                                    }
                                                    const uint64_t est =
                                                        static_cast<uint64_t>(resolve2[k].stride_bytes) *
                                                        static_cast<uint64_t>(resolve2[k].height);
                                                    s = (est > 4096ULL) ? est : 4096ULL;
                                                }
                                                res2_ranges.push_back({v, (UINT64_MAX - v < s) ? UINT64_MAX : (v + s)});
                                            }
                                        }
                                        if (!prev_overlaps_res2) {
                                            for (const auto &sp : fused_spans) {
                                                if (pass_body_overlaps_ranges(sp.first, sp.second, res2_ranges)) {
                                                    prev_overlaps_res2 = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (prev_overlaps_res2) break;

                                    NmA740GmemTilePlan cand_plan{};
                                    if (nm_a740_plan_gmem_tiles_mrt_for_chip(
                                            limits.chip_id, &cand_rp, resolve2, resolve_mask2, &cand_plan) !=
                                        NM_EMIT_OK) {
                                        break;
                                    }

                                    // Build candidate preamble + seam-reset + P2 body words into scratch writers.
                                    IbWriter cand_pre_w(scratch_lim);
                                    if (cand_pre_w.ensure_budget(640, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) != NM_EMIT_OK ||
                                        emit_gmem_pass_preamble(cand_pre_w, cand_rp, cand_plan) != NM_EMIT_OK) {
                                        break;
                                    }
                                    SegmentedBatch cand_pre_batch{};
                                    if (cand_pre_w.finish(cand_pre_batch) != NM_EMIT_OK) break;

                                    IbWriter cand_seam_p2_w(scratch_lim);
                                    if (cand_seam_p2_w.ensure_budget(
                                            scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                                            0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) != NM_EMIT_OK ||
                                        cand_seam_p2_w.begin_pass(next_pid, true) != NM_EMIT_OK) {
                                        break;
                                    }
                                    // Seam reset: exact Metal default render-encoder dynamic state (incl. FRONT_CW=true & PC_CNTL=0)!
                                    NmEmitStatus s_st = emit_metal_default_dynamic_state(
                                        cand_seam_p2_w, cand_rp.render_width, cand_rp.render_height);
                                    // An unfused P1 ends with emit_gmem_tile_end_mrt's DISABLE_ALL_GROUPS.
                                    // P2 starts from a fresh PassInnerState, so a non-SDS first bind
                                    // would not disable P1's SDS group itself; drop it at the seam.
                                    if (s_st == NM_EMIT_OK && body_sds_active) {
                                        s_st = cand_seam_p2_w.emit_disable_all_draw_states();
                                    }

                                    std::vector<uint32_t> cand_p2_fb_load_offsets;
                                    PassInnerState p2_pstate{};
                                    p2_pstate.rt_w = rp2.render_width;
                                    p2_pstate.rt_h = rp2.render_height;
                                    p2_pstate.ds_is_s8_only =
                                        cand_rp.has_depth_stencil &&
                                        (cand_rp.depth_stencil.pixel_format == NM_FMT_STENCIL8);
                                    p2_pstate.has_depth_plane =
                                        cand_rp.has_depth_stencil && !p2_pstate.ds_is_s8_only;
                                    p2_pstate.fb_load_offsets = &cand_p2_fb_load_offsets;
                                    p2_pstate.has_stencil_plane =
                                        cand_rp.has_depth_stencil &&
                                        (cand_rp.depth_stencil.pixel_format == NM_FMT_STENCIL8 ||
                                         cand_rp.depth_stencil.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8);
                                    p2_pstate.color_count = cand_rp.color_count;
                                    p2_pstate.fb_load_offsets = &cand_p2_fb_load_offsets;
                                    for (uint32_t j = next_ci + 1u; s_st == NM_EMIT_OK && j < end2; ++j) {
                                        s_st = emit_render_pass_inner_cmd(cand_seam_p2_w, j, true, p2_pstate);
                                    }
                                    if (s_st == NM_EMIT_OK) s_st = cand_seam_p2_w.end_pass(next_pid);
                                    SegmentedBatch cand_p2_batch{};
                                    if (s_st != NM_EMIT_OK || cand_seam_p2_w.finish(cand_p2_batch) != NM_EMIT_OK) {
                                        break;
                                    }

                                    // Compute combined BO refs, relocs, and total GMEM dwords BEFORE accepting!
                                    auto cand_bos = unique_bos;
                                    uint32_t cand_relocs = total_pass_relocs;
                                    auto note_cand_bo = [&](const NmResourceToken &tok) { cand_bos.add(tok); };
                                    for (uint32_t j = next_ci; j <= end2; ++j) {
                                        const auto &c = commands[j];
                                        for (uint32_t r = 0; r < c.resource_count; ++r) {
                                            note_cand_bo(resources[c.resource_start + r].token);
                                        }
                                        for (const auto &rel : relocs_by_cmd[j]) {
                                            note_cand_bo(resources[rel.resource_index].token);
                                            cand_relocs += 1u;
                                        }
                                    }
                                    const size_t cand_body_len = body_batch.words.size() + cand_p2_batch.words.size();
                                    const std::pair<uint32_t, uint32_t> cand_extra_span{next_ci, end2};
                                    const uint32_t cand_reset_mask =
                                        compute_tile_reset_mask(fused_spans, &cand_extra_span);
                                    const GmemBudget cand_budget = compute_gmem_budget(
                                        cand_rp, cand_plan, cand_plan.total_tiles, cand_pre_batch.words.size(), cand_body_len,
                                        cand_reset_mask);
                                    if (cand_budget.combined_words > UINT32_MAX ||
                                        cand_budget.combined_words + 64ULL > eff_dw_limit ||
                                        cand_bos.size() > limits.max_bo_refs_per_ib ||
                                        cand_relocs > limits.max_relocs_per_ib) {
                                        // Over IB budget: decline fusion and keep P1 cleanly in GMEM!
                                        break;
                                    }

                                    // Accept fusion!
                                    rp = cand_rp;
                                    plan = cand_plan;
                                    for (uint32_t k = 0; k < 8u; ++k) {
                                        resolve_colors[k] = resolve2[k];
                                    }
                                    resolve_mask = resolve_mask2;
                                    preamble_batch = std::move(cand_pre_batch);
                                    const uint32_t p2_body_base = static_cast<uint32_t>(body_batch.words.size());
                                    for (const uint32_t off : cand_p2_fb_load_offsets) {
                                        body_fb_load_offsets.push_back(p2_body_base + off);
                                    }
                                    body_sds_active = (p2_pstate.last_sds_va != 0ULL);
                                    body_batch.words.insert(body_batch.words.end(),
                                                            cand_p2_batch.words.begin(),
                                                            cand_p2_batch.words.end());
                                    unique_bos = std::move(cand_bos);
                                    total_pass_relocs = cand_relocs;
                                    tile_reset_mask = cand_reset_mask;
                                    gmem_budget = cand_budget;
                                    cur_unsplittable = cur_unsplittable || next_unspl;
                                    fused_spans.push_back({next_ci, end2});
                                    cur_end_ci = end2;
                                    // #250.3A: If P2 touched multi-viewport state (1..15), stop chaining
                                    // so no subsequent P3 can inherit stale viewports 1..15!
                                    if (pass_body_uses_multi_viewport(next_ci, end2)) {
                                        break;
                                    }
                                }
                            }
                        }

                        struct GmemScissorClip {
                            bool active = false;
                            NmA740GmemClipRect rect{};
                            uint32_t tiles = 0u;
                        };
                        auto compute_gmem_scissor_clip = [&]() -> GmemScissorClip {
                            GmemScissorClip out{};
                            if (resolve_mask != 0u || rp.reserved > 1u ||
                                rp.render_width == 0u || rp.render_height == 0u) {
                                return out;
                            }
                            const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
                            uint32_t align_w = NM_A740_GMEM_ALIGN_W;
                            uint32_t align_h = NM_A740_GMEM_ALIGN_H;
                            auto check_att = [&](const NmRenderPassAttachmentDesc &att, uint32_t load_act,
                                                 uint32_t store_act) -> bool {
                                const bool loads = (load_act == NM_LOAD_ACTION_LOAD);
                                if (store_act != NM_STORE_ACTION_DONT_CARE && !loads) return false;
                                if ((loads || store_act != NM_STORE_ACTION_DONT_CARE) &&
                                    att.layout == NM_LAYOUT_UBWC_4) {
                                    NmA740Ubwc4Layout ubwc{};
                                    if (nm_a740_compute_ubwc4_layout(att.width, att.height, att.pixel_format,
                                                                     samples, 1u, 1u, &ubwc) != NM_EMIT_OK ||
                                        ubwc.block_width == 0u || ubwc.block_height == 0u ||
                                        (ubwc.block_width & (ubwc.block_width - 1u)) != 0u ||
                                        (ubwc.block_height & (ubwc.block_height - 1u)) != 0u) {
                                        return false;
                                    }
                                    align_w = std::max(align_w, ubwc.block_width);
                                    align_h = std::max(align_h, ubwc.block_height);
                                }
                                return true;
                            };
                            for (uint32_t k = 0; k < rp.color_count; ++k) {
                                const auto &att = rp.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                if (!check_att(att, att.load_action, att.store_action)) return out;
                            }
                            if (rp.has_depth_stencil) {
                                const auto &ds = rp.depth_stencil;
                                const bool is_s8_only = (ds.pixel_format == NM_FMT_STENCIL8);
                                if (!is_s8_only && !check_att(ds, ds.load_action, ds.store_action)) return out;
                                if (is_s8_only || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                                    const bool has_s = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u;
                                    const uint32_t s_load = has_s
                                        ? ((ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                        : ds.load_action;
                                    const uint32_t s_store = has_s
                                        ? ((ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                        : ds.store_action;
                                    if (!check_att(ds, s_load, s_store)) return out;
                                }
                            }
                            uint32_t ux0 = rp.render_width, uy0 = rp.render_height, ux1 = 0u, uy1 = 0u;
                            uint32_t draws = 0u;
                            for (const auto &sp : fused_spans) {
                                if (pass_body_unsafe_for_multitile_gmem(sp.first, sp.second)) return out;
                                bool sc_valid = false;
                                uint32_t sx0 = 0u, sy0 = 0u, sx1 = 0u, sy1 = 0u;
                                for (uint32_t j = sp.first + 1u; j < sp.second; ++j) {
                                    const auto &c = commands[j];
                                    switch (c.opcode) {
                                        case NM_CMD_SET_VIEWPORT_SCISSOR: {
                                            if (c.payload_bytes != sizeof(NmViewportScissorPayload)) return out;
                                            NmViewportScissorPayload vp{};
                                            std::memcpy(&vp, batch_bytes + hdr.payload_offset + c.payload_offset,
                                                        sizeof(vp));
                                            if (vp.viewport_index != 0u || vp.viewport_count > 1u) return out;
                                            const uint64_t ex = static_cast<uint64_t>(vp.scissor_x) + vp.scissor_w;
                                            const uint64_t ey = static_cast<uint64_t>(vp.scissor_y) + vp.scissor_h;
                                            sx0 = std::min(vp.scissor_x, rp.render_width);
                                            sy0 = std::min(vp.scissor_y, rp.render_height);
                                            sx1 = static_cast<uint32_t>(std::min<uint64_t>(ex, rp.render_width));
                                            sy1 = static_cast<uint32_t>(std::min<uint64_t>(ey, rp.render_height));
                                            sc_valid = true;
                                            break;
                                        }
                                        case NM_CMD_BIND_RENDER_PIPELINE: {
                                            const uint32_t off_link = static_cast<uint32_t>(
                                                sizeof(NmRenderPipelinePayload) + sizeof(NmRenderPipelineMrtExtPayload));
                                            if (c.payload_bytes >= off_link + sizeof(NmRenderPipelineLinkageExtPayload)) {
                                                NmRenderPipelineLinkageExtPayload link{};
                                                std::memcpy(&link,
                                                            batch_bytes + hdr.payload_offset + c.payload_offset + off_link,
                                                            sizeof(link));
                                                if (link.viewport_loc < 255u) return out;
                                            }
                                            break;
                                        }
                                        case NM_CMD_DRAW_PRIMITIVES:
                                        case NM_CMD_DRAW_INDEXED_PRIMITIVES:
                                        case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
                                        case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                                            if (!sc_valid) return out;
                                            draws += 1u;
                                            if (sx0 < sx1 && sy0 < sy1) {
                                                ux0 = std::min(ux0, sx0);
                                                uy0 = std::min(uy0, sy0);
                                                ux1 = std::max(ux1, sx1);
                                                uy1 = std::max(uy1, sy1);
                                            }
                                            break;
                                        case NM_CMD_NOP:
                                        case NM_CMD_SET_VERTEX_BUFFERS:
                                        case NM_CMD_SET_DEPTH_STENCIL_STATE:
                                        case NM_CMD_SET_DEPTH_BIAS:
                                        case NM_CMD_SET_VISIBILITY_RESULT:
                                        case NM_CMD_SET_BLEND_COLOR:
                                        case NM_CMD_SET_GRAPHICS_CONSTANTS:
                                        case NM_CMD_SET_GRAPHICS_BINDLESS:
                                        case NM_CMD_SET_SHADER_UBO:
                                        case NM_CMD_SET_FS_PREFETCH:
                                        case NM_CMD_WAIT_FENCE:
                                        case NM_CMD_SIGNAL_FENCE:
                                        case NM_CMD_BARRIER:
                                            break;
                                        default:
                                            return out;
                                    }
                                }
                            }
                            if (draws == 0u || ux0 >= ux1 || uy0 >= uy1) return out;
                            out.active = true;
                            out.rect.x0 = ux0 & ~(align_w - 1u);
                            out.rect.y0 = uy0 & ~(align_h - 1u);
                            out.rect.x1 = std::min((ux1 + align_w - 1u) & ~(align_w - 1u), plan.resolve_w_aligned);
                            out.rect.y1 = std::min((uy1 + align_h - 1u) & ~(align_h - 1u), plan.resolve_h_aligned);
                            for (uint32_t ty = 0; ty < plan.tile_count_y; ++ty) {
                                for (uint32_t tx = 0; tx < plan.tile_count_x; ++tx) {
                                    if (gmem_tile_hits_clip(plan, out.rect, tx, ty)) out.tiles += 1u;
                                }
                            }
                            return out;
                        };
                        const GmemScissorClip scissor_clip = compute_gmem_scissor_clip();
                        const uint32_t gmem_active_tiles =
                            scissor_clip.active ? scissor_clip.tiles : plan.total_tiles;
                        if (scissor_clip.active) {
                            gmem_budget = compute_gmem_budget(rp, plan, gmem_active_tiles,
                                                              preamble_batch.words.size(),
                                                              body_batch.words.size(), tile_reset_mask);
                        }

                        bool fallback_sysmem = false;
                        // Distinguish general mid-pass barriers (memoryBarrierWithScope: /
                        // textureBarrier -> SYSMEM) from OPT-NM1 FB-fetch-only barriers
                        // (inline_args[0] == 1 -> stays in GMEM + IB2 via SB6_FS_TEX!).
                        bool has_general_midpass_barrier = false;
                        bool has_fb_fetch_barrier = false;
                        uint32_t fb_fetch_barrier_count = 0u;
                        uint32_t pass_draw_count = 0u;
                        for (uint32_t j = ci + 1u; j < cur_end_ci; ++j) {
                            const uint16_t op = commands[j].opcode;
                            if (op == NM_CMD_BARRIER) {
                                if (commands[j].inline_args[0] == 1ULL && commands[j].inline_args[1] == 0ULL) {
                                    has_fb_fetch_barrier = true;
                                    fb_fetch_barrier_count += 1u;
                                } else {
                                    has_general_midpass_barrier = true;
                                }
                            } else if (op == NM_CMD_DRAW_PRIMITIVES ||
                                       op == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                                       op == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                       op == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                pass_draw_count += 1u;
                            }
                        }
                        const uint32_t gmem_fb_fetch_mask = scan_pass_fb_fetch_mask(ci, cur_end_ci);
                        const bool is_fb_fetch_pass = (gmem_fb_fetch_mask != 0u || has_fb_fetch_barrier);
                        // Pre-VSC FB-fetch cost guard (`nm04a`): without HW VSC tile-visibility
                        // culling (`nm04b`), high-tile (>4 tiles) multi-draw / multi-barrier FB-fetch
                        // passes replay every draw & WFI across every tile. Demote those high-tile
                        // passes to SYSMEM while keeping 1..4 tile passes (e.g. Obs5Bench) in GMEM.
                        bool fb_fetch_pre_vsc_demote = false;
                        if (is_fb_fetch_pass) {
                            atomic_update_max(g_fb_guard_max_tiles, gmem_active_tiles);
                            atomic_update_max(g_fb_guard_max_draws, pass_draw_count);
                            atomic_update_max(g_fb_guard_max_barriers, fb_fetch_barrier_count);
                            if (!pre_vsc_fb_guard_disabled() &&
                                gmem_active_tiles > 4u &&
                                (pass_draw_count >= 4u ||
                                 fb_fetch_barrier_count >= 2u ||
                                 static_cast<uint64_t>(fb_fetch_barrier_count) * gmem_active_tiles > 12ULL)) {
                                fb_fetch_pre_vsc_demote = true;
                            }
                        }
                        // SB6_FS_TEX reload points: when the body binds framebuffer-fetch pipelines,
                        // split it right after each such bind and emit the load from IB1 between the
                        // pieces on every tile (SS6_INDIRECT descriptor patches can only target IB1,
                        // so the load cannot sit inside an IB2 body). Pieces of more than 8 dwords
                        // still go to IB2 on multi-tile passes, like the unsplit body.
                        struct GmemBodyChunk {
                            uint32_t start = 0u;
                            uint32_t count = 0u;
                            bool use_ib2 = false;
                            bool load_fb_after = false;
                            uint32_t ib2_off = 0u;
                        };
                        auto split_body_at_fb_loads = [&]() -> std::vector<GmemBodyChunk> {
                            const uint32_t body_len = static_cast<uint32_t>(body_batch.words.size());
                            const bool allow_ib2 = limits.enable_gmem_ib2 && gmem_active_tiles > 1u;
                            std::vector<GmemBodyChunk> chunks;
                            uint32_t cursor = 0u;
                            auto add_chunk = [&](uint32_t end, bool load_after) {
                                GmemBodyChunk ch{};
                                ch.start = cursor;
                                ch.count = end - cursor;
                                ch.use_ib2 = allow_ib2 && ch.count > 8u && ch.count <= 0xFFFFFu;
                                ch.load_fb_after = load_after;
                                chunks.push_back(ch);
                                cursor = end;
                            };
                            for (const uint32_t off : body_fb_load_offsets) {
                                add_chunk(std::min(std::max(off, cursor), body_len), true);
                            }
                            if (cursor < body_len) add_chunk(body_len, false);
                            return chunks;
                        };
                        // Account for the per-tile OPT-NM1 flush + SB6_FS_TEX load(s) and the 64B-aligned
                        // descriptor block in the IB2 tail.
                        auto add_gmem_fb_fetch_budget = [&](GmemBudget &b, uint64_t fb_desc_dw) {
                            const uint64_t tiles = static_cast<uint64_t>(gmem_active_tiles);
                            if (body_fb_load_offsets.empty()) {
                                // One load at tile begin (FB-fetch barrier without FB-fetch pipelines):
                                // flush + load ~24 dw/tile.
                                b.ib1_words += tiles * 24ULL;
                                b.ib2_words = ((b.ib2_words + 15ULL) & ~15ULL) + fb_desc_dw;
                            } else {
                                // Split body: per tile 8 dw flush, each piece as a 4 dw IB2 call or
                                // inline, and a 10 dw load after each framebuffer-fetch bind. This
                                // replaces the unsplit body's per-tile cost and IB2 block.
                                const uint64_t old_body_ib1 =
                                    b.use_ib2 ? 4ULL : static_cast<uint64_t>(body_batch.words.size());
                                uint64_t body_ib1 = 8ULL;
                                uint64_t body_ib2 = 0ULL;
                                for (const auto &ch : split_body_at_fb_loads()) {
                                    body_ib1 += ch.use_ib2 ? 4ULL : static_cast<uint64_t>(ch.count);
                                    if (ch.use_ib2) body_ib2 += (static_cast<uint64_t>(ch.count) + 15ULL) & ~15ULL;
                                    if (ch.load_fb_after) body_ib1 += 10ULL;
                                }
                                b.ib1_words = b.ib1_words - tiles * old_body_ib1 + tiles * body_ib1;
                                b.ib2_words = body_ib2 + fb_desc_dw;
                            }
                            b.combined_words = ((b.ib1_words + 15ULL) & ~15ULL) + b.ib2_words;
                        };
                        std::vector<uint32_t> gmem_fb_desc_words;
                        uint32_t gmem_fb_tex_count = 0u;
                        bool fb_fetch_gmem_unsupported = false;
                        if (is_fb_fetch_pass && !fb_fetch_pre_vsc_demote) {
                            const uint32_t eff_mask = gmem_fb_fetch_mask ? gmem_fb_fetch_mask : 1u;
                            if (!pack_fb_fetch_descriptors(rp, &plan, eff_mask,
                                                           gmem_fb_desc_words, gmem_fb_tex_count)) {
                                fb_fetch_gmem_unsupported = true;
                            } else {
                                add_gmem_fb_fetch_budget(gmem_budget, gmem_fb_desc_words.size());
                            }
                        }
                        // Hardware VSC Tile Visibility Binning (Adreno 740/750):
                        // When persistent VSC BO is available and pass has >=3 active tiles & >=4 draws
                        // (or 2 active tiles & >=16 draws), run a single HW VSC binning pass before
                        // tile replay so CP skips invisible draws & empty tiles! Works cleanly even
                        // when scissor_clip.active is true (full-screen or sub-rect draw scissors).
                        NmA740VscPlan vsc_plan{};
                        const bool vsc_bo_ready =
                            !hw_vsc_disabled(limits.chip_id) &&
                            limits.vsc_bo_va != 0ULL &&
                            limits.vsc_bo_bytes >= NM_A740_VSC_MIN_BO_BYTES;
                        bool pass_has_indirect_draw = false;
                        for (uint32_t j = ci + 1u; j < cur_end_ci; ++j) {
                            const uint16_t op = commands[j].opcode;
                            if (op == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                op == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                pass_has_indirect_draw = true;
                                break;
                            }
                        }
                        const bool vsc_tile_draw_fit =
                            !pass_has_indirect_draw &&
                            pass_draw_count <= vsc_max_draws_limit() &&
                            ((gmem_active_tiles >= 3u && pass_draw_count >= 4u) ||
                             (gmem_active_tiles == 2u && pass_draw_count >= 8u));
                        const bool vsc_pipes_ok = vsc_bo_ready && gmem_budget.use_ib2 &&
                            !body_batch.words.empty() && !is_fb_fetch_pass &&
                            vsc_tile_draw_fit && plan_gmem_vsc_pipes(plan, vsc_plan, limits.vsc_bo_bytes);
                        const bool vsc_eligible_base = vsc_pipes_ok;
                        if (log_vsc_enabled()) {
                            const uint64_t dg = g_vsc_diag_total_gmem.fetch_add(1u, std::memory_order_relaxed) + 1u;
                            if (!vsc_bo_ready) g_vsc_diag_no_bo.fetch_add(1u, std::memory_order_relaxed);
                            else if (gmem_active_tiles <= 1u) g_vsc_diag_tile1.fetch_add(1u, std::memory_order_relaxed);
                            else if (!gmem_budget.use_ib2) g_vsc_diag_no_ib2.fetch_add(1u, std::memory_order_relaxed);
                            else if (is_fb_fetch_pass) g_vsc_diag_fb_fetch.fetch_add(1u, std::memory_order_relaxed);
                            else if (!vsc_tile_draw_fit) g_vsc_diag_few_draws.fetch_add(1u, std::memory_order_relaxed);
                            else if (!vsc_pipes_ok) g_vsc_diag_pipes.fetch_add(1u, std::memory_order_relaxed);
                            if ((dg % 500u) == 0u) {
                                std::fprintf(stderr,
                                    "[NM-V2 pid=%d] VSC-DIAG gmem=%llu vsc=%llu no_bo=%llu tile1=%llu no_ib2=%llu fb=%llu few_draws=%llu pipes=%llu unsafe_mt=%llu budget=%llu last=(%ux%u tiles=%u act=%u draws=%u ib2=%d)\n",
                                    static_cast<int>(::getpid()),
                                    static_cast<unsigned long long>(dg),
                                    static_cast<unsigned long long>(g_hw_vsc_passes.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_no_bo.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_tile1.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_no_ib2.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_fb_fetch.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_few_draws.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_pipes.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_unsafe_mt.load(std::memory_order_relaxed)),
                                    static_cast<unsigned long long>(g_vsc_diag_over_budget.load(std::memory_order_relaxed)),
                                    rp.render_width, rp.render_height, plan.total_tiles, gmem_active_tiles, pass_draw_count,
                                    gmem_budget.use_ib2 ? 1 : 0);
                            }
                        }

                        // Pre-VSC vs HW-VSC Adreno 750 policy:
                        // - Without HW VSC, 1x persistent TILE6_3 passes demote to SYSMEM to avoid
                        //   N-tile full-geometry VS replay.
                        // - With HW VSC enabled (`vsc_gmem_tiled_1x_enabled()`), multi-tile (>=3 tiles)
                        //   multi-draw (>=4 draws) 3D geometry/G-buffer passes STAY IN GMEM with HW VSC
                        //   tile-visibility culling, while 1..3 draw fullscreen quads keep SYSMEM!
                        static const bool sPreferGmemTiled1x = []() {
                            const char *e = getenv("NATIVE_METAL_PREFER_GMEM_1X");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        static const uint32_t sGmemMaxTilesNoVsc = []() -> uint32_t {
                            const char *e = getenv("NATIVE_METAL_GMEM_MAX_TILES_NO_VSC");
                            return (e && e[0] != '\0') ? static_cast<uint32_t>(strtoul(e, nullptr, 10)) : 0u;
                        }();
                        bool post_a740_gmem_clear_ubwc = false;
                        if (limits.chip_id == NM_ADRENO740_CHIP_ID &&
                            a740_gmem_clear_ubwc_enabled() &&
                            !sPreferGmemTiled1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass && !pass_has_indirect_draw) {
                            bool p_has_tiled_or_ubwc = false;
                            bool p_has_stored_linear_color = false;
                            bool p_any_load = false;
                            bool p_any_clear = false;
                            for (uint32_t k = 0; k < rp.color_count; ++k) {
                                const auto &att = rp.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                if (att.layout == NM_LAYOUT_TILED_6_3 || att.layout == NM_LAYOUT_UBWC_4) {
                                    p_has_tiled_or_ubwc = true;
                                } else if (att.layout == NM_LAYOUT_LINEAR &&
                                           att.store_action == NM_STORE_ACTION_STORE &&
                                           att.va != 0ULL) {
                                    p_has_stored_linear_color = true;
                                }
                                if (att.load_action == NM_LOAD_ACTION_LOAD) p_any_load = true;
                                if (att.load_action == NM_LOAD_ACTION_CLEAR) p_any_clear = true;
                            }
                            if (rp.has_depth_stencil) {
                                const auto &ds = rp.depth_stencil;
                                if (ds.layout == NM_LAYOUT_TILED_6_3 || ds.layout == NM_LAYOUT_UBWC_4) {
                                    p_has_tiled_or_ubwc = true;
                                }
                                if (ds.load_action == NM_LOAD_ACTION_LOAD) p_any_load = true;
                                if (ds.load_action == NM_LOAD_ACTION_CLEAR) p_any_clear = true;
                                if (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) {
                                    const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u;
                                    if (sl == NM_LOAD_ACTION_LOAD) p_any_load = true;
                                    if (sl == NM_LOAD_ACTION_CLEAR) p_any_clear = true;
                                }
                            }
                            post_a740_gmem_clear_ubwc =
                                p_has_tiled_or_ubwc && !p_has_stored_linear_color &&
                                p_any_clear && !p_any_load &&
                                ((gmem_active_tiles <= 4u && pass_draw_count <= 2048u) ||
                                 (pass_draw_count <= 8u));
                        }
                        bool all_persistent_tiled63_1x = false;
                        bool vsc_promoted_tiled63 = false;
                        if (!sPreferGmemTiled1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass) {
                            bool any_att = false;
                            bool ok = true;
                            for (uint32_t k = 0; k < rp.color_count; ++k) {
                                const auto &att = rp.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                any_att = true;
                                const bool has_io = (att.load_action == NM_LOAD_ACTION_LOAD) ||
                                                    (att.store_action == NM_STORE_ACTION_STORE);
                                if ((att.layout != NM_LAYOUT_TILED_6_3 && att.layout != NM_LAYOUT_UBWC_4) ||
                                    !has_io || att.va == 0ULL) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok && rp.has_depth_stencil) {
                                const auto &ds = rp.depth_stencil;
                                any_att = true;
                                bool has_io = (ds.load_action == NM_LOAD_ACTION_LOAD) ||
                                              (ds.store_action == NM_STORE_ACTION_STORE);
                                if (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) {
                                    const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u;
                                    const uint32_t ss = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u;
                                    if (sl == NM_LOAD_ACTION_LOAD || ss == NM_STORE_ACTION_STORE) has_io = true;
                                }
                                if ((ds.layout != NM_LAYOUT_TILED_6_3 && ds.layout != NM_LAYOUT_UBWC_4) ||
                                    !has_io || ds.va == 0ULL) {
                                    ok = false;
                                }
                                if (has_sep_stencil &&
                                    (sep_stencil.layout != NM_LAYOUT_TILED_6_3 || sep_stencil.va == 0ULL)) {
                                    ok = false;
                                }
                            }
                            bool post_any_load = false;
                            bool post_any_clear = false;
                            for (uint32_t k = 0; k < rp.color_count; ++k) {
                                const auto &att = rp.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                if (att.load_action == NM_LOAD_ACTION_LOAD) post_any_load = true;
                                if (att.load_action == NM_LOAD_ACTION_CLEAR) post_any_clear = true;
                            }
                            if (rp.has_depth_stencil && rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD) {
                                post_any_load = true;
                            }
                            all_persistent_tiled63_1x = any_att && ok && (gmem_active_tiles > 1u);
                            if (all_persistent_tiled63_1x &&
                                ((vsc_eligible_base && vsc_gmem_tiled_1x_enabled() && pass_draw_count >= 4u) ||
                                 (limits.chip_id == NM_ADRENO750_CHIP_ID && post_any_clear && !post_any_load) ||
                                 post_a740_gmem_clear_ubwc)) {
                                all_persistent_tiled63_1x = false;
                                vsc_promoted_tiled63 = true;
                            }
                        }
                        bool post_any_persistent_color = false;
                        bool post_has_transient_color = false;
                        bool post_has_transient_ds_backed = false;
                        bool post_has_memoryless_ds = false;
                        bool post_has_transient_att = false;
                        bool post_any_linear_color = false;
                        uint32_t post_linear_ls_mrts = 0u;
                        if (!sPreferGmemTiled1x && (rp.sample_count ? rp.sample_count : 1u) == 1u && !is_fb_fetch_pass) {
                            for (uint32_t k = 0; k < rp.color_count; ++k) {
                                const auto &att = rp.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                const bool has_io = (att.load_action == NM_LOAD_ACTION_LOAD) ||
                                                    (att.store_action == NM_STORE_ACTION_STORE);
                                if (!has_io) {
                                    post_has_transient_att = true;
                                    post_has_transient_color = true;
                                }
                                if (has_io && att.va != 0ULL) post_any_persistent_color = true;
                                if (att.va != 0ULL && att.layout == NM_LAYOUT_LINEAR) {
                                    post_any_linear_color = true;
                                    if (att.load_action == NM_LOAD_ACTION_LOAD &&
                                        att.store_action == NM_STORE_ACTION_STORE) {
                                        post_linear_ls_mrts += 1u;
                                    }
                                }
                            }
                            if (rp.has_depth_stencil) {
                                const auto &ds = rp.depth_stencil;
                                bool has_io = (ds.load_action == NM_LOAD_ACTION_LOAD) ||
                                              (ds.store_action == NM_STORE_ACTION_STORE);
                                if (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) {
                                    const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u;
                                    const uint32_t ss = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u;
                                    if (sl == NM_LOAD_ACTION_LOAD || ss == NM_STORE_ACTION_STORE) has_io = true;
                                }
                                if (!has_io) {
                                    post_has_transient_att = true;
                                    if (ds.va != 0ULL) {
                                        post_has_transient_ds_backed = true;
                                    } else {
                                        post_has_memoryless_ds = true;
                                    }
                                }
                                if (has_sep_stencil && sep_stencil.va == 0ULL) {
                                    post_has_transient_att = true;
                                    post_has_memoryless_ds = true;
                                }
                            }
                        }
                        const bool post_heavy_3d_transient_ds =
                            !sPreferGmemTiled1x && (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass && (gmem_active_tiles > 4u) &&
                            post_any_persistent_color && !post_has_transient_color &&
                            post_has_transient_ds_backed && !post_has_memoryless_ds &&
                            (pass_draw_count >= 32u);
                        const bool a740_vsc_promote_ok =
                            a740_vsc_promote_enabled() &&
                            vsc_eligible_base &&
                            !post_any_linear_color &&
                            (pass_draw_count >= a740_vsc_promote_min_draws());
                        const bool a740_linear_mrt_ls_demote =
                            limits.chip_id == NM_ADRENO740_CHIP_ID &&
                            a740_demote_linear_mrt_ls_enabled() &&
                            !sPreferGmemTiled1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass &&
                            (gmem_active_tiles > 1u) &&
                            (post_linear_ls_mrts >= 2u) &&
                            (pass_draw_count < 32u);
                        const uint32_t post_color_tile_limit =
                            a740_prefer_sysmem_1x_active(limits.lrz_tracker != nullptr) ? 1u : 4u;
                        const bool a740_high_tile_color_demote =
                            limits.chip_id == NM_ADRENO740_CHIP_ID &&
                            !post_a740_gmem_clear_ubwc &&
                            !a740_vsc_promote_ok &&
                            !sPreferGmemTiled1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass &&
                            (gmem_active_tiles > post_color_tile_limit) &&
                            (pass_draw_count >= 1u) &&
                            post_any_persistent_color &&
                            !post_has_transient_color &&
                            !post_has_memoryless_ds;
                        const bool base_high_tile_demote =
                            !post_a740_gmem_clear_ubwc &&
                            (all_persistent_tiled63_1x ||
                             (!sPreferGmemTiled1x && !vsc_eligible_base &&
                              (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                              !is_fb_fetch_pass && (gmem_active_tiles > 4u) &&
                              post_any_persistent_color && !post_has_transient_att &&
                              (pass_draw_count >= 4u)) ||
                             (!vsc_eligible_base && post_heavy_3d_transient_ds) ||
                             (!vsc_eligible_base &&
                              (sGmemMaxTilesNoVsc > 0u) &&
                              (gmem_active_tiles > sGmemMaxTilesNoVsc) &&
                              (pass_draw_count >= 16u)));
                        const bool high_tile_pre_vsc_demote =
                            base_high_tile_demote || a740_high_tile_color_demote || a740_linear_mrt_ls_demote;
                        bool use_hw_vsc = vsc_eligible_base && !high_tile_pre_vsc_demote &&
                                          !fb_fetch_pre_vsc_demote && !has_general_midpass_barrier &&
                                          !fb_fetch_gmem_unsupported;
                        // Record VS-only binning IB2 (skipping CP_LOAD_STATE6_FRAG FS constants/UBOs/prefetch,
                        // which hang Adreno 7XX when executed inside BINNING_PASS / CP_SET_MODE=1).
                        SegmentedBatch binning_body_batch{};
                        NmSysmemLrzState bin_lrz_result{};
                        if (use_hw_vsc) {
                            IbWriter bin_scratch(scratch_lim);
                            NmEmitStatus bst = bin_scratch.ensure_budget(
                                scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                                0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                            if (bst == NM_EMIT_OK) bst = bin_scratch.begin_pass(pass_id, true);
                            PassInnerState bin_pstate{};
                            for (size_t si = 0; bst == NM_EMIT_OK && si < fused_spans.size(); ++si) {
                                if (si > 0u) {
                                    bst = emit_metal_default_dynamic_state(bin_scratch, rp.render_width, rp.render_height);
                                    if (bst == NM_EMIT_OK) bst = bin_scratch.emit_disable_all_draw_states();
                                }
                                bin_pstate = PassInnerState{};
                                bin_pstate.rt_w = rp.render_width;
                                bin_pstate.rt_h = rp.render_height;
                                bin_pstate.ds_is_s8_only = gmem_pstate.ds_is_s8_only;
                                bin_pstate.has_depth_plane = gmem_pstate.has_depth_plane;
                                bin_pstate.has_stencil_plane = gmem_pstate.has_stencil_plane;
                                bin_pstate.color_count = rp.color_count;
                                bin_pstate.binning_only = true;
                                if (gmem_lrz_eligible && si == 0u) {
                                    bin_pstate.lrz.active = true;
                                    bin_pstate.lrz.valid = true;
                                    bin_pstate.lrz.dirty = true;
                                    bin_pstate.lrz.is_gmem_binning = true;
                                    bin_pstate.lrz.disable_write_for_rp = false;
                                    bin_pstate.lrz.prev_dir = gmem_lrz_init_prev_dir;
                                }
                                for (uint32_t j = fused_spans[si].first + 1u; bst == NM_EMIT_OK && j < fused_spans[si].second; ++j) {
                                    const uint16_t op = commands[j].opcode;
                                    if (si == 0u && op == NM_CMD_WAIT_FENCE && commands[j].inline_args[0] == 0ULL &&
                                        j < first_work_ci) {
                                        continue;
                                    }
                                    if (si == 0u && op == NM_CMD_SIGNAL_FENCE && commands[j].inline_args[0] == 0ULL &&
                                        j > last_work_ci) {
                                        continue;
                                    }
                                    bst = emit_render_pass_inner_cmd(bin_scratch, j, true, bin_pstate);
                                }
                            }
                            bin_lrz_result = bin_pstate.lrz;
                            if (bst == NM_EMIT_OK) bst = bin_scratch.end_pass(pass_id);
                            if (bst == NM_EMIT_OK) bst = bin_scratch.finish(binning_body_batch);
                            if (bst != NM_EMIT_OK || binning_body_batch.words.empty() ||
                                binning_body_batch.segments.size() != 1u ||
                                binning_body_batch.words.size() > 0xFFFFFu) {
                                use_hw_vsc = false;
                                binning_body_batch = {};
                            }
                        }
                        const uint64_t gmem_lrz_dw = gmem_lrz_eligible ? 48ULL : 0ULL;
                        const uint64_t vsc_bin_ib2_dw = use_hw_vsc
                            ? ((static_cast<uint64_t>(binning_body_batch.words.size()) + 15ULL) & ~15ULL)
                            : 0ULL;
                        const uint64_t vsc_overhead_dw = use_hw_vsc
                            ? (164ULL + 18ULL * static_cast<uint64_t>(vsc_plan.used_pipes) +
                               tile_reset_dwords(tile_reset_mask) +
                               static_cast<uint64_t>(gmem_active_tiles) * 28ULL)
                            : 0ULL;
                        const uint64_t hoisted_fence_dw =
                            (gmem_hoisted_wait_fence ? 24ULL : 0ULL) +
                            (gmem_hoisted_signal_fence ? 24ULL : 0ULL);
                        const uint64_t oq_gmem_dw = cur_pass_oq.slots.empty()
                            ? 0ULL
                            : (static_cast<uint64_t>(cur_pass_oq.extra_host_dwords()) +
                               6ULL * static_cast<uint64_t>(gmem_active_tiles));

                        // Pass A P1 (Mesa tu_cmd_buffer.cc:3733-3744): multi-tile GMEM replays the
                        // draw body once per tile, which would duplicate VS/FS UAV writes/atomics or
                        // intra-pass syncs. Cleanly fall back to Sysmem (or fail honestly if Sysmem
                        // cannot execute e.g. MSAA clear).
                        if (fb_fetch_pre_vsc_demote && can_fallback_to_sysmem(rp)) {
                            fallback_sysmem = true;
                            g_fb_guard_sysmem_demoted.fetch_add(1u, std::memory_order_relaxed);
                        } else if (high_tile_pre_vsc_demote && can_fallback_to_sysmem(rp)) {
                            if (a740_high_tile_color_demote && !base_high_tile_demote) {
                                batch_a740_high_tile_demoted += 1ULL;
                            }
                            fallback_sysmem = true;
                        } else if (has_general_midpass_barrier || fb_fetch_gmem_unsupported) {
                            if (can_fallback_to_sysmem(rp)) {
                                fallback_sysmem = true;
                            } else {
                                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                            }
                        } else if (plan.total_tiles > 1u && pass_body_unsafe_for_multitile_gmem(ci, cur_end_ci)) {
                            if (log_vsc_enabled()) g_vsc_diag_unsafe_mt.fetch_add(1u, std::memory_order_relaxed);
                            if (can_fallback_to_sysmem(rp)) {
                                fallback_sysmem = true;
                            } else {
                                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                            }
                        } else if (gmem_budget.combined_words + 72ULL + hoisted_fence_dw + vsc_overhead_dw + vsc_bin_ib2_dw + oq_gmem_dw + gmem_lrz_dw > UINT32_MAX ||
                                   gmem_budget.combined_words + 72ULL + hoisted_fence_dw + vsc_overhead_dw + vsc_bin_ib2_dw + oq_gmem_dw + gmem_lrz_dw > limits.max_dwords_per_ib) {
                            if (log_vsc_enabled()) g_vsc_diag_over_budget.fetch_add(1u, std::memory_order_relaxed);
                            if (can_fallback_to_sysmem(rp)) {
                                fallback_sysmem = true;
                            } else {
                                return NM_EMIT_ERR_OUT_OF_CAPACITY;
                            }
                        } else {
                            // If pre-VSC wanted to demote but Sysmem couldn't handle (e.g. MSAA),
                            // pack GMEM FB-fetch descriptors now so GMEM executes cleanly.
                            if (fb_fetch_pre_vsc_demote && gmem_fb_tex_count == 0u) {
                                const uint32_t eff_mask = gmem_fb_fetch_mask ? gmem_fb_fetch_mask : 1u;
                                if (!pack_fb_fetch_descriptors(rp, &plan, eff_mask,
                                                               gmem_fb_desc_words, gmem_fb_tex_count)) {
                                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                                }
                                add_gmem_fb_fetch_budget(gmem_budget, gmem_fb_desc_words.size());
                            }
                            auto count_unseen_gmem_bos = [&]() -> uint32_t {
                                uint32_t unseen = 0u;
                                for (const auto &ub : unique_bos.items) {
                                    if (!writer.has_bo_ref(ub)) unseen += 1u;
                                }
                                return unseen;
                            };
                            const uint32_t req_ib1 = static_cast<uint32_t>(
                                gmem_budget.ib1_words + 72ULL + hoisted_fence_dw + vsc_overhead_dw + oq_gmem_dw + gmem_lrz_dw);
                            const uint32_t req_ib2 = static_cast<uint32_t>(gmem_budget.ib2_words + vsc_bin_ib2_dw);
                            // If CCU is currently in GMEM mode from the prior pass and this pass
                            // requires a segment split, flush the GMEM epilogue onto the closing
                            // segment BEFORE splitting so no IB1 ever ends in GMEM CCU mode!
                            if (gmem_ccu_active &&
                                writer.would_exceed_current_segment(req_ib1, count_unseen_gmem_bos(),
                                                                    total_pass_relocs, req_ib2)) {
                                st = ensure_sysmem_ccu_mode();
                                if (st != NM_EMIT_OK) return st;
                            }
                            st = writer.prepare_segment_for_pass(
                                req_ib1,
                                count_unseen_gmem_bos(),
                                total_pass_relocs,
                                NM_IB_SEG_CONTAINS_RENDER_PASS,
                                req_ib2);
                            if (st != NM_EMIT_OK) {
                                return st;
                            }
                            st = writer.ensure_budget(req_ib1,
                                                      count_unseen_gmem_bos(),
                                                      total_pass_relocs,
                                                      NM_IB_SEG_CONTAINS_RENDER_PASS,
                                                      req_ib2);
                            if (st == NM_EMIT_ERR_OUT_OF_CAPACITY && can_fallback_to_sysmem(rp)) {
                                fallback_sysmem = true;
                            } else if (st != NM_EMIT_OK) {
                                return st;
                            }
                        }

                        if (!fallback_sysmem) {
                            if (is_fb_fetch_pass) {
                                g_fb_guard_gmem_kept.fetch_add(1u, std::memory_order_relaxed);
                            }
                            st = writer.begin_pass(pass_id, cur_unsplittable);
                            if (st != NM_EMIT_OK) return st;
                            for (const auto &sp : fused_spans) {
                                for (uint32_t j = sp.first; j <= sp.second; ++j) {
                                    st = attach_refs_for(j);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            }
                            if (!cur_pass_oq.slots.empty()) {
                                if (!limits.skip_reloc_tables && limits.oq_scratch_token.id != 0u) {
                                    st = writer.add_bo_ref(limits.oq_scratch_token);
                                    if (st != NM_EMIT_OK) return st;
                                }
                                st = emit_oq_init(writer, limits.oq_scratch_va,
                                                  static_cast<uint32_t>(cur_pass_oq.slots.size()), false);
                                if (st != NM_EMIT_OK) return st;
                            }

                            // Ensure mandatory A740 3D static init once per IB1 segment, then emit
                            // any hoisted leading WAIT_FENCE barrier -> GMEM preamble (skipping
                            // redundant CCU switch when chained from prior GMEM pass) -> serpentine
                            // tile replay -> inter-pass sync or epilogue -> hoisted trailing SIGNAL_FENCE.
                            st = writer.ensure_a740_3d_static_init();
                            if (st != NM_EMIT_OK) return st;
                            if (gmem_hoisted_wait_fence) {
                                BarrierOriginScope origin(writer, NmBarrierOrigin::Fence);
                                st = writer.emit_a740_barrier(true, true, !gmem_ccu_active);
                                if (st != NM_EMIT_OK) return st;
                            }
                            const bool gmem_fb_order =
                                raster_order_feedback || (gmem_fb_tex_count > 0u) || has_fb_fetch_barrier;
                            st = emit_gmem_pass_preamble(writer, rp, plan, gmem_fb_order, gmem_ccu_active, sep_stencil_ptr);
                            if (st != NM_EMIT_OK) return st;
                            gmem_ccu_active = true;

                            const bool gmem_has_oq = !cur_pass_oq.slots.empty();
                            const bool split_body_for_fb_load =
                                gmem_fb_tex_count > 0u && !body_fb_load_offsets.empty();
                            // Hardware VSC Binning Pass: run VS-only binning IB2 (zero CP_LOAD_STATE6_FRAG,
                            // zero ZPASS_DONE occlusion queries) once in BINNING_PASS mode to populate
                            // per-tile visibility streams (and hardware LRZ!) before tile replay!
                            const bool run_hw_vsc = use_hw_vsc && !split_body_for_fb_load &&
                                                    gmem_budget.use_ib2 && static_cast<uint32_t>(body_batch.words.size()) > 0u &&
                                                    !binning_body_batch.words.empty();

                            NmSysmemLrzState gmem_lrz_state{};
                            int32_t gmem_lrz_slot = -1;
                            if (gmem_lrz_eligible && limits.lrz_tracker) {
                                const auto &ds = rp.depth_stencil;
                                if (!gmem_lrz_is_reuse) {
                                    int32_t chosen = -1;
                                    for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                        if (limits.lrz_tracker->slots[si].depth_va == ds.va) {
                                            chosen = static_cast<int32_t>(si);
                                            break;
                                        }
                                    }
                                    if (chosen < 0) {
                                        for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                            if (!limits.lrz_tracker->slots[si].valid) {
                                                chosen = static_cast<int32_t>(si);
                                                break;
                                            }
                                        }
                                    }
                                    if (chosen < 0) {
                                        uint64_t best_seq = UINT64_MAX;
                                        for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                            if (limits.lrz_tracker->slots[si].last_use_seq < best_seq) {
                                                best_seq = limits.lrz_tracker->slots[si].last_use_seq;
                                                chosen = static_cast<int32_t>(si);
                                            }
                                        }
                                    }
                                    auto &slot = limits.lrz_tracker->slots[chosen];
                                    st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                               limits.lrz_tracker->slot_bytes, rp,
                                                               gmem_lrz_state, false, 0u);
                                    if (st != NM_EMIT_OK) return st;
                                    if (gmem_lrz_state.active) {
                                        slot.depth_va = ds.va;
                                        slot.width = rp.render_width;
                                        slot.height = rp.render_height;
                                        slot.pixel_format = ds.pixel_format;
                                        slot.clear_depth_bits = ds.clear_value[0];
                                        slot.valid = 1u;
                                        slot.prev_dir = 0u;
                                        slot.disable_write_for_rp = 0u;
                                        slot.color_written_with_z_test = 0u;
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                        gmem_lrz_slot = chosen;
                                        gmem_lrz_state.tracker_slot = chosen;
                                        gmem_lrz_state.keep_for_next_pass =
                                            run_hw_vsc &&
                                            !sDisableCrossPassLrzGmem &&
                                            (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u &&
                                            (ds.store_action == NM_STORE_ACTION_STORE);
                                    } else {
                                        invalidate_lrz_va(ds.va);
                                    }
                                } else if (gmem_lrz_reuse_slot >= 0 &&
                                           gmem_lrz_reuse_slot < static_cast<int32_t>(NM_PM4_LRZ_MAX_SLOTS)) {
                                    auto &slot = limits.lrz_tracker->slots[gmem_lrz_reuse_slot];
                                    st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                               limits.lrz_tracker->slot_bytes, rp,
                                                               gmem_lrz_state, true,
                                                               slot.clear_depth_bits);
                                    if (st != NM_EMIT_OK) return st;
                                    if (gmem_lrz_state.active) {
                                        gmem_lrz_slot = gmem_lrz_reuse_slot;
                                        gmem_lrz_state.tracker_slot = gmem_lrz_reuse_slot;
                                        gmem_lrz_state.prev_dir = slot.prev_dir;
                                        gmem_lrz_state.keep_for_next_pass = (ds.store_action == NM_STORE_ACTION_STORE);
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                    } else {
                                        slot.valid = 0u;
                                    }
                                }
                            } else if (rp.has_depth_stencil) {
                                invalidate_lrz_va(rp.depth_stencil.va);
                            }

                            // G2-1 + OPT-NM1: Append IB2 body (whole, or split after each framebuffer-
                            // fetch bind) and optional SB6_FS_TEX descriptors strictly AFTER
                            // committing this pass to its final segment.
                            uint32_t ib2_word_offset = 0u;
                            const uint32_t body_word_count = static_cast<uint32_t>(body_batch.words.size());
                            std::vector<GmemBodyChunk> body_chunks;
                            if (split_body_for_fb_load) {
                                body_chunks = split_body_at_fb_loads();
                                for (auto &ch : body_chunks) {
                                    if (!ch.use_ib2) continue;
                                    st = writer.append_ib2_block(body_batch.words.data() + ch.start, ch.count,
                                                                 &ch.ib2_off);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            } else if (gmem_budget.use_ib2 && body_word_count > 0u) {
                                st = writer.append_ib2_block(body_batch.words.data(), body_word_count,
                                                             &ib2_word_offset);
                                if (st != NM_EMIT_OK) return st;
                            }
                            uint32_t fb_desc_word_offset = 0u;
                            if (gmem_fb_tex_count > 0u) {
                                st = writer.append_ib2_block(
                                    gmem_fb_desc_words.data(),
                                    static_cast<uint32_t>(gmem_fb_desc_words.size()),
                                    &fb_desc_word_offset);
                                if (st != NM_EMIT_OK) return st;
                            }

                            uint32_t prof_gmem_start = UINT32_MAX;
                            if (t_prof.armed) {
                                st = emit_prof_ts(writer, prof_gmem_start);
                                if (st != NM_EMIT_OK) return st;
                            }
                            if (run_hw_vsc) {
                                uint32_t bin_ib2_offset = 0u;
                                const uint32_t bin_ib2_count = static_cast<uint32_t>(binning_body_batch.words.size());
                                st = writer.append_ib2_block(binning_body_batch.words.data(), bin_ib2_count,
                                                             &bin_ib2_offset);
                                if (st != NM_EMIT_OK) return st;
                                st = emit_gmem_binning_pass_begin(writer, rp, plan, vsc_plan, limits.vsc_bo_va);
                                if (st != NM_EMIT_OK) return st;
                                st = writer.emit_ib2_call(bin_ib2_offset, bin_ib2_count);
                                if (st != NM_EMIT_OK) return st;
                                st = emit_gmem_binning_pass_end(writer, limits.vsc_bo_va, gmem_lrz_state.active, &vsc_plan);
                                if (st != NM_EMIT_OK) return st;

                                const uint64_t vp = g_hw_vsc_passes.fetch_add(1u, std::memory_order_relaxed) + 1u;
                                g_hw_vsc_tiles.fetch_add(gmem_active_tiles, std::memory_order_relaxed);
                                if (vsc_promoted_tiled63) {
                                    g_hw_vsc_promoted_3d.fetch_add(1u, std::memory_order_relaxed);
                                }
                                if (vp == 1u || vp == 200u || (log_vsc_enabled() && (vp % 100u) == 0u)) {
                                    std::fprintf(stderr,
                                                 "[NM-V2 pid=%d] HW-VSC active: vsc_passes=%llu vsc_tiles=%llu promoted_3d=%llu non_vsc_gmem=%llu\n",
                                                 static_cast<int>(::getpid()),
                                                 static_cast<unsigned long long>(vp),
                                                 static_cast<unsigned long long>(g_hw_vsc_tiles.load(std::memory_order_relaxed)),
                                                 static_cast<unsigned long long>(g_hw_vsc_promoted_3d.load(std::memory_order_relaxed)),
                                                 static_cast<unsigned long long>(g_hw_vsc_non_vsc_gmem.load(std::memory_order_relaxed)));
                                }
                            } else {
                                g_hw_vsc_non_vsc_gmem.fetch_add(1u, std::memory_order_relaxed);
                            }
                            const NmA740GmemClipRect *tile_clip =
                                scissor_clip.active ? &scissor_clip.rect : nullptr;
                            bool is_first_tile = true;
                            for (uint32_t ty = 0; ty < plan.tile_count_y; ++ty) {
                                for (uint32_t ix = 0; ix < plan.tile_count_x; ++ix) {
                                    const uint32_t tx = (ty & 1u) ? (plan.tile_count_x - 1u - ix) : ix;
                                    if (scissor_clip.active && !gmem_tile_hits_clip(plan, scissor_clip.rect, tx, ty)) {
                                        continue;
                                    }
                                    // After HW VSC binning pass ran body_batch, reset mutated dynamic
                                    // state on Tile #0 as well so binning-pass state never leaks!
                                    const uint32_t cur_reset_mask =
                                        (is_first_tile && !run_hw_vsc) ? 0u : tile_reset_mask;
                                    st = emit_gmem_tile_begin(writer, rp, plan, tx, ty,
                                                              cur_reset_mask,
                                                              fb_desc_word_offset, gmem_fb_tex_count,
                                                              !split_body_for_fb_load, tile_clip,
                                                              run_hw_vsc ? &vsc_plan : nullptr,
                                                              gmem_has_oq, sep_stencil_ptr);
                                    is_first_tile = false;
                                    if (st != NM_EMIT_OK) return st;
                                    if (split_body_for_fb_load) {
                                        for (const auto &ch : body_chunks) {
                                            if (ch.count > 0u) {
                                                st = ch.use_ib2
                                                    ? writer.emit_ib2_call(ch.ib2_off, ch.count)
                                                    : writer.emit_raw_words(body_batch.words.data() + ch.start,
                                                                            ch.count);
                                                if (st != NM_EMIT_OK) return st;
                                            }
                                            if (ch.load_fb_after) {
                                                st = writer.emit_fs_tex_indirect_load(fb_desc_word_offset,
                                                                                      gmem_fb_tex_count);
                                                if (st != NM_EMIT_OK) return st;
                                            }
                                        }
                                    } else if (body_word_count > 0u) {
                                        if (gmem_budget.use_ib2) {
                                            st = writer.emit_ib2_call(ib2_word_offset, body_word_count);
                                        } else {
                                            st = writer.emit_raw_words(body_batch.words.data(), body_word_count);
                                        }
                                        if (st != NM_EMIT_OK) return st;
                                    }
                                    st = emit_gmem_tile_end_mrt(writer, rp, plan, resolve_colors, resolve_mask,
                                                                tile_clip, run_hw_vsc, gmem_has_oq, sep_stencil_ptr);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            }

                            const bool gmem_lrz_was_active = gmem_lrz_state.active;
                            if (gmem_lrz_state.active) {
                                const bool lrz_remained_valid =
                                    run_hw_vsc ? (bin_lrz_result.valid && gmem_pstate.lrz.valid)
                                               : (gmem_lrz_is_reuse && gmem_pstate.lrz.valid);
                                gmem_lrz_state.valid = lrz_remained_valid;
                                const uint8_t final_dir =
                                    (run_hw_vsc && bin_lrz_result.prev_dir != 0u)
                                        ? bin_lrz_result.prev_dir
                                        : gmem_pstate.lrz.prev_dir;
                                const bool keep_next = gmem_lrz_state.keep_for_next_pass;
                                st = emit_sysmem_lrz_end(writer, gmem_lrz_state);
                                if (st != NM_EMIT_OK) return st;
                                if (limits.lrz_tracker && gmem_lrz_slot >= 0 &&
                                    gmem_lrz_slot < static_cast<int32_t>(NM_PM4_LRZ_MAX_SLOTS)) {
                                    auto &slot = limits.lrz_tracker->slots[gmem_lrz_slot];
                                    if (keep_next && lrz_remained_valid) {
                                        slot.valid = 1u;
                                        slot.prev_dir = final_dir;
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                    } else {
                                        slot.valid = 0u;
                                    }
                                }
                            }
                            // Always emit full GMEM pass epilogue (CACHE_FLUSH7 + CCU clean/inv + WFI)
                            // on BOTH A740 and A750 so UCHE/SSBO/image writes stay coherent across
                            // pass boundaries even if the next pass demotes to SYSMEM or splits segments.
                            st = emit_gmem_pass_epilogue(writer);
                            if (st != NM_EMIT_OK) return st;
                            if (gmem_has_oq) {
                                st = emit_oq_epilogue(writer, limits.oq_scratch_va, cur_pass_oq.vis_buf_va,
                                                      cur_pass_oq.vis_accumulate, cur_pass_oq.slots.data(),
                                                      static_cast<uint32_t>(cur_pass_oq.slots.size()));
                                if (st != NM_EMIT_OK) return st;
                            }
                            gmem_ccu_active = false;
                            if (gmem_hoisted_signal_fence) {
                                BarrierOriginScope origin(writer, NmBarrierOrigin::Fence);
                                st = writer.emit_a740_barrier(true, true, !gmem_ccu_active);
                                if (st != NM_EMIT_OK) return st;
                            }
                            st = writer.end_pass(pass_id);
                            if (st != NM_EMIT_OK) return st;
                            if (t_prof.armed && prof_gmem_start != UINT32_MAX && t_prof.entries.size() < 512u) {
                                uint32_t prof_gmem_end = UINT32_MAX;
                                st = emit_prof_ts(writer, prof_gmem_end);
                                if (st != NM_EMIT_OK) return st;
                                NmPm4PassProfileEntry pe{};
                                pe.kind = 1u;
                                pe.width = rp.render_width;
                                pe.height = rp.render_height;
                                pe.draws = static_cast<uint16_t>(std::min<uint32_t>(pass_draw_count, 65535u));
                                pe.mrt = static_cast<uint16_t>(rp.color_count);
                                pe.tiles = static_cast<uint16_t>(std::min<uint32_t>(gmem_active_tiles, 65535u));
                                pe.flags = pack_rp_prof_flags(rp, run_hw_vsc, gmem_lrz_was_active);
                                pe.c0_fmt = rp.color_count > 0u ? rp.colors[0].pixel_format : 0u;
                                pe.ds_fmt = rp.has_depth_stencil ? rp.depth_stencil.pixel_format : 0u;
                                pe.ts_start_slot = prof_gmem_start;
                                pe.ts_end_slot = prof_gmem_end;
                                pe.barriers_before = t_prof.cur_barriers;
                                pe.fs_stats = gmem_pstate.prof_fs_stats;
                                t_prof.cur_barriers = 0u;
                                t_prof.entries.push_back(pe);
                            }
                            batch_gmem_emitted += 1ULL;
                            if (rp.sample_count > 1u) {
                                batch_msaa_gmem_emitted += 1ULL;
                            }
                            cur_pass_oq = PassOqState{};
                            cur_pass_state = PassInnerState{};
                            ci = cur_end_ci;
                            break;
                        }
                        // Large inlined tile replay exceeded max_dwords_per_ib (#214.4): cleanly
                        // auto-downgrade this DDR-backed render pass to SYSMEM direct rendering.
                        rp.render_mode = NM_RENDER_MODE_SYSMEM;
                    }

                    // Entering SYSMEM render pass: ensure CCU is restored to SYSMEM mode first!
                    st = ensure_sysmem_ccu_mode();
                    if (st != NM_EMIT_OK) return st;

                    // Sysmem MSAA Clear + Framebuffer-Fetch support: A740/A750 A2D (CP_BLIT) cannot
                    // clear dst.samples > 1 directly, so when a Sysmem MSAA pass clears any color,
                    // depth, or stencil attachment, emit an empty-body GMEM Clear+Store pre-pass
                    // (using hardware BLIT_EVENT_CLEAR + BLIT_EVENT_STORE to DDR) and switch the
                    // cleared attachments to LOAD for the Sysmem pass.
                    NmMsaaSysmemClearPrepassPlan pre_plan{};
                    g_pm4_last_tag = "clear_prepass_plan";
                    st = plan_msaa_sysmem_clear_prepass(rp, &pre_plan);
                    if (st != NM_EMIT_OK) {
                        return st;
                    }
                    const bool need_msaa_gmem_clear_prepass = pre_plan.needed;
                    const NmRenderPassBeginPayload &clear_prepass_rp = pre_plan.rp;
                    const NmA740GmemTilePlan &clear_prepass_plan = pre_plan.tile_plan;
                    const uint32_t clear_prepass_dwords = pre_plan.est_dwords;

                    // Before entering a Sysmem render pass (native or GMEM->Sysmem fallback),
                    // look ahead to NM_CMD_END_PASS, pack optional SYSMEM SB6_FS_TEX descriptors
                    // (for [[color(0..7)]] MSAA / Sysmem FB-fetch), and legally split if needed.
                    std::vector<uint32_t> sys_fb_desc_words;
                    uint32_t sys_fb_tex_count = 0u;
                    bool sys_fb_raster_order = raster_order_feedback;
                    bool sys_has_any_barrier = false;
                    {
                        uint32_t sys_end = hdr.command_count;
                        for (uint32_t j = ci + 1u; j < hdr.command_count; ++j) {
                            if (commands[j].opcode == NM_CMD_BEGIN_PASS) break;
                            if (commands[j].opcode == NM_CMD_END_PASS &&
                                static_cast<uint32_t>(commands[j].inline_args[0]) == pass_id) {
                                sys_end = j;
                                break;
                            }
                        }
                        if (sys_end < hdr.command_count) {
                            bool sys_has_fb_fetch_barrier = false;
                            for (uint32_t j = ci + 1u; j < sys_end; ++j) {
                                if (commands[j].opcode == NM_CMD_BARRIER) {
                                    sys_has_any_barrier = true;
                                    if (commands[j].inline_args[0] == 1ULL && commands[j].inline_args[1] == 0ULL) {
                                        sys_has_fb_fetch_barrier = true;
                                    }
                                }
                            }
                            const uint32_t sys_fb_mask = scan_pass_fb_fetch_mask(ci, sys_end);
                            if (rp.reserved > 1u && (sys_fb_mask != 0u || sys_has_fb_fetch_barrier)) {
                                g_pm4_last_tag = "sys_fb_layered";
                                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                            }
                            if (sys_fb_mask != 0u) {
                                if (!pack_fb_fetch_descriptors(rp, nullptr, sys_fb_mask,
                                                               sys_fb_desc_words, sys_fb_tex_count)) {
                                    g_pm4_last_tag = "sys_fb_pack";
                                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                                }
                                sys_fb_raster_order = true;
                            }
                            uint64_t est_dw = 1808ULL + static_cast<uint64_t>(clear_prepass_dwords) + 48ULL +
                                ((sys_fb_tex_count > 0u || sys_fb_raster_order) ? 16ULL : 0ULL) +
                                100ULL * static_cast<uint64_t>(std::popcount(resolve_mask)) +
                                static_cast<uint64_t>(cur_pass_oq.extra_host_dwords());
                            PassTokenList unseen_bos;
                            uint32_t pass_relocs = 0u;
                            if (limits.skip_reloc_tables) {
                                for (uint32_t j = ci + 1u; j < sys_end; ++j) {
                                    est_dw += estimate_inner_cmd_dwords(j);
                                }
                            } else {
                                auto note_unseen = [&](const NmResourceToken &tok) {
                                    if (tok.id == 0 || writer.has_bo_ref(tok)) return;
                                    unseen_bos.add(tok);
                                };
                                for (uint32_t j = ci; j <= sys_end; ++j) {
                                    if (j > ci && j < sys_end) {
                                        est_dw += estimate_inner_cmd_dwords(j);
                                    }
                                    const auto &c = commands[j];
                                    for (uint32_t r = 0; r < c.resource_count; ++r) {
                                        note_unseen(resources[c.resource_start + r].token);
                                    }
                                    for (const auto &rel : relocs_by_cmd[j]) {
                                        note_unseen(resources[rel.resource_index].token);
                                        pass_relocs += 1u;
                                    }
                                }
                                if (!cur_pass_oq.slots.empty() && limits.oq_scratch_token.id != 0u) {
                                    note_unseen(limits.oq_scratch_token);
                                }
                            }
                            if (!cur_pass_oq.slots.empty()) {
                                for (uint32_t j = ci + 1u; j < sys_end; ++j) {
                                    const uint16_t dop = commands[j].opcode;
                                    if (dop == NM_CMD_DRAW_PRIMITIVES ||
                                        dop == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                                        dop == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                        dop == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                        est_dw += 8ULL;
                                    }
                                }
                            }
                            const uint32_t est_dw32 =
                                (est_dw > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(est_dw);
                            st = writer.prepare_segment_for_pass(
                                est_dw32,
                                static_cast<uint32_t>(unseen_bos.size()),
                                pass_relocs,
                                NM_IB_SEG_CONTAINS_RENDER_PASS,
                                static_cast<uint32_t>(sys_fb_desc_words.size()));
                            if (st != NM_EMIT_OK) return st;
                        }
                    }

                    const uint32_t oq_init_dw = cur_pass_oq.slots.empty()
                        ? 0u : (1u + 5u * static_cast<uint32_t>(cur_pass_oq.slots.size()));
                    const uint32_t oq_extra_bo =
                        (!cur_pass_oq.slots.empty() && !limits.skip_reloc_tables &&
                         limits.oq_scratch_token.id != 0u &&
                         !writer.has_bo_ref(limits.oq_scratch_token)) ? 1u : 0u;
                    st = writer.ensure_budget(1820u + clear_prepass_dwords + oq_init_dw +
                                                  ((sys_fb_tex_count > 0u || sys_fb_raster_order) ? 16u : 0u),
                                              count_new_bos_for(writer, ci) + oq_extra_bo, n_relocs,
                                              NM_IB_SEG_CONTAINS_RENDER_PASS,
                                              static_cast<uint32_t>(sys_fb_desc_words.size()));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.begin_pass(pass_id, unsplittable);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_cmd_refs();
                    if (st != NM_EMIT_OK) return st;
                    if (!cur_pass_oq.slots.empty() && !limits.skip_reloc_tables &&
                        limits.oq_scratch_token.id != 0u) {
                        st = writer.add_bo_ref(limits.oq_scratch_token);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (need_msaa_gmem_clear_prepass) {
                        const NmRenderPassAttachmentDesc *pre_sep_ptr =
                            pre_plan.has_sep_stencil ? &pre_plan.sep_stencil : nullptr;
                        st = writer.ensure_a740_3d_static_init();
                        if (st != NM_EMIT_OK) return st;
                        st = emit_gmem_pass_preamble(writer, clear_prepass_rp, clear_prepass_plan, false, false, pre_sep_ptr);
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t ty = 0; ty < clear_prepass_plan.tile_count_y; ++ty) {
                            for (uint32_t ix = 0; ix < clear_prepass_plan.tile_count_x; ++ix) {
                                const uint32_t tx = (ty & 1u) ? (clear_prepass_plan.tile_count_x - 1u - ix) : ix;
                                st = emit_gmem_tile_begin(writer, clear_prepass_rp, clear_prepass_plan, tx, ty, 0u,
                                                          0u, 0u, true, nullptr, nullptr, false, pre_sep_ptr);
                                if (st != NM_EMIT_OK) return st;
                                st = emit_gmem_tile_end_mrt(writer, clear_prepass_rp, clear_prepass_plan, nullptr, 0u,
                                                            nullptr, false, false, pre_sep_ptr);
                                if (st != NM_EMIT_OK) return st;
                            }
                        }
                        st = emit_gmem_pass_epilogue(writer);
                        if (st != NM_EMIT_OK) return st;
                        {
                            BarrierOriginScope origin(writer, NmBarrierOrigin::GmemPass);
                            st = writer.emit_a740_barrier(true, true, true);
                        }
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t i = 0; i < rp.color_count; ++i) {
                            if (rp.colors[i].pixel_format != NM_FMT_NONE &&
                                rp.colors[i].load_action == NM_LOAD_ACTION_CLEAR) {
                                rp.colors[i].load_action = NM_LOAD_ACTION_LOAD;
                            }
                        }
                        if (rp.has_depth_stencil) {
                            auto &ds = rp.depth_stencil;
                            const bool is_s8 = (ds.pixel_format == NM_FMT_STENCIL8);
                            const bool has_s = is_s8 || (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) || has_sep_stencil;
                            if (!is_s8 && ds.load_action == NM_LOAD_ACTION_CLEAR) {
                                ds.load_action = NM_LOAD_ACTION_LOAD;
                            }
                            if (has_s) {
                                const uint32_t s_load = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                    ? ((ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                    : ds.load_action;
                                const uint32_t s_store = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                    ? ((ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                    : ds.store_action;
                                if (s_load == NM_LOAD_ACTION_CLEAR) {
                                    ds.flags = NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                                               ((static_cast<uint32_t>(NM_LOAD_ACTION_LOAD) & NM_ATT_FLAG_STENCIL_LOAD_MASK)
                                                << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                                               ((s_store & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                                << NM_ATT_FLAG_STENCIL_STORE_SHIFT) |
                                               (has_sep_stencil ? NM_ATT_FLAG_HAS_SEPARATE_STENCIL : 0u);
                                    if (has_sep_stencil) {
                                        sep_stencil.load_action = NM_LOAD_ACTION_LOAD;
                                    }
                                }
                            }
                        }
                    }
                    st = emit_sysmem_render_pass_begin_mrt(writer, rp, resolve_colors, resolve_mask,
                                                           sys_fb_raster_order, sep_stencil_ptr);
                    if (st != NM_EMIT_OK) return st;
                    if (t_prof.armed && t_prof.entries.size() < 512u) {
                        uint32_t prof_sys_start = UINT32_MAX;
                        st = emit_prof_ts(writer, prof_sys_start);
                        if (st != NM_EMIT_OK) return st;
                        NmPm4PassProfileEntry pe{};
                        pe.kind = 2u;
                        pe.width = rp.render_width;
                        pe.height = rp.render_height;
                        pe.draws = 0u;
                        pe.mrt = static_cast<uint16_t>(rp.color_count);
                        pe.tiles = 0u;
                        pe.flags = pack_rp_prof_flags(rp, false, false);
                        if (sys_fb_raster_order) pe.flags |= (1u << 10);
                        if (sys_has_any_barrier) pe.flags |= (1u << 11);
                        if (raster_order_feedback) pe.flags |= (1u << 12);
                        pe.c0_fmt = rp.color_count > 0u ? rp.colors[0].pixel_format : 0u;
                        pe.ds_fmt = rp.has_depth_stencil ? rp.depth_stencil.pixel_format : 0u;
                        pe.ts_start_slot = prof_sys_start;
                        pe.ts_end_slot = UINT32_MAX;
                        pe.barriers_before = t_prof.cur_barriers;
                        t_prof.cur_barriers = 0u;
                        t_prof.open_sysmem_idx = static_cast<int32_t>(t_prof.entries.size());
                        t_prof.entries.push_back(pe);
                    }
                    if (!cur_pass_oq.slots.empty()) {
                        st = emit_oq_init(writer, limits.oq_scratch_va,
                                          static_cast<uint32_t>(cur_pass_oq.slots.size()), true);
                        if (st != NM_EMIT_OK) return st;
                        cur_pass_state.oq_vis_buf_va = cur_pass_oq.vis_buf_va;
                        cur_pass_state.oq_vis_buf_size = cur_pass_oq.vis_buf_size;
                        cur_pass_state.oq_scratch_va = limits.oq_scratch_va;
                        cur_pass_state.oq_slots = &cur_pass_oq.slots;
                    }
                    batch_sysmem_emitted += 1ULL;
                    // Adreno 750/A7XX Sysmem Hardware LRZ (intra-pass CLEAR + cross-pass LOAD persistence
                    // across Depth Pre-Pass -> G-Buffer Pass, with instant A/B kill-switches).
                    static const bool sDisableLrz = []() {
                        const char *e = getenv("NATIVE_METAL_DISABLE_LRZ");
                        return e && e[0] != '\0' && e[0] != '0';
                    }();
                    static const bool sDisableCrossPassLrz = []() {
                        const char *e = getenv("NATIVE_METAL_DISABLE_CROSS_PASS_LRZ");
                        return e && e[0] != '\0' && e[0] != '0';
                    }();
                    const bool lrz_pass_env_ok =
                        !sDisableLrz && !sys_fb_raster_order && !sys_has_any_barrier && !need_msaa_gmem_clear_prepass;
                    if (limits.lrz_tracker && limits.lrz_tracker->slot_bytes >= 0x2000u) {
                        if (lrz_pass_env_ok && rp.has_depth_stencil && rp.depth_stencil.va != 0ULL) {
                            const auto &ds = rp.depth_stencil;
                            if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                                int32_t chosen = -1;
                                for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                    if (limits.lrz_tracker->slots[si].depth_va == ds.va) {
                                        chosen = static_cast<int32_t>(si);
                                        break;
                                    }
                                }
                                if (chosen < 0) {
                                    for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                        if (!limits.lrz_tracker->slots[si].valid) {
                                            chosen = static_cast<int32_t>(si);
                                            break;
                                        }
                                    }
                                }
                                if (chosen < 0) {
                                    uint64_t best_seq = UINT64_MAX;
                                    for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                        if (limits.lrz_tracker->slots[si].last_use_seq < best_seq) {
                                            best_seq = limits.lrz_tracker->slots[si].last_use_seq;
                                            chosen = static_cast<int32_t>(si);
                                        }
                                    }
                                }
                                auto &slot = limits.lrz_tracker->slots[chosen];
                                st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                           limits.lrz_tracker->slot_bytes, rp,
                                                           cur_pass_state.lrz, false, 0u);
                                if (st != NM_EMIT_OK) return st;
                                if (cur_pass_state.lrz.active) {
                                    slot.depth_va = ds.va;
                                    slot.width = rp.render_width;
                                    slot.height = rp.render_height;
                                    slot.pixel_format = ds.pixel_format;
                                    slot.clear_depth_bits = ds.clear_value[0];
                                    slot.valid = 1u;
                                    slot.prev_dir = 0u;
                                    slot.disable_write_for_rp = 0u;
                                    slot.color_written_with_z_test = 0u;
                                    slot.last_use_seq = ++limits.lrz_tracker->seq;
                                    cur_pass_state.lrz.tracker_slot = chosen;
                                    cur_pass_state.lrz.keep_for_next_pass =
                                        !sDisableCrossPassLrz &&
                                        (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u &&
                                        (ds.store_action == NM_STORE_ACTION_STORE);
                                    if (sLogLrzMiss && rp.render_width == 512u && rp.render_height == 384u) {
                                        const uint32_t n = g_lrz_miss_log_cnt.fetch_add(1u, std::memory_order_relaxed);
                                        if (n < 120u) {
                                            std::fprintf(stderr,
                                                         "[NM-LRZ] CLEAR slot=%d va=0x%llx fmt=%u %ux%u store=%u keep=%d\n",
                                                         chosen, static_cast<unsigned long long>(ds.va),
                                                         ds.pixel_format, rp.render_width, rp.render_height,
                                                         ds.store_action, cur_pass_state.lrz.keep_for_next_pass ? 1 : 0);
                                        }
                                    }
                                } else {
                                    invalidate_lrz_va(ds.va);
                                }
                            } else if (ds.load_action == NM_LOAD_ACTION_LOAD &&
                                       !sDisableCrossPassLrz &&
                                       (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u) {
                                int32_t found = -1;
                                for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                    const auto &s = limits.lrz_tracker->slots[si];
                                    if (s.valid && s.depth_va == ds.va &&
                                        s.width == rp.render_width && s.height == rp.render_height &&
                                        lrz_depth_formats_compatible(s.pixel_format, ds.pixel_format)) {
                                        found = static_cast<int32_t>(si);
                                        break;
                                    }
                                }
                                if (found >= 0) {
                                    auto &slot = limits.lrz_tracker->slots[found];
                                    st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                               limits.lrz_tracker->slot_bytes, rp,
                                                               cur_pass_state.lrz, true,
                                                               slot.clear_depth_bits);
                                    if (st != NM_EMIT_OK) return st;
                                    if (cur_pass_state.lrz.active) {
                                        cur_pass_state.lrz.prev_dir = slot.prev_dir;
                                        // Per Mesa tu_lrz_begin_renderpass (tu_lrz.cc:418), disable_write_for_rp
                                        // is scoped per render pass rather than carried across passes.
                                        cur_pass_state.lrz.disable_write_for_rp = false;
                                        cur_pass_state.lrz.color_written_with_z_test = false;
                                        cur_pass_state.lrz.tracker_slot = found;
                                        cur_pass_state.lrz.keep_for_next_pass = (ds.store_action == NM_STORE_ACTION_STORE);
                                        cur_pass_state.lrz.read_only_keep_eligible =
                                            (ds.store_action == NM_STORE_ACTION_DONT_CARE);
                                        cur_pass_state.lrz.depth_written_in_pass = false;
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                    } else {
                                        slot.valid = 0u;
                                    }
                                } else if (sLogLrzMiss && rp.render_width == 512u && rp.render_height == 384u) {
                                    const uint32_t n = g_lrz_miss_log_cnt.fetch_add(1u, std::memory_order_relaxed);
                                    if (n < 120u) {
                                        int32_t same_va_slot = -1;
                                        for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
                                            if (limits.lrz_tracker->slots[si].depth_va == ds.va) {
                                                same_va_slot = static_cast<int32_t>(si);
                                                break;
                                            }
                                        }
                                        if (same_va_slot >= 0) {
                                            const auto &s = limits.lrz_tracker->slots[same_va_slot];
                                            std::fprintf(stderr,
                                                         "[NM-LRZ] MISS_LOAD va=0x%llx fmt=%u %ux%u mrt=%u store=%u | slot=%d valid=%u s_fmt=%u s_wh=%ux%u\n",
                                                         static_cast<unsigned long long>(ds.va), ds.pixel_format,
                                                         rp.render_width, rp.render_height, rp.color_count,
                                                         ds.store_action, same_va_slot, s.valid, s.pixel_format,
                                                         s.width, s.height);
                                        } else {
                                            std::fprintf(stderr,
                                                         "[NM-LRZ] MISS_LOAD va=0x%llx fmt=%u %ux%u mrt=%u store=%u | NO_SLOT_EVER_CLEARED\n",
                                                         static_cast<unsigned long long>(ds.va), ds.pixel_format,
                                                         rp.render_width, rp.render_height, rp.color_count,
                                                         ds.store_action);
                                        }
                                    }
                                }
                            } else {
                                invalidate_lrz_va(ds.va);
                            }
                        } else if (rp.has_depth_stencil) {
                            invalidate_lrz_va(rp.depth_stencil.va);
                        }
                    } else if (lrz_pass_env_ok &&
                               limits.lrz_scratch_va != 0ULL &&
                               limits.lrz_scratch_bytes > 0u) {
                        st = emit_sysmem_lrz_begin(writer, limits.lrz_scratch_va, limits.lrz_scratch_bytes,
                                                   rp, cur_pass_state.lrz, false, 0u);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (t_prof.armed && cur_pass_state.lrz.active &&
                        t_prof.open_sysmem_idx >= 0 &&
                        static_cast<size_t>(t_prof.open_sysmem_idx) < t_prof.entries.size()) {
                        t_prof.entries[static_cast<size_t>(t_prof.open_sysmem_idx)].flags |= (1u << 1);
                    }
                    if (sys_fb_tex_count > 0u) {
                        uint32_t sys_fb_off = 0u;
                        st = writer.append_ib2_block(sys_fb_desc_words.data(),
                                                     static_cast<uint32_t>(sys_fb_desc_words.size()),
                                                     &sys_fb_off);
                        if (st != NM_EMIT_OK) return st;
                        // No load here: the first pipeline bind's SP_UPDATE_CNTL(.fs_state = 1)
                        // would drop it. Each framebuffer-fetch bind loads these descriptors.
                        cur_pass_state.fb_tex_desc_off = sys_fb_off;
                        cur_pass_state.fb_tex_count = sys_fb_tex_count;
                    }
                    if (sys_fb_tex_count > 0u || sys_fb_raster_order) {
                        // Match gmem_a740.cpp:2570-2585 pre-Draw-#0 FB-fetch sync:
                        // Clean dirty CCU Color / blit lines (from A2D LoadAction::Clear or an
                        // earlier SYSMEM pass whose end-of-pass flush was skipped) and invalidate
                        // L2 UCHE so Draw #0 TPL1 [[color(0..7)]] / self-feedback reads never
                        // observe stale UCHE or unflushed CCU lines.
                        st = writer.emit_a740_fb_fetch_barrier();
                        if (st != NM_EMIT_OK) return st;
                    }
                    active_sysmem_w = rp.render_width;
                    active_sysmem_h = rp.render_height;
                    cur_pass_state.rt_w = rp.render_width;
                    cur_pass_state.rt_h = rp.render_height;
                    cur_pass_state.ds_is_s8_only =
                        rp.has_depth_stencil && (rp.depth_stencil.pixel_format == NM_FMT_STENCIL8);
                    cur_pass_state.has_depth_plane =
                        rp.has_depth_stencil && !cur_pass_state.ds_is_s8_only;
                    cur_pass_state.has_stencil_plane =
                        rp.has_depth_stencil &&
                        (rp.depth_stencil.pixel_format == NM_FMT_STENCIL8 ||
                         rp.depth_stencil.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
                         has_sep_stencil);
                    cur_pass_state.color_count = rp.color_count;
                    active_sysmem_samples = rp.sample_count ? rp.sample_count : 1u;
                    for (uint32_t i = 0; i < rp.color_count; ++i) {
                        if ((resolve_mask & (1u << i)) != 0u &&
                            (rp.colors[i].store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                             rp.colors[i].store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE)) {
                            active_sysmem_resolve_mask |= (1u << i);
                            active_sysmem_src[i] = rp.colors[i];
                            active_sysmem_dst[i] = resolve_colors[i];
                        }
                    }
                } else {
                    st = ensure_sysmem_ccu_mode();
                    if (st != NM_EMIT_OK) return st;
                    st = writer.ensure_budget(4, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.begin_pass(pass_id, unsplittable);
                    if (st != NM_EMIT_OK) return st;
                    const uint32_t marker = pack_set_marker(RM6_DIRECT_RENDER);
                    st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_END_PASS: {
                if (!writer.in_pass()) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t pass_id = static_cast<uint32_t>(cmd.inline_args[0]);
                const uint32_t resolve_cnt = static_cast<uint32_t>(std::popcount(active_sysmem_resolve_mask));
                const uint32_t oq_end_dw = cur_pass_oq.slots.empty()
                    ? 0u : (cur_pass_oq.extra_host_dwords() + 8u);
                const uint32_t end_budget = 64u + 100u * resolve_cnt + oq_end_dw;
                st = writer.ensure_budget(end_budget, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st != NM_EMIT_OK) return st;
                if (cur_pass_state.oq_hw_open && cur_pass_state.oq_slot_idx >= 0) {
                    const uint64_t close_va = limits.oq_scratch_va +
                        static_cast<uint64_t>(cur_pass_state.oq_slot_idx) * 32ULL;
                    st = emit_oq_end(writer, close_va);
                    if (st != NM_EMIT_OK) return st;
                    cur_pass_state.oq_hw_open = false;
                }
                if (cur_pass_state.lrz.active) {
                    const int32_t slot_idx = cur_pass_state.lrz.tracker_slot;
                    if (!cur_pass_state.lrz.keep_for_next_pass &&
                        cur_pass_state.lrz.read_only_keep_eligible &&
                        !cur_pass_state.lrz.depth_written_in_pass &&
                        cur_pass_state.lrz.valid) {
                        cur_pass_state.lrz.keep_for_next_pass = true;
                    }
                    const bool keep_next = cur_pass_state.lrz.keep_for_next_pass;
                    st = emit_sysmem_lrz_end(writer, cur_pass_state.lrz);
                    if (st != NM_EMIT_OK) return st;
                    if (limits.lrz_tracker && slot_idx >= 0 &&
                        slot_idx < static_cast<int32_t>(NM_PM4_LRZ_MAX_SLOTS)) {
                        auto &slot = limits.lrz_tracker->slots[slot_idx];
                        if (keep_next && cur_pass_state.lrz.valid) {
                            slot.valid = 1u;
                            slot.prev_dir = cur_pass_state.lrz.prev_dir;
                            slot.disable_write_for_rp = cur_pass_state.lrz.disable_write_for_rp ? 1u : 0u;
                            slot.color_written_with_z_test = cur_pass_state.lrz.color_written_with_z_test ? 1u : 0u;
                        } else {
                            slot.valid = 0u;
                        }
                    }
                }
                st = emit_sysmem_render_pass_end(writer);
                if (st != NM_EMIT_OK) return st;
                if (!cur_pass_oq.slots.empty()) {
                    st = emit_oq_epilogue(writer, limits.oq_scratch_va, cur_pass_oq.vis_buf_va,
                                          cur_pass_oq.vis_accumulate, cur_pass_oq.slots.data(),
                                          static_cast<uint32_t>(cur_pass_oq.slots.size()));
                    if (st != NM_EMIT_OK) return st;
                }
                if (active_sysmem_resolve_mask != 0u) {
                    // Ensure SYSMEM RB color writes are flushed & UCHE invalidated before TPL1 MSAA resolve!
                    BarrierOriginScope origin_resolve(writer, NmBarrierOrigin::SysmemPass);
                    st = writer.emit_a740_barrier_ex(true, true, true,
                                                     NM_STAGE_COLOR_OUTPUT, NM_STAGE_BLIT, 1u);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        if ((active_sysmem_resolve_mask & (1u << i)) == 0u) continue;
                        st = emit_sysmem_msaa_resolve(writer, active_sysmem_src[i], active_sysmem_dst[i],
                                                      active_sysmem_w, active_sysmem_h,
                                                      active_sysmem_samples);
                        if (st != NM_EMIT_OK) return st;
                    }
                    active_sysmem_resolve_mask = 0u;
                }
                st = writer.end_pass(pass_id);
                if (st != NM_EMIT_OK) return st;
                if (t_prof.armed && t_prof.open_sysmem_idx >= 0 &&
                    static_cast<size_t>(t_prof.open_sysmem_idx) < t_prof.entries.size()) {
                    auto &pe = t_prof.entries[static_cast<size_t>(t_prof.open_sysmem_idx)];
                    if (cur_pass_state.lrz.active) pe.flags |= (1u << 1);
                    pe.fs_stats = cur_pass_state.prof_fs_stats;
                    st = emit_prof_ts(writer, pe.ts_end_slot);
                    if (st != NM_EMIT_OK) return st;
                    t_prof.open_sysmem_idx = -1;
                }
                cur_pass_oq = PassOqState{};
                cur_pass_state = PassInnerState{};
                break;
            }

            case NM_CMD_BIND_RENDER_PIPELINE:
            case NM_CMD_SET_VIEWPORT_SCISSOR:
            case NM_CMD_SET_VERTEX_BUFFERS:
            case NM_CMD_SET_DEPTH_STENCIL_STATE:
            case NM_CMD_SET_DEPTH_BIAS:
            case NM_CMD_SET_VISIBILITY_RESULT:
            case NM_CMD_SET_BLEND_COLOR:
            case NM_CMD_SET_GRAPHICS_CONSTANTS:
            case NM_CMD_SET_GRAPHICS_BINDLESS:
            case NM_CMD_SET_SHADER_UBO:
            case NM_CMD_SET_FS_PREFETCH:
            case NM_CMD_DRAW_PRIMITIVES:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES:
            case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
            case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT: {
                if (t_prof.armed && t_prof.open_sysmem_idx >= 0 &&
                    static_cast<size_t>(t_prof.open_sysmem_idx) < t_prof.entries.size() &&
                    (cmd.opcode == NM_CMD_DRAW_PRIMITIVES ||
                     cmd.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                     cmd.opcode == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                     cmd.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT)) {
                    auto &d = t_prof.entries[static_cast<size_t>(t_prof.open_sysmem_idx)].draws;
                    if (d < 65535u) d++;
                }
                st = emit_render_pass_inner_cmd(writer, ci, false, cur_pass_state);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_SET_COMPUTE_BINDLESS: {
                const uint32_t slot = static_cast<uint32_t>(cmd.inline_args[0]);
                const uint64_t bl_va = cmd.inline_args[1];
                st = writer.ensure_budget(8, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = emit_compute_bindless(writer, slot, bl_va);
                if (st != NM_EMIT_OK) return st;
                writer.set_compute_bindless(slot, bl_va, find_token_for_va(ci, bl_va));
                break;
            }

            case NM_CMD_BIND_COMPUTE_PIPELINE: {
                if (cmd.resource_count < 1) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint64_t shader_va = cmd.inline_args[0];
                if (shader_va == 0 || (shader_va & 0x1Fu) != 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const auto &shader_desc = resources[cmd.resource_start];
                PersistentComputeState cs{};
                cs.valid = true;
                cs.shader_va = shader_va;
                cs.constlen_vec4s = static_cast<uint32_t>(cmd.inline_args[1]);
                cs.full_regs = static_cast<uint32_t>(cmd.inline_args[2]);
                cs.half_regs = static_cast<uint32_t>(cmd.inline_args[3]);
                cs.branchstack = static_cast<uint32_t>(cmd.inline_args[4]);
                if (cs.constlen_vec4s > 512u || cs.full_regs > 63u ||
                    cs.half_regs > 63u || cs.branchstack > 63u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                cs.shader_token = shader_desc.token;
                // Default instrlen from shader resource backing size (128B = 16-instr blocks).
                const uint64_t default_blocks = (shader_desc.gpu_addr.size_bytes + 127u) / 128u;
                cs.instrlen = default_blocks > 0 ? static_cast<uint32_t>(std::min<uint64_t>(default_blocks, 0xFFFFu)) : 1u;
                // Default bindless flags enabled on A740 so @air-compiler bindless desc_set=0 works seamlessly.
                cs.bindless_tex = true;
                cs.bindless_samp = true;
                cs.bindless_uav = true;
                cs.bindless_ubo = true;
                cs.thread128 = (cs.full_regs <= 12u);

                if (cmd.payload_bytes > 0) {
                    if (cmd.payload_bytes < sizeof(NmComputePipelineReflection)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmComputePipelineReflection refl{};
                    std::memcpy(&refl, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(refl));
                    if (refl.instrlen > 0) cs.instrlen = refl.instrlen;
                    // Per pinned a6xx.xml, SP_CS_CNTL_1.SHARED_SIZE is 5 bits (0..31):
                    // 0 = 32 KiB, N > 0 = (N + 1) * 1 KiB. Match Mesa Turnip/Freedreno:
                    //   0..2048 B -> 1 (2 KiB), ..., 31745..32768 B -> 31 (32 KiB).
                    // Never exceeds 31, preventing bit-5 CONSTANTRAMMODE corruption (#179.5).
                    if (refl.shared_size_bytes > 32768u) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    cs.shared_size_blocks = (refl.shared_size_bytes <= 2048u)
                        ? 1u
                        : ((refl.shared_size_bytes - 1u) / 1024u);
                    cs.thread128 = (refl.threadsize_mode != 0);
                    cs.early_preamble = (refl.flags & NM_CS_REFLECT_EARLY_PREAMBLE) != 0;
                    cs.bindless_tex = (refl.flags & NM_CS_REFLECT_BINDLESS_TEX) != 0;
                    cs.bindless_samp = (refl.flags & NM_CS_REFLECT_BINDLESS_SAMP) != 0;
                    cs.bindless_uav = (refl.flags & NM_CS_REFLECT_BINDLESS_UAV) != 0;
                    cs.bindless_ubo = (refl.flags & NM_CS_REFLECT_BINDLESS_UBO) != 0;
                    cs.wg_rast_z_first = (refl.flags & NM_CS_REFLECT_WG_Z_FIRST) != 0;
                    cs.workitem_rast_tiled = (refl.flags & NM_CS_REFLECT_WI_TILED) != 0;
                    cs.pvtmem_per_wave = (refl.flags & NM_CS_REFLECT_PVT_PER_WAVE) != 0;
                    cs.round_robin_mode = (refl.flags & NM_CS_REFLECT_ROUND_ROBIN) != 0;
                    cs.local_id_regid = refl.local_id_regid;
                    cs.linear_local_id_regid = refl.linear_local_id_regid;
                    cs.wgid_constid = refl.wgid_constid;
                    cs.wgsize_constid = refl.wgsize_constid;
                    cs.wgoffset_constid = refl.wgoffset_constid;
                    if (refl.wg_tile_width > 0) cs.wg_tile_width = refl.wg_tile_width;
                    if (refl.wg_tile_height > 0) cs.wg_tile_height = refl.wg_tile_height;
                    cs.ntex = refl.ntex_nsamp_nuav & 0xFFu;
                    cs.nsamp = (refl.ntex_nsamp_nuav >> 8) & 0xFFu;
                    cs.nuav = (refl.ntex_nsamp_nuav >> 16) & 0xFFu;
                    // SP_CS_CONFIG bitfields: ntex [16:9] (0..255), nsamp [21:17] (0..31), nuav [28:22] (0..127).
                    if (cs.nsamp > 31u || cs.nuav > 127u) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    cs.pvtmem_va = refl.pvtmem_va;
                    cs.pvtmem_size_per_item = refl.pvtmem_size_per_item;
                    cs.pvtmem_hw_stack_size = refl.pvtmem_hw_stack_size;
                    cs.pvtmem_total_size = refl.pvtmem_total_size;
                    cs.pvtmem_stack_offset = refl.pvtmem_stack_offset;
                }

                st = writer.ensure_budget(60, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                writer.set_compute_state(cs);
                st = writer.emit_compute_pipeline_state(cs);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_DISPATCH_COMPUTE: {
                if (!writer.compute_state().valid) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t gx = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t gy = static_cast<uint32_t>(cmd.inline_args[0] >> 32);
                const uint32_t gz = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t raw_llx = static_cast<uint32_t>((cmd.inline_args[1] >> 32) & 0xFFFFu);
                const uint32_t raw_lly = static_cast<uint32_t>((cmd.inline_args[1] >> 48) & 0xFFFFu);
                const uint32_t lx = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t ly = static_cast<uint32_t>(cmd.inline_args[2] >> 32);
                const uint32_t lz = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t raw_llz = static_cast<uint32_t>((cmd.inline_args[3] >> 32) & 0xFFFFu);
                if ((cmd.inline_args[3] >> 48) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t bindless_va = cmd.inline_args[4];

                if (gx == 0 || gy == 0 || gz == 0 || lx == 0 || ly == 0 || lz == 0 ||
                    lx > 1024 || ly > 1024 || lz > 64) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t local_invocations =
                    static_cast<uint64_t>(lx) * static_cast<uint64_t>(ly) * static_cast<uint64_t>(lz);
                if (local_invocations > 1024u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint32_t llx = raw_llx ? raw_llx : lx;
                const uint32_t lly = raw_lly ? raw_lly : ly;
                const uint32_t llz = raw_llz ? raw_llz : lz;
                if (llx > lx || lly > ly || llz > lz) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t gsx = static_cast<uint64_t>(gx - 1u) * static_cast<uint64_t>(lx) + static_cast<uint64_t>(llx);
                const uint64_t gsy = static_cast<uint64_t>(gy - 1u) * static_cast<uint64_t>(ly) + static_cast<uint64_t>(lly);
                const uint64_t gsz = static_cast<uint64_t>(gz - 1u) * static_cast<uint64_t>(lz) + static_cast<uint64_t>(llz);
                if (gsx > UINT32_MAX || gsy > UINT32_MAX || gsz > UINT32_MAX) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (bindless_va != 0 && (bindless_va & 0x3Fu) != 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }

                // Inline push constants padded up to 16-byte (vec4) units for CP_LOAD_STATE6_FRAG.
                const uint32_t const_vec4s = (cmd.payload_bytes + 15u) / 16u;
                const uint32_t const_dwords = const_vec4s * 4u;
                const bool cs_instrlen_wa = (writer.compute_state().instrlen > 127u);
                const uint32_t worst_case =
                    36u + (const_vec4s > 0 ? (4u + const_dwords) : 0u) + (cs_instrlen_wa ? 8u : 0u);

                st = writer.ensure_budget(worst_case, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_disable_all_draw_states();
                if (st != NM_EMIT_OK) return st;

                if (const_vec4s > 0) {
                    const auto ls0 = CP_LOAD_STATE6_0(
                        .dst_off = 0,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_DIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = const_vec4s,
                    );
                    const uint32_t pkt_words = 3u + const_dwords;
                    if (pkt_words <= 64u) {
                        uint32_t stack_pkt[64]{};
                        stack_pkt[0] = static_cast<uint32_t>(ls0.value);
                        std::memcpy(stack_pkt + 3,
                                    batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, stack_pkt, pkt_words);
                    } else {
                        std::vector<uint32_t> load_pkt(pkt_words, 0);
                        load_pkt[0] = static_cast<uint32_t>(ls0.value);
                        std::memcpy(load_pkt.data() + 3,
                                    batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, load_pkt.data(), pkt_words);
                    }
                    if (st != NM_EMIT_OK) return st;
                }

                if (bindless_va != 0) {
                    const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<A7XX>(
                        0, {
                               .desc_size = BINDLESS_DESCRIPTOR_64B,
                               .qword = bindless_va,
                           });
                    st = writer.emit_reg64(bl_desc, 0);
                    if (st != NM_EMIT_OK) return st;

                    const auto upd = SP_UPDATE_CNTL(A7XX, .cs_bindless = 0xFFu);
                    st = writer.emit_reg32(upd);
                    if (st != NM_EMIT_OK) return st;
                    writer.set_compute_bindless(0u, bindless_va, find_token_for_va(ci, bindless_va));
                }

                // A-P0.4 (Mesa tu_cmd_buffer.cc:9661-9691,9925): A740 instr_cache_size=127 errata.
                // When cs.instrlen > 127, HW may bounds-check branch icache misses against
                // SP_PS_INSTR_SIZE from the inactive context; write SP_PS_INSTR_SIZE + dummy
                // DEBUG_LABEL (0x3f) before and after CP_EXEC_CS to roll context safely.
                const auto ev_dbg_label = CP_EVENT_WRITE7_0(
                    .event = DEBUG_LABEL,
                    .write_src = EV_WRITE_USER_32B,
                    .write_dst = EV_DST_RAM,
                );
                const uint32_t dbg_label_w0 = static_cast<uint32_t>(ev_dbg_label.value);
                if (cs_instrlen_wa) {
                    st = writer.emit_reg32(A6XX_SP_PS_INSTR_SIZE(
                        .sp_ps_instr_size = writer.compute_state().instrlen));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_pkt7(CP_EVENT_WRITE7, &dbg_label_w0, 1);
                    if (st != NM_EMIT_OK) return st;
                }

                const uint32_t marker = pack_set_marker(RM6_COMPUTE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                if (st != NM_EMIT_OK) return st;

                // SP_CS_NDRANGE_0..6 (A7XX: 0xa9d4..0xa9da)
                const auto nd0 = SP_CS_NDRANGE_0(
                    A7XX,
                    .kerneldim = 3,
                    .localsizex = lx - 1,
                    .localsizey = ly - 1,
                    .localsizez = lz - 1,
                );
                const uint32_t ndrange[7] = {
                    static_cast<uint32_t>(nd0.value),
                    static_cast<uint32_t>(gsx), // GLOBALSIZE_X
                    0,                          // GLOBALOFF_X
                    static_cast<uint32_t>(gsy), // GLOBALSIZE_Y
                    0,                          // GLOBALOFF_Y
                    static_cast<uint32_t>(gsz), // GLOBALSIZE_Z
                    0,                          // GLOBALOFF_Z
                };
                st = writer.emit_pkt4(nd0.reg, ndrange, 7);
                if (st != NM_EMIT_OK) return st;

                // SP_CS_NDRANGE_7 (A7XX: 0xa9df): last workgroup size for unaligned dispatchThreads.
                const auto nd7 = SP_CS_NDRANGE_7(
                    A7XX,
                    .localsizex = llx - 1,
                    .localsizey = lly - 1,
                    .localsizez = llz - 1,
                );
                st = writer.emit_reg32(nd7);
                if (st != NM_EMIT_OK) return st;

                const uint32_t my_cs_idx = batch_cs_dispatch_idx++;
                if ((env_cs_dispatch_max >= 0 && static_cast<int32_t>(my_cs_idx) >= env_cs_dispatch_max) ||
                    (env_cs_dispatch_skip >= 0 && static_cast<int32_t>(my_cs_idx) == env_cs_dispatch_skip)) {
                    break;
                }
                uint32_t prof_cs_start = UINT32_MAX;
                if (t_prof.armed && t_prof.entries.size() < 512u) {
                    st = emit_prof_ts(writer, prof_cs_start);
                    if (st != NM_EMIT_OK) return st;
                }
                const uint32_t exec_cs[4] = {0, gx, gy, gz};
                st = writer.emit_pkt7(CP_EXEC_CS, exec_cs, 4);
                if (st != NM_EMIT_OK) return st;
                if (t_prof.armed && prof_cs_start != UINT32_MAX && t_prof.entries.size() < 512u) {
                    uint32_t prof_cs_end = UINT32_MAX;
                    st = emit_prof_ts(writer, prof_cs_end);
                    if (st != NM_EMIT_OK) return st;
                    NmPm4PassProfileEntry pe{};
                    pe.kind = 3u;
                    pe.width = gx;
                    pe.height = gy;
                    pe.draws = static_cast<uint16_t>(std::min<uint32_t>(gz, 65535u));
                    pe.ts_start_slot = prof_cs_start;
                    pe.ts_end_slot = prof_cs_end;
                    pe.barriers_before = t_prof.cur_barriers;
                    t_prof.cur_barriers = 0u;
                    t_prof.entries.push_back(pe);
                }
                if (cs_cmd_touches_ubwc(ci)) {
                    writer.mark_dirty(IbWriter::NM_DIRTY_IMAGE_WRITE);
                }
                if (cs_instrlen_wa) {
                    st = writer.emit_pkt7(CP_EVENT_WRITE7, &dbg_label_w0, 1);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_DISPATCH_COMPUTE_INDIRECT: {
                // Phase 3 Layer 6: Adreno 740 Indirect Compute Dispatch matching golden
                // `07_api_boundary__pid2909__sub5.txt:3232-3270` and Mesa `tu_cmd_buffer.cc:9586-9620,9884`.
                if (!writer.compute_state().valid) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                const uint64_t indirect_va = cmd.inline_args[0];
                const uint32_t lx = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t ly = static_cast<uint32_t>(cmd.inline_args[1] >> 32);
                const uint32_t lz = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint32_t num_wg_constid = static_cast<uint32_t>(cmd.inline_args[2] >> 32);
                const uint64_t bindless_va = cmd.inline_args[3];
                const uint64_t scratch_va = cmd.inline_args[4];

                if (indirect_va == 0 || (indirect_va & 3ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                if (lx == 0 || ly == 0 || lz == 0 || lx > 1024u || ly > 1024u || lz > 64u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (static_cast<uint64_t>(lx) * static_cast<uint64_t>(ly) * static_cast<uint64_t>(lz) > 1024ULL) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (bindless_va != 0 && (bindless_va & 0x3FULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }

                // A-P0.5 (Mesa tu_cmd_buffer.cc:9586-9620): CP_LOAD_STATE6_FRAG(SS6_INDIRECT)
                // requires 16B-aligned VA AND 16B readable room, while Metal allows 4B-aligned
                // 12B MTLDispatchThreadgroupsIndirectArguments. When unaligned or <16B remains,
                // copy 3 dwords via CP_MEM_TO_MEM into a 16B-aligned scratch_va slot first.
                bool need_wg_load = (num_wg_constid != 0xFCu && num_wg_constid < 512u);
                bool need_scratch_copy = false;
                if (need_wg_load) {
                    bool has_16b_room = true;
                    for (uint32_t r = 0; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va != 0 && res.gpu_addr.size_bytes != 0 &&
                            indirect_va >= res.gpu_addr.va &&
                            indirect_va < res.gpu_addr.va + res.gpu_addr.size_bytes) {
                            const uint64_t off = indirect_va - res.gpu_addr.va;
                            const uint64_t rem = res.gpu_addr.size_bytes - off;
                            if (rem < 12ULL) {
                                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                            }
                            if (rem < 16ULL) {
                                has_16b_room = false;
                            }
                        }
                    }
                    if ((indirect_va & 0xFULL) != 0ULL || !has_16b_room) {
                        if (scratch_va == 0ULL) {
                            return !has_16b_room
                                ? NM_EMIT_ERR_BOUNDS_OVERFLOW
                                : NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        if ((scratch_va & 0xFULL) != 0ULL) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        need_scratch_copy = true;
                    }
                }

                const uint32_t const_vec4s = (cmd.payload_bytes + 15u) / 16u;
                const uint32_t const_dwords = const_vec4s * 4u;
                const bool cs_instrlen_wa = (writer.compute_state().instrlen > 127u);
                const uint32_t worst_case =
                    48u + (const_vec4s > 0 ? (4u + const_dwords) : 0u) +
                    (need_scratch_copy ? 32u : 0u) + (cs_instrlen_wa ? 8u : 0u);

                st = writer.ensure_budget(worst_case, n_bos + 3, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_disable_all_draw_states();
                if (st != NM_EMIT_OK) return st;

                // Ensure any prior GPU writes to the indirect dispatch buffer are visible to CP.
                uint32_t prof_cs_ind_start = UINT32_MAX;
                if (t_prof.armed && t_prof.entries.size() < 512u) {
                    st = emit_prof_ts(writer, prof_cs_ind_start);
                    if (st != NM_EMIT_OK) return st;
                }
                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
                if (st != NM_EMIT_OK) return st;

                if (const_vec4s > 0) {
                    const auto ls0 = CP_LOAD_STATE6_0(
                        .dst_off = 0,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_DIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = const_vec4s,
                    );
                    const uint32_t pkt_words = 3u + const_dwords;
                    if (pkt_words <= 64u) {
                        uint32_t stack_pkt[64]{};
                        stack_pkt[0] = static_cast<uint32_t>(ls0.value);
                        std::memcpy(stack_pkt + 3,
                                    batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, stack_pkt, pkt_words);
                    } else {
                        std::vector<uint32_t> load_pkt(pkt_words, 0);
                        load_pkt[0] = static_cast<uint32_t>(ls0.value);
                        std::memcpy(load_pkt.data() + 3,
                                    batch_bytes + hdr.payload_offset + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, load_pkt.data(), pkt_words);
                    }
                    if (st != NM_EMIT_OK) return st;
                }

                if (need_wg_load) {
                    uint64_t wg_src_va = indirect_va;
                    if (need_scratch_copy) {
                        st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t wi = 0; wi < 3u; ++wi) {
                            const uint64_t dst_w = scratch_va + wi * 4ULL;
                            const uint64_t src_w = indirect_va + wi * 4ULL;
                            const uint32_t m2m[5] = {
                                0u,
                                static_cast<uint32_t>(dst_w & 0xFFFFFFFFu),
                                static_cast<uint32_t>((dst_w >> 32u) & 0xFFFFFFFFu),
                                static_cast<uint32_t>(src_w & 0xFFFFFFFFu),
                                static_cast<uint32_t>((src_w >> 32u) & 0xFFFFFFFFu),
                            };
                            st = writer.emit_pkt7(CP_MEM_TO_MEM, m2m, 5);
                            if (st != NM_EMIT_OK) return st;
                        }
                        st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                        if (st != NM_EMIT_OK) return st;
                        const auto ev_inv = CP_EVENT_WRITE7_0(
                            .event = CACHE_INVALIDATE7,
                            .write_src = EV_WRITE_USER_32B,
                            .write_dst = EV_DST_RAM,
                        );
                        const uint32_t inv_w0 = static_cast<uint32_t>(ev_inv.value);
                        st = writer.emit_pkt7(CP_EVENT_WRITE7, &inv_w0, 1);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                        if (st != NM_EMIT_OK) return st;
                        wg_src_va = scratch_va;
                    }
                    const auto ls_wg = CP_LOAD_STATE6_0(
                        .dst_off = num_wg_constid,
                        .state_type = ST6_CONSTANTS,
                        .state_src = SS6_INDIRECT,
                        .state_block = SB6_CS_SHADER,
                        .num_unit = 1,
                    );
                    const uint32_t wg_pkt[3] = {
                        static_cast<uint32_t>(ls_wg.value),
                        static_cast<uint32_t>(wg_src_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((wg_src_va >> 32u) & 0xFFFFFFFFu),
                    };
                    st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, wg_pkt, 3);
                    if (st != NM_EMIT_OK) return st;
                }

                if (bindless_va != 0) {
                    const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<A7XX>(
                        0, {
                               .desc_size = BINDLESS_DESCRIPTOR_64B,
                               .qword = bindless_va,
                           });
                    st = writer.emit_reg64(bl_desc, 0);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(SP_UPDATE_CNTL(A7XX, .cs_bindless = 0xFFu));
                    if (st != NM_EMIT_OK) return st;
                    writer.set_compute_bindless(0u, bindless_va, find_token_for_va(ci, bindless_va));
                }

                const auto ev_dbg_label = CP_EVENT_WRITE7_0(
                    .event = DEBUG_LABEL,
                    .write_src = EV_WRITE_USER_32B,
                    .write_dst = EV_DST_RAM,
                );
                const uint32_t dbg_label_w0 = static_cast<uint32_t>(ev_dbg_label.value);
                if (cs_instrlen_wa) {
                    st = writer.emit_reg32(A6XX_SP_PS_INSTR_SIZE(
                        .sp_ps_instr_size = writer.compute_state().instrlen));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_pkt7(CP_EVENT_WRITE7, &dbg_label_w0, 1);
                    if (st != NM_EMIT_OK) return st;
                }

                const uint32_t marker = pack_set_marker(RM6_COMPUTE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                if (st != NM_EMIT_OK) return st;

                const auto nd0 = SP_CS_NDRANGE_0(
                    A7XX,
                    .kerneldim = 3,
                    .localsizex = lx - 1,
                    .localsizey = ly - 1,
                    .localsizez = lz - 1,
                );
                const uint32_t ndrange[7] = {
                    static_cast<uint32_t>(nd0.value),
                    0u, 0u, 0u, 0u, 0u, 0u, // Hardware computes global size from indirect buffer!
                };
                st = writer.emit_pkt4(nd0.reg, ndrange, 7);
                if (st != NM_EMIT_OK) return st;

                const auto nd7 = SP_CS_NDRANGE_7(
                    A7XX,
                    .localsizex = lx - 1,
                    .localsizey = ly - 1,
                    .localsizez = lz - 1,
                );
                st = writer.emit_reg32(nd7);
                if (st != NM_EMIT_OK) return st;

                const uint32_t my_cs_idx = batch_cs_dispatch_idx++;
                if ((env_cs_dispatch_max >= 0 && static_cast<int32_t>(my_cs_idx) >= env_cs_dispatch_max) ||
                    (env_cs_dispatch_skip >= 0 && static_cast<int32_t>(my_cs_idx) == env_cs_dispatch_skip)) {
                    break;
                }
                const uint32_t exec_ind[4] = {
                    0u,
                    static_cast<uint32_t>(indirect_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((indirect_va >> 32u) & 0xFFFFFFFFu),
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(lx - 1u) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(ly - 1u) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(lz - 1u),
                };
                st = writer.emit_pkt7(CP_EXEC_CS_INDIRECT, exec_ind, 4);
                if (st != NM_EMIT_OK) return st;
                if (t_prof.armed && prof_cs_ind_start != UINT32_MAX && t_prof.entries.size() < 512u) {
                    uint32_t prof_cs_ind_end = UINT32_MAX;
                    st = emit_prof_ts(writer, prof_cs_ind_end);
                    if (st != NM_EMIT_OK) return st;
                    NmPm4PassProfileEntry pe{};
                    pe.kind = 5u;
                    pe.width = lx;
                    pe.height = ly;
                    pe.draws = static_cast<uint16_t>(std::min<uint32_t>(lz, 65535u));
                    pe.flags = need_scratch_copy ? 1u : 0u;
                    pe.ts_start_slot = prof_cs_ind_start;
                    pe.ts_end_slot = prof_cs_ind_end;
                    pe.barriers_before = t_prof.cur_barriers;
                    t_prof.cur_barriers = 0u;
                    t_prof.entries.push_back(pe);
                }
                if (cs_cmd_touches_ubwc(ci)) {
                    writer.mark_dirty(IbWriter::NM_DIRTY_IMAGE_WRITE);
                }
                if (cs_instrlen_wa) {
                    st = writer.emit_pkt7(CP_EVENT_WRITE7, &dbg_label_w0, 1);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_BLIT_FILL_BUFFER: {
                BarrierOriginScope origin_a2d(writer, NmBarrierOrigin::A2dBlit);
                invalidate_lrz_cmd_resources(cmd);
                const uint64_t dst_va = cmd.inline_args[0];
                const uint64_t size_bytes = cmd.inline_args[1];
                const uint32_t fill_dword = static_cast<uint32_t>(cmd.inline_args[2]);
                if (dst_va == 0 || (dst_va & 3u) != 0 || (size_bytes & 3u) != 0 || size_bytes == 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                auto emit_mem_write_span = [&](uint64_t span_va, uint64_t span_bytes) -> NmEmitStatus {
                    const uint64_t total_dw = span_bytes / 4u;
                    uint64_t written = 0;
                    uint32_t pkt[2 + 64];
                    while (written < total_dw) {
                        const uint32_t chunk = static_cast<uint32_t>(
                            std::min<uint64_t>(total_dw - written, 64u));
                        const uint32_t seg_before = writer.segment_count();
                        NmEmitStatus s = writer.ensure_budget(3u + chunk, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (s != NM_EMIT_OK) return s;
                        if (written == 0 || writer.segment_count() != seg_before) {
                            s = attach_cmd_refs();
                            if (s != NM_EMIT_OK) return s;
                        }
                        const uint64_t cur_va = span_va + written * 4u;
                        pkt[0] = static_cast<uint32_t>(cur_va & 0xFFFFFFFFu);
                        pkt[1] = static_cast<uint32_t>((cur_va >> 32) & 0xFFFFFFFFu);
                        for (uint32_t k = 0; k < chunk; ++k) pkt[2 + k] = fill_dword;
                        s = writer.emit_pkt7(CP_MEM_WRITE, pkt, 2u + chunk);
                        if (s != NM_EMIT_OK) return s;
                        written += chunk;
                    }
                    return NM_EMIT_OK;
                };
                static const bool enable_a2d_fill = []() {
                    const char *v = getenv("NATIVE_METAL_ENABLE_A2D_FILL");
                    return !v || !v[0] || v[0] != '0';
                }();
                if (!enable_a2d_fill || size_bytes < 512u) {
                    st = emit_mem_write_span(dst_va, size_bytes);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                // Hardware A2D solid-color clear for large buffers (>=512B): 64B-aligned body at full
                // DRAM bandwidth (~40 dwords per up-to-64MiB chunk instead of millions of CP_MEM_WRITEs!).
                uint64_t cur_va = dst_va;
                uint64_t rem = size_bytes;
                const uint64_t head_misalign = (64u - (cur_va & 63u)) & 63u;
                if (head_misalign > 0 && head_misalign <= rem) {
                    // Clean any dirty 256B CCU line sharing the misaligned head BEFORE CP_MEM_WRITE
                    // so a later CCU writeback cannot clobber head bytes (coalesced to 0 dw when clean).
                    st = writer.ensure_budget(32, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_a740_barrier(true, false, true);
                    if (st != NM_EMIT_OK) return st;
                    st = emit_mem_write_span(cur_va, head_misalign);
                    if (st != NM_EMIT_OK) return st;
                    cur_va += head_misalign;
                    rem -= head_misalign;
                    if (rem >= 64u) {
                        // Drain CP_MEM_WRITE head bytes and clean/invalidate CCU before A2D starts so
                        // a stale 256B CCU line sharing the misaligned head cannot overwrite it.
                        st = writer.ensure_budget(32, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_a740_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                bool used_a2d = false;
                while (rem >= 64u) {
                    const uint32_t row_bytes = (rem >= 4096u) ? 4096u : 64u;
                    const uint32_t width = row_bytes / 4u;
                    const uint32_t height = static_cast<uint32_t>(
                        std::min<uint64_t>(rem / row_bytes, 4096u));
                    const uint64_t chunk_bytes = static_cast<uint64_t>(row_bytes) * static_cast<uint64_t>(height);
                    st = writer.ensure_budget(60, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = attach_cmd_refs();
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_disable_all_draw_states();
                    if (st != NM_EMIT_OK) return st;

                    const uint32_t marker = pack_set_marker(RM6_BLIT2DSCALE);
                    st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                    if (st != NM_EMIT_OK) return st;
                    const auto pcntl = A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED);
                    st = writer.emit_reg32(pcntl);
                    if (st != NM_EMIT_OK) return st;
                    const auto rb_blt = A6XX_RB_A2D_BLT_CNTL(
                        .rotate = ROTATE_0,
                        .solid_color = true,
                        .color_format = FMT6_32_UINT,
                        .mask = 0xFu,
                        .ifmt = R2D_INT32,
                        .raster_mode = TYPE_TILED,
                    );
                    st = writer.emit_reg32(rb_blt);
                    if (st != NM_EMIT_OK) return st;
                    const auto gras_blt = GRAS_A2D_BLT_CNTL(
                        A7XX,
                        .rotate = ROTATE_0,
                        .solid_color = true,
                        .color_format = FMT6_32_UINT,
                        .mask = 0xFu,
                        .ifmt = R2D_INT32,
                        .raster_mode = TYPE_TILED,
                    );
                    st = writer.emit_reg32(gras_blt);
                    if (st != NM_EMIT_OK) return st;
                    // Adreno 7xx A2D contract (Mesa tu_clear_blit.cc r2d_setup_common):
                    // TPL1_A2D_BLT_CNTL and SP_A2D_OUTPUT_INFO MUST be programmed on every CP_BLIT
                    // including solid_color clears, otherwise TPL1/SP/VPC stall with RBBM 0x810d0206.
                    st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
                        A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
                        A7XX,
                        .half_precision = false,
                        .ifmt_type = OUTPUT_IFMT_2D_UINT,
                        .color_format = map_a2d_sp_fmt(FMT6_32_UINT),
                        .mask = 0xFu));
                    if (st != NM_EMIT_OK) return st;
                    const uint32_t clr_vals[4] = {fill_dword, fill_dword, fill_dword, fill_dword};
                    const auto clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0(.dword = fill_dword);
                    st = writer.emit_pkt4(clr0.reg, clr_vals, 4);
                    if (st != NM_EMIT_OK) return st;
                    const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                        .color_format = FMT6_32_UINT,
                        .tile_mode = TILE6_LINEAR,
                        .color_swap = WZYX,
                        .flags = false,
                        .srgb = false,
                        .samples = MSAA_ONE,
                    );
                    const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = row_bytes);
                    const uint32_t dst_regs[4] = {
                        static_cast<uint32_t>(dst_info.value),
                        static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((cur_va >> 32) & 0xFFFFFFFFu),
                        static_cast<uint32_t>(dst_pitch.value),
                    };
                    st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                    if (st != NM_EMIT_OK) return st;
                    const uint32_t zero_flags[3] = {0u, 0u, 0u};
                    st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3);
                    if (st != NM_EMIT_OK) return st;
                    const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = 0, .y = 0);
                    const auto br = GRAS_A2D_DEST_BR(A7XX, .x = width - 1, .y = height - 1);
                    const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
                    st = writer.emit_pkt4(tl.reg, rect, 2);
                    if (st != NM_EMIT_OK) return st;
                    const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
                    const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(width - 1));
                    const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = 0);
                    const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(height - 1));
                    const uint32_t src_win[4] = {
                        static_cast<uint32_t>(sx0.value),
                        static_cast<uint32_t>(sx1.value),
                        static_cast<uint32_t>(sy0.value),
                        static_cast<uint32_t>(sy1.value),
                    };
                    st = writer.emit_pkt4(sx0.reg, src_win, 4);
                    if (st != NM_EMIT_OK) return st;
                    const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = 0, .y = 0);
                    const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = width - 1, .y = height - 1);
                    const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
                    st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                    if (st != NM_EMIT_OK) return st;
                    const auto blit0 = CP_BLIT_0(.op = BLIT_OP_SCALE);
                    const uint32_t blit_w = static_cast<uint32_t>(blit0.value);
                    st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                    if (st != NM_EMIT_OK) return st;
                    used_a2d = true;
                    cur_va += chunk_bytes;
                    rem -= chunk_bytes;
                }
                const bool next_is_pure_a2d_fill =
                    (ci + 1u < hdr.command_count) &&
                    (commands[ci + 1u].opcode == NM_CMD_BLIT_FILL_BUFFER) &&
                    (commands[ci + 1u].inline_args[1] >= 512u) &&
                    ((commands[ci + 1u].inline_args[0] & 63u) == 0u);
                if (used_a2d && (rem > 0 || !next_is_pure_a2d_fill)) {
                    st = writer.ensure_budget(32, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    // Flush CCU (clean_ccu=true) + UCHE invalidate BEFORE any tail CP_MEM_WRITE so
                    // 256B CCU writeback cannot clobber tail bytes and subsequent shaders/CP see A2D data.
                    st = writer.emit_a740_barrier(true, true, true);
                    if (st != NM_EMIT_OK) return st;
                }
                if (rem > 0) {
                    st = emit_mem_write_span(cur_va, rem);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.ensure_budget(8, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                    if (st != NM_EMIT_OK) return st;
                    const auto ev_inv = CP_EVENT_WRITE7_0(
                        .event = CACHE_INVALIDATE7,
                        .write_src = EV_WRITE_USER_32B,
                        .write_dst = EV_DST_RAM,
                    );
                    const uint32_t inv_w0 = static_cast<uint32_t>(ev_inv.value);
                    st = writer.emit_pkt7(CP_EVENT_WRITE7, &inv_w0, 1);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_BLIT_COPY_BUFFER: {
                BarrierOriginScope origin_a2d(writer, NmBarrierOrigin::A2dBlit);
                invalidate_lrz_cmd_resources(cmd);
                const uint64_t src_va = cmd.inline_args[0];
                const uint64_t dst_va = cmd.inline_args[1];
                const uint64_t size_bytes = cmd.inline_args[2];
                if (src_va == 0 || dst_va == 0 || (src_va & 3u) != 0 ||
                    (dst_va & 3u) != 0 || (size_bytes & 3u) != 0 || size_bytes == 0) {
                    fprintf(stderr, "[NM-PM4-ALIGN] BLIT_COPY_BUFFER src=0x%llx dst=0x%llx sz=%llu\n",
                            (unsigned long long)src_va, (unsigned long long)dst_va, (unsigned long long)size_bytes);
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const uint64_t total_dwords = size_bytes / 4u;
                const bool non_overlapping =
                    (dst_va >= src_va + size_bytes) || (src_va >= dst_va + size_bytes);
                const bool disable_cp_memcpy = sDisableCpMemcpy;
                static const bool log_blit_stats = []() {
                    const char *v = getenv("NATIVE_METAL_LOG_BLIT_STATS");
                    return v && v[0] && v[0] != '0';
                }();
                static std::atomic<uint64_t> g_cb_a2d_n{0}, g_cb_a2d_b{0}, g_cb_cp_n{0}, g_cb_cp_b{0}, g_cb_unaligned_b{0};
                auto is_a2d_copy_buf_cmd = [&](const NmCommandRecord &c) -> bool {
                    return is_a2d_copy_buf_rec(c);
                };
                auto emit_m2m_span = [&](uint64_t s_va, uint64_t d_va, uint64_t span_bytes) -> NmEmitStatus {
                    uint64_t copied = 0;
                    while (copied < span_bytes) {
                        const bool use_64 = ((s_va + copied) & 7u) == 0 &&
                                            ((d_va + copied) & 7u) == 0 &&
                                            (span_bytes - copied) >= 8u;
                        const uint64_t step = use_64 ? 8u : 4u;
                        const uint32_t seg_before = writer.segment_count();
                        NmEmitStatus s = writer.ensure_budget(6, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (s != NM_EMIT_OK) return s;
                        if (copied == 0 || writer.segment_count() != seg_before) {
                            s = attach_cmd_refs();
                            if (s != NM_EMIT_OK) return s;
                        }
                        const auto m2m0 = CP_MEM_TO_MEM_0(._double = use_64, .wait_for_mem_writes = (copied == 0));
                        const uint64_t cur_dst = d_va + copied;
                        const uint64_t cur_src = s_va + copied;
                        const uint32_t pkt[5] = {
                            static_cast<uint32_t>(m2m0.value),
                            static_cast<uint32_t>(cur_dst & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cur_dst >> 32) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(cur_src & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cur_src >> 32) & 0xFFFFFFFFu),
                        };
                        s = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 5);
                        if (s != NM_EMIT_OK) return s;
                        copied += step;
                    }
                    return NM_EMIT_OK;
                };

                // Hardware A2D 2D blit buffer copy (>=4 KiB, matching mod-64 alignment):
                // runs on full Adreno 750 2D engine at ~35 GB/s instead of single-threaded SQE CP_MEMCPY (~1 GB/s).
                if (is_a2d_copy_buf_cmd(cmd)) {
                    if (log_blit_stats) {
                        const uint64_t n = g_cb_a2d_n.fetch_add(1u, std::memory_order_relaxed) + 1u;
                        const uint64_t b = g_cb_a2d_b.fetch_add(size_bytes, std::memory_order_relaxed) + size_bytes;
                        if (n <= 5u || (n % 200u) == 0u) {
                            fprintf(stderr, "[NM-BLIT] CopyBuf A2D: n=%llu total_mb=%.1f | CP: n=%llu mb=%.1f (unaligned_mb=%.1f)\n",
                                    (unsigned long long)n, b / (1024.0 * 1024.0),
                                    (unsigned long long)g_cb_cp_n.load(std::memory_order_relaxed),
                                    g_cb_cp_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                                    g_cb_unaligned_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
                        }
                    }
                    uint64_t cur_src = src_va;
                    uint64_t cur_dst = dst_va;
                    uint64_t rem = size_bytes;
                    const uint64_t head_misalign = (64u - (cur_dst & 63u)) & 63u;
                    if (head_misalign > 0 && head_misalign <= rem) {
                        st = emit_m2m_span(cur_src, cur_dst, head_misalign);
                        if (st != NM_EMIT_OK) return st;
                        cur_src += head_misalign;
                        cur_dst += head_misalign;
                        rem -= head_misalign;
                    }
                    bool used_a2d = false;
                    while (rem >= 64u) {
                        uint32_t row_bytes = 0u;
                        uint32_t height = 1u;
                        if (rem >= 4096u) {
                            row_bytes = 4096u;
                            height = static_cast<uint32_t>(std::min<uint64_t>(rem / 4096u, 4096u));
                        } else {
                            row_bytes = static_cast<uint32_t>(rem & ~63ULL);
                            height = 1u;
                        }
                        const uint32_t width = row_bytes / 16u; // FMT6_32_32_32_32_UINT (16 B/px)
                        const uint64_t chunk_bytes = static_cast<uint64_t>(row_bytes) * static_cast<uint64_t>(height);

                        st = writer.ensure_budget(80, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_cmd_refs();
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_disable_all_draw_states();
                        if (st != NM_EMIT_OK) return st;

                        const uint32_t marker = pack_set_marker(RM6_BLIT2DSCALE);
                        st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                        if (st != NM_EMIT_OK) return st;

                        const auto pcntl = A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED);
                        st = writer.emit_reg32(pcntl);
                        if (st != NM_EMIT_OK) return st;

                        const auto rb_blt = A6XX_RB_A2D_BLT_CNTL(
                            .rotate = ROTATE_0,
                            .color_format = FMT6_32_32_32_32_UINT,
                            .mask = 0xFu,
                            .ifmt = R2D_INT32,
                            .raster_mode = TYPE_TILED,
                        );
                        st = writer.emit_reg32(rb_blt);
                        if (st != NM_EMIT_OK) return st;

                        const auto gras_blt = GRAS_A2D_BLT_CNTL(
                            A7XX,
                            .rotate = ROTATE_0,
                            .color_format = FMT6_32_32_32_32_UINT,
                            .mask = 0xFu,
                            .ifmt = R2D_INT32,
                            .raster_mode = TYPE_TILED,
                        );
                        st = writer.emit_reg32(gras_blt);
                        if (st != NM_EMIT_OK) return st;

                        const auto tpl_blt = TPL1_A2D_BLT_CNTL(A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0);
                        st = writer.emit_reg32(tpl_blt);
                        if (st != NM_EMIT_OK) return st;

                        const auto sp_out = SP_A2D_OUTPUT_INFO(
                            A7XX,
                            .half_precision = false,
                            .ifmt_type = OUTPUT_IFMT_2D_UINT,
                            .color_format = FMT6_32_32_32_32_UINT,
                            .srgb = false,
                            .mask = 0xFu,
                        );
                        st = writer.emit_reg32(sp_out);
                        if (st != NM_EMIT_OK) return st;

                        const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
                            A7XX,
                            .color_format = FMT6_32_32_32_32_UINT,
                            .tile_mode = TILE6_LINEAR,
                            .color_swap = WZYX,
                            .flags = false,
                            .srgb = false,
                            .samples = MSAA_ONE,
                            .unk20 = true,
                            .unk22 = true,
                        );
                        const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = width, .height = height);
                        const auto src_pitch_r = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = row_bytes);
                        const uint32_t src_regs[5] = {
                            static_cast<uint32_t>(src_info.value),
                            static_cast<uint32_t>(src_size.value),
                            static_cast<uint32_t>(cur_src & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cur_src >> 32) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(src_pitch_r.value),
                        };
                        st = writer.emit_pkt4(src_info.reg, src_regs, 5);
                        if (st != NM_EMIT_OK) return st;

                        const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A7XX>({}).reg;
                        const uint32_t zero_flags[3] = {0u, 0u, 0u};
                        st = writer.emit_pkt4(src_flag_reg, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                            .color_format = FMT6_32_32_32_32_UINT,
                            .tile_mode = TILE6_LINEAR,
                            .color_swap = WZYX,
                            .flags = false,
                            .srgb = false,
                            .samples = MSAA_ONE,
                        );
                        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = row_bytes);
                        const uint32_t dst_regs[4] = {
                            static_cast<uint32_t>(dst_info.value),
                            static_cast<uint32_t>(cur_dst & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cur_dst >> 32) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(dst_pitch_r.value),
                        };
                        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                        if (st != NM_EMIT_OK) return st;

                        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = 0, .y = 0);
                        const auto br = GRAS_A2D_DEST_BR(A7XX, .x = width - 1, .y = height - 1);
                        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
                        st = writer.emit_pkt4(tl.reg, rect, 2);
                        if (st != NM_EMIT_OK) return st;

                        const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
                        const uint32_t src_win[4] = {
                            0u,
                            static_cast<uint32_t>((width - 1) << 8),
                            0u,
                            static_cast<uint32_t>((height - 1) << 8),
                        };
                        st = writer.emit_pkt4(sx0.reg, src_win, 4);
                        if (st != NM_EMIT_OK) return st;

                        const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = 0, .y = 0);
                        const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = width - 1, .y = height - 1);
                        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
                        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                        if (st != NM_EMIT_OK) return st;

                        const auto blit0 = CP_BLIT_0(.op = BLIT_OP_SCALE);
                        const uint32_t blit_w = static_cast<uint32_t>(blit0.value);
                        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                        if (st != NM_EMIT_OK) return st;

                        used_a2d = true;
                        cur_src += chunk_bytes;
                        cur_dst += chunk_bytes;
                        rem -= chunk_bytes;
                    }
                    if (rem > 0) {
                        st = emit_m2m_span(cur_src, cur_dst, rem);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (used_a2d) {
                        const bool next_is_a2d_blit =
                            (ci + 1u < hdr.command_count) &&
                            (is_a2d_copy_buf_cmd(commands[ci + 1u]) ||
                             (!sDisableBlitCoalesce && rem == 0u &&
                              (is_b2t_a2d_rec(commands[ci + 1u]) ||
                               commands[ci + 1u].opcode == NM_CMD_BLIT_COPY_TEXTURE ||
                               commands[ci + 1u].opcode == NM_CMD_BLIT_CLEAR_TEXTURE)));
                        if (!next_is_a2d_blit) {
                            st = writer.ensure_budget(32, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                            if (st != NM_EMIT_OK) return st;
                            st = sDisableBlitCoalesce
                                     ? writer.emit_a740_barrier(true, true, true)
                                     : writer.emit_a740_barrier_ex(true, true, true, NM_STAGE_BLIT, 0u, 0u);
                            if (st != NM_EMIT_OK) return st;
                        }
                    }
                    break;
                }

                if (!disable_cp_memcpy && non_overlapping && total_dwords >= 16u) {
                    if (log_blit_stats) {
                        const uint64_t n = g_cb_cp_n.fetch_add(1u, std::memory_order_relaxed) + 1u;
                        const uint64_t b = g_cb_cp_b.fetch_add(size_bytes, std::memory_order_relaxed) + size_bytes;
                        if ((src_va & 63u) != (dst_va & 63u) && size_bytes >= 4096u) {
                            g_cb_unaligned_b.fetch_add(size_bytes, std::memory_order_relaxed);
                        }
                        if (n <= 5u || (n % 500u) == 0u) {
                            fprintf(stderr, "[NM-BLIT] CopyBuf CP: n=%llu total_mb=%.1f (unaligned_mb=%.1f) | A2D: n=%llu mb=%.1f\n",
                                    (unsigned long long)n, b / (1024.0 * 1024.0),
                                    g_cb_unaligned_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                                    (unsigned long long)g_cb_a2d_n.load(std::memory_order_relaxed),
                                    g_cb_a2d_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
                        }
                    }
                    // Flush prior shader/A2D/CP writes to DRAM before the first CP_MEMCPY in a run
                    // (consecutive non-barriered CopyBuf/B2T/T2B CP blits are guaranteed hazard-free by metal-plan).
                    const bool prev_is_cp_copy = sDisableBlitCoalesce
                        ? ((ci > 0u) && (commands[ci - 1u].opcode == NM_CMD_BLIT_COPY_BUFFER) &&
                           !is_a2d_copy_buf_cmd(commands[ci - 1u]))
                        : prev_in_cp_memcpy_run(ci);
                    const bool next_is_cp_copy = sDisableBlitCoalesce
                        ? ((ci + 1u < hdr.command_count) &&
                           (commands[ci + 1u].opcode == NM_CMD_BLIT_COPY_BUFFER) &&
                           !is_a2d_copy_buf_cmd(commands[ci + 1u]))
                        : next_in_cp_memcpy_run(ci);
                    if (!prev_is_cp_copy) {
                        st = writer.ensure_budget(4, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = attach_cmd_refs();
                        if (st != NM_EMIT_OK) return st;
                        if (sDisableBlitCoalesce) {
                            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                            if (st != NM_EMIT_OK) return st;
                            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                            if (st != NM_EMIT_OK) return st;
                        } else {
                            st = writer.emit_a740_cp_blit_pre_sync();
                            if (st != NM_EMIT_OK) return st;
                        }
                    }
                    // Adreno 7xx CP_MEMCPY (0x75): bulk hardware DMA copy in 6 dwords per up-to-256KiB chunk
                    // instead of millions of per-qword CP_MEM_TO_MEM packets!
                    uint64_t copied_dwords = 0;
                    while (copied_dwords < total_dwords) {
                        const uint32_t chunk_dw = static_cast<uint32_t>(
                            std::min<uint64_t>(total_dwords - copied_dwords, 0x10000ULL));
                        const uint32_t seg_before = writer.segment_count();
                        st = writer.ensure_budget(12, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        if (copied_dwords == 0 || writer.segment_count() != seg_before) {
                            st = attach_cmd_refs();
                            if (st != NM_EMIT_OK) return st;
                        }
                        const uint64_t cur_src = src_va + copied_dwords * 4u;
                        const uint64_t cur_dst = dst_va + copied_dwords * 4u;
                        const uint32_t pkt[5] = {
                            chunk_dw,
                            static_cast<uint32_t>(cur_src & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cur_src >> 32) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(cur_dst & 0xFFFFFFFFu),
                            static_cast<uint32_t>((cur_dst >> 32) & 0xFFFFFFFFu),
                        };
                        st = writer.emit_pkt7(CP_MEMCPY, pkt, 5);
                        if (st != NM_EMIT_OK) return st;
                        copied_dwords += chunk_dw;
                    }
                    // Wait for CP writes to land and invalidate UCHE once at the end of a CP_MEMCPY run.
                    if (!next_is_cp_copy) {
                        st = writer.ensure_budget(10, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        if (sDisableBlitCoalesce) {
                            st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                            if (st != NM_EMIT_OK) return st;
                            const auto ev_inv = CP_EVENT_WRITE7_0(
                                .event = CACHE_INVALIDATE7,
                                .write_src = EV_WRITE_USER_32B,
                                .write_dst = EV_DST_RAM,
                            );
                            const uint32_t inv_w0 = static_cast<uint32_t>(ev_inv.value);
                            st = writer.emit_pkt7(CP_EVENT_WRITE7, &inv_w0, 1);
                            if (st != NM_EMIT_OK) return st;
                            st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                            if (st != NM_EMIT_OK) return st;
                        } else {
                            st = writer.emit_a740_cp_blit_post_sync();
                            if (st != NM_EMIT_OK) return st;
                        }
                    }
                    break;
                }
                // Emit CP_MEM_TO_MEM (64-bit when 8-byte aligned, 32-bit otherwise) per dword/qword.
                st = emit_m2m_span(src_va, dst_va, size_bytes);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_CLEAR_TEXTURE: {
                BarrierOriginScope origin_a2d(writer, NmBarrierOrigin::A2dBlit);
                invalidate_lrz_cmd_resources(cmd);
                const uint64_t dst_va = cmd.inline_args[0];
                const uint32_t width = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t height = static_cast<uint32_t>(cmd.inline_args[1] >> 32);
                const uint32_t stride = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                const uint16_t fmt = static_cast<uint16_t>((cmd.inline_args[2] >> 32) & 0xFFFFu);
                const uint16_t layout = static_cast<uint16_t>((cmd.inline_args[2] >> 48) & 0xFFFFu);
                const uint32_t clear_dw[4] = {
                    static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu),
                    static_cast<uint32_t>(cmd.inline_args[3] >> 32),
                    static_cast<uint32_t>(cmd.inline_args[4] & 0xFFFFFFFFu),
                    static_cast<uint32_t>(cmd.inline_args[4] >> 32),
                };

                if (layout != NM_LAYOUT_LINEAR && layout != NM_LAYOUT_TILED_6_3 &&
                    layout != NM_LAYOUT_UBWC_4) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (dst_va == 0 || (dst_va & 0x3Fu) != 0 || width == 0 || height == 0 ||
                    stride == 0 || (stride & 0x3Fu) != 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                enum a3xx_color_swap swap{};
                enum a6xx_2d_ifmt ifmt{};
                bool srgb = false;
                const enum a6xx_format hw_fmt = map_pixel_format(fmt, swap, ifmt, srgb);
                if (hw_fmt == FMT6_NONE) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                bool ubwc_flags = false;
                const enum a6xx_tile_mode tile_mode = map_tile_mode(layout, ubwc_flags);
                NmA740Ubwc4Layout dst_ubwc{};
                if (ubwc_flags) {
                    st = nm_a740_validate_ubwc4_surface(
                        dst_va, 0u, 0u /* check_size=0 */, width, height, stride, fmt, 1u, 1u, 1u, &dst_ubwc);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t r = 0; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va == dst_va && res.gpu_addr.size_bytes != 0 &&
                            res.gpu_addr.size_bytes < dst_ubwc.total_bo_bytes) {
                            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                        }
                    }
                }
                const uint64_t dst_pixel_va = ubwc_flags ? (dst_va + dst_ubwc.pixel_offset) : dst_va;

                st = writer.ensure_budget(60, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_disable_all_draw_states();
                if (st != NM_EMIT_OK) return st;

                const uint32_t marker = pack_set_marker(RM6_BLIT2DSCALE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                if (st != NM_EMIT_OK) return st;

                const auto pcntl = A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED);
                st = writer.emit_reg32(pcntl);
                if (st != NM_EMIT_OK) return st;

                const auto rb_blt = A6XX_RB_A2D_BLT_CNTL(
                    .rotate = ROTATE_0,
                    .solid_color = true,
                    .color_format = hw_fmt,
                    .mask = 0xFu,
                    .ifmt = ifmt,
                    .raster_mode = TYPE_TILED,
                );
                st = writer.emit_reg32(rb_blt);
                if (st != NM_EMIT_OK) return st;

                const auto gras_blt = GRAS_A2D_BLT_CNTL(
                    A7XX,
                    .rotate = ROTATE_0,
                    .solid_color = true,
                    .color_format = hw_fmt,
                    .mask = 0xFu,
                    .ifmt = ifmt,
                    .raster_mode = TYPE_TILED,
                );
                st = writer.emit_reg32(gras_blt);
                if (st != NM_EMIT_OK) return st;

                st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
                    A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0));
                if (st != NM_EMIT_OK) return st;

                st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
                    A7XX,
                    .half_precision = map_a2d_is_half_precision(fmt),
                    .ifmt_type = map_a2d_output_ifmt_type(fmt),
                    .color_format = map_a2d_sp_fmt(hw_fmt),
                    .srgb = srgb,
                    .mask = 0xFu));
                if (st != NM_EMIT_OK) return st;

                const auto clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0(.dword = clear_dw[0]);
                st = writer.emit_pkt4(clr0.reg, clear_dw, 4);
                if (st != NM_EMIT_OK) return st;

                // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX so CCU & TPL1 agree.
                const enum a3xx_color_swap eff_swap = (tile_mode != TILE6_LINEAR) ? WZYX : swap;
                const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                    .color_format = hw_fmt,
                    .tile_mode = tile_mode,
                    .color_swap = eff_swap,
                    .flags = ubwc_flags,
                    .srgb = srgb,
                    .samples = MSAA_ONE,
                );
                const auto dst_pitch = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = stride);
                const uint32_t dst_regs[4] = {
                    static_cast<uint32_t>(dst_info.value),
                    static_cast<uint32_t>(dst_pixel_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_pixel_va >> 32) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(dst_pitch.value),
                };
                st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                if (st != NM_EMIT_OK) return st;

                // Match golden 01_desktop_idle__pid169__sub1.txt:805-808,1003-1006:
                // Always program RB_A2D_DEST_FLAG_BUFFER_BASE/PITCH (flag_va+pitch for UBWC 4.0, 0 otherwise).
                const uint32_t dst_flag_regs[3] = {
                    ubwc_flags ? static_cast<uint32_t>(dst_va & 0xFFFFFFFFu) : 0u,
                    ubwc_flags ? static_cast<uint32_t>((dst_va >> 32) & 0xFFFFFFFFu) : 0u,
                    ubwc_flags ? dst_ubwc.flag_pitch_reg_val : 0u,
                };
                st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_regs, 3);
                if (st != NM_EMIT_OK) return st;

                const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = 0, .y = 0);
                const auto br = GRAS_A2D_DEST_BR(A7XX, .x = width - 1, .y = height - 1);
                const uint32_t rect[2] = {
                    static_cast<uint32_t>(tl.value),
                    static_cast<uint32_t>(br.value),
                };
                st = writer.emit_pkt4(tl.reg, rect, 2);
                if (st != NM_EMIT_OK) return st;

                const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
                const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(width - 1));
                const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = 0);
                const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(height - 1));
                const uint32_t src_win[4] = {
                    static_cast<uint32_t>(sx0.value),
                    static_cast<uint32_t>(sx1.value),
                    static_cast<uint32_t>(sy0.value),
                    static_cast<uint32_t>(sy1.value),
                };
                st = writer.emit_pkt4(sx0.reg, src_win, 4);
                if (st != NM_EMIT_OK) return st;

                const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = 0, .y = 0);
                const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = width - 1, .y = height - 1);
                const uint32_t scissor[2] = {
                    static_cast<uint32_t>(sc_tl.value),
                    static_cast<uint32_t>(sc_br.value),
                };
                st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                if (st != NM_EMIT_OK) return st;

                const auto blit0 = CP_BLIT_0(.op = BLIT_OP_SCALE);
                const uint32_t blit_w = static_cast<uint32_t>(blit0.value);
                st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE:
            case NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER: {
                BarrierOriginScope origin_a2d(writer, NmBarrierOrigin::A2dBlit);
                invalidate_lrz_cmd_resources(cmd);
                // Phase 3 Layer 8A: Hardware A2D Buffer <-> Texture region copy (Linear, TILED_6_3, UBWC_4),
                // plus 4B-aligned CP_MEM_TO_MEM row copy when Linear <-> Linear is not 64B-aligned.
                if (cmd.payload_bytes < sizeof(NmBufferTextureCopyPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmBufferTextureCopyPayload cp{};
                std::memcpy(&cp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(cp));
                if (cp.buf_va == 0ULL || cp.tex_va == 0ULL ||
                    cp.tex_width == 0u || cp.tex_height == 0u ||
                    cp.copy_width == 0u || cp.copy_height == 0u ||
                    cp.buf_bytes_per_row == 0u || cp.tex_bytes_per_row == 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (static_cast<uint64_t>(cp.origin_x) + static_cast<uint64_t>(cp.copy_width) > cp.tex_width ||
                    static_cast<uint64_t>(cp.origin_y) + static_cast<uint64_t>(cp.copy_height) > cp.tex_height) {
                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                }
                if (cp.tex_layout != NM_LAYOUT_LINEAR &&
                    cp.tex_layout != NM_LAYOUT_TILED_6_3 &&
                    cp.tex_layout != NM_LAYOUT_UBWC_4) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                uint32_t bc_bw = 1u, bc_bh = 1u;
                const uint16_t bc_alias = bc_raw_copy_alias_format(cp.pixel_format, bc_bw, bc_bh);
                if (bc_alias != NM_FMT_NONE) {
                    if (cp.tex_layout == NM_LAYOUT_UBWC_4) {
                        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                    }
                    if ((cp.origin_x % bc_bw) != 0u || (cp.origin_y % bc_bh) != 0u) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    cp.pixel_format = bc_alias;
                    cp.tex_width = (cp.tex_width + bc_bw - 1u) / bc_bw;
                    cp.tex_height = (cp.tex_height + bc_bh - 1u) / bc_bh;
                    cp.origin_x /= bc_bw;
                    cp.origin_y /= bc_bh;
                    cp.copy_width = (cp.copy_width + bc_bw - 1u) / bc_bw;
                    cp.copy_height = (cp.copy_height + bc_bh - 1u) / bc_bh;
                }
                enum a3xx_color_swap fmt_swap{};
                enum a6xx_2d_ifmt fmt_ifmt{};
                bool fmt_srgb = false;
                const enum a6xx_format hw_fmt = map_copy_pixel_format(cp.pixel_format, fmt_swap, fmt_ifmt, fmt_srgb);
                const uint32_t bpp = pixel_format_bpp(cp.pixel_format);
                if (hw_fmt == FMT6_NONE || bpp == 0u) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                const uint64_t row_bytes = static_cast<uint64_t>(cp.copy_width) * static_cast<uint64_t>(bpp);
                if (cp.buf_bytes_per_row < row_bytes ||
                    cp.tex_bytes_per_row < static_cast<uint64_t>(cp.origin_x + cp.copy_width) * static_cast<uint64_t>(bpp)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }

                const bool b2t = (cmd.opcode == NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE);
                B2tA2dPlan b2t_plan{};
                const bool use_a2d = plan_b2t_t2b_a2d(
                    b2t, cp, hw_fmt, fmt_swap, fmt_ifmt, bpp,
                    sDisableB2tUnalignedA2d, sB2tUnalignedA2dMinBytes, b2t_plan);
                static const bool log_b2t_stats = []() {
                    const char *v = getenv("NATIVE_METAL_LOG_BLIT_STATS");
                    return v && v[0] && v[0] != '0';
                }();
                if (log_b2t_stats) {
                    static std::atomic<uint64_t> g_b2t_a2d_n{0}, g_b2t_a2d_b{0}, g_b2t_ua2d_n{0}, g_b2t_ua2d_b{0},
                                                 g_b2t_cp_n{0}, g_b2t_cp_b{0};
                    const uint64_t bytes = row_bytes * static_cast<uint64_t>(cp.copy_height);
                    const uint64_t n = use_a2d
                                           ? (g_b2t_a2d_n.fetch_add(1u, std::memory_order_relaxed) + 1u)
                                           : (g_b2t_cp_n.fetch_add(1u, std::memory_order_relaxed) + 1u);
                    if (use_a2d) {
                        g_b2t_a2d_b.fetch_add(bytes, std::memory_order_relaxed);
                        if (b2t_plan.unaligned_src || b2t_plan.widened) {
                            g_b2t_ua2d_n.fetch_add(1u, std::memory_order_relaxed);
                            g_b2t_ua2d_b.fetch_add(bytes, std::memory_order_relaxed);
                        }
                    } else {
                        g_b2t_cp_b.fetch_add(bytes, std::memory_order_relaxed);
                    }
                    if (n <= 5u || (n % 200u) == 0u) {
                        fprintf(stderr, "[NM-BLIT] B2T/T2B A2D: n=%llu mb=%.1f (unaligned/wide: n=%llu mb=%.1f) | CP: n=%llu mb=%.1f\n",
                                (unsigned long long)g_b2t_a2d_n.load(std::memory_order_relaxed),
                                g_b2t_a2d_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                                (unsigned long long)g_b2t_ua2d_n.load(std::memory_order_relaxed),
                                g_b2t_ua2d_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                                (unsigned long long)g_b2t_cp_n.load(std::memory_order_relaxed),
                                g_b2t_cp_b.load(std::memory_order_relaxed) / (1024.0 * 1024.0));
                    }
                }

                if (!use_a2d) {
                    // Non-64B-aligned fallback: strictly Linear <-> Linear 4B-aligned CP_MEM_TO_MEM row copy.
                    if (cp.tex_layout != NM_LAYOUT_LINEAR) {
                        fprintf(stderr, "[NM-PM4-ALIGN] BLIT_B2T/T2B non-linear unaligned layout=%u buf=0x%llx tex=0x%llx bpr=%u tpr=%u\n",
                                cp.tex_layout, (unsigned long long)cp.buf_va, (unsigned long long)cp.tex_va,
                                cp.buf_bytes_per_row, cp.tex_bytes_per_row);
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    const uint64_t x_off_bytes = static_cast<uint64_t>(cp.origin_x) * static_cast<uint64_t>(bpp);
                    if ((cp.buf_va & 3ULL) != 0ULL || (cp.tex_va & 3ULL) != 0ULL ||
                        (x_off_bytes & 3ULL) != 0ULL || (row_bytes & 3ULL) != 0ULL ||
                        (cp.buf_bytes_per_row & 3u) != 0u || (cp.tex_bytes_per_row & 3u) != 0u) {
                        fprintf(stderr, "[NM-PM4-ALIGN] BLIT_B2T/T2B linear unaligned buf=0x%llx tex=0x%llx xoff=%llu row=%llu bpr=%u tpr=%u\n",
                                (unsigned long long)cp.buf_va, (unsigned long long)cp.tex_va,
                                (unsigned long long)x_off_bytes, (unsigned long long)row_bytes,
                                cp.buf_bytes_per_row, cp.tex_bytes_per_row);
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    static const bool disable_b2t_cp_memcpy = []() {
                        const char *v = getenv("NATIVE_METAL_DISABLE_CP_MEMCPY");
                        return v && v[0] && v[0] != '0';
                    }();
                    const uint64_t buf_span_bytes =
                        (cp.copy_height > 1u)
                            ? (static_cast<uint64_t>(cp.copy_height - 1u) * cp.buf_bytes_per_row + row_bytes)
                            : row_bytes;
                    const uint64_t tex_base_va =
                        cp.tex_va + static_cast<uint64_t>(cp.origin_y) * cp.tex_bytes_per_row + x_off_bytes;
                    const uint64_t tex_span_bytes =
                        (cp.copy_height > 1u)
                            ? (static_cast<uint64_t>(cp.copy_height - 1u) * cp.tex_bytes_per_row + row_bytes)
                            : row_bytes;
                    const bool b2t_non_overlapping =
                        (tex_base_va >= cp.buf_va + buf_span_bytes) ||
                        (cp.buf_va >= tex_base_va + tex_span_bytes);
                    const bool b2t_contiguous =
                        (cp.copy_height == 1u) ||
                        (cp.buf_bytes_per_row == row_bytes && cp.tex_bytes_per_row == row_bytes);
                    const uint64_t contiguous_dwords =
                        (row_bytes * static_cast<uint64_t>(cp.copy_height)) / 4ULL;
                    const uint64_t row_dwords = row_bytes / 4ULL;
                    const bool use_b2t_cp_memcpy =
                        !disable_b2t_cp_memcpy && b2t_non_overlapping &&
                        ((b2t_contiguous && contiguous_dwords >= 8ULL) ||
                         (!b2t_contiguous && row_dwords >= 8ULL));

                    if (use_b2t_cp_memcpy) {
                        // Adreno 7xx CP_MEMCPY (0x75): 4B-aligned bulk DMA copy (6 dwords per up-to-256KiB chunk)
                        // Coalesce WFI + CACHE_INVALIDATE7 across consecutive CopyBuf/B2T/T2B CP_MEMCPY runs!
                        const bool prev_is_cp = prev_in_cp_memcpy_run(ci);
                        const bool next_is_cp = next_in_cp_memcpy_run(ci);
                        bool attached_once = false;
                        if (!prev_is_cp) {
                            st = writer.ensure_budget(4, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                            if (st != NM_EMIT_OK) return st;
                            st = attach_cmd_refs();
                            if (st != NM_EMIT_OK) return st;
                            attached_once = true;
                            if (sDisableBlitCoalesce) {
                                st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                                if (st != NM_EMIT_OK) return st;
                                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                                if (st != NM_EMIT_OK) return st;
                            } else {
                                st = writer.emit_a740_cp_blit_pre_sync();
                                if (st != NM_EMIT_OK) return st;
                            }
                        }

                        auto emit_cp_memcpy_span = [&](uint64_t s_va, uint64_t d_va, uint64_t total_dw) -> NmEmitStatus {
                            uint64_t copied_dw = 0ULL;
                            while (copied_dw < total_dw) {
                                const uint32_t chunk_dw = static_cast<uint32_t>(
                                    std::min<uint64_t>(total_dw - copied_dw, 0x10000ULL));
                                const uint32_t seg_before = writer.segment_count();
                                NmEmitStatus s = writer.ensure_budget(12, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                                if (s != NM_EMIT_OK) return s;
                                if (!attached_once || writer.segment_count() != seg_before) {
                                    s = attach_cmd_refs();
                                    if (s != NM_EMIT_OK) return s;
                                    attached_once = true;
                                }
                                const uint64_t cur_s = s_va + copied_dw * 4ULL;
                                const uint64_t cur_d = d_va + copied_dw * 4ULL;
                                const uint32_t pkt[5] = {
                                    chunk_dw,
                                    static_cast<uint32_t>(cur_s & 0xFFFFFFFFu),
                                    static_cast<uint32_t>((cur_s >> 32u) & 0xFFFFFFFFu),
                                    static_cast<uint32_t>(cur_d & 0xFFFFFFFFu),
                                    static_cast<uint32_t>((cur_d >> 32u) & 0xFFFFFFFFu),
                                };
                                s = writer.emit_pkt7(CP_MEMCPY, pkt, 5);
                                if (s != NM_EMIT_OK) return s;
                                copied_dw += chunk_dw;
                            }
                            return NM_EMIT_OK;
                        };

                        if (b2t_contiguous) {
                            const uint64_t s_va = b2t ? cp.buf_va : tex_base_va;
                            const uint64_t d_va = b2t ? tex_base_va : cp.buf_va;
                            st = emit_cp_memcpy_span(s_va, d_va, contiguous_dwords);
                            if (st != NM_EMIT_OK) return st;
                        } else {
                            for (uint32_t y = 0; y < cp.copy_height; ++y) {
                                const uint64_t row_buf = cp.buf_va + static_cast<uint64_t>(y) * cp.buf_bytes_per_row;
                                const uint64_t row_tex = tex_base_va + static_cast<uint64_t>(y) * cp.tex_bytes_per_row;
                                const uint64_t s_va = b2t ? row_buf : row_tex;
                                const uint64_t d_va = b2t ? row_tex : row_buf;
                                st = emit_cp_memcpy_span(s_va, d_va, row_dwords);
                                if (st != NM_EMIT_OK) return st;
                            }
                        }

                        if (!next_is_cp) {
                            st = writer.ensure_budget(10, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                            if (st != NM_EMIT_OK) return st;
                            if (sDisableBlitCoalesce) {
                                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                                if (st != NM_EMIT_OK) return st;
                                const auto ev_inv = CP_EVENT_WRITE7_0(
                                    .event = CACHE_INVALIDATE7,
                                    .write_src = EV_WRITE_USER_32B,
                                    .write_dst = EV_DST_RAM,
                                );
                                const uint32_t inv_w0 = static_cast<uint32_t>(ev_inv.value);
                                st = writer.emit_pkt7(CP_EVENT_WRITE7, &inv_w0, 1);
                                if (st != NM_EMIT_OK) return st;
                                st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
                                if (st != NM_EMIT_OK) return st;
                            } else {
                                st = writer.emit_a740_cp_blit_post_sync();
                                if (st != NM_EMIT_OK) return st;
                            }
                        }
                        break;
                    }

                    bool attached_once = false;
                    for (uint32_t y = 0; y < cp.copy_height; ++y) {
                        const uint64_t row_buf = cp.buf_va + static_cast<uint64_t>(y) * cp.buf_bytes_per_row;
                        const uint64_t row_tex = cp.tex_va +
                            static_cast<uint64_t>(cp.origin_y + y) * cp.tex_bytes_per_row + x_off_bytes;
                        const uint64_t src_row = b2t ? row_buf : row_tex;
                        const uint64_t dst_row = b2t ? row_tex : row_buf;
                        uint64_t off = 0u;
                        while (off < row_bytes) {
                            const bool use_64 = (((src_row + off) & 7ULL) == 0ULL) &&
                                                (((dst_row + off) & 7ULL) == 0ULL) &&
                                                (row_bytes - off >= 8ULL);
                            const uint64_t step = use_64 ? 8ULL : 4ULL;
                            const uint32_t seg_before = writer.segment_count();
                            st = writer.ensure_budget(6, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                            if (st != NM_EMIT_OK) return st;
                            if (!attached_once || writer.segment_count() != seg_before) {
                                st = attach_cmd_refs();
                                if (st != NM_EMIT_OK) return st;
                                attached_once = true;
                            }
                            const auto m2m0 = CP_MEM_TO_MEM_0(
                                ._double = use_64,
                                .wait_for_mem_writes = (y == 0 && off == 0));
                            const uint64_t cdst = dst_row + off;
                            const uint64_t csrc = src_row + off;
                            const uint32_t pkt[5] = {
                                static_cast<uint32_t>(m2m0.value),
                                static_cast<uint32_t>(cdst & 0xFFFFFFFFu),
                                static_cast<uint32_t>((cdst >> 32u) & 0xFFFFFFFFu),
                                static_cast<uint32_t>(csrc & 0xFFFFFFFFu),
                                static_cast<uint32_t>((csrc >> 32u) & 0xFFFFFFFFu),
                            };
                            st = writer.emit_pkt7(CP_MEM_TO_MEM, pkt, 5);
                            if (st != NM_EMIT_OK) return st;
                            off += step;
                        }
                    }
                    break;
                }

                // Hardware A2D path (64B-aligned A6XX_TEX_2D, plus Mesa Turnip A7XX r2d_src_buffer_unaligned
                // A6XX_TEX_IMG_BUFFER + start_offset_texels and LINEAR 16B/4B widening for B2T).
                bool tex_ubwc = false;
                const enum a6xx_tile_mode tex_tile = map_tile_mode(cp.tex_layout, tex_ubwc);
                NmA740Ubwc4Layout tex_ubwc_layout{};
                if (tex_ubwc) {
                    st = nm_a740_validate_ubwc4_surface(
                        cp.tex_va, cp.tex_size_bytes, cp.tex_size_bytes != 0 ? 1u : 0u,
                        cp.tex_width, cp.tex_height, cp.tex_bytes_per_row,
                        cp.pixel_format, 1u, 1u, 1u, &tex_ubwc_layout);
                    if (st != NM_EMIT_OK) return st;
                } else if (cp.tex_layout == NM_LAYOUT_TILED_6_3) {
                    NmA740Tiled63Layout tiled{};
                    st = nm_a740_validate_tiled63_surface(
                        cp.tex_va, cp.tex_size_bytes, cp.tex_size_bytes != 0 ? 1u : 0u,
                        cp.tex_width, cp.tex_height, cp.tex_bytes_per_row,
                        cp.pixel_format, 1u, 1u, &tiled);
                    if (st != NM_EMIT_OK) return st;
                }
                const uint64_t tex_pixel_va = tex_ubwc ? (cp.tex_va + tex_ubwc_layout.pixel_offset) : cp.tex_va;
                // Bit-preserving raw transfer: never apply sRGB EOTF/OETF or SNORM 0x80->0x81 clamping (#240.4)!
                const enum a6xx_2d_ifmt raw_ifmt = b2t_plan.raw_ifmt;
                const enum a6xx_format copy_hw_fmt = b2t_plan.copy_hw_fmt;
                const enum a3xx_color_swap plan_swap = b2t_plan.fmt_swap;
                const enum a3xx_color_swap tex_eff_swap = (tex_tile != TILE6_LINEAR) ? WZYX : plan_swap;

                const bool src_ubwc = (!b2t) && tex_ubwc;
                const bool dst_ubwc = b2t && tex_ubwc;
                const enum a6xx_tile_mode src_tile = b2t ? TILE6_LINEAR : tex_tile;
                const enum a6xx_tile_mode dst_tile = b2t ? tex_tile : TILE6_LINEAR;
                const enum a3xx_color_swap src_swap = b2t ? plan_swap : tex_eff_swap;
                const enum a3xx_color_swap dst_swap = b2t ? tex_eff_swap : plan_swap;
                const uint64_t src_pixel_va = b2t ? b2t_plan.src_va_aligned : tex_pixel_va;
                const uint64_t dst_pixel_va = b2t ? tex_pixel_va : cp.buf_va;
                const uint32_t eff_copy_w = b2t_plan.eff_copy_w;
                const uint32_t src_w = b2t ? eff_copy_w : cp.tex_width;
                const uint32_t src_h = b2t ? cp.copy_height : cp.tex_height;
                const uint32_t src_pitch = b2t ? cp.buf_bytes_per_row : cp.tex_bytes_per_row;
                const uint32_t dst_pitch = b2t ? cp.tex_bytes_per_row : cp.buf_bytes_per_row;
                const uint32_t src_x0 = b2t ? 0u : cp.origin_x;
                const uint32_t src_y0 = b2t ? 0u : cp.origin_y;
                const uint32_t dst_x0 = b2t ? b2t_plan.eff_origin_x : 0u;
                const uint32_t dst_y0 = b2t ? cp.origin_y : 0u;

                st = writer.ensure_budget(72, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_disable_all_draw_states();
                if (st != NM_EMIT_OK) return st;

                const uint32_t marker = pack_set_marker(RM6_BLIT2DSCALE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                if (st != NM_EMIT_OK) return st;

                st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
                    .rotate = ROTATE_0, .color_format = copy_hw_fmt, .scissor = true, .mask = 0xFu,
                    .ifmt = raw_ifmt, .raster_mode = TYPE_TILED));
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
                    A7XX, .rotate = ROTATE_0, .color_format = copy_hw_fmt, .scissor = true, .mask = 0xFu,
                    .ifmt = raw_ifmt, .raster_mode = TYPE_TILED));
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
                    A7XX,
                    .raw_copy = false,
                    .type = b2t_plan.unaligned_src ? A6XX_TEX_IMG_BUFFER : A6XX_TEX_2D,
                    .start_offset_texels = b2t_plan.start_offset_texels));
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
                    A7XX,
                    .half_precision = b2t_plan.sp_half_precision,
                    .ifmt_type = b2t_plan.sp_ifmt_type,
                    .color_format = b2t_plan.sp_fmt,
                    .srgb = false,
                    .mask = 0xFu));
                if (st != NM_EMIT_OK) return st;

                enum a3xx_color_swap tpl_src_swap = src_swap;
                const enum a6xx_format tpl_src_fmt = b2t_plan.widened
                    ? copy_hw_fmt
                    : map_a2d_src_fmt(cp.pixel_format, src_tile, copy_hw_fmt, tpl_src_swap);
                const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
                    A7XX,
                    .color_format = tpl_src_fmt,
                    .tile_mode = src_tile,
                    .color_swap = tpl_src_swap,
                    .flags = src_ubwc,
                    .srgb = false,
                    .samples = MSAA_ONE,
                    .unk20 = true,
                    .unk22 = true,
                );
                const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = src_w, .height = src_h);
                const auto src_pitch_r = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = src_pitch);
                const uint32_t src_regs[5] = {
                    static_cast<uint32_t>(src_info.value),
                    static_cast<uint32_t>(src_size.value),
                    static_cast<uint32_t>(src_pixel_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((src_pixel_va >> 32u) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(src_pitch_r.value),
                };
                st = writer.emit_pkt4(src_info.reg, src_regs, 5);
                if (st != NM_EMIT_OK) return st;

                const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A7XX>({}).reg;
                const uint32_t src_flag_words[3] = {
                    src_ubwc ? static_cast<uint32_t>(cp.tex_va & 0xFFFFFFFFu) : 0u,
                    src_ubwc ? static_cast<uint32_t>((cp.tex_va >> 32u) & 0xFFFFFFFFu) : 0u,
                    src_ubwc ? tex_ubwc_layout.flag_pitch_reg_val : 0u,
                };
                st = writer.emit_pkt4(src_flag_reg, src_flag_words, 3);
                if (st != NM_EMIT_OK) return st;

                const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                    .color_format = copy_hw_fmt,
                    .tile_mode = dst_tile,
                    .color_swap = dst_swap,
                    .flags = dst_ubwc,
                    .srgb = false,
                    .samples = MSAA_ONE,
                );
                const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
                const uint32_t dst_regs[4] = {
                    static_cast<uint32_t>(dst_info.value),
                    static_cast<uint32_t>(dst_pixel_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_pixel_va >> 32u) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(dst_pitch_r.value),
                };
                st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                if (st != NM_EMIT_OK) return st;

                const uint32_t dst_flag_words[3] = {
                    dst_ubwc ? static_cast<uint32_t>(cp.tex_va & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? static_cast<uint32_t>((cp.tex_va >> 32u) & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? tex_ubwc_layout.flag_pitch_reg_val : 0u,
                };
                st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_words, 3);
                if (st != NM_EMIT_OK) return st;

                const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = dst_x0, .y = dst_y0);
                const auto br = GRAS_A2D_DEST_BR(A7XX, .x = dst_x0 + eff_copy_w - 1u, .y = dst_y0 + cp.copy_height - 1u);
                const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
                st = writer.emit_pkt4(tl.reg, rect, 2);
                if (st != NM_EMIT_OK) return st;

                const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = static_cast<int32_t>(src_x0));
                const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(src_x0 + eff_copy_w - 1u));
                const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = static_cast<int32_t>(src_y0));
                const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(src_y0 + cp.copy_height - 1u));
                const uint32_t src_win[4] = {
                    static_cast<uint32_t>(sx0.value),
                    static_cast<uint32_t>(sx1.value),
                    static_cast<uint32_t>(sy0.value),
                    static_cast<uint32_t>(sy1.value),
                };
                st = writer.emit_pkt4(sx0.reg, src_win, 4);
                if (st != NM_EMIT_OK) return st;

                const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = dst_x0, .y = dst_y0);
                const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = dst_x0 + eff_copy_w - 1u, .y = dst_y0 + cp.copy_height - 1u);
                const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
                st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                if (st != NM_EMIT_OK) return st;

                const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
                st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_COPY_TEXTURE: {
                BarrierOriginScope origin_a2d(writer, NmBarrierOrigin::A2dBlit);
                invalidate_lrz_cmd_resources(cmd);
                const uint64_t src_va = cmd.inline_args[0];
                const uint64_t dst_va = cmd.inline_args[1];
                uint32_t width = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                uint32_t height = static_cast<uint32_t>(cmd.inline_args[2] >> 32);
                const uint32_t src_stride = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t dst_stride = static_cast<uint32_t>(cmd.inline_args[3] >> 32);
                uint16_t src_fmt = static_cast<uint16_t>(cmd.inline_args[4] & 0xFFFFu);
                uint16_t dst_fmt = static_cast<uint16_t>((cmd.inline_args[4] >> 16) & 0xFFFFu);
                const uint16_t src_layout = static_cast<uint16_t>((cmd.inline_args[4] >> 32) & 0xFFFFu);
                const uint16_t dst_layout = static_cast<uint16_t>((cmd.inline_args[4] >> 48) & 0xFFFFu);

                if ((src_layout != NM_LAYOUT_LINEAR && src_layout != NM_LAYOUT_TILED_6_3 &&
                     src_layout != NM_LAYOUT_UBWC_4) ||
                    (dst_layout != NM_LAYOUT_LINEAR && dst_layout != NM_LAYOUT_TILED_6_3 &&
                     dst_layout != NM_LAYOUT_UBWC_4)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (src_va == 0 || dst_va == 0 || (src_va & 0x3Fu) != 0 || (dst_va & 0x3Fu) != 0 ||
                    width == 0 || height == 0 || src_stride == 0 || dst_stride == 0 ||
                    (src_stride & 0x3Fu) != 0 || (dst_stride & 0x3Fu) != 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                enum a3xx_color_swap src_swap{}, dst_swap{};
                enum a6xx_2d_ifmt src_ifmt{}, dst_ifmt{};
                bool src_srgb = false, dst_srgb = false;
                uint32_t src_bw = 1u, src_bh = 1u, dst_bw = 1u, dst_bh = 1u;
                const uint16_t src_raw = bc_raw_copy_alias_format(src_fmt, src_bw, src_bh);
                const uint16_t dst_raw = bc_raw_copy_alias_format(dst_fmt, dst_bw, dst_bh);
                const bool src_comp = (src_raw != NM_FMT_NONE);
                const bool dst_comp = (dst_raw != NM_FMT_NONE);
                if (src_comp || dst_comp) {
                    if (!src_comp || !dst_comp || src_raw != dst_raw ||
                        src_bw != dst_bw || src_bh != dst_bh ||
                        src_layout == NM_LAYOUT_UBWC_4 || dst_layout == NM_LAYOUT_UBWC_4) {
                        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                    }
                    if (src_layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        st = nm_a740_validate_tiled63_surface(
                            src_va, 0u, 0u, width, height, src_stride, src_fmt, 1u, 1u, &tiled);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (dst_layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        st = nm_a740_validate_tiled63_surface(
                            dst_va, 0u, 0u, width, height, dst_stride, dst_fmt, 1u, 1u, &tiled);
                        if (st != NM_EMIT_OK) return st;
                    }
                    src_fmt = src_raw;
                    dst_fmt = dst_raw;
                    width = (width + src_bw - 1u) / src_bw;
                    height = (height + src_bh - 1u) / src_bh;
                    const uint64_t min_row =
                        static_cast<uint64_t>(width) * static_cast<uint64_t>(pixel_format_bpp(src_fmt));
                    if (src_stride < min_row || dst_stride < min_row) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                }
                const auto raw_src_fmt = map_copy_pixel_format(src_fmt, src_swap, src_ifmt, src_srgb);
                const auto raw_dst_fmt = map_copy_pixel_format(dst_fmt, dst_swap, dst_ifmt, dst_srgb);
                if (raw_src_fmt == FMT6_NONE || raw_dst_fmt == FMT6_NONE) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                // Mesa tu_clear_blit.cc:2289-2294 (#240.4): reinterpret same-format raw SNORM8
                // texture copies as UNORM8 so hardware does not clamp 0x80 -> 0x81.
                const bool raw_snorm_copy = (raw_src_fmt == raw_dst_fmt);
                const auto hw_src_fmt = raw_snorm_copy ? map_a2d_raw_copy_fmt(raw_src_fmt) : raw_src_fmt;
                const auto hw_dst_fmt = raw_snorm_copy ? map_a2d_raw_copy_fmt(raw_dst_fmt) : raw_dst_fmt;
                bool src_ubwc = false, dst_ubwc = false;
                const auto src_tile = map_tile_mode(src_layout, src_ubwc);
                const auto dst_tile = map_tile_mode(dst_layout, dst_ubwc);
                NmA740Ubwc4Layout src_ubwc_layout{};
                NmA740Ubwc4Layout dst_ubwc_layout{};
                if (src_ubwc) {
                    st = nm_a740_validate_ubwc4_surface(
                        src_va, 0u, 0u, width, height, src_stride, src_fmt, 1u, 1u, 1u, &src_ubwc_layout);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t r = 0; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va == src_va && res.gpu_addr.size_bytes != 0 &&
                            res.gpu_addr.size_bytes < src_ubwc_layout.total_bo_bytes) {
                            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                        }
                    }
                }
                if (dst_ubwc) {
                    st = nm_a740_validate_ubwc4_surface(
                        dst_va, 0u, 0u, width, height, dst_stride, dst_fmt, 1u, 1u, 1u, &dst_ubwc_layout);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t r = 0; r < cmd.resource_count; ++r) {
                        const auto &res = resources[cmd.resource_start + r];
                        if (res.gpu_addr.va == dst_va && res.gpu_addr.size_bytes != 0 &&
                            res.gpu_addr.size_bytes < dst_ubwc_layout.total_bo_bytes) {
                            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                        }
                    }
                }
                const uint64_t src_pixel_va = src_ubwc ? (src_va + src_ubwc_layout.pixel_offset) : src_va;
                const uint64_t dst_pixel_va = dst_ubwc ? (dst_va + dst_ubwc_layout.pixel_offset) : dst_va;

                st = writer.ensure_budget(72, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_disable_all_draw_states();
                if (st != NM_EMIT_OK) return st;

                const uint32_t marker = pack_set_marker(RM6_BLIT2DSCALE);
                st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                if (st != NM_EMIT_OK) return st;

                const auto pcntl = A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED);
                st = writer.emit_reg32(pcntl);
                if (st != NM_EMIT_OK) return st;

                const auto rb_blt = A6XX_RB_A2D_BLT_CNTL(
                    .rotate = ROTATE_0,
                    .color_format = hw_dst_fmt,
                    .mask = 0xFu,
                    .ifmt = dst_ifmt,
                    .raster_mode = TYPE_TILED,
                );
                st = writer.emit_reg32(rb_blt);
                if (st != NM_EMIT_OK) return st;

                const auto gras_blt = GRAS_A2D_BLT_CNTL(
                    A7XX,
                    .rotate = ROTATE_0,
                    .color_format = hw_dst_fmt,
                    .mask = 0xFu,
                    .ifmt = dst_ifmt,
                    .raster_mode = TYPE_TILED,
                );
                st = writer.emit_reg32(gras_blt);
                if (st != NM_EMIT_OK) return st;

                const auto tpl_blt = TPL1_A2D_BLT_CNTL(A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0);
                st = writer.emit_reg32(tpl_blt);
                if (st != NM_EMIT_OK) return st;

                const auto sp_out = SP_A2D_OUTPUT_INFO(
                    A7XX,
                    .half_precision = map_a2d_is_half_precision(dst_fmt),
                    .ifmt_type = map_a2d_output_ifmt_type(dst_fmt),
                    .color_format = map_a2d_sp_fmt(hw_dst_fmt),
                    .srgb = dst_srgb,
                    .mask = 0xFu,
                );
                st = writer.emit_reg32(sp_out);
                if (st != NM_EMIT_OK) return st;

                // Mesa fd6_pipe2swap (#225.1): tiled/UBWC always uses WZYX so CCU & TPL1 agree
                // (e.g. BGRA8 UBWC_4 -> LINEAR decompress uses src=WZYX, dst=WXYZ).
                enum a3xx_color_swap eff_src_swap = (src_tile != TILE6_LINEAR) ? WZYX : src_swap;
                const enum a3xx_color_swap eff_dst_swap = (dst_tile != TILE6_LINEAR) ? WZYX : dst_swap;
                const enum a6xx_format tpl_src_fmt =
                    map_a2d_src_fmt(src_fmt, src_tile, hw_src_fmt, eff_src_swap);

                const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
                    A7XX,
                    .color_format = tpl_src_fmt,
                    .tile_mode = src_tile,
                    .color_swap = eff_src_swap,
                    .flags = src_ubwc,
                    .srgb = src_srgb,
                    .samples = MSAA_ONE,
                    .unk20 = true,
                    .unk22 = true,
                );
                const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = width, .height = height);
                const auto src_pitch_r = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = src_stride);
                const uint32_t src_regs[5] = {
                    static_cast<uint32_t>(src_info.value),
                    static_cast<uint32_t>(src_size.value),
                    static_cast<uint32_t>(src_pixel_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((src_pixel_va >> 32) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(src_pitch_r.value),
                };
                st = writer.emit_pkt4(src_info.reg, src_regs, 5);
                if (st != NM_EMIT_OK) return st;

                // Hardware A2D layout transition (LINEAR <-> UBWC_4 / UBWC_4 -> UBWC_4):
                // Match golden 07_api_boundary__pid2909__sub6.txt:780-783 & Mesa tu_clear_blit.cc:513.
                const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A7XX>({}).reg;
                const uint32_t src_flag_words[3] = {
                    src_ubwc ? static_cast<uint32_t>(src_va & 0xFFFFFFFFu) : 0u,
                    src_ubwc ? static_cast<uint32_t>((src_va >> 32) & 0xFFFFFFFFu) : 0u,
                    src_ubwc ? src_ubwc_layout.flag_pitch_reg_val : 0u,
                };
                st = writer.emit_pkt4(src_flag_reg, src_flag_words, 3);
                if (st != NM_EMIT_OK) return st;

                const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                    .color_format = hw_dst_fmt,
                    .tile_mode = dst_tile,
                    .color_swap = eff_dst_swap,
                    .flags = dst_ubwc,
                    .srgb = dst_srgb,
                    .samples = MSAA_ONE,
                );
                const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_stride);
                const uint32_t dst_regs[4] = {
                    static_cast<uint32_t>(dst_info.value),
                    static_cast<uint32_t>(dst_pixel_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_pixel_va >> 32) & 0xFFFFFFFFu),
                    static_cast<uint32_t>(dst_pitch_r.value),
                };
                st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                if (st != NM_EMIT_OK) return st;

                const uint32_t dst_flag_words[3] = {
                    dst_ubwc ? static_cast<uint32_t>(dst_va & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? static_cast<uint32_t>((dst_va >> 32) & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? dst_ubwc_layout.flag_pitch_reg_val : 0u,
                };
                st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_words, 3);
                if (st != NM_EMIT_OK) return st;

                const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = 0, .y = 0);
                const auto br = GRAS_A2D_DEST_BR(A7XX, .x = width - 1, .y = height - 1);
                const uint32_t rect[2] = {
                    static_cast<uint32_t>(tl.value),
                    static_cast<uint32_t>(br.value),
                };
                st = writer.emit_pkt4(tl.reg, rect, 2);
                if (st != NM_EMIT_OK) return st;

                const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
                const uint32_t src_win[4] = {
                    0,
                    static_cast<uint32_t>((width - 1) << 8),
                    0,
                    static_cast<uint32_t>((height - 1) << 8),
                };
                st = writer.emit_pkt4(sx0.reg, src_win, 4);
                if (st != NM_EMIT_OK) return st;

                const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = 0, .y = 0);
                const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = width - 1, .y = height - 1);
                const uint32_t scissor[2] = {
                    static_cast<uint32_t>(sc_tl.value),
                    static_cast<uint32_t>(sc_br.value),
                };
                st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                if (st != NM_EMIT_OK) return st;

                const auto blit0 = CP_BLIT_0(.op = BLIT_OP_SCALE);
                const uint32_t blit_w = static_cast<uint32_t>(blit0.value);
                st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_BLIT_GENERATE_MIPMAPS: {
                BarrierOriginScope origin_mip(writer, NmBarrierOrigin::MipGen);
                invalidate_lrz_cmd_resources(cmd);
                // Phase 3 Layer 6: Hardware A2D bilinear mipmap downsample chain (lvl -> lvl+1)
                // across all array layers (Mesa tu_clear_blit.cc:497 TPL1_A2D_SRC_TEXTURE_INFO.FILTER).
                // Contract 7: honestly reject UBWC_4 partial mipmaps and non-linear/depth formats.
                if (cmd.payload_bytes < sizeof(NmMipmapGenPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmMipmapGenPayload mp{};
                std::memcpy(&mp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(mp));
                if (mp.layout != NM_LAYOUT_LINEAR) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                if (mp.mip_levels < 2u || mp.mip_levels > 15u || mp.array_layers == 0u ||
                    mp.width0 == 0u || mp.height0 == 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (mp.base_va == 0ULL || (mp.base_va & 0x3FULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                enum a3xx_color_swap sw{};
                enum a6xx_2d_ifmt ifmt{};
                bool srgb = false;
                const enum a6xx_format hw_dst_fmt = map_pixel_format(mp.pixel_format, sw, ifmt, srgb);
                if (hw_dst_fmt == FMT6_NONE) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                enum a3xx_color_swap src_sw = sw;
                const enum a6xx_format hw_src_fmt =
                    map_a2d_src_fmt(mp.pixel_format, TILE6_LINEAR, hw_dst_fmt, src_sw);
                const enum a6xx_format hw_sp_fmt = (hw_dst_fmt == FMT6_10_10_10_2_UNORM_DEST)
                    ? FMT6_16_16_16_16_FLOAT
                    : hw_dst_fmt;

                NmA740LinearMipLayout mip_layout{};
                st = nm_a740_compute_linear_mip_layout_ex(
                    mp.width0, mp.height0, mp.pixel_format,
                    mp.mip_levels, mp.array_layers, mp.pitch0, &mip_layout);
                if (st != NM_EMIT_OK) return st;
                if (mp.total_size_bytes < mip_layout.total_bo_bytes) {
                    return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                }

                bool attached_once = false;
                for (uint32_t layer = 0; layer < mp.array_layers; ++layer) {
                    const uint64_t layer_base = mp.base_va +
                        static_cast<uint64_t>(layer) * static_cast<uint64_t>(mip_layout.layer_size_bytes);
                    for (uint32_t lvl = 0; lvl + 1u < mp.mip_levels; ++lvl) {
                        const uint32_t seg_before = writer.segment_count();
                        st = writer.ensure_budget(84, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        if (!attached_once || writer.segment_count() != seg_before) {
                            st = attach_cmd_refs();
                            if (st != NM_EMIT_OK) return st;
                            st = writer.emit_disable_all_draw_states();
                            if (st != NM_EMIT_OK) return st;
                            attached_once = true;
                        }

                        const uint32_t src_w = std::max(1u, mp.width0 >> lvl);
                        const uint32_t src_h = std::max(1u, mp.height0 >> lvl);
                        const uint32_t dst_w = std::max(1u, mp.width0 >> (lvl + 1u));
                        const uint32_t dst_h = std::max(1u, mp.height0 >> (lvl + 1u));
                        const uint64_t src_va = layer_base + mip_layout.level_offset[lvl];
                        const uint64_t dst_va = layer_base + mip_layout.level_offset[lvl + 1u];
                        const uint32_t src_pitch = mip_layout.level_pitch[lvl];
                        const uint32_t dst_pitch = mip_layout.level_pitch[lvl + 1u];

                        const uint32_t marker = pack_set_marker(RM6_BLIT2DSCALE);
                        st = writer.emit_pkt7(CP_SET_MARKER, &marker, 1);
                        if (st != NM_EMIT_OK) return st;

                        st = writer.emit_reg32(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(A6XX_RB_A2D_BLT_CNTL(
                            .rotate = ROTATE_0, .color_format = hw_dst_fmt,
                            .mask = 0xFu, .ifmt = ifmt, .raster_mode = TYPE_TILED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
                            A7XX, .rotate = ROTATE_0, .color_format = hw_dst_fmt,
                            .mask = 0xFu, .ifmt = ifmt, .raster_mode = TYPE_TILED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
                            A7XX,
                            .half_precision = map_a2d_is_half_precision(mp.pixel_format),
                            .ifmt_type = map_a2d_output_ifmt_type(mp.pixel_format),
                            .color_format = hw_sp_fmt,
                            .srgb = srgb,
                            .mask = 0xFu));
                        if (st != NM_EMIT_OK) return st;

                        // TPL1 A2D source with bilinear FILTER=true!
                        const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
                            A7XX,
                            .color_format = hw_src_fmt,
                            .tile_mode = TILE6_LINEAR,
                            .color_swap = src_sw,
                            .flags = false,
                            .srgb = srgb,
                            .samples = MSAA_ONE,
                            .filter = true,
                            .unk20 = true,
                            .unk22 = true,
                        );
                        const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = src_w, .height = src_h);
                        const auto src_pitch_r = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = src_pitch);
                        const uint32_t src_regs[5] = {
                            static_cast<uint32_t>(src_info.value),
                            static_cast<uint32_t>(src_size.value),
                            static_cast<uint32_t>(src_va & 0xFFFFFFFFu),
                            static_cast<uint32_t>((src_va >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(src_pitch_r.value),
                        };
                        st = writer.emit_pkt4(src_info.reg, src_regs, 5);
                        if (st != NM_EMIT_OK) return st;

                        const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A7XX>({}).reg;
                        const uint32_t zero_flags[3] = {0u, 0u, 0u};
                        st = writer.emit_pkt4(src_flag_reg, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                            .color_format = hw_dst_fmt,
                            .tile_mode = TILE6_LINEAR,
                            .color_swap = sw,
                            .flags = false,
                            .srgb = srgb,
                        );
                        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
                        const uint32_t dst_regs[4] = {
                            static_cast<uint32_t>(dst_info.value),
                            static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                            static_cast<uint32_t>((dst_va >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(dst_pitch_r.value),
                        };
                        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                        if (st != NM_EMIT_OK) return st;

                        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = 0, .y = 0);
                        const auto br = GRAS_A2D_DEST_BR(A7XX, .x = dst_w - 1u, .y = dst_h - 1u);
                        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
                        st = writer.emit_pkt4(tl.reg, rect, 2);
                        if (st != NM_EMIT_OK) return st;

                        const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
                        const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(src_w - 1u));
                        const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = 0);
                        const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(src_h - 1u));
                        const uint32_t src_win[4] = {
                            static_cast<uint32_t>(sx0.value),
                            static_cast<uint32_t>(sx1.value),
                            static_cast<uint32_t>(sy0.value),
                            static_cast<uint32_t>(sy1.value),
                        };
                        st = writer.emit_pkt4(sx0.reg, src_win, 4);
                        if (st != NM_EMIT_OK) return st;

                        const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = 0, .y = 0);
                        const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = dst_w - 1u, .y = dst_h - 1u);
                        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
                        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                        if (st != NM_EMIT_OK) return st;

                        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
                        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                        if (st != NM_EMIT_OK) return st;

                        // Flush CCU/UCHE before next mip level reads lvl+1 as its TPL1 source!
                        st = writer.emit_a740_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                break;
            }

            case NM_CMD_BARRIER: {
                BarrierOriginScope origin(writer, NmBarrierOrigin::Planner);
                if (t_prof.armed) t_prof.cur_barriers++;
                const bool flush = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_FLUSH) != 0;
                const bool inv = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE) != 0;
                const uint32_t src_stages = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t dst_stages = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t res_hints = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                st = writer.ensure_budget(32, 0, 0, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                const bool pure_uche = a740_ubwc_uche_ok
                    ? writer.is_pure_uche_or_image_dirty()
                    : writer.is_pure_uche_dirty();
                if (!sDisableCsUcheLookahead &&
                    !writer.in_pass() &&
                    (res_hints & 16u) == 0u &&
                    (a740_ubwc_uche_ok || (res_hints & 2u) == 0u) &&
                    pure_uche &&
                    next_work_is_direct_compute(ci)) {
                    st = writer.emit_a740_uche_coherent_barrier();
                } else {
                    st = writer.emit_a740_barrier_ex(flush, inv, flush || inv, src_stages, dst_stages, res_hints);
                }
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_WRITE_TIMESTAMP: {
                const uint64_t dst_va = cmd.inline_args[0];
                if (dst_va == 0 || (dst_va & 7u) != 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                st = writer.ensure_budget(6, n_bos + 1, n_relocs, 0);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;

                const auto r2m0 = CP_REG_TO_MEM_0(
                    .reg = REG_A6XX_CP_ALWAYS_ON_COUNTER,
                    .cnt = 2,
                    ._64b = true,
                );
                const uint32_t pkt[3] = {
                    static_cast<uint32_t>(r2m0.value),
                    static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                    static_cast<uint32_t>((dst_va >> 32) & 0xFFFFFFFFu),
                };
                st = writer.emit_pkt7(CP_REG_TO_MEM, pkt, 3);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_SIGNAL_FENCE: {
                if (writer.in_pass()) {
                    st = emit_render_pass_inner_cmd(writer, ci, false, cur_pass_state);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                const uint64_t event_va = cmd.inline_args[0];
                const uint64_t event_val = cmd.inline_args[1];
                BarrierOriginScope origin(writer, event_va != 0ULL ? NmBarrierOrigin::EventSignal
                                                                   : NmBarrierOrigin::Fence);
                if (event_va != 0ULL && (event_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                st = writer.ensure_budget(24, n_bos + (event_va ? 1u : 0u), n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                if (!sDisableCsUcheLookahead &&
                    event_va == 0ULL &&
                    (a740_ubwc_uche_ok ? writer.is_pure_uche_or_image_dirty() : writer.is_pure_uche_dirty()) &&
                    next_work_is_direct_compute(ci)) {
                    st = writer.emit_a740_uche_coherent_barrier();
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                if (!sDisableScopedFenceSync && event_va == 0ULL && cmd.inline_args[1] != 0ULL) {
                    const uint32_t f_src = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                    const uint32_t f_dst = static_cast<uint32_t>((cmd.inline_args[1] >> 32u) & 0xFFFFFFFFu);
                    const uint32_t f_hints = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                    st = writer.emit_a740_barrier_ex(true, true, true, f_src, f_dst, f_hints);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                // MTLEvent signal only publishes prior writes; the waiter invalidates its own caches
                // (same-submit: full barrier after CP_WAIT_REG_MEM; cross-submit: ring prologue).
                if (!sDisableScopedEventSignal && IbWriter::fast_sync_enabled() &&
                    !writer.is_a750() && event_va != 0ULL) {
                    st = writer.emit_a740_barrier_ex(true, false, true, 0u, 0u, 0u);
                } else {
                    st = writer.emit_a740_barrier(true, true, true);
                }
                if (st != NM_EMIT_OK) return st;
                if (event_va != 0ULL) {
                    const uint32_t mw_pkt[4] = {
                        static_cast<uint32_t>(event_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((event_va >> 32u) & 0xFFFFFFFFu),
                        static_cast<uint32_t>(event_val & 0xFFFFFFFFu),
                        static_cast<uint32_t>((event_val >> 32u) & 0xFFFFFFFFu),
                    };
                    st = writer.emit_pkt7(CP_MEM_WRITE, mw_pkt, 4);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                    if (st != NM_EMIT_OK) return st;
                }
                break;
            }

            case NM_CMD_WAIT_FENCE: {
                if (writer.in_pass()) {
                    st = emit_render_pass_inner_cmd(writer, ci, false, cur_pass_state);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                const uint64_t event_va = cmd.inline_args[0];
                const uint64_t event_val = cmd.inline_args[1];
                const bool gpu_poll = (cmd.inline_args[2] & 1ULL) != 0ULL;
                BarrierOriginScope origin(writer, event_va != 0ULL ? NmBarrierOrigin::EventWait
                                                                   : NmBarrierOrigin::Fence);
                if (event_va != 0ULL && (event_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                // Contract 7 (#237.4): CP_WAIT_REG_MEM(WRITE_GE) polls 32 bits only — honestly reject
                // gpu_poll for 64-bit event values > UINT32_MAX rather than silently truncating to lo32!
                if (event_va != 0ULL && gpu_poll && event_val > UINT32_MAX) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                st = writer.ensure_budget(28, n_bos + (event_va ? 1u : 0u), n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                if (event_va == 0ULL &&
                    !sDisableCsUcheLookahead &&
                    (a740_ubwc_uche_ok ? writer.is_pure_uche_or_image_dirty() : writer.is_pure_uche_dirty()) &&
                    next_work_is_direct_compute(ci)) {
                    st = writer.emit_a740_uche_coherent_barrier();
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                if (!sDisableScopedFenceSync && event_va == 0ULL && cmd.inline_args[1] != 0ULL) {
                    const uint32_t f_src = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                    const uint32_t f_dst = static_cast<uint32_t>((cmd.inline_args[1] >> 32u) & 0xFFFFFFFFu);
                    const uint32_t f_hints = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                    st = writer.emit_a740_barrier_ex(true, true, true, f_src, f_dst, f_hints);
                    if (st != NM_EMIT_OK) return st;
                    if (f_src == 0u || f_dst == 0u) {
                        st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
                        if (st != NM_EMIT_OK) return st;
                    }
                    break;
                }
                if (event_va != 0ULL && gpu_poll) {
                    // Explicit same-submit GPU memory wait via CP_WAIT_REG_MEM(WRITE_GE, POLL_MEMORY).
                    const uint32_t wrm[6] = {
                        CP_WAIT_REG_MEM_0_FUNCTION(WRITE_GE) | CP_WAIT_REG_MEM_0_POLL(POLL_MEMORY),
                        static_cast<uint32_t>(event_va & 0xFFFFFFFFu),
                        static_cast<uint32_t>((event_va >> 32u) & 0xFFFFFFFFu),
                        static_cast<uint32_t>(event_val & 0xFFFFFFFFu),
                        0xFFFFFFFFu,
                        16u,
                    };
                    st = writer.emit_pkt7(CP_WAIT_REG_MEM, wrm, 6);
                    if (st != NM_EMIT_OK) return st;
                }
                st = writer.emit_a740_barrier(true, true, true);
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            case NM_CMD_PRESENT_SCANOUT: {
                st = writer.ensure_budget(16, n_bos + 1, n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_a740_barrier(true, false, true);
                if (st != NM_EMIT_OK) return st;
                break;
            }

            default:
                return NM_EMIT_ERR_INVALID_COMMAND_OPCODE;
        }
        if (t_prof.armed && prof_blit_start != UINT32_MAX && t_prof.entries.size() < 512u) {
            uint32_t prof_blit_end = UINT32_MAX;
            st = emit_prof_ts(writer, prof_blit_end);
            if (st != NM_EMIT_OK) return st;
            NmPm4PassProfileEntry pe{};
            pe.kind = 4u;
            pe.c0_fmt = static_cast<uint16_t>(cmd.opcode);
            switch (cmd.opcode) {
                case NM_CMD_BLIT_FILL_BUFFER:
                    pe.width = static_cast<uint32_t>(std::min<uint64_t>(cmd.inline_args[1], 0xFFFFFFFFULL));
                    break;
                case NM_CMD_BLIT_COPY_BUFFER:
                    pe.width = static_cast<uint32_t>(std::min<uint64_t>(cmd.inline_args[2], 0xFFFFFFFFULL));
                    pe.flags = (((cmd.inline_args[0] & 63u) != (cmd.inline_args[1] & 63u)) ? 1u : 0u);
                    break;
                case NM_CMD_BLIT_CLEAR_TEXTURE:
                    pe.width = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                    pe.height = static_cast<uint32_t>(cmd.inline_args[1] >> 32);
                    pe.ds_fmt = static_cast<uint16_t>((cmd.inline_args[2] >> 32) & 0xFFFFu);
                    break;
                case NM_CMD_BLIT_COPY_TEXTURE:
                    pe.width = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                    pe.height = static_cast<uint32_t>(cmd.inline_args[2] >> 32);
                    pe.ds_fmt = static_cast<uint16_t>(cmd.inline_args[4] & 0xFFFFu);
                    break;
                case NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE:
                case NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER:
                    if (cmd.payload_bytes >= sizeof(NmBufferTextureCopyPayload)) {
                        NmBufferTextureCopyPayload cp{};
                        std::memcpy(&cp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(cp));
                        pe.width = cp.copy_width;
                        pe.height = cp.copy_height;
                        pe.ds_fmt = cp.pixel_format;
                        pe.draws = cp.tex_layout;
                    }
                    break;
                case NM_CMD_BLIT_GENERATE_MIPMAPS:
                    if (cmd.payload_bytes >= sizeof(NmMipmapGenPayload)) {
                        NmMipmapGenPayload mp{};
                        std::memcpy(&mp, batch_bytes + hdr.payload_offset + cmd.payload_offset, sizeof(mp));
                        pe.width = mp.width0;
                        pe.height = mp.height0;
                        pe.ds_fmt = mp.pixel_format;
                        pe.draws = static_cast<uint16_t>(mp.mip_levels);
                    }
                    break;
                default:
                    break;
            }
            pe.ts_start_slot = prof_blit_start;
            pe.ts_end_slot = prof_blit_end;
            pe.barriers_before = t_prof.cur_barriers;
            t_prof.cur_barriers = 0u;
            t_prof.entries.push_back(pe);
        }
    }

    st = ensure_sysmem_ccu_mode();
    if (st != NM_EMIT_OK) return st;
    if (t_prof.armed && hdr.command_count > 0u) {
        st = emit_prof_ts(writer, t_prof.batch_end_slot);
        if (st != NM_EMIT_OK) return st;
    }
    st = writer.finish(out);
    if (st == NM_EMIT_OK) {
        if (batch_gmem_emitted > 0ULL) {
            g_pm4_gmem_emitted.fetch_add(batch_gmem_emitted, std::memory_order_relaxed);
        }
        if (batch_sysmem_emitted > 0ULL) {
            g_pm4_sysmem_emitted.fetch_add(batch_sysmem_emitted, std::memory_order_relaxed);
        }
        if (batch_a740_high_tile_demoted > 0ULL) {
            g_pm4_a740_high_tile_demoted.fetch_add(batch_a740_high_tile_demoted, std::memory_order_relaxed);
        }
        if (batch_msaa_gmem_emitted > 0ULL) {
            g_pm4_msaa_gmem_emitted.fetch_add(batch_msaa_gmem_emitted, std::memory_order_relaxed);
        }
    }
    return st;
}

NmEmitStatus serialize_segmented_batch_to_rd(const SegmentedBatch &batch,
                                             uint64_t base_ib_va,
                                             std::vector<uint8_t> &rd_out) {
    if (base_ib_va == 0 || (base_ib_va & 0xFFFu) != 0) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    rd_out.clear();

    // RD_CHIP_ID = 14 (uint64_t 0x43050a01)
    const uint64_t chip_id = NM_ADRENO740_CHIP_ID;
    append_rd_section(rd_out, 14, &chip_id, sizeof(chip_id));

    // RD_CMD = 2 (ASCII tag)
    const char tag[] = "NativeMetal-pm4-a740";
    append_rd_section(rd_out, 2, tag, static_cast<uint32_t>(sizeof(tag)));

    uint64_t cur_va = base_ib_va;
    std::vector<std::pair<uint64_t, uint32_t>> cs_entries;
    const uint32_t ib2_pkt7_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_INDIRECT_BUFFER), 3u);
    const uint32_t load_tex_pkt7_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_LOAD_STATE6_FRAG), 3u);
    const uint32_t ps_tex_base_pkt4_hdr = pm4_pkt4_hdr(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, 2u);
    const uint32_t load_tex_state_mask =
        CP_LOAD_STATE6_0_STATE_TYPE__MASK |
        CP_LOAD_STATE6_0_STATE_SRC__MASK |
        CP_LOAD_STATE6_0_STATE_BLOCK__MASK;
    const uint32_t load_tex_state_val =
        CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
        CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
        CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX);
    size_t matched_patches_total = 0u;
    for (const auto &seg : batch.segments) {
        if (seg.word_count == 0) continue;
        if (static_cast<uint64_t>(seg.word_offset) + seg.word_count > batch.words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t ib1_byte_len = seg.word_count * 4u;

        // Collect unique IB2 / descriptor tail blocks referenced by patches targeting this segment.
        struct PlacedIb2 {
            uint32_t src_off;
            uint32_t word_cnt;
            uint32_t bo_byte_off;
        };
        std::vector<PlacedIb2> placed;
        std::vector<const NmPm4Ib2Patch *> seg_patches;
        uint32_t cursor = ib1_byte_len;
        for (const auto &p : batch.ib2_patches) {
            if (p.segment_index != seg.ib_index) continue;
            if (p.ib2_word_count == 0u || p.ib2_word_count > 0xFFFFFu ||
                static_cast<uint64_t>(p.ib2_word_offset) + p.ib2_word_count > batch.ib2_words.size() ||
                p.ib1_word_offset == 0u ||
                static_cast<uint64_t>(p.ib1_word_offset) + 2ULL > seg.word_count) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            seg_patches.push_back(&p);
            bool seen = false;
            for (const auto &pl : placed) {
                if (pl.src_off == p.ib2_word_offset && pl.word_cnt == p.ib2_word_count) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                cursor = (cursor + 63u) & ~63u;
                placed.push_back({p.ib2_word_offset, p.ib2_word_count, cursor});
                cursor += p.ib2_word_count * 4u;
            }
        }
        const uint32_t total_byte_len = placed.empty() ? ib1_byte_len : cursor;
        const uint32_t aligned_len = (total_byte_len + 4095u) & ~4095u;

        // RD_GPUADDR = 3 (uint32_t lo, uint32_t size, uint32_t hi)
        const uint32_t gpuaddr[3] = {
            static_cast<uint32_t>(cur_va & 0xFFFFFFFFu),
            aligned_len,
            static_cast<uint32_t>((cur_va >> 32) & 0xFFFFFFFFu),
        };
        append_rd_section(rd_out, 3, gpuaddr, sizeof(gpuaddr));

        // RD_BUFFER_CONTENTS = 12 (IB1 prefix + 64B-aligned IB2 blocks + patched IOVAs)
        std::vector<uint8_t> bo_data(aligned_len, 0);
        std::memcpy(bo_data.data(), batch.words.data() + seg.word_offset, ib1_byte_len);
        for (const auto &pl : placed) {
            std::memcpy(bo_data.data() + pl.bo_byte_off,
                        batch.ib2_words.data() + pl.src_off,
                        pl.word_cnt * 4u);
        }
        std::vector<std::pair<uint32_t, uint32_t>> used_spans;
        used_spans.reserve(seg_patches.size());
        for (const NmPm4Ib2Patch *p : seg_patches) {
            uint32_t prev1 = 0u;
            std::memcpy(&prev1, bo_data.data() + (p->ib1_word_offset - 1u) * 4u, 4u);
            uint32_t pkt_start = 0u, pkt_end = 0u;
            bool ok = false;
            if (static_cast<uint64_t>(p->ib1_word_offset) + 3ULL <= seg.word_count &&
                prev1 == ib2_pkt7_hdr) {
                uint32_t sz_w = 0u;
                std::memcpy(&sz_w, bo_data.data() + (p->ib1_word_offset + 2u) * 4u, 4u);
                if (sz_w == p->ib2_word_count) {
                    pkt_start = p->ib1_word_offset - 1u;
                    pkt_end = p->ib1_word_offset + 3u;
                    ok = true;
                }
            } else if (p->ib1_word_offset >= 2u) {
                uint32_t prev2 = 0u;
                std::memcpy(&prev2, bo_data.data() + (p->ib1_word_offset - 2u) * 4u, 4u);
                if (prev2 == load_tex_pkt7_hdr &&
                    (prev1 & load_tex_state_mask) == load_tex_state_val &&
                    ((prev1 >> CP_LOAD_STATE6_0_NUM_UNIT__SHIFT) * 16u) == p->ib2_word_count) {
                    pkt_start = p->ib1_word_offset - 2u;
                    pkt_end = p->ib1_word_offset + 2u;
                    ok = true;
                }
            }
            if (!ok && prev1 == ps_tex_base_pkt4_hdr &&
                (p->ib2_word_count % 16u) == 0u && p->ib2_word_count <= 128u) {
                pkt_start = p->ib1_word_offset - 1u;
                pkt_end = p->ib1_word_offset + 2u;
                ok = true;
            }
            if (!ok) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            for (const auto &sp : used_spans) {
                if (pkt_start < sp.second && sp.first < pkt_end) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
            }
            used_spans.push_back({pkt_start, pkt_end});
            uint64_t target_va = 0ULL;
            for (const auto &pl : placed) {
                if (pl.src_off == p->ib2_word_offset && pl.word_cnt == p->ib2_word_count) {
                    target_va = cur_va + pl.bo_byte_off;
                    break;
                }
            }
            const uint32_t va_lo = static_cast<uint32_t>(target_va & 0xFFFFFFFFu);
            const uint32_t va_hi = static_cast<uint32_t>((target_va >> 32) & 0xFFFFFFFFu);
            std::memcpy(bo_data.data() + p->ib1_word_offset * 4u, &va_lo, 4u);
            std::memcpy(bo_data.data() + (p->ib1_word_offset + 1u) * 4u, &va_hi, 4u);
        }
        append_rd_section(rd_out, 12, bo_data.data(), aligned_len);

        matched_patches_total += seg_patches.size();
        cs_entries.emplace_back(cur_va, seg.word_count);
        cur_va += aligned_len;
    }
    if (matched_patches_total != batch.ib2_patches.size()) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }

    // RD_CMDSTREAM_ADDR = 6 (uint32_t lo, uint32_t sizedwords, uint32_t hi)
    for (const auto &[va, dwords] : cs_entries) {
        const uint32_t cs_addr[3] = {
            static_cast<uint32_t>(va & 0xFFFFFFFFu),
            dwords,
            static_cast<uint32_t>((va >> 32) & 0xFFFFFFFFu),
        };
        append_rd_section(rd_out, 6, cs_addr, sizeof(cs_addr));
    }
    return NM_EMIT_OK;
}

NmEmitStatus emit_command_batch(const uint8_t *batch_bytes, size_t batch_len,
                                uint64_t expected_as_generation, const IbLimits &limits,
                                SegmentedBatch &out) {
    return emit_command_batch_opts(batch_bytes, batch_len, expected_as_generation, limits, 1, out);
}

} // namespace nm::pm4

namespace {

thread_local nm::pm4::SegmentedBatch g_tls_emit_batch;
thread_local bool g_tls_emit_borrowed = false;

void trim_tls_emit_batch(nm::pm4::SegmentedBatch &batch) {
    // Cap retained TLS scratch capacity (<= 2 MiB words / 1 MiB IB2) so occasional huge
    // frames do not pin excess memory permanently on idle threads.
    if (batch.words.capacity() > 524288u) {
        std::vector<uint32_t>().swap(batch.words);
    }
    if (batch.ib2_words.capacity() > 262144u) {
        std::vector<uint32_t>().swap(batch.ib2_words);
    }
    if (batch.bo_refs.capacity() > 4096u) {
        decltype(batch.bo_refs)().swap(batch.bo_refs);
    }
    if (batch.relocs.capacity() > 8192u) {
        decltype(batch.relocs)().swap(batch.relocs);
    }
}

NmEmitStatus emit_batch_cabi_impl(const uint8_t *batch_bytes, size_t batch_len,
                                  uint64_t expected_as_generation,
                                  const NmPm4EmitConfig *config,
                                  const NmPm4OqConfig *oq_config,
                                  int verify_checksum,
                                  bool borrow_tls,
                                  NmPm4SegmentedResult *out_result) {
    if (!out_result) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (g_tls_emit_borrowed) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    g_pm4_err_detail[0] = '\0';
    g_pm4_last_ci = 0u;
    g_pm4_last_op = 0u;
    g_pm4_last_tag = "none";
    g_pm4_has_rp = false;

#if defined(__EXCEPTIONS) && __EXCEPTIONS
    try {
#endif
        nm::pm4::IbLimits limits{};
        if (config) {
            if (config->max_dwords_per_ib > 0) limits.max_dwords_per_ib = config->max_dwords_per_ib;
            if (config->max_bo_refs_per_ib > 0) limits.max_bo_refs_per_ib = config->max_bo_refs_per_ib;
            if (config->max_relocs_per_ib > 0) limits.max_relocs_per_ib = config->max_relocs_per_ib;
            if (config->max_segments > 0) limits.max_segments = config->max_segments;
            if (config->chip_id != 0) limits.chip_id = config->chip_id;
            limits.enable_gmem_ib2 = (config->flags & NM_PM4_EMIT_FLAG_GMEM_IB2) != 0u;
            limits.skip_reloc_tables = (config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u;
            limits.lrz_scratch_va = config->lrz_scratch_va;
            limits.lrz_scratch_bytes = config->lrz_scratch_bytes;
            limits.lrz_tracker = config->lrz_tracker;
            limits.vsc_bo_va = config->vsc_bo_va;
            limits.vsc_bo_bytes = config->vsc_bo_bytes;
        }
        if (oq_config) {
            limits.oq_scratch_va = oq_config->scratch_va;
            limits.oq_scratch_bytes = oq_config->scratch_bytes;
            limits.oq_scratch_token = oq_config->scratch_token;
        }

        nm::pm4::SegmentedBatch &batch = g_tls_emit_batch;
        NmEmitStatus st = nm::pm4::emit_command_batch_opts(
            batch_bytes, batch_len, expected_as_generation, limits, verify_checksum, batch);
        if (st != NM_EMIT_OK) {
            if (g_pm4_has_rp) {
                const auto &r = g_pm4_last_rp;
                std::snprintf(g_pm4_err_detail, sizeof(g_pm4_err_detail),
                    "ci=%u op=%u tag=%s rp=%ux%u s=%u mode=%u res=%u c=%u(fmt=%u,lay=%u,ld=%u,st=%u,str=%u) ds=%u(fmt=%u,lay=%u,ld=%u)",
                    g_pm4_last_ci, g_pm4_last_op, g_pm4_last_tag,
                    r.render_width, r.render_height, r.sample_count, r.render_mode, r.reserved,
                    r.color_count, r.colors[0].pixel_format, r.colors[0].layout,
                    r.colors[0].load_action, r.colors[0].store_action, r.colors[0].stride_bytes,
                    r.has_depth_stencil, r.depth_stencil.pixel_format, r.depth_stencil.layout,
                    r.depth_stencil.load_action);
            } else {
                std::snprintf(g_pm4_err_detail, sizeof(g_pm4_err_detail),
                    "ci=%u op=%u tag=%s no_rp", g_pm4_last_ci, g_pm4_last_op, g_pm4_last_tag);
            }
            trim_tls_emit_batch(batch);
            return st;
        }

        const bool skip_reloc_tables =
            config && ((config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u);

        if (borrow_tls) {
            auto borrow_vec = [](auto &vec, auto *&ptr, uint32_t &cnt) {
                cnt = static_cast<uint32_t>(vec.size());
                ptr = vec.empty() ? nullptr : vec.data();
            };
            borrow_vec(batch.words, out_result->words, out_result->word_count);
            borrow_vec(batch.segments, out_result->segments, out_result->segment_count);
            if (!skip_reloc_tables) {
                borrow_vec(batch.bo_refs, out_result->bo_refs, out_result->bo_ref_count);
                borrow_vec(batch.relocs, out_result->relocs, out_result->reloc_count);
                borrow_vec(batch.fences, out_result->fences, out_result->fence_count);
            }
            borrow_vec(batch.ib2_words, out_result->ib2_words, out_result->ib2_word_count);
            borrow_vec(batch.ib2_patches, out_result->ib2_patches, out_result->ib2_patch_count);
            g_tls_emit_borrowed = true;
            return NM_EMIT_OK;
        }

        auto alloc_copy = [](auto &vec, auto *&ptr, uint32_t &cnt) -> bool {
            cnt = static_cast<uint32_t>(vec.size());
            if (vec.empty()) {
                ptr = nullptr;
                return true;
            }
            using T = typename std::decay_t<decltype(vec)>::value_type;
            ptr = static_cast<T *>(std::malloc(vec.size() * sizeof(T)));
            if (!ptr) return false;
            std::memcpy(ptr, vec.data(), vec.size() * sizeof(T));
            return true;
        };

        if (!alloc_copy(batch.words, out_result->words, out_result->word_count) ||
            !alloc_copy(batch.segments, out_result->segments, out_result->segment_count) ||
            (!skip_reloc_tables &&
             (!alloc_copy(batch.bo_refs, out_result->bo_refs, out_result->bo_ref_count) ||
              !alloc_copy(batch.relocs, out_result->relocs, out_result->reloc_count) ||
              !alloc_copy(batch.fences, out_result->fences, out_result->fence_count))) ||
            !alloc_copy(batch.ib2_words, out_result->ib2_words, out_result->ib2_word_count) ||
            !alloc_copy(batch.ib2_patches, out_result->ib2_patches, out_result->ib2_patch_count)) {
            nm_pm4_a740_result_free(out_result);
            trim_tls_emit_batch(batch);
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        trim_tls_emit_batch(batch);
        return NM_EMIT_OK;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        if (!borrow_tls) nm_pm4_a740_result_free(out_result);
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        if (!borrow_tls) nm_pm4_a740_result_free(out_result);
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
}

} // namespace

extern "C" {

NmEmitStatus nm_pm4_a740_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result) {
    return emit_batch_cabi_impl(batch_bytes, batch_len, expected_as_generation, config, nullptr, 1,
                                false, out_result);
}

NmEmitStatus nm_pm4_a740_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result) {
    return emit_batch_cabi_impl(batch_bytes, batch_len, expected_as_generation, config, nullptr, 0,
                                false, out_result);
}

NmEmitStatus nm_pm4_a740_emit_batch_inprocess_borrowed(const uint8_t *batch_bytes, size_t batch_len,
                                                       uint64_t expected_as_generation,
                                                       const NmPm4EmitConfig *config,
                                                       NmPm4SegmentedResult *out_result) {
    return emit_batch_cabi_impl(batch_bytes, batch_len, expected_as_generation, config, nullptr, 0,
                                true, out_result);
}

NmEmitStatus nm_pm4_a740_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result) {
    return emit_batch_cabi_impl(batch_bytes, batch_len, expected_as_generation, config, oq_config, 1,
                                false, out_result);
}

NmEmitStatus nm_pm4_a740_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result) {
    return emit_batch_cabi_impl(batch_bytes, batch_len, expected_as_generation, config, oq_config, 0,
                                false, out_result);
}

NmEmitStatus nm_pm4_a740_emit_batch_inprocess_borrowed_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result) {
    return emit_batch_cabi_impl(batch_bytes, batch_len, expected_as_generation, config, oq_config, 0,
                                true, out_result);
}

void nm_pm4_a740_release_borrowed(void) {
    if (g_tls_emit_borrowed) {
        g_tls_emit_borrowed = false;
        trim_tls_emit_batch(g_tls_emit_batch);
    }
}

const char *nm_pm4_a740_last_error_detail(void) {
    return g_pm4_err_detail;
}

void nm_pm4_a740_result_free(NmPm4SegmentedResult *result) {
    if (!result) return;
    std::free(result->words);
    std::free(result->segments);
    std::free(result->bo_refs);
    std::free(result->relocs);
    std::free(result->fences);
    std::free(result->ib2_words);
    std::free(result->ib2_patches);
    std::memset(result, 0, sizeof(*result));
}

NmEmitStatus nm_pm4_a740_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path) {
    if (!result || !out_path) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    nm::pm4::SegmentedBatch batch;
    if (result->word_count > 0 && result->words) {
        batch.words.assign(result->words, result->words + result->word_count);
    }
    if (result->segment_count > 0 && result->segments) {
        batch.segments.assign(result->segments, result->segments + result->segment_count);
    }
    if (result->ib2_word_count > 0 && result->ib2_words) {
        batch.ib2_words.assign(result->ib2_words, result->ib2_words + result->ib2_word_count);
    }
    if (result->ib2_patch_count > 0 && result->ib2_patches) {
        batch.ib2_patches.assign(result->ib2_patches, result->ib2_patches + result->ib2_patch_count);
    }
    std::vector<uint8_t> rd;
    NmEmitStatus st = nm::pm4::serialize_segmented_batch_to_rd(batch, base_ib_va, rd);
    if (st != NM_EMIT_OK) return st;

    std::FILE *fp = std::fopen(out_path, "wb");
    if (!fp) return NM_EMIT_ERR_INVALID_ARGUMENT;
    const size_t n = std::fwrite(rd.data(), 1, rd.size(), fp);
    std::fclose(fp);
    return (n == rd.size()) ? NM_EMIT_OK : NM_EMIT_ERR_OUT_OF_CAPACITY;
}

NmEmitStatus nm_pm4_a740_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count) {
    if (!pl || !out_words || !out_word_count) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    *out_word_count = 0u;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    try {
#endif
        nm::pm4::IbLimits lim{};
        lim.max_segments = 1;
        lim.emit_ib1_preamble = false;
        lim.max_dwords_per_ib = 1024u;
        nm::pm4::IbWriter w(lim);
        NmEmitStatus st = w.ensure_budget(512u, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (st != NM_EMIT_OK) return st;
        st = nm::pm4::emit_render_pipeline_state_immutable(w, *pl, mrt_ext, link_ext, ext2);
        if (st != NM_EMIT_OK) return st;
        nm::pm4::SegmentedBatch batch{};
        st = w.finish(batch);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cnt = static_cast<uint32_t>(batch.words.size());
        if (cnt == 0u || cnt > 0xFFFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (cnt > out_capacity_words) {
            *out_word_count = cnt;
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        std::memcpy(out_words, batch.words.data(), static_cast<size_t>(cnt) * sizeof(uint32_t));
        *out_word_count = cnt;
        return NM_EMIT_OK;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
}

NmEmitStatus nm_pm4_a740_compile_pso_draw_state_binning(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count) {
    if (!pl || !out_words || !out_word_count) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    *out_word_count = 0u;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    try {
#endif
        nm::pm4::IbLimits lim{};
        lim.max_segments = 1;
        lim.emit_ib1_preamble = false;
        lim.max_dwords_per_ib = 1024u;
        nm::pm4::IbWriter w(lim);
        NmEmitStatus st = w.ensure_budget(512u, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (st != NM_EMIT_OK) return st;
        st = nm::pm4::emit_render_pipeline_state_binning_immutable(w, *pl, mrt_ext, link_ext, ext2);
        if (st != NM_EMIT_OK) return st;
        nm::pm4::SegmentedBatch batch{};
        st = w.finish(batch);
        if (st != NM_EMIT_OK) return st;
        const uint32_t cnt = static_cast<uint32_t>(batch.words.size());
        if (cnt == 0u || cnt > 0xFFFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (cnt > out_capacity_words) {
            *out_word_count = cnt;
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        std::memcpy(out_words, batch.words.data(), static_cast<size_t>(cnt) * sizeof(uint32_t));
        *out_word_count = cnt;
        return NM_EMIT_OK;
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
}

void nm_pm4_a740_get_fb_guard_stats(NmPm4FbGuardStats *out_stats) {
    if (!out_stats) return;
    out_stats->gmem_kept = nm::pm4::g_fb_guard_gmem_kept.load(std::memory_order_relaxed);
    out_stats->sysmem_demoted = nm::pm4::g_fb_guard_sysmem_demoted.load(std::memory_order_relaxed);
    out_stats->max_tiles_seen = nm::pm4::g_fb_guard_max_tiles.load(std::memory_order_relaxed);
    out_stats->max_draws_seen = nm::pm4::g_fb_guard_max_draws.load(std::memory_order_relaxed);
    out_stats->max_barriers_seen = nm::pm4::g_fb_guard_max_barriers.load(std::memory_order_relaxed);
}

void nm_pm4_a740_get_pass_emit_stats(NmPm4PassEmitStats *out_stats) {
    if (!out_stats) return;
    out_stats->gmem_emitted = nm::pm4::g_pm4_gmem_emitted.load(std::memory_order_relaxed);
    out_stats->sysmem_emitted = nm::pm4::g_pm4_sysmem_emitted.load(std::memory_order_relaxed);
    out_stats->a740_high_tile_demoted = nm::pm4::g_pm4_a740_high_tile_demoted.load(std::memory_order_relaxed);
}

uint64_t nm_pm4_a740_get_msaa_gmem_emitted(void) {
    return nm::pm4::g_pm4_msaa_gmem_emitted.load(std::memory_order_relaxed);
}

void nm_pm4_a740_reset_pass_emit_stats(void) {
    nm::pm4::g_pm4_gmem_emitted.store(0ULL, std::memory_order_relaxed);
    nm::pm4::g_pm4_sysmem_emitted.store(0ULL, std::memory_order_relaxed);
    nm::pm4::g_pm4_a740_high_tile_demoted.store(0ULL, std::memory_order_relaxed);
    nm::pm4::g_pm4_msaa_gmem_emitted.store(0ULL, std::memory_order_relaxed);
}

void nm_pm4_a740_set_a740_gmem_clear_ubwc_override(int state) {
    nm::pm4::g_a740_gmem_clear_ubwc_override.store(state, std::memory_order_relaxed);
}

void nm_pm4_a740_set_a740_3d_sysmem_1x_override(int state) {
    nm::pm4::g_a740_3d_sysmem_1x_override.store(state, std::memory_order_relaxed);
}

void nm_pm4_a740_set_a740_prefer_sysmem_1x_override(int state) {
    nm::pm4::g_a740_prefer_sysmem_1x_override.store(state, std::memory_order_relaxed);
}

int nm_pm4_a740_take_last_failure(char *site_out, size_t site_cap, uint32_t *cmd_index_out,
                                  uint32_t *opcode_out) {
    const auto &f = nm::pm4::g_emit_fail_site;
    if (f.file == nullptr) return 0;
    if (site_out && site_cap > 0) {
        std::snprintf(site_out, site_cap, "%s:%d", f.file, f.line);
    }
    if (cmd_index_out) *cmd_index_out = f.cmd_index;
    if (opcode_out) *opcode_out = f.opcode;
    nm::pm4::emit_fail_reset();
    return 1;
}

void nm_pm4_a740_profile_arm(uint64_t ts_bo_va, uint32_t max_slots) {
    nm::pm4::t_prof.armed = (ts_bo_va != 0ULL && max_slots >= 4u);
    nm::pm4::t_prof.ts_bo_va = ts_bo_va;
    nm::pm4::t_prof.max_slots = max_slots;
    nm::pm4::t_prof.next_slot = 0u;
    nm::pm4::t_prof.batch_start_slot = UINT32_MAX;
    nm::pm4::t_prof.batch_end_slot = UINT32_MAX;
    nm::pm4::t_prof.cur_barriers = 0u;
    nm::pm4::t_prof.open_sysmem_idx = -1;
    nm::pm4::t_prof.entries.clear();
}

uint32_t nm_pm4_a740_profile_take(NmPm4PassProfileEntry *out_entries, uint32_t max_entries,
                                  uint32_t *out_total_slots, uint32_t *out_batch_start_slot,
                                  uint32_t *out_batch_end_slot) {
    nm::pm4::t_prof.armed = false;
    if (out_total_slots) *out_total_slots = nm::pm4::t_prof.next_slot;
    if (out_batch_start_slot) *out_batch_start_slot = nm::pm4::t_prof.batch_start_slot;
    if (out_batch_end_slot) *out_batch_end_slot = nm::pm4::t_prof.batch_end_slot;
    const uint32_t n = static_cast<uint32_t>(nm::pm4::t_prof.entries.size());
    const uint32_t copy_n = (out_entries && max_entries > 0u) ? std::min<uint32_t>(n, max_entries) : 0u;
    if (copy_n > 0u) {
        std::memcpy(out_entries, nm::pm4::t_prof.entries.data(), copy_n * sizeof(NmPm4PassProfileEntry));
    }
    nm::pm4::t_prof.entries.clear();
    return copy_n;
}
} // extern "C"
