// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <atomic>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unistd.h>
#include <unordered_map>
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

    void clear() {
        items.clear();
        index.reset();
    }
    void add(const NmResourceToken &tok) {
        if (index.find(items.data(), size(), tok) != UINT32_MAX) return;
        items.push_back(tok);
        index.note_appended(items.data(), size());
    }
    [[nodiscard]] uint32_t size() const { return static_cast<uint32_t>(items.size()); }
};

// DEPTH32_FLOAT and DEPTH32_FLOAT_STENCIL8 share the exact same 32-bit float depth plane layout
// (separate stencil plane on Adreno 740/750), so a Depth32Float view over a Depth32Float_Stencil8
// depth surface (and vice versa) can legally reuse the same cross-pass LRZ buffer slot at `ds.va`.
static inline bool lrz_depth_formats_compatible(uint16_t a, uint16_t b) {
    if (a == b) return true;
    static const bool sDisableAlias = []() {
        const char *env = std::getenv("NATIVE_METAL_DISABLE_LRZ_FMT_ALIAS");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    if (sDisableAlias) return false;
    const bool a_d32 = (a == NM_FMT_DEPTH32_FLOAT || a == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    const bool b_d32 = (b == NM_FMT_DEPTH32_FLOAT || b == NM_FMT_DEPTH32_FLOAT_STENCIL8);
    return a_d32 && b_d32;
}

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
std::atomic<uint64_t> g_pm4_empty_pass_elided{0};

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
    // NATIVE_METAL_DISABLE_HW_VSC=<non-zero> disables HW-VSC. Mesa bins every multi-tile GMEM pass on
    // all generations (tu_cmd_buffer.cc:1449 use_hw_binning), and Adreno 740 has the same 32 VSC pipes
    // as Adreno 750 (freedreno_devices.py num_vsc_pipes); NM_A740_DISABLE=vsc turns it off there.
    static const bool disabled = []() {
        const char *env = std::getenv("NATIVE_METAL_DISABLE_HW_VSC");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    static const bool a740_enabled = nm_pm4_a740_feature_enabled("vsc") != 0;
    return disabled || (chip_id != NM_ADRENO750_CHIP_ID && !a740_enabled);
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
#if defined(TARGET_OS_IOS) && TARGET_OS_IOS
    (void)has_runtime_lrz;
    return true;
#else
    return has_runtime_lrz;
#endif
}

uint32_t vsc_max_draws_limit(uint32_t chip_id) {
    if (chip_id == NM_ADRENO750_CHIP_ID) {
        return 4096u;
    }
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
        if (env && env[0] != '\0') return env[0] != '0';
        // On Adreno 740, promote VSC-eligible non-linear tiled/UBWC passes with >= 12 draws
        // to on-chip GMEM so multi-layer overdraw/blended passes avoid SYSMEM DDR RMW thrashing
        // Linear surfaces and small UI passes keep SYSMEM.
        return true;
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

bool vsc_gmem_tiled_1x_enabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("NATIVE_METAL_VSC_GMEM_TILED_1X");
        if (!env || env[0] == '\0') return true;
        return env[0] != '0';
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

std::atomic<uint32_t> g_prof_armed_any{0u};
std::atomic<uint32_t> g_fb_adapt_active_any{0u};

struct PassProfileState {
    bool armed = false;
    bool ctrs_override = false;
    uint64_t ts_bo_va = 0ULL;
    uint32_t max_slots = 0u;
    uint32_t next_slot = 0u;
    uint32_t batch_start_slot = UINT32_MAX;
    uint32_t batch_end_slot = UINT32_MAX;
    uint32_t cur_barriers = 0u;
    int32_t open_sysmem_idx = -1;
    std::vector<NmPm4PassProfileEntry> entries;
    ~PassProfileState() {
        if (armed) {
            g_prof_armed_any.fetch_sub(1u, std::memory_order_relaxed);
        }
    }
};

thread_local PassProfileState t_prof;

inline bool prof_is_armed() {
    return __builtin_expect(g_prof_armed_any.load(std::memory_order_relaxed) != 0u, 0) && t_prof.armed;
}

struct LinearFbAdaptState {
    uint64_t promote_sigs[16]{};
    uint32_t promote_count = 0u;
    uint64_t cooldown_sigs[16]{};
    uint32_t cooldown_count = 0u;
    uint64_t probe_ts_va = 0ULL;
    uint32_t max_slots = 0u;
    uint32_t next_slot = 0u;
    uint32_t saw_candidate = 0u;
    int32_t open_probe_idx = -1;
    NmPm4LinearFbProbeEntry probes[16]{};
    uint32_t probe_count = 0u;
};

thread_local LinearFbAdaptState t_fb_adapt;

bool fb_adapt_has_sig(const uint64_t *arr, uint32_t count, uint64_t sig) {
    if (sig == 0ULL) return false;
    for (uint32_t i = 0u; i < count; ++i) {
        if (arr[i] == sig) return true;
    }
    return false;
}

// Which colour attachments a render pass binds: bit i set when colors[i] has a pixel format (Metal allows a nil texture at
// an index a pipeline still writes; Apple GPUs drop those writes, and the RB here would write through a zero MRT base).
template <class RenderPass>
static uint8_t pass_color_mask(const RenderPass &rp) {
    uint8_t mask = 0u;
    for (uint32_t i = 0u; i < rp.color_count && i < 8u; ++i) {
        if (rp.colors[i].pixel_format != NM_FMT_NONE) mask |= static_cast<uint8_t>(1u << i);
    }
    return mask;
}

NmEmitStatus emit_fb_probe_ts(IbWriter &writer, uint32_t &slot_out) {
    slot_out = UINT32_MAX;
    if (prof_is_armed() ||
        __builtin_expect(g_fb_adapt_active_any.load(std::memory_order_relaxed) == 0u, 1) ||
        t_fb_adapt.probe_ts_va == 0ULL || t_fb_adapt.next_slot >= t_fb_adapt.max_slots) {
        return NM_EMIT_OK;
    }
    const uint32_t slot = t_fb_adapt.next_slot++;
    const uint64_t dst_va = t_fb_adapt.probe_ts_va + static_cast<uint64_t>(slot) * 8ULL;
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

struct RpTuneState {
    bool armed = false;
    NmPm4RpTuneChoice choices[64]{};
    uint32_t choice_count = 0u;
    uint64_t ts_va = 0ULL;
    uint32_t max_slots = 0u;
    uint32_t next_slot = 0u;
    NmPm4RpTuneEntry entries[16]{};
    uint64_t bases[16]{};   // signatures before the count of equal passes
    uint32_t entry_count = 0u;
    int32_t pending = -1;   // the candidate whose pass is being emitted
    int32_t open = -1;      // the timed pass between its two timestamps
};
thread_local RpTuneState t_rp_tune;

// Identity of a render pass across frames (Mesa tu_autotune rp_key): size, attachments and their load and store, and how many passes of
// this command buffer had the same identity before.
uint64_t rp_tune_sig(const NmRenderPassBeginPayload &rp) {
    uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
        h ^= h >> 29;
    };
    mix((static_cast<uint64_t>(rp.render_width) << 32u) | rp.render_height);
    mix(rp.color_count);
    for (uint32_t k = 0u; k < rp.color_count && k < 8u; ++k) {
        const auto &a = rp.colors[k];
        mix(a.va);
        mix((static_cast<uint64_t>(a.pixel_format) << 32u) | (static_cast<uint64_t>(a.load_action) << 8u) | a.store_action);
    }
    if (rp.has_depth_stencil) {
        const auto &a = rp.depth_stencil;
        mix(a.va);
        mix((static_cast<uint64_t>(a.pixel_format) << 32u) | (static_cast<uint64_t>(a.load_action) << 8u) | a.store_action);
    }
    uint32_t same = 0u;
    for (uint32_t i = 0u; i < t_rp_tune.entry_count; ++i) {
        if (t_rp_tune.bases[i] == h) ++same;
    }
    if (t_rp_tune.entry_count < 16u) t_rp_tune.bases[t_rp_tune.entry_count] = h;
    if (same != 0u) mix(same);
    return h ? h : 1ULL;
}

NmEmitStatus emit_rp_tune_ts(IbWriter &writer, uint32_t &slot_out) {
    slot_out = UINT32_MAX;
    if (t_rp_tune.ts_va == 0ULL || t_rp_tune.next_slot >= t_rp_tune.max_slots) return NM_EMIT_OK;
    const uint32_t slot = t_rp_tune.next_slot++;
    const uint64_t dst_va = t_rp_tune.ts_va + static_cast<uint64_t>(slot) * 8ULL;
    NmEmitStatus st = writer.ensure_budget(6u, 0u, 0u, 0u);
    if (st == NM_EMIT_OK) st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    const auto r2m0 = CP_REG_TO_MEM_0(.reg = REG_A6XX_CP_ALWAYS_ON_COUNTER, .cnt = 2, ._64b = true, );
    const uint32_t pkt[3] = {static_cast<uint32_t>(r2m0.value), static_cast<uint32_t>(dst_va & 0xFFFFFFFFu),
                             static_cast<uint32_t>((dst_va >> 32) & 0xFFFFFFFFu)};
    st = writer.emit_pkt7(CP_REG_TO_MEM, pkt, 3);
    if (st == NM_EMIT_OK) slot_out = slot;
    return st;
}

// The pass of the pending candidate starts in this mode.
NmEmitStatus rp_tune_begin(IbWriter &writer, uint32_t mode) {
    const int32_t i = t_rp_tune.pending;
    t_rp_tune.pending = -1;
    if (i < 0 || prof_is_armed()) return NM_EMIT_OK;
    auto &e = t_rp_tune.entries[i];
    e.mode = mode;
    if (t_rp_tune.next_slot + 2u > t_rp_tune.max_slots) return NM_EMIT_OK;
    const NmEmitStatus st = emit_rp_tune_ts(writer, e.start_slot);
    if (st == NM_EMIT_OK && e.start_slot != UINT32_MAX) t_rp_tune.open = i;
    return st;
}

NmEmitStatus rp_tune_end(IbWriter &writer) {
    const int32_t i = t_rp_tune.open;
    t_rp_tune.open = -1;
    return i < 0 ? NM_EMIT_OK : emit_rp_tune_ts(writer, t_rp_tune.entries[i].end_slot);
}

// NATIVE_METAL_PROFILE_CTRS=1: snapshot A7xx SP/TP/UCHE perf counters next to every pass
// profiling timestamp (same raw countables as Qualcomm's AGI/gpudataproducer derived metrics,
// see Mesa fd7_perfcntr.c), so per-pass instruction/texture/memory work can be compared with the
// Android Vulkan driver. Slot 0 of each block stays untouched (kernel CaihongGpuBlockCycles).
bool prof_ctrs_enabled() {
    static const bool on = []() {
        const char *e = getenv("NATIVE_METAL_PROFILE_CTRS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return on || t_prof.ctrs_override;
}
constexpr uint32_t kProfCtrSpReg = 0x03a6u + 2u;   // RBBM_PERFCTR_SP_1 (A7XX)
constexpr uint32_t kProfCtrTpReg = 0x038eu + 2u;   // RBBM_PERFCTR_TP_1
constexpr uint32_t kProfCtrUcheReg = 0x0376u + 2u; // RBBM_PERFCTR_UCHE_1
constexpr uint32_t kProfSpSel[] = {0u, 1u, 2u, 4u, 7u, 40u, 41u, 39u, 37u, 30u, 101u, 78u, 74u, 9u, 5u};
constexpr uint32_t kProfTpSel[] = {0u, 6u, 7u, 10u};
constexpr uint32_t kProfUcheSel[] = {4u, 8u, 27u, 28u, 52u, 53u};
constexpr uint32_t kProfSpN = sizeof(kProfSpSel) / sizeof(kProfSpSel[0]);
constexpr uint32_t kProfTpN = sizeof(kProfTpSel) / sizeof(kProfTpSel[0]);
constexpr uint32_t kProfUcheN = sizeof(kProfUcheSel) / sizeof(kProfUcheSel[0]);
constexpr uint32_t kProfCtrRbbmReg = 0x031cu;     // RBBM_PERFCTR_RBBM_0 (RBBM_ALWAYS_COUNT, kernel-selected)
constexpr uint32_t kProfCtrDwords = 2u * (kProfSpN + kProfTpN + kProfUcheN) + 2u; // 52
// NATIVE_METAL_PROFILE_CTRS=2: snapshot only at command-buffer begin/end (no per-pass WFIs), so the
// counters describe the unperturbed pipeline overlap of a clean run.
bool prof_ctrs_batch_only() {
    static const bool on = []() {
        const char *e = getenv("NATIVE_METAL_PROFILE_CTRS");
        return e && e[0] == '2';
    }();
    return on;
}
// NATIVE_METAL_PROFILE_CTRS=3: geometry-pipeline stall counter mode (PC/VFD/VPC/TSE/RB + RBBM).
bool prof_ctrs_geom_mode() {
    static const bool on = []() {
        const char *e = getenv("NATIVE_METAL_PROFILE_CTRS");
        return e && e[0] == '3';
    }();
    return on;
}
constexpr uint32_t kProfCtrPcReg = 0x0324u + 2u;   // RBBM_PERFCTR_PC_1
constexpr uint32_t kProfCtrVfdReg = 0x0334u + 2u;  // RBBM_PERFCTR_VFD_1
constexpr uint32_t kProfCtrVpcReg = 0x0350u + 2u;  // RBBM_PERFCTR_VPC_1
constexpr uint32_t kProfCtrTseReg = 0x0366u + 2u;  // RBBM_PERFCTR_TSE_1
constexpr uint32_t kProfCtrRbReg = 0x03d6u + 2u;   // RBBM_PERFCTR_RB_1
constexpr uint32_t kProfPcSel[]  = {0u, 2u, 4u, 10u, 13u, 18u, 21u}; // BUSY, STALL_VFD, STALL_VPC, STARVE_IDX, STARVE_DI, LIVE_PRIM, IA_PRIM
constexpr uint32_t kProfVfdSel[] = {0u, 1u, 2u, 3u, 4u};             // BUSY, STALL_UCHE, STALL_VPC_ALLOC, STALL_SP_INFO, STALL_SP_ATTR
constexpr uint32_t kProfVpcSel[] = {0u, 7u, 11u, 28u, 32u};          // BUSY, STARVE_SP, STALL_POS, STALL_TSE, STALL_CCU
constexpr uint32_t kProfTseSel[] = {0u, 2u, 14u};                    // BUSY, STALL_RAS, VIS_PRIM
constexpr uint32_t kProfRbSel[]  = {0u, 7u, 13u, 17u, 18u};          // BUSY, STARVE_CCU, Z_WRITE, Z_PASS, Z_FAIL
constexpr uint32_t kProfPcN  = sizeof(kProfPcSel)  / sizeof(kProfPcSel[0]);
constexpr uint32_t kProfVfdN = sizeof(kProfVfdSel) / sizeof(kProfVfdSel[0]);
constexpr uint32_t kProfVpcN = sizeof(kProfVpcSel) / sizeof(kProfVpcSel[0]);
constexpr uint32_t kProfTseN = sizeof(kProfTseSel) / sizeof(kProfTseSel[0]);
constexpr uint32_t kProfRbN  = sizeof(kProfRbSel)  / sizeof(kProfRbSel[0]);
static_assert(2u * (kProfPcN + kProfVfdN + kProfVpcN + kProfTseN + kProfRbN) + 2u == NM_PM4_PROF_CTR_DWORDS, "geom counter layout");
static_assert(kProfCtrDwords == NM_PM4_PROF_CTR_DWORDS, "profile counter layout");

NmEmitStatus emit_prof_ctr_select(IbWriter &writer) {
    NmEmitStatus st = writer.ensure_budget(64u, 0u, 0u, 0u);
    if (st != NM_EMIT_OK) return st;
    st = writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
    if (st != NM_EMIT_OK) return st;
    if (prof_ctrs_geom_mode()) {
        st = writer.emit_pkt4(0x9e42u + 1u, kProfPcSel, kProfPcN);   // A7XX_PC_PERFCTR_PC_SEL(1..)
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(0xa610u + 1u, kProfVfdSel, kProfVfdN); // A7XX_VFD_PERFCTR_VFD_SEL(1..)
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(0x960bu + 1u, kProfVpcSel, kProfVpcN); // A7XX_VPC_PERFCTR_VPC_SEL(1..)
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(0x8610u + 1u, kProfTseSel, kProfTseN); // A6XX_GRAS_PERFCTR_TSE_SEL(1..)
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(0x8e10u + 1u, kProfRbSel, kProfRbN);   // A6XX_RB_PERFCTR_RB_SEL(1..)
        if (st != NM_EMIT_OK) return st;
    } else {
        st = writer.emit_pkt4(0xae80u + 1u, kProfSpSel, kProfSpN);       // SP_PERFCTR_SP_SEL(1..)
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(0xb610u + 1u, kProfTpSel, kProfTpN);       // TPL1_PERFCTR_TP_SEL(1..)
        if (st != NM_EMIT_OK) return st;
        st = writer.emit_pkt4(0x0e1cu + 1u, kProfUcheSel, kProfUcheN);   // UCHE_PERFCTR_UCHE_SEL(1..)
        if (st != NM_EMIT_OK) return st;
    }
    return writer.emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0);
}

NmEmitStatus emit_prof_ctr_snapshot(IbWriter &writer, uint32_t slot) {
    const uint64_t base = t_prof.ts_bo_va + NM_PM4_PROF_CTR_OFFSET +
                          static_cast<uint64_t>(slot) * (kProfCtrDwords * 4ULL);
    if (prof_ctrs_geom_mode()) {
        const struct { uint32_t reg, dwords, off; } gblocks[6] = {
            {kProfCtrPcReg,   2u * kProfPcN,  0u},
            {kProfCtrVfdReg,  2u * kProfVfdN, 2u * kProfPcN},
            {kProfCtrVpcReg,  2u * kProfVpcN, 2u * (kProfPcN + kProfVfdN)},
            {kProfCtrTseReg,  2u * kProfTseN, 2u * (kProfPcN + kProfVfdN + kProfVpcN)},
            {kProfCtrRbReg,   2u * kProfRbN,  2u * (kProfPcN + kProfVfdN + kProfVpcN + kProfTseN)},
            {kProfCtrRbbmReg, 2u,             2u * (kProfPcN + kProfVfdN + kProfVpcN + kProfTseN + kProfRbN)},
        };
        for (const auto &b : gblocks) {
            const uint64_t va = base + static_cast<uint64_t>(b.off) * 4ULL;
            const auto r2m = CP_REG_TO_MEM_0(.reg = b.reg, .cnt = b.dwords, ._64b = true);
            const uint32_t pkt[3] = {
                static_cast<uint32_t>(r2m.value),
                static_cast<uint32_t>(va & 0xFFFFFFFFu),
                static_cast<uint32_t>((va >> 32) & 0xFFFFFFFFu),
            };
            NmEmitStatus st = writer.emit_pkt7(CP_REG_TO_MEM, pkt, 3);
            if (st != NM_EMIT_OK) return st;
        }
        return NM_EMIT_OK;
    }
    const struct { uint32_t reg, dwords, off; } blocks[4] = {
        {kProfCtrSpReg, 2u * kProfSpN, 0u},
        {kProfCtrTpReg, 2u * kProfTpN, 2u * kProfSpN},
        {kProfCtrUcheReg, 2u * kProfUcheN, 2u * (kProfSpN + kProfTpN)},
        {kProfCtrRbbmReg, 2u, 2u * (kProfSpN + kProfTpN + kProfUcheN)},
    };
    for (const auto &b : blocks) {
        const uint64_t va = base + static_cast<uint64_t>(b.off) * 4ULL;
        const auto r2m = CP_REG_TO_MEM_0(.reg = b.reg, .cnt = b.dwords, ._64b = true);
        const uint32_t pkt[3] = {
            static_cast<uint32_t>(r2m.value),
            static_cast<uint32_t>(va & 0xFFFFFFFFu),
            static_cast<uint32_t>((va >> 32) & 0xFFFFFFFFu),
        };
        NmEmitStatus st = writer.emit_pkt7(CP_REG_TO_MEM, pkt, 3);
        if (st != NM_EMIT_OK) return st;
    }
    return NM_EMIT_OK;
}

thread_local bool t_prof_batch_site = false;

NmEmitStatus emit_prof_ts(IbWriter &writer, uint32_t &slot_out) {
    slot_out = UINT32_MAX;
    if (!prof_is_armed() || t_prof.ts_bo_va == 0ULL || t_prof.next_slot >= t_prof.max_slots) {
        return NM_EMIT_OK;
    }
    if (prof_ctrs_batch_only() && !t_prof_batch_site) {
        return NM_EMIT_OK;
    }
    const uint32_t slot = t_prof.next_slot++;
    const uint64_t dst_va = t_prof.ts_bo_va + static_cast<uint64_t>(slot) * 8ULL;
    NmEmitStatus st = writer.ensure_budget(prof_ctrs_enabled() ? 32u : 6u, 0u, 0u, 0u);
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
    if (prof_ctrs_enabled()) {
        st = emit_prof_ctr_snapshot(writer, slot);
        if (st != NM_EMIT_OK) return st;
    }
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
            if (att.layout == NM_LAYOUT_UBWC_4 &&
                (att.flags & NM_ATT_FLAG_HAS_UBWC_SLICE) == 0u &&
                (att.flags & NM_ATT_FLAG_HAS_EXPLICIT_UBWC) != 0u) {
                uint64_t pva = 0ULL, fva = 0ULL;
                NmA740Ubwc4Layout u{};
                if (nm_a740_resolve_att_ubwc4(&att, samples, &pva, &fva, &u) == NM_EMIT_OK) {
                    tp.gpu_va = pva;
                    tp.ubwc_flag_va = fva;
                    tp.ubwc_flag_pitch = u.flag_pitch;
                    tp.ubwc_flag_array_pitch = u.flag_layer_size;
                    tp.array_pitch_bytes = u.pixel_layer_size;
                }
            }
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

// Mesa tu_autotune bandwidth model (tu_autotune.cc:1070-1094, tu_pass.cc:944-968) without sample
// history: SYSMEM pays for clears, GMEM pays 1.1x for loads and stores. Passes with fewer than five
// draws stay in SYSMEM (tu_autotune.cc:1880).
bool turnip_bandwidth_prefers_gmem(const NmRenderPassBeginPayload &rp, uint32_t draw_count) {
    if (draw_count < 5u) return false;
    const uint32_t samples = rp.sample_count ? rp.sample_count : 1u;
    uint64_t sysmem_bpp = 0u;
    uint64_t gmem_bpp = 0u;
    const auto account = [&](uint32_t cpp, bool load, bool clear, bool store) {
        const uint64_t att_cpp = static_cast<uint64_t>(cpp) * samples;
        if (load) gmem_bpp += att_cpp;
        if (store) gmem_bpp += att_cpp;
        if (clear) sysmem_bpp += att_cpp;
    };
    for (uint32_t i = 0u; i < rp.color_count && i < 8u; ++i) {
        const auto &att = rp.colors[i];
        if (att.pixel_format == NM_FMT_NONE) continue;
        account(pixel_format_bpp(att.pixel_format), att.load_action == NM_LOAD_ACTION_LOAD,
                att.load_action == NM_LOAD_ACTION_CLEAR, att.store_action == NM_STORE_ACTION_STORE);
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        bool load = ds.load_action == NM_LOAD_ACTION_LOAD;
        bool clear = ds.load_action == NM_LOAD_ACTION_CLEAR;
        bool store = ds.store_action == NM_STORE_ACTION_STORE;
        if ((ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u) {
            const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u;
            const uint32_t ss = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u;
            load = load || sl == NM_LOAD_ACTION_LOAD;
            clear = clear || sl == NM_LOAD_ACTION_CLEAR;
            store = store || ss == NM_STORE_ACTION_STORE;
        }
        // Mesa counts D32_SFLOAT_S8_UINT with the depth plane's cpp (tu_pass.cc attachment_set_ops).
        const uint32_t ds_cpp =
            (ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) ? 4u : pixel_format_bpp(ds.pixel_format);
        account(ds_cpp, load, clear, store);
    }
    return sysmem_bpp * 10u > gmem_bpp * 11u;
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
        (x_off_bytes + row_bytes) <= static_cast<uint64_t>(cp.tex_bytes_per_row)) {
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
        (x_off_bytes + row_bytes) <= static_cast<uint64_t>(cp.tex_bytes_per_row)) {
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
        ((cp.buf_va & 0x3FULL) % static_cast<uint64_t>(bpp)) == 0ULL &&
        (cp.buf_bytes_per_row % bpp) == 0u &&
        cp.buf_bytes_per_row <= 0x1FFFFFu &&
        cp.copy_width <= 0x7FFFu && cp.copy_height <= 0x7FFFu &&
        (cp.tex_layout != NM_LAYOUT_LINEAR || total_bytes >= unaligned_min_bytes || !cp_m2m_possible)) {
        const uint32_t off_tex = static_cast<uint32_t>((cp.buf_va & 0x3FULL) / static_cast<uint64_t>(bpp));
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

// P2: Pack referenced IB2 blocks into the reserved GPU ring window right after IB1 and patch
// all intra-BO IB2 / SDS / FS_TEX IOVAs in-place (zero TLS IB1 copy, zero Rust Vec allocs,
// zero backward packet-header rescanning). Returns false to fall back cleanly if ring window
// cannot hold IB1 + IB2.
static bool pack_direct_ring_ib2_and_patch(NmPm4DirectRingTarget *dr,
                                           uint32_t ib1_words,
                                           uint32_t seg_flags,
                                           const std::vector<uint32_t> &ib2_words,
                                           const std::vector<NmPm4Ib2Patch> &ib2_patches) {
    const uint64_t ib1_bytes64 = static_cast<uint64_t>(ib1_words) * 4ULL;
    if (ib1_bytes64 == 0ULL || ib1_bytes64 > dr->ring_capacity_bytes) {
        return false;
    }
    uint32_t cursor = static_cast<uint32_t>(ib1_bytes64);
    if (ib2_patches.empty()) {
        const uint64_t used64 = (static_cast<uint64_t>(cursor) + 63ULL) & ~63ULL;
        if (used64 > dr->ring_capacity_bytes) {
            return false;
        }
        dr->out_used_bytes = static_cast<uint32_t>(used64);
        dr->out_ib1_bytes = static_cast<uint32_t>(ib1_bytes64);
        dr->out_seg_flags = seg_flags;
        dr->out_direct_used = 1u;
        return true;
    }

    struct DirectPlacedIb2 {
        uint32_t src_off;
        uint32_t word_cnt;
        uint32_t bo_byte_off;
    };
    struct DirectPatch {
        uint32_t dst_byte_off;
        uint32_t target_byte_off;
    };
    struct DirectHashSlot {
        uint64_t key; // (src_off << 32) | word_cnt (word_cnt > 0 so key != 0)
        uint32_t bo_byte_off;
        uint32_t gen;
    };
    static thread_local std::vector<DirectPlacedIb2> tls_placed;
    static thread_local std::vector<DirectPatch> tls_patches;
    static thread_local std::vector<DirectHashSlot> tls_ht;
    static thread_local uint32_t tls_ht_gen = 0u;

    tls_placed.clear();
    tls_patches.clear();
    const size_t n_patches = ib2_patches.size();
    if (tls_patches.capacity() < n_patches) {
        tls_patches.reserve(n_patches);
    }
    const bool use_ht = n_patches > 16u;
    uint32_t ht_mask = 0u;
    if (use_ht) {
        size_t want_ht = 64u;
        while (want_ht < n_patches * 2u) want_ht <<= 1u;
        if (tls_ht.size() < want_ht) {
            tls_ht.assign(want_ht, DirectHashSlot{0ULL, 0u, 0u});
            tls_ht_gen = 1u;
        } else {
            ++tls_ht_gen;
            if (tls_ht_gen == 0u) {
                std::memset(tls_ht.data(), 0, tls_ht.size() * sizeof(DirectHashSlot));
                tls_ht_gen = 1u;
            }
        }
        ht_mask = static_cast<uint32_t>(tls_ht.size() - 1u);
    }

    const uint32_t load_tex_pkt7_hdr = pm4_pkt7_hdr(static_cast<uint8_t>(CP_LOAD_STATE6_FRAG), 3u);
    const uint32_t base_tex_pkt4_hdr = pm4_pkt4_hdr(static_cast<uint16_t>(REG_A6XX_SP_PS_TEXMEMOBJ_BASE), 2u);
    const size_t ib2_total_words = ib2_words.size();
    const uint32_t *ib2_data = ib2_words.data();
    size_t last_parent_idx = 0u;

    for (const NmPm4Ib2Patch &p : ib2_patches) {
        const bool in_ib2 = (p.ib1_word_offset & 0x80000000u) != 0u;
        if (p.ib2_word_count == 0u ||
            static_cast<uint64_t>(p.ib2_word_offset) + p.ib2_word_count > ib2_total_words) {
            return false;
        }
        uint32_t dst_bo_off = 0u;
        bool needs_align64 = true;
        if (in_ib2) {
            const uint32_t dst_w = p.ib1_word_offset & 0x7FFFFFFFu;
            if (dst_w < 2u || static_cast<uint64_t>(dst_w) + 2ULL > ib2_total_words) {
                return false;
            }
            needs_align64 = (ib2_data[dst_w - 2u] == load_tex_pkt7_hdr) ||
                            (ib2_data[dst_w - 1u] == base_tex_pkt4_hdr);
            bool found_parent = false;
            if (last_parent_idx < tls_placed.size()) {
                const auto &pl = tls_placed[last_parent_idx];
                if (dst_w >= pl.src_off && dst_w + 2u <= pl.src_off + pl.word_cnt) {
                    dst_bo_off = pl.bo_byte_off + (dst_w - pl.src_off) * 4u;
                    found_parent = true;
                }
            }
            if (!found_parent) {
                for (size_t pi = 0u; pi < tls_placed.size(); ++pi) {
                    const auto &pl = tls_placed[pi];
                    if (dst_w >= pl.src_off && dst_w + 2u <= pl.src_off + pl.word_cnt) {
                        last_parent_idx = pi;
                        dst_bo_off = pl.bo_byte_off + (dst_w - pl.src_off) * 4u;
                        found_parent = true;
                        break;
                    }
                }
            }
            if (!found_parent) {
                return false;
            }
        } else {
            if (p.ib1_word_offset == 0u || static_cast<uint64_t>(p.ib1_word_offset) + 2ULL > ib1_words) {
                return false;
            }
            dst_bo_off = p.ib1_word_offset * 4u;
        }

        const uint64_t key = (static_cast<uint64_t>(p.ib2_word_offset) << 32u) | p.ib2_word_count;
        uint32_t target_bo_off = UINT32_MAX;
        if (use_ht) {
            uint32_t s = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 32u) & ht_mask;
            while (tls_ht[s].gen == tls_ht_gen) {
                if (tls_ht[s].key == key) {
                    target_bo_off = tls_ht[s].bo_byte_off;
                    break;
                }
                s = (s + 1u) & ht_mask;
            }
            if (target_bo_off == UINT32_MAX) {
                const uint32_t ib2_bytes = p.ib2_word_count * 4u;
                if (needs_align64) {
                    const uint64_t ac = (static_cast<uint64_t>(cursor) + 63ULL) & ~63ULL;
                    if (ac + ib2_bytes > dr->ring_capacity_bytes) return false;
                    target_bo_off = static_cast<uint32_t>(ac);
                    tls_placed.push_back({p.ib2_word_offset, p.ib2_word_count, target_bo_off});
                    cursor = target_bo_off + ib2_bytes;
                } else {
                    if (static_cast<uint64_t>(cursor) + ib2_bytes > dr->ring_capacity_bytes) return false;
                    target_bo_off = cursor;
                    if (!tls_placed.empty() &&
                        tls_placed.back().src_off + tls_placed.back().word_cnt == p.ib2_word_offset &&
                        tls_placed.back().bo_byte_off + tls_placed.back().word_cnt * 4u == cursor) {
                        tls_placed.back().word_cnt += p.ib2_word_count;
                    } else {
                        tls_placed.push_back({p.ib2_word_offset, p.ib2_word_count, target_bo_off});
                    }
                    cursor = target_bo_off + ib2_bytes;
                }
                tls_ht[s] = DirectHashSlot{key, target_bo_off, tls_ht_gen};
            }
        } else {
            for (const auto &pl : tls_placed) {
                if (pl.src_off == p.ib2_word_offset && pl.word_cnt == p.ib2_word_count) {
                    target_bo_off = pl.bo_byte_off;
                    break;
                }
            }
            if (target_bo_off == UINT32_MAX) {
                const uint32_t ib2_bytes = p.ib2_word_count * 4u;
                if (needs_align64) {
                    const uint64_t ac = (static_cast<uint64_t>(cursor) + 63ULL) & ~63ULL;
                    if (ac + ib2_bytes > dr->ring_capacity_bytes) return false;
                    target_bo_off = static_cast<uint32_t>(ac);
                    tls_placed.push_back({p.ib2_word_offset, p.ib2_word_count, target_bo_off});
                    cursor = target_bo_off + ib2_bytes;
                } else {
                    if (static_cast<uint64_t>(cursor) + ib2_bytes > dr->ring_capacity_bytes) return false;
                    target_bo_off = cursor;
                    if (!tls_placed.empty() &&
                        tls_placed.back().src_off + tls_placed.back().word_cnt == p.ib2_word_offset &&
                        tls_placed.back().bo_byte_off + tls_placed.back().word_cnt * 4u == cursor) {
                        tls_placed.back().word_cnt += p.ib2_word_count;
                    } else {
                        tls_placed.push_back({p.ib2_word_offset, p.ib2_word_count, target_bo_off});
                    }
                    cursor = target_bo_off + ib2_bytes;
                }
            }
        }
        tls_patches.push_back({dst_bo_off, target_bo_off});
    }

    const uint64_t used64 = (static_cast<uint64_t>(cursor) + 63ULL) & ~63ULL;
    if (used64 > dr->ring_capacity_bytes) {
        return false;
    }

    uint8_t *ring_ptr = dr->ring_cpu_ptr;
    const uint64_t ring_iova = dr->ring_gpu_iova;
    for (const auto &pl : tls_placed) {
        std::memcpy(ring_ptr + pl.bo_byte_off, ib2_data + pl.src_off, static_cast<size_t>(pl.word_cnt) * 4u);
    }
    for (const auto &pt : tls_patches) {
        const uint64_t va = ring_iova + static_cast<uint64_t>(pt.target_byte_off);
        const uint32_t lo = static_cast<uint32_t>(va & 0xFFFFFFFFu);
        const uint32_t hi = static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFu);
        std::memcpy(ring_ptr + pt.dst_byte_off, &lo, 4u);
        std::memcpy(ring_ptr + pt.dst_byte_off + 4u, &hi, 4u);
    }

    dr->out_used_bytes = static_cast<uint32_t>(used64);
    dr->out_ib1_bytes = static_cast<uint32_t>(ib1_bytes64);
    dr->out_seg_flags = seg_flags;
    dr->out_direct_used = 1u;
    return true;
}

static NmEmitStatus emit_command_batch_core(const NmCommandBatchHeader &hdr,
                                            const NmCommandRecord *commands,
                                            const NmResourceDescriptor *resources,
                                            const NmRelocEntry *relocs,
                                            const NmFenceDependency *fences,
                                            const uint8_t *payload_base,
                                            const IbLimits &limits,
                                            NmPm4DirectRingTarget *direct_ring,
                                            SegmentedBatch &out) {
    NmEmitStatus st = NM_EMIT_OK;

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

    // A detached drawable is often presented in a separate command buffer.
    // Keep the hardware submission and the normal producer/consumer barriers.
    // No draw, blit or dispatch can consume raster state in this batch.
    static const bool force_full_present = []() {
        const char *env = std::getenv("NATIVE_METAL_DISABLE_SHORT_PRESENT");
        return env && env[0] && env[0] != '0';
    }();
    static const bool a740_short_present = nm_pm4_a740_feature_enabled("short-present") != 0;
    const bool present_only = !force_full_present && limits.emit_ib1_preamble &&
        (limits.chip_id == NM_ADRENO750_CHIP_ID || a740_short_present) &&
        hdr.command_count == 1 &&
        commands[0].opcode == NM_CMD_PRESENT_SCANOUT;
    IbWriter writer(limits, std::move(out), present_only);
    if (direct_ring && direct_ring->ring_cpu_ptr &&
        (reinterpret_cast<uintptr_t>(direct_ring->ring_cpu_ptr) & 63u) == 0u &&
        direct_ring->ring_capacity_bytes >= 4096u) {
        writer.attach_direct_ring(
            reinterpret_cast<uint32_t *>(direct_ring->ring_cpu_ptr),
            direct_ring->ring_capacity_bytes >> 2u);
    }
    // A750 Hardware Concurrent Binning (BV + BR) only pays back its startup, on-chip barrier
    // rendezvous, and BV front-end power cost when a single batch contains >=2 large (>=2M px)
    // geometry-heavy (>=64 draws) color render passes whose VSC binning can overlap behind BR.
    const bool skip_cb_scan =
        limits.skip_reloc_tables && ((hdr.flags & NM_BATCH_FLAG_HAS_LARGE_PASS) == 0u);
    if (limits.chip_id == NM_ADRENO750_CHIP_ID && !present_only && !skip_cb_scan && hdr.command_count >= 128u) {
        uint32_t cb_heavy_passes = 0u;
        bool in_cand = false;
        uint32_t cand_draws = 0u;
        for (uint32_t ci = 0u; ci < hdr.command_count && cb_heavy_passes < 2u; ++ci) {
            const auto &c = commands[ci];
            if (c.opcode == NM_CMD_BEGIN_PASS) {
                in_cand = false;
                cand_draws = 0u;
                if (c.payload_bytes >= sizeof(NmRenderPassBeginPayload)) {
                    uint32_t rp_hdr[4]{};
                    std::memcpy(rp_hdr, payload_base + c.payload_offset, sizeof(rp_hdr));
                    // rp_hdr[0] = color_count, rp_hdr[2] = render_width, rp_hdr[3] = render_height
                    if (rp_hdr[0] > 0u &&
                        static_cast<uint64_t>(rp_hdr[2]) * static_cast<uint64_t>(rp_hdr[3]) >= 2000000ULL) {
                        in_cand = true;
                    }
                }
            } else if (in_cand) {
                if (c.opcode == NM_CMD_END_PASS) {
                    if (cand_draws >= 64u) {
                        ++cb_heavy_passes;
                    }
                    in_cand = false;
                } else if (c.opcode == NM_CMD_DRAW_PRIMITIVES ||
                           c.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                           c.opcode == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                           c.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                    ++cand_draws;
                }
            }
        }
        if (cb_heavy_passes >= 2u) {
            writer.set_batch_allow_concurrent_bin(true);
        }
    }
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
    const bool a740_ubwc_uche_ok =
        (limits.chip_id == NM_ADRENO740_CHIP_ID) && !sDisableUbwcUcheCoherent;
    const uint32_t lrz_active_slots =
        std::min<uint32_t>(nm_pm4_lrz_active_slots(limits.chip_id), NM_PM4_LRZ_MAX_SLOTS);
    const uint32_t vsc_min_bo_bytes =
        (limits.chip_id == NM_ADRENO750_CHIP_ID) ? NM_A750_VSC_MIN_BO_BYTES : NM_A740_VSC_MIN_BO_BYTES;
    static const bool sDisableCsIndUcheLookahead = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_CS_IND_UCHE_LOOKAHEAD");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    // Layout is relevant to the UBWC quirk, not to storage-image dirtiness.
    // Release batches may carry only the planner flags. Also accept write
    // relocations from producers that do not supply the newer image bit.
    auto cs_cmd_writes_image = [&](uint32_t idx, bool ubwc_only) -> bool {
        const uint32_t flags = NM_CMD_FLAG_CS_WRITES_UBWC |
                               (ubwc_only ? 0u : uint32_t(NM_CMD_FLAG_CS_WRITES_IMAGE));
        if ((commands[idx].flags & flags) != 0u) {
            return true;
        }
        if (hdr.reloc_count == 0u) {
            return false;
        }
        const auto rspan = relocs_by_cmd[idx];
        for (const auto &rel : rspan) {
            if ((rel.access_flags & 2u) != 0u &&
                rel.resource_index < hdr.resource_count &&
                (resources[rel.resource_index].layout == NM_LAYOUT_UBWC_4 ||
                 (!ubwc_only && resources[rel.resource_index].token.kind != NM_RES_BUFFER))) {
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
                    const uint32_t dst_stg = static_cast<uint32_t>(nc.inline_args[1] & 0xFFFFFFFFu);
                    if ((rh & 64u) != 0u) return false;
                    if (dst_stg != 0u &&
                        (dst_stg & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) != 0u) {
                        return false;
                    }
                    if (!a740_ubwc_uche_ok && (rh & 2u) != 0u) return false;
                    if (limits.chip_id == NM_ADRENO750_CHIP_ID && (rh & 8u) != 0u) return false;
                    continue;
                }
                case NM_CMD_SIGNAL_FENCE:
                case NM_CMD_WAIT_FENCE:
                    if (nc.inline_args[0] == 0ULL) {
                        continue;
                    }
                    return false;
                case NM_CMD_DISPATCH_COMPUTE:
                    return a740_ubwc_uche_ok || !cs_cmd_writes_image(j, true);
                case NM_CMD_DISPATCH_COMPUTE_INDIRECT:
                    // Indirect args buffer writes always emit a `rh & 64u` (INDIRECT_READ)
                    // barrier, which returned false above (and is excluded at the caller).
                    // When no INDIRECT_READ barrier intervenes, CP's indirect args buffer is
                    // already clean in DDR and shader SSBOs remain L2-UCHE coherent.
                    return !sDisableCsIndUcheLookahead &&
                           (a740_ubwc_uche_ok || !cs_cmd_writes_image(j, true));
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
        // Colour attachments the pass actually binds (bit i = colors[i] has a texture); 0xFF = not known, mask nothing.
        uint8_t color_mask = 0xFFu;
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
        uint32_t last_vi_attr_count = 0u;
        uint16_t last_vi_instanced_mask = 0u;
        NmVertexAttributeDesc last_vi_attrs[16]{};
        bool last_bl_valid[8]{};
        uint64_t last_bl_va[8]{};
        uint32_t last_bl_seg = 0u;
        uint8_t gfx_bindless_dirty_mask = 0u;
        uint16_t last_ubo_valid_mask[2]{};
        uint64_t last_ubo_va[2][16]{};
        uint64_t last_ubo_bytes[2][16]{};
        uint16_t sds_ubo_dirty_mask[2]{};
        bool last_pr_valid = false;
        bool last_pr_en = false;
        uint32_t last_pr_idx = 0u;
        bool last_vfd_idx_valid = false;
        uint32_t last_vfd_idx_off = 0u;
        bool last_vfd_inst_valid = false;
        uint32_t last_vfd_inst_off = 0u;
        bool last_vs_dp_valid = false;
        uint32_t last_vs_dp_off = 0u;
        uint32_t last_vs_dp_vtx = 0u;
        uint32_t last_vs_dp_inst = 0u;
        bool bin_vfd_active = false;
        uint32_t bin_vfd_attr_count = 0u;
        uint16_t bin_vfd_dst_regid[16]{};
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
        bool depth_written_in_pass = false;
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
        bool pass_needs_fetch_order = false;
        bool pass_raster_order_feedback = false;
        bool single_prim_flush_active = false;
        bool cur_pipe_reads_fb = false;
        struct ProfDrawStat {
            uint32_t draws = 0u;
            uint32_t pipe_emitted = 0u;
            uint32_t pipe_skipped = 0u;
            uint32_t sds_emitted = 0u;
            uint32_t bin_vs_avail = 0u;
            uint32_t fs_disable_binds = 0u;
            uint32_t unbound_mrt_binds = 0u;
            uint32_t vi_full = 0u;
            uint32_t vi_bufs = 0u;
            uint32_t vi_skipped = 0u;
            uint32_t bl_emitted = 0u;
            uint32_t bl_skipped = 0u;
            uint32_t bl_flush = 0u;
            uint32_t ubo_emitted = 0u;
            uint32_t const_ind = 0u;
            uint32_t const_dir = 0u;
            uint32_t dbias_emitted = 0u;
            uint32_t ds_emitted = 0u;
            uint32_t lrz_emitted = 0u;
            uint32_t vs_dp_emitted = 0u;
            uint32_t vfd_off_emitted = 0u;
            uint32_t pr_emitted = 0u;
            uint32_t vp_emitted = 0u;
            uint32_t pf_emitted = 0u;
            uint64_t total_verts = 0ULL;
            uint64_t total_inst = 0ULL;
            uint32_t words_start = 0u;
        } dstat{};
        struct BodySdsPatch {
            uint32_t body_va_word_idx;
            uint32_t sds_word_off;
            uint32_t sds_word_cnt;
        };
        struct PerDrawSdsCtx {
            // Monotonic CP_SET_DRAW_STATE group layout (executed in ascending group ID order 0..31):
            //   0     : PSO immutable SDS (eff_sds_va: xs_vs_crb + xs_ps_crb + vpc_crb + pipe_pkt4_imm)
            //   1 / 2 : VI full (overrides VFD_CNTL_0) / VI buffers-only
            //   3 / 4 : Graphics bindless 0 (VS) / 1 (FS)
            //   5     : FS prefetch (overrides SP_PS_INITIAL_TEX_LOAD_CNTL)
            //   6     : Depth/Stencil
            // Per-slot UBO mode (v327 default, NM_A750_PER_SLOT_UBO_SDS != 0):
            //   7..12 / 13   : VS UBO slots 0..5 individual / VS UBO 6..15 overflow
            //   14..19 / 20  : FS UBO slots 0..5 individual / FS UBO 6..15 overflow
            //   21..31       : Per-draw graphics constants (11 slots)
            // Legacy monolithic UBO mode (NM_A750_PER_SLOT_UBO_SDS=0):
            //   7 / 8        : VS UBOs (all active 0..15) / FS UBOs (all active 0..15)
            //   9..31        : Per-draw graphics constants (23 slots)
            enum : uint32_t {
                kGidPsoImm = 0u,
                kGidViFull = 1u,
                kGidViBufs = 2u,
                kGidBl0 = 3u,
                kGidBl1 = 4u,
                kGidPrefetch = 5u,
                kGidDepthStencil = 6u,
                kGidVsUboLegacy = 7u,
                kGidFsUboLegacy = 8u,
                kGidVsUboBase = 7u,
                kGidFsUboBase = 14u,
                kUboDirectSlots = 6u,
                kUboGroupsPerStage = 7u,
                kGidConstBaseLegacy = 9u,
                kMaxConstSlotsLegacy = 23u,
                kGidConstBasePerSlot = 21u,
                kMaxConstSlotsPerSlot = 11u,
            };
            static bool per_slot_ubo_enabled() {
                static const bool sEn = []() {
                    const char *e = getenv("NM_A750_PER_SLOT_UBO_SDS");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                return sEn;
            }
            bool per_slot_ubo = per_slot_ubo_enabled();
            uint32_t const_base_gid() const {
                return per_slot_ubo ? kGidConstBasePerSlot : kGidConstBaseLegacy;
            }
            uint32_t max_const_slots() const {
                return per_slot_ubo ? kMaxConstSlotsPerSlot : kMaxConstSlotsLegacy;
            }

            struct PerDrawSdsScratch {
                enum : uint32_t {
                    kDedupCap = 8192u,
                    kDedupMask = kDedupCap - 1u,
                };
                struct DedupEntry {
                    uint64_t hash;
                    uint32_t off;
                    uint32_t cnt;
                    uint32_t gen;
                };
                std::vector<uint32_t> pool;
                std::vector<BodySdsPatch> patches;
                DedupEntry dedup[kDedupCap]{};
                uint32_t dedup_gen = 1u;
                uint32_t dedup_used = 0u;
                IbWriter scratch_gw{[] {
                    IbLimits lim{};
                    lim.max_dwords_per_ib = 512u;
                    lim.max_bo_refs_per_ib = 0u;
                    lim.max_relocs_per_ib = 0u;
                    lim.max_segments = 1u;
                    lim.emit_ib1_preamble = false;
                    lim.skip_reloc_tables = true;
                    return lim;
                }()};
                void reset() {
                    pool.clear();
                    patches.clear();
                    dedup_used = 0u;
                    if (++dedup_gen == 0u) {
                        std::memset(dedup, 0, sizeof(dedup));
                        dedup_gen = 1u;
                    }
                }
            };
            static PerDrawSdsScratch &tls_scratch() {
                static thread_local PerDrawSdsScratch s;
                return s;
            }
            PerDrawSdsScratch &scratch = tls_scratch();
            std::vector<uint32_t> &pool = scratch.pool;
            std::vector<BodySdsPatch> &patches = scratch.patches;
            IbWriter &scratch_gw = scratch.scratch_gw;
            uint32_t pass_id = 0u;
            uint32_t chip_id = 0u;
            bool aborted = false;
            bool vi_group_active = false;
            bool bl1_group_active = false;
            bool pf_group_active = false;
            uint16_t ubo_active_mask = 0u; // per-slot: bits 0..6 VS (7..13), 7..13 FS (14..20); legacy: bit 0 VS, bit 1 FS
            uint32_t active_const_mask = 0u;
            struct ConstSlotKey {
                uint32_t stage;
                uint32_t dst_off;
                uint32_t num_vec4s;
                bool operator==(const ConstSlotKey &o) const {
                    return stage == o.stage && dst_off == o.dst_off && num_vec4s == o.num_vec4s;
                }
            };
            ConstSlotKey const_slots[kMaxConstSlotsLegacy]{};
            uint32_t const_slot_count = 0u;
            void reset_pass(uint32_t pid, uint32_t cid) {
                scratch.reset();
                pass_id = pid;
                chip_id = cid;
                aborted = false;
                vi_group_active = false;
                bl1_group_active = false;
                pf_group_active = false;
                ubo_active_mask = 0u;
                active_const_mask = 0u;
                const_slot_count = 0u;
            }
            void reset_for_seam() {
                vi_group_active = false;
                bl1_group_active = false;
                pf_group_active = false;
                ubo_active_mask = 0u;
                active_const_mask = 0u;
                const_slot_count = 0u;
            }
            NmEmitStatus disable_ubo_and_const_groups(IbWriter &dst_writer) {
                if (per_slot_ubo) {
                    if (ubo_active_mask != 0u) {
                        for (uint32_t b = 0u; b < kUboGroupsPerStage * 2u; ++b) {
                            if ((ubo_active_mask & static_cast<uint16_t>(1u << b)) != 0u) {
                                NmEmitStatus ds = dst_writer.emit_disable_draw_state_group(kGidVsUboBase + b);
                                if (ds != NM_EMIT_OK) return ds;
                            }
                        }
                    }
                } else {
                    if ((ubo_active_mask & 1u) != 0u) {
                        NmEmitStatus ds = dst_writer.emit_disable_draw_state_group(kGidVsUboLegacy);
                        if (ds != NM_EMIT_OK) return ds;
                    }
                    if ((ubo_active_mask & 2u) != 0u) {
                        NmEmitStatus ds = dst_writer.emit_disable_draw_state_group(kGidFsUboLegacy);
                        if (ds != NM_EMIT_OK) return ds;
                    }
                }
                ubo_active_mask = 0u;
                const uint32_t cbase = const_base_gid();
                for (uint32_t j = 0u; j < const_slot_count; ++j) {
                    if ((active_const_mask & (1u << j)) != 0u) {
                        NmEmitStatus ds = dst_writer.emit_disable_draw_state_group(cbase + j);
                        if (ds != NM_EMIT_OK) return ds;
                    }
                }
                active_const_mask = 0u;
                const_slot_count = 0u;
                return NM_EMIT_OK;
            }
            uint32_t intern_pool_slice(const std::vector<uint32_t> &words) {
                uint64_t h = 14695981039346656037ULL;
                for (uint32_t w : words) {
                    h ^= static_cast<uint64_t>(w);
                    h *= 1099511628211ULL;
                }
                const uint32_t gen = scratch.dedup_gen;
                const uint32_t cnt = static_cast<uint32_t>(words.size());
                uint32_t idx = static_cast<uint32_t>(h ^ (h >> 32)) & PerDrawSdsScratch::kDedupMask;
                int32_t empty_slot = -1;
                for (uint32_t probe = 0u; probe < 16u; ++probe) {
                    auto &e = scratch.dedup[idx];
                    if (e.gen != gen) {
                        empty_slot = static_cast<int32_t>(idx);
                        break;
                    }
                    if (e.hash == h && e.cnt == cnt &&
                        std::memcmp(pool.data() + e.off, words.data(), cnt * sizeof(uint32_t)) == 0) {
                        return e.off;
                    }
                    idx = (idx + 1u) & PerDrawSdsScratch::kDedupMask;
                }
                const uint32_t off = static_cast<uint32_t>(pool.size());
                pool.insert(pool.end(), words.begin(), words.end());
                if (empty_slot >= 0 && scratch.dedup_used < 4096u) {
                    auto &e = scratch.dedup[static_cast<uint32_t>(empty_slot)];
                    e.hash = h;
                    e.off = off;
                    e.cnt = cnt;
                    e.gen = gen;
                    ++scratch.dedup_used;
                }
                return off;
            }
            NmEmitStatus begin_scratch_group(uint32_t max_dwords, uint32_t budget_dwords) {
                scratch_gw.reset_scratch(chip_id, max_dwords);
                NmEmitStatus st = scratch_gw.ensure_budget(budget_dwords, 0u, 0u, NM_IB_SEG_CONTAINS_RENDER_PASS);
                if (st == NM_EMIT_OK) st = scratch_gw.begin_pass(pass_id, true);
                return st;
            }
            NmEmitStatus end_and_emit_scratch_group(IbWriter &dst_writer, uint32_t gid,
                                                    bool *out_emitted = nullptr) {
                if (out_emitted) *out_emitted = false;
                NmEmitStatus st = scratch_gw.end_pass(pass_id);
                if (st != NM_EMIT_OK) return st;
                const auto &words = scratch_gw.scratch_words();
                if (words.empty()) return NM_EMIT_OK;
                st = emit_group_words(dst_writer, gid, words);
                if (st == NM_EMIT_OK && out_emitted) *out_emitted = true;
                return st;
            }
            NmEmitStatus emit_group_words(IbWriter &dst_writer, uint32_t gid,
                                          const std::vector<uint32_t> &words) {
                if (words.empty()) return NM_EMIT_OK;
                if (pool.empty()) {
                    pool.reserve(2048u);
                    patches.reserve(256u);
                }
                const uint32_t off = intern_pool_slice(words);
                const uint32_t cnt = static_cast<uint32_t>(words.size());
                uint32_t va_off = 0u;
                NmEmitStatus st = dst_writer.emit_draw_state_group_placeholder(
                    gid, cnt, false, true, false, &va_off);
                if (st == NM_EMIT_OK) patches.push_back({va_off, off, cnt});
                return st;
            }
            NmEmitStatus select_const_group(IbWriter &dst_writer,
                                            uint32_t stage,
                                            uint32_t dst_off,
                                            uint32_t num_vec4s,
                                            int32_t &out_gid) {
                out_gid = -1;
                if (aborted) return NM_EMIT_OK;
                const ConstSlotKey k{stage, dst_off, num_vec4s};
                int32_t exact_i = -1;
                for (uint32_t i = 0u; i < const_slot_count; ++i) {
                    if (const_slots[i] == k) {
                        exact_i = static_cast<int32_t>(i);
                        break;
                    }
                }
                int32_t max_partial_j = -1;
                const uint32_t new_end = dst_off + num_vec4s;
                const uint32_t cbase = const_base_gid();
                const uint32_t cmax = max_const_slots();
                for (uint32_t j = 0u; j < const_slot_count; ++j) {
                    if (static_cast<int32_t>(j) == exact_i) continue;
                    if ((active_const_mask & (1u << j)) == 0u) continue;
                    const auto &s = const_slots[j];
                    if (s.stage != stage) continue;
                    const uint32_t s_end = s.dst_off + s.num_vec4s;
                    if (s.dst_off < new_end && dst_off < s_end) {
                        if (s.dst_off >= dst_off && s_end <= new_end) {
                            NmEmitStatus ds = dst_writer.emit_disable_draw_state_group(cbase + j);
                            if (ds != NM_EMIT_OK) return ds;
                            active_const_mask &= ~(1u << j);
                        } else if (static_cast<int32_t>(j) > max_partial_j) {
                            max_partial_j = static_cast<int32_t>(j);
                        }
                    }
                }
                int32_t chosen = -1;
                if (exact_i >= 0 && exact_i > max_partial_j) {
                    chosen = exact_i;
                } else if (const_slot_count < cmax) {
                    chosen = static_cast<int32_t>(const_slot_count++);
                    const_slots[chosen] = k;
                } else {
                    for (uint32_t i = cmax; i > static_cast<uint32_t>(max_partial_j + 1); --i) {
                        const uint32_t idx = i - 1u;
                        if ((active_const_mask & (1u << idx)) == 0u) {
                            chosen = static_cast<int32_t>(idx);
                            const_slots[chosen] = k;
                            break;
                        }
                    }
                    if (chosen < 0) {
                        for (uint32_t j = 0u; j < const_slot_count; ++j) {
                            if ((active_const_mask & (1u << j)) == 0u) continue;
                            const auto &s = const_slots[j];
                            if (s.stage != stage) continue;
                            const uint32_t s_end = s.dst_off + s.num_vec4s;
                            if (s.dst_off < new_end && dst_off < s_end) {
                                NmEmitStatus ds = dst_writer.emit_disable_draw_state_group(cbase + j);
                                if (ds != NM_EMIT_OK) return ds;
                                active_const_mask &= ~(1u << j);
                            }
                        }
                        return NM_EMIT_OK;
                    }
                }
                active_const_mask |= (1u << static_cast<uint32_t>(chosen));
                out_gid = static_cast<int32_t>(cbase + static_cast<uint32_t>(chosen));
                return NM_EMIT_OK;
            }
        };
        PerDrawSdsCtx *per_draw_sds = nullptr;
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
    auto ds_lrz_key = [](const NmRenderPassAttachmentDesc &ds) -> uint64_t {
        if (ds.layout == NM_LAYOUT_UBWC_4) {
            uint64_t pva = 0ULL, fva = 0ULL;
            NmA740Ubwc4Layout u{};
            if (nm_a740_resolve_att_ubwc4(&ds, ds.sample_count, &pva, &fva, &u) == NM_EMIT_OK &&
                pva != 0ULL) {
                return pva;
            }
        }
        if ((ds.flags & NM_ATT_FLAG_HAS_UBWC_SLICE) != 0u) {
            return ds.va + ((ds.flags >> NM_ATT_FLAG_UBWC_SLICE_SHIFT) & NM_ATT_FLAG_UBWC_SLICE_MASK);
        }
        return ds.va;
    };
    auto invalidate_lrz_va = [&](uint64_t va) {
        if (!limits.lrz_tracker || va == 0ULL) return;
        for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
            if (limits.lrz_tracker->slots[si].valid && limits.lrz_tracker->slots[si].depth_va == va) {
                limits.lrz_tracker->slots[si].valid = 0u;
            }
        }
    };
    auto invalidate_lrz_dst_va = [&](const NmCommandRecord &c, uint64_t dst_va, uint64_t dst_bytes) {
        if (!limits.lrz_tracker || dst_va == 0ULL) return;
        uint64_t lo = dst_va;
        uint64_t hi = dst_bytes ? (dst_va + dst_bytes) : (dst_va + 1ULL);
        for (uint32_t r = 0u; r < c.resource_count; ++r) {
            const auto &rd = resources[c.resource_start + r];
            if (rd.gpu_addr.va == 0ULL || rd.gpu_addr.size_bytes == 0ULL) continue;
            const uint64_t rlo = rd.gpu_addr.va;
            const uint64_t rhi = rlo + rd.gpu_addr.size_bytes;
            if (dst_va >= rlo && dst_va < rhi) {
                if (dst_bytes == 0ULL) {
                    lo = rlo;
                    hi = rhi;
                }
                break;
            }
        }
        for (uint32_t si = 0u; si < NM_PM4_LRZ_MAX_SLOTS; ++si) {
            const uint64_t dva = limits.lrz_tracker->slots[si].depth_va;
            if (limits.lrz_tracker->slots[si].valid && dva >= lo && dva < hi) {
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
                    limits.lrz_tracker->slots[si].valid = 0u;
                }
            }
        }
    };
    uint32_t cb_vsc_slot_idx = 0u;
    int32_t recent_lrz_slots[2] = {-1, -1};
    auto note_lrz_slot = [&](int32_t s) {
        if (s < 0) return;
        if (recent_lrz_slots[0] != s) {
            recent_lrz_slots[1] = recent_lrz_slots[0];
            recent_lrz_slots[0] = s;
        }
    };
    auto is_recent_lrz_slot = [&](int32_t s) -> bool {
        return writer.concurrent_bin_active() &&
               (s == recent_lrz_slots[0] || s == recent_lrz_slots[1]);
    };
    auto ensure_sysmem_ccu_mode = [&]() -> NmEmitStatus {
        if (!gmem_ccu_active) {
            return NM_EMIT_OK;
        }
        NmEmitStatus es = writer.ensure_budget(120, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (es != NM_EMIT_OK) return es;
        es = emit_gmem_pass_epilogue(writer);
        if (es != NM_EMIT_OK) return es;
        gmem_ccu_active = false;
        return NM_EMIT_OK;
    };
    uint32_t active_sysmem_resolve_mask = 0u;
    NmRenderPassAttachmentDesc active_sysmem_src[8]{};
    NmRenderPassAttachmentDesc active_sysmem_dst[8]{};
    bool active_sysmem_depth_resolve = false;
    bool active_sysmem_stencil_resolve = false;
    NmRenderPassAttachmentDesc active_sysmem_depth_src{};
    NmRenderPassAttachmentDesc active_sysmem_depth_dst{};
    NmRenderPassAttachmentDesc active_sysmem_stencil_src{};
    NmRenderPassAttachmentDesc active_sysmem_stencil_dst{};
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

    // An inter-draw fetch barrier cannot order two primitives from one draw.
    // Skip the extra ordering for draws known to generate at most one primitive,
    // including the common single-instance full-screen triangle.
    auto may_overlap = [](const NmCommandRecord &draw) {
        uint32_t prim, count, instances;
        if (draw.opcode == NM_CMD_DRAW_PRIMITIVES) {
            prim = static_cast<uint32_t>(draw.inline_args[0]);
            count = static_cast<uint32_t>(draw.inline_args[1] >> 32);
            instances = static_cast<uint32_t>(draw.inline_args[2]);
        } else if (draw.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) {
            prim = static_cast<uint32_t>(draw.inline_args[1]);
            count = static_cast<uint32_t>(draw.inline_args[2]);
            instances = static_cast<uint32_t>(draw.inline_args[2] >> 32);
        } else {
            return true; // indirect counts are GPU data
        }
        if (!instances || !count) return false;
        if (instances > 1u) return true;
        switch (prim) {
            case NM_PRIM_POINT_LIST: return count > 1u;
            case NM_PRIM_LINE_LIST: return count >= 4u;
            case NM_PRIM_LINE_STRIP: return count > 2u;
            case NM_PRIM_TRIANGLE_LIST: return count >= 6u;
            case NM_PRIM_TRIANGLE_STRIP:
            case NM_PRIM_TRIANGLE_FAN: return count > 3u;
            default: return true;
        }
    };

    // Scan one validated pass once, including the budget needed on a
    // GMEM -> SYSMEM demotion, tile_reset_mask, multitile GMEM safety,
    // scissor clip union, empty-pass elision check, and first FS VAs.
    // Fused passes re-evaluate across the removed seams in one single pass.
    struct PassFacts {
        uint32_t end, first_work, last_work, draws, fb_mask, fb_barriers;
        uint64_t sys_words;
        uint32_t tile_reset_mask;
        uint32_t sc_ux0, sc_uy0, sc_ux1, sc_uy1;
        uint64_t first_fs_va, first_fb_fs_va;
        bool indirect, scissor, general_barrier, fb_before_barrier, has_pipe_bind, fb_overlap;
        bool unsafe_multitile_gmem;
        bool empty_pass_has_other_cmd;
        bool sc_clip_ok;
    };
    auto inspect_pass = [&](uint32_t begin, uint32_t limit, bool fused,
                            uint32_t rt_w, uint32_t rt_h) -> PassFacts {
        PassFacts f{};
        f.end = limit;
        f.last_work = begin;
        f.sc_ux0 = rt_w;
        f.sc_uy0 = rt_h;
        f.sc_clip_ok = true;
        bool pipe_fb = false;
        bool any_vp = false;
        bool vp0_before_first_draw = false;
        bool seen_first_draw = false;
        bool in_first_span = true;
        bool sc_valid = false;
        uint32_t sx0 = 0u, sy0 = 0u, sx1 = 0u, sy1 = 0u;
        constexpr uint32_t kOffLink = static_cast<uint32_t>(
            sizeof(NmRenderPipelinePayload) + sizeof(NmRenderPipelineMrtExtPayload));
        constexpr uint32_t kOffVpLoc =
            kOffLink + static_cast<uint32_t>(offsetof(NmRenderPipelineLinkageExtPayload, viewport_loc));
        for (uint32_t j = begin + 1u; j < limit; ++j) {
            const auto &c = commands[j];
            const uint16_t op = c.opcode;
            if (op == NM_CMD_END_PASS || op == NM_CMD_BEGIN_PASS) {
                if (!fused) { f.end = j; break; }
                pipe_fb = false;
                sc_valid = false;
                in_first_span = false;
                continue;
            }
            if (op != NM_CMD_BIND_RENDER_PIPELINE) {
                if ((c.flags & NM_CMD_FLAG_HAS_UAV_WRITE) != 0u) {
                    f.unsafe_multitile_gmem = true;
                } else if (hdr.reloc_count > 0u && !f.unsafe_multitile_gmem) {
                    for (const auto &rel : relocs_by_cmd[j]) {
                        if ((rel.access_flags & 2u) != 0u) {
                            f.unsafe_multitile_gmem = true;
                            break;
                        }
                    }
                }
            }
            switch (op) {
                case NM_CMD_NOP:
                    if (!fused) f.sys_words += 2u;
                    continue;
                case NM_CMD_BIND_RENDER_PIPELINE: {
                    f.has_pipe_bind = true;
                    uint32_t mask = 0u;
                    if (c.payload_bytes >= sizeof(NmRenderPipelinePayload)) {
                        uint32_t fs_flags = 0u;
                        std::memcpy(&fs_flags,
                                    payload_base + c.payload_offset + offsetof(NmRenderPipelinePayload, fs_flags),
                                    sizeof(fs_flags));
                        mask = (fs_flags >> 8u) & 0xFFu;
                        if (f.first_fs_va == 0ULL || (mask != 0u && f.first_fb_fs_va == 0ULL)) {
                            uint64_t fs_va = 0ULL;
                            std::memcpy(&fs_va,
                                        payload_base + c.payload_offset + offsetof(NmRenderPipelinePayload, fs_va),
                                        sizeof(fs_va));
                            if (fs_va != 0ULL) {
                                if (f.first_fs_va == 0ULL) f.first_fs_va = fs_va;
                                if (mask != 0u && f.first_fb_fs_va == 0ULL) f.first_fb_fs_va = fs_va;
                            }
                        }
                        if (f.sc_clip_ok &&
                            c.payload_bytes >= kOffLink + sizeof(NmRenderPipelineLinkageExtPayload)) {
                            uint32_t vp_loc = 255u;
                            std::memcpy(&vp_loc, payload_base + c.payload_offset + kOffVpLoc, sizeof(vp_loc));
                            if (vp_loc < 255u) f.sc_clip_ok = false;
                        }
                    }
                    if (!fused) {
                        f.sys_words += ((c.inline_args[2] != 0ULL && c.inline_args[3] != 0ULL) ? 78u : 414u) +
                                       (mask != 0u ? 12u : 0u);
                    }
                    f.fb_mask |= mask;
                    pipe_fb = (mask != 0u);
                    continue;
                }
                case NM_CMD_SET_VIEWPORT_SCISSOR: {
                    f.scissor = true;
                    any_vp = true;
                    const uint32_t cnt = (c.payload_bytes >= sizeof(NmViewportScissorPayload))
                        ? (c.payload_bytes / static_cast<uint32_t>(sizeof(NmViewportScissorPayload)))
                        : 1u;
                    if (!fused) f.sys_words += 28u * cnt + 16u;
                    if (c.payload_bytes == sizeof(NmViewportScissorPayload)) {
                        NmViewportScissorPayload vp{};
                        std::memcpy(&vp, payload_base + c.payload_offset, sizeof(vp));
                        if (in_first_span && !seen_first_draw && vp.viewport_index == 0u) {
                            vp0_before_first_draw = true;
                        }
                        if (f.sc_clip_ok) {
                            if (vp.viewport_index != 0u || vp.viewport_count > 1u) {
                                f.sc_clip_ok = false;
                            } else {
                                const uint64_t ex = static_cast<uint64_t>(vp.scissor_x) + vp.scissor_w;
                                const uint64_t ey = static_cast<uint64_t>(vp.scissor_y) + vp.scissor_h;
                                sx0 = std::min(vp.scissor_x, rt_w);
                                sy0 = std::min(vp.scissor_y, rt_h);
                                sx1 = static_cast<uint32_t>(std::min<uint64_t>(ex, rt_w));
                                sy1 = static_cast<uint32_t>(std::min<uint64_t>(ey, rt_h));
                                sc_valid = true;
                            }
                        }
                    } else {
                        f.sc_clip_ok = false;
                        if (in_first_span && !seen_first_draw && !vp0_before_first_draw &&
                            c.payload_bytes >= sizeof(NmViewportScissorPayload)) {
                            for (uint32_t vi = 0u; vi < cnt; ++vi) {
                                uint32_t vp_idx = 0u;
                                std::memcpy(
                                    &vp_idx,
                                    payload_base + c.payload_offset +
                                        vi * sizeof(NmViewportScissorPayload) +
                                        offsetof(NmViewportScissorPayload, viewport_index),
                                    sizeof(vp_idx));
                                if (vp_idx == 0u) {
                                    vp0_before_first_draw = true;
                                    break;
                                }
                            }
                        }
                    }
                    continue;
                }
                case NM_CMD_SET_VERTEX_BUFFERS:
                    if (!fused) f.sys_words += 200u;
                    continue;
                case NM_CMD_SET_DEPTH_STENCIL_STATE:
                    if (!fused) f.sys_words += 24u;
                    f.tile_reset_mask |= NM_DYN_RESET_DEPTH_STENCIL;
                    continue;
                case NM_CMD_SET_DEPTH_BIAS:
                    if (!fused) f.sys_words += 16u;
                    f.tile_reset_mask |= NM_DYN_RESET_DEPTH_BIAS;
                    continue;
                case NM_CMD_SET_BLEND_COLOR:
                    if (!fused) f.sys_words += 8u;
                    f.tile_reset_mask |= NM_DYN_RESET_BLEND_COLOR;
                    continue;
                case NM_CMD_SET_GRAPHICS_CONSTANTS:
                    if (!fused) {
                        f.sys_words += (c.payload_bytes == 0u && c.inline_args[2] != 0ULL)
                            ? 8u
                            : (8u + ((c.payload_bytes + 15u) / 16u) * 4u);
                    }
                    continue;
                case NM_CMD_SET_GRAPHICS_BINDLESS:
                case NM_CMD_SET_SHADER_UBO:
                    if (!fused) f.sys_words += 8u;
                    continue;
                case NM_CMD_SET_FS_PREFETCH:
                    if (!fused) f.sys_words += 16u;
                    f.tile_reset_mask |= NM_DYN_RESET_FS_PREFETCH;
                    continue;
                case NM_CMD_SET_VISIBILITY_RESULT:
                    if (!fused) f.sys_words += 16u;
                    f.empty_pass_has_other_cmd = true;
                    continue;
                case NM_CMD_WAIT_FENCE:
                case NM_CMD_SIGNAL_FENCE:
                    if (!fused) f.sys_words += 32u;
                    f.empty_pass_has_other_cmd = true;
                    if (c.inline_args[0] != 0ULL) f.unsafe_multitile_gmem = true;
                    continue;
                case NM_CMD_BARRIER:
                    if (!fused) f.sys_words += 32u;
                    f.empty_pass_has_other_cmd = true;
                    if (c.inline_args[0] == 1 && !c.inline_args[1]) ++f.fb_barriers;
                    else f.general_barrier = true;
                    break;
                case NM_CMD_DRAW_PRIMITIVES_INDIRECT:
                    if (!fused) f.sys_words += 32u;
                    f.indirect = true;
                    goto draw_common;
                case NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT:
                    if (!fused) f.sys_words += 38u;
                    f.indirect = true;
                    goto draw_common;
                case NM_CMD_DRAW_PRIMITIVES:
                    if (!fused) f.sys_words += 38u;
                    goto draw_common;
                case NM_CMD_DRAW_INDEXED_PRIMITIVES:
                    if (!fused) f.sys_words += 46u;
                draw_common:
                    seen_first_draw = true;
                    f.empty_pass_has_other_cmd = true;
                    if (pipe_fb && !f.fb_barriers) f.fb_before_barrier = true;
                    if (pipe_fb && !f.fb_overlap && may_overlap(c)) f.fb_overlap = true;
                    ++f.draws;
                    if (f.sc_clip_ok) {
                        if (!sc_valid) {
                            f.sc_clip_ok = false;
                        } else if (sx0 < sx1 && sy0 < sy1) {
                            f.sc_ux0 = std::min(f.sc_ux0, sx0);
                            f.sc_uy0 = std::min(f.sc_uy0, sy0);
                            f.sc_ux1 = std::max(f.sc_ux1, sx1);
                            f.sc_uy1 = std::max(f.sc_uy1, sy1);
                        }
                    }
                    break;
                case NM_CMD_WRITE_TIMESTAMP:
                    if (!fused) f.sys_words += 16u;
                    f.empty_pass_has_other_cmd = true;
                    f.unsafe_multitile_gmem = true;
                    f.sc_clip_ok = false;
                    break;
                default:
                    if (!fused) f.sys_words += 16u;
                    f.empty_pass_has_other_cmd = true;
                    f.sc_clip_ok = false;
                    continue;
            }
            if (!f.first_work) f.first_work = j;
            f.last_work = j;
        }
        if (!f.first_work) f.first_work = f.end;
        if (any_vp && !vp0_before_first_draw) f.tile_reset_mask |= NM_DYN_RESET_VIEWPORT;
        if (f.unsafe_multitile_gmem) f.sc_clip_ok = false;
        return f;
    };

    auto log_prof_drawstat = [](const char *tag, uint32_t w, uint32_t h, uint32_t mrt, uint32_t tiles,
                                uint32_t ib_words, const PassInnerState::ProfDrawStat &ds) {
        if (!prof_is_armed() || ds.draws < 200u) return;
        static std::atomic<uint32_t> s_dstat_cnt{0u};
        const uint32_t n = s_dstat_cnt.fetch_add(1u, std::memory_order_relaxed);
        if (n >= 40u && (n % 50u) != 0u) return;
        std::fprintf(stderr,
            "[NM-DRAWSTAT] %-9s %ux%u m%u t%u draws=%u dw=%u(%.1f/d) "
            "pipe=%u(skip=%u,sds=%u,binvs=%u,fsdis=%u) "
            "vi=%u/%u(skip=%u) bl=%u(skip=%u,fl=%u) ubo=%u cind=%u cdir=%u "
            "db=%u ds=%u lrz=%u dp=%u voff=%u pr=%u vp=%u pf=%u vtx=%lluk inst=%llu\n",
            tag, w, h, mrt, tiles, ds.draws, ib_words,
            ds.draws ? (static_cast<double>(ib_words) / static_cast<double>(ds.draws)) : 0.0,
            ds.pipe_emitted, ds.pipe_skipped, ds.sds_emitted, ds.bin_vs_avail, ds.fs_disable_binds,
            ds.vi_full, ds.vi_bufs, ds.vi_skipped,
            ds.bl_emitted, ds.bl_skipped, ds.bl_flush,
            ds.ubo_emitted, ds.const_ind, ds.const_dir,
            ds.dbias_emitted, ds.ds_emitted, ds.lrz_emitted,
            ds.vs_dp_emitted, ds.vfd_off_emitted, ds.pr_emitted,
            ds.vp_emitted, ds.pf_emitted,
            static_cast<unsigned long long>(ds.total_verts / 1000ULL),
            static_cast<unsigned long long>(ds.total_inst));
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
        auto emit_lrz_for_draw = [&](IbWriter &w) -> NmEmitStatus {
            const bool dirty_any = (pstate.lrz.active && pstate.lrz.dirty) || pstate.lrz.zmode_dirty;
            if (!dirty_any) return NM_EMIT_OK;
            if (prof_is_armed()) pstate.dstat.lrz_emitted++;
            return emit_sysmem_lrz_update_for_draw(w, pstate.lrz, pstate.last_ds, pstate.last_ds_valid);
        };
        auto flush_sds_ubos_for_draw = [&](IbWriter &w) -> NmEmitStatus {
            if (!record_only || pstate.per_draw_sds == nullptr || pstate.binning_only) {
                return NM_EMIT_OK;
            }
            auto &ctx = *pstate.per_draw_sds;
            for (uint32_t st_i = 0u; st_i < 2u; ++st_i) {
                const uint16_t dirty = pstate.sds_ubo_dirty_mask[st_i];
                if (dirty == 0u) continue;
                const uint32_t stage = (st_i == 0u) ? 0u : 4u;
                if (ctx.per_slot_ubo) {
                    const uint32_t base_bit = st_i * PassInnerState::PerDrawSdsCtx::kUboGroupsPerStage;
                    for (uint32_t u = 0u; u < PassInnerState::PerDrawSdsCtx::kUboDirectSlots; ++u) {
                        if ((dirty & static_cast<uint16_t>(1u << u)) == 0u) continue;
                        if ((pstate.last_ubo_valid_mask[st_i] & static_cast<uint16_t>(1u << u)) == 0u) continue;
                        NmEmitStatus us = ctx.begin_scratch_group(32u, 16u);
                        if (us == NM_EMIT_OK) {
                            us = emit_shader_ubo_state(ctx.scratch_gw, stage, u,
                                                       pstate.last_ubo_va[st_i][u],
                                                       pstate.last_ubo_bytes[st_i][u]);
                        }
                        const uint32_t gid = PassInnerState::PerDrawSdsCtx::kGidVsUboBase + base_bit + u;
                        bool did_emit = false;
                        if (us == NM_EMIT_OK) us = ctx.end_and_emit_scratch_group(w, gid, &did_emit);
                        if (us != NM_EMIT_OK) return us;
                        if (did_emit) {
                            ctx.ubo_active_mask |= static_cast<uint16_t>(1u << (base_bit + u));
                            if (prof_is_armed()) pstate.dstat.ubo_emitted += 1u;
                        }
                    }
                    if ((dirty & static_cast<uint16_t>(~0x3Fu)) != 0u) {
                        NmEmitStatus us = ctx.begin_scratch_group(128u, 112u);
                        uint32_t emitted_cnt = 0u;
                        for (uint32_t u = PassInnerState::PerDrawSdsCtx::kUboDirectSlots;
                             u < 16u && us == NM_EMIT_OK; ++u) {
                            if ((pstate.last_ubo_valid_mask[st_i] & static_cast<uint16_t>(1u << u)) == 0u) continue;
                            us = emit_shader_ubo_state(ctx.scratch_gw, stage, u,
                                                       pstate.last_ubo_va[st_i][u],
                                                       pstate.last_ubo_bytes[st_i][u]);
                            emitted_cnt++;
                        }
                        const uint32_t gid = PassInnerState::PerDrawSdsCtx::kGidVsUboBase +
                                             base_bit + PassInnerState::PerDrawSdsCtx::kUboDirectSlots;
                        bool did_emit = false;
                        if (us == NM_EMIT_OK) us = ctx.end_and_emit_scratch_group(w, gid, &did_emit);
                        if (us != NM_EMIT_OK) return us;
                        if (did_emit) {
                            ctx.ubo_active_mask |= static_cast<uint16_t>(
                                1u << (base_bit + PassInnerState::PerDrawSdsCtx::kUboDirectSlots));
                            if (prof_is_armed()) pstate.dstat.ubo_emitted += emitted_cnt;
                        }
                    }
                } else {
                    NmEmitStatus us = ctx.begin_scratch_group(128u, 112u);
                    uint32_t emitted_cnt = 0u;
                    for (uint32_t u = 0u; u < 16u && us == NM_EMIT_OK; ++u) {
                        if ((pstate.last_ubo_valid_mask[st_i] & static_cast<uint16_t>(1u << u)) == 0u) continue;
                        us = emit_shader_ubo_state(ctx.scratch_gw, stage, u,
                                                   pstate.last_ubo_va[st_i][u], pstate.last_ubo_bytes[st_i][u]);
                        emitted_cnt++;
                    }
                    const uint32_t gid = (st_i == 0u)
                        ? PassInnerState::PerDrawSdsCtx::kGidVsUboLegacy
                        : PassInnerState::PerDrawSdsCtx::kGidFsUboLegacy;
                    bool did_emit = false;
                    if (us == NM_EMIT_OK) us = ctx.end_and_emit_scratch_group(w, gid, &did_emit);
                    if (us != NM_EMIT_OK) return us;
                    if (did_emit) {
                        ctx.ubo_active_mask |= static_cast<uint16_t>(1u << st_i);
                        if (prof_is_armed()) pstate.dstat.ubo_emitted += emitted_cnt;
                    }
                }
                pstate.sds_ubo_dirty_mask[st_i] = 0u;
            }
            return NM_EMIT_OK;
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
                const uint32_t inline_bin_sds_dwords = static_cast<uint32_t>(bin_sds_dw_raw);
                const uint64_t inline_bin_sds_va = (sds_va != 0ULL && inline_bin_sds_dwords > 0u)
                    ? (sds_va + static_cast<uint64_t>((sds_dwords + 3u) & ~3u) * 4ULL)
                    : 0ULL;
                const uint8_t *cur_pipe_ptr = payload_base + c.payload_offset;
                const uint32_t off_mrt = static_cast<uint32_t>(sizeof(NmRenderPipelinePayload));
                const uint32_t off_link = off_mrt + static_cast<uint32_t>(sizeof(NmRenderPipelineMrtExtPayload));
                const uint32_t off_ext2 = off_link + static_cast<uint32_t>(sizeof(NmRenderPipelineLinkageExtPayload));
                const uint32_t off_bin = off_ext2 + static_cast<uint32_t>(sizeof(NmRenderPipelineExt2Payload));
                NmRenderPipelineBinningExtPayload bin_ext{};
                const NmRenderPipelineBinningExtPayload *bin_ext_ptr = nullptr;
                if (pstate.binning_only &&
                    c.payload_bytes >= off_bin + sizeof(NmRenderPipelineBinningExtPayload)) {
                    std::memcpy(&bin_ext, cur_pipe_ptr + off_bin, sizeof(bin_ext));
                    if (bin_ext.binning_sds_va != 0ULL &&
                        (bin_ext.binning_sds_va & 0xFULL) == 0ULL &&
                        bin_ext.binning_sds_dwords > 0u &&
                        bin_ext.binning_sds_dwords <= 0xFFFFu) {
                        bin_ext_ptr = &bin_ext;
                    }
                }
                const uint64_t eff_sds_va = pstate.binning_only
                    ? (bin_ext_ptr ? bin_ext_ptr->binning_sds_va : inline_bin_sds_va)
                    : sds_va;
                const uint32_t eff_sds_dwords = pstate.binning_only
                    ? (bin_ext_ptr ? bin_ext_ptr->binning_sds_dwords : inline_bin_sds_dwords)
                    : sds_dwords;
                if (pstate.last_pipe_valid &&
                    c.payload_bytes == pstate.last_pipe_len &&
                    pstate.last_sds_va == eff_sds_va &&
                    pstate.last_sds_dwords == eff_sds_dwords &&
                    std::memcmp(cur_pipe_ptr, payload_base + pstate.last_pipe_off,
                                c.payload_bytes) == 0) {
                    if (prof_is_armed()) pstate.dstat.pipe_skipped++;
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                if (prof_is_armed()) {
                    pstate.dstat.pipe_emitted++;
                    if (pstate.color_count == 0u) pstate.dstat.fs_disable_binds++;
                    if (c.payload_bytes >= off_bin + sizeof(NmRenderPipelineBinningExtPayload)) {
                        NmRenderPipelineBinningExtPayload peek_bin{};
                        std::memcpy(&peek_bin, cur_pipe_ptr + off_bin, sizeof(peek_bin));
                        if (peek_bin.binning_sds_va != 0ULL && peek_bin.binning_sds_dwords > 0u) {
                            pstate.dstat.bin_vs_avail++;
                        }
                    }
                }
                NmRenderPipelinePayload rp_pl{};
                std::memcpy(&rp_pl, cur_pipe_ptr, sizeof(rp_pl));
                NmRenderPipelineMrtExtPayload mrt_ext{};
                const NmRenderPipelineMrtExtPayload *mrt_ext_ptr = nullptr;
                NmRenderPipelineLinkageExtPayload link_ext{};
                const NmRenderPipelineLinkageExtPayload *link_ext_ptr = nullptr;
                NmRenderPipelineExt2Payload ext2{};
                const NmRenderPipelineExt2Payload *ext2_ptr = nullptr;
                if (c.payload_bytes >= off_link) {
                    std::memcpy(&mrt_ext, cur_pipe_ptr + off_mrt, sizeof(mrt_ext));
                    mrt_ext_ptr = &mrt_ext;
                }
                if (c.payload_bytes >= off_ext2) {
                    std::memcpy(&link_ext, cur_pipe_ptr + off_link, sizeof(link_ext));
                    link_ext_ptr = &link_ext;
                }
                if (c.payload_bytes >= off_bin) {
                    std::memcpy(&ext2, cur_pipe_ptr + off_ext2, sizeof(ext2));
                    ext2_ptr = &ext2;
                }
                // A pipeline colour output whose attachment the pass leaves nil: drop its writes (format NONE turns the
                // MRT's output mask, component enable and SP output register off), and emit the pipeline inline instead of
                // through its pre-baked SDS, which has the writes on. Binning runs no fragment shader.
                bool mask_unbound = false;
                if (!pstate.binning_only) {
                    if (mrt_ext_ptr != nullptr) {
                        for (uint32_t i = 0u; i < mrt_ext.mrt_count && i < 8u; ++i) {
                            if (mrt_ext.mrts[i].pixel_format != NM_FMT_NONE && (pstate.color_mask & (1u << i)) == 0u) {
                                mrt_ext.mrts[i].pixel_format = NM_FMT_NONE;
                                mask_unbound = true;
                            }
                        }
                    } else if (rp_pl.mrt0_format != NM_FMT_NONE && (pstate.color_mask & 1u) == 0u) {
                        rp_pl.mrt0_format = NM_FMT_NONE;
                        mask_unbound = true;
                    }
                    if (mask_unbound && prof_is_armed()) pstate.dstat.unbound_mrt_binds++;
                }
                const bool reads_fb = ((rp_pl.fs_flags >> 8u) & 0xFFu) != 0u;
                if (!record_only) {
                    const uint32_t fb_load_budget = (reads_fb && pstate.fb_tex_count > 0u) ? 12u : 0u;
                    const uint32_t oq_z_budget = (pstate.oq_slot_idx >= 0) ? 4u : 0u;
                    const uint32_t pipe_budget = ((eff_sds_va != 0ULL && !mask_unbound) ? 96u : 418u) + fb_load_budget + oq_z_budget;
                    rs = dst_writer.ensure_budget(pipe_budget, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                pstate.cur_pipe_reads_fb = reads_fb;
                const bool in_per_draw_sds =
                    record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only;
                if (pstate.binning_only) {
                    // BINNING_PASS (CP_SET_MODE=1): NEVER bind combined VS+FS SDS or enable FS state.
                    // 1. Prefer stripped position-only VS SDS (NmRenderPipelineBinningExtPayload).
                    // 2. Otherwise use pre-baked VS-only binning SDS from inline_args[4] if provided.
                    // 3. Otherwise fall back to full VS-only inline state.
                    if (bin_ext_ptr != nullptr) {
                        if (pstate.last_sds_va != eff_sds_va || pstate.last_sds_dwords != eff_sds_dwords) {
                            rs = dst_writer.emit_draw_state_group(0u, eff_sds_va, eff_sds_dwords);
                            if (rs != NM_EMIT_OK) return rs;
                            if (prof_is_armed()) pstate.dstat.sds_emitted++;
                        }
                        rs = emit_render_pipeline_state_dynamic(dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr,
                                                                ext2_ptr, true);
                        if (rs != NM_EMIT_OK) return rs;
                        pstate.last_sds_va = eff_sds_va;
                        pstate.last_sds_dwords = eff_sds_dwords;
                    } else if (eff_sds_va != 0ULL) {
                        if (pstate.last_sds_va != eff_sds_va || pstate.last_sds_dwords != eff_sds_dwords) {
                            rs = dst_writer.emit_draw_state_group(0u, eff_sds_va, eff_sds_dwords);
                            if (rs != NM_EMIT_OK) return rs;
                            if (prof_is_armed()) pstate.dstat.sds_emitted++;
                        }
                        rs = emit_render_pipeline_state_binning_dynamic(
                            dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                        if (rs != NM_EMIT_OK) return rs;
                        pstate.last_sds_va = eff_sds_va;
                        pstate.last_sds_dwords = eff_sds_dwords;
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
                } else if (eff_sds_va != 0ULL && !mask_unbound) {
                    if (pstate.last_sds_va != eff_sds_va || pstate.last_sds_dwords != eff_sds_dwords) {
                        rs = dst_writer.emit_draw_state_group(0u, eff_sds_va, eff_sds_dwords);
                        if (rs != NM_EMIT_OK) return rs;
                        if (prof_is_armed()) pstate.dstat.sds_emitted++;
                    }
                    rs = emit_render_pipeline_state_dynamic(dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr,
                                                            false);
                    if (rs != NM_EMIT_OK) return rs;
                    pstate.last_sds_va = eff_sds_va;
                    pstate.last_sds_dwords = eff_sds_dwords;
                } else {
                    if (pstate.last_sds_va != 0ULL) {
                        rs = in_per_draw_sds
                            ? dst_writer.emit_disable_draw_state_group(0u)
                            : dst_writer.emit_disable_all_draw_states();
                        if (rs != NM_EMIT_OK) return rs;
                        pstate.last_sds_va = 0ULL;
                        pstate.last_sds_dwords = 0u;
                    }
                    rs = emit_render_pipeline_state(dst_writer, rp_pl, mrt_ext_ptr, link_ext_ptr, ext2_ptr);
                    if (rs != NM_EMIT_OK) return rs;
                }
                // Mesa tu_cmd_buffer.cc:8306: standalone STENCIL8 (implemented as DEPTH6_32 + separate S8)
                // forces A6XX_LATE_Z so early-Z never consults the dummy Z32 depth plane!
                // Also disable Fast-Z FS_DISABLE since hardware skips late stencil when FS_DISABLE=1.
                if (pstate.ds_is_s8_only) {
                    rs = dst_writer.emit_reg32(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_DEPTH_PLANE_CNTL(A7XX, .z_mode = A6XX_LATE_Z));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(RB_RENDER_CNTL(
                        A7XX, .fs_disable = false, .raster_mode = TYPE_TILED, .raster_direction = LR_TB));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(GRAS_SU_RENDER_CNTL(A7XX, .fs_disable = false));
                    if (rs != NM_EMIT_OK) return rs;
                    rs = dst_writer.emit_reg32(SP_RENDER_CNTL(A7XX, .fs_disable = false));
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
                if (prof_is_armed() && !pstate.binning_only) {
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
                // The SP_UPDATE_CNTL(.vs_state=1, .fs_state=1) just written invalidates prior
                // per-PSO constants/UBOs/SB6_FS_TEX; disable all active per-PSO SDS groups
                // (prefetch, VI, VS/FS UBOs, VS/FS constants) so a VSC-culled earlier PSO can NEVER
                // flush stale constants/UBOs that overflow this PSO's constlen or clobber a
                // framebuffer-fetch subpass (e.g. SNL m7 DeferredIlluminationPS)!
                pstate.last_ubo_valid_mask[0] = 0u;
                pstate.last_ubo_valid_mask[1] = 0u;
                pstate.sds_ubo_dirty_mask[0] = 0u;
                pstate.sds_ubo_dirty_mask[1] = 0u;
                if (in_per_draw_sds) {
                    auto &ctx = *pstate.per_draw_sds;
                    if (ctx.pf_group_active) {
                        rs = dst_writer.emit_disable_draw_state_group(PassInnerState::PerDrawSdsCtx::kGidPrefetch);
                        if (rs != NM_EMIT_OK) return rs;
                        ctx.pf_group_active = false;
                    }
                    if (ctx.vi_group_active) {
                        rs = dst_writer.emit_disable_draw_state_group(PassInnerState::PerDrawSdsCtx::kGidViFull);
                        if (rs != NM_EMIT_OK) return rs;
                        rs = dst_writer.emit_disable_draw_state_group(PassInnerState::PerDrawSdsCtx::kGidViBufs);
                        if (rs != NM_EMIT_OK) return rs;
                        ctx.vi_group_active = false;
                    }
                    rs = ctx.disable_ubo_and_const_groups(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                    if (reads_fb && ctx.bl1_group_active) {
                        rs = dst_writer.emit_disable_draw_state_group(PassInnerState::PerDrawSdsCtx::kGidBl1);
                        if (rs != NM_EMIT_OK) return rs;
                        ctx.bl1_group_active = false;
                        if (pstate.last_bl_valid[1]) {
                            rs = emit_graphics_bindless(dst_writer, 1u, pstate.last_bl_va[1], true);
                            if (rs != NM_EMIT_OK) return rs;
                        }
                    }
                }
                if (reads_fb && !pstate.binning_only) {
                    if (pstate.fb_load_offsets != nullptr) {
                        dst_writer.break_sds_coalesce();
                        pstate.fb_load_offsets->push_back(dst_writer.word_count());
                    } else if (pstate.fb_tex_count > 0u) {
                        rs = dst_writer.emit_fs_tex_indirect_load(pstate.fb_tex_desc_off, pstate.fb_tex_count);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                }
                if (!record_only && !pstate.binning_only) {
                    // A barrier between draws cannot order fragments from one draw.
                    // Apply the pass overlap guard only while a fetch pipeline is bound.
                    const bool want_flush =
                        pstate.pass_raster_order_feedback || (reads_fb && pstate.pass_needs_fetch_order);
                    if (want_flush != pstate.single_prim_flush_active) {
                        const auto fb_prim_mode =
                            dst_writer.is_a750() ? FLUSH_PER_OVERLAP_AND_OVERWRITE : FLUSH_PER_OVERLAP;
                        const auto gras_sc = GRAS_SC_CNTL(
                            A7XX,
                            .single_prim_mode = want_flush ? fb_prim_mode : NO_FLUSH,
                            .raster_mode = TYPE_TILED,
                            .raster_direction = LR_TB,
                            .sequenced_thread_distribution = DIST_SCREEN_COORD,
                            .ccusinglecachelinesize = 2,
                        );
                        rs = dst_writer.emit_reg32(gras_sc);
                        if (rs != NM_EMIT_OK) return rs;
                        dst_writer.set_sysmem_fast_gras_sc(static_cast<uint32_t>(gras_sc.value));
                        pstate.single_prim_flush_active = want_flush;
                    }
                }
                pstate.pipe_bound = true;
                pstate.cull_mode = rp_pl.cull_mode;
                pstate.front_cw = (rp_pl.front_facing_cw != 0u);
                pstate.vs_dp_offset = bin_ext_ptr
                    ? bin_ext_ptr->binning_vs_dp_offset
                    : (ext2_ptr ? ext2_ptr->vs_driver_param_offset_vec4 : 0u);
                pstate.vs_dp_dwords = bin_ext_ptr
                    ? bin_ext_ptr->binning_vs_dp_dwords
                    : (ext2_ptr ? ext2_ptr->vs_driver_param_dwords : 0u);
                if (bin_ext_ptr && bin_ext_ptr->binning_vfd_attr_count > 0u) {
                    pstate.bin_vfd_active = true;
                    pstate.bin_vfd_attr_count = std::min<uint32_t>(bin_ext_ptr->binning_vfd_attr_count, 16u);
                    std::memcpy(pstate.bin_vfd_dst_regid, bin_ext_ptr->binning_vfd_dst_regid,
                                sizeof(pstate.bin_vfd_dst_regid));
                } else {
                    pstate.bin_vfd_active = false;
                    pstate.bin_vfd_attr_count = 0u;
                }
                pstate.last_pipe_valid = true;
                pstate.last_pipe_off = c.payload_offset;
                pstate.last_pipe_len = c.payload_bytes;
                // emit_render_pipeline_state[_dynamic] overwrites GRAS_SU_CNTL, VFD_CNTL_0, and SP_PS_INITIAL_TEX_LOAD_CNTL,
                // and SP_UPDATE_CNTL(.vs_state = 1) invalidates VS constants (driver params).
                pstate.last_dbias_valid = false;
                pstate.last_pf_valid = false;
                pstate.last_vi_valid = false;
                pstate.last_vs_dp_valid = false;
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
                        // Framebuffer fetch reads earlier draws like blending does (Mesa cc3586074d5c,
                        // tu_lrz.cc:1528-1537).
                        bool blend_or_partial = reads_fb;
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
                const uint8_t *cur_vp_ptr = payload_base + c.payload_offset;
                if (pstate.last_vp_valid &&
                    c.payload_bytes == pstate.last_vp_len &&
                    std::memcmp(cur_vp_ptr, payload_base + pstate.last_vp_off,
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
                    if (prof_is_armed()) pstate.dstat.vp_emitted++;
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
                const uint8_t *cur_vi_ptr = payload_base + c.payload_offset;
                if (pstate.last_vi_valid &&
                    c.payload_bytes == pstate.last_vi_len &&
                    std::memcmp(cur_vi_ptr, payload_base + pstate.last_vi_off,
                                c.payload_bytes) == 0) {
                    if (prof_is_armed()) pstate.dstat.vi_skipped++;
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                NmVertexInputPayload vi{};
                std::memcpy(&vi, cur_vi_ptr, sizeof(vi));
                if (pstate.binning_only && pstate.bin_vfd_active) {
                    const uint32_t n_ov = std::min<uint32_t>(vi.attr_count, pstate.bin_vfd_attr_count);
                    for (uint32_t i = 0; i < n_ov; ++i) {
                        vi.attrs[i].dst_regid = pstate.bin_vfd_dst_regid[i];
                    }
                }
                bool attrs_same = false;
                uint16_t cur_instanced_mask = 0u;
                if (vi.binding_count <= 16u && vi.attr_count <= 16u) {
                    bool attr_bi_ok = true;
                    for (uint32_t i = 0; i < vi.attr_count; ++i) {
                        const uint32_t bi = vi.attrs[i].buffer_index;
                        if (bi >= vi.binding_count) {
                            attr_bi_ok = false;
                            break;
                        }
                        if (vi.bindings[bi].step_function != 0u) {
                            cur_instanced_mask |= static_cast<uint16_t>(1u << i);
                        }
                    }
                    if (attr_bi_ok &&
                        pstate.last_vi_valid &&
                        vi.attr_count == pstate.last_vi_attr_count &&
                        cur_instanced_mask == pstate.last_vi_instanced_mask &&
                        (vi.attr_count == 0u ||
                         std::memcmp(vi.attrs, pstate.last_vi_attrs,
                                     vi.attr_count * sizeof(NmVertexAttributeDesc)) == 0)) {
                        attrs_same = true;
                    }
                }
                if (!record_only) {
                    const uint32_t budget = attrs_same ? (vi.binding_count * 4u + 4u) : 200u;
                    rs = dst_writer.ensure_budget(budget, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only) {
                    auto &ctx = *pstate.per_draw_sds;
                    rs = ctx.begin_scratch_group(512u, 256u);
                    if (rs == NM_EMIT_OK) {
                        rs = attrs_same ? emit_vertex_input_buffers_only(ctx.scratch_gw, vi)
                                        : emit_vertex_input_state(ctx.scratch_gw, vi);
                    }
                    const uint32_t gid = attrs_same
                        ? PassInnerState::PerDrawSdsCtx::kGidViBufs
                        : PassInnerState::PerDrawSdsCtx::kGidViFull;
                    bool did_emit = false;
                    if (rs == NM_EMIT_OK) rs = ctx.end_and_emit_scratch_group(dst_writer, gid, &did_emit);
                    if (rs == NM_EMIT_OK && did_emit) {
                        ctx.vi_group_active = true;
                        if (!attrs_same) {
                            rs = dst_writer.emit_disable_draw_state_group(
                                PassInnerState::PerDrawSdsCtx::kGidViBufs);
                        }
                    }
                } else {
                    rs = attrs_same ? emit_vertex_input_buffers_only(dst_writer, vi)
                                    : emit_vertex_input_state(dst_writer, vi);
                }
                if (rs == NM_EMIT_OK) {
                    if (prof_is_armed()) {
                        if (attrs_same) pstate.dstat.vi_bufs++;
                        else pstate.dstat.vi_full++;
                    }
                    pstate.last_vi_valid = true;
                    pstate.last_vi_off = c.payload_offset;
                    pstate.last_vi_len = c.payload_bytes;
                    if (!attrs_same) {
                        pstate.last_vi_attr_count = vi.attr_count;
                        pstate.last_vi_instanced_mask = cur_instanced_mask;
                        if (vi.attr_count > 0u) {
                            std::memcpy(pstate.last_vi_attrs, vi.attrs,
                                        vi.attr_count * sizeof(NmVertexAttributeDesc));
                        }
                    }
                }
                return rs;
            }
            case NM_CMD_SET_DEPTH_STENCIL_STATE: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmDepthStencilPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmDepthStencilPayload ds{};
                std::memcpy(&ds, payload_base + c.payload_offset, sizeof(ds));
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
                if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only) {
                    auto &ctx = *pstate.per_draw_sds;
                    rs = ctx.begin_scratch_group(128u, 64u);
                    if (rs == NM_EMIT_OK) rs = emit_depth_stencil_state(ctx.scratch_gw, ds);
                    if (rs == NM_EMIT_OK) {
                        rs = ctx.end_and_emit_scratch_group(
                            dst_writer, PassInnerState::PerDrawSdsCtx::kGidDepthStencil);
                    }
                } else {
                    rs = emit_depth_stencil_state(dst_writer, ds);
                }
                if (rs == NM_EMIT_OK) {
                    if (prof_is_armed()) pstate.dstat.ds_emitted++;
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
                    if (prof_is_armed()) pstate.dstat.dbias_emitted++;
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
                    if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only &&
                        (stage == 0u || stage == 4u) && pstate.gfx_bindless_dirty_mask == 0u) {
                        auto &ctx = *pstate.per_draw_sds;
                        int32_t gid = -1;
                        rs = ctx.select_const_group(dst_writer, stage, dst_off, num_vec4s, gid);
                        if (rs != NM_EMIT_OK) return rs;
                        if (gid >= 0) {
                            rs = ctx.begin_scratch_group(64u, 16u);
                            if (rs == NM_EMIT_OK) {
                                rs = emit_graphics_constants_indirect(ctx.scratch_gw, stage, dst_off, src_va, num_vec4s);
                            }
                            if (rs == NM_EMIT_OK) {
                                rs = ctx.end_and_emit_scratch_group(dst_writer, static_cast<uint32_t>(gid));
                            }
                            if (rs == NM_EMIT_OK && prof_is_armed()) pstate.dstat.const_ind++;
                            return rs;
                        }
                    }
                    if (stage != 5u && pstate.gfx_bindless_dirty_mask != 0u) {
                        rs = emit_graphics_bindless_update(dst_writer, pstate.gfx_bindless_dirty_mask);
                        if (rs != NM_EMIT_OK) return rs;
                        if (prof_is_armed()) pstate.dstat.bl_flush++;
                        pstate.gfx_bindless_dirty_mask = 0u;
                    }
                    if (prof_is_armed()) pstate.dstat.const_ind++;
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
                if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only &&
                    (stage == 0u || stage == 4u) && pstate.gfx_bindless_dirty_mask == 0u && vec4s > 0u && vec4s <= 64u) {
                    auto &ctx = *pstate.per_draw_sds;
                    int32_t gid = -1;
                    rs = ctx.select_const_group(dst_writer, stage, dst_off, vec4s, gid);
                    if (rs != NM_EMIT_OK) return rs;
                    if (gid >= 0) {
                        rs = ctx.begin_scratch_group(320u, 16u + vec4s * 4u);
                        if (rs == NM_EMIT_OK) {
                            rs = emit_graphics_constants(ctx.scratch_gw, stage, dst_off,
                                                         payload_base + c.payload_offset,
                                                         c.payload_bytes);
                        }
                        if (rs == NM_EMIT_OK) {
                            rs = ctx.end_and_emit_scratch_group(dst_writer, static_cast<uint32_t>(gid));
                        }
                        if (rs == NM_EMIT_OK && prof_is_armed()) pstate.dstat.const_dir++;
                        return rs;
                    }
                }
                if (stage != 5u && pstate.gfx_bindless_dirty_mask != 0u) {
                    rs = emit_graphics_bindless_update(dst_writer, pstate.gfx_bindless_dirty_mask);
                    if (rs != NM_EMIT_OK) return rs;
                    if (prof_is_armed()) pstate.dstat.bl_flush++;
                    pstate.gfx_bindless_dirty_mask = 0u;
                }
                if (prof_is_armed()) pstate.dstat.const_dir++;
                return emit_graphics_constants(dst_writer, stage, dst_off,
                                               payload_base + c.payload_offset,
                                               c.payload_bytes);
            }
            case NM_CMD_SET_GRAPHICS_BINDLESS: {
                if (!dst_writer.in_pass()) return NM_EMIT_ERR_INVALID_ARGUMENT;
                const uint32_t slot = static_cast<uint32_t>(c.inline_args[0]);
                const uint64_t bl_va = c.inline_args[1];
                if (pstate.binning_only && slot == 1u) return NM_EMIT_OK;
                if (!record_only && pstate.last_bl_seg != dst_writer.segment_count()) {
                    for (uint32_t s = 0; s < 8u; ++s) {
                        pstate.last_bl_valid[s] = false;
                    }
                    pstate.gfx_bindless_dirty_mask = 0u;
                    pstate.last_bl_seg = dst_writer.segment_count();
                }
                if (slot < 8u && pstate.last_bl_valid[slot] && pstate.last_bl_va[slot] == bl_va) {
                    if (prof_is_armed()) pstate.dstat.bl_skipped++;
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                if (prof_is_armed()) pstate.dstat.bl_emitted++;
                if (!record_only) {
                    rs = dst_writer.ensure_budget(8, n_new_bo, n_rel, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                    if (pstate.last_bl_seg != dst_writer.segment_count()) {
                        for (uint32_t s = 0; s < 8u; ++s) {
                            pstate.last_bl_valid[s] = false;
                        }
                        pstate.gfx_bindless_dirty_mask = 0u;
                        pstate.last_bl_seg = dst_writer.segment_count();
                    }
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only) {
                    auto &ctx = *pstate.per_draw_sds;
                    if (slot == 0u || (slot == 1u && !pstate.cur_pipe_reads_fb)) {
                        rs = ctx.begin_scratch_group(64u, 16u);
                        if (rs == NM_EMIT_OK) rs = emit_graphics_bindless(ctx.scratch_gw, slot, bl_va, true);
                        bool did_emit = false;
                        if (rs == NM_EMIT_OK) {
                            rs = ctx.end_and_emit_scratch_group(
                                dst_writer, PassInnerState::PerDrawSdsCtx::kGidBl0 + slot, &did_emit);
                        }
                        if (rs == NM_EMIT_OK && did_emit) {
                            if (slot == 1u) ctx.bl1_group_active = true;
                            pstate.last_bl_valid[slot] = true;
                            pstate.last_bl_va[slot] = bl_va;
                            writer.set_graphics_bindless(slot, bl_va, find_token_for_va(idx, bl_va));
                        }
                        return rs;
                    }
                    // FB-fetch slot 1 OR pass-constant Tier-2 bindless heap slots (>= 2): emit
                    // inline with immediate SP_UPDATE_CNTL so gfx_bindless_dirty_mask stays 0 and
                    // subsequent UBO/constant SDS groups are never forced inline or aborted.
                    if (slot == 1u && ctx.bl1_group_active) {
                        rs = dst_writer.emit_disable_draw_state_group(PassInnerState::PerDrawSdsCtx::kGidBl1);
                        if (rs != NM_EMIT_OK) return rs;
                        ctx.bl1_group_active = false;
                    }
                    rs = emit_graphics_bindless(dst_writer, slot, bl_va, true);
                    if (rs == NM_EMIT_OK && slot < 8u) {
                        pstate.last_bl_valid[slot] = true;
                        pstate.last_bl_va[slot] = bl_va;
                        writer.set_graphics_bindless(slot, bl_va, find_token_for_va(idx, bl_va));
                    }
                    return rs;
                }
                // Defer SP_UPDATE_CNTL until the next draw so VS+FS bindless slot updates coalesce into 1 write.
                rs = emit_graphics_bindless(dst_writer, slot, bl_va, false);
                if (rs == NM_EMIT_OK && slot < 8u) {
                    pstate.last_bl_valid[slot] = true;
                    pstate.last_bl_va[slot] = bl_va;
                    pstate.gfx_bindless_dirty_mask |= static_cast<uint8_t>(1u << slot);
                    if (!pstate.binning_only) {
                        writer.set_graphics_bindless(slot, bl_va, find_token_for_va(idx, bl_va));
                    }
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
                const bool track_gfx_ubo = (stage == 0u || stage == 4u) && ubo_idx < 16u;
                const uint32_t st_i = (stage == 0u) ? 0u : 1u;
                if (track_gfx_ubo &&
                    (pstate.last_ubo_valid_mask[st_i] & static_cast<uint16_t>(1u << ubo_idx)) != 0u &&
                    pstate.last_ubo_va[st_i][ubo_idx] == ubo_va &&
                    pstate.last_ubo_bytes[st_i][ubo_idx] == ubo_bytes) {
                    if (!record_only) {
                        rs = attach_refs_for(idx);
                        if (rs != NM_EMIT_OK) return rs;
                    }
                    return NM_EMIT_OK;
                }
                if (!record_only) {
                    const uint32_t seg_flag = (stage == 5u)
                        ? NM_IB_SEG_CONTAINS_COMPUTE
                        : NM_IB_SEG_CONTAINS_RENDER_PASS;
                    rs = dst_writer.ensure_budget(10, n_new_bo, n_rel, seg_flag);
                    if (rs != NM_EMIT_OK) return rs;
                    rs = attach_refs_for(idx);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (track_gfx_ubo) {
                    pstate.last_ubo_valid_mask[st_i] |= static_cast<uint16_t>(1u << ubo_idx);
                    pstate.last_ubo_va[st_i][ubo_idx] = ubo_va;
                    pstate.last_ubo_bytes[st_i][ubo_idx] = ubo_bytes;
                }
                if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only && track_gfx_ubo) {
                    pstate.sds_ubo_dirty_mask[st_i] |= static_cast<uint16_t>(1u << ubo_idx);
                    return NM_EMIT_OK;
                }
                if (prof_is_armed()) pstate.dstat.ubo_emitted++;
                return emit_shader_ubo_state(dst_writer, stage, ubo_idx, ubo_va, ubo_bytes);
            }
            case NM_CMD_SET_FS_PREFETCH: {
                if (!dst_writer.in_pass() || c.payload_bytes < sizeof(NmFsPrefetchPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (pstate.binning_only) return NM_EMIT_OK;
                const uint8_t *cur_pf_ptr = payload_base + c.payload_offset;
                if (pstate.last_pf_valid &&
                    c.payload_bytes == pstate.last_pf_len &&
                    std::memcmp(cur_pf_ptr, payload_base + pstate.last_pf_off,
                                c.payload_bytes) == 0) {
                    return NM_EMIT_OK;
                }
                NmFsPrefetchPayload pf{};
                std::memcpy(&pf, cur_pf_ptr, sizeof(pf));
                if (!record_only) {
                    rs = dst_writer.ensure_budget(16, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                    if (rs != NM_EMIT_OK) return rs;
                }
                if (record_only && pstate.per_draw_sds != nullptr && !pstate.binning_only) {
                    auto &ctx = *pstate.per_draw_sds;
                    rs = ctx.begin_scratch_group(64u, 24u);
                    if (rs == NM_EMIT_OK) rs = emit_fs_prefetch_state(ctx.scratch_gw, pf);
                    bool did_emit = false;
                    if (rs == NM_EMIT_OK) {
                        rs = ctx.end_and_emit_scratch_group(
                            dst_writer, PassInnerState::PerDrawSdsCtx::kGidPrefetch, &did_emit);
                    }
                    if (rs == NM_EMIT_OK && did_emit) ctx.pf_group_active = true;
                } else {
                    rs = emit_fs_prefetch_state(dst_writer, pf);
                }
                if (rs == NM_EMIT_OK) {
                    if (prof_is_armed()) {
                        pstate.dstat.pf_emitted++;
                        if (pf.count > 0u) {
                            pstate.prof_fs_stats |= (1u << 16u);
                        }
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
                if (pstate.gfx_bindless_dirty_mask != 0u) {
                    rs = emit_graphics_bindless_update(dst_writer, pstate.gfx_bindless_dirty_mask);
                    if (rs != NM_EMIT_OK) return rs;
                    if (prof_is_armed()) pstate.dstat.bl_flush++;
                    pstate.gfx_bindless_dirty_mask = 0u;
                }
                rs = flush_sds_ubos_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.depth_written_in_pass = true;
                }
                rs = emit_lrz_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const bool emit_pr = !pstate.last_pr_valid || pstate.last_pr_en;
                pstate.last_pr_valid = true;
                pstate.last_pr_en = false;
                const bool emit_vfd_idx = !pstate.last_vfd_idx_valid || pstate.last_vfd_idx_off != vstart;
                const bool emit_vfd_inst = !pstate.last_vfd_inst_valid || pstate.last_vfd_inst_off != binst;
                const bool emit_vs_dp = (pstate.vs_dp_dwords > 0u) &&
                    (!pstate.last_vs_dp_valid || pstate.last_vs_dp_off != pstate.vs_dp_offset ||
                     pstate.last_vs_dp_vtx != vstart || pstate.last_vs_dp_inst != binst);
                pstate.last_vfd_idx_valid = true;
                pstate.last_vfd_idx_off = vstart;
                pstate.last_vfd_inst_valid = true;
                pstate.last_vfd_inst_off = binst;
                if (pstate.vs_dp_dwords > 0u) {
                    pstate.last_vs_dp_valid = true;
                    pstate.last_vs_dp_off = pstate.vs_dp_offset;
                    pstate.last_vs_dp_vtx = vstart;
                    pstate.last_vs_dp_inst = binst;
                }
                if (prof_is_armed()) {
                    pstate.dstat.draws++;
                    if (emit_pr) pstate.dstat.pr_emitted++;
                    if (emit_vfd_idx || emit_vfd_inst) pstate.dstat.vfd_off_emitted++;
                    if (emit_vs_dp) pstate.dstat.vs_dp_emitted++;
                    pstate.dstat.total_verts += static_cast<uint64_t>(vcount) * static_cast<uint64_t>(icount ? icount : 1u);
                    pstate.dstat.total_inst += static_cast<uint64_t>(icount ? icount : 1u);
                }
                return emit_draw_primitives(dst_writer, prim_type, vstart, vcount, icount, binst,
                                            pstate.vs_dp_offset, pstate.vs_dp_dwords, emit_pr,
                                            emit_vfd_idx, emit_vfd_inst, emit_vs_dp);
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
                    std::memcpy(pr_words, payload_base + c.payload_offset, 8u);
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
                if (pstate.gfx_bindless_dirty_mask != 0u) {
                    rs = emit_graphics_bindless_update(dst_writer, pstate.gfx_bindless_dirty_mask);
                    if (rs != NM_EMIT_OK) return rs;
                    if (prof_is_armed()) pstate.dstat.bl_flush++;
                    pstate.gfx_bindless_dirty_mask = 0u;
                }
                rs = flush_sds_ubos_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.depth_written_in_pass = true;
                }
                rs = emit_lrz_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                // Apple GPUs restart strips only: in a list the index is an ordinary vertex.
                if (!pr_has_custom && (prim_type <= NM_PRIM_LINE_LIST || prim_type == NM_PRIM_TRIANGLE_LIST)) {
                    pr_enable = false;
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
                const uint32_t voff_u = static_cast<uint32_t>(voff);
                const bool emit_vfd_idx = !pstate.last_vfd_idx_valid || pstate.last_vfd_idx_off != voff_u;
                const bool emit_vfd_inst = !pstate.last_vfd_inst_valid || pstate.last_vfd_inst_off != binst;
                const bool emit_vs_dp = (pstate.vs_dp_dwords > 0u) &&
                    (!pstate.last_vs_dp_valid || pstate.last_vs_dp_off != pstate.vs_dp_offset ||
                     pstate.last_vs_dp_vtx != voff_u || pstate.last_vs_dp_inst != binst);
                pstate.last_vfd_idx_valid = true;
                pstate.last_vfd_idx_off = voff_u;
                pstate.last_vfd_inst_valid = true;
                pstate.last_vfd_inst_off = binst;
                if (pstate.vs_dp_dwords > 0u) {
                    pstate.last_vs_dp_valid = true;
                    pstate.last_vs_dp_off = pstate.vs_dp_offset;
                    pstate.last_vs_dp_vtx = voff_u;
                    pstate.last_vs_dp_inst = binst;
                }
                if (prof_is_armed()) {
                    pstate.dstat.draws++;
                    if (emit_pr) pstate.dstat.pr_emitted++;
                    if (emit_vfd_idx || emit_vfd_inst) pstate.dstat.vfd_off_emitted++;
                    if (emit_vs_dp) pstate.dstat.vs_dp_emitted++;
                    pstate.dstat.total_verts += static_cast<uint64_t>(icount) * static_cast<uint64_t>(inst_cnt ? inst_cnt : 1u);
                    pstate.dstat.total_inst += static_cast<uint64_t>(inst_cnt ? inst_cnt : 1u);
                }
                return emit_draw_indexed_primitives(dst_writer, prim_type, idx_va, idx_type,
                                                    icount, inst_cnt, voff, binst, idx_bytes,
                                                    pstate.vs_dp_offset, pstate.vs_dp_dwords,
                                                    pr_enable, pr_has_custom, pr_custom_idx, emit_pr,
                                                    emit_vfd_idx, emit_vfd_inst, emit_vs_dp);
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
                if (pstate.gfx_bindless_dirty_mask != 0u) {
                    rs = emit_graphics_bindless_update(dst_writer, pstate.gfx_bindless_dirty_mask);
                    if (rs != NM_EMIT_OK) return rs;
                    if (prof_is_armed()) pstate.dstat.bl_flush++;
                    pstate.gfx_bindless_dirty_mask = 0u;
                }
                rs = flush_sds_ubos_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.depth_written_in_pass = true;
                }
                rs = emit_lrz_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const uint32_t dst_off = pstate.vs_dp_dwords > 0u ? pstate.vs_dp_offset : 0u;
                // v327: For GMEM/VSC recorded IB2s (record_only), a single CP_WAIT_FOR_ME is emitted
                // once in IB1 before VSC-BIN/tile 0 instead of stalling PFP on ME inside every tile!
                const bool need_wfm = !record_only && !pstate.indirect_wfm_done;
                pstate.indirect_wfm_done = true;
                const bool emit_pr = !pstate.last_pr_valid || pstate.last_pr_en;
                pstate.last_pr_valid = true;
                pstate.last_pr_en = false;
                pstate.last_vfd_idx_valid = false;
                pstate.last_vfd_inst_valid = false;
                pstate.last_vs_dp_valid = false;
                if (prof_is_armed()) pstate.dstat.draws++;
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
                    std::memcpy(pr_words, payload_base + c.payload_offset, 8u);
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
                if (pstate.gfx_bindless_dirty_mask != 0u) {
                    rs = emit_graphics_bindless_update(dst_writer, pstate.gfx_bindless_dirty_mask);
                    if (rs != NM_EMIT_OK) return rs;
                    if (prof_is_armed()) pstate.dstat.bl_flush++;
                    pstate.gfx_bindless_dirty_mask = 0u;
                }
                rs = flush_sds_ubos_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.last_ds_valid && pstate.last_ds.depth_write_enable != 0u) {
                    pstate.depth_written_in_pass = true;
                }
                rs = emit_lrz_for_draw(dst_writer);
                if (rs != NM_EMIT_OK) return rs;
                if (pstate.oq_slot_idx >= 0 && !pstate.oq_hw_open) {
                    rs = ensure_oq_open_for_draw(dst_writer);
                    if (rs != NM_EMIT_OK) return rs;
                }
                const uint32_t dst_off = pstate.vs_dp_dwords > 0u ? pstate.vs_dp_offset : 0u;
                // v327: For GMEM/VSC recorded IB2s (record_only), a single CP_WAIT_FOR_ME is emitted
                // once in IB1 before VSC-BIN/tile 0 instead of stalling PFP on ME inside every tile!
                const bool need_wfm = !record_only && !pstate.indirect_wfm_done;
                pstate.indirect_wfm_done = true;
                // Apple GPUs restart strips only: in a list the index is an ordinary vertex.
                if (!pr_has_custom && (prim_type <= NM_PRIM_LINE_LIST || prim_type == NM_PRIM_TRIANGLE_LIST)) {
                    pr_enable = false;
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
                pstate.last_vfd_idx_valid = false;
                pstate.last_vfd_inst_valid = false;
                pstate.last_vs_dp_valid = false;
                if (prof_is_armed()) pstate.dstat.draws++;
                return emit_draw_indexed_primitives_indirect(
                    dst_writer, prim_type, idx_va, idx_type, max_indices, indirect_va, draw_count, stride, dst_off,
                    pr_enable, pr_has_custom, pr_custom_idx, need_wfm, emit_pr);
            }
            case NM_CMD_WAIT_FENCE:
            case NM_CMD_SIGNAL_FENCE: {
                BarrierOriginScope origin(dst_writer, NmBarrierOrigin::Fence);
                if (pstate.binning_only) {
                    // Skip in-pass fence barriers inside VSC BINNING_PASS (CP_SET_MODE=1,
                    // VSC_BINNING_START..END) so CACHE_INVALIDATE7 never discards dirty VSC
                    // visibility streams in UCHE before VSC_BINNING_END + CACHE_CLEAN.
                    return NM_EMIT_OK;
                }
                if (c.opcode == NM_CMD_SIGNAL_FENCE && c.inline_args[0] == 0ULL) {
                    return NM_EMIT_OK;
                }
                pstate.indirect_wfm_done = false;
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
                        rs = dst_writer.ensure_budget(80, 0, 0, NM_IB_SEG_HAS_POST_BARRIER);
                        if (rs != NM_EMIT_OK) return rs;
                        return dst_writer.emit_a740_fb_fetch_barrier();
                    }
                    rs = dst_writer.ensure_budget(80, 0, 0, NM_IB_SEG_HAS_POST_BARRIER);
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
                // During VS-only VSC binning pass, no fragment shaders or GMEM color I/O run.
                if (fb_fetch_only) {
                    if (pstate.binning_only) {
                        return NM_EMIT_OK;
                    }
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
        if ((s & 63u) != (d & 63u)) return false;
        return (d >= s + sz) || (s >= d + sz);
    };
    auto is_b2t_a2d_rec = [&](const NmCommandRecord &c) -> bool {
        if (c.opcode != NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE &&
            c.opcode != NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER) return false;
        if (c.payload_bytes < sizeof(NmBufferTextureCopyPayload)) return false;
        NmBufferTextureCopyPayload cp{};
        std::memcpy(&cp, payload_base + c.payload_offset, sizeof(cp));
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
            std::memcpy(&cp, payload_base + c.payload_offset, sizeof(cp));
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
        ~ProfDisarmGuard() {
            if (prof_is_armed()) {
                t_prof.armed = false;
                g_prof_armed_any.fetch_sub(1u, std::memory_order_relaxed);
            }
        }
    } prof_disarm_guard;
    if (prof_is_armed() && hdr.command_count > 0u) {
        if (prof_ctrs_enabled()) {
            st = emit_prof_ctr_select(writer);
            if (st != NM_EMIT_OK) return st;
        }
        t_prof_batch_site = true;
        st = emit_prof_ts(writer, t_prof.batch_start_slot);
        t_prof_batch_site = false;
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

        const bool is_prof_blit = prof_is_armed() && t_prof.entries.size() < 512u &&
            (cmd.opcode == NM_CMD_BLIT_FILL_BUFFER ||
             cmd.opcode == NM_CMD_BLIT_COPY_BUFFER ||
             cmd.opcode == NM_CMD_BLIT_CLEAR_TEXTURE ||
             cmd.opcode == NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE ||
             cmd.opcode == NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER ||
             cmd.opcode == NM_CMD_BLIT_COPY_TEXTURE ||
             cmd.opcode == NM_CMD_BLIT_GENERATE_MIPMAPS);
        uint32_t prof_blit_start = UINT32_MAX;
        if (is_prof_blit) {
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
                const bool pass_has_uav_writes = (cmd.inline_args[2] & NM_BEGIN_PASS_FLAG_HAS_UAV_WRITES) != 0ULL;
                const uint64_t oq_vis_va = cmd.inline_args[3];
                const uint64_t oq_vis_bytes = cmd.inline_args[4];
                cur_pass_oq = PassOqState{};
                cur_pass_state = PassInnerState{};
                active_sysmem_resolve_mask = 0u;
                active_sysmem_depth_resolve = false;
                active_sysmem_stencil_resolve = false;
                if (cmd.payload_bytes > 0) {
                    if (cmd.payload_bytes < sizeof(NmRenderPassBeginPayload)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmRenderPassBeginPayload rp{};
                    std::memcpy(&rp, payload_base + cmd.payload_offset, sizeof(rp));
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
                                        payload_base + cmd.payload_offset + resolve_cursor,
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
                                    payload_base + cmd.payload_offset + resolve_cursor,
                                    sizeof(NmRenderPassAttachmentDesc));
                        resolve_cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                        has_sep_stencil = true;
                    }
                    const NmRenderPassAttachmentDesc *sep_stencil_ptr =
                        has_sep_stencil ? &sep_stencil : nullptr;
                    if (!rp.has_depth_stencil &&
                        (rp.stencil_clear_value &
                         (NM_RP_FLAG_HAS_DEPTH_RESOLVE | NM_RP_FLAG_HAS_STENCIL_RESOLVE)) != 0u) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmRenderPassAttachmentDesc depth_resolve{};
                    bool has_depth_resolve = false;
                    if (rp.has_depth_stencil &&
                        (rp.stencil_clear_value & NM_RP_FLAG_HAS_DEPTH_RESOLVE) != 0u) {
                        if (cmd.payload_bytes < resolve_cursor + sizeof(NmRenderPassAttachmentDesc)) {
                            return NM_EMIT_ERR_INVALID_ARGUMENT;
                        }
                        std::memcpy(&depth_resolve,
                                    payload_base + cmd.payload_offset + resolve_cursor,
                                    sizeof(NmRenderPassAttachmentDesc));
                        resolve_cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                        has_depth_resolve = true;
                    }
                    NmRenderPassAttachmentDesc stencil_resolve{};
                    bool has_stencil_resolve = false;
                    if (rp.has_depth_stencil &&
                        (rp.stencil_clear_value & NM_RP_FLAG_HAS_STENCIL_RESOLVE) != 0u) {
                        if (cmd.payload_bytes < resolve_cursor + sizeof(NmRenderPassAttachmentDesc)) {
                            return NM_EMIT_ERR_INVALID_ARGUMENT;
                        }
                        std::memcpy(&stencil_resolve,
                                    payload_base + cmd.payload_offset + resolve_cursor,
                                    sizeof(NmRenderPassAttachmentDesc));
                        resolve_cursor += static_cast<uint32_t>(sizeof(NmRenderPassAttachmentDesc));
                        has_stencil_resolve = true;
                    }
                    const NmRenderPassAttachmentDesc *depth_resolve_ptr =
                        has_depth_resolve ? &depth_resolve : nullptr;
                    const NmRenderPassAttachmentDesc *stencil_resolve_ptr =
                        has_stencil_resolve ? &stencil_resolve : nullptr;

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
                        out->rp.stencil_clear_value &= NM_RP_STENCIL_CLEAR_VALUE_MASK;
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
                            ds.flags &= ~NM_ATT_FLAG_HAS_RESOLVE_TARGET;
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
                                ds.flags = (ds.flags & ~0x7Fu) |
                                           NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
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
                                                   depth_resolve_ptr, stencil_resolve_ptr,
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
                            // Contract 7 (#228.1 & #228.2 + Stage B Run #8 + Item 4): Sysmem supports
                            // TILE6_3/UBWC4 D16/D32F/D32F_S8 and TILE6_3 STENCIL8; MSAA clears use the
                            // shared empty-body GMEM Clear+Store pre-pass planner below.
                            if ((ds.pixel_format != NM_FMT_DEPTH32_FLOAT &&
                                 ds.pixel_format != NM_FMT_DEPTH16_UNORM &&
                                 ds.pixel_format != NM_FMT_STENCIL8 &&
                                 ds.pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                ds.layout == NM_LAYOUT_LINEAR ||
                                (is_s8_only && ds.layout == NM_LAYOUT_UBWC_4)) {
                                return false;
                            }
                            if (ds.va == 0 || (ds.va & 0x3Fu) != 0 ||
                                ds.stride_bytes == 0 || (ds.stride_bytes & 0x3Fu) != 0) {
                                return false;
                            }
                            if (ds_embedded_stencil) {
                                if (ds.layout == NM_LAYOUT_UBWC_4) {
                                    if (nm_a740_validate_ubwc4_surface(
                                            ds.va, ds.size_bytes, 1u, ds.width, ds.height,
                                            ds.stride_bytes, ds.pixel_format, eff_samples, 1u, 1u,
                                            nullptr) != NM_EMIT_OK) {
                                        return false;
                                    }
                                } else if (nm_a740_validate_tiled63_surface(
                                               ds.va, ds.size_bytes, 1u, ds.width, ds.height,
                                               ds.stride_bytes, ds.pixel_format, eff_samples, 1u,
                                               nullptr) != NM_EMIT_OK) {
                                    return false;
                                }
                            }
                            if (has_sep) {
                                const bool sep_is_d32s8_ubwc =
                                    (sep_stencil_ptr != nullptr &&
                                     sep_stencil_ptr->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 &&
                                     sep_stencil_ptr->layout == NM_LAYOUT_UBWC_4);
                                if (!sep_stencil_ptr || is_s8_only ||
                                    (sep_stencil_ptr->pixel_format != NM_FMT_STENCIL8 &&
                                     sep_stencil_ptr->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                    (sep_stencil_ptr->layout != NM_LAYOUT_TILED_6_3 && !sep_is_d32s8_ubwc) ||
                                    sep_stencil_ptr->va == 0 || (sep_stencil_ptr->va & 0x3Fu) != 0 ||
                                    sep_stencil_ptr->stride_bytes == 0 || (sep_stencil_ptr->stride_bytes & 0x3Fu) != 0) {
                                    return false;
                                }
                                if (sep_is_d32s8_ubwc) {
                                    if (nm_a740_validate_ubwc4_surface(
                                            sep_stencil_ptr->va, sep_stencil_ptr->size_bytes, 1u,
                                            sep_stencil_ptr->width, sep_stencil_ptr->height,
                                            sep_stencil_ptr->stride_bytes, sep_stencil_ptr->pixel_format,
                                            eff_samples, 1u, 1u, nullptr) != NM_EMIT_OK) {
                                        return false;
                                    }
                                } else if (nm_a740_validate_tiled63_surface(
                                               sep_stencil_ptr->va, sep_stencil_ptr->size_bytes, 1u,
                                               sep_stencil_ptr->width, sep_stencil_ptr->height,
                                               sep_stencil_ptr->stride_bytes, sep_stencil_ptr->pixel_format,
                                               eff_samples, 1u, nullptr) != NM_EMIT_OK) {
                                    return false;
                                }
                            }
                            const bool depth_wants_res = !is_s8_only &&
                                (ds.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                                 ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
                            if (depth_wants_res) {
                                if (eff_samples <= 1u || !depth_resolve_ptr ||
                                    depth_resolve_ptr->va == 0ULL ||
                                    (depth_resolve_ptr->va & 0x3Fu) != 0u ||
                                    depth_resolve_ptr->stride_bytes == 0u ||
                                    (depth_resolve_ptr->stride_bytes & 0x3Fu) != 0u ||
                                    (depth_resolve_ptr->layout != NM_LAYOUT_TILED_6_3 &&
                                     depth_resolve_ptr->layout != NM_LAYOUT_UBWC_4)) {
                                    return false;
                                }
                                if (depth_resolve_ptr->layout == NM_LAYOUT_UBWC_4) {
                                    NmA740Ubwc4Layout ubwc{};
                                    uint64_t pva = 0ULL, fva = 0ULL;
                                    if (nm_a740_resolve_att_ubwc4(depth_resolve_ptr, 1u, &pva, &fva, &ubwc) != NM_EMIT_OK) {
                                        return false;
                                    }
                                } else if (nm_a740_validate_tiled63_surface(
                                               depth_resolve_ptr->va, depth_resolve_ptr->size_bytes, 1u,
                                               depth_resolve_ptr->width, depth_resolve_ptr->height,
                                               depth_resolve_ptr->stride_bytes, depth_resolve_ptr->pixel_format,
                                               1u, 1u, nullptr) != NM_EMIT_OK) {
                                    return false;
                                }
                            }
                            const uint32_t s_store_chk = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                ? ((ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                                : ds.store_action;
                            const bool stencil_wants_res =
                                (ds_embedded_stencil || has_sep) &&
                                (s_store_chk == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                                 s_store_chk == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
                            if (stencil_wants_res) {
                                const bool sr_d32s8_ubwc =
                                    (stencil_resolve_ptr != nullptr &&
                                     stencil_resolve_ptr->pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 &&
                                     stencil_resolve_ptr->layout == NM_LAYOUT_UBWC_4);
                                if (eff_samples <= 1u || !stencil_resolve_ptr ||
                                    stencil_resolve_ptr->va == 0ULL ||
                                    (stencil_resolve_ptr->va & 0x3Fu) != 0u ||
                                    stencil_resolve_ptr->stride_bytes == 0u ||
                                    (stencil_resolve_ptr->stride_bytes & 0x3Fu) != 0u ||
                                    (stencil_resolve_ptr->pixel_format != NM_FMT_STENCIL8 &&
                                     stencil_resolve_ptr->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8) ||
                                    (stencil_resolve_ptr->layout != NM_LAYOUT_TILED_6_3 && !sr_d32s8_ubwc)) {
                                    return false;
                                }
                                if (sr_d32s8_ubwc) {
                                    if (nm_a740_validate_ubwc4_surface(
                                            stencil_resolve_ptr->va, stencil_resolve_ptr->size_bytes, 1u,
                                            stencil_resolve_ptr->width, stencil_resolve_ptr->height,
                                            stencil_resolve_ptr->stride_bytes, stencil_resolve_ptr->pixel_format,
                                            1u, 1u, 1u, nullptr) != NM_EMIT_OK) {
                                        return false;
                                    }
                                } else if (nm_a740_validate_tiled63_surface(
                                               stencil_resolve_ptr->va, stencil_resolve_ptr->size_bytes, 1u,
                                               stencil_resolve_ptr->width, stencil_resolve_ptr->height,
                                               stencil_resolve_ptr->stride_bytes, stencil_resolve_ptr->pixel_format,
                                               1u, 1u, nullptr) != NM_EMIT_OK) {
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
                    static const bool envPreferGmemTiled1x = []() {
                        const char *e = getenv("NATIVE_METAL_PREFER_GMEM_1X");
                        return e && e[0] != '\0' && e[0] != '0';
                    }();
                    const bool preferGmem1x = limits.prefer_gmem_1x || envPreferGmemTiled1x;
                    const PassFacts facts = inspect_pass(ci, hdr.command_count, false, rp.render_width, rp.render_height);
                    const uint32_t gmem_end_ci = facts.end;
                    uint64_t pending_fb_probe_sig = 0ULL;
                    bool tuned_gmem = false;
                    // Wave 1 Fix #3: A750 tiny 1..2-draw single-RT non-depth 1x passes without
                    // FB-fetch or HDR-float targets are ALWAYS demoted to SYSMEM below (neither
                    // `a750_gmem_clear_ubwc` nor `keep_a750_vsc_transient` can match). Short-circuit
                    // directly to SYSMEM BEFORE `nm_a740_plan_gmem_tiles_mrt_for_chip_ex` to avoid
                    // ~190 useless tile-planner runs per WindowServer frame on `_rtSubmitExecutor`.
                    if (rp.render_mode == NM_RENDER_MODE_GMEM &&
                        limits.chip_id == NM_ADRENO750_CHIP_ID &&
                        !preferGmem1x &&
                        (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                        !raster_order_feedback &&
                        !rp.has_depth_stencil && !has_sep_stencil &&
                        rp.color_count == 1u &&
                        facts.draws >= 1u && facts.draws <= 2u &&
                        !facts.fb_mask && !facts.fb_barriers &&
                        can_fallback_to_sysmem(rp)) {
                        const auto &att = rp.colors[0];
                        const bool has_io = (att.load_action == NM_LOAD_ACTION_LOAD) ||
                                            (att.store_action == NM_STORE_ACTION_STORE);
                        const bool is_hdr_float =
                            (att.pixel_format == NM_FMT_RGBA16_FLOAT ||
                             att.pixel_format == NM_FMT_RG11B10_FLOAT ||
                             att.pixel_format == NM_FMT_RGBA32_FLOAT ||
                             att.pixel_format == NM_FMT_RG16_FLOAT ||
                             att.pixel_format == NM_FMT_R16_FLOAT ||
                             att.pixel_format == NM_FMT_RG32_FLOAT ||
                             att.pixel_format == NM_FMT_R32_FLOAT);
                        if (att.pixel_format != NM_FMT_NONE && has_io && att.va != 0ULL && !is_hdr_float) {
                            rp.render_mode = NM_RENDER_MODE_SYSMEM;
                        }
                    }
                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        // Phase 3 Layer 2/5/7: A740 GMEM Binning & Resolve multi-tile pass (1..8 MRTs,
                        // MSAA 2x/4x with BLIT_EVENT_STORE fast resolve OR Mesa store_cp_blit)!
                        st = nm_a740_plan_gmem_tiles_mrt_for_chip_ex2(
                            limits.chip_id, &rp, resolve_colors, resolve_mask, sep_stencil_ptr,
                            depth_resolve_ptr, stencil_resolve_ptr, &plan);
                        if (st == NM_EMIT_ERR_UNSUPPORTED_FEATURE && can_fallback_to_sysmem(rp)) {
                            // E.g. 8-MRT GMEM block budget exceeded -> cleanly use Sysmem if legal.
                            rp.render_mode = NM_RENDER_MODE_SYSMEM;
                        } else if (st != NM_EMIT_OK) {
                            return st;
                        }
                    }

                    if (rp.render_mode == NM_RENDER_MODE_GMEM) {
                        if (gmem_end_ci == hdr.command_count) return NM_EMIT_ERR_UNSPLITTABLE_PASS;
                        if (commands[gmem_end_ci].opcode != NM_CMD_END_PASS ||
                            static_cast<uint32_t>(commands[gmem_end_ci].inline_args[0]) != pass_id)
                            return NM_EMIT_ERR_INVALID_ARGUMENT;

                        // Zero-draw multi-tile GMEM no-op render pass elision (after tile planning &
                        // validation): a multi-tile GMEM pass with no draws, no clear, no resolve,
                        // no visibility query, and no in-pass barrier/fence/visibility command only
                        // loads and stores identical pixels across tiles.
                        // Opt out with NATIVE_METAL_DISABLE_EMPTY_PASS_ELIDE=1.
                        {
                            static const bool sDisableEmptyPassElide = []() {
                                const char *e = getenv("NATIVE_METAL_DISABLE_EMPTY_PASS_ELIDE");
                                return e && e[0] != '\0' && e[0] != '0';
                            }();
                            if (!sDisableEmptyPassElide && plan.total_tiles > 1u &&
                                facts.draws == 0u &&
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
                                    if (has_depth_resolve || has_stencil_resolve ||
                                        !att_noop(ds.load_action, ds.store_action)) {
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
                                if (elide && facts.empty_pass_has_other_cmd) {
                                    elide = false;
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
                        const bool a740_prefer_sysmem_1x =
                            (limits.chip_id == NM_ADRENO740_CHIP_ID) &&
                            a740_prefer_sysmem_1x_active(limits.lrz_tracker != nullptr);
                        // Passes that can run either way, with hardware binning, go by their measured times.
                        t_rp_tune.pending = -1;
                        if (t_rp_tune.armed && limits.chip_id == NM_ADRENO740_CHIP_ID && !preferGmem1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u && !raster_order_feedback &&
                            !facts.fb_mask && !facts.fb_barriers && facts.draws >= 5u &&
                            facts.draws <= vsc_max_draws_limit(limits.chip_id) && plan.total_tiles >= 2u &&
                            !hw_vsc_disabled(limits.chip_id) && limits.vsc_bo_va != 0ULL &&
                            limits.vsc_bo_bytes >= vsc_min_bo_bytes &&
                            (!facts.indirect || nm_pm4_a740_feature_enabled("vsc-indirect") != 0) &&
                            t_rp_tune.entry_count < 16u && can_fallback_to_sysmem(rp)) {
                            const uint64_t sig = rp_tune_sig(rp);
                            const uint32_t at = t_rp_tune.entry_count++;
                            t_rp_tune.entries[at] = NmPm4RpTuneEntry{sig, 0u, UINT32_MAX, UINT32_MAX, 0u};
                            t_rp_tune.pending = static_cast<int32_t>(at);
                            for (uint32_t i = 0u; i < t_rp_tune.choice_count; ++i) {
                                if (t_rp_tune.choices[i].sig != sig) continue;
                                if (t_rp_tune.choices[i].mode == 0u) rp.render_mode = NM_RENDER_MODE_SYSMEM;
                                else tuned_gmem = true;
                                break;
                            }
                        }
                        if (!preferGmem1x && !tuned_gmem && rp.render_mode == NM_RENDER_MODE_GMEM &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !raster_order_feedback &&
                            can_fallback_to_sysmem(rp)) {
                            const bool is_a750_chip = (limits.chip_id == NM_ADRENO750_CHIP_ID);
                            const bool has_fb_fetch = facts.fb_mask || facts.fb_barriers;
                            const bool has_scissor_cmd = facts.scissor;
                            const uint32_t early_draw_count = facts.draws;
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
                                    if (ds.load_action == NM_LOAD_ACTION_CLEAR) any_clear = true;
                                    if (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) {
                                        const uint32_t sl = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u;
                                        if (sl == NM_LOAD_ACTION_CLEAR) any_clear = true;
                                    }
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
                                const bool has_indirect_draw = facts.indirect;
                                const bool has_transient_depth =
                                    rp.has_depth_stencil &&
                                    rp.depth_stencil.load_action != NM_LOAD_ACTION_LOAD &&
                                    rp.depth_stencil.store_action == NM_STORE_ACTION_DONT_CARE;
                                static const bool sDisableA750VscGmem = []() {
                                    const char *e = getenv("NATIVE_METAL_DISABLE_A750_VSC_GMEM");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                static const bool sDisableSingleTileGmemOpt = []() {
                                    const char *e = getenv("NATIVE_METAL_DISABLE_SINGLE_TILE_GMEM_OPT");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                static const bool sA740IndirectVsc =
                                    nm_pm4_a740_feature_enabled("vsc-indirect") != 0;
                                static const bool sDisableA750IndirectVsc = []() {
                                    const char *e = getenv("NATIVE_METAL_DISABLE_A750_INDIRECT_VSC");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                const bool indirect_ok_for_gmem =
                                    !has_indirect_draw ||
                                    (!sDisableSingleTileGmemOpt && plan.total_tiles == 1u) ||
                                    (!sDisableA750IndirectVsc && (is_a750_chip || sA740IndirectVsc) &&
                                     !hw_vsc_disabled(limits.chip_id) &&
                                     limits.vsc_bo_va != 0ULL &&
                                     limits.vsc_bo_bytes >= vsc_min_bo_bytes);
                                // v174 A750 Smart GMEM+HW-VSC Policy (mirrors Android Qualcomm Vulkan / Turnip):
                                // 1. Keep multi-draw 3D passes (UBWC4/TILED6_3 G-buffer, lighting, shadow, UI)
                                //    in on-chip 3 MiB GMEM + HW-VSC + LRZ (~40-55% less LPDDR5X traffic).
                                // 2. Keep cleared non-loaded UBWC4/TILED6_3 passes (even 1..3 draws, e.g. HDR
                                //    MRT=2 lighting/post targets) in GMEM so clears stay on-chip (zero DDR clear
                                //    writes, single compressed UBWC store — verified -2.6 GB/s & -0.2 ms!).
                                //    Keep LINEAR unpadded surfaces (e.g. WindowServer 3000x2120 stride=12000 < 12032)
                                //    in SYSMEM so they never hit slow per-tile A2D store_cp_blit.
                                // 3. Single-tile (plan.total_tiles == 1) passes never run HW-VSC binning, so
                                //    indirect-draw single-tile passes stay in on-chip 3 MiB GMEM + LRZ too.
                                const uint64_t early_rp_pixels =
                                    static_cast<uint64_t>(rp.render_width) *
                                    static_cast<uint64_t>(rp.render_height);
                                // Keep 3D/HDR/MRT/depth cleared UBWC passes and larger (>=256x256, >=3 draws)
                                // cleared UBWC passes in GMEM, while routing tiny 2D UI glyph/icon passes and
                                // 1..2-draw 8-bit single-RT blits directly to SYSMEM + 3 MiB CCU (eliminating
                                // WindowServer GMEM<->SYSMEM CCU ping-pong and non-VSC multi-tile resolve cost).
                                static const bool sShadowSysmem = []() {
                                    const char *e = getenv("NM_SHADOW_SYSMEM");
                                    return !(e && e[0] == '0' && e[1] == '\0');
                                }();
                                static const uint32_t sShadowSysmemMinDraws = []() -> uint32_t {
                                    const char *e = getenv("NM_SHADOW_SYSMEM_MIN_DRAWS");
                                    if (!e || !e[0]) return 64u;
                                    const long v = strtol(e, nullptr, 10);
                                    return (v < 0) ? 0u : static_cast<uint32_t>(v);
                                }();
                                static const bool sA750LoadedDepthGmem = []() {
                                    const char *e = getenv("NM_A750_LOADED_DEPTH_GMEM");
                                    return !(e && e[0] == '0' && e[1] == '\0');
                                }();
                                static const bool sA750Cleared1MrtLoadedDepthSysmem = []() {
                                    const char *e = getenv("NM_A750_LOADED_DEPTH_1MRT_SYSMEM");
                                    return !(e && e[0] == '0' && e[1] == '\0');
                                }();
                                // Depth-only Clear+Store multi-tile shadow passes (e.g. 4096^2 / 2048^2
                                // shadow cascades with 1,400-2,100 draws): GMEM+VSC runs all vertex shaders
                                // TWICE (serial VSC-BIN = 9-11 ms on SNL / 2.2 ms on WLE!). Routing high-draw
                                // shadows (>64 draws) to SYS+LRZ executes VS once directly into the 3 MiB
                                // Depth CCU with HW LRZ, while low-draw large shadows (e.g. 4096^2 8-14 draw
                                // terrain shadow, rbCcu=79% in SYSMEM) stay in on-chip 3 MiB GMEM+VSC!
                                // Both chips have the same GMEM and CCU sizes (Mesa freedreno_devices.py
                                // a7xx_base, num_ccu = 6), so the rule is shared.
                                const bool depth_only_shadow_sysmem =
                                    sShadowSysmem &&
                                    (rp.color_count == 0u) && rp.has_depth_stencil &&
                                    ((rp.sample_count ? rp.sample_count : 1u) == 1u) &&
                                    (rp.depth_stencil.load_action == NM_LOAD_ACTION_CLEAR) &&
                                    (rp.depth_stencil.store_action == NM_STORE_ACTION_STORE) &&
                                    (plan.total_tiles >= 2u) &&
                                    (early_draw_count > sShadowSysmemMinDraws);
                                // v338: 1-MRT cleared UBWC color + read-only loaded depth (DONT_CARE store)
                                // with <=24 draws across >=8 tiles (e.g. WLE 3840x2160 sparse mask pass
                                // #139/#72/#90/#162 drawing 0.0-0.2M px over 25 tiles): GMEM wastes ~450-525 us
                                // loading 33.2 MiB of depth on empty tiles, whereas SYSMEM+LRZ uses ~15 us
                                // UBWC fast-clear and only fetches depth cachelines touched by actual fragments.
                                const bool ds_stencil_no_store =
                                    (!(rp.depth_stencil.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) ||
                                     (((rp.depth_stencil.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u) ==
                                      NM_STORE_ACTION_DONT_CARE)) &&
                                    (!has_sep_stencil ||
                                     sep_stencil.store_action == NM_STORE_ACTION_DONT_CARE);
                                const bool a750_cleared_1mrt_loaded_depth_sysmem =
                                    is_a750_chip && sA750Cleared1MrtLoadedDepthSysmem &&
                                    (rp.color_count == 1u) && rp.has_depth_stencil &&
                                    (rp.colors[0].load_action == NM_LOAD_ACTION_CLEAR) &&
                                    (rp.colors[0].layout == NM_LAYOUT_UBWC_4) &&
                                    (rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD) &&
                                    (rp.depth_stencil.store_action == NM_STORE_ACTION_DONT_CARE) &&
                                    ds_stencil_no_store &&
                                    (plan.total_tiles >= 8u) && (early_draw_count <= 24u);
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
                                const bool a740_gmem_clear_ubwc =
                                    (limits.chip_id == NM_ADRENO740_CHIP_ID) &&
                                    a740_gmem_clear_ubwc_enabled() &&
                                    has_tiled_or_ubwc && !has_stored_linear_color &&
                                    any_clear && !any_load && !has_indirect_draw &&
                                    ((plan.total_tiles <= 4u && early_draw_count <= 2048u) ||
                                     (early_draw_count <= 8u));
                                const bool a750_gmem_clear_ubwc =
                                    is_a750_chip && !sDisableA750VscGmem &&
                                    !depth_only_shadow_sysmem &&
                                    has_tiled_or_ubwc && any_clear && !any_load &&
                                    indirect_ok_for_gmem && early_draw_count <= 4096u &&
                                    (rp.has_depth_stencil || rp.color_count >= 2u || has_hdr_float_color ||
                                     (early_rp_pixels >= 65536ULL && early_draw_count >= 3u));
                                // Exact 3 MiB Adreno 750 SYSMEM CCU boundary:
                                // - Small (<=300K px, e.g. 512x362) UBWC loaded passes (including mrt=4)
                                //   and depth-only shadow maps run faster in SYS+LRZ: on 2 tiles, serial
                                //   VSC-BIN (512..2,559 us on 1.88M verts) costs more than tile rendering
                                //   itself (424 us) while the compressed working set fits in 3 MiB CCU + 8 MiB LLCC.
                                // - Larger (>300K px) 2-tile mrt>=4 or multi-tile (>=3 tiles) 3D UBWC/TILED6_3
                                //   color+depth passes with >=4 draws (e.g. WLE 4K #136 and SNL #51) overflow
                                //   3 MiB CCU in SYSMEM and run 4-6x faster in GMEM+VSC+LRZ!
                                static const bool sKeepSmallT2Mrt4Gmem = []() {
                                    const char *e = getenv("NM_A750_KEEP_T2_MRT4_GMEM");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                const bool keep_t2_loaded_mrt4 =
                                    (rp.color_count >= 4u) &&
                                    (sKeepSmallT2Mrt4Gmem || early_rp_pixels > 300000ULL);
                                const bool keep_t3_3d_loaded =
                                    sA750LoadedDepthGmem && !a750_cleared_1mrt_loaded_depth_sysmem &&
                                    has_tiled_or_ubwc && rp.has_depth_stencil &&
                                    (rp.color_count >= 1u) &&
                                    ((early_draw_count >= 4u) ||
                                     (plan.total_tiles >= 16u && early_draw_count >= 2u));
                                bool any_color_uses_cp_blit_store = false;
                                for (uint32_t k = 0u; k < rp.color_count; ++k) {
                                    if (rp.colors[k].pixel_format != NM_FMT_NONE &&
                                        nm_a740_gmem_color_store_uses_cp_blit(
                                            &rp.colors[k], rp.sample_count, rp.render_width, rp.render_height) != 0) {
                                        any_color_uses_cp_blit_store = true;
                                        break;
                                    }
                                }
                                // v327: Keep 1-MRT LINEAR present passes in GMEM+VSC (v326 confirmed SYSMEM
                                // regressed 3000x2120 uncompressed LINEAR present by +0.65-0.79 ms/f due to
                                // 25.4 MiB working set overflowing the 3 MiB Color CCU + 8 MiB LLCC).
                                // Adreno 740 multi-tile passes with HW binning follow the Turnip bandwidth
                                // model; passes that only become cheaper in GMEM through overdraw use the
                                // VSC promotion draw threshold.
                                const bool a740_vsc_gmem =
                                    !is_a750_chip && !hw_vsc_disabled(limits.chip_id) &&
                                    limits.vsc_bo_va != 0ULL &&
                                    limits.vsc_bo_bytes >= vsc_min_bo_bytes &&
                                    plan.total_tiles >= 3u && indirect_ok_for_gmem &&
                                    early_draw_count <= vsc_max_draws_limit(limits.chip_id) &&
                                    !any_color_uses_cp_blit_store &&
                                    (turnip_bandwidth_prefers_gmem(rp, early_draw_count) ||
                                     (a740_vsc_promote_enabled() && has_tiled_or_ubwc &&
                                      !has_stored_linear_color && !any_load &&
                                      early_draw_count >= a740_vsc_promote_min_draws()));
                                const bool keep_a750_vsc_transient =
                                    !depth_only_shadow_sysmem &&
                                    (a750_gmem_clear_ubwc ||
                                     a740_gmem_clear_ubwc ||
                                     a740_vsc_gmem ||
                                     (!hw_vsc_disabled(limits.chip_id) &&
                                      vsc_gmem_tiled_1x_enabled() &&
                                      limits.vsc_bo_va != 0ULL &&
                                      limits.vsc_bo_bytes >= vsc_min_bo_bytes &&
                                      indirect_ok_for_gmem &&
                                      early_draw_count <= vsc_max_draws_limit(limits.chip_id) &&
                                      ((plan.total_tiles >= 2u && has_transient_depth &&
                                        early_draw_count >= 4u && early_draw_count <= 512u) ||
                                       (is_a750_chip && !sDisableA750VscGmem &&
                                        !any_color_uses_cp_blit_store &&
                                        ((plan.total_tiles >= 3u && (early_draw_count >= 4u || keep_t3_3d_loaded) && (!any_load || keep_t3_3d_loaded)) ||
                                         (plan.total_tiles == 2u && early_draw_count >= 8u && (!any_load || keep_t2_loaded_mrt4)) ||
                                         (plan.total_tiles == 1u && early_draw_count >= 8u))))));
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
                                const bool small_1tile_linear_2d =
                                    !has_tiled_or_ubwc && plan.total_tiles == 1u &&
                                    !rp.has_depth_stencil && rp.color_count <= 1u &&
                                    !has_transient_att && early_draw_count <= 8u;
                                static const bool sDisableZeroDrawSysmem = []() {
                                    const char *e = getenv("NATIVE_METAL_DISABLE_ZERO_DRAW_SYSMEM");
                                    return e && e[0] != '\0' && e[0] != '0';
                                }();
                                const bool a740_zero_draw_linear_multi_tile =
                                    limits.chip_id == NM_ADRENO740_CHIP_ID && !sDisableZeroDrawSysmem &&
                                    early_draw_count == 0u && plan.total_tiles > 1u &&
                                    has_stored_linear_color;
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
                                     (early_draw_count == 0u && !facts.has_pipe_bind &&
                                      (rp.color_count >= 2u || rp.has_depth_stencil ||
                                       has_tiled_or_ubwc || has_stored_linear_color)));
                                if (((is_a750_chip &&
                                      (has_tiled_or_ubwc || plan.total_tiles > 1u || small_1tile_linear_2d)) ||
                                     (a740_prefer_sysmem_1x &&
                                      (has_tiled_or_ubwc || plan.total_tiles > 1u || small_1tile_linear_2d))) &&
                                    !keep_a750_vsc_transient) {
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
                        writer.reset_sysmem_mrt_dirty_mask();
                        writer.invalidate_sysmem_fast_chain();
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
                        const bool gmem_lrz_tile_ok =
                            (plan.total_tiles == 1u) ||
                            (plan.total_tiles >= 2u &&
                             !hw_vsc_disabled(limits.chip_id) &&
                             limits.vsc_bo_va != 0ULL &&
                             limits.vsc_bo_bytes >= vsc_min_bo_bytes);
                        if (!sDisableLrzGmem &&
                            !raster_order_feedback &&
                            (rp.sample_count <= 1u) &&
                            (rp.reserved <= 1u) &&
                            gmem_lrz_tile_ok &&
                            limits.lrz_tracker &&
                            rp.depth_stencil.va != 0ULL &&
                            lrz_supported(rp, limits.lrz_tracker->slot_bytes,
                                          rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD)) {
                            const auto &ds = rp.depth_stencil;
                            if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                                gmem_lrz_eligible = true;
                            } else if (ds.load_action == NM_LOAD_ACTION_LOAD &&
                                       !sDisableCrossPassLrzGmem &&
                                       (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u) {
                                for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                    const auto &s = limits.lrz_tracker->slots[si];
                                    if (s.valid && s.depth_va == ds_lrz_key(ds) &&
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
                        std::vector<NmOqSlotDesc> gmem_oq_slots = cur_pass_oq.slots;
                        // Hoist leading WAIT_FENCE (before first draw/barrier) and trailing SIGNAL_FENCE
                        // (after last draw/barrier) out of GMEM per-tile body replay so they execute once
                        // around GMEM load/store instead of stalling every tile.
                        const uint32_t first_work_ci = facts.first_work;
                        const uint32_t last_work_ci = facts.last_work;
                        const uint32_t initial_draw_count = facts.draws;
                        static const bool sDisablePerDrawSds = []() {
                            const char *e = getenv("NATIVE_METAL_DISABLE_PER_DRAW_SDS");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        static const bool sDisableDirectSdsPass1 = []() {
                            const char *e = getenv("NM_A750_DIRECT_SDS_PASS1");
                            return e && e[0] == '0' && e[1] == '\0';
                        }();
                        const bool next_is_begin_pass =
                            (end_ci + 1u < hdr.command_count) &&
                            (commands[end_ci + 1u].opcode == NM_CMD_BEGIN_PASS);
                        static const bool sA740Sds = nm_pm4_a740_feature_enabled("sds") != 0;
                        const bool sds_chip_ok = limits.chip_id == NM_ADRENO750_CHIP_ID || sA740Sds;
                        const bool try_direct_sds =
                            sds_chip_ok &&
                            !sDisablePerDrawSds && !sDisableDirectSdsPass1 &&
                            limits.enable_gmem_ib2 &&
                            !hw_vsc_disabled(limits.chip_id) &&
                            limits.vsc_bo_va != 0ULL &&
                            limits.vsc_bo_bytes >= vsc_min_bo_bytes &&
                            plan.total_tiles >= 4u &&
                            initial_draw_count >= 16u &&
                            initial_draw_count <= 4096u &&
                            !next_is_begin_pass;
                        std::vector<uint32_t> &body_fb_load_offsets = tls_body_fb_load_offsets;
                        PassInnerState::PerDrawSdsCtx body_sds_ctx{};
                        PassInnerState gmem_pstate{};
                        bool gmem_hoisted_wait_fence = false;
                        bool gmem_hoisted_signal_fence = false;
                        auto record_gmem_body_pass1 = [&](bool use_sds) -> NmEmitStatus {
                            tls_gmem_body_batch.words.clear();
                            tls_body_fb_load_offsets.clear();
                            gmem_hoisted_wait_fence = false;
                            gmem_hoisted_signal_fence = false;
                            if (use_sds) {
                                body_sds_ctx.reset_pass(pass_id, limits.chip_id);
                                body_sds_ctx.pool.reserve(static_cast<size_t>(initial_draw_count) * 24u);
                                body_sds_ctx.patches.reserve(static_cast<size_t>(initial_draw_count) * 4u);
                            } else {
                                body_sds_ctx.reset_pass(0u, 0u);
                            }
                            IbWriter body_scratch(scratch_lim, std::move(tls_gmem_body_batch));
                            NmEmitStatus rst = body_scratch.ensure_budget(
                                scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                                0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                            if (rst != NM_EMIT_OK) return rst;
                            rst = body_scratch.begin_pass(pass_id, true);
                            if (rst != NM_EMIT_OK) return rst;
                            // Reset IB2 body_scratch dirty domains and apply exact per-pass UAV profile
                            // so GMEM FB-fetch barriers (emit_a740_gmem_fb_fetch_barrier) do not emit
                            // redundant full-L2 CACHE_CLEAN + CP_WAIT_MEM_WRITES on every tile when the
                            // render pass performs no UAV/image writes (e.g. 54-tile SNL / 85-tile WLE
                            // deferred G-Buffer subpasses).
                            body_scratch.clear_dirty_domains();
                            body_scratch.set_pass_dirty_profile(
                                rp.color_count > 0u, rp.has_depth_stencil != 0u, pass_has_uav_writes);
                            gmem_pstate = PassInnerState{};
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
                            gmem_pstate.color_mask = pass_color_mask(rp);
                            if (use_sds) {
                                gmem_pstate.per_draw_sds = &body_sds_ctx;
                            }
                            if (gmem_lrz_eligible) {
                                gmem_pstate.lrz.active = true;
                                gmem_pstate.lrz.valid = true;
                                gmem_pstate.lrz.dirty = true;
                                gmem_pstate.lrz.disable_write_for_rp = (plan.total_tiles >= 2u);
                                gmem_pstate.lrz.prev_dir = gmem_lrz_init_prev_dir;
                            }
                            if (!gmem_oq_slots.empty()) {
                                gmem_pstate.oq_vis_buf_va = cur_pass_oq.vis_buf_va;
                                gmem_pstate.oq_vis_buf_size = cur_pass_oq.vis_buf_size;
                                gmem_pstate.oq_scratch_va = limits.oq_scratch_va;
                                gmem_pstate.oq_slots = &gmem_oq_slots;
                            }
                            for (uint32_t j = ci + 1u; j < end_ci; ++j) {
                                if (use_sds && body_sds_ctx.aborted) break;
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
                                rst = emit_render_pass_inner_cmd(body_scratch, j, true, gmem_pstate);
                                if (rst != NM_EMIT_OK) return rst;
                            }
                            if (!use_sds || !body_sds_ctx.aborted) {
                                if (gmem_pstate.oq_hw_open && gmem_pstate.oq_slot_idx >= 0) {
                                    const uint64_t close_va = limits.oq_scratch_va +
                                        static_cast<uint64_t>(gmem_pstate.oq_slot_idx) * 32ULL;
                                    rst = emit_oq_end(body_scratch, close_va);
                                    if (rst != NM_EMIT_OK) return rst;
                                    gmem_pstate.oq_hw_open = false;
                                }
                                rst = body_scratch.end_pass(pass_id);
                                if (rst != NM_EMIT_OK) return rst;
                            }
                            rst = body_scratch.finish(tls_gmem_body_batch);
                            gmem_pstate.per_draw_sds = nullptr;
                            return rst;
                        };
                        bool body_recorded_with_sds = false;
                        if (try_direct_sds) {
                            st = record_gmem_body_pass1(true);
                            if (st != NM_EMIT_OK) return st;
                            if (!body_sds_ctx.aborted &&
                                !body_sds_ctx.patches.empty() &&
                                !body_sds_ctx.pool.empty() &&
                                body_sds_ctx.pool.size() <= 0xFFFFFu &&
                                tls_gmem_body_batch.words.size() > 8u &&
                                tls_gmem_body_batch.words.size() <= 0xFFFFFu) {
                                body_recorded_with_sds = true;
                            } else {
                                st = record_gmem_body_pass1(false);
                                if (st != NM_EMIT_OK) return st;
                            }
                        } else {
                            st = record_gmem_body_pass1(false);
                            if (st != NM_EMIT_OK) return st;
                        }
                        // Whether the recorded body so far leaves an SDS draw-state group enabled.
                        bool body_sds_active = (gmem_pstate.last_sds_va != 0ULL);
                        SegmentedBatch &body_batch = tls_gmem_body_batch;

                        // Deduplicate BO refs & sum relocs across [ci .. end_ci] for exact budgeting.
                        // When `limits.skip_reloc_tables` is active (all macOS in-process submits),
                        // IbWriter emits zero bo_refs/relocs tables, so skip the entire per-pass
                        // command/reloc scan and PassTokenList deduplication.
                        static thread_local PassTokenList tls_gmem_unique_bos;
                        tls_gmem_unique_bos.clear();
                        PassTokenList &unique_bos = tls_gmem_unique_bos;
                        uint32_t total_pass_relocs = 0u;
                        if (!limits.skip_reloc_tables) {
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
                                                        payload_base + c.payload_offset +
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
                            // Fixed emit_gmem_tile_begin (35) + emit_gmem_tile_end_mrt (12) + partial skip (16) (+17 headroom).
                            uint64_t tile_ctrl_words = 80ULL;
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
                                bool ds_group2 = false;
                                if (!is_s8_only) {
                                    if (ds.load_action != NM_LOAD_ACTION_DONT_CARE) tile_ctrl_words += 28ULL;
                                    if (needs_unaligned_preload(ds, ds.load_action, ds.store_action)) {
                                        tile_ctrl_words += 30ULL;
                                    }
                                    if (ds.store_action == NM_STORE_ACTION_STORE ||
                                        ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                        tile_ctrl_words += 28ULL;
                                    }
                                    if (ds.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                                        ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                        tile_ctrl_words += 28ULL;
                                        if (ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                            ds_group2 = true;
                                        }
                                    }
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
                                    if (s_store == NM_STORE_ACTION_STORE ||
                                        s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                        tile_ctrl_words += 28ULL;
                                    }
                                    if (s_store == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                                        s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                        tile_ctrl_words += 28ULL;
                                        if (s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
                                            ds_group2 = true;
                                        }
                                    }
                                }
                                if (ds_group2) {
                                    tile_ctrl_words += 4ULL; // Group-2 CCU_END_RESOLVE_GROUP
                                }
                            }
                            const bool use_ib2 =
                                limits.enable_gmem_ib2 &&
                                tiles > 1u &&
                                body_words > 8u &&
                                body_words <= 0xFFFFFu;
                            const uint64_t per_tile_words =
                                tile_ctrl_words + 8ULL + (use_ib2 ? 4ULL : static_cast<uint64_t>(body_words));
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
                                          extra_reset_words + 96ULL;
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
                        uint32_t tile_reset_mask = facts.tile_reset_mask;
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
                                if ((commands[j].flags & NM_CMD_FLAG_HAS_UAV_WRITE) != 0u) {
                                    return true;
                                }
                                if (hdr.reloc_count > 0u) {
                                    for (const auto &rel : relocs_by_cmd[j]) {
                                        // bit 1 = ACCESS_WRITE (prevents cross-tile RAW/WAW/WAR UAV hazards)
                                        if ((rel.access_flags & 2u) != 0u) {
                                            return true;
                                        }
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
                                    std::memcpy(&vp, payload_base + c.payload_offset, sizeof(vp));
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
                                    std::memcpy(&vi, payload_base + c.payload_offset, sizeof(vi));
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
                                    ((d1.flags & ~0x7Fu) != (d2.flags & ~0x7Fu)) ||
                                    ((r1.stencil_clear_value | r2.stencil_clear_value) &
                                     (NM_RP_FLAG_HAS_DEPTH_RESOLVE | NM_RP_FLAG_HAS_STENCIL_RESOLVE)) != 0u ||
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
                                        (out_rp.depth_stencil.flags & ~0x7Fu) |
                                        NM_ATT_FLAG_HAS_STENCIL_ACTIONS |
                                        ((s_load1 & NM_ATT_FLAG_STENCIL_LOAD_MASK) << NM_ATT_FLAG_STENCIL_LOAD_SHIFT) |
                                        ((s_store2 & NM_ATT_FLAG_STENCIL_STORE_MASK) << NM_ATT_FLAG_STENCIL_STORE_SHIFT);
                                }
                                out_rp.depth_stencil.store_action = d2.store_action;
                            }
                            return saw_store_to_load;
                        };

                        // Record fused pass command spans [begin_ci, end_ci] (initial span is P1).
                        // When `skip_reloc_tables && hdr.reloc_count == 0`, Rust's planner already
                        // performed legal GMEM pass fusion with full bindless resource metadata.
                        uint32_t cur_end_ci = end_ci;
                        bool cur_unsplittable = unsplittable;
                        if ((!limits.skip_reloc_tables || hdr.reloc_count > 0u) &&
                            cur_end_ci + 1u < hdr.command_count &&
                            commands[cur_end_ci + 1u].opcode == NM_CMD_BEGIN_PASS &&
                            oq_vis_va == 0ULL && cur_pass_oq.slots.empty() &&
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
                                                payload_base + next_cmd.payload_offset,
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
                                                        payload_base + next_cmd.payload_offset + rc2,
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
                                    // If P1 enabled LRZ, explicitly disable LRZ at the seam since
                                    // fused P2 runs without per-draw LRZ tracking.
                                    if (s_st == NM_EMIT_OK && gmem_lrz_eligible) {
                                        s_st = cand_seam_p2_w.emit_reg32(GRAS_LRZ_CNTL(A7XX, .enable = false));
                                        if (s_st == NM_EMIT_OK) {
                                            s_st = cand_seam_p2_w.emit_reg32(A6XX_RB_LRZ_CNTL(.enable = false));
                                        }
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
                                    p2_pstate.color_mask = pass_color_mask(cand_rp);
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
                                    PassTokenList cand_bos{};
                                    uint32_t cand_relocs = total_pass_relocs;
                                    if (!limits.skip_reloc_tables) {
                                        cand_bos = unique_bos;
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
                                        (!limits.skip_reloc_tables &&
                                         (cand_bos.size() > limits.max_bo_refs_per_ib ||
                                          cand_relocs > limits.max_relocs_per_ib))) {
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
                                    if (!limits.skip_reloc_tables) {
                                        unique_bos = std::move(cand_bos);
                                        total_pass_relocs = cand_relocs;
                                    }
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

                        // Distinguish general mid-pass barriers (memoryBarrierWithScope: /
                        // textureBarrier -> SYSMEM) from OPT-NM1 FB-fetch-only barriers
                        // (inline_args[0] == 1 -> stays in GMEM + IB2 via SB6_FS_TEX!).
                        const auto merged = cur_end_ci == end_ci
                            ? facts
                            : inspect_pass(ci, cur_end_ci, true, rp.render_width, rp.render_height);
                        struct GmemScissorClip {
                            bool active = false;
                            NmA740GmemClipRect rect{};
                            uint32_t tiles = 0u;
                        };
                        auto compute_gmem_scissor_clip = [&]() -> GmemScissorClip {
                            GmemScissorClip out{};
                            if (resolve_mask != 0u || has_depth_resolve || has_stencil_resolve ||
                                rp.reserved > 1u ||
                                rp.render_width == 0u || rp.render_height == 0u ||
                                !merged.sc_clip_ok || merged.unsafe_multitile_gmem ||
                                merged.draws == 0u ||
                                merged.sc_ux0 >= merged.sc_ux1 || merged.sc_uy0 >= merged.sc_uy1) {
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
                                    uint64_t pva = 0ULL, fva = 0ULL;
                                    if (nm_a740_resolve_att_ubwc4(&att, samples, &pva, &fva, &ubwc) != NM_EMIT_OK ||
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
                            out.active = true;
                            out.rect.x0 = merged.sc_ux0 & ~(align_w - 1u);
                            out.rect.y0 = merged.sc_uy0 & ~(align_h - 1u);
                            out.rect.x1 = std::min((merged.sc_ux1 + align_w - 1u) & ~(align_w - 1u), plan.resolve_w_aligned);
                            out.rect.y1 = std::min((merged.sc_uy1 + align_h - 1u) & ~(align_h - 1u), plan.resolve_h_aligned);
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
                        const bool has_general_midpass_barrier = merged.general_barrier;
                        const bool has_fb_fetch_barrier = merged.fb_barriers != 0;
                        const bool first_fb_draw_has_prior_barrier = !merged.fb_before_barrier;
                        const bool pass_has_indirect_draw = merged.indirect;
                        const uint32_t fb_fetch_barrier_count = merged.fb_barriers;
                        const uint32_t pass_draw_count = merged.draws;
                        const uint32_t gmem_fb_fetch_mask = merged.fb_mask;
                        const bool is_fb_fetch_pass = (gmem_fb_fetch_mask != 0u || has_fb_fetch_barrier);

                        // Plan Hardware VSC Tile Visibility Binning early so both regular 3D passes
                        // and deferred Framebuffer-Fetch (subpass) G-buffer/lighting passes
                        // can stay in on-chip 3 MiB GMEM with HW VSC + HW LRZ instead of spilling
                        // multi-MRT 4K/1440p G-buffers to SYSMEM LPDDR5X!
                        static const bool sA740FbVsc = nm_pm4_a740_feature_enabled("vsc-fb") != 0;
                        static const bool sA740IndirectVsc =
                            nm_pm4_a740_feature_enabled("vsc-indirect") != 0;
                        const bool vsc_chip_is_a750 = limits.chip_id == NM_ADRENO750_CHIP_ID;
                        static const bool sDisableA750FbVsc = []() {
                            const char *e = getenv("NATIVE_METAL_DISABLE_A750_FB_VSC");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        static const bool sDisableA750IndirectVsc = []() {
                            const char *e = getenv("NATIVE_METAL_DISABLE_A750_INDIRECT_VSC");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        NmA740VscPlan vsc_plan{};
                        const bool vsc_bo_ready =
                            !hw_vsc_disabled(limits.chip_id) &&
                            limits.vsc_bo_va != 0ULL &&
                            limits.vsc_bo_bytes >= vsc_min_bo_bytes;
                        // CP_DRAW_INDIRECT_MULTI already emits VIS_CULL(USE_VISIBILITY) matching Turnip,
                        // so multi-tile GMEM passes with indirect draws (e.g. GPU-culled G-buffers)
                        // use HW VSC binning + tile culling cleanly instead of replaying every draw per tile.
                        const bool vsc_indirect_ok =
                            !pass_has_indirect_draw ||
                            (!sDisableA750IndirectVsc && (vsc_chip_is_a750 || sA740IndirectVsc));
                        const bool vsc_tile_draw_fit =
                            vsc_indirect_ok &&
                            pass_draw_count <= vsc_max_draws_limit(limits.chip_id) &&
                            ((gmem_active_tiles >= 3u && pass_draw_count >= 4u) ||
                             (gmem_active_tiles == 2u && pass_draw_count >= 8u));
                        const bool vsc_fb_allowed =
                            !is_fb_fetch_pass || (!sDisableA750FbVsc && (vsc_chip_is_a750 || sA740FbVsc));
                        const bool vsc_pipes_ok = vsc_bo_ready && gmem_budget.use_ib2 &&
                            !body_batch.words.empty() && vsc_fb_allowed &&
                            vsc_tile_draw_fit && plan_gmem_vsc_pipes(plan, vsc_plan, limits.vsc_bo_bytes, limits.chip_id);
                        const bool vsc_eligible_base = vsc_pipes_ok;

                        // Pre-VSC FB-fetch cost guard (`nm04a`): without HW VSC tile-visibility
                        // culling (`nm04b`), high-tile (>4 tiles) multi-draw / multi-barrier FB-fetch
                        // passes replay every draw & WFI across every tile. With HW VSC active on A750,
                        // keep multi-MRT / depth / cleared 3D deferred subpasses in on-chip 3 MiB GMEM!
                        bool fb_fetch_pre_vsc_demote = false;
                        if (is_fb_fetch_pass) {
                            atomic_update_max(g_fb_guard_max_tiles, gmem_active_tiles);
                            atomic_update_max(g_fb_guard_max_draws, pass_draw_count);
                            atomic_update_max(g_fb_guard_max_barriers, fb_fetch_barrier_count);
                            bool fb_persistent_1x_ok = false;
                            if (limits.chip_id == NM_ADRENO740_CHIP_ID &&
                                a740_prefer_sysmem_1x_active(limits.lrz_tracker != nullptr) &&
                                (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                                gmem_active_tiles > 1u) {
                                bool any_pc = false, any_tc = false, memless_ds = false;
                                for (uint32_t k = 0; k < rp.color_count; ++k) {
                                    const auto &att = rp.colors[k];
                                    if (att.pixel_format == NM_FMT_NONE) continue;
                                    const bool has_io = (att.load_action == NM_LOAD_ACTION_LOAD) ||
                                                        (att.store_action == NM_STORE_ACTION_STORE);
                                    if (!has_io) any_tc = true;
                                    if (has_io && att.va != 0ULL) any_pc = true;
                                }
                                if (rp.has_depth_stencil && rp.depth_stencil.va == 0ULL) {
                                    memless_ds = true;
                                }
                                fb_persistent_1x_ok = any_pc && !any_tc && !memless_ds;
                            }
                            bool fb_has_loaded_color = false;
                            for (uint32_t k = 0; k < rp.color_count; ++k) {
                                if (rp.colors[k].pixel_format != NM_FMT_NONE &&
                                    rp.colors[k].load_action == NM_LOAD_ACTION_LOAD &&
                                    rp.colors[k].store_action == NM_STORE_ACTION_STORE) {
                                    fb_has_loaded_color = true;
                                    break;
                                }
                            }
                            const uint64_t fb_rp_pixels =
                                static_cast<uint64_t>(rp.render_width) *
                                static_cast<uint64_t>(rp.render_height);
                            static const bool sDisableA750LinearFbGmem = []() {
                                const char *e = getenv("NATIVE_METAL_DISABLE_A750_LINEAR_FB_GMEM");
                                return e && e[0] != '\0' && e[0] != '0';
                            }();
                            // Adreno 750 (3 MiB GMEM / 3 MiB CCU / 8 MiB LLCC):
                            // - Sparse Load+Store FB-fetch passes run faster in SYSMEM because
                            //   SYSMEM only shades the drawn pixels without full-surface tile load/store.
                            // - HOWEVER, large (>=1.5M px) overlapping FB-fetch passes on full-screen
                            //   WindowServer LINEAR or UBWC_4 scanout/glass surfaces (e.g. 3000x2120 /
                            //   2600x1790 / 1914x1380 with 2-8 overlapping glass/backdrop draws) overflow
                            //   both 3 MiB Color CCU and 8 MiB LLCC on every mid-pass CCU_CLEAN_COLOR +
                            //   UCHE invalidate + FB-fetch read, burning 3.2-5.8 ms (84-96 MB DRAM read)
                            //   in SYSMEM! Adaptively promoting heavy (>=1.2 ms) passes into on-chip
                            //   3 MiB GMEM runs all intra-pass FB-fetch draws in SRAM with zero
                            //   CCU_CLEAN_COLOR (hardware SUBPASS_FENCE) and only 1x compressed tile
                            //   load + 1x compressed tile store (~3-5x less DRAM bandwidth).
                            // Direct deterministic A750 GMEM keep for compact (<=4 tile, e.g. 1282x936
                            // Spotlight 2-tile UBWC4) multi-barrier FB-fetch passes: on A750 GMEM
                            // uses hardware CP_EVENT_WRITE7(SUBPASS_FENCE) (0x35) with ZERO
                            // CCU_CLEAN_COLOR, ZERO full-L2 CACHE_INVALIDATE7, and ZERO WFI, whereas
                            // SYSMEM emits CCU_CLEAN_COLOR + CACHE_INVALIDATE7 + WMW + WFI on every
                            // intra-pass FB barrier (52% non-execution stall + 2.5 MB DRAM readback).
                            // Leaves 1-draw sparse passes and 1-barrier ALU-bound passes in SYSMEM.
                            const bool a750_multi_barrier_fb_keep_gmem =
                                !sDisableA750LinearFbGmem &&
                                (limits.chip_id == NM_ADRENO750_CHIP_ID) &&
                                ((rp.sample_count ? rp.sample_count : 1u) == 1u) &&
                                !rp.has_depth_stencil &&
                                (rp.color_count == 1u) &&
                                (rp.colors[0].layout == NM_LAYOUT_UBWC_4 ||
                                 rp.colors[0].layout == NM_LAYOUT_TILED_6_3 ||
                                 rp.colors[0].layout == NM_LAYOUT_LINEAR) &&
                                fb_has_loaded_color &&
                                !has_general_midpass_barrier &&
                                (nm_a740_gmem_color_store_uses_cp_blit(
                                     &rp.colors[0], 1u, rp.render_width, rp.render_height) == 0) &&
                                (gmem_active_tiles <= 4u) &&
                                (fb_fetch_barrier_count >= 3u ||
                                 (fb_fetch_barrier_count >= 2u && pass_draw_count >= 6u));
                            // Adaptive promotion for larger (>=1.5M px, e.g. 3000x2120) or compact
                            // (>=500K px, matching a750_large_loaded_fb_demote, with >=2 FB barriers)
                            // Load+Store FB-fetch passes on LINEAR/UBWC_4/TILED_6_3 surfaces.
                            // Bit 0 of `sig` selects the promote threshold in LinearFbAdaptTracker
                            // (1 -> 350 us for compact 500K..1.5M px multi-barrier, 0 -> 1200 us >=1.5M px).
                            const bool a750_linear_fb_candidate =
                                !sDisableA750LinearFbGmem &&
                                !a750_multi_barrier_fb_keep_gmem &&
                                (limits.chip_id == NM_ADRENO750_CHIP_ID) &&
                                ((rp.sample_count ? rp.sample_count : 1u) == 1u) &&
                                !rp.has_depth_stencil &&
                                (rp.color_count == 1u) &&
                                (rp.colors[0].layout == NM_LAYOUT_LINEAR ||
                                 rp.colors[0].layout == NM_LAYOUT_UBWC_4 ||
                                 rp.colors[0].layout == NM_LAYOUT_TILED_6_3) &&
                                fb_has_loaded_color &&
                                ((fb_rp_pixels >= 1500000ULL && fb_fetch_barrier_count >= 1u) ||
                                 (fb_rp_pixels >= 500000ULL && fb_fetch_barrier_count >= 2u)) &&
                                (gmem_active_tiles <= 24u) &&
                                (pass_draw_count <= 64u);
                            bool a750_linear_heavy_fb_keep_gmem = a750_multi_barrier_fb_keep_gmem;
                            if (a750_linear_fb_candidate) {
                                g_fb_adapt_active_any.store(1u, std::memory_order_relaxed);
                                t_fb_adapt.saw_candidate = 1u;
                                const uint64_t key_fs = merged.first_fb_fs_va ? merged.first_fb_fs_va : merged.first_fs_va;
                                uint64_t sig = 14695981039346656037ULL;
                                auto mix64 = [&](uint64_t v) {
                                    sig ^= v;
                                    sig *= 1099511628211ULL;
                                };
                                mix64((static_cast<uint64_t>(rp.render_width) << 32u) | rp.render_height);
                                mix64(key_fs);
                                mix64(gmem_fb_fetch_mask);
                                const bool compact_multi_bar = (fb_rp_pixels < 1500000ULL);
                                sig = (sig & ~1ULL) | (compact_multi_bar ? 1ULL : 0ULL);
                                if (sig == 0ULL) sig = 2ULL;
                                if (fb_adapt_has_sig(t_fb_adapt.promote_sigs, t_fb_adapt.promote_count, sig)) {
                                    a750_linear_heavy_fb_keep_gmem = true;
                                } else {
                                    pending_fb_probe_sig = sig;
                                }
                            }
                            // Keep multi-MRT / depth-attached FB-fetch passes in GMEM+VSC+LRZ
                            // (in SYSMEM, every intra-pass FB-fetch barrier flushes CCU to DRAM across
                            // the full surface, turning 35-79 draw passes into 35-73ms!).
                            const bool vsc_fb_keep_gmem =
                                !sDisableA750FbVsc &&
                                vsc_pipes_ok &&
                                !has_general_midpass_barrier &&
                                (rp.has_depth_stencil || rp.color_count >= 2u || !fb_has_loaded_color);
                            const bool a750_large_loaded_fb_demote =
                                !a750_linear_heavy_fb_keep_gmem &&
                                !vsc_fb_keep_gmem &&
                                (limits.chip_id == NM_ADRENO750_CHIP_ID) &&
                                ((rp.sample_count ? rp.sample_count : 1u) == 1u) &&
                                !rp.has_depth_stencil &&
                                fb_has_loaded_color &&
                                (gmem_active_tiles >= 2u || fb_rp_pixels >= 500000ULL);
                            if (!pre_vsc_fb_guard_disabled() &&
                                !a750_linear_heavy_fb_keep_gmem &&
                                !vsc_fb_keep_gmem &&
                                (fb_persistent_1x_ok ||
                                 a750_large_loaded_fb_demote ||
                                 (gmem_active_tiles > 4u &&
                                  (pass_draw_count >= 4u ||
                                   fb_fetch_barrier_count >= 2u ||
                                   static_cast<uint64_t>(fb_fetch_barrier_count) * gmem_active_tiles > 12ULL)))) {
                                fb_fetch_pre_vsc_demote = true;
                            }
                        }
                        // SB6_FS_TEX reload points: when the body binds framebuffer-fetch pipelines,
                        // split it right after each such bind and emit the load from IB1 between the
                        // pieces on every tile (SS6_INDIRECT descriptor patches can only target IB1,
                        // so the load cannot sit inside an IB2 body). Pieces of more than 8 dwords
                        // still go to IB2 on multi-tile passes, like the unsplit body.
                        uint64_t sds_pool_ib2_dw = 0ULL;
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
                            const bool has_sds_patches = !body_sds_ctx.patches.empty();
                            std::vector<GmemBodyChunk> chunks;
                            uint32_t cursor = 0u;
                            auto add_chunk = [&](uint32_t end, bool load_after) {
                                GmemBodyChunk ch{};
                                ch.start = cursor;
                                ch.count = end - cursor;
                                ch.use_ib2 = allow_ib2 && ch.count <= 0xFFFFFu &&
                                             (ch.count > 8u || (has_sds_patches && ch.count > 0u));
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
                        static const bool sDisableInlineIb2FbLoad = []() {
                            const char *e = getenv("NATIVE_METAL_DISABLE_INLINE_FB_LOAD");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        // Account for the per-tile OPT-NM1 flush + SB6_FS_TEX load(s) and the 64B-aligned
                        // descriptor block in the IB2 tail.
                        auto add_gmem_fb_fetch_budget = [&](GmemBudget &b, uint64_t fb_desc_dw) {
                            const uint64_t tiles = static_cast<uint64_t>(gmem_active_tiles);
                            if (body_fb_load_offsets.empty()) {
                                // One load at tile begin (FB-fetch barrier without FB-fetch pipelines):
                                // flush + load ~24 dw/tile.
                                b.ib1_words += tiles * 24ULL;
                                b.ib2_words = ((b.ib2_words + 15ULL) & ~15ULL) + fb_desc_dw;
                            } else if (!sDisableInlineIb2FbLoad && b.use_ib2 &&
                                       static_cast<uint64_t>(body_batch.words.size()) +
                                           static_cast<uint64_t>(body_fb_load_offsets.size()) * 4ULL <= 0xFFFFFu) {
                                // Zero-split inline IB2 FB-load: splice 4-dw CP_LOAD_STATE6_FRAG(SB6_FS_TEX)
                                // directly into the single body IB2 block (1 IB2 call/tile instead of N+1).
                                const uint64_t merged_dw =
                                    static_cast<uint64_t>(body_batch.words.size()) +
                                    static_cast<uint64_t>(body_fb_load_offsets.size()) * 4ULL;
                                b.ib1_words += tiles * 8ULL;
                                b.ib2_words = ((merged_dw + 15ULL) & ~15ULL) + fb_desc_dw + 16ULL;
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
                        // Hardware VSC diagnostics (`vsc_plan` / `vsc_pipes_ok` computed above).
                        if (log_vsc_enabled()) {
                            const uint64_t dg = g_vsc_diag_total_gmem.fetch_add(1u, std::memory_order_relaxed) + 1u;
                            if (!vsc_bo_ready) g_vsc_diag_no_bo.fetch_add(1u, std::memory_order_relaxed);
                            else if (gmem_active_tiles <= 1u) g_vsc_diag_tile1.fetch_add(1u, std::memory_order_relaxed);
                            else if (!gmem_budget.use_ib2) g_vsc_diag_no_ib2.fetch_add(1u, std::memory_order_relaxed);
                            else if (!vsc_fb_allowed) g_vsc_diag_fb_fetch.fetch_add(1u, std::memory_order_relaxed);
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

                        static const uint32_t sGmemMaxTilesNoVsc = []() -> uint32_t {
                            const char *e = getenv("NATIVE_METAL_GMEM_MAX_TILES_NO_VSC");
                            return (e && e[0] != '\0') ? static_cast<uint32_t>(strtoul(e, nullptr, 10)) : 0u;
                        }();
                        bool post_a740_gmem_clear_ubwc = false;
                        if (limits.chip_id == NM_ADRENO740_CHIP_ID &&
                            a740_gmem_clear_ubwc_enabled() &&
                            !preferGmem1x &&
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
                        if (!preferGmem1x &&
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
                            if (rp.has_depth_stencil) {
                                if (rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD) {
                                    post_any_load = true;
                                }
                                if (rp.depth_stencil.load_action == NM_LOAD_ACTION_CLEAR) {
                                    post_any_clear = true;
                                }
                            }
                            all_persistent_tiled63_1x = any_att && ok && (gmem_active_tiles > 1u);
                            if (all_persistent_tiled63_1x &&
                                ((vsc_eligible_base && vsc_gmem_tiled_1x_enabled() && pass_draw_count >= 4u) ||
                                 (limits.chip_id == NM_ADRENO740_CHIP_ID && a740_vsc_promote_enabled() &&
                                  vsc_eligible_base && !post_any_load &&
                                  pass_draw_count >= a740_vsc_promote_min_draws()) ||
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
                        if (!preferGmem1x && (rp.sample_count ? rp.sample_count : 1u) == 1u && !is_fb_fetch_pass) {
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
                            !preferGmem1x && (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass && (gmem_active_tiles > 4u) &&
                            post_any_persistent_color && !post_has_transient_color &&
                            post_has_transient_ds_backed && !post_has_memoryless_ds &&
                            (pass_draw_count >= 32u);
                        const bool a740_vsc_promote_ok =
                            vsc_eligible_base &&
                            ((a740_vsc_promote_enabled() &&
                              !post_any_linear_color &&
                              (pass_draw_count >= a740_vsc_promote_min_draws())) ||
                             turnip_bandwidth_prefers_gmem(rp, pass_draw_count));
                        const bool a740_linear_mrt_ls_demote =
                            !tuned_gmem && limits.chip_id == NM_ADRENO740_CHIP_ID &&
                            a740_demote_linear_mrt_ls_enabled() &&
                            !preferGmem1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass &&
                            (gmem_active_tiles > 1u) &&
                            (post_linear_ls_mrts >= 2u) &&
                            (pass_draw_count < 32u);
                        const uint32_t post_color_tile_limit =
                            a740_prefer_sysmem_1x_active(limits.lrz_tracker != nullptr) ? 1u : 4u;
                        const bool a740_high_tile_color_demote =
                            !tuned_gmem && limits.chip_id == NM_ADRENO740_CHIP_ID &&
                            !post_a740_gmem_clear_ubwc &&
                            !a740_vsc_promote_ok &&
                            !preferGmem1x &&
                            (rp.sample_count ? rp.sample_count : 1u) == 1u &&
                            !is_fb_fetch_pass &&
                            (gmem_active_tiles > post_color_tile_limit) &&
                            (pass_draw_count >= 1u) &&
                            post_any_persistent_color &&
                            !post_has_transient_color &&
                            !post_has_memoryless_ds;
                        const bool base_high_tile_demote =
                            !tuned_gmem && !post_a740_gmem_clear_ubwc &&
                            (all_persistent_tiled63_1x ||
                             (!preferGmem1x && !vsc_eligible_base &&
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
                        static thread_local SegmentedBatch tls_gmem_bin_batch;
                        if (tls_gmem_bin_batch.words.capacity() > 262144u) {
                            std::vector<uint32_t>().swap(tls_gmem_bin_batch.words);
                        }
                        tls_gmem_bin_batch.words.clear();
                        SegmentedBatch &binning_body_batch = tls_gmem_bin_batch;
                        NmSysmemLrzState bin_lrz_result{};
                        if (use_hw_vsc) {
                            IbWriter bin_scratch(scratch_lim, std::move(tls_gmem_bin_batch));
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
                                auto saved_bin_dstat = bin_pstate.dstat;
                                bin_pstate = PassInnerState{};
                                bin_pstate.dstat = saved_bin_dstat;
                                bin_pstate.rt_w = rp.render_width;
                                bin_pstate.rt_h = rp.render_height;
                                bin_pstate.ds_is_s8_only = gmem_pstate.ds_is_s8_only;
                                bin_pstate.has_depth_plane = gmem_pstate.has_depth_plane;
                                bin_pstate.has_stencil_plane = gmem_pstate.has_stencil_plane;
                                bin_pstate.color_count = rp.color_count;
                                bin_pstate.color_mask = pass_color_mask(rp);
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
                            if (bst == NM_EMIT_OK) bst = bin_scratch.finish(tls_gmem_bin_batch);
                            if (bst != NM_EMIT_OK || binning_body_batch.words.empty() ||
                                binning_body_batch.segments.size() != 1u ||
                                binning_body_batch.words.size() > 0xFFFFFu) {
                                use_hw_vsc = false;
                                binning_body_batch.words.clear();
                            } else {
                                log_prof_drawstat("VSC-BIN", rp.render_width, rp.render_height,
                                                  rp.color_count, gmem_active_tiles,
                                                  static_cast<uint32_t>(binning_body_batch.words.size()),
                                                  bin_pstate.dstat);
                            }
                        }
                        const uint64_t gmem_lrz_dw = gmem_lrz_eligible ? 48ULL : 0ULL;
                        const uint64_t vsc_bin_ib2_dw = use_hw_vsc
                            ? ((static_cast<uint64_t>(binning_body_batch.words.size()) + 15ULL) & ~15ULL)
                            : 0ULL;
                        const uint64_t vsc_overhead_dw = use_hw_vsc
                            ? (280ULL +
                               ((limits.chip_id != NM_ADRENO750_CHIP_ID)
                                    ? 18ULL * static_cast<uint64_t>(vsc_plan.used_pipes)
                                    : 0ULL) +
                               tile_reset_dwords(tile_reset_mask) +
                               static_cast<uint64_t>(gmem_active_tiles) * 28ULL)
                            : 0ULL;
                        const uint64_t hoisted_fence_dw =
                            (gmem_hoisted_wait_fence ? 72ULL : 0ULL) +
                            (gmem_hoisted_signal_fence ? 24ULL : 0ULL);
                        const uint64_t oq_gmem_dw = cur_pass_oq.slots.empty()
                            ? 0ULL
                            : (static_cast<uint64_t>(cur_pass_oq.extra_host_dwords()) +
                               6ULL * static_cast<uint64_t>(gmem_active_tiles));

                        // Per-Draw CP_SET_DRAW_STATE Outlining for HW-VSC GMEM passes (group ids 0..31, the
                        // max_draw_states limit of Adreno 740):
                        // Outlines per-draw VFD/constants/bindless/UBO/depth-stencil/FS-prefetch into
                        // SDS groups (1..27) so CP skips executing state loads for VSC-culled draws
                        // across every tile instead of re-executing HLSQ/VFD loads for invisible geometry.
                        static thread_local SegmentedBatch tls_gmem_sds_body_batch;
                        if (tls_gmem_sds_body_batch.words.capacity() > 262144u) {
                            std::vector<uint32_t>().swap(tls_gmem_sds_body_batch.words);
                        }
                        tls_gmem_sds_body_batch.words.clear();
                        static const bool sLogPerDrawSds = []() {
                            const char *e = getenv("NATIVE_METAL_LOG_SDS");
                            return e && e[0] != '\0' && e[0] != '0';
                        }();
                        if (body_recorded_with_sds) {
                            const uint64_t pool_dw =
                                (static_cast<uint64_t>(body_sds_ctx.pool.size()) + 15ULL) & ~15ULL;
                            const uint64_t sds_total_dw =
                                gmem_budget.combined_words + pool_dw + 72ULL + hoisted_fence_dw +
                                vsc_overhead_dw + vsc_bin_ib2_dw + oq_gmem_dw + gmem_lrz_dw;
                            const bool accept_direct_sds =
                                use_hw_vsc && gmem_budget.use_ib2 &&
                                gmem_active_tiles >= 4u && pass_draw_count >= 16u &&
                                fused_spans.size() == 1u &&
                                body_batch.words.size() > 8u && body_batch.words.size() <= 0xFFFFFu &&
                                sds_total_dw <= UINT32_MAX && sds_total_dw <= limits.max_dwords_per_ib;
                            if (accept_direct_sds) {
                                sds_pool_ib2_dw = pool_dw;
                                log_prof_drawstat("GMEM-SDS", rp.render_width, rp.render_height,
                                                  rp.color_count, gmem_active_tiles,
                                                  static_cast<uint32_t>(body_batch.words.size()),
                                                  gmem_pstate.dstat);
                            } else {
                                body_sds_ctx.pool.clear();
                                body_sds_ctx.patches.clear();
                                if (!fb_fetch_pre_vsc_demote && !high_tile_pre_vsc_demote &&
                                    !has_general_midpass_barrier && !fb_fetch_gmem_unsupported) {
                                    st = record_gmem_body_pass1(false);
                                    if (st != NM_EMIT_OK) return st;
                                    gmem_budget = compute_gmem_budget(
                                        rp, plan, gmem_active_tiles, preamble_batch.words.size(),
                                        body_batch.words.size(), tile_reset_mask);
                                    if (gmem_fb_tex_count > 0u) {
                                        add_gmem_fb_fetch_budget(gmem_budget, gmem_fb_desc_words.size());
                                    }
                                }
                            }
                            if (sLogPerDrawSds) {
                                static std::atomic<uint32_t> s_sds_log_cnt{0u};
                                const uint32_t n = s_sds_log_cnt.fetch_add(1u, std::memory_order_relaxed);
                                if (n < 30u || (n % 200u) == 0u) {
                                    std::fprintf(stderr,
                                        "[NM-SDS] %ux%u mrt=%u tiles=%u draws=%u fused=%zu direct=1 acc=%d abort=%d patches=%zu pool=%zu body=%zu tot=%llu/%u\n",
                                        rp.render_width, rp.render_height, rp.color_count, gmem_active_tiles,
                                        pass_draw_count, fused_spans.size(), accept_direct_sds ? 1 : 0,
                                        body_sds_ctx.aborted ? 1 : 0, body_sds_ctx.patches.size(),
                                        body_sds_ctx.pool.size(), body_batch.words.size(),
                                        static_cast<unsigned long long>(sds_total_dw), limits.max_dwords_per_ib);
                                }
                            }
                        } else if (sds_chip_ok && !sDisablePerDrawSds &&
                            use_hw_vsc &&
                            gmem_budget.use_ib2 &&
                            gmem_active_tiles >= 4u &&
                            pass_draw_count >= 16u) {
                            body_sds_ctx.reset_pass(pass_id, limits.chip_id);
                            body_sds_ctx.pool.reserve(body_batch.words.size());
                            body_sds_ctx.patches.reserve(pass_draw_count * 4u);
                            IbWriter sds_scratch(scratch_lim, std::move(tls_gmem_sds_body_batch));
                            NmEmitStatus sst = sds_scratch.ensure_budget(
                                scratch_lim.max_dwords_per_ib > 16u ? (scratch_lim.max_dwords_per_ib - 16u) : 0u,
                                0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
                            if (sst == NM_EMIT_OK) sst = sds_scratch.begin_pass(pass_id, true);
                            std::vector<uint32_t> sds_fb_load_offsets;
                            PassInnerState sds_pstate{};
                            for (size_t si = 0u; sst == NM_EMIT_OK && !body_sds_ctx.aborted && si < fused_spans.size(); ++si) {
                                if (si > 0u) {
                                    if (sds_pstate.oq_hw_open && sds_pstate.oq_slot_idx >= 0) {
                                        const uint64_t close_va = limits.oq_scratch_va +
                                            static_cast<uint64_t>(sds_pstate.oq_slot_idx) * 32ULL;
                                        sst = emit_oq_end(sds_scratch, close_va);
                                        sds_pstate.oq_hw_open = false;
                                    }
                                    if (sst == NM_EMIT_OK) {
                                        sst = emit_metal_default_dynamic_state(
                                            sds_scratch, rp.render_width, rp.render_height);
                                    }
                                    if (sst == NM_EMIT_OK) {
                                        sst = sds_scratch.emit_disable_all_draw_states();
                                    }
                                    if (sst == NM_EMIT_OK && gmem_lrz_eligible) {
                                        sst = sds_scratch.emit_reg32(GRAS_LRZ_CNTL(A7XX, .enable = false));
                                        if (sst == NM_EMIT_OK) {
                                            sst = sds_scratch.emit_reg32(A6XX_RB_LRZ_CNTL(.enable = false));
                                        }
                                    }
                                    body_sds_ctx.reset_for_seam();
                                }
                                auto saved_sds_dstat = sds_pstate.dstat;
                                sds_pstate = PassInnerState{};
                                sds_pstate.dstat = saved_sds_dstat;
                                sds_pstate.rt_w = rp.render_width;
                                sds_pstate.rt_h = rp.render_height;
                                sds_pstate.ds_is_s8_only = gmem_pstate.ds_is_s8_only;
                                sds_pstate.has_depth_plane = gmem_pstate.has_depth_plane;
                                sds_pstate.has_stencil_plane = gmem_pstate.has_stencil_plane;
                                sds_pstate.color_count = rp.color_count;
                                sds_pstate.color_mask = pass_color_mask(rp);
                                sds_pstate.fb_load_offsets = &sds_fb_load_offsets;
                                sds_pstate.per_draw_sds = &body_sds_ctx;
                                if (gmem_lrz_eligible && si == 0u) {
                                    sds_pstate.lrz.active = true;
                                    sds_pstate.lrz.valid = true;
                                    sds_pstate.lrz.dirty = true;
                                    sds_pstate.lrz.disable_write_for_rp = (plan.total_tiles >= 2u);
                                    sds_pstate.lrz.prev_dir = gmem_lrz_init_prev_dir;
                                }
                                if (!gmem_oq_slots.empty() && si == 0u) {
                                    sds_pstate.oq_vis_buf_va = cur_pass_oq.vis_buf_va;
                                    sds_pstate.oq_vis_buf_size = cur_pass_oq.vis_buf_size;
                                    sds_pstate.oq_scratch_va = limits.oq_scratch_va;
                                    sds_pstate.oq_slots = &gmem_oq_slots;
                                }
                                for (uint32_t j = fused_spans[si].first + 1u;
                                     sst == NM_EMIT_OK && !body_sds_ctx.aborted && j < fused_spans[si].second; ++j) {
                                    const uint16_t op = commands[j].opcode;
                                    if (si == 0u && op == NM_CMD_WAIT_FENCE && commands[j].inline_args[0] == 0ULL &&
                                        j < first_work_ci) {
                                        continue;
                                    }
                                    if (si == 0u && op == NM_CMD_SIGNAL_FENCE && commands[j].inline_args[0] == 0ULL &&
                                        j > last_work_ci) {
                                        continue;
                                    }
                                    sst = emit_render_pass_inner_cmd(sds_scratch, j, true, sds_pstate);
                                }
                            }
                            if (sst == NM_EMIT_OK && !body_sds_ctx.aborted &&
                                sds_pstate.oq_hw_open && sds_pstate.oq_slot_idx >= 0) {
                                const uint64_t close_va = limits.oq_scratch_va +
                                    static_cast<uint64_t>(sds_pstate.oq_slot_idx) * 32ULL;
                                sst = emit_oq_end(sds_scratch, close_va);
                                sds_pstate.oq_hw_open = false;
                            }
                            if (sst == NM_EMIT_OK && !body_sds_ctx.aborted) sst = sds_scratch.end_pass(pass_id);
                            if (sst == NM_EMIT_OK && !body_sds_ctx.aborted) sst = sds_scratch.finish(tls_gmem_sds_body_batch);
                            bool accepted_sds = false;
                            uint64_t sds_total_dw = 0ULL;
                            if (sst == NM_EMIT_OK &&
                                !body_sds_ctx.aborted &&
                                !body_sds_ctx.patches.empty() &&
                                !body_sds_ctx.pool.empty() &&
                                body_sds_ctx.pool.size() <= 0xFFFFFu &&
                                tls_gmem_sds_body_batch.words.size() > 8u &&
                                tls_gmem_sds_body_batch.words.size() <= 0xFFFFFu) {
                                // Swap temporarily (O(1)) to evaluate exact split_body_at_fb_loads + budget.
                                body_batch.words.swap(tls_gmem_sds_body_batch.words);
                                body_fb_load_offsets.swap(sds_fb_load_offsets);
                                GmemBudget sds_budget = compute_gmem_budget(
                                    rp, plan, gmem_active_tiles, preamble_batch.words.size(),
                                    body_batch.words.size(), tile_reset_mask);
                                if (gmem_fb_tex_count > 0u) {
                                    add_gmem_fb_fetch_budget(sds_budget, gmem_fb_desc_words.size());
                                }
                                const uint64_t pool_dw = (static_cast<uint64_t>(body_sds_ctx.pool.size()) + 15ULL) & ~15ULL;
                                const uint64_t total_dw =
                                    sds_budget.combined_words + pool_dw + 72ULL + hoisted_fence_dw +
                                    vsc_overhead_dw + vsc_bin_ib2_dw + oq_gmem_dw + gmem_lrz_dw;
                                sds_total_dw = total_dw;
                                if (sds_budget.use_ib2 && total_dw <= UINT32_MAX && total_dw <= limits.max_dwords_per_ib) {
                                    gmem_budget = sds_budget;
                                    sds_pool_ib2_dw = pool_dw;
                                    sds_pstate.fb_load_offsets = nullptr;
                                    sds_pstate.per_draw_sds = nullptr;
                                    gmem_pstate = sds_pstate;
                                    accepted_sds = true;
                                    log_prof_drawstat("GMEM-SDS", rp.render_width, rp.render_height,
                                                      rp.color_count, gmem_active_tiles,
                                                      static_cast<uint32_t>(body_batch.words.size()),
                                                      gmem_pstate.dstat);
                                } else {
                                    body_batch.words.swap(tls_gmem_sds_body_batch.words);
                                    body_fb_load_offsets.swap(sds_fb_load_offsets);
                                }
                            }
                            if (sLogPerDrawSds) {
                                static std::atomic<uint32_t> s_sds_log_cnt{0u};
                                const uint32_t n = s_sds_log_cnt.fetch_add(1u, std::memory_order_relaxed);
                                if (n < 30u || (n % 200u) == 0u) {
                                    std::fprintf(stderr,
                                        "[NM-SDS] %ux%u mrt=%u tiles=%u draws=%u fused=%zu acc=%d abort=%d patches=%zu pool=%zu body=%zu tot=%llu/%u\n",
                                        rp.render_width, rp.render_height, rp.color_count, gmem_active_tiles,
                                        pass_draw_count, fused_spans.size(), accepted_sds ? 1 : 0,
                                        body_sds_ctx.aborted ? 1 : 0, body_sds_ctx.patches.size(),
                                        body_sds_ctx.pool.size(), body_batch.words.size(),
                                        static_cast<unsigned long long>(sds_total_dw), limits.max_dwords_per_ib);
                                }
                            }
                            if (!accepted_sds) {
                                body_sds_ctx.pool.clear();
                                body_sds_ctx.patches.clear();
                            }
                        }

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
                        } else if (plan.total_tiles > 1u && merged.unsafe_multitile_gmem) {
                            if (log_vsc_enabled()) g_vsc_diag_unsafe_mt.fetch_add(1u, std::memory_order_relaxed);
                            if (can_fallback_to_sysmem(rp)) {
                                fallback_sysmem = true;
                            } else {
                                return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                            }
                        } else if (gmem_budget.combined_words + sds_pool_ib2_dw + 74ULL + hoisted_fence_dw + vsc_overhead_dw + vsc_bin_ib2_dw + oq_gmem_dw + gmem_lrz_dw > UINT32_MAX ||
                                   gmem_budget.combined_words + sds_pool_ib2_dw + 74ULL + hoisted_fence_dw + vsc_overhead_dw + vsc_bin_ib2_dw + oq_gmem_dw + gmem_lrz_dw > limits.max_dwords_per_ib) {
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
                                if (limits.skip_reloc_tables) return 0u;
                                uint32_t unseen = 0u;
                                for (const auto &ub : unique_bos.items) {
                                    if (!writer.has_bo_ref(ub)) unseen += 1u;
                                }
                                return unseen;
                            };
                            const uint64_t prof_subtile_dw =
                                (prof_is_armed() && !body_fb_load_offsets.empty() && gmem_active_tiles >= 16u) ? 64ULL : 0ULL;
                            const uint32_t req_ib1 = static_cast<uint32_t>(
                                gmem_budget.ib1_words + 74ULL + hoisted_fence_dw + vsc_overhead_dw + oq_gmem_dw + gmem_lrz_dw + prof_subtile_dw);
                            const uint32_t req_ib2 = static_cast<uint32_t>(
                                gmem_budget.ib2_words + sds_pool_ib2_dw + vsc_bin_ib2_dw);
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
                            bool gmem_any_uav_writes = pass_has_uav_writes;
                            for (size_t fi = 1u; !gmem_any_uav_writes && fi < fused_spans.size(); ++fi) {
                                const uint32_t f_ci = fused_spans[fi].first;
                                if (f_ci < hdr.command_count && commands[f_ci].opcode == NM_CMD_BEGIN_PASS &&
                                    (commands[f_ci].inline_args[2] & NM_BEGIN_PASS_FLAG_HAS_UAV_WRITES) != 0ULL) {
                                    gmem_any_uav_writes = true;
                                }
                            }
                            writer.set_pass_dirty_profile(rp.color_count > 0u, rp.has_depth_stencil != 0u, gmem_any_uav_writes);
                            if (!limits.skip_reloc_tables) {
                                for (const auto &sp : fused_spans) {
                                    for (uint32_t j = sp.first; j <= sp.second; ++j) {
                                        st = attach_refs_for(j);
                                        if (st != NM_EMIT_OK) return st;
                                    }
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
                                if (writer.concurrent_bin_active()) {
                                    st = writer.emit_a750_bv_wait_for_br(false);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            }
                            st = rp_tune_begin(writer, 1u);
                            if (st != NM_EMIT_OK) return st;
                            uint32_t prof_gmem_start = UINT32_MAX;
                            if (prof_is_armed()) {
                                st = emit_prof_ts(writer, prof_gmem_start);
                                if (st != NM_EMIT_OK) return st;
                            }
                            const bool run_hw_vsc = use_hw_vsc &&
                                                    gmem_budget.use_ib2 && static_cast<uint32_t>(body_batch.words.size()) > 0u &&
                                                    !binning_body_batch.words.empty();
                            const bool cb_pass = run_hw_vsc && writer.concurrent_bin_active();
                            if (cb_pass && gmem_lrz_eligible && gmem_lrz_is_reuse) {
                                // Cross-pass LRZ reuse: wait for prior BR pass to finish writing & flushing LRZ
                                // before BV reads the reused LRZ slot during concurrent binning.
                                st = writer.emit_a750_bv_wait_for_br(false);
                                if (st != NM_EMIT_OK) return st;
                            }
                            // On A740 a framebuffer read can depend on an earlier primitive
                            // in this draw even without a declared raster-order group.
                            // Leave ordinary geometry and single-primitive fetch passes alone.
                            const bool gmem_fb_order = raster_order_feedback ||
                                (writer.chip_id() == NM_ADRENO740_CHIP_ID && merged.fb_overlap);
                            st = emit_gmem_pass_preamble(writer, rp, plan, gmem_fb_order, gmem_ccu_active,
                                                         sep_stencil_ptr, cb_pass);
                            if (st != NM_EMIT_OK) return st;
                            gmem_ccu_active = true;

                            const bool gmem_has_oq = !cur_pass_oq.slots.empty();
                            const bool has_body_fb_loads =
                                gmem_fb_tex_count > 0u && !body_fb_load_offsets.empty();
                            const bool inline_ib2_fb_load =
                                !sDisableInlineIb2FbLoad &&
                                has_body_fb_loads &&
                                gmem_budget.use_ib2 &&
                                (static_cast<uint64_t>(body_batch.words.size()) +
                                     static_cast<uint64_t>(body_fb_load_offsets.size()) * 9ULL <= 0xFFFFFu);
                            const bool split_body_for_fb_load =
                                has_body_fb_loads && !inline_ib2_fb_load;
                            // v273: When subpass 0 has ZERO framebuffer-fetch draws and an explicit
                            // FB-fetch barrier precedes the first FB-fetch draw (e.g. deferred
                            // G-buffer + lighting passes in WLE/SNL), defer CCU_RESOLVE_CLEAN +
                            // UCHE invalidate + WFI from emit_gmem_tile_begin into the mid-pass
                            // emit_a740_gmem_fb_fetch_barrier(). This restores full concurrent tile
                            // resolve/unresolve overlap (CONCURRENT_RESOLVE_MODE_2) across tiles!
                            static const bool sDisableDeferFbTileSync = []() {
                                const char *e = getenv("NATIVE_METAL_NO_DEFER_FB_SYNC");
                                return e && e[0] != '\0' && e[0] != '0';
                            }();
                            const bool defer_fb_tile_begin_sync =
                                !sDisableDeferFbTileSync &&
                                has_body_fb_loads &&
                                has_fb_fetch_barrier &&
                                first_fb_draw_has_prior_barrier;

                            NmSysmemLrzState gmem_lrz_state{};
                            int32_t gmem_lrz_slot = -1;
                            if (gmem_lrz_eligible && limits.lrz_tracker) {
                                const auto &ds = rp.depth_stencil;
                                if (!gmem_lrz_is_reuse) {
                                    const uint64_t gmem_ds_key = ds_lrz_key(ds);
                                    int32_t chosen = -1;
                                    for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                        if (limits.lrz_tracker->slots[si].depth_va == gmem_ds_key) {
                                            if (!is_recent_lrz_slot(static_cast<int32_t>(si))) {
                                                chosen = static_cast<int32_t>(si);
                                            } else {
                                                // Avoid clearing an LRZ slot BR may still be reading in flight;
                                                // invalidate its stale entry and pick a distinct free slot!
                                                limits.lrz_tracker->slots[si].valid = 0u;
                                            }
                                            break;
                                        }
                                    }
                                    if (chosen < 0) {
                                        for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                            if (!limits.lrz_tracker->slots[si].valid &&
                                                !is_recent_lrz_slot(static_cast<int32_t>(si))) {
                                                chosen = static_cast<int32_t>(si);
                                                break;
                                            }
                                        }
                                    }
                                    if (chosen < 0) {
                                        uint64_t best_seq = UINT64_MAX;
                                        for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                            if (!is_recent_lrz_slot(static_cast<int32_t>(si)) &&
                                                limits.lrz_tracker->slots[si].last_use_seq < best_seq) {
                                                best_seq = limits.lrz_tracker->slots[si].last_use_seq;
                                                chosen = static_cast<int32_t>(si);
                                            }
                                        }
                                    }
                                    if (chosen < 0) chosen = 0;
                                    auto &slot = limits.lrz_tracker->slots[chosen];
                                    st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                               limits.lrz_tracker->slot_bytes, rp,
                                                               gmem_lrz_state, false, 0u, cb_pass);
                                    if (st != NM_EMIT_OK) return st;
                                    if (gmem_lrz_state.active) {
                                        slot.depth_va = gmem_ds_key;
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
                                        note_lrz_slot(chosen);
                                        const bool gmem_lrz_can_populate =
                                            run_hw_vsc || (plan.total_tiles == 1u);
                                        gmem_lrz_state.keep_for_next_pass =
                                            gmem_lrz_can_populate &&
                                            (fused_spans.size() == 1u) &&
                                            !sDisableCrossPassLrzGmem &&
                                            (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u &&
                                            (ds.store_action == NM_STORE_ACTION_STORE);
                                    } else {
                                        invalidate_lrz_va(gmem_ds_key);
                                    }
                                } else if (gmem_lrz_reuse_slot >= 0 &&
                                           static_cast<uint32_t>(gmem_lrz_reuse_slot) < lrz_active_slots &&
                                           static_cast<uint32_t>(gmem_lrz_reuse_slot) < NM_PM4_LRZ_MAX_SLOTS) {
                                    auto &slot = limits.lrz_tracker->slots[gmem_lrz_reuse_slot];
                                    st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                               limits.lrz_tracker->slot_bytes, rp,
                                                               gmem_lrz_state, true,
                                                               slot.clear_depth_bits, cb_pass);
                                    if (st != NM_EMIT_OK) return st;
                                    if (gmem_lrz_state.active) {
                                        gmem_lrz_slot = gmem_lrz_reuse_slot;
                                        gmem_lrz_state.tracker_slot = gmem_lrz_reuse_slot;
                                        gmem_lrz_state.prev_dir = slot.prev_dir;
                                        gmem_lrz_state.keep_for_next_pass = (ds.store_action == NM_STORE_ACTION_STORE);
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                        note_lrz_slot(gmem_lrz_reuse_slot);
                                    } else {
                                        slot.valid = 0u;
                                    }
                                }
                            } else if (rp.has_depth_stencil) {
                                invalidate_lrz_va(ds_lrz_key(rp.depth_stencil));
                            }

                            // G2-1 + OPT-NM1 + v293: Append IB2 body (whole, inline-FB-load spliced
                            // single IB2, or legacy split chunks) and optional SB6_FS_TEX descriptors
                            // strictly AFTER committing this pass to its final segment.
                            uint32_t ib2_word_offset = 0u;
                            uint32_t body_word_count = static_cast<uint32_t>(body_batch.words.size());
                            std::vector<GmemBodyChunk> body_chunks;
                            std::vector<uint32_t> inline_fb_va_word_indices;
                            if (inline_ib2_fb_load) {
                                // Emit exact 9-dword sequence matching IbWriter::emit_fs_tex_indirect_load:
                                //   [0..3] CP_LOAD_STATE6_FRAG(SB6_FS_TEX, SS6_INDIRECT, num_tex, va_lo, va_hi)
                                //   [4..6] PKT4(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, va_lo, va_hi)
                                //   [7..8] PKT4(REG_A6XX_SP_PS_TSIZE, num_tex)
                                std::vector<uint32_t> merged_body;
                                merged_body.reserve(body_word_count + body_fb_load_offsets.size() * 9u);
                                inline_fb_va_word_indices.reserve(body_fb_load_offsets.size() * 2u);
                                const uint32_t load_pkt7_hdr =
                                    pm4_pkt7_hdr(static_cast<uint8_t>(CP_LOAD_STATE6_FRAG), 3u);
                                const uint32_t load_state0 =
                                    CP_LOAD_STATE6_0_DST_OFF(0u) |
                                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                                    CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                                    CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
                                    CP_LOAD_STATE6_0_NUM_UNIT(gmem_fb_tex_count);
                                const uint32_t base_pkt4_hdr =
                                    pm4_pkt4_hdr(static_cast<uint16_t>(REG_A6XX_SP_PS_TEXMEMOBJ_BASE), 2u);
                                const auto tsize_reg = A6XX_SP_PS_TSIZE(.sp_ps_tsize = gmem_fb_tex_count);
                                const uint32_t tsize_pkt4_hdr =
                                    pm4_pkt4_hdr(static_cast<uint16_t>(tsize_reg.reg), 1u);
                                const uint32_t tsize_val = static_cast<uint32_t>(tsize_reg.value);
                                uint32_t cursor = 0u;
                                uint32_t shift = 0u;
                                size_t sds_pi = 0u;
                                for (const uint32_t raw_off : body_fb_load_offsets) {
                                    const uint32_t off = std::min(std::max(raw_off, cursor), body_word_count);
                                    if (off > cursor) {
                                        merged_body.insert(merged_body.end(),
                                                           body_batch.words.begin() + cursor,
                                                           body_batch.words.begin() + off);
                                    }
                                    while (sds_pi < body_sds_ctx.patches.size() &&
                                           body_sds_ctx.patches[sds_pi].body_va_word_idx < off) {
                                        body_sds_ctx.patches[sds_pi].body_va_word_idx += shift;
                                        ++sds_pi;
                                    }
                                    merged_body.push_back(load_pkt7_hdr);
                                    merged_body.push_back(load_state0);
                                    inline_fb_va_word_indices.push_back(static_cast<uint32_t>(merged_body.size()));
                                    merged_body.push_back(0u);
                                    merged_body.push_back(0u);
                                    merged_body.push_back(base_pkt4_hdr);
                                    inline_fb_va_word_indices.push_back(static_cast<uint32_t>(merged_body.size()));
                                    merged_body.push_back(0u);
                                    merged_body.push_back(0u);
                                    merged_body.push_back(tsize_pkt4_hdr);
                                    merged_body.push_back(tsize_val);
                                    shift += 9u;
                                    cursor = off;
                                }
                                if (cursor < body_word_count) {
                                    merged_body.insert(merged_body.end(),
                                                       body_batch.words.begin() + cursor,
                                                       body_batch.words.end());
                                }
                                while (sds_pi < body_sds_ctx.patches.size()) {
                                    body_sds_ctx.patches[sds_pi].body_va_word_idx += shift;
                                    ++sds_pi;
                                }
                                body_word_count = static_cast<uint32_t>(merged_body.size());
                                st = writer.append_ib2_block(merged_body.data(), body_word_count,
                                                             &ib2_word_offset);
                                if (st != NM_EMIT_OK) return st;
                            } else if (split_body_for_fb_load) {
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
                            uint32_t sds_pool_ib2_off = 0u;
                            if (!body_sds_ctx.pool.empty()) {
                                st = writer.append_ib2_block(
                                    body_sds_ctx.pool.data(),
                                    static_cast<uint32_t>(body_sds_ctx.pool.size()),
                                    &sds_pool_ib2_off);
                                if (st != NM_EMIT_OK) return st;
                            }

                            uint32_t prof_gmem_bin_end = UINT32_MAX;
                            if (pass_has_indirect_draw) {
                                // v327: Single pass-level CP_WAIT_FOR_ME in IB1 before VSC-BIN/tile 0 so
                                // PFP observes any prior compute/blit writes to indirect draw buffers
                                // without repeating CP_WAIT_FOR_ME inside every tile's IB2 replay.
                                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
                                if (st != NM_EMIT_OK) return st;
                            }
                            if (run_hw_vsc) {
                                uint32_t bin_ib2_offset = 0u;
                                const uint32_t bin_ib2_count = static_cast<uint32_t>(binning_body_batch.words.size());
                                st = writer.append_ib2_block(binning_body_batch.words.data(), bin_ib2_count,
                                                             &bin_ib2_offset);
                                if (st != NM_EMIT_OK) return st;
                                const uint64_t vsc_va = cb_pass
                                    ? (limits.vsc_bo_va +
                                       static_cast<uint64_t>((cb_vsc_slot_idx++) & 1u) * NM_A750_VSC_SLOT_STRIDE)
                                    : limits.vsc_bo_va;
                                if (cb_pass) {
                                    // Switch from BOTH (preamble + LRZ base setup) to BV for concurrent binning:
                                    // wait if BV is already 2 passes ahead of BR, then run LRZ_CLEAR on BV only.
                                    const uint32_t bv_thr = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BV);
                                    st = writer.emit_pkt7(CP_THREAD_CONTROL, &bv_thr, 1);
                                    if (st != NM_EMIT_OK) return st;
                                    const uint32_t bv_wait = CP_BV_BR_COUNT_OPS_0_OP(PIPE_BV_WAIT_FOR_BR);
                                    st = writer.emit_pkt7(CP_BV_BR_COUNT_OPS, &bv_wait, 1);
                                    if (st != NM_EMIT_OK) return st;
                                    if (gmem_lrz_state.active && !gmem_lrz_is_reuse) {
                                        st = emit_sysmem_lrz_clear_event_only(writer);
                                        if (st != NM_EMIT_OK) return st;
                                    }
                                }
                                st = emit_gmem_binning_pass_begin(writer, rp, plan, vsc_plan, vsc_va);
                                if (st != NM_EMIT_OK) return st;
                                st = writer.emit_ib2_call(bin_ib2_offset, bin_ib2_count);
                                if (st != NM_EMIT_OK) return st;
                                st = emit_gmem_binning_pass_end(writer, vsc_va, gmem_lrz_state.active, &vsc_plan, cb_pass);
                                if (st != NM_EMIT_OK) return st;
                                if (prof_is_armed() && prof_gmem_start != UINT32_MAX && t_prof.entries.size() + 2u <= 512u) {
                                    st = emit_prof_ts(writer, prof_gmem_bin_end);
                                    if (st != NM_EMIT_OK) return st;
                                    if (prof_gmem_bin_end != UINT32_MAX) {
                                        NmPm4PassProfileEntry bpe{};
                                        bpe.kind = 6u; // VSC-BIN phase
                                        bpe.width = rp.render_width;
                                        bpe.height = rp.render_height;
                                        bpe.draws = static_cast<uint16_t>(std::min<uint32_t>(pass_draw_count, 65535u));
                                        bpe.mrt = static_cast<uint16_t>(rp.color_count);
                                        bpe.tiles = static_cast<uint16_t>(std::min<uint32_t>(gmem_active_tiles, 65535u));
                                        bpe.flags = pack_rp_prof_flags(rp, true, gmem_lrz_state.active);
                                        bpe.c0_fmt = rp.color_count > 0u ? rp.colors[0].pixel_format : 0u;
                                        bpe.ds_fmt = rp.has_depth_stencil ? rp.depth_stencil.pixel_format : 0u;
                                        bpe.ts_start_slot = prof_gmem_start;
                                        bpe.ts_end_slot = prof_gmem_bin_end;
                                        bpe.barriers_before = t_prof.cur_barriers;
                                        t_prof.cur_barriers = 0u;
                                        t_prof.entries.push_back(bpe);
                                    }
                                }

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
                                if (log_vsc_enabled() && gmem_active_tiles >= 32u) {
                                    static std::atomic<uint32_t> sLargeVscLogs{0};
                                    if (sLargeVscLogs.fetch_add(1u, std::memory_order_relaxed) < 24u) {
                                        std::fprintf(stderr,
                                                     "[NM-VSC-LARGE pid=%d] %ux%u mrt=%u tiles=%ux%u(%u) bin=%ux%u pipes=%ux%u(%u) draws=%u ind=%d fb_mask=0x%x fb_loads=%zu split=%d lrz=%d bin_dw=%u body_dw=%u\n",
                                                     static_cast<int>(::getpid()),
                                                     rp.render_width, rp.render_height, rp.color_count,
                                                     plan.tile_count_x, plan.tile_count_y, gmem_active_tiles,
                                                     plan.bin_w, plan.bin_h,
                                                     vsc_plan.pipe_count_x, vsc_plan.pipe_count_y, vsc_plan.used_pipes,
                                                     pass_draw_count, pass_has_indirect_draw ? 1 : 0,
                                                     gmem_fb_fetch_mask, body_fb_load_offsets.size(),
                                                     split_body_for_fb_load ? 1 : 0,
                                                     gmem_lrz_state.active ? 1 : 0,
                                                     bin_ib2_count, body_word_count);
                                        static std::atomic<uint32_t> sLargeAttLogs{0};
                                        if (sLargeAttLogs.fetch_add(1u, std::memory_order_relaxed) < 6u) {
                                            for (uint32_t ai = 0u; ai < rp.color_count && ai < 8u; ++ai) {
                                                const auto &a = rp.colors[ai];
                                                std::fprintf(stderr,
                                                             "  c%u: fmt=%u load=%u store=%u lay=%u va=%d cpp=%u gmem=0x%x\n",
                                                             ai, a.pixel_format, a.load_action, a.store_action, a.layout,
                                                             a.va != 0ULL ? 1 : 0, plan.color_cpp[ai], plan.color_gmem_offset[ai]);
                                            }
                                            if (rp.has_depth_stencil) {
                                                std::fprintf(stderr,
                                                             "  ds: fmt=%u load=%u store=%u lay=%u va=%d cpp=%u gmem=0x%x st_gmem=0x%x\n",
                                                             rp.depth_stencil.pixel_format, rp.depth_stencil.load_action,
                                                             rp.depth_stencil.store_action, rp.depth_stencil.layout,
                                                             rp.depth_stencil.va != 0ULL ? 1 : 0, plan.depth_cpp,
                                                             plan.depth_gmem_offset, plan.stencil_gmem_offset);
                                            }
                                            if (rp.color_count >= 6u) {
                                                static std::atomic<uint32_t> sMrt6Dump{0};
                                                if (sMrt6Dump.fetch_add(1u, std::memory_order_relaxed) < 2u) {
                                                    std::fprintf(stderr, "  [MRT6-DUMP] fb_loads=%zu offsets=[", body_fb_load_offsets.size());
                                                    for (size_t fi = 0; fi < body_fb_load_offsets.size(); ++fi) {
                                                        std::fprintf(stderr, "%s%u", fi ? "," : "", body_fb_load_offsets[fi]);
                                                    }
                                                    std::fprintf(stderr, "] body_dw=%u gmem_fb_tex=%u\n", body_word_count, gmem_fb_tex_count);
                                                    for (uint32_t ti = 0u; ti < gmem_fb_tex_count && (ti + 1u) * 16u <= gmem_fb_desc_words.size(); ++ti) {
                                                        const uint32_t *dw = gmem_fb_desc_words.data() + ti * 16u;
                                                        std::fprintf(stderr, "    fb_tex[%u]: dw0=%08x dw1=%08x dw2=%08x dw3=%08x dw4=%08x dw5=%08x\n",
                                                                     ti, dw[0], dw[1], dw[2], dw[3], dw[4], dw[5]);
                                                    }
                                                    uint32_t run_draws = 0u, tot_draws = 0u, pso_binds = 0u;
                                                    for (uint32_t j = ci + 1u; j < cur_end_ci; ++j) {
                                                        const auto &cc = commands[j];
                                                        if (cc.opcode == NM_CMD_DRAW_PRIMITIVES ||
                                                            cc.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                                                            cc.opcode == NM_CMD_DRAW_PRIMITIVES_INDIRECT ||
                                                            cc.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                                                            ++run_draws;
                                                            ++tot_draws;
                                                            if (tot_draws >= pass_draw_count - 4u || tot_draws <= 3u) {
                                                                std::fprintf(stderr, "    draw#%u op=%u a0=0x%llx a1=0x%llx a2=0x%llx\n",
                                                                             tot_draws, cc.opcode,
                                                                             (unsigned long long)cc.inline_args[0],
                                                                             (unsigned long long)cc.inline_args[1],
                                                                             (unsigned long long)cc.inline_args[2]);
                                                            }
                                                        } else if (cc.opcode == NM_CMD_BIND_RENDER_PIPELINE) {
                                                            NmRenderPipelinePayload p0{};
                                                            if (cc.payload_bytes >= sizeof(p0)) {
                                                                std::memcpy(&p0, payload_base + cc.payload_offset, sizeof(p0));
                                                            }
                                                            const uint32_t fb_m = (p0.fs_flags >> 8u) & 0xFFu;
                                                            const uint32_t off_bin_d = static_cast<uint32_t>(
                                                                sizeof(NmRenderPipelinePayload) + sizeof(NmRenderPipelineMrtExtPayload) +
                                                                sizeof(NmRenderPipelineLinkageExtPayload) + sizeof(NmRenderPipelineExt2Payload));
                                                            NmRenderPipelineBinningExtPayload be0{};
                                                            if (cc.payload_bytes >= off_bin_d + sizeof(be0)) {
                                                                std::memcpy(&be0, payload_base + cc.payload_offset + off_bin_d, sizeof(be0));
                                                            }
                                                            ++pso_binds;
                                                            if (fb_m != 0u || pso_binds <= 4u || tot_draws >= pass_draw_count - 6u) {
                                                                std::fprintf(stderr, "    pso#%u after %u draws (tot=%u): fb_m=0x%x fs_fl=0x%x vs_out=%u bin_sds=%d bin_vfd=%u mrt0_wm=0x%x\n",
                                                                             pso_binds, run_draws, tot_draws, fb_m, p0.fs_flags,
                                                                             p0.vs_out_count, be0.binning_sds_va != 0ULL ? 1 : 0,
                                                                             be0.binning_vfd_attr_count, p0.color_write_mask);
                                                            }
                                                            run_draws = 0u;
                                                        } else if (cc.opcode == NM_CMD_BARRIER || cc.opcode == NM_CMD_SET_DEPTH_STENCIL_STATE) {
                                                            if (tot_draws >= pass_draw_count - 6u || cc.opcode == NM_CMD_BARRIER) {
                                                                std::fprintf(stderr, "    cmd op=%u after %u draws (tot=%u) a0=%llu fl=0x%x\n",
                                                                             cc.opcode, run_draws, tot_draws,
                                                                             (unsigned long long)cc.inline_args[0], cc.flags);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                g_hw_vsc_non_vsc_gmem.fetch_add(1u, std::memory_order_relaxed);
                            }
                            const NmA740GmemClipRect *tile_clip =
                                scissor_clip.active ? &scissor_clip.rect : nullptr;
                            // VSC empty-tile skip (Mesa tu_cmd_buffer.cc:1590 tu6_emit_cond_for_load_stores, all a7xx):
                            // When a HW-VSC GMEM pass has NO CLEAR attachments and NO MSAA resolve targets,
                            // an empty tile (zero visible draws) needs neither LOAD nor DRAW nor STORE —
                            // leaving DRAM contents bit-identical while skipping 100% of empty-tile bandwidth.
                            static const bool sA740VscEmptySkip =
                                nm_pm4_a740_feature_enabled("vsc-empty-skip") != 0;
                            static const bool sDisableVscEmptyTileSkip = []() {
                                const char *e = getenv("NATIVE_METAL_DISABLE_VSC_EMPTY_TILE_SKIP");
                                return e && e[0] != '\0' && e[0] != '0';
                            }();
                            const bool empty_tile_skip_ok =
                                !sDisableVscEmptyTileSkip && (writer.is_a750() || sA740VscEmptySkip);
                            static const bool sDisableVscPartialSkip = []() {
                                const char *en = getenv("NATIVE_METAL_ENABLE_VSC_PARTIAL_SKIP");
                                if (en && en[0] != '\0' && en[0] != '0') return false;
                                const char *e = getenv("NATIVE_METAL_DISABLE_VSC_PARTIAL_SKIP");
                                if (e && e[0] == '0' && e[1] == '\0') return false;
                                return true;
                            }();
                            auto tile_att_needs_preload = [&](const NmRenderPassAttachmentDesc &att,
                                                              uint32_t load_act, uint32_t store_act) -> bool {
                                if (att.va == 0ULL) return false;
                                const bool stores =
                                    (store_act == NM_STORE_ACTION_STORE ||
                                     store_act == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
                                if (!stores || load_act == NM_LOAD_ACTION_LOAD) return false;
                                return ((plan.resolve_w_aligned > rp.render_width) && (att.width > rp.render_width)) ||
                                       ((plan.resolve_h_aligned > rp.render_height) && (att.height > rp.render_height));
                            };
                            bool pass_has_any_clear = false;
                            bool pass_has_any_load = false;
                            bool pass_has_any_unaligned_preload = false;
                            for (uint32_t ai = 0u; ai < rp.color_count && ai < 8u; ++ai) {
                                const auto &ca = rp.colors[ai];
                                if (ca.pixel_format == NM_FMT_NONE) continue;
                                if (ca.load_action == NM_LOAD_ACTION_CLEAR) pass_has_any_clear = true;
                                if (ca.load_action == NM_LOAD_ACTION_LOAD) pass_has_any_load = true;
                                if (tile_att_needs_preload(ca, ca.load_action, ca.store_action)) {
                                    pass_has_any_unaligned_preload = true;
                                }
                            }
                            if (rp.has_depth_stencil) {
                                const auto &ds_chk = rp.depth_stencil;
                                const bool ds_s8_only = (ds_chk.pixel_format == NM_FMT_STENCIL8);
                                if (!ds_s8_only) {
                                    if (ds_chk.load_action == NM_LOAD_ACTION_CLEAR) pass_has_any_clear = true;
                                    if (ds_chk.load_action == NM_LOAD_ACTION_LOAD) pass_has_any_load = true;
                                    if (tile_att_needs_preload(ds_chk, ds_chk.load_action, ds_chk.store_action)) {
                                        pass_has_any_unaligned_preload = true;
                                    }
                                }
                                const bool has_s_asp =
                                    ds_s8_only ||
                                    ds_chk.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
                                    ((ds_chk.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u);
                                if (has_s_asp) {
                                    const auto &st_chk =
                                        ((ds_chk.flags & NM_ATT_FLAG_HAS_SEPARATE_STENCIL) != 0u && sep_stencil_ptr)
                                            ? *sep_stencil_ptr : ds_chk;
                                    const uint32_t sl =
                                        (ds_chk.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                            ? ((ds_chk.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & 0x3u)
                                            : ds_chk.load_action;
                                    const uint32_t ss =
                                        (ds_chk.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                                            ? ((ds_chk.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & 0x3u)
                                            : ds_chk.store_action;
                                    if (sl == NM_LOAD_ACTION_CLEAR) pass_has_any_clear = true;
                                    if (sl == NM_LOAD_ACTION_LOAD) pass_has_any_load = true;
                                    if (tile_att_needs_preload(st_chk, sl, ss)) {
                                        pass_has_any_unaligned_preload = true;
                                    }
                                }
                            }
                            const bool can_skip_empty_vsc_tiles =
                                empty_tile_skip_ok &&
                                run_hw_vsc &&
                                vsc_plan.used_pipes > 0u &&
                                !pass_has_any_clear &&
                                !gmem_has_oq &&
                                (resolve_mask == 0u) &&
                                !has_depth_resolve &&
                                !has_stencil_resolve;
                            bool gmem_pass_uses_cp_blit = (rp.sample_count > 1u && resolve_mask != 0u);
                            for (uint32_t k = 0u; k < rp.color_count && !gmem_pass_uses_cp_blit; ++k) {
                                const auto &att = rp.colors[k];
                                if (att.pixel_format == NM_FMT_NONE) continue;
                                const bool do_store =
                                    (att.store_action == NM_STORE_ACTION_STORE ||
                                     att.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
                                if (do_store && nm_a740_gmem_color_store_uses_cp_blit(
                                                    &att, rp.sample_count, rp.render_width, rp.render_height) != 0) {
                                    gmem_pass_uses_cp_blit = true;
                                }
                            }
                            const bool can_partial_skip_empty_vsc_tiles =
                                empty_tile_skip_ok &&
                                !sDisableVscPartialSkip &&
                                run_hw_vsc &&
                                vsc_plan.used_pipes > 0u &&
                                pass_has_any_clear &&
                                !gmem_has_oq &&
                                (resolve_mask == 0u) &&
                                !has_depth_resolve &&
                                !has_stencil_resolve &&
                                !gmem_pass_uses_cp_blit &&
                                !pass_has_any_unaligned_preload &&
                                (pass_has_any_load || !has_body_fb_loads);
                            bool is_first_tile = true;
                            uint32_t active_tile_idx = 0u;
                            const uint32_t prof_mid_tile_idx =
                                (prof_is_armed() && has_body_fb_loads && gmem_active_tiles >= 16u)
                                    ? (gmem_active_tiles / 2u)
                                    : UINT32_MAX;
                            for (uint32_t ty = 0; ty < plan.tile_count_y; ++ty) {
                                for (uint32_t ix = 0; ix < plan.tile_count_x; ++ix) {
                                    const uint32_t tx = (ty & 1u) ? (plan.tile_count_x - 1u - ix) : ix;
                                    if (scissor_clip.active && !gmem_tile_hits_clip(plan, scissor_clip.rect, tx, ty)) {
                                        continue;
                                    }
                                    const bool prof_this_tile =
                                        (active_tile_idx == prof_mid_tile_idx) &&
                                        (t_prof.entries.size() + 8u <= 512u);
                                    ++active_tile_idx;
                                    uint32_t cond_skip_dwords_idx = UINT32_MAX;
                                    uint32_t cond_skip_start_wc = 0u;
                                    if (can_skip_empty_vsc_tiles && !prof_this_tile) {
                                        const uint32_t px = tx / vsc_plan.pipe_w;
                                        const uint32_t py = ty / vsc_plan.pipe_h;
                                        const uint32_t pipe = py * vsc_plan.pipe_count_x + px;
                                        const uint32_t local_x = tx % vsc_plan.pipe_w;
                                        const uint32_t local_y = ty % vsc_plan.pipe_h;
                                        const uint32_t last_w = ((plan.tile_count_x - 1u) % vsc_plan.pipe_w) + 1u;
                                        const uint32_t pw = (px + 1u == vsc_plan.pipe_count_x) ? last_w : vsc_plan.pipe_w;
                                        const uint32_t slot = local_y * pw + local_x;
                                        const uint32_t reg_test =
                                            A6XX_CP_REG_TEST_0_SCRATCH_MEM_OFFSET(pipe) |
                                            A6XX_CP_REG_TEST_0_SOURCE(SOURCE_SCRATCH_MEM) |
                                            A6XX_CP_REG_TEST_0_BIT(slot) |
                                            A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME;
                                        st = writer.emit_pkt7(CP_REG_TEST, &reg_test, 1);
                                        if (st != NM_EMIT_OK) return st;
                                        const uint32_t cond_hdr[2] = {
                                            CP_COND_REG_EXEC_0_MODE(PRED_TEST),
                                            0u,
                                        };
                                        st = writer.emit_pkt7(CP_COND_REG_EXEC, cond_hdr, 2);
                                        if (st != NM_EMIT_OK) return st;
                                        cond_skip_dwords_idx = writer.word_count() - 1u;
                                        cond_skip_start_wc = writer.word_count();
                                    }
                                    uint32_t ts_prev = UINT32_MAX;
                                    auto emit_sub_ts = [&](uint16_t phase_id) -> NmEmitStatus {
                                        if (!prof_this_tile) return NM_EMIT_OK;
                                        uint32_t ts_now = UINT32_MAX;
                                        NmEmitStatus tst = emit_prof_ts(writer, ts_now);
                                        if (tst != NM_EMIT_OK) return tst;
                                        if (ts_prev != UINT32_MAX && ts_now != UINT32_MAX) {
                                            NmPm4PassProfileEntry spe{};
                                            spe.kind = 7u; // TILE-SUB phase on middle tile
                                            spe.width = rp.render_width;
                                            spe.height = rp.render_height;
                                            spe.draws = phase_id; // 0=tile_begin, 1..N=chunk, 99=tile_end
                                            spe.mrt = static_cast<uint16_t>(rp.color_count);
                                            spe.tiles = static_cast<uint16_t>(std::min<uint32_t>(gmem_active_tiles, 65535u));
                                            spe.flags = pack_rp_prof_flags(rp, run_hw_vsc, gmem_lrz_state.active);
                                            spe.ts_start_slot = ts_prev;
                                            spe.ts_end_slot = ts_now;
                                            t_prof.entries.push_back(spe);
                                        }
                                        ts_prev = ts_now;
                                        return NM_EMIT_OK;
                                    };
                                    if (prof_this_tile) {
                                        st = emit_prof_ts(writer, ts_prev);
                                        if (st != NM_EMIT_OK) return st;
                                    }
                                    // After HW VSC binning pass ran body_batch, reset mutated dynamic
                                    // state on Tile #0 as well so binning-pass state never leaks!
                                    const uint32_t cur_reset_mask =
                                        (is_first_tile && !run_hw_vsc) ? 0u : tile_reset_mask;
                                    NmGmemTileCondSkip partial_skip_state{};
                                    NmGmemTileCondSkip *partial_skip_ptr =
                                        (can_partial_skip_empty_vsc_tiles && !prof_this_tile)
                                            ? &partial_skip_state
                                            : nullptr;
                                    st = emit_gmem_tile_begin(writer, rp, plan, tx, ty,
                                                              cur_reset_mask,
                                                              fb_desc_word_offset, gmem_fb_tex_count,
                                                              !has_body_fb_loads, tile_clip,
                                                              run_hw_vsc ? &vsc_plan : nullptr,
                                                              gmem_has_oq, sep_stencil_ptr,
                                                              defer_fb_tile_begin_sync,
                                                              gmem_pass_uses_cp_blit || !writer.is_a750(),
                                                              partial_skip_ptr);
                                    is_first_tile = false;
                                    if (st != NM_EMIT_OK) return st;
                                    st = emit_sub_ts(0u);
                                    if (st != NM_EMIT_OK) return st;
                                    if (split_body_for_fb_load) {
                                        uint16_t chunk_id = 1u;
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
                                            st = emit_sub_ts(chunk_id++);
                                            if (st != NM_EMIT_OK) return st;
                                        }
                                    } else if (body_word_count > 0u) {
                                        if (gmem_budget.use_ib2) {
                                            st = writer.emit_ib2_call(ib2_word_offset, body_word_count);
                                        } else {
                                            st = writer.emit_raw_words(body_batch.words.data(), body_word_count);
                                        }
                                        if (st != NM_EMIT_OK) return st;
                                        st = emit_sub_ts(1u);
                                        if (st != NM_EMIT_OK) return st;
                                    }
                                    st = emit_gmem_tile_end_mrt(writer, rp, plan, resolve_colors, resolve_mask,
                                                                tile_clip, run_hw_vsc, gmem_has_oq, sep_stencil_ptr,
                                                                gmem_fb_tex_count > 0u, partial_skip_ptr,
                                                                depth_resolve_ptr, stencil_resolve_ptr);
                                    if (st != NM_EMIT_OK) return st;
                                    st = emit_sub_ts(99u);
                                    if (st != NM_EMIT_OK) return st;
                                    if (cond_skip_dwords_idx != UINT32_MAX) {
                                        const uint32_t cur_wc = writer.word_count();
                                        if (cur_wc >= cond_skip_start_wc) {
                                            writer.patch_word(cond_skip_dwords_idx, cur_wc - cond_skip_start_wc);
                                        }
                                    }
                                }
                            }
                            // Emit IB2-in-IB2 CP_SET_DRAW_STATE patches AFTER the tile loop so every
                            // parent body_batch / body_chunks IB2 block is already placed in placed_ib2.
                            if (!body_sds_ctx.patches.empty()) {
                                size_t chunk_cursor = 0u;
                                for (const auto &sp : body_sds_ctx.patches) {
                                    uint32_t dst_ib2_off = 0u;
                                    if (!split_body_for_fb_load) {
                                        dst_ib2_off = ib2_word_offset + sp.body_va_word_idx;
                                    } else {
                                        while (chunk_cursor < body_chunks.size() &&
                                               sp.body_va_word_idx >= body_chunks[chunk_cursor].start + body_chunks[chunk_cursor].count) {
                                            ++chunk_cursor;
                                        }
                                        if (chunk_cursor >= body_chunks.size() ||
                                            !body_chunks[chunk_cursor].use_ib2 ||
                                            sp.body_va_word_idx < body_chunks[chunk_cursor].start ||
                                            sp.body_va_word_idx + 2u > body_chunks[chunk_cursor].start + body_chunks[chunk_cursor].count) {
                                            return NM_EMIT_ERR_INVALID_ARGUMENT;
                                        }
                                        dst_ib2_off = body_chunks[chunk_cursor].ib2_off +
                                                      (sp.body_va_word_idx - body_chunks[chunk_cursor].start);
                                    }
                                    st = writer.add_ib2_in_ib2_sds_patch(
                                        dst_ib2_off,
                                        sds_pool_ib2_off + sp.sds_word_off,
                                        sp.sds_word_cnt);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            }
                            if (!inline_fb_va_word_indices.empty()) {
                                const uint32_t fb_desc_dwords = gmem_fb_tex_count * 16u;
                                for (const uint32_t va_w : inline_fb_va_word_indices) {
                                    st = writer.add_ib2_in_ib2_sds_patch(
                                        ib2_word_offset + va_w,
                                        fb_desc_word_offset,
                                        fb_desc_dwords);
                                    if (st != NM_EMIT_OK) return st;
                                }
                            }

                            const bool gmem_lrz_was_active = gmem_lrz_state.active;
                            if (gmem_lrz_state.active) {
                                const bool no_fused_seam = (fused_spans.size() == 1u);
                                const bool lrz_remained_valid =
                                    no_fused_seam &&
                                    (run_hw_vsc
                                         ? (bin_lrz_result.valid && gmem_pstate.lrz.valid)
                                         : ((plan.total_tiles == 1u || gmem_lrz_is_reuse) && gmem_pstate.lrz.valid));
                                gmem_lrz_state.valid = lrz_remained_valid;
                                const uint8_t final_dir =
                                    (run_hw_vsc && bin_lrz_result.prev_dir != 0u)
                                        ? bin_lrz_result.prev_dir
                                        : gmem_pstate.lrz.prev_dir;
                                const bool keep_next =
                                    gmem_lrz_state.keep_for_next_pass ||
                                    (gmem_lrz_is_reuse && !gmem_pstate.depth_written_in_pass);
                                gmem_lrz_state.keep_for_next_pass = keep_next;
                                st = emit_sysmem_lrz_end(writer, gmem_lrz_state);
                                if (st != NM_EMIT_OK) return st;
                                if (limits.lrz_tracker && gmem_lrz_slot >= 0 &&
                                    static_cast<uint32_t>(gmem_lrz_slot) < lrz_active_slots &&
                                    static_cast<uint32_t>(gmem_lrz_slot) < NM_PM4_LRZ_MAX_SLOTS) {
                                    auto &slot = limits.lrz_tracker->slots[gmem_lrz_slot];
                                    if (keep_next && lrz_remained_valid) {
                                        slot.valid = 1u;
                                        slot.prev_dir = final_dir;
                                        slot.disable_write_for_rp = gmem_pstate.lrz.disable_write_for_rp ? 1u : 0u;
                                        slot.color_written_with_z_test = gmem_pstate.lrz.color_written_with_z_test ? 1u : 0u;
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                    } else {
                                        slot.valid = 0u;
                                    }
                                }
                            }
                            if (cb_pass) {
                                st = emit_gmem_concurrent_br_done(writer);
                                if (st != NM_EMIT_OK) return st;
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
                            (void)gmem_hoisted_signal_fence;
                            st = writer.end_pass(pass_id);
                            if (st == NM_EMIT_OK) st = rp_tune_end(writer);
                            if (st != NM_EMIT_OK) return st;
                            if (prof_is_armed() && prof_gmem_start != UINT32_MAX && t_prof.entries.size() < 512u) {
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
                                pe.ts_start_slot = (prof_gmem_bin_end != UINT32_MAX) ? prof_gmem_bin_end : prof_gmem_start;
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
                    NmMsaaSysmemClearPrepassPlan pre_plan;
                    pre_plan.needed = false;
                    pre_plan.est_dwords = 0u;
                    if ((rp.sample_count ? rp.sample_count : 1u) > 1u) {
                        g_pm4_last_tag = "clear_prepass_plan";
                        st = plan_msaa_sysmem_clear_prepass(rp, &pre_plan);
                        if (st != NM_EMIT_OK) {
                            return st;
                        }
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
                    bool need_sys_pre_fb_barrier = raster_order_feedback;
                    bool sys_has_any_barrier = false;
                    bool sys_has_draws = false;
                    {
                        const uint32_t sys_end = facts.end;
                        if (sys_end < hdr.command_count && commands[sys_end].opcode == NM_CMD_END_PASS &&
                            static_cast<uint32_t>(commands[sys_end].inline_args[0]) == pass_id) {
                            const bool sys_has_fb_fetch_barrier = facts.fb_barriers != 0;
                            sys_has_any_barrier = facts.general_barrier || sys_has_fb_fetch_barrier;
                            sys_has_draws = facts.draws != 0;
                            const uint32_t sys_fb_mask = facts.fb_mask;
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
                                if (sys_fb_tex_count > 0u && facts.fb_before_barrier) {
                                    need_sys_pre_fb_barrier = true;
                                }
                            }
                            uint64_t est_dw = 1808ULL + static_cast<uint64_t>(clear_prepass_dwords) + 48ULL +
                                (need_sys_pre_fb_barrier ? 16ULL : 0ULL) +
                                100ULL * static_cast<uint64_t>(std::popcount(resolve_mask)) +
                                static_cast<uint64_t>(cur_pass_oq.extra_host_dwords());
                            PassTokenList unseen_bos;
                            uint32_t pass_relocs = 0u;
                            est_dw += facts.sys_words;
                            if (!limits.skip_reloc_tables) {
                                auto note_unseen = [&](const NmResourceToken &tok) {
                                    if (tok.id == 0 || writer.has_bo_ref(tok)) return;
                                    unseen_bos.add(tok);
                                };
                                for (uint32_t j = ci; j <= sys_end; ++j) {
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
                            if (!cur_pass_oq.slots.empty()) est_dw += 8ULL * facts.draws;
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
                                                  (need_sys_pre_fb_barrier ? 16u : 0u),
                                              count_new_bos_for(writer, ci) + oq_extra_bo, n_relocs,
                                              NM_IB_SEG_CONTAINS_RENDER_PASS,
                                              static_cast<uint32_t>(sys_fb_desc_words.size()));
                    if (st != NM_EMIT_OK) return st;
                    st = writer.begin_pass(pass_id, unsplittable);
                    if (st != NM_EMIT_OK) return st;
                    writer.set_pass_dirty_profile(rp.color_count > 0u, rp.has_depth_stencil != 0u, pass_has_uav_writes);
                    st = attach_cmd_refs();
                    if (st != NM_EMIT_OK) return st;
                    if (!cur_pass_oq.slots.empty() && !limits.skip_reloc_tables &&
                        limits.oq_scratch_token.id != 0u) {
                        st = writer.add_bo_ref(limits.oq_scratch_token);
                        if (st != NM_EMIT_OK) return st;
                    }
                    st = rp_tune_begin(writer, 0u);
                    if (st != NM_EMIT_OK) return st;
                    uint32_t prof_sys_start = UINT32_MAX;
                    if (prof_is_armed() && t_prof.entries.size() < 512u) {
                        st = emit_prof_ts(writer, prof_sys_start);
                        if (st != NM_EMIT_OK) return st;
                    } else if (pending_fb_probe_sig != 0ULL &&
                               t_fb_adapt.probe_ts_va != 0ULL &&
                               !fb_adapt_has_sig(t_fb_adapt.cooldown_sigs, t_fb_adapt.cooldown_count,
                                                 pending_fb_probe_sig) &&
                               t_fb_adapt.next_slot + 2u <= t_fb_adapt.max_slots &&
                               t_fb_adapt.probe_count < 16u) {
                        uint32_t ps_slot = UINT32_MAX;
                        st = emit_fb_probe_ts(writer, ps_slot);
                        if (st != NM_EMIT_OK) return st;
                        if (ps_slot != UINT32_MAX) {
                            const uint32_t pidx = t_fb_adapt.probe_count++;
                            t_fb_adapt.probes[pidx] = NmPm4LinearFbProbeEntry{
                                pending_fb_probe_sig, ps_slot, UINT32_MAX
                            };
                            t_fb_adapt.open_probe_idx = static_cast<int32_t>(pidx);
                        }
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
                                                           raster_order_feedback, sep_stencil_ptr,
                                                           sys_has_draws);
                    if (st != NM_EMIT_OK) return st;
                    if (prof_is_armed() && prof_sys_start != UINT32_MAX && t_prof.entries.size() < 512u) {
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
                        cur_pass_state.dstat.words_start = writer.word_count();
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
                            const uint64_t sys_ds_key = ds_lrz_key(ds);
                            if (ds.load_action == NM_LOAD_ACTION_CLEAR) {
                                int32_t chosen = -1;
                                for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                    if (limits.lrz_tracker->slots[si].depth_va == sys_ds_key) {
                                        if (!is_recent_lrz_slot(static_cast<int32_t>(si))) {
                                            chosen = static_cast<int32_t>(si);
                                        } else {
                                            limits.lrz_tracker->slots[si].valid = 0u;
                                        }
                                        break;
                                    }
                                }
                                if (chosen < 0) {
                                    for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                        if (!limits.lrz_tracker->slots[si].valid &&
                                            !is_recent_lrz_slot(static_cast<int32_t>(si))) {
                                            chosen = static_cast<int32_t>(si);
                                            break;
                                        }
                                    }
                                }
                                if (chosen < 0) {
                                    uint64_t best_seq = UINT64_MAX;
                                    for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                        if (!is_recent_lrz_slot(static_cast<int32_t>(si)) &&
                                            limits.lrz_tracker->slots[si].last_use_seq < best_seq) {
                                            best_seq = limits.lrz_tracker->slots[si].last_use_seq;
                                            chosen = static_cast<int32_t>(si);
                                        }
                                    }
                                }
                                if (chosen < 0) chosen = 0;
                                auto &slot = limits.lrz_tracker->slots[chosen];
                                st = emit_sysmem_lrz_begin(writer, slot.lrz_buf_va,
                                                           limits.lrz_tracker->slot_bytes, rp,
                                                           cur_pass_state.lrz, false, 0u);
                                if (st != NM_EMIT_OK) return st;
                                if (cur_pass_state.lrz.active) {
                                    slot.depth_va = sys_ds_key;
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
                                    note_lrz_slot(chosen);
                                    cur_pass_state.lrz.keep_for_next_pass =
                                        !sDisableCrossPassLrz &&
                                        (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u &&
                                        (ds.store_action == NM_STORE_ACTION_STORE);
                                } else {
                                    invalidate_lrz_va(sys_ds_key);
                                }
                            } else if (ds.load_action == NM_LOAD_ACTION_LOAD &&
                                       !sDisableCrossPassLrz &&
                                       (limits.lrz_tracker->flags & NM_PM4_LRZ_TRACKER_FLAG_DISABLE_CROSS_PASS) == 0u) {
                                int32_t found = -1;
                                for (uint32_t si = 0u; si < lrz_active_slots; ++si) {
                                    const auto &s = limits.lrz_tracker->slots[si];
                                    if (s.valid && s.depth_va == sys_ds_key &&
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
                                        cur_pass_state.lrz.is_reuse = true;
                                        // Per Mesa tu_lrz_begin_renderpass (tu_lrz.cc:418), disable_write_for_rp
                                        // is scoped per render pass rather than carried across passes.
                                        cur_pass_state.lrz.disable_write_for_rp = false;
                                        cur_pass_state.lrz.color_written_with_z_test = false;
                                        cur_pass_state.lrz.tracker_slot = found;
                                        cur_pass_state.lrz.keep_for_next_pass = (ds.store_action == NM_STORE_ACTION_STORE);
                                        slot.last_use_seq = ++limits.lrz_tracker->seq;
                                        note_lrz_slot(found);
                                    } else {
                                        slot.valid = 0u;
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
                    if (prof_is_armed() && cur_pass_state.lrz.active &&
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
                    if (need_sys_pre_fb_barrier) {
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
                    cur_pass_state.color_mask = pass_color_mask(rp);
                    bool pass_has_ubwc_color = false;
                    for (uint32_t i = 0u; i < rp.color_count; ++i) {
                        if (rp.colors[i].pixel_format != NM_FMT_NONE &&
                            rp.colors[i].layout == NM_LAYOUT_UBWC_4) {
                            pass_has_ubwc_color = true;
                            break;
                        }
                    }
                    // A740 also needs FLUSH_PER_OVERLAP for overlapping framebuffer
                    // reads on linear surfaces, including passes demoted from GMEM.
                    cur_pass_state.pass_needs_fetch_order = pass_has_ubwc_color ||
                        (writer.chip_id() == NM_ADRENO740_CHIP_ID && facts.fb_overlap);
                    cur_pass_state.pass_raster_order_feedback = raster_order_feedback;
                    cur_pass_state.single_prim_flush_active = raster_order_feedback;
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
                    if (rp.has_depth_stencil) {
                        const auto &ds = rp.depth_stencil;
                        const bool is_s8 = (ds.pixel_format == NM_FMT_STENCIL8);
                        if (!is_s8 && has_depth_resolve &&
                            (ds.store_action == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                             ds.store_action == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE)) {
                            active_sysmem_depth_resolve = true;
                            active_sysmem_depth_src = ds;
                            active_sysmem_depth_dst = depth_resolve;
                        }
                        const uint32_t s_store = (ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS)
                            ? ((ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK)
                            : ds.store_action;
                        if (has_stencil_resolve &&
                            (is_s8 || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8 || has_sep_stencil) &&
                            (s_store == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                             s_store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE)) {
                            active_sysmem_stencil_resolve = true;
                            active_sysmem_stencil_src = has_sep_stencil ? sep_stencil : ds;
                            active_sysmem_stencil_dst = stencil_resolve;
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
                const uint32_t resolve_cnt =
                    static_cast<uint32_t>(std::popcount(active_sysmem_resolve_mask)) +
                    (active_sysmem_depth_resolve ? 1u : 0u) +
                    (active_sysmem_stencil_resolve ? 1u : 0u);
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
                    const bool keep_next =
                        cur_pass_state.lrz.keep_for_next_pass ||
                        (!cur_pass_state.depth_written_in_pass && cur_pass_state.lrz.is_reuse);
                    cur_pass_state.lrz.keep_for_next_pass = keep_next;
                    st = emit_sysmem_lrz_end(writer, cur_pass_state.lrz);
                    if (st != NM_EMIT_OK) return st;
                    if (limits.lrz_tracker && slot_idx >= 0 &&
                        static_cast<uint32_t>(slot_idx) < lrz_active_slots &&
                        static_cast<uint32_t>(slot_idx) < NM_PM4_LRZ_MAX_SLOTS) {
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
                if (active_sysmem_resolve_mask != 0u ||
                    active_sysmem_depth_resolve ||
                    active_sysmem_stencil_resolve) {
                    // Ensure SYSMEM RB color & depth/stencil writes are flushed & UCHE invalidated
                    // before TPL1 MSAA resolve!
                    BarrierOriginScope origin_resolve(writer, NmBarrierOrigin::SysmemPass);
                    const uint32_t src_stages =
                        (active_sysmem_resolve_mask != 0u
                             ? static_cast<uint32_t>(NM_STAGE_COLOR_OUTPUT)
                             : 0u) |
                        ((active_sysmem_depth_resolve || active_sysmem_stencil_resolve)
                             ? static_cast<uint32_t>(NM_STAGE_DEPTH_STENCIL)
                             : 0u);
                    st = writer.emit_a740_barrier_ex(true, true, true,
                                                     src_stages, NM_STAGE_BLIT, 1u);
                    if (st != NM_EMIT_OK) return st;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        if ((active_sysmem_resolve_mask & (1u << i)) == 0u) continue;
                        st = emit_sysmem_msaa_resolve(writer, active_sysmem_src[i], active_sysmem_dst[i],
                                                      active_sysmem_w, active_sysmem_h,
                                                      active_sysmem_samples);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (active_sysmem_depth_resolve) {
                        st = emit_sysmem_msaa_resolve_ds(writer, active_sysmem_depth_src,
                                                         active_sysmem_depth_dst,
                                                         active_sysmem_w, active_sysmem_h,
                                                         active_sysmem_samples, false);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (active_sysmem_stencil_resolve) {
                        st = emit_sysmem_msaa_resolve_ds(writer, active_sysmem_stencil_src,
                                                         active_sysmem_stencil_dst,
                                                         active_sysmem_w, active_sysmem_h,
                                                         active_sysmem_samples, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                    active_sysmem_resolve_mask = 0u;
                    active_sysmem_depth_resolve = false;
                    active_sysmem_stencil_resolve = false;
                }
                st = writer.end_pass(pass_id);
                if (st == NM_EMIT_OK) st = rp_tune_end(writer);
                if (st != NM_EMIT_OK) return st;
                if (prof_is_armed() && t_prof.open_sysmem_idx >= 0 &&
                    static_cast<size_t>(t_prof.open_sysmem_idx) < t_prof.entries.size()) {
                    auto &pe = t_prof.entries[static_cast<size_t>(t_prof.open_sysmem_idx)];
                    if (cur_pass_state.lrz.active) pe.flags |= (1u << 1);
                    pe.fs_stats = cur_pass_state.prof_fs_stats;
                    const uint32_t sys_words = (writer.word_count() >= cur_pass_state.dstat.words_start)
                        ? (writer.word_count() - cur_pass_state.dstat.words_start)
                        : writer.word_count();
                    log_prof_drawstat(cur_pass_state.lrz.active ? "SYS+LRZ" : "SYSMEM",
                                      pe.width, pe.height, pe.mrt, 0u, sys_words, cur_pass_state.dstat);
                    st = emit_prof_ts(writer, pe.ts_end_slot);
                    if (st != NM_EMIT_OK) return st;
                    t_prof.open_sysmem_idx = -1;
                }
                if (__builtin_expect(g_fb_adapt_active_any.load(std::memory_order_relaxed) != 0u, 0) &&
                    t_fb_adapt.open_probe_idx >= 0 &&
                    static_cast<uint32_t>(t_fb_adapt.open_probe_idx) < t_fb_adapt.probe_count) {
                    auto &pr = t_fb_adapt.probes[static_cast<uint32_t>(t_fb_adapt.open_probe_idx)];
                    st = emit_fb_probe_ts(writer, pr.end_slot);
                    if (st != NM_EMIT_OK) return st;
                    t_fb_adapt.open_probe_idx = -1;
                }
                cur_pass_oq = PassOqState{};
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
                if (prof_is_armed() && t_prof.open_sysmem_idx >= 0 &&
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
                    cs.half_regs > 63u || cs.branchstack > NM_MAX_BRANCHSTACK_HW) {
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
                cs.compiled_thread128 = cs.thread128;

                if (cmd.payload_bytes > 0) {
                    if (cmd.payload_bytes < sizeof(NmComputePipelineReflection)) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    NmComputePipelineReflection refl{};
                    std::memcpy(&refl, payload_base + cmd.payload_offset, sizeof(refl));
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
                    cs.compiled_thread128 = cs.thread128;
                    cs.uses_subgroups = (refl.flags & NM_CS_REFLECT_USES_SUBGROUPS) != 0;
                    cs.early_preamble = (refl.flags & NM_CS_REFLECT_EARLY_PREAMBLE) != 0;
                    cs.bindless_tex = (refl.flags & NM_CS_REFLECT_BINDLESS_TEX) != 0;
                    cs.bindless_samp = (refl.flags & NM_CS_REFLECT_BINDLESS_SAMP) != 0;
                    cs.bindless_uav = (refl.flags & NM_CS_REFLECT_BINDLESS_UAV) != 0;
                    cs.bindless_ubo = (refl.flags & NM_CS_REFLECT_BINDLESS_UBO) != 0;
                    cs.wg_rast_z_first = (refl.flags & NM_CS_REFLECT_WG_Z_FIRST) != 0;
                    cs.compiled_wg_rast_z_first = cs.wg_rast_z_first;
                    cs.writes_3d_image = (refl.flags & NM_CS_REFLECT_WRITES_3D_IMG) != 0;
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
                    44u + (const_vec4s > 0 ? (4u + const_dwords) : 0u) + (cs_instrlen_wa ? 8u : 0u);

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
                                    payload_base + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, stack_pkt, pkt_words);
                    } else {
                        static thread_local std::vector<uint32_t> tls_load_pkt;
                        tls_load_pkt.resize(pkt_words);
                        tls_load_pkt[0] = static_cast<uint32_t>(ls0.value);
                        tls_load_pkt[1] = 0u;
                        tls_load_pkt[2] = 0u;
                        std::memcpy(tls_load_pkt.data() + 3,
                                    payload_base + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, tls_load_pkt.data(), pkt_words);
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

                {
                    static const bool s_disable_cs_w64_small_tpg = []() {
                        const char *e = std::getenv("NM_DISABLE_CS_W64_SMALL_TPG");
                        return e && e[0] && e[0] != '0';
                    }();
                    const auto &cs_cur = writer.compute_state();
                    // Item 11B: Mesa ir3_nir.c:1422 forces THREAD64 when threads_per_wg <= 64
                    // (Metal shaders have workgroup_size_variable=true at compile time).
                    const bool desired_t128 = cs_cur.compiled_thread128 &&
                        (s_disable_cs_w64_small_tpg || cs_cur.uses_subgroups ||
                         cs_cur.round_robin_mode || cs_cur.pvtmem_size_per_item != 0u ||
                         local_invocations > 64u);
                    // Upstream Mesa 38c71656 + be1c9063: disable Z-first column order when writing
                    // a 3D/array UBWC image with lz>1 or slice_size<=16384 (e.g. 160x90 VolumetricFog/
                    // VolumetricSkyCS), and align wgtileheight to 16-texel UBWC macrotiles when
                    // Z-first is disabled (or optionally on pure 2D dispatches via NM_A750_CS_UBWC_2D=1).
                    static const bool s_no_cs_ubwc_tile = []() {
                        const char *e = std::getenv("NM_A750_NO_CS_UBWC_TILE");
                        return e && e[0] && e[0] != '0';
                    }();
                    static const bool s_cs_ubwc_2d = []() {
                        const char *e = std::getenv("NM_A750_CS_UBWC_2D");
                        return e && e[0] && e[0] != '0';
                    }();
                    const uint64_t slice_inv =
                        static_cast<uint64_t>(gx) * static_cast<uint64_t>(lx) *
                        static_cast<uint64_t>(gy) * static_cast<uint64_t>(ly);
                    const bool z_col_3d_ok = !cs_cur.writes_3d_image ||
                        (lz == 1u && slice_inv > 16384ULL);
                    const bool desired_z_first = cs_cur.compiled_wg_rast_z_first &&
                        (s_no_cs_ubwc_tile || (z_col_3d_ok && !(s_cs_ubwc_2d && gz == 1u && lz == 1u)));
                    const uint32_t desired_tile_h = (!s_no_cs_ubwc_tile && !desired_z_first)
                        ? (16u >> std::min<uint32_t>(__builtin_ctz(ly ? ly : 1u), 4u))
                        : ((ly % 8u == 0u) ? 3u :
                           (ly % 4u == 0u) ? 5u :
                           (ly % 2u == 0u) ? 9u : 17u);
                    st = writer.sync_compute_threadsize(desired_t128, desired_tile_h,
                                                        desired_z_first ? 1 : 0);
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
                if (prof_is_armed() && t_prof.entries.size() < 512u) {
                    st = emit_prof_ts(writer, prof_cs_start);
                    if (st != NM_EMIT_OK) return st;
                }
                const uint32_t exec_cs[4] = {0, gx, gy, gz};
                st = writer.emit_pkt7(CP_EXEC_CS, exec_cs, 4);
                if (st != NM_EMIT_OK) return st;
                if (prof_is_armed() && prof_cs_start != UINT32_MAX && t_prof.entries.size() < 512u) {
                    uint32_t prof_cs_end = UINT32_MAX;
                    st = emit_prof_ts(writer, prof_cs_end);
                    if (st != NM_EMIT_OK) return st;
                    const auto &cs_st = writer.compute_state();
                    NmPm4PassProfileEntry pe{};
                    pe.kind = 3u;
                    pe.width = gx;
                    pe.height = gy;
                    pe.draws = static_cast<uint16_t>(std::min<uint32_t>(gz, 65535u));
                    pe.c0_fmt = static_cast<uint16_t>(std::min<uint32_t>(lx * ly * lz, 65535u));
                    pe.fs_stats = (std::min<uint32_t>(cs_st.full_regs, 63u)) |
                                  ((std::min<uint32_t>(cs_st.shared_size_blocks, 63u)) << 6u) |
                                  ((cs_st.pvtmem_size_per_item > 0u) ? (1u << 12u) : 0u) |
                                  (!cs_st.thread128 ? (1u << 13u) : 0u) |
                                  ((std::min<uint32_t>(cs_st.instrlen, 1023u)) << 17u);
                    pe.ts_start_slot = prof_cs_start;
                    pe.ts_end_slot = prof_cs_end;
                    pe.barriers_before = t_prof.cur_barriers;
                    t_prof.cur_barriers = 0u;
                    t_prof.entries.push_back(pe);
                }
                if (cs_cmd_writes_image(ci, writer.is_a750())) {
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
                    56u + (const_vec4s > 0 ? (4u + const_dwords) : 0u) +
                    (need_scratch_copy ? 32u : 0u) + (cs_instrlen_wa ? 8u : 0u);

                st = writer.ensure_budget(worst_case, n_bos + 3, n_relocs, NM_IB_SEG_CONTAINS_COMPUTE);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                st = writer.emit_disable_all_draw_states();
                if (st != NM_EMIT_OK) return st;

                // Ensure any prior GPU writes to the indirect dispatch buffer are visible to CP.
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
                                    payload_base + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, stack_pkt, pkt_words);
                    } else {
                        static thread_local std::vector<uint32_t> tls_load_pkt;
                        tls_load_pkt.resize(pkt_words);
                        tls_load_pkt[0] = static_cast<uint32_t>(ls0.value);
                        tls_load_pkt[1] = 0u;
                        tls_load_pkt[2] = 0u;
                        std::memcpy(tls_load_pkt.data() + 3,
                                    payload_base + cmd.payload_offset,
                                    cmd.payload_bytes);
                        st = writer.emit_pkt7(CP_LOAD_STATE6_FRAG, tls_load_pkt.data(), pkt_words);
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
                        st = writer.emit_a740_safe_uche_invalidate();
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

                {
                    static const bool s_disable_cs_w64_small_tpg_i = []() {
                        const char *e = std::getenv("NM_DISABLE_CS_W64_SMALL_TPG");
                        return e && e[0] && e[0] != '0';
                    }();
                    const auto &cs_cur = writer.compute_state();
                    const uint64_t tpg_ind = static_cast<uint64_t>(lx) * static_cast<uint64_t>(ly) * static_cast<uint64_t>(lz);
                    const bool desired_t128 = cs_cur.compiled_thread128 &&
                        (s_disable_cs_w64_small_tpg_i || cs_cur.uses_subgroups ||
                         cs_cur.round_robin_mode || cs_cur.pvtmem_size_per_item != 0u ||
                         tpg_ind > 64u);
                    static const bool s_no_cs_ubwc_tile_i = []() {
                        const char *e = std::getenv("NM_A750_NO_CS_UBWC_TILE");
                        return e && e[0] && e[0] != '0';
                    }();
                    const bool desired_z_first = cs_cur.compiled_wg_rast_z_first &&
                        (s_no_cs_ubwc_tile_i || !cs_cur.writes_3d_image || lz == 1u);
                    const uint32_t desired_tile_h = (!s_no_cs_ubwc_tile_i && !desired_z_first)
                        ? (16u >> std::min<uint32_t>(__builtin_ctz(ly ? ly : 1u), 4u))
                        : ((ly % 8u == 0u) ? 3u :
                           (ly % 4u == 0u) ? 5u :
                           (ly % 2u == 0u) ? 9u : 17u);
                    st = writer.sync_compute_threadsize(desired_t128, desired_tile_h,
                                                        desired_z_first ? 1 : 0);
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
                uint32_t prof_csi_start = UINT32_MAX;
                if (prof_is_armed() && t_prof.entries.size() < 512u) {
                    st = emit_prof_ts(writer, prof_csi_start);
                    if (st != NM_EMIT_OK) return st;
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
                if (prof_is_armed() && prof_csi_start != UINT32_MAX && t_prof.entries.size() < 512u) {
                    uint32_t prof_csi_end = UINT32_MAX;
                    st = emit_prof_ts(writer, prof_csi_end);
                    if (st != NM_EMIT_OK) return st;
                    const auto &cs_st = writer.compute_state();
                    NmPm4PassProfileEntry pe{};
                    pe.kind = 5u;
                    pe.width = lx;
                    pe.height = ly;
                    pe.draws = static_cast<uint16_t>(std::min<uint32_t>(lz, 65535u));
                    pe.flags = need_scratch_copy ? 1u : 0u;
                    pe.c0_fmt = static_cast<uint16_t>(std::min<uint32_t>(lx * ly * lz, 65535u));
                    pe.fs_stats = (std::min<uint32_t>(cs_st.full_regs, 63u)) |
                                  ((std::min<uint32_t>(cs_st.shared_size_blocks, 63u)) << 6u) |
                                  ((cs_st.pvtmem_size_per_item > 0u) ? (1u << 12u) : 0u) |
                                  (!cs_st.thread128 ? (1u << 13u) : 0u) |
                                  ((std::min<uint32_t>(cs_st.instrlen, 1023u)) << 17u);
                    pe.ts_start_slot = prof_csi_start;
                    pe.ts_end_slot = prof_csi_end;
                    pe.barriers_before = t_prof.cur_barriers;
                    t_prof.cur_barriers = 0u;
                    t_prof.entries.push_back(pe);
                }
                if (cs_cmd_writes_image(ci, writer.is_a750())) {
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
                const uint64_t dst_va = cmd.inline_args[0];
                const uint64_t size_bytes = cmd.inline_args[1];
                invalidate_lrz_dst_va(cmd, dst_va, size_bytes);
                const uint32_t fill_dword = static_cast<uint32_t>(cmd.inline_args[2]);
                if (dst_va == 0 || size_bytes == 0) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                // v228: Arbitrary 1-byte aligned fillBuffer directly on Adreno 750 A2D (FMT6_8_UINT)
                // so unaligned fills never seal batches or stall the serial submit thread on CPU fallback.
                if (((dst_va | size_bytes) & 3u) != 0u) {
                    const uint32_t fill_byte = fill_dword & 0xFFu;
                    const uint32_t clr_vals[4] = {fill_byte, fill_byte, fill_byte, fill_byte};
                    const uint32_t zero_flags[3] = {0u, 0u, 0u};
                    uint64_t cur_va = dst_va;
                    uint64_t rem = size_bytes;
                    while (rem > 0u) {
                        uint64_t dst_base = cur_va & ~63ULL;
                        uint32_t dst_x = static_cast<uint32_t>(cur_va & 63ULL);
                        uint32_t w = 0u;
                        uint32_t h = 1u;
                        uint32_t dst_pitch = 0u;
                        if (dst_x == 0u && rem >= 4096u) {
                            w = 4096u;
                            h = static_cast<uint32_t>(std::min<uint64_t>(rem / 4096u, 4096u));
                            dst_pitch = 4096u;
                        } else if (dst_x > 0u && rem >= 4096u) {
                            w = 64u - dst_x;
                            h = 1u;
                            dst_pitch = 64u;
                        } else {
                            w = static_cast<uint32_t>(std::min<uint64_t>(rem, 8192u));
                            h = 1u;
                            dst_pitch = (dst_x + w + 63u) & ~63u;
                        }
                        const uint64_t chunk_bytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
                        st = writer.ensure_budget(64, n_bos + 1, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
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
                            .rotate = ROTATE_0, .solid_color = true, .color_format = FMT6_8_UINT,
                            .scissor = true, .mask = 0xFu, .ifmt = R2D_INT8, .raster_mode = TYPE_TILED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
                            A7XX, .rotate = ROTATE_0, .solid_color = true, .color_format = FMT6_8_UINT,
                            .scissor = true, .mask = 0xFu, .ifmt = R2D_INT8, .raster_mode = TYPE_TILED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
                            A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
                            A7XX, .half_precision = false, .ifmt_type = OUTPUT_IFMT_2D_UINT,
                            .color_format = FMT6_8_UINT, .srgb = false, .mask = 0xFu));
                        if (st != NM_EMIT_OK) return st;
                        const auto clr0 = A6XX_RB_A2D_CLEAR_COLOR_DW0(.dword = fill_byte);
                        st = writer.emit_pkt4(clr0.reg, clr_vals, 4);
                        if (st != NM_EMIT_OK) return st;
                        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                            .color_format = FMT6_8_UINT, .tile_mode = TILE6_LINEAR, .color_swap = WZYX,
                            .flags = false, .srgb = false, .samples = MSAA_ONE);
                        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
                        const uint32_t dst_regs[4] = {
                            static_cast<uint32_t>(dst_info.value),
                            static_cast<uint32_t>(dst_base & 0xFFFFFFFFu),
                            static_cast<uint32_t>((dst_base >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(dst_pitch_r.value),
                        };
                        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;
                        const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = dst_x, .y = 0u);
                        const auto br = GRAS_A2D_DEST_BR(A7XX, .x = dst_x + w - 1u, .y = h - 1u);
                        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
                        st = writer.emit_pkt4(tl.reg, rect, 2);
                        if (st != NM_EMIT_OK) return st;
                        const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = 0);
                        const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(w - 1u));
                        const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = 0);
                        const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(h - 1u));
                        const uint32_t src_win[4] = {
                            static_cast<uint32_t>(sx0.value), static_cast<uint32_t>(sx1.value),
                            static_cast<uint32_t>(sy0.value), static_cast<uint32_t>(sy1.value),
                        };
                        st = writer.emit_pkt4(sx0.reg, src_win, 4);
                        if (st != NM_EMIT_OK) return st;
                        const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = dst_x, .y = 0u);
                        const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = dst_x + w - 1u, .y = h - 1u);
                        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
                        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                        if (st != NM_EMIT_OK) return st;
                        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
                        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                        if (st != NM_EMIT_OK) return st;
                        cur_va += chunk_bytes;
                        rem -= chunk_bytes;
                    }
                    st = writer.ensure_budget(80, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_a740_barrier(true, true, true);
                    if (st != NM_EMIT_OK) return st;
                    break;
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
                    st = writer.ensure_budget(4, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_a740_cp_blit_pre_sync();
                    if (st != NM_EMIT_OK) return st;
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
                    st = writer.ensure_budget(80, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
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
                        st = writer.ensure_budget(80, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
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
                    ((commands[ci + 1u].inline_args[0] & 63u) == 0u) &&
                    ((commands[ci + 1u].inline_args[1] & 3u) == 0u);
                if (used_a2d && (rem > 0 || !next_is_pure_a2d_fill)) {
                    const auto previous = writer.segment_count();
                    st = writer.ensure_budget(80, n_bos, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    if (previous != writer.segment_count()) {
                        st = attach_cmd_refs();
                        if (st != NM_EMIT_OK) return st;
                    }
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
                const uint64_t src_va = cmd.inline_args[0];
                const uint64_t dst_va = cmd.inline_args[1];
                const uint64_t size_bytes = cmd.inline_args[2];
                invalidate_lrz_dst_va(cmd, dst_va, size_bytes);
                if (src_va == 0 || dst_va == 0 || size_bytes == 0) {
                    fprintf(stderr, "[NM-PM4-ALIGN] BLIT_COPY_BUFFER src=0x%llx dst=0x%llx sz=%llu\n",
                            (unsigned long long)src_va, (unsigned long long)dst_va, (unsigned long long)size_bytes);
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const bool non_overlapping =
                    (dst_va >= src_va + size_bytes) || (src_va >= dst_va + size_bytes);
                auto is_unaligned_byte_copy_cmd = [&](const NmCommandRecord &c) -> bool {
                    if (c.opcode != NM_CMD_BLIT_COPY_BUFFER) return false;
                    const uint64_t s = c.inline_args[0], d = c.inline_args[1], sz = c.inline_args[2];
                    if (s == 0 || d == 0 || sz == 0 || ((s | d | sz) & 3u) == 0u) return false;
                    return (d >= s + sz) || (s >= d + sz);
                };
                const bool disable_cp_memcpy = sDisableCpMemcpy;
                static const bool log_blit_stats = []() {
                    const char *v = getenv("NATIVE_METAL_LOG_BLIT_STATS");
                    return v && v[0] && v[0] != '0';
                }();
                static std::atomic<uint64_t> g_cb_a2d_n{0}, g_cb_a2d_b{0}, g_cb_cp_n{0}, g_cb_cp_b{0}, g_cb_unaligned_b{0};
                auto is_a2d_copy_buf_cmd = [&](const NmCommandRecord &c) -> bool {
                    return is_a2d_copy_buf_rec(c);
                };
                // v228: Arbitrary 1-byte aligned non-overlapping buffer copy directly on Adreno 750
                // A2D (FMT6_8_UINT). Eliminates kNMV2SegCpuBlit synchronous GPU drains on the serial
                // submit thread that caused 50-75 ms period-3/5 frame-time spikes in Cyberpunk 2077!
                if (((src_va | dst_va | size_bytes) & 3u) != 0u) {
                    if (!non_overlapping) {
                        fprintf(stderr, "[NM-PM4-ALIGN] overlapping unaligned BLIT_COPY_BUFFER src=0x%llx dst=0x%llx sz=%llu\n",
                                (unsigned long long)src_va, (unsigned long long)dst_va, (unsigned long long)size_bytes);
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    const uint32_t zero_flags[3] = {0u, 0u, 0u};
                    const uint32_t src_flag_reg = __TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A7XX>({}).reg;
                    uint64_t cur_src = src_va;
                    uint64_t cur_dst = dst_va;
                    uint64_t rem = size_bytes;
                    while (rem > 0u) {
                        const uint64_t src_base = cur_src & ~63ULL;
                        const uint64_t dst_base = cur_dst & ~63ULL;
                        const uint32_t src_x = static_cast<uint32_t>(cur_src & 63ULL);
                        const uint32_t dst_x = static_cast<uint32_t>(cur_dst & 63ULL);
                        uint32_t w = 0u;
                        uint32_t h = 1u;
                        uint32_t src_pitch = 0u;
                        uint32_t dst_pitch = 0u;
                        if (src_x == 0u && dst_x == 0u && rem >= 4096u) {
                            w = 4096u;
                            h = static_cast<uint32_t>(std::min<uint64_t>(rem / 4096u, 4096u));
                            src_pitch = 4096u;
                            dst_pitch = 4096u;
                        } else if (src_x == dst_x && src_x > 0u && rem >= 4096u) {
                            w = 64u - src_x;
                            h = 1u;
                            src_pitch = 64u;
                            dst_pitch = 64u;
                        } else {
                            w = static_cast<uint32_t>(std::min<uint64_t>(rem, 8192u));
                            h = 1u;
                            src_pitch = (src_x + w + 63u) & ~63u;
                            dst_pitch = (dst_x + w + 63u) & ~63u;
                        }
                        const uint64_t chunk_bytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
                        st = writer.ensure_budget(80, n_bos + 2, n_relocs, NM_IB_SEG_CONTAINS_BLIT);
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
                            .rotate = ROTATE_0, .color_format = FMT6_8_UINT, .scissor = true,
                            .mask = 0xFu, .ifmt = R2D_INT8, .raster_mode = TYPE_TILED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(GRAS_A2D_BLT_CNTL(
                            A7XX, .rotate = ROTATE_0, .color_format = FMT6_8_UINT, .scissor = true,
                            .mask = 0xFu, .ifmt = R2D_INT8, .raster_mode = TYPE_TILED));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(TPL1_A2D_BLT_CNTL(
                            A7XX, .type = A6XX_TEX_2D, .start_offset_texels = 0));
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_reg32(SP_A2D_OUTPUT_INFO(
                            A7XX, .half_precision = false, .ifmt_type = OUTPUT_IFMT_2D_UINT,
                            .color_format = FMT6_8_UINT, .srgb = false, .mask = 0xFu));
                        if (st != NM_EMIT_OK) return st;

                        const auto src_info = TPL1_A2D_SRC_TEXTURE_INFO(
                            A7XX, .color_format = FMT6_8_UINT, .tile_mode = TILE6_LINEAR,
                            .color_swap = WZYX, .flags = false, .srgb = false, .samples = MSAA_ONE,
                            .unk20 = true, .unk22 = true);
                        const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = src_x + w, .height = h);
                        const auto src_pitch_r = TPL1_A2D_SRC_TEXTURE_PITCH(A7XX, .pitch = src_pitch);
                        const uint32_t src_regs[5] = {
                            static_cast<uint32_t>(src_info.value),
                            static_cast<uint32_t>(src_size.value),
                            static_cast<uint32_t>(src_base & 0xFFFFFFFFu),
                            static_cast<uint32_t>((src_base >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(src_pitch_r.value),
                        };
                        st = writer.emit_pkt4(src_info.reg, src_regs, 5);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_pkt4(src_flag_reg, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                            .color_format = FMT6_8_UINT, .tile_mode = TILE6_LINEAR,
                            .color_swap = WZYX, .flags = false, .srgb = false, .samples = MSAA_ONE);
                        const auto dst_pitch_r = A6XX_RB_A2D_DEST_BUFFER_PITCH(.rb_a2d_dest_buffer_pitch = dst_pitch);
                        const uint32_t dst_regs[4] = {
                            static_cast<uint32_t>(dst_info.value),
                            static_cast<uint32_t>(dst_base & 0xFFFFFFFFu),
                            static_cast<uint32_t>((dst_base >> 32u) & 0xFFFFFFFFu),
                            static_cast<uint32_t>(dst_pitch_r.value),
                        };
                        st = writer.emit_pkt4(dst_info.reg, dst_regs, 4);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, zero_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = dst_x, .y = 0u);
                        const auto br = GRAS_A2D_DEST_BR(A7XX, .x = dst_x + w - 1u, .y = h - 1u);
                        const uint32_t rect[2] = {static_cast<uint32_t>(tl.value), static_cast<uint32_t>(br.value)};
                        st = writer.emit_pkt4(tl.reg, rect, 2);
                        if (st != NM_EMIT_OK) return st;

                        const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = static_cast<int32_t>(src_x));
                        const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(src_x + w - 1u));
                        const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = 0);
                        const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(h - 1u));
                        const uint32_t src_win[4] = {
                            static_cast<uint32_t>(sx0.value), static_cast<uint32_t>(sx1.value),
                            static_cast<uint32_t>(sy0.value), static_cast<uint32_t>(sy1.value),
                        };
                        st = writer.emit_pkt4(sx0.reg, src_win, 4);
                        if (st != NM_EMIT_OK) return st;

                        const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = dst_x, .y = 0u);
                        const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = dst_x + w - 1u, .y = h - 1u);
                        const uint32_t scissor[2] = {static_cast<uint32_t>(sc_tl.value), static_cast<uint32_t>(sc_br.value)};
                        st = writer.emit_pkt4(sc_tl.reg, scissor, 2);
                        if (st != NM_EMIT_OK) return st;

                        const uint32_t blit_w = static_cast<uint32_t>(CP_BLIT_0(.op = BLIT_OP_SCALE).value);
                        st = writer.emit_pkt7(CP_BLIT, &blit_w, 1);
                        if (st != NM_EMIT_OK) return st;

                        cur_src += chunk_bytes;
                        cur_dst += chunk_bytes;
                        rem -= chunk_bytes;
                    }
                    const bool next_is_a2d_copy =
                        (ci + 1u < hdr.command_count) &&
                        (is_a2d_copy_buf_cmd(commands[ci + 1u]) || is_unaligned_byte_copy_cmd(commands[ci + 1u]));
                    if (!next_is_a2d_copy) {
                        st = writer.ensure_budget(80, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_a740_barrier(true, true, true);
                        if (st != NM_EMIT_OK) return st;
                    }
                    break;
                }
                const uint64_t total_dwords = size_bytes / 4u;
                auto emit_m2m_span = [&](uint64_t s_va, uint64_t d_va, uint64_t span_bytes) -> NmEmitStatus {
                    if (span_bytes == 0u) return NM_EMIT_OK;
                    NmEmitStatus pre_st = writer.ensure_budget(4, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (pre_st != NM_EMIT_OK) return pre_st;
                    pre_st = writer.emit_a740_cp_blit_pre_sync();
                    if (pre_st != NM_EMIT_OK) return pre_st;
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
                             is_unaligned_byte_copy_cmd(commands[ci + 1u]) ||
                             (!sDisableBlitCoalesce && rem == 0u &&
                              (is_b2t_a2d_rec(commands[ci + 1u]) ||
                               commands[ci + 1u].opcode == NM_CMD_BLIT_COPY_TEXTURE ||
                               commands[ci + 1u].opcode == NM_CMD_BLIT_CLEAR_TEXTURE)));
                        if (!next_is_a2d_blit) {
                            st = writer.ensure_budget(80, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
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
                    auto is_legacy_cp_copy_buf = [&](const NmCommandRecord &c) -> bool {
                        if (c.opcode != NM_CMD_BLIT_COPY_BUFFER || is_a2d_copy_buf_cmd(c) ||
                            is_unaligned_byte_copy_cmd(c)) {
                            return false;
                        }
                        const uint64_t s = c.inline_args[0], d = c.inline_args[1], sz = c.inline_args[2];
                        if (s == 0 || d == 0 || sz < 64ULL || ((s | d | sz) & 3u) != 0u) return false;
                        return (d >= s + sz) || (s >= d + sz);
                    };
                    const bool prev_is_cp_copy = sDisableBlitCoalesce
                        ? ((ci > 0u) && is_legacy_cp_copy_buf(commands[ci - 1u]))
                        : prev_in_cp_memcpy_run(ci);
                    const bool next_is_cp_copy = sDisableBlitCoalesce
                        ? ((ci + 1u < hdr.command_count) && is_legacy_cp_copy_buf(commands[ci + 1u]))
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
                            st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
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
                            st = writer.emit_a740_safe_uche_invalidate();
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
                {
                    const bool next_is_copy_buf =
                        (ci + 1u < hdr.command_count) &&
                        (commands[ci + 1u].opcode == NM_CMD_BLIT_COPY_BUFFER);
                    if (!next_is_copy_buf) {
                        st = writer.ensure_budget(12, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
                        if (st != NM_EMIT_OK) return st;
                        st = writer.emit_a740_safe_uche_invalidate();
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                break;
            }

            case NM_CMD_BLIT_CLEAR_TEXTURE: {
                BarrierOriginScope origin_a2d(writer, NmBarrierOrigin::A2dBlit);
                const uint64_t dst_va = cmd.inline_args[0];
                invalidate_lrz_dst_va(cmd, dst_va, 0ULL);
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
                if (dst_pixel_va != dst_va) {
                    invalidate_lrz_dst_va(cmd, dst_pixel_va, 0ULL);
                }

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
                // Phase 3 Layer 8A: Hardware A2D Buffer <-> Texture region copy (Linear, TILED_6_3, UBWC_4),
                // plus 4B-aligned CP_MEM_TO_MEM row copy when Linear <-> Linear is not 64B-aligned.
                if (cmd.payload_bytes < sizeof(NmBufferTextureCopyPayload)) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                NmBufferTextureCopyPayload cp{};
                std::memcpy(&cp, payload_base + cmd.payload_offset, sizeof(cp));
                if (cmd.opcode == NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE) {
                    invalidate_lrz_dst_va(cmd, cp.tex_va, 0ULL);
                } else {
                    invalidate_lrz_dst_va(cmd, cp.buf_va, 0ULL);
                }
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
                    const bool disable_b2t_cp_memcpy = sDisableCpMemcpy;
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
                        // Adreno 7xx CP_MEMCPY (0x75): 4B-aligned bulk DMA copy (6 dwords per up-to-256KiB chunk).
                        // Coalesce WFI + UCHE invalidate across consecutive CopyBuf/B2T/T2B CP_MEMCPY runs.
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
                                st = writer.emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0);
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
                                st = writer.emit_a740_safe_uche_invalidate();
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

                    st = writer.ensure_budget(4, 0, 0, NM_IB_SEG_CONTAINS_BLIT);
                    if (st != NM_EMIT_OK) return st;
                    st = writer.emit_a740_cp_blit_pre_sync();
                    if (st != NM_EMIT_OK) return st;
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
                uint64_t tex_pixel_va = cp.tex_va;
                uint64_t tex_flag_va = cp.tex_va;
                if (tex_ubwc && (cp.flags & 1u) != 0u) {
                    const uint64_t ex_px = cmd.inline_args[2];
                    const uint64_t ex_fl = cmd.inline_args[3];
                    const uint32_t ex_fp = static_cast<uint32_t>(cmd.inline_args[4] & 0xFFFFFFFFu);
                    const uint32_t ex_fls = static_cast<uint32_t>(cmd.inline_args[4] >> 32u);
                    uint32_t bw = 0u, bh = 0u, ucpp = 0u, pa_rel = 0u, h_al = 0u;
                    st = nm_a740_ubwc4_format_info(cp.pixel_format, 1u, &bw, &bh, &ucpp, &pa_rel, &h_al);
                    if (st != NM_EMIT_OK) return st;
                    const uint32_t pa_bytes = 1u << (pa_rel + 6u);
                    if (ex_px == 0ULL || (ex_px & 0xFFFULL) != 0ULL ||
                        ex_fl == 0ULL || (ex_fl & 0xFFFULL) != 0ULL ||
                        ex_fp == 0u || (ex_fp & 63u) != 0u || ((ex_fp >> 6u) & 0xFFFFFF80u) != 0u ||
                        ex_fls == 0u || (ex_fls & 4095u) != 0u ||
                        (cp.tex_bytes_per_row % pa_bytes) != 0u) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    tex_pixel_va = ex_px;
                    tex_flag_va = ex_fl;
                    tex_ubwc_layout.flag_pitch_reg_val = static_cast<uint32_t>(
                        A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(.pitch = ex_fp, .array_pitch = ex_fls >> 2u).value);
                } else if (tex_ubwc) {
                    st = nm_a740_validate_ubwc4_surface(
                        cp.tex_va, cp.tex_size_bytes, cp.tex_size_bytes != 0 ? 1u : 0u,
                        cp.tex_width, cp.tex_height, cp.tex_bytes_per_row,
                        cp.pixel_format, 1u, 1u, 1u, &tex_ubwc_layout);
                    if (st != NM_EMIT_OK) return st;
                    tex_pixel_va = cp.tex_va + tex_ubwc_layout.pixel_offset;
                    tex_flag_va = cp.tex_va;
                } else if (cp.tex_layout == NM_LAYOUT_TILED_6_3) {
                    NmA740Tiled63Layout tiled{};
                    st = nm_a740_validate_tiled63_surface(
                        cp.tex_va, cp.tex_size_bytes, cp.tex_size_bytes != 0 ? 1u : 0u,
                        cp.tex_width, cp.tex_height, cp.tex_bytes_per_row,
                        cp.pixel_format, 1u, 1u, &tiled);
                    if (st != NM_EMIT_OK) return st;
                }
                if (b2t && tex_pixel_va != cp.tex_va) {
                    invalidate_lrz_dst_va(cmd, tex_pixel_va, 0ULL);
                }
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
                    src_ubwc ? static_cast<uint32_t>(tex_flag_va & 0xFFFFFFFFu) : 0u,
                    src_ubwc ? static_cast<uint32_t>((tex_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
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
                    dst_ubwc ? static_cast<uint32_t>(tex_flag_va & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? static_cast<uint32_t>((tex_flag_va >> 32u) & 0xFFFFFFFFu) : 0u,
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
                const uint64_t src_va = cmd.inline_args[0];
                const uint64_t dst_va = cmd.inline_args[1];
                invalidate_lrz_dst_va(cmd, dst_va, 0ULL);
                uint32_t width = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                uint32_t height = static_cast<uint32_t>(cmd.inline_args[2] >> 32);
                const uint32_t src_stride = static_cast<uint32_t>(cmd.inline_args[3] & 0xFFFFFFFFu);
                const uint32_t dst_stride = static_cast<uint32_t>(cmd.inline_args[3] >> 32);
                uint16_t src_fmt = static_cast<uint16_t>(cmd.inline_args[4] & 0xFFFFu);
                uint16_t dst_fmt = static_cast<uint16_t>((cmd.inline_args[4] >> 16) & 0xFFFFu);
                const uint16_t src_layout = static_cast<uint16_t>((cmd.inline_args[4] >> 32) & 0xFFFFu);
                const uint16_t dst_layout = static_cast<uint16_t>((cmd.inline_args[4] >> 48) & 0xFFFFu);
                const uint32_t rot_mode =
                    (static_cast<uint32_t>(cmd.flags) >> NM_CMD_FLAG_BLIT_ROTATE_SHIFT) & 3u;
                enum a6xx_rotation hw_rot = ROTATE_0;
                switch (rot_mode) {
                    case 1u: hw_rot = ROTATE_90; break;
                    case 2u: hw_rot = ROTATE_180; break;
                    case 3u: hw_rot = ROTATE_270; break;
                    default: hw_rot = ROTATE_0; break;
                }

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
                struct ExplicitCopyUbwc {
                    uint64_t src_pixel_va, src_flag_va, dst_pixel_va, dst_flag_va;
                    uint32_t src_flag_pitch, src_flag_layer_size, dst_flag_pitch, dst_flag_layer_size;
                };
                struct CopyTextureRectExt {
                    uint32_t src_full_w, src_full_h, src_x, src_y;
                    uint32_t dst_full_w, dst_full_h, dst_x, dst_y;
                };
                static_assert(sizeof(ExplicitCopyUbwc) == 48u, "ExplicitCopyUbwc size");
                static_assert(sizeof(CopyTextureRectExt) == 32u, "CopyTextureRectExt size");
                ExplicitCopyUbwc ex_cu{};
                if (cmd.payload_bytes >= sizeof(ExplicitCopyUbwc)) {
                    std::memcpy(&ex_cu, payload_base + cmd.payload_offset, sizeof(ex_cu));
                }
                const bool has_rect_ext =
                    cmd.payload_bytes >= sizeof(ExplicitCopyUbwc) + sizeof(CopyTextureRectExt);
                uint32_t src_full_w = width, src_full_h = height, src_x = 0u, src_y = 0u;
                uint32_t dst_full_w = (rot_mode == 1u || rot_mode == 3u) ? height : width;
                uint32_t dst_full_h = (rot_mode == 1u || rot_mode == 3u) ? width : height;
                uint32_t dst_x = 0u, dst_y = 0u;
                if (has_rect_ext) {
                    if (rot_mode != 0u) {
                        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                    }
                    CopyTextureRectExt ex_rect{};
                    std::memcpy(&ex_rect, payload_base + cmd.payload_offset + sizeof(ExplicitCopyUbwc), sizeof(ex_rect));
                    src_full_w = ex_rect.src_full_w;
                    src_full_h = ex_rect.src_full_h;
                    src_x = ex_rect.src_x;
                    src_y = ex_rect.src_y;
                    dst_full_w = ex_rect.dst_full_w;
                    dst_full_h = ex_rect.dst_full_h;
                    dst_x = ex_rect.dst_x;
                    dst_y = ex_rect.dst_y;
                    if (src_full_w == 0u || src_full_h == 0u || dst_full_w == 0u || dst_full_h == 0u) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                    if (static_cast<uint64_t>(src_x) + static_cast<uint64_t>(width) > src_full_w ||
                        static_cast<uint64_t>(src_y) + static_cast<uint64_t>(height) > src_full_h ||
                        static_cast<uint64_t>(dst_x) + static_cast<uint64_t>(width) > dst_full_w ||
                        static_cast<uint64_t>(dst_y) + static_cast<uint64_t>(height) > dst_full_h) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                }
                uint32_t src_bc_bw = 1u, src_bc_bh = 1u, dst_bc_bw = 1u, dst_bc_bh = 1u;
                const uint16_t src_bc_alias = bc_raw_copy_alias_format(src_fmt, src_bc_bw, src_bc_bh);
                const uint16_t dst_bc_alias = bc_raw_copy_alias_format(dst_fmt, dst_bc_bw, dst_bc_bh);
                if (src_bc_alias != NM_FMT_NONE || dst_bc_alias != NM_FMT_NONE) {
                    if (src_bc_alias == NM_FMT_NONE || dst_bc_alias == NM_FMT_NONE ||
                        src_bc_alias != dst_bc_alias ||
                        src_bc_bw != dst_bc_bw || src_bc_bh != dst_bc_bh ||
                        rot_mode != 0u ||
                        src_layout == NM_LAYOUT_UBWC_4 || dst_layout == NM_LAYOUT_UBWC_4) {
                        return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                    }
                    if ((src_x % src_bc_bw) != 0u || (src_y % src_bc_bh) != 0u ||
                        (dst_x % dst_bc_bw) != 0u || (dst_y % dst_bc_bh) != 0u) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    if (src_layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        st = nm_a740_validate_tiled63_surface(
                            src_va, 0u, 0u, src_full_w, src_full_h, src_stride, src_fmt, 1u, 1u, &tiled);
                        if (st != NM_EMIT_OK) return st;
                    }
                    if (dst_layout == NM_LAYOUT_TILED_6_3) {
                        NmA740Tiled63Layout tiled{};
                        st = nm_a740_validate_tiled63_surface(
                            dst_va, 0u, 0u, dst_full_w, dst_full_h, dst_stride, dst_fmt, 1u, 1u, &tiled);
                        if (st != NM_EMIT_OK) return st;
                    }
                    src_fmt = src_bc_alias;
                    dst_fmt = dst_bc_alias;
                    width = (width + src_bc_bw - 1u) / src_bc_bw;
                    height = (height + src_bc_bh - 1u) / src_bc_bh;
                    src_full_w = (src_full_w + src_bc_bw - 1u) / src_bc_bw;
                    src_full_h = (src_full_h + src_bc_bh - 1u) / src_bc_bh;
                    dst_full_w = (dst_full_w + dst_bc_bw - 1u) / dst_bc_bw;
                    dst_full_h = (dst_full_h + dst_bc_bh - 1u) / dst_bc_bh;
                    src_x /= src_bc_bw;
                    src_y /= src_bc_bh;
                    dst_x /= dst_bc_bw;
                    dst_y /= dst_bc_bh;
                    const uint64_t min_src_row =
                        static_cast<uint64_t>(src_x + width) * static_cast<uint64_t>(pixel_format_bpp(src_fmt));
                    const uint64_t min_dst_row =
                        static_cast<uint64_t>(dst_x + width) * static_cast<uint64_t>(pixel_format_bpp(dst_fmt));
                    if (src_stride < min_src_row || dst_stride < min_dst_row) {
                        return NM_EMIT_ERR_INVALID_ARGUMENT;
                    }
                }
                const uint32_t dst_w = (rot_mode == 1u || rot_mode == 3u) ? height : width;
                const uint32_t dst_h = (rot_mode == 1u || rot_mode == 3u) ? width : height;
                enum a3xx_color_swap src_swap{}, dst_swap{};
                enum a6xx_2d_ifmt src_ifmt{}, dst_ifmt{};
                bool src_srgb = false, dst_srgb = false;
                const auto raw_src_fmt = map_copy_pixel_format(src_fmt, src_swap, src_ifmt, src_srgb);
                const auto raw_dst_fmt = map_copy_pixel_format(dst_fmt, dst_swap, dst_ifmt, dst_srgb);
                if (raw_src_fmt == FMT6_NONE || raw_dst_fmt == FMT6_NONE) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                // Mesa tu_clear_blit.cc:2289-2294 (#240.4): Metal copyFromTexture:toTexture: is a
                // bit-preserving raw transfer when source & destination share the same storage format
                // (e.g. BGRA8Unorm_sRGB <-> BGRA8Unorm, or SNORM8 -> SNORM8): never apply sRGB
                // EOTF/OETF conversion or SNORM 0x80->0x81 clamping on same-format copies!
                const bool raw_same_fmt_copy = (raw_src_fmt == raw_dst_fmt);
                const auto hw_src_fmt = raw_same_fmt_copy ? map_a2d_raw_copy_fmt(raw_src_fmt) : raw_src_fmt;
                const auto hw_dst_fmt = raw_same_fmt_copy ? map_a2d_raw_copy_fmt(raw_dst_fmt) : raw_dst_fmt;
                if (raw_same_fmt_copy) {
                    src_srgb = false;
                    dst_srgb = false;
                    if (dst_ifmt == R2D_UNORM8_SRGB) {
                        dst_ifmt = R2D_UNORM8;
                    }
                }
                bool src_ubwc = false, dst_ubwc = false;
                const auto src_tile = map_tile_mode(src_layout, src_ubwc);
                const auto dst_tile = map_tile_mode(dst_layout, dst_ubwc);
                NmA740Ubwc4Layout src_ubwc_layout{};
                NmA740Ubwc4Layout dst_ubwc_layout{};
                uint64_t src_pixel_va = src_va;
                uint64_t src_flag_va = src_va;
                uint64_t dst_pixel_va = dst_va;
                uint64_t dst_flag_va = dst_va;
                if (src_ubwc) {
                    if (ex_cu.src_flag_va != 0ULL) {
                        uint32_t bw = 0u, bh = 0u, ucpp = 0u, pa_rel = 0u, h_al = 0u;
                        st = nm_a740_ubwc4_format_info(src_fmt, 1u, &bw, &bh, &ucpp, &pa_rel, &h_al);
                        if (st != NM_EMIT_OK) return st;
                        const uint32_t pa_bytes = 1u << (pa_rel + 6u);
                        if (ex_cu.src_pixel_va == 0ULL || (ex_cu.src_pixel_va & 0xFFFULL) != 0ULL ||
                            (ex_cu.src_flag_va & 0xFFFULL) != 0ULL ||
                            ex_cu.src_flag_pitch == 0u || (ex_cu.src_flag_pitch & 63u) != 0u ||
                            ((ex_cu.src_flag_pitch >> 6u) & 0xFFFFFF80u) != 0u ||
                            ex_cu.src_flag_layer_size == 0u || (ex_cu.src_flag_layer_size & 4095u) != 0u ||
                            (src_stride % pa_bytes) != 0u) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        src_pixel_va = ex_cu.src_pixel_va;
                        src_flag_va = ex_cu.src_flag_va;
                        src_ubwc_layout.flag_pitch_reg_val = static_cast<uint32_t>(
                            A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(.pitch = ex_cu.src_flag_pitch,
                                                            .array_pitch = ex_cu.src_flag_layer_size >> 2u).value);
                    } else {
                        st = nm_a740_validate_ubwc4_surface(
                            src_va, 0u, 0u, src_full_w, src_full_h, src_stride, src_fmt, 1u, 1u, 1u, &src_ubwc_layout);
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t r = 0; r < cmd.resource_count; ++r) {
                            const auto &res = resources[cmd.resource_start + r];
                            if (res.gpu_addr.va == src_va && res.gpu_addr.size_bytes != 0 &&
                                res.gpu_addr.size_bytes < src_ubwc_layout.total_bo_bytes) {
                                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                            }
                        }
                        src_pixel_va = src_va + src_ubwc_layout.pixel_offset;
                        src_flag_va = src_va;
                    }
                }
                if (dst_ubwc) {
                    if (ex_cu.dst_flag_va != 0ULL) {
                        uint32_t bw = 0u, bh = 0u, ucpp = 0u, pa_rel = 0u, h_al = 0u;
                        st = nm_a740_ubwc4_format_info(dst_fmt, 1u, &bw, &bh, &ucpp, &pa_rel, &h_al);
                        if (st != NM_EMIT_OK) return st;
                        const uint32_t pa_bytes = 1u << (pa_rel + 6u);
                        if (ex_cu.dst_pixel_va == 0ULL || (ex_cu.dst_pixel_va & 0xFFFULL) != 0ULL ||
                            (ex_cu.dst_flag_va & 0xFFFULL) != 0ULL ||
                            ex_cu.dst_flag_pitch == 0u || (ex_cu.dst_flag_pitch & 63u) != 0u ||
                            ((ex_cu.dst_flag_pitch >> 6u) & 0xFFFFFF80u) != 0u ||
                            ex_cu.dst_flag_layer_size == 0u || (ex_cu.dst_flag_layer_size & 4095u) != 0u ||
                            (dst_stride % pa_bytes) != 0u) {
                            return NM_EMIT_ERR_INVALID_ALIGNMENT;
                        }
                        dst_pixel_va = ex_cu.dst_pixel_va;
                        dst_flag_va = ex_cu.dst_flag_va;
                        dst_ubwc_layout.flag_pitch_reg_val = static_cast<uint32_t>(
                            A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(.pitch = ex_cu.dst_flag_pitch,
                                                            .array_pitch = ex_cu.dst_flag_layer_size >> 2u).value);
                    } else {
                        st = nm_a740_validate_ubwc4_surface(
                            dst_va, 0u, 0u, dst_full_w, dst_full_h, dst_stride, dst_fmt, 1u, 1u, 1u, &dst_ubwc_layout);
                        if (st != NM_EMIT_OK) return st;
                        for (uint32_t r = 0; r < cmd.resource_count; ++r) {
                            const auto &res = resources[cmd.resource_start + r];
                            if (res.gpu_addr.va == dst_va && res.gpu_addr.size_bytes != 0 &&
                                res.gpu_addr.size_bytes < dst_ubwc_layout.total_bo_bytes) {
                                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                            }
                        }
                        dst_pixel_va = dst_va + dst_ubwc_layout.pixel_offset;
                        dst_flag_va = dst_va;
                    }
                }
                if (dst_pixel_va != dst_va) {
                    invalidate_lrz_dst_va(cmd, dst_pixel_va, 0ULL);
                }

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
                    .rotate = hw_rot,
                    .color_format = hw_dst_fmt,
                    .scissor = has_rect_ext,
                    .mask = 0xFu,
                    .ifmt = dst_ifmt,
                    .raster_mode = TYPE_TILED,
                );
                st = writer.emit_reg32(rb_blt);
                if (st != NM_EMIT_OK) return st;

                const auto gras_blt = GRAS_A2D_BLT_CNTL(
                    A7XX,
                    .rotate = hw_rot,
                    .color_format = hw_dst_fmt,
                    .scissor = has_rect_ext,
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
                const auto src_size = TPL1_A2D_SRC_TEXTURE_SIZE(A7XX, .width = src_full_w, .height = src_full_h);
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
                    src_ubwc ? static_cast<uint32_t>(src_flag_va & 0xFFFFFFFFu) : 0u,
                    src_ubwc ? static_cast<uint32_t>((src_flag_va >> 32) & 0xFFFFFFFFu) : 0u,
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
                    dst_ubwc ? static_cast<uint32_t>(dst_flag_va & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? static_cast<uint32_t>((dst_flag_va >> 32) & 0xFFFFFFFFu) : 0u,
                    dst_ubwc ? dst_ubwc_layout.flag_pitch_reg_val : 0u,
                };
                st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flag_words, 3);
                if (st != NM_EMIT_OK) return st;

                const auto tl = GRAS_A2D_DEST_TL(A7XX, .x = dst_x, .y = dst_y);
                const auto br = GRAS_A2D_DEST_BR(A7XX, .x = dst_x + dst_w - 1, .y = dst_y + dst_h - 1);
                const uint32_t rect[2] = {
                    static_cast<uint32_t>(tl.value),
                    static_cast<uint32_t>(br.value),
                };
                st = writer.emit_pkt4(tl.reg, rect, 2);
                if (st != NM_EMIT_OK) return st;

                const auto sx0 = GRAS_A2D_SRC_XMIN(A7XX, .gras_a2d_src_xmin = static_cast<int32_t>(src_x));
                const auto sx1 = GRAS_A2D_SRC_XMAX(A7XX, .gras_a2d_src_xmax = static_cast<int32_t>(src_x + width - 1u));
                const auto sy0 = GRAS_A2D_SRC_YMIN(A7XX, .gras_a2d_src_ymin = static_cast<int32_t>(src_y));
                const auto sy1 = GRAS_A2D_SRC_YMAX(A7XX, .gras_a2d_src_ymax = static_cast<int32_t>(src_y + height - 1u));
                const uint32_t src_win[4] = {
                    static_cast<uint32_t>(sx0.value),
                    static_cast<uint32_t>(sx1.value),
                    static_cast<uint32_t>(sy0.value),
                    static_cast<uint32_t>(sy1.value),
                };
                st = writer.emit_pkt4(sx0.reg, src_win, 4);
                if (st != NM_EMIT_OK) return st;

                const auto sc_tl = GRAS_A2D_SCISSOR_TL(A7XX, .x = dst_x, .y = dst_y);
                const auto sc_br = GRAS_A2D_SCISSOR_BR(A7XX, .x = dst_x + dst_w - 1, .y = dst_y + dst_h - 1);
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
                std::memcpy(&mp, payload_base + cmd.payload_offset, sizeof(mp));
                const bool mip_is_tiled63 = (mp.layout == NM_LAYOUT_TILED_6_3);
                const bool mip_is_ubwc = (mp.layout == NM_LAYOUT_UBWC_4);
                if (mp.layout != NM_LAYOUT_LINEAR && !mip_is_tiled63 && !mip_is_ubwc) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                if (mp.mip_levels < 2u || mp.mip_levels > 15u || mp.array_layers == 0u ||
                    mp.width0 == 0u || mp.height0 == 0u) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
                if (mp.base_va == 0ULL || (mp.base_va & (mip_is_ubwc ? 0xFFFULL : 0x3FULL)) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                const enum a6xx_tile_mode mip_tile = (mip_is_tiled63 || mip_is_ubwc) ? TILE6_3 : TILE6_LINEAR;
                enum a3xx_color_swap sw{};
                enum a6xx_2d_ifmt ifmt{};
                bool srgb = false;
                const enum a6xx_format hw_dst_fmt = map_pixel_format(mp.pixel_format, sw, ifmt, srgb);
                if (hw_dst_fmt == FMT6_NONE) {
                    return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
                }
                const enum a3xx_color_swap eff_sw = (mip_is_tiled63 || mip_is_ubwc) ? WZYX : sw;
                enum a3xx_color_swap src_sw = eff_sw;
                const enum a6xx_format hw_src_fmt =
                    map_a2d_src_fmt(mp.pixel_format, mip_tile, hw_dst_fmt, src_sw);
                const enum a6xx_format hw_sp_fmt = (hw_dst_fmt == FMT6_10_10_10_2_UNORM_DEST)
                    ? FMT6_16_16_16_16_FLOAT
                    : hw_dst_fmt;

                NmA740LinearMipLayout mip_layout{};
                NmA740Ubwc4MipLayout ubwc_mip{};
                if (mip_is_ubwc) {
                    st = nm_a740_compute_ubwc4_mip_layout(
                        mp.width0, mp.height0, mp.pixel_format, 1u,
                        mp.mip_levels, mp.array_layers, &ubwc_mip);
                    if (st != NM_EMIT_OK) return st;
                    if (mp.pitch0 != 0u && mp.pitch0 != ubwc_mip.base.pixel_pitch) {
                        return NM_EMIT_ERR_INVALID_ALIGNMENT;
                    }
                    if (mp.total_size_bytes < ubwc_mip.base.total_bo_bytes) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                } else {
                    st = mip_is_tiled63
                        ? nm_a740_compute_tiled63_mip_layout_ex(
                              mp.width0, mp.height0, mp.pixel_format,
                              mp.mip_levels, mp.array_layers, mp.pitch0, &mip_layout)
                        : nm_a740_compute_linear_mip_layout_ex(
                              mp.width0, mp.height0, mp.pixel_format,
                              mp.mip_levels, mp.array_layers, mp.pitch0, &mip_layout);
                    if (st != NM_EMIT_OK) return st;
                    if (mp.total_size_bytes < mip_layout.total_bo_bytes) {
                        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
                    }
                }

                bool attached_once = false;
                for (uint32_t layer = 0; layer < mp.array_layers; ++layer) {
                    const uint64_t layer_base = mip_is_ubwc
                        ? (mp.base_va + ubwc_mip.base.pixel_offset +
                           static_cast<uint64_t>(layer) * static_cast<uint64_t>(ubwc_mip.base.pixel_layer_size))
                        : (mp.base_va +
                           static_cast<uint64_t>(layer) * static_cast<uint64_t>(mip_layout.layer_size_bytes));
                    const uint64_t flag_layer_base = mip_is_ubwc
                        ? (mp.base_va +
                           static_cast<uint64_t>(layer) * static_cast<uint64_t>(ubwc_mip.base.flag_layer_size))
                        : 0ULL;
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
                        const uint64_t src_va = layer_base +
                            (mip_is_ubwc ? ubwc_mip.pixel_level_offset[lvl] : mip_layout.level_offset[lvl]);
                        const uint64_t dst_va = layer_base +
                            (mip_is_ubwc ? ubwc_mip.pixel_level_offset[lvl + 1u] : mip_layout.level_offset[lvl + 1u]);
                        const uint32_t src_pitch = mip_is_ubwc ? ubwc_mip.pixel_level_pitch[lvl] : mip_layout.level_pitch[lvl];
                        const uint32_t dst_pitch = mip_is_ubwc ? ubwc_mip.pixel_level_pitch[lvl + 1u] : mip_layout.level_pitch[lvl + 1u];
                        const uint64_t src_fva = mip_is_ubwc ? (flag_layer_base + ubwc_mip.flag_level_offset[lvl]) : 0ULL;
                        const uint64_t dst_fva = mip_is_ubwc ? (flag_layer_base + ubwc_mip.flag_level_offset[lvl + 1u]) : 0ULL;
                        const uint32_t src_fpitch_reg = mip_is_ubwc
                            ? static_cast<uint32_t>(A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
                                  .pitch = ubwc_mip.flag_level_pitch[lvl],
                                  .array_pitch = ubwc_mip.base.flag_layer_size >> 2u).value)
                            : 0u;
                        const uint32_t dst_fpitch_reg = mip_is_ubwc
                            ? static_cast<uint32_t>(A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
                                  .pitch = ubwc_mip.flag_level_pitch[lvl + 1u],
                                  .array_pitch = ubwc_mip.base.flag_layer_size >> 2u).value)
                            : 0u;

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
                            .tile_mode = mip_tile,
                            .color_swap = src_sw,
                            .flags = mip_is_ubwc,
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
                        const uint32_t src_flags[3] = {
                            mip_is_ubwc ? static_cast<uint32_t>(src_fva & 0xFFFFFFFFu) : 0u,
                            mip_is_ubwc ? static_cast<uint32_t>((src_fva >> 32u) & 0xFFFFFFFFu) : 0u,
                            src_fpitch_reg,
                        };
                        st = writer.emit_pkt4(src_flag_reg, src_flags, 3);
                        if (st != NM_EMIT_OK) return st;

                        const auto dst_info = A6XX_RB_A2D_DEST_BUFFER_INFO(
                            .color_format = hw_dst_fmt,
                            .tile_mode = mip_tile,
                            .color_swap = eff_sw,
                            .flags = mip_is_ubwc,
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

                        const uint32_t dst_flags[3] = {
                            mip_is_ubwc ? static_cast<uint32_t>(dst_fva & 0xFFFFFFFFu) : 0u,
                            mip_is_ubwc ? static_cast<uint32_t>((dst_fva >> 32u) & 0xFFFFFFFFu) : 0u,
                            dst_fpitch_reg,
                        };
                        st = writer.emit_pkt4(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_flags, 3);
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
                        st = writer.emit_a740_barrier_ex(true, true, true, NM_STAGE_BLIT, NM_STAGE_BLIT, 1u);
                        if (st != NM_EMIT_OK) return st;
                    }
                }
                break;
            }

            case NM_CMD_BARRIER: {
                if (prof_is_armed()) t_prof.cur_barriers++;
                if (writer.in_pass()) {
                    st = emit_render_pass_inner_cmd(writer, ci, false, cur_pass_state);
                    if (st != NM_EMIT_OK) return st;
                    break;
                }
                BarrierOriginScope origin(writer, NmBarrierOrigin::Planner);
                const bool flush = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_FLUSH) != 0;
                const bool inv = (cmd.flags & NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE) != 0;
                const uint32_t src_stages = static_cast<uint32_t>(cmd.inline_args[0] & 0xFFFFFFFFu);
                const uint32_t dst_stages = static_cast<uint32_t>(cmd.inline_args[1] & 0xFFFFFFFFu);
                const uint32_t res_hints = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                st = writer.ensure_budget(80, 0, 0, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                const bool dst_is_sp_only_or_generic =
                    (dst_stages == 0u) ||
                    ((dst_stages & ~(NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT)) == 0u);
                if (!sDisableCsUcheLookahead &&
                    !writer.in_pass() &&
                    dst_is_sp_only_or_generic &&
                    (res_hints & 64u) == 0u &&
                    (!writer.is_a750() || (res_hints & 8u) == 0u) &&
                    (a740_ubwc_uche_ok || (res_hints & 2u) == 0u) &&
                    (a740_ubwc_uche_ok ? writer.is_pure_uche_or_image_dirty() : writer.is_pure_uche_dirty()) &&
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
                st = writer.ensure_budget(8, n_bos + 1, n_relocs, 0);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;

                // Drain prior GPU work so CP_ALWAYS_ON_COUNTER reflects actual GPU pipeline
                // completion rather than CP frontend prefetch time, then wait for the 64-bit
                // memory write to land before any subsequent resolve/copy reads it.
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

                st = writer.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0);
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
                if (event_va == 0ULL) {
                    // Metal updateFence: is an intra-queue producer mark; all GPU commands are
                    // strictly ordered on the single Adreno ring, and waitForFence: / submit-end
                    // barriers perform the required consumer-side flush/invalidate without
                    // stalling independent encoders at the producer.
                    break;
                }
                if (event_va != 0ULL && (event_va & 7ULL) != 0ULL) {
                    return NM_EMIT_ERR_INVALID_ALIGNMENT;
                }
                st = writer.ensure_budget(76, n_bos + (event_va ? 1u : 0u), n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
                if (st != NM_EMIT_OK) return st;
                st = attach_cmd_refs();
                if (st != NM_EMIT_OK) return st;
                if (!sDisableCsUcheLookahead &&
                    event_va == 0ULL &&
                    writer.is_pure_uche_dirty() &&
                    next_work_is_direct_compute(ci)) {
                    st = writer.emit_a740_uche_coherent_barrier();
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
                st = writer.ensure_budget(80, n_bos + (event_va ? 1u : 0u), n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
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
                st = writer.ensure_budget(68, n_bos + 1, n_relocs, NM_IB_SEG_HAS_POST_BARRIER);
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
        if (is_prof_blit && prof_blit_start != UINT32_MAX && t_prof.entries.size() < 512u) {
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
                case NM_CMD_BLIT_COPY_TEXTURE: {
                    pe.width = static_cast<uint32_t>(cmd.inline_args[2] & 0xFFFFFFFFu);
                    pe.height = static_cast<uint32_t>(cmd.inline_args[2] >> 32);
                    pe.ds_fmt = static_cast<uint16_t>(cmd.inline_args[4] & 0xFFFFu);
                    const uint16_t src_lay = static_cast<uint16_t>((cmd.inline_args[4] >> 32u) & 0xFFFFu);
                    const uint16_t dst_lay = static_cast<uint16_t>((cmd.inline_args[4] >> 48u) & 0xFFFFu);
                    pe.mrt = static_cast<uint16_t>((src_lay & 0xFu) | ((dst_lay & 0xFu) << 4u));
                    if (dst_lay == NM_LAYOUT_UBWC_4) pe.flags |= 8u;
                    else if (dst_lay == NM_LAYOUT_TILED_6_3) pe.flags |= 16u;
                    break;
                }
                case NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE:
                case NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER:
                    if (cmd.payload_bytes >= sizeof(NmBufferTextureCopyPayload)) {
                        NmBufferTextureCopyPayload cp{};
                        std::memcpy(&cp, payload_base + cmd.payload_offset, sizeof(cp));
                        pe.width = cp.copy_width;
                        pe.height = cp.copy_height;
                        pe.ds_fmt = cp.pixel_format;
                        pe.draws = cp.tex_layout;
                    }
                    break;
                case NM_CMD_BLIT_GENERATE_MIPMAPS:
                    if (cmd.payload_bytes >= sizeof(NmMipmapGenPayload)) {
                        NmMipmapGenPayload mp{};
                        std::memcpy(&mp, payload_base + cmd.payload_offset, sizeof(mp));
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
    if (prof_is_armed() && hdr.command_count > 0u) {
        t_prof_batch_site = true;
        st = emit_prof_ts(writer, t_prof.batch_end_slot);
        t_prof_batch_site = false;
        if (st != NM_EMIT_OK) return st;
    }
    st = writer.finish(out);
    if (st == NM_EMIT_OK) {
        if (direct_ring && writer.is_direct_ring_active()) {
            const uint32_t dw = writer.direct_word_count();
            if (out.segments.size() == 1u && dw > 0u && dw == out.segments[0].word_count) {
                if (!pack_direct_ring_ib2_and_patch(
                        direct_ring, dw, out.segments[0].flags, out.ib2_words, out.ib2_patches)) {
                    out.words.assign(
                        reinterpret_cast<const uint32_t *>(direct_ring->ring_cpu_ptr),
                        reinterpret_cast<const uint32_t *>(direct_ring->ring_cpu_ptr) + dw);
                    direct_ring->out_direct_used = 0u;
                }
            } else if (dw > 0u) {
                out.words.assign(
                    reinterpret_cast<const uint32_t *>(direct_ring->ring_cpu_ptr),
                    reinterpret_cast<const uint32_t *>(direct_ring->ring_cpu_ptr) + dw);
                direct_ring->out_direct_used = 0u;
            }
        }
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
    return emit_command_batch_core(hdr, commands, resources, relocs, fences,
                                   batch_bytes + hdr.payload_offset, limits, nullptr, out);
}

static NmEmitStatus emit_command_batch_view_opts(const NmCommandBatchView *view,
                                                 uint64_t expected_as_generation,
                                                 const IbLimits &limits,
                                                 NmPm4DirectRingTarget *direct_ring,
                                                 SegmentedBatch &out) {
    if (!view) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (view->backend_kind != NM_BACKEND_LINUX_MSM && view->backend_kind != NM_BACKEND_XNU_ADRENO) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (expected_as_generation != 0ULL && view->address_space_generation != expected_as_generation) {
        return NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH;
    }
    if (view->command_count > NM_COMMAND_BATCH_MAX_COMMANDS ||
        view->resource_count > NM_COMMAND_BATCH_MAX_RESOURCES ||
        view->reloc_count > NM_COMMAND_BATCH_MAX_RELOCS ||
        view->fence_count > NM_COMMAND_BATCH_MAX_FENCES ||
        view->payload_bytes > NM_COMMAND_BATCH_MAX_BYTES) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    if ((view->command_count > 0u && !view->commands) ||
        (view->resource_count > 0u && !view->resources) ||
        (view->reloc_count > 0u && !view->relocs) ||
        (view->fence_count > 0u && !view->fences) ||
        (view->payload_bytes > 0u && !view->payload)) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    const bool trusted = (view->view_flags & NM_PM4_VIEW_FLAG_TRUSTED_INPROCESS) != 0u;
    if (!trusted) {
        for (uint32_t i = 0u; i < view->resource_count; ++i) {
            const auto &d = view->resources[i];
            if (d.token.id == 0ULL) return NM_EMIT_ERR_INVALID_ARGUMENT;
            if (d.gpu_addr.va > UINT64_MAX - d.gpu_addr.size_bytes) return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            if (d.gpu_addr.address_space_generation != view->address_space_generation) {
                return NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH;
            }
        }
        for (uint32_t i = 0u; i < view->command_count; ++i) {
            const auto &c = view->commands[i];
            if (static_cast<uint64_t>(c.resource_start) + c.resource_count > view->resource_count ||
                static_cast<uint64_t>(c.payload_offset) + c.payload_bytes > view->payload_bytes) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
        }
        for (uint32_t i = 0u; i < view->reloc_count; ++i) {
            const auto &r = view->relocs[i];
            if (r.command_index >= view->command_count || r.resource_index >= view->resource_count) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
            const auto &d = view->resources[r.resource_index];
            if (r.offset_in_resource > d.gpu_addr.size_bytes ||
                r.offset_in_resource > UINT64_MAX - d.gpu_addr.va) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
            if (d.gpu_addr.va + r.offset_in_resource != r.expected_va) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }
        for (uint32_t i = 0u; i < view->fence_count; ++i) {
            const auto &f = view->fences[i];
            if (f.token.backend_kind != view->backend_kind ||
                f.op_kind < NM_FENCE_OP_WAIT || f.op_kind > NM_FENCE_OP_EVENT_WAIT) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }
    }

    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = static_cast<uint32_t>(sizeof(NmCommandBatchHeader));
    hdr.feature_bits = view->feature_bits;
    hdr.backend_kind = view->backend_kind;
    hdr.flags = view->flags;
    hdr.address_space_generation = view->address_space_generation;
    hdr.batch_id = view->batch_id;
    hdr.command_count = view->command_count;
    hdr.resource_count = view->resource_count;
    hdr.reloc_count = view->reloc_count;
    hdr.fence_count = view->fence_count;
    hdr.payload_bytes = view->payload_bytes;
    return emit_command_batch_core(hdr, view->commands, view->resources, view->relocs,
                                   view->fences, view->payload, limits, direct_ring, out);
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
            const bool in_ib2 = (p.ib1_word_offset & 0x80000000u) != 0u;
            if (p.ib2_word_count == 0u || p.ib2_word_count > 0xFFFFFu ||
                static_cast<uint64_t>(p.ib2_word_offset) + p.ib2_word_count > batch.ib2_words.size()) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            if (in_ib2) {
                const uint32_t dst_w = p.ib1_word_offset & 0x7FFFFFFFu;
                if (dst_w < 2u || static_cast<uint64_t>(dst_w) + 2ULL > batch.ib2_words.size()) {
                    return NM_EMIT_ERR_INVALID_ARGUMENT;
                }
            } else if (p.ib1_word_offset == 0u ||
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
                const uint32_t dst_w = p.ib1_word_offset & 0x7FFFFFFFu;
                const uint32_t base_tex_pkt4_hdr =
                    pm4_pkt4_hdr(static_cast<uint16_t>(REG_A6XX_SP_PS_TEXMEMOBJ_BASE), 2u);
                const bool needs_align64 =
                    !in_ib2 ||
                    (dst_w >= 2u && batch.ib2_words[dst_w - 2u] == load_tex_pkt7_hdr) ||
                    (dst_w >= 1u && batch.ib2_words[dst_w - 1u] == base_tex_pkt4_hdr);
                if (needs_align64) {
                    cursor = (cursor + 63u) & ~63u;
                }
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
            const bool in_ib2 = (p->ib1_word_offset & 0x80000000u) != 0u;
            uint32_t patch_byte_off = 0u;
            if (in_ib2) {
                const uint32_t dst_w = p->ib1_word_offset & 0x7FFFFFFFu;
                bool found = false;
                for (const auto &pl : placed) {
                    if (dst_w >= pl.src_off && dst_w + 2u <= pl.src_off + pl.word_cnt) {
                        patch_byte_off = pl.bo_byte_off + (dst_w - pl.src_off) * 4u;
                        found = true;
                        break;
                    }
                }
                if (!found) return NM_EMIT_ERR_INVALID_ARGUMENT;
            } else {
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
                patch_byte_off = p->ib1_word_offset * 4u;
            }
            uint64_t target_va = 0ULL;
            for (const auto &pl : placed) {
                if (pl.src_off == p->ib2_word_offset && pl.word_cnt == p->ib2_word_count) {
                    target_va = cur_va + pl.bo_byte_off;
                    break;
                }
            }
            const uint32_t va_lo = static_cast<uint32_t>(target_va & 0xFFFFFFFFu);
            const uint32_t va_hi = static_cast<uint32_t>((target_va >> 32) & 0xFFFFFFFFu);
            std::memcpy(bo_data.data() + patch_byte_off, &va_lo, 4u);
            std::memcpy(bo_data.data() + patch_byte_off + 4u, &va_hi, 4u);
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
            limits.prefer_gmem_1x = (config->flags & NM_PM4_EMIT_FLAG_PREFER_GMEM_1X) != 0u;
            limits.enable_gmem_ib2 = (config->flags & NM_PM4_EMIT_FLAG_GMEM_IB2) != 0u;
            limits.skip_reloc_tables = (config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u;
            limits.lrz_scratch_va = config->lrz_scratch_va;
            limits.lrz_scratch_bytes = config->lrz_scratch_bytes;
            limits.lrz_tracker = config->lrz_tracker;
            limits.vsc_bo_va = config->vsc_bo_va;
            limits.vsc_bo_bytes = config->vsc_bo_bytes;
            limits.bin_preamble_va = config->bin_preamble_va;
            limits.bin_preamble_dwords = config->bin_preamble_dwords;
            limits.bin_preamble_bv_dwords = config->bin_preamble_bv_dwords;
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

NmEmitStatus nm_pm4_a740_emit_batch_view_inprocess_borrowed_with_oq(
    const NmCommandBatchView *view,
    uint64_t expected_as_generation,
    const NmPm4EmitConfig *config,
    const NmPm4OqConfig *oq_config,
    NmPm4DirectRingTarget *direct_ring,
    NmPm4SegmentedResult *out_result) {
    if (!out_result || !view) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (g_tls_emit_borrowed) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    if (direct_ring) {
        direct_ring->out_used_bytes = 0u;
        direct_ring->out_ib1_bytes = 0u;
        direct_ring->out_seg_flags = 0u;
        direct_ring->out_direct_used = 0u;
        direct_ring->out_saw_fb_candidate = 0u;
    }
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
            limits.prefer_gmem_1x = (config->flags & NM_PM4_EMIT_FLAG_PREFER_GMEM_1X) != 0u;
            limits.enable_gmem_ib2 = (config->flags & NM_PM4_EMIT_FLAG_GMEM_IB2) != 0u;
            limits.skip_reloc_tables = (config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u;
            limits.lrz_scratch_va = config->lrz_scratch_va;
            limits.lrz_scratch_bytes = config->lrz_scratch_bytes;
            limits.lrz_tracker = config->lrz_tracker;
            limits.vsc_bo_va = config->vsc_bo_va;
            limits.vsc_bo_bytes = config->vsc_bo_bytes;
            limits.bin_preamble_va = config->bin_preamble_va;
            limits.bin_preamble_dwords = config->bin_preamble_dwords;
            limits.bin_preamble_bv_dwords = config->bin_preamble_bv_dwords;
        }
        if (oq_config) {
            limits.oq_scratch_va = oq_config->scratch_va;
            limits.oq_scratch_bytes = oq_config->scratch_bytes;
            limits.oq_scratch_token = oq_config->scratch_token;
        }

        nm::pm4::SegmentedBatch &batch = g_tls_emit_batch;
        NmEmitStatus st = nm::pm4::emit_command_batch_view_opts(
            view, expected_as_generation, limits, direct_ring, batch);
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

        if (direct_ring) {
            if (__builtin_expect(nm::pm4::g_fb_adapt_active_any.load(std::memory_order_relaxed) != 0u, 0)) {
                direct_ring->out_saw_fb_candidate = nm::pm4::t_fb_adapt.saw_candidate;
            }
            if (direct_ring->out_direct_used != 0u) {
                trim_tls_emit_batch(batch);
                return NM_EMIT_OK;
            }
        }

        const bool skip_reloc_tables =
            config && ((config->flags & NM_PM4_EMIT_FLAG_NO_RELOC_TABLES) != 0u);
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
#if defined(__EXCEPTIONS) && __EXCEPTIONS
    } catch (const std::bad_alloc &) {
        return NM_EMIT_ERR_OUT_OF_CAPACITY;
    } catch (...) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
#endif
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
    return nm_pm4_a740_compile_pso_draw_state_for_chip(
        NM_ADRENO740_CHIP_ID, pl, mrt_ext, link_ext, ext2, out_words, out_capacity_words, out_word_count);
}

NmEmitStatus nm_pm4_a740_compile_pso_draw_state_for_chip(
    uint32_t chip_id,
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
        lim.chip_id = chip_id;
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

static bool feature_listed(const char *env, const char *feature) {
    const char *list = std::getenv(env);
    if (!list) return false;
    if (std::strcmp(list, "all") == 0) return true;
    const size_t want = std::strlen(feature);
    for (const char *p = list; *p != '\0';) {
        const size_t len = std::strcspn(p, "+");
        if (len == want && std::strncmp(p, feature, len) == 0) return true;
        p += len;
        if (*p == '+') ++p;
    }
    return false;
}

int32_t nm_pm4_a740_build_bin_preamble(uint32_t chip_id, uint32_t *words, uint32_t *out_dwords, uint32_t *out_bv_dwords) {
    if (!words || !out_dwords || !out_bv_dwords) return NM_EMIT_ERR_INVALID_ARGUMENT;
    uint32_t *counts[2] = {out_dwords, out_bv_dwords};
    for (int bv = 0; bv < 2; ++bv) {
        nm::pm4::IbLimits limits{};
        limits.chip_id = chip_id;
        limits.emit_ib1_preamble = false;
        nm::pm4::IbWriter writer(limits);
        NmEmitStatus st = writer.ensure_budget(NM_PM4_BIN_PREAMBLE_BV_OFFSET / 4u, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
        if (st == NM_EMIT_OK) st = writer.emit_bin_preamble(bv != 0);
        nm::pm4::SegmentedBatch out;
        if (st == NM_EMIT_OK) st = writer.finish(out);
        if (st != NM_EMIT_OK) return st;
        const size_t n = out.words.size();
        if (n == 0 || n * 4u > NM_PM4_BIN_PREAMBLE_BV_OFFSET) return NM_EMIT_ERR_INVALID_ARGUMENT;
        std::memcpy(words + bv * (NM_PM4_BIN_PREAMBLE_BV_OFFSET / 4u), out.words.data(), n * 4u);
        *counts[bv] = static_cast<uint32_t>(n);
    }
    return NM_EMIT_OK;
}

int nm_pm4_a740_feature_enabled(const char *feature) {
    if (feature_listed("NM_A740_DISABLE", feature)) return 0;
    return std::strcmp(feature, "short-present") != 0 || feature_listed("NM_A740_ENABLE", feature);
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
    const bool want_ctrs = (max_slots & 0x80000000u) != 0u;
    max_slots &= 0x7FFFFFFFu;
    const bool now_armed = (ts_bo_va != 0ULL && max_slots >= 4u);
    if (!now_armed && nm::pm4::g_prof_armed_any.load(std::memory_order_relaxed) == 0u) {
        return;
    }
    const bool was_armed = nm::pm4::t_prof.armed;
    nm::pm4::t_prof.armed = now_armed;
    nm::pm4::t_prof.ctrs_override = now_armed && want_ctrs;
    if (!was_armed && now_armed) {
        nm::pm4::g_prof_armed_any.fetch_add(1u, std::memory_order_relaxed);
    } else if (was_armed && !now_armed) {
        nm::pm4::g_prof_armed_any.fetch_sub(1u, std::memory_order_relaxed);
    }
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
    if (nm::pm4::t_prof.armed) {
        nm::pm4::t_prof.armed = false;
        nm::pm4::g_prof_armed_any.fetch_sub(1u, std::memory_order_relaxed);
    }
    nm::pm4::t_prof.ctrs_override = false;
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

void nm_pm4_a740_linear_fb_adapt_arm(const uint64_t *promote_sigs, uint32_t promote_count,
                                     const uint64_t *cooldown_sigs, uint32_t cooldown_count,
                                     uint64_t probe_ts_va, uint32_t max_slots) {
    const bool has_cfg = (promote_sigs && promote_count > 0u) ||
                         (cooldown_sigs && cooldown_count > 0u) ||
                         (probe_ts_va != 0ULL);
    if (!has_cfg && __builtin_expect(nm::pm4::g_fb_adapt_active_any.load(std::memory_order_relaxed) == 0u, 1)) {
        return;
    }
    if (has_cfg) {
        nm::pm4::g_fb_adapt_active_any.store(1u, std::memory_order_relaxed);
    }
    auto &st = nm::pm4::t_fb_adapt;
    st.promote_count = (promote_sigs && promote_count > 0u) ? std::min<uint32_t>(promote_count, 16u) : 0u;
    if (st.promote_count > 0u) {
        std::memcpy(st.promote_sigs, promote_sigs, st.promote_count * sizeof(uint64_t));
    }
    st.cooldown_count = (cooldown_sigs && cooldown_count > 0u) ? std::min<uint32_t>(cooldown_count, 16u) : 0u;
    if (st.cooldown_count > 0u) {
        std::memcpy(st.cooldown_sigs, cooldown_sigs, st.cooldown_count * sizeof(uint64_t));
    }
    st.probe_ts_va = probe_ts_va;
    st.max_slots = max_slots;
    st.next_slot = 0u;
    st.saw_candidate = 0u;
    st.open_probe_idx = -1;
    st.probe_count = 0u;
}

uint32_t nm_pm4_a740_linear_fb_adapt_take(NmPm4LinearFbProbeEntry *out_probes, uint32_t max_probes,
                                          uint32_t *out_saw_candidate) {
    if (__builtin_expect(nm::pm4::g_fb_adapt_active_any.load(std::memory_order_relaxed) == 0u, 1)) {
        if (out_saw_candidate) *out_saw_candidate = 0u;
        return 0u;
    }
    auto &st = nm::pm4::t_fb_adapt;
    if (out_saw_candidate) *out_saw_candidate = st.saw_candidate;
    uint32_t valid_n = 0u;
    if (out_probes && max_probes > 0u) {
        for (uint32_t i = 0u; i < st.probe_count && valid_n < max_probes; ++i) {
            if (st.probes[i].sig != 0ULL &&
                st.probes[i].start_slot != UINT32_MAX &&
                st.probes[i].end_slot != UINT32_MAX) {
                out_probes[valid_n++] = st.probes[i];
            }
        }
    }
    st.promote_count = 0u;
    st.cooldown_count = 0u;
    st.probe_ts_va = 0ULL;
    st.max_slots = 0u;
    st.next_slot = 0u;
    st.saw_candidate = 0u;
    st.open_probe_idx = -1;
    st.probe_count = 0u;
    return valid_n;
}

void nm_pm4_a740_rp_tune_arm(const NmPm4RpTuneChoice *choices, uint32_t count, uint64_t ts_va, uint32_t max_slots) {
    auto &st = nm::pm4::t_rp_tune;
    st.armed = true;
    st.choice_count = choices ? std::min<uint32_t>(count, 64u) : 0u;
    if (st.choice_count) std::memcpy(st.choices, choices, st.choice_count * sizeof(*choices));
    st.ts_va = ts_va;
    st.max_slots = ts_va ? max_slots : 0u;
    st.next_slot = 0u;
    st.entry_count = 0u;
    st.pending = st.open = -1;
}

uint32_t nm_pm4_a740_rp_tune_take(NmPm4RpTuneEntry *out, uint32_t max_entries) {
    auto &st = nm::pm4::t_rp_tune;
    const uint32_t n = out ? std::min(st.entry_count, max_entries) : 0u;
    if (n) std::memcpy(out, st.entries, n * sizeof(*out));
    st.armed = false;
    st.entry_count = 0u;
    st.pending = st.open = -1;
    return n;
}
} // extern "C"
