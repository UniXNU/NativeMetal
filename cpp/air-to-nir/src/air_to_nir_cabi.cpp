// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/air_to_nir.hpp"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"
#include "mtlb_index.hpp"
#include "air_to_nir_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace {

bool alias_rt_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_ALIAS_RT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

bool preamble_consts_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_PREAMBLE_CONSTS");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

// Mesa works around QCTDD11168486 (a draw loses its constants when ldc.k in an early preamble reaches c256, Mesa c6032750c902)
// and keeps alias.tex out of predicated blocks (84f090168c2e): FD_QUIRK of newer versions, a recorded patch for older ones.
#if defined(FD_HAS_EP_LDC_K_SYNC_QUIRK) || defined(FD_QUIRK)
constexpr bool kA740ErrataFixed = true;
#else
constexpr bool kA740ErrataFixed = false;
#endif

bool early_preamble_disabled() {
    static const bool sDisabled = []() {
        const char *e = std::getenv("NM_AIR_DISABLE_EARLY_PREAMBLE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sDisabled;
}

bool a750_cs_early_preamble_enabled() {
    static const bool sEnabled = []() {
        const char *e = std::getenv("NM_AIR_CS_EARLY_PREAMBLE");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sEnabled;
}

bool a740_early_preamble_enabled() {
    static const bool sEnabled = []() {
        const char *e = std::getenv("NM_AIR_A740_EARLY_PREAMBLE");
        if (e && e[0] != '\0') return e[0] != '0';
        return kA740ErrataFixed;
    }();
    return sEnabled;
}

// Turnip predicates short branches on every a7xx (ir3_compiler.c:321). Adreno 750 showed corruption and a
// hang with it (v276), so there it stays opt-in.
bool predication_enabled(uint32_t chip_id) {
    static const int sOverride = []() {
        const char *e = std::getenv("NM_AIR_ENABLE_PREDICATION");
        return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1;
    }();
    if (sOverride >= 0) return sOverride != 0;
    return chip_id == NM_AIR_CHIP_ADRENO_740 && kA740ErrataFixed;
}

bool a740_preamble_consts_enabled() {
    static const bool sEnabled = []() {
        const char *e = std::getenv("NM_AIR_ENABLE_A740_PREAMBLE_CONSTS");
        if (!e || e[0] == '\0') return true;
        return e[0] != '0';
    }();
    return sEnabled;
}

bool legacy_v34_revision() {
    static const bool sLegacy = []() {
        const char *e = std::getenv("NM_AIR_LEGACY_V34");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return sLegacy;
}

constexpr const char *kRevisionV34AliasRtPre =
    "air-to-nir-v34t2c-a750r3-up67-aliasrt-preimm+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kRevisionV34NoAliasRtPre =
    "air-to-nir-v34t2c-a750r3-up67-noaliasrt-preimm+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kRevisionV34AliasRtNoPre =
    "air-to-nir-v34t2c-a750r3-up67-aliasrt-nopreimm+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kRevisionV34NoAliasRtNoPre =
    "air-to-nir-v34t2c-a750r3-up67-noaliasrt-nopreimm+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";

// Appended to nm_air_compiler_source_tag(), which carries the version.
constexpr const char *kRevisionAliasRtPre =
    "-a750r3-up67-aliasrt-preimm-ldga-ldgk-ubo19-earlypre-t2clamp-ibf32-mipw+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kRevisionNoAliasRtPre =
    "-a750r3-up67-noaliasrt-preimm-ldga-ldgk-ubo19-earlypre-t2clamp-ibf32-mipw+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kRevisionAliasRtNoPre =
    "-a750r3-up67-aliasrt-nopreimm-ldga-ldgk-ubo19-earlypre-t2clamp-ibf32-mipw+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";
constexpr const char *kRevisionNoAliasRtNoPre =
    "-a750r3-up67-noaliasrt-nopreimm-ldga-ldgk-ubo19-earlypre-t2clamp-ibf32-mipw+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";

char *dup_string(const std::string &s, size_t *out_len = nullptr) {
    if (s.empty()) {
        if (out_len) *out_len = 0;
        return nullptr;
    }
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    if (out_len) *out_len = s.size();
    return p;
}

template <typename T>
T *dup_vec(const std::vector<T> &v, uint32_t *out_count, bool &oom) {
    if (v.empty()) {
        if (out_count) *out_count = 0;
        return nullptr;
    }
    T *p = static_cast<T *>(std::malloc(v.size() * sizeof(T)));
    if (!p) {
        oom = true;
        if (out_count) *out_count = 0;
        return nullptr;
    }
    std::memcpy(p, v.data(), v.size() * sizeof(T));
    if (out_count) *out_count = static_cast<uint32_t>(v.size());
    return p;
}

uint32_t last_bit_u32(uint32_t mask) {
    uint32_t b = 0;
    while (mask) {
        mask >>= 1;
        ++b;
    }
    return b;
}

constexpr uint32_t kHarvestSemanticFlagsMask =
    NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 |
    NM_AIR_FLAG_RASTER_SAMPLES_2 | NM_AIR_FLAG_RASTER_SAMPLES_4 |
    NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_TIER2_ARGBUF;

std::mutex g_fc_harvest_mu;
std::unordered_set<std::string> g_fc_harvest_seen;

std::string json_escape_ident(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char ch : s) {
        if (ch == '\\') out += "\\\\";
        else if (ch == '"') out += "\\\"";
        else if (ch < 0x20u || ch >= 0x80u) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", ch);
            out += b;
        } else {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

// Opt-in specialization logger, active only when NM_AIR_HARVEST_FC_LOG names a file. Appends one JSONL
// record per distinct successful specialized compile in the format nm_air_precompile --fc-manifest
// reads: MTLB slice SHA-256, function name, semantic flags, local size and FC bytes. No paths or
// other host data. Requests with linked/stitched/VFT functions are skipped (a manifest cannot
// reproduce them).
void maybe_log_fc_harvest(const NmAirCompileRequest *req,
                          const nm::air::MtlbArchive &arc,
                          const std::string &fn_name) {
    const char *log_path = std::getenv("NM_AIR_HARVEST_FC_LOG");
    if (!log_path || log_path[0] == '\0') return;
    if (!req || !req->metallib_bytes || req->metallib_size == 0 || fn_name.empty()) return;
    if (arc.slice_size == 0 || arc.slice_offset > req->metallib_size ||
        arc.slice_size > req->metallib_size - arc.slice_offset) {
        return;
    }
    if (req->linked_function_count > 0 || req->visible_function_table_count > 0 ||
        req->stitched_function_count > 0) {
        return;
    }
    const bool has_special =
        (req->func_constant_count > 0 && req->func_constants != nullptr) ||
        req->local_size_override[0] != 0u || req->local_size_override[1] != 0u ||
        req->local_size_override[2] != 0u ||
        (req->flags & (NM_AIR_FLAG_RASTER_SAMPLES_2 | NM_AIR_FLAG_RASTER_SAMPLES_4)) != 0u;
    if (!has_special) return;

    uint8_t digest[32]{};
    nm::air::sha256_bytes(req->metallib_bytes + arc.slice_offset, arc.slice_size, digest);
    static constexpr char kHex[] = "0123456789abcdef";
    char sha_hex[65];
    for (int i = 0; i < 32; ++i) {
        sha_hex[i * 2] = kHex[(digest[i] >> 4) & 0xFu];
        sha_hex[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    sha_hex[64] = '\0';

    std::map<uint32_t, NmAirFuncConstValue> canon_fcs;
    for (uint32_t i = 0; i < req->func_constant_count; ++i) {
        canon_fcs[req->func_constants[i].index] = req->func_constants[i];
    }

    const uint32_t sem_flags = req->flags & kHarvestSemanticFlagsMask;
    std::string line;
    line.reserve(256u + canon_fcs.size() * 48u);
    line += "{\"metallib_sha256\":\"";
    line += sha_hex;
    line += "\",\"fn\":\"";
    line += json_escape_ident(fn_name);
    line += "\",\"flags\":";
    line += std::to_string(sem_flags);
    line += ",\"local_size\":[";
    line += std::to_string(req->local_size_override[0]);
    line.push_back(',');
    line += std::to_string(req->local_size_override[1]);
    line.push_back(',');
    line += std::to_string(req->local_size_override[2]);
    line += "],\"fcs\":[";
    bool first = true;
    for (const auto &[idx, fc] : canon_fcs) {
        if (!first) line.push_back(',');
        first = false;
        const uint32_t valid = (fc.size > 0u && fc.size <= 16u) ? fc.size : 16u;
        line.push_back('[');
        line += std::to_string(idx);
        line.push_back(',');
        line += std::to_string(fc.type);
        line += ",\"";
        for (uint32_t b = 0; b < valid; ++b) {
            line.push_back(kHex[(fc.data[b] >> 4) & 0xFu]);
            line.push_back(kHex[fc.data[b] & 0xFu]);
        }
        line += "\"]";
    }
    line += "]}\n";

    std::lock_guard<std::mutex> lk(g_fc_harvest_mu);
    const std::string dedup_key = std::string(log_path) + '\0' + line;
    if (g_fc_harvest_seen.size() < 4096u) {
        if (!g_fc_harvest_seen.insert(dedup_key).second) return;
    } else if (g_fc_harvest_seen.count(dedup_key)) {
        return;
    }

    const int fd = ::open(log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) return;
    size_t off = 0u;
    while (off < line.size()) {
        const ssize_t n = ::write(fd, line.data() + off, line.size() - off);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    ::close(fd);
}
} // namespace

struct NmAirCompiler {
    uint32_t chip_id = 0;
#ifdef NM_AIR_HAS_MESA
    struct fd_dev_id dev_id{};
    struct fd_dev_info dev_info{};
    struct fd_dev_info dev_info_gfx{};
    struct fd_dev_info dev_info_nosalu{};
    struct ir3_compiler *ir3 = nullptr;
    struct ir3_compiler *ir3_safe = nullptr;
    struct ir3_compiler *ir3_gfx = nullptr;
    struct ir3_compiler *ir3_gfx_safe = nullptr;
    struct ir3_compiler *ir3_nosalu = nullptr;
    struct ir3_compiler *ir3_nosalu_safe = nullptr;
#endif
};

extern "C" {

NmAirStatus nm_air_compiler_create(uint32_t chip_id, NmAirCompiler **out_compiler) {
    if (!out_compiler) return NM_AIR_ERR_INVALID_ARGUMENT;
    *out_compiler = nullptr;
    if (chip_id != NM_AIR_CHIP_ADRENO_740 && chip_id != NM_AIR_CHIP_ADRENO_750) {
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }

    auto *ctx = static_cast<NmAirCompiler *>(std::calloc(1, sizeof(NmAirCompiler)));
    if (!ctx) return NM_AIR_ERR_OUT_OF_MEMORY;
    ctx->chip_id = chip_id;

#ifdef NM_AIR_HAS_MESA
    ctx->dev_id.chip_id = chip_id;
    const struct fd_dev_info *info = fd_dev_info_raw(&ctx->dev_id);
    if (!info || fd_dev_gen(&ctx->dev_id) != 7) {
        std::free(ctx);
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }
    ctx->dev_info = *info;
    // Compute shaders still upload CS driver params via ST6_CONSTANTS (wgoffsetConstid),
    // so keep load_shader_consts_via_preamble disabled on the compute ir3 compiler.
    ctx->dev_info.props.load_shader_consts_via_preamble = false;
    if (alias_rt_disabled()) {
        ctx->dev_info.props.has_alias_rt = false;
    }
    if (chip_id == NM_AIR_CHIP_ADRENO_750) {
        // Adreno 750 (a7xx_gen3) keeps early preambles enabled on VS/FS graphics shaders
        // (`dev_info_gfx`) by default; allow global opt-out via NM_AIR_DISABLE_EARLY_PREAMBLE=1.
        ctx->dev_info.props.has_early_preamble = !early_preamble_disabled();
    } else if (chip_id == NM_AIR_CHIP_ADRENO_740 &&
               (!a740_early_preamble_enabled() || early_preamble_disabled())) {
        // Turnip uses early preambles on Adreno 740 (freedreno_devices.py:803). They need the
        // QCTDD11168486 workaround; NM_AIR_A740_EARLY_PREAMBLE=0/1 overrides. Both dev_info and
        // dev_info_gfx inherit this setting.
        ctx->dev_info.props.has_early_preamble = false;
    }
    ctx->dev_info_gfx = ctx->dev_info;
    // On Adreno 750, keep compute preambles on wave-0 (`SP_CS_CNTL_0.EARLYPREAMBLE = 0`) unless
    // explicitly opted in via NM_AIR_CS_EARLY_PREAMBLE=1: A750 compute early-preamble `stc.u32`
    // writes corrupt preamble constants across back-to-back CP_EXEC_CS dispatches (30/30 fail on
    // simd32 lane=31 with EARLYPREAMBLE=1 vs 5/5 pass with 0), while VS/FS `dev_info_gfx` keeps
    // `has_early_preamble = true` untouched with zero graphics performance impact.
    if (chip_id == NM_AIR_CHIP_ADRENO_750 && !a750_cs_early_preamble_enabled()) {
        ctx->dev_info.props.has_early_preamble = false;
    }
    // Single-thread (1,1,1) compute workgroups have zero sibling lanes to share SALU registers
    // with; leaving has_scalar_alu=true forces loop accumulators into the 32-slot r48..r55 file
    // which cannot execute cat3 mad.f32 and thrashes with mov/xor swaps + (ss) stalls (e.g. SNL
    // GatherDiffuseShs). Keep a dedicated has_scalar_alu=false compiler for 1x1x1 compute shaders.
    ctx->dev_info_nosalu = ctx->dev_info;
    ctx->dev_info_nosalu.props.has_scalar_alu = false;
    // Adreno 750 (a7xx_gen3, Mesa freedreno_devices.py:864) enables load_shader_consts_via_preamble=true
    // by default; Adreno 740 supports opt-in A/B via NM_AIR_ENABLE_A740_PREAMBLE_CONSTS=1 (P2-2).
    // ir3_imm_const_to_preamble() lowers 100% of VS/FS shader immediates into the shader preamble
    // (mov + stsc), eliminating both CP_LOAD_STATE6(ST6_CONSTANTS, SS6_DIRECT) and SS6_INDIRECT for VS/FS
    // immediates while leaving VS driver params unchanged (ir3_nir_lower_driver_params_to_ubo.c:88).
    if (!preamble_consts_disabled() &&
        (chip_id == NM_AIR_CHIP_ADRENO_750 ||
         (chip_id == NM_AIR_CHIP_ADRENO_740 && a740_preamble_consts_enabled()))) {
        ctx->dev_info_gfx.props.load_shader_consts_via_preamble = true;
    }
    struct ir3_compiler_options opts{};
    opts.disable_cache = true;
    opts.push_ubo_with_preamble = true;
    opts.bindless_fb_read_descriptor = -1;
    opts.bindless_fb_read_slot = -1;
    opts.storage_16bit = ctx->dev_info.props.storage_16bit;
    // NativeMetal packs a single FMT6_16_UINT descriptor per SSBO (no dedicated FMT6_8_UINT slot+1
    // descriptor), so 8-bit SSBO accesses are lowered in NIR to 16/32-bit loads and 32-bit atomic RMW.
    opts.storage_8bit = false;
    opts.uche_trap_base = 0x0001fffffffff000ull;
    ctx->ir3 = ir3_compiler_create(nullptr, &ctx->dev_id, &ctx->dev_info, &opts);
    if (!ctx->ir3) {
        std::free(ctx);
        return NM_AIR_ERR_IR3_COMPILE_FAILED;
    }
    ctx->ir3_safe = ir3_compiler_create(nullptr, &ctx->dev_id, &ctx->dev_info, &opts);
    if (!ctx->ir3_safe) {
        ir3_compiler_destroy(ctx->ir3);
        std::free(ctx);
        return NM_AIR_ERR_IR3_COMPILE_FAILED;
    }
    if (ctx->dev_info_gfx.props.load_shader_consts_via_preamble) {
        ctx->ir3_gfx = ir3_compiler_create(nullptr, &ctx->dev_id, &ctx->dev_info_gfx, &opts);
        ctx->ir3_gfx_safe = ir3_compiler_create(nullptr, &ctx->dev_id, &ctx->dev_info_gfx, &opts);
        if (!ctx->ir3_gfx || !ctx->ir3_gfx_safe) {
            if (ctx->ir3_gfx_safe) ir3_compiler_destroy(ctx->ir3_gfx_safe);
            if (ctx->ir3_gfx) ir3_compiler_destroy(ctx->ir3_gfx);
            ir3_compiler_destroy(ctx->ir3_safe);
            ir3_compiler_destroy(ctx->ir3);
            std::free(ctx);
            return NM_AIR_ERR_IR3_COMPILE_FAILED;
        }
    }
    ctx->ir3_nosalu = ir3_compiler_create(nullptr, &ctx->dev_id, &ctx->dev_info_nosalu, &opts);
    ctx->ir3_nosalu_safe = ir3_compiler_create(nullptr, &ctx->dev_id, &ctx->dev_info_nosalu, &opts);
    if (!ctx->ir3_nosalu || !ctx->ir3_nosalu_safe) {
        if (ctx->ir3_nosalu_safe) ir3_compiler_destroy(ctx->ir3_nosalu_safe);
        if (ctx->ir3_nosalu) ir3_compiler_destroy(ctx->ir3_nosalu);
        if (ctx->ir3_gfx_safe) ir3_compiler_destroy(ctx->ir3_gfx_safe);
        if (ctx->ir3_gfx) ir3_compiler_destroy(ctx->ir3_gfx);
        ir3_compiler_destroy(ctx->ir3_safe);
        ir3_compiler_destroy(ctx->ir3);
        std::free(ctx);
        return NM_AIR_ERR_IR3_COMPILE_FAILED;
    }
    if (ctx->ir3->gen >= 7) {
        // Adreno 750 (0x43051401) selective hardware hazard workaround:
        // Mesa's native Gen7 delay_slots (non_alu=5, cat3_src2_read=1) only corrupts
        // mismatched-size full->half forwarding into mad.f16 src2 after relative GPR loads
        // (`mov.u32u32 rX, r<a0.x+k>`, e.g. VideoToolbox VTMTSComputeFunction). Keep native
        // Gen7 delay_slots in `ir3` for 99%+ of shaders and selectively recompile FP16+relgpr
        // shaders with `ir3_safe` (non_alu=6, cat3_src2_read=0).
        ctx->ir3_safe->delay_slots.non_alu = 6;
        ctx->ir3_safe->delay_slots.cat3_src2_read = 0;
        if (ctx->ir3_gfx_safe) {
            ctx->ir3_gfx_safe->delay_slots.non_alu = 6;
            ctx->ir3_gfx_safe->delay_slots.cat3_src2_read = 0;
        }
        if (ctx->ir3_nosalu_safe) {
            ctx->ir3_nosalu_safe->delay_slots.non_alu = 6;
            ctx->ir3_nosalu_safe->delay_slots.cat3_src2_read = 0;
        }
        const char *force_safe = std::getenv("NM_AIR_FORCE_SAFE_DELAY");
        if (force_safe && force_safe[0] != '\0' && force_safe[0] != '0') {
            ctx->ir3->delay_slots.non_alu = 6;
            ctx->ir3->delay_slots.cat3_src2_read = 0;
            if (ctx->ir3_gfx) {
                ctx->ir3_gfx->delay_slots.non_alu = 6;
                ctx->ir3_gfx->delay_slots.cat3_src2_read = 0;
            }
            if (ctx->ir3_nosalu) {
                ctx->ir3_nosalu->delay_slots.non_alu = 6;
                ctx->ir3_nosalu->delay_slots.cat3_src2_read = 0;
            }
        }
        if (!predication_enabled(chip_id)) {
            ctx->ir3->has_predication = false;
            ctx->ir3_safe->has_predication = false;
            if (ctx->ir3_gfx) ctx->ir3_gfx->has_predication = false;
            if (ctx->ir3_gfx_safe) ctx->ir3_gfx_safe->has_predication = false;
            if (ctx->ir3_nosalu) ctx->ir3_nosalu->has_predication = false;
            if (ctx->ir3_nosalu_safe) ctx->ir3_nosalu_safe->has_predication = false;
        }
        // NativeMetal compiles VS and FS independently at MTLFunction time without
        // Turnip's link-time safe_constlen recompile fallback. Mesa defaults both
        // max_const_geom and max_const_frag to 512, allowing greedy preamble/UBO
        // promotion in large fragment shaders (e.g. QuartzCore fixed_frag_lph_cpf)
        // to consume all 512 vec4s and fail nm_air_link_vs_fs (eff_vs_cl + eff_fs_cl <= 512).
        // Partition the 512-vec4 shared graphics constant file statically (128 + 384 = 512).
        auto apply_gfx_const_partition = [](struct ir3_compiler *c) {
            if (!c) return;
            c->max_const_geom = 128;
            c->max_const_frag = 384;
        };
        apply_gfx_const_partition(ctx->ir3);
        apply_gfx_const_partition(ctx->ir3_safe);
        apply_gfx_const_partition(ctx->ir3_gfx);
        apply_gfx_const_partition(ctx->ir3_gfx_safe);
    }
    glsl_type_singleton_init_or_ref();
#endif

    *out_compiler = ctx;
    return NM_AIR_OK;
}

void nm_air_compiler_destroy(NmAirCompiler *compiler) {
    if (!compiler) return;
#ifdef NM_AIR_HAS_MESA
    glsl_type_singleton_decref();
    if (compiler->ir3_nosalu_safe) ir3_compiler_destroy(compiler->ir3_nosalu_safe);
    if (compiler->ir3_nosalu) ir3_compiler_destroy(compiler->ir3_nosalu);
    if (compiler->ir3_gfx_safe) ir3_compiler_destroy(compiler->ir3_gfx_safe);
    if (compiler->ir3_gfx) ir3_compiler_destroy(compiler->ir3_gfx);
    if (compiler->ir3_safe) ir3_compiler_destroy(compiler->ir3_safe);
    if (compiler->ir3) ir3_compiler_destroy(compiler->ir3);
#endif
    std::free(compiler);
}

void nm_air_set_retry_instruction_limit(uint32_t instructions) {
    nm::air::set_retry_instruction_limit(instructions);
}

int nm_air_compiler_has_mesa_backend(const NmAirCompiler *compiler) {
    if (!compiler) return 0;
#ifdef NM_AIR_HAS_MESA
    return compiler->ir3 != nullptr ? 1 : 0;
#else
    return 0;
#endif
}

const char *nm_air_compiler_source_tag(void) {
#define NM_AIR_VERSION "air-to-nir-v130" // raise it with every change of the generated code
#ifdef NM_AIR_BUILD_ID
    return NM_AIR_VERSION "-b" NM_AIR_BUILD_ID;
#else
    return NM_AIR_VERSION;
#endif
}

const char *nm_air_compiler_revision(void) {
    static const std::string sRev = []() {
        const bool no_alias = alias_rt_disabled();
        const bool no_pre = preamble_consts_disabled();
        if (legacy_v34_revision()) {
            if (no_pre) return std::string(no_alias ? kRevisionV34NoAliasRtNoPre : kRevisionV34AliasRtNoPre);
            return std::string(no_alias ? kRevisionV34NoAliasRtPre : kRevisionV34AliasRtPre);
        }
        std::string base(no_pre ? (no_alias ? kRevisionNoAliasRtNoPre : kRevisionAliasRtNoPre)
                                : (no_alias ? kRevisionNoAliasRtPre : kRevisionAliasRtPre));
        const char *w128_env = std::getenv("NM_AIR_W128_MAX_REG");
        int w128_cap = 20;
        if (w128_env && w128_env[0]) {
            w128_cap = std::atoi(w128_env);
            if (w128_cap < 0) w128_cap = 0;
            if (w128_cap > 32) w128_cap = 32;
        }
        const char *w128_minw_env = std::getenv("NM_AIR_W128_MIN_WAVES");
        int w128_minw = 6;
        if (w128_minw_env && w128_minw_env[0]) {
            w128_minw = std::atoi(w128_minw_env);
            if (w128_minw < 0) w128_minw = 0;
            if (w128_minw > 16) w128_minw = 16;
        }
        const char *w128_w4i_env = std::getenv("NM_AIR_W128_W4_MIN_INSNS");
        int w128_w4i = 2750;
        if (w128_w4i_env && w128_w4i_env[0]) {
            w128_w4i = std::atoi(w128_w4i_env);
            if (w128_w4i < 0) w128_w4i = 0;
        }
        const char *no_struct_tail_env = std::getenv("NM_AIR_DISABLE_STRUCT_TAIL");
        const bool no_struct_tail = (no_struct_tail_env && no_struct_tail_env[0] != '\0' && no_struct_tail_env[0] != '0');
        const char *no_ssbo_shift_env = std::getenv("NM_AIR_DISABLE_SSBO_OFFSET_SHIFT");
        const bool no_ssbo_shift = (no_ssbo_shift_env && no_ssbo_shift_env[0] != '\0' && no_ssbo_shift_env[0] != '0');
        const char *no_bitpack_env = std::getenv("NM_AIR_DISABLE_BITPACK_OPT");
        const bool no_bitpack = (no_bitpack_env && no_bitpack_env[0] != '\0' && no_bitpack_env[0] != '0');
        const char *no_ldgk_env = std::getenv("NM_IR3_DISABLE_LDGK");
        const bool no_ldgk = (no_ldgk_env && no_ldgk_env[0] != '\0' && no_ldgk_env[0] != '0');
        const char *no_ubop_env = std::getenv("NM_AIR_DISABLE_UBO_PROMOTE");
        const bool no_ubop = (no_ubop_env && no_ubop_env[0] != '\0' && no_ubop_env[0] != '0');
        const char *no_abtp_env = std::getenv("NM_AIR_DISABLE_ARGBUF_TP_PROMOTE");
        const char *no_abubo_env = std::getenv("NM_AIR_DISABLE_ARGBUF_UBO_PROMOTE");
        const bool no_abtp = (no_abtp_env && no_abtp_env[0] != '\0' && no_abtp_env[0] != '0') ||
                             (no_abubo_env && no_abubo_env[0] != '\0' && no_abubo_env[0] != '0');
        const char *nosub32_env = std::getenv("NM_AIR_UBO_PROMOTE_NO_SUB32");
        const bool nosub32 = (nosub32_env && nosub32_env[0] != '\0' && nosub32_env[0] != '0');
        const char *noas1_env = std::getenv("NM_AIR_DISABLE_AS1_UBO_PROMOTE");
        const bool noas1 = (noas1_env && noas1_env[0] != '\0' && noas1_env[0] != '0');
        const char *noas1ssbo_env = std::getenv("NM_AIR_DISABLE_AS1_SSBO_PROMOTE");
        const bool noas1ssbo = (noas1ssbo_env && noas1ssbo_env[0] != '\0' && noas1ssbo_env[0] != '0');
        const char *enu8buf_env = std::getenv("NM_AIR_ENABLE_AS1_U8_TEXBUF");
        const char *nou8buf_env = std::getenv("NM_AIR_DISABLE_AS1_U8_TEXBUF");
        const bool u8buf_enabled =
            (enu8buf_env && enu8buf_env[0] != '\0' && enu8buf_env[0] != '0') ||
            (nou8buf_env && nou8buf_env[0] == '0' && nou8buf_env[1] == '\0');
        const char *nodevwrro_env = std::getenv("NM_AIR_DISABLE_DEVWR_RO_SSBO");
        const bool nodevwrro = (nodevwrro_env && nodevwrro_env[0] != '\0' && nodevwrro_env[0] != '0');
        const char *nolicm_env = std::getenv("NM_AIR_DISABLE_LICM");
        const bool nolicm = (nolicm_env && nolicm_env[0] != '\0' && nolicm_env[0] != '0');
        const char *licmspec_env = std::getenv("NM_AIR_LICM_SPEC");
        const bool nolicmspec = (licmspec_env && licmspec_env[0] == '0' && licmspec_env[1] == '\0');
        const char *nodf_env = std::getenv("NM_AIR_NO_DONT_FLATTEN");
        const bool nodf = (nodf_env && nodf_env[0] != '\0' && nodf_env[0] != '0');
        const char *noedisc_env = std::getenv("NM_AIR_NO_EARLY_DISCARD");
        const bool noedisc = (noedisc_env && noedisc_env[0] != '\0' && noedisc_env[0] != '0');
        const char *nossw_env = std::getenv("NM_AIR_NO_STRUCT_SWITCH");
        const bool nossw = (nossw_env && nossw_env[0] != '\0' && nossw_env[0] != '0');
        const char *noefu_env = std::getenv("NM_AIR_NO_EFU_LICM");
        const bool noefu = (noefu_env && noefu_env[0] != '\0' && noefu_env[0] != '0');
        const char *nodirro_env = std::getenv("NM_AIR_NO_DIR_RO");
        const bool nodirro = (nodirro_env && nodirro_env[0] != '\0' && nodirro_env[0] != '0');
        const char *nodirubo_env = std::getenv("NM_AIR_DISABLE_DIRECT_UBO");
        const bool nodirubo = (nodirubo_env && nodirubo_env[0] != '\0' && nodirubo_env[0] != '0');
        const char *nofsdynubo_env = std::getenv("NM_AIR_DISABLE_FS_DYN_AS1_UBO");
        const bool nofsdynubo = (nofsdynubo_env && nofsdynubo_env[0] != '\0' && nofsdynubo_env[0] != '0');
        const char *ssbodynfold_env = std::getenv("NM_AIR_ALLOW_SSBO_DYN_FOLD");
        const bool ssbodynfold = (ssbodynfold_env && ssbodynfold_env[0] != '\0' && ssbodynfold_env[0] != '0');
        const char *fstpcap_env = std::getenv("NM_AIR_AS1_FS_MAX_TEX_OPS");
        const int fstpcap = (fstpcap_env && fstpcap_env[0]) ? std::atoi(fstpcap_env) : 0;
        const char *no_abtex_env = std::getenv("NM_AIR_DISABLE_ARGBUF_TEX_PROMOTE");
        const bool no_abtex = (no_abtex_env && no_abtex_env[0] != '\0' && no_abtex_env[0] != '0');
        const char *no_compact_env = std::getenv("NM_AIR_DISABLE_COMPACT_SLOTS");
        const bool no_compact = (no_compact_env && no_compact_env[0] != '\0' && no_compact_env[0] != '0');
        const char *no_keycache_env = std::getenv("NM_AIR_NO_OPT_KEYED_CACHE");
        const bool no_keycache = (no_keycache_env && no_keycache_env[0] != '\0' && no_keycache_env[0] != '0');
        const char *en_dynuboldc_env = std::getenv("NM_AIR_ENABLE_DYN_UBO_LDC");
        const bool en_dynuboldc = (en_dynuboldc_env && en_dynuboldc_env[0] != '\0' && en_dynuboldc_env[0] != '0');
        const char *no_sqrtrsq_env = std::getenv("NM_AIR_DISABLE_SQRT_RSQ_FOLD");
        const bool no_sqrtrsq = (no_sqrtrsq_env && no_sqrtrsq_env[0] != '\0' && no_sqrtrsq_env[0] != '0');
        const char *no_togglephi_env = std::getenv("NM_AIR_NO_TOGGLE_PHI_LOOP");
        const bool no_togglephi = (no_togglephi_env && no_togglephi_env[0] != '\0' && no_togglephi_env[0] != '0');
        const char *trigwa_env = std::getenv("NM_AIR_TRIG_WA");
        const bool want_trigwa = (trigwa_env && trigwa_env[0] == '1' && trigwa_env[1] == '\0');
        const char *no_ubo_off_env = std::getenv("NM_AIR_NO_UBO_OFF_OPT");
        const bool no_ubo_off = (no_ubo_off_env && no_ubo_off_env[0] != '\0' && no_ubo_off_env[0] != '0');
        const char *icache_unroll_env = std::getenv("NM_AIR_ICACHE_UNROLL_CAP");
        const int icache_unroll_cap = (icache_unroll_env && icache_unroll_env[0] != '\0')
            ? std::max(0, std::atoi(icache_unroll_env)) : 0;
        const char *icache_min_env = std::getenv("NM_AIR_ICACHE_UNROLL_MIN_TOTAL");
        const int icache_min_total = (icache_min_env && icache_min_env[0] != '\0')
            ? std::max(0, std::atoi(icache_min_env)) : 900;
        const char *no_iorubo_env = std::getenv("NM_AIR_NO_IOR_UBO_FOLD");
        const bool no_iorubo = (no_iorubo_env && no_iorubo_env[0] != '\0' && no_iorubo_env[0] != '0');
        const char *no_rcpsq_env = std::getenv("NM_AIR_DISABLE_RCP_SQ_FOLD");
        const bool no_rcpsq = (no_rcpsq_env && no_rcpsq_env[0] != '\0' && no_rcpsq_env[0] != '0');
        const char *en_flatsel_env = std::getenv("NM_AIR_ENABLE_FLAT_CONST_SEL");
        const bool en_flatsel = (en_flatsel_env && en_flatsel_env[0] != '\0' && en_flatsel_env[0] != '0');
        const char *no_lfac_env = std::getenv("NM_AIR_NO_LOOP_FACTOR");
        const bool no_lfac = (no_lfac_env && no_lfac_env[0] != '\0' && no_lfac_env[0] != '0');
        const char *no_divcmp_env = std::getenv("NM_AIR_NO_DIV_CMP");
        const bool no_divcmp = (no_divcmp_env && no_divcmp_env[0] != '\0' && no_divcmp_env[0] != '0');
        const char *no_dotnorm_env = std::getenv("NM_AIR_NO_DOT_NORM");
        const bool no_dotnorm = (no_dotnorm_env && no_dotnorm_env[0] != '\0' && no_dotnorm_env[0] != '0');
        const char *no_nonneg_env = std::getenv("NM_AIR_NO_KNOWN_NONNEG");
        const bool no_nonneg = (no_nonneg_env && no_nonneg_env[0] != '\0' && no_nonneg_env[0] != '0');
        const char *no_fusebrk_env = std::getenv("NM_AIR_NO_FUSE_BREAKS");
        const bool no_fusebrk = (no_fusebrk_env && no_fusebrk_env[0] != '\0' && no_fusebrk_env[0] != '0');
        const char *no_geomr_env = std::getenv("NM_AIR_NO_GEOM_RATIO");
        const bool no_geomr = (no_geomr_env && no_geomr_env[0] != '\0' && no_geomr_env[0] != '0');
        const char *no_fzadd_env = std::getenv("NM_AIR_NO_FOLD_ZERO_ADD");
        const bool no_fzadd = (no_fzadd_env && no_fzadd_env[0] != '\0' && no_fzadd_env[0] != '0');
        const char *no_sinkalu_env = std::getenv("NM_AIR_NO_SINK_ALU");
        const bool no_sinkalu = (no_sinkalu_env && no_sinkalu_env[0] != '\0' && no_sinkalu_env[0] != '0');
        const char *no_sfuwar_env = std::getenv("NM_AIR_DISABLE_SFU_WAR_FIX");
        const bool no_sfuwar = (no_sfuwar_env && no_sfuwar_env[0] != '\0' && no_sfuwar_env[0] != '0');
        const char *no_kbssbo_env = std::getenv("NM_AIR_NO_KNOWN_BITS_SSBO");
        const bool no_kbssbo = (no_kbssbo_env && no_kbssbo_env[0] != '\0' && no_kbssbo_env[0] != '0');
        const char *no_f2f32phi_env = std::getenv("NM_AIR_NO_PROMOTE_F2F32_PHI");
        const bool no_f2f32phi = (no_f2f32phi_env && no_f2f32phi_env[0] != '\0' && no_f2f32phi_env[0] != '0');
        const char *no_hipow_env = std::getenv("NM_AIR_NO_HALF_INT_POW");
        const bool no_hipow = (no_hipow_env && no_hipow_env[0] != '\0' && no_hipow_env[0] != '0');
        const char *no_bitrev_env = std::getenv("NM_AIR_NO_BITREV_FOLD");
        const bool no_bitrev = (no_bitrev_env && no_bitrev_env[0] != '\0' && no_bitrev_env[0] != '0');
        const char *no_sub16_env = std::getenv("NM_AIR_NO_SUB16_UNPACK");
        const bool no_sub16 = (no_sub16_env && no_sub16_env[0] != '\0' && no_sub16_env[0] != '0');
        const char *no_rcpratio_env = std::getenv("NM_AIR_NO_RCP_RATIO_FOLD");
        const bool no_rcpratio = (no_rcpratio_env && no_rcpratio_env[0] != '\0' && no_rcpratio_env[0] != '0');
        const char *no_tightsy_env = std::getenv("NM_AIR_NO_TIGHT_SY_W128");
        const bool no_tightsy = (no_tightsy_env && no_tightsy_env[0] != '\0' && no_tightsy_env[0] != '0');
        const char *no_loopiv_env = std::getenv("NM_AIR_NO_LOOP_IV_SR");
        const bool no_loopiv = (no_loopiv_env && no_loopiv_env[0] != '\0' && no_loopiv_env[0] != '0');
        const char *no_loopaff_env = std::getenv("NM_AIR_NO_LOOP_AFFINE");
        const bool no_loopaff = (no_loopaff_env && no_loopaff_env[0] != '\0' && no_loopaff_env[0] != '0');
        const char *no_w8occ_env = std::getenv("NM_AIR_NO_W8_OCC_RETRY");
        const bool no_w8occ = (no_w8occ_env && no_w8occ_env[0] != '\0' && no_w8occ_env[0] != '0');
        const char *no_txfinc_env = std::getenv("NM_AIR_NO_TXF_FLOOR_INC_OPT");
        const bool no_txfinc = (no_txfinc_env && no_txfinc_env[0] != '\0' && no_txfinc_env[0] != '0');
        const char *no_f16div_env = std::getenv("NM_AIR_NO_WIDEN_F16_DIV");
        const bool no_f16div = (no_f16div_env && no_f16div_env[0] != '\0' && no_f16div_env[0] != '0');
        const char *no_fp16sub_env = std::getenv("NM_AIR_NO_FP16_SUBNORMAL_PROMOTE");
        const bool no_fp16sub = (no_fp16sub_env && no_fp16sub_env[0] != '\0' && no_fp16sub_env[0] != '0');
        const char *force_fine_deriv_env = std::getenv("NM_AIR_FORCE_FINE_DERIV");
        const bool force_fine_deriv = (force_fine_deriv_env && force_fine_deriv_env[0] != '\0' && force_fine_deriv_env[0] != '0');
        const char *no_par_imgblk_env = std::getenv("NM_AIR_NO_PAR_IMGBLK");
        const bool no_par_imgblk = (no_par_imgblk_env && no_par_imgblk_env[0] != '\0' && no_par_imgblk_env[0] != '0');
        const char *no_shfl_deriv_env = std::getenv("NM_AIR_NO_SHFL_DERIV");
        const bool no_shfl_deriv = (no_shfl_deriv_env && no_shfl_deriv_env[0] != '\0' && no_shfl_deriv_env[0] != '0');
        auto env_off = [](const char *k) -> bool {
            const char *e = std::getenv(k);
            return e && e[0] == '0';
        };
        auto env_on = [](const char *k) -> bool {
            const char *e = std::getenv(k);
            return e && e[0] != '\0' && e[0] != '0';
        };
        // Keep default revision tag compact (< 180 bytes) so air_cache files stay well under limits.
        // v123: bump past both upstream PR#137 (v122) and local v536 (v122) so unified upstream
        // + Mesa ir3 passes (dedup-preamble, fuse-reduce, opt-hoist-simplify-imul) never collide
        // with pre-merge disk caches.
        std::string tag = std::string(nm_air_compiler_source_tag()) + "-tpcap" + std::to_string(fstpcap) +
                          "-w128r" + std::to_string(w128_cap) + "mw" + std::to_string(w128_minw) +
                          "w4i" + std::to_string(w128_w4i);
        if (env_off("NM_IR3_DEDUP_PREAMBLE")) tag += "-nodeduppre";
        if (env_off("NM_IR3_FUSE_REDUCE_CLUSTERS")) tag += "-nofusered";
        if (env_off("NM_IR3_OPT_IMUL_HOIST")) tag += "-noimulopt";
        if (env_off("NM_IR3_HOIST_MUL")) tag += "-nohoistmul";
        if (env_off("NM_IR3_SIMPLIFY_CONST_MUL")) tag += "-nosimpcmul";
        if (force_fine_deriv) tag += "-finederiv";
        if (no_par_imgblk) tag += "-noparimgblk";
        if (no_shfl_deriv) tag += "-noshflderiv";
        if (env_off("NM_AIR_8BIT_GLOBAL_STORE")) tag += "-no8bgs";
        if (env_on("NM_AIR_PACK_UCHAR4_STORE")) tag += "-packu4";
        if (env_off("NM_AIR_OPT_LSR")) tag += "-nolsr";
        if (env_off("NM_AIR_OPT_UNROLL4_RO_NOIF")) tag += "-nounr4";
        if (env_off("NM_AIR_ADDR_IMUL24")) tag += "-noimul24";
        if (env_off("NM_AIR_SINK_LOOP_SFU")) tag += "-nosinksfu";
        if (env_off("NM_AIR_UBO_DIV_SPEC")) tag += "-noubodiv";
        if (env_off("NM_AIR_CS_SIMD32")) tag += "-nosimd32";
        if (env_off("NM_AIR_PROMOTE_RO_SSBO_TO_UBO")) tag += "-noroubo";
        if (env_off("NM_AIR_SMALL_TPG_SINGLE")) tag += "-nosmtpg";
        if (env_off("NM_AIR_CS_SINGLE_LOW_OCC")) tag += "-nolowocc";
        if (env_on("NM_AIR_RO_GLOBAL_PER_SLOT")) tag += "-rogl";
        if (env_on("NM_AIR_RO_SSBO_ISAM")) tag += "-roisam";
        if (no_w8occ) tag += "-now8occ";
        if (no_txfinc) tag += "-notxfinc";
        if (no_f16div) tag += "-nof16div";
        if (no_fp16sub) tag += "-nofp16sub";
        if (icache_unroll_cap != 0) tag += "-iuc" + std::to_string(icache_unroll_cap);
        if (icache_min_total != 900) tag += "-ium" + std::to_string(icache_min_total);
        if (no_iorubo) tag += "-noiorubo";
        if (no_rcpsq) tag += "-norcpsq";
        if (en_flatsel) tag += "-flatsel";
        if (no_lfac) tag += "-nolfac";
        if (no_divcmp) tag += "-nodivcmp";
        if (no_dotnorm) tag += "-nodotnorm";
        if (no_nonneg) tag += "-nononneg";
        if (no_fusebrk) tag += "-nofusebrk";
        if (no_geomr) tag += "-nogeomr";
        if (no_fzadd) tag += "-nofzadd";
        if (no_sinkalu) tag += "-nosinkalu";
        if (en_dynuboldc) tag += "-dynuboldc";
        if (no_sqrtrsq) tag += "-nosqrtrsq";
        if (no_togglephi) tag += "-notogglephi";
        if (want_trigwa) tag += "-trigwa";
        if (no_ubo_off) tag += "-noubooff";
        if (no_sfuwar) tag += "-nosfuwar";
        if (no_abtex) tag += "-noabtex";
        if (no_compact) tag += "-nocompact";
        if (no_keycache) tag += "-nokeycache";
        if (no_struct_tail) tag += "-nostructtail";
        if (no_ssbo_shift) tag += "-nossboshift";
        if (no_bitpack) tag += "-nobitpack";
        if (no_ldgk) tag += "-noldgk";
        if (no_ubop) tag += "-noubop";
        if (no_abtp) tag += "-noabubo";
        if (nosub32) tag += "-nosub32";
        if (noas1) tag += "-noas1ubo";
        if (noas1ssbo) tag += "-noas1ssbo";
        if (u8buf_enabled) tag += "-u8buf";
        if (no_kbssbo) tag += "-nokbssbo";
        if (no_f2f32phi) tag += "-nof2f32phi";
        if (no_hipow) tag += "-nohipow";
        if (no_bitrev) tag += "-nobitrev";
        if (no_sub16) tag += "-nosub16";
        if (no_rcpratio) tag += "-norcpratio";
        if (no_tightsy) tag += "-notightsy";
        if (no_loopiv) tag += "-noloopiv";
        if (no_loopaff) tag += "-noloopaff";
        if (nodevwrro) tag += "-nodevwrro";
        if (nolicm) tag += "-nolicm";
        if (nolicmspec) tag += "-nolicmspec";
        if (nodf) tag += "-nodf";
        if (noedisc) tag += "-noedisc";
        if (nossw) tag += "-nossw";
        if (noefu) tag += "-noefulicm";
        if (nodirro) tag += "-nodirro";
        if (nodirubo) tag += "-nodirubo";
        if (nofsdynubo) tag += "-nofsdynubo";
        if (ssbodynfold) tag += "-ssbodynfold";
        if (early_preamble_disabled()) tag += "-noep";
        if (a750_cs_early_preamble_enabled() && !early_preamble_disabled()) tag += "-csep";
        if (a740_early_preamble_enabled() && !early_preamble_disabled()) tag += "-a740ep";
        if (a740_preamble_consts_enabled() && !no_pre) tag += "-a740pre";
        if (predication_enabled(NM_AIR_CHIP_ADRENO_740)) tag += "-a740pred";
        if (predication_enabled(NM_AIR_CHIP_ADRENO_750)) tag += "-a750pred";
        return tag + base;
    }();
    return sRev.c_str();
}

uint32_t nm_air_compiler_chip_id(const NmAirCompiler *compiler) {
    return compiler ? compiler->chip_id : 0u;
}

NmAirStatus nm_air_metallib_list_functions(const uint8_t *metallib_bytes,
                                           size_t metallib_size,
                                           int verify_sha256,
                                           NmAirFunctionDesc **out_funcs,
                                           uint32_t *out_count) {
    if (!metallib_bytes || metallib_size == 0 || !out_funcs || !out_count) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    *out_funcs = nullptr;
    *out_count = 0;

    nm::air::MtlbArchive arc;
    std::string err;
    if (!nm::air::parse_mtlb(metallib_bytes, metallib_size, verify_sha256 != 0, arc, err)) {
        const char *log_err = std::getenv("NM_AIR_LOG_ERRORS");
        if (log_err && log_err[0] != '\0' && log_err[0] != '0') {
            std::fprintf(stderr, "[NM-AIR] parse_mtlb failed: %s (size=%zu, magic=%02x %02x %02x %02x %02x %02x %02x %02x)\n",
                         err.c_str(), metallib_size,
                         metallib_size > 0 ? metallib_bytes[0] : 0, metallib_size > 1 ? metallib_bytes[1] : 0,
                         metallib_size > 2 ? metallib_bytes[2] : 0, metallib_size > 3 ? metallib_bytes[3] : 0,
                         metallib_size > 4 ? metallib_bytes[4] : 0, metallib_size > 5 ? metallib_bytes[5] : 0,
                         metallib_size > 6 ? metallib_bytes[6] : 0, metallib_size > 7 ? metallib_bytes[7] : 0);
        }
        return NM_AIR_ERR_INVALID_MTLB;
    }

    if (arc.functions.empty()) return NM_AIR_OK;

    if (arc.functions.size() > SIZE_MAX / sizeof(NmAirFunctionDesc)) {
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    const size_t arr_bytes = arc.functions.size() * sizeof(NmAirFunctionDesc);
    size_t str_bytes = 0;
    for (const auto &f : arc.functions) {
        if (f.name.size() >= SIZE_MAX - str_bytes) {
            return NM_AIR_ERR_OUT_OF_MEMORY;
        }
        str_bytes += f.name.size() + 1u;
    }
    if (str_bytes > SIZE_MAX - arr_bytes) {
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }

    // Store descriptors and their full NUL-terminated UTF-8 names in one allocation so
    // arbitrary-length names (e.g. >255-byte CoreImage fused HDR DAG kernels) are never
    // truncated and nm_air_metallib_free_functions() still releases everything in one free().
    auto *raw = static_cast<uint8_t *>(std::calloc(1u, arr_bytes + str_bytes));
    if (!raw) return NM_AIR_ERR_OUT_OF_MEMORY;

    auto *arr = reinterpret_cast<NmAirFunctionDesc *>(raw);
    char *str_dst = reinterpret_cast<char *>(raw + arr_bytes);
    for (size_t i = 0; i < arc.functions.size(); ++i) {
        const auto &f = arc.functions[i];
        std::memcpy(str_dst, f.name.data(), f.name.size());
        str_dst[f.name.size()] = '\0';
        arr[i].name = str_dst;
        str_dst += f.name.size() + 1u;
        arr[i].stage = f.type;
        arr[i].air_major = f.air_major;
        arr[i].air_minor = f.air_minor;
        arr[i].lang_major = f.lang_major;
        arr[i].lang_minor = f.lang_minor;
        arr[i].bitcode_size = f.bitcode_size;
        std::memcpy(arr[i].sha256, f.sha256, 32);
    }

    *out_funcs = arr;
    *out_count = static_cast<uint32_t>(arc.functions.size());
    return NM_AIR_OK;
}

void nm_air_metallib_free_functions(NmAirFunctionDesc *funcs) {
    std::free(funcs);
}

NmAirMtlbIndex *nm_air_mtlb_index_create(const uint8_t *metallib_bytes, size_t metallib_size) {
    std::unique_ptr<NmAirMtlbIndex> owned;
    if (!metallib_bytes || metallib_size == 0) return nullptr;
    (void)nm::air::resolve_mtlb_index(nullptr, metallib_bytes, metallib_size, owned);
    return owned.release();
}

void nm_air_mtlb_index_destroy(NmAirMtlbIndex *index) { delete index; }

static NmAirStatus list_function_constants(const uint8_t *bc_ptr, size_t bc_size,
                                           NmAirFuncConstInfo **out_fcs, uint32_t *out_count);

NmAirStatus nm_air_mtlb_index_list_function_constants(const NmAirMtlbIndex *index,
                                                      const char *function_name,
                                                      NmAirFuncConstInfo **out_fcs,
                                                      uint32_t *out_count) {
    if (!index || !out_fcs || !out_count) return NM_AIR_ERR_INVALID_ARGUMENT;
    *out_fcs = nullptr;
    *out_count = 0;
    const nm::air::MtlbFunctionEntry *fe = nullptr;
    if (function_name && function_name[0] != '\0') {
        fe = index->find(function_name);
    } else if (index->arc.functions.size() == 1) {
        fe = &index->arc.functions[0];
    }
    if (!fe) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
    if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) return NM_AIR_ERR_INVALID_BITCODE;
    return list_function_constants(fe->bitcode_ptr, fe->bitcode_size, out_fcs, out_count);
}

NmAirStatus nm_air_metallib_list_function_constants(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    NmAirFuncConstInfo **out_fcs,
                                                    uint32_t *out_count) {
    if (!metallib_bytes || metallib_size == 0 || !out_fcs || !out_count) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    *out_fcs = nullptr;
    *out_count = 0;

    std::unique_ptr<NmAirMtlbIndex> owned;
    if (const NmAirMtlbIndex *index = nm::air::resolve_mtlb_index(nullptr, metallib_bytes, metallib_size, owned)) {
        return nm_air_mtlb_index_list_function_constants(index, function_name, out_fcs, out_count);
    }
    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    std::string err;
    if (!nm::air::unwrap_bitcode(metallib_bytes, metallib_size, bc_ptr, bc_size, err)) {
        return NM_AIR_ERR_INVALID_MTLB;
    }
    return list_function_constants(bc_ptr, bc_size, out_fcs, out_count);
}

static NmAirStatus list_function_constants(const uint8_t *bc_ptr, size_t bc_size,
                                           NmAirFuncConstInfo **out_fcs, uint32_t *out_count) {
    std::string err;
    struct FcListCache {
        std::mutex mu;
        std::unordered_map<std::string, std::vector<NmAirFuncConstInfo>> map;
    };
    static FcListCache &fc_cache = *new FcListCache();
    uint8_t bc_digest[32]{};
    nm::air::sha256_bytes(bc_ptr, bc_size, bc_digest);
    std::string fc_key;
    fc_key.reserve(32u + sizeof(size_t));
    fc_key.append(reinterpret_cast<const char *>(bc_digest), 32u);
    fc_key.append(reinterpret_cast<const char *>(&bc_size), sizeof(bc_size));
    {
        std::lock_guard<std::mutex> lk(fc_cache.mu);
        auto it = fc_cache.map.find(fc_key);
        if (it != fc_cache.map.end()) {
            const auto &vec = it->second;
            if (vec.empty()) return NM_AIR_OK;
            auto *cached_arr = static_cast<NmAirFuncConstInfo *>(
                std::calloc(vec.size(), sizeof(NmAirFuncConstInfo)));
            if (!cached_arr) return NM_AIR_ERR_OUT_OF_MEMORY;
            std::memcpy(cached_arr, vec.data(), vec.size() * sizeof(NmAirFuncConstInfo));
            *out_fcs = cached_arr;
            *out_count = static_cast<uint32_t>(vec.size());
            return NM_AIR_OK;
        }
    }

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }
    if (!nm::air::parse_air_metadata(mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    std::vector<NmAirFuncConstInfo> built(mod.func_constants.size());
    for (size_t i = 0; i < mod.func_constants.size(); ++i) {
        const auto &fc = mod.func_constants[i];
        built[i].index = fc.index;
        built[i].type = nm::air::encode_air_fc_type_str(fc.type_name);
        built[i].required = fc.required ? 1u : 0u;
        built[i].specialized = 0u;
        std::snprintf(built[i].name, sizeof(built[i].name), "%s", fc.user_name.c_str());
    }
    {
        std::lock_guard<std::mutex> lk(fc_cache.mu);
        if (fc_cache.map.size() >= 512u) fc_cache.map.clear();
        fc_cache.map.emplace(std::move(fc_key), built);
    }
    if (built.empty()) {
        return NM_AIR_OK;
    }

    auto *arr = static_cast<NmAirFuncConstInfo *>(
        std::calloc(built.size(), sizeof(NmAirFuncConstInfo)));
    if (!arr) return NM_AIR_ERR_OUT_OF_MEMORY;
    std::memcpy(arr, built.data(), built.size() * sizeof(NmAirFuncConstInfo));

    *out_fcs = arr;
    *out_count = static_cast<uint32_t>(built.size());
    return NM_AIR_OK;
}

void nm_air_metallib_free_function_constants(NmAirFuncConstInfo *fcs) {
    std::free(fcs);
}

} // extern "C"

namespace {

// Apple Metal exact enum values for NmAirInspectedReflection.
constexpr uint32_t kMtlArgBuffer               = 0u;
constexpr uint32_t kMtlArgThreadgroupMemory    = 1u;
constexpr uint32_t kMtlArgTexture              = 2u;
constexpr uint32_t kMtlArgSampler              = 3u;
constexpr uint32_t kMtlArgVisibleFunctionTable = 24u;

constexpr uint32_t kMtlAccessReadOnly  = 0u;
constexpr uint32_t kMtlAccessReadWrite = 1u;
constexpr uint32_t kMtlAccessWriteOnly = 2u;

constexpr uint32_t kMtlDataNone    = 0u;
constexpr uint32_t kMtlDataStruct  = 1u;
constexpr uint32_t kMtlDataArray   = 2u;
constexpr uint32_t kMtlDataFloat   = 3u;
constexpr uint32_t kMtlDataFloat2x2 = 7u;
constexpr uint32_t kMtlDataHalf    = 16u;
constexpr uint32_t kMtlDataHalf2x2 = 20u;
constexpr uint32_t kMtlDataInt     = 29u;
constexpr uint32_t kMtlDataUInt    = 33u;
constexpr uint32_t kMtlDataShort   = 37u;
constexpr uint32_t kMtlDataUShort  = 41u;
constexpr uint32_t kMtlDataChar    = 45u;
constexpr uint32_t kMtlDataUChar   = 49u;
constexpr uint32_t kMtlDataBool    = 53u;
constexpr uint32_t kMtlDataTexture = 58u;
constexpr uint32_t kMtlDataSampler = 59u;
constexpr uint32_t kMtlDataPointer = 60u;
constexpr uint32_t kMtlDataLong    = 103u;
constexpr uint32_t kMtlDataULong   = 107u;
constexpr uint32_t kMtlDataVft     = 115u;

constexpr uint32_t kReflNoneIdx = 0xFFFFFFFFu;

uint32_t map_air_access_to_mtl(uint32_t air_access) {
    if (air_access == 2u) return kMtlAccessWriteOnly;
    if (air_access == 3u) return kMtlAccessReadWrite;
    return kMtlAccessReadOnly;
}

uint32_t map_air_tex_to_mtl_type(uint32_t tex_dim, bool tex_array) {
    switch (tex_dim) {
        case 1u: return tex_array ? 1u : 0u; // 1DArray : 1D
        case 2u: return tex_array ? 3u : 2u; // 2DArray : 2D
        case 3u: return 7u;                  // 3D
        case 4u: return tex_array ? 6u : 5u; // CubeArray : Cube
        case 5u: return 9u;                  // TextureBuffer
        case 6u: return tex_array ? 8u : 4u; // 2DMultisampleArray : 2DMultisample
        default: return 2u;                  // 2D
    }
}

uint32_t parse_mtl_tex_data_type(const std::string &tn) {
    const size_t lt = tn.find('<');
    if (lt == std::string::npos) return kMtlDataFloat;
    const size_t gt = tn.find_first_of(",>", lt + 1u);
    std::string inner = tn.substr(lt + 1u, (gt == std::string::npos) ? std::string::npos : (gt - lt - 1u));
    while (!inner.empty() && (inner.front() == ' ' || inner.front() == '\t')) inner.erase(inner.begin());
    while (!inner.empty() && (inner.back() == ' ' || inner.back() == '\t')) inner.pop_back();
    if (inner == "half" || inner == "_Float16") return kMtlDataHalf;
    if (inner == "int" || inner == "int32_t") return kMtlDataInt;
    if (inner == "uint" || inner == "unsigned int" || inner == "uint32_t") return kMtlDataUInt;
    if (inner == "short" || inner == "int16_t") return kMtlDataShort;
    if (inner == "ushort" || inner == "unsigned short" || inner == "uint16_t") return kMtlDataUShort;
    return kMtlDataFloat;
}

void parse_tex_info_from_name(const std::string &tn,
                              uint32_t &out_tex_type,
                              uint32_t &out_tex_data_type,
                              uint32_t &out_is_depth,
                              uint32_t &out_is_ms) {
    const bool is_depth = (tn.find("depth") != std::string::npos);
    const bool is_array = (tn.find("_array") != std::string::npos);
    uint32_t dim = 2u;
    if (tn.find("texture_buffer") != std::string::npos) dim = 5u;
    else if (tn.find("2d_ms") != std::string::npos) dim = 6u;
    else if (tn.find("cube") != std::string::npos) dim = 4u;
    else if (tn.find("3d") != std::string::npos) dim = 3u;
    else if (tn.find("1d") != std::string::npos) dim = 1u;
    out_tex_type = map_air_tex_to_mtl_type(dim, is_array);
    out_tex_data_type = is_depth ? kMtlDataFloat : parse_mtl_tex_data_type(tn);
    out_is_depth = is_depth ? 1u : 0u;
    out_is_ms = (dim == 6u) ? 1u : 0u;
}

uint32_t parse_mtl_data_type_name(const std::string &raw) {
    std::string s = raw;
    auto trim = [](std::string &str) {
        while (!str.empty() && (str.front() == ' ' || str.front() == '\t')) str.erase(str.begin());
        while (!str.empty() && (str.back() == ' ' || str.back() == '\t')) str.pop_back();
    };
    trim(s);
    // Strip common Metal/C++ qualifiers and pointer/reference decorators.
    static const char *const kPrefixes[] = {
        "const ", "volatile ", "device ", "constant ", "threadgroup ", "thread ", "struct ", "class ", "metal::", "packed_",
    };
    bool stripped = true;
    while (stripped) {
        stripped = false;
        for (const char *p : kPrefixes) {
            const size_t pl = std::strlen(p);
            if (s.size() > pl && s.compare(0, pl, p) == 0) {
                s.erase(0, pl);
                trim(s);
                stripped = true;
            }
        }
    }
    while (!s.empty() && (s.back() == '*' || s.back() == '&' || s.back() == ' ')) {
        s.pop_back();
    }
    trim(s);
    if (s.empty()) return kMtlDataNone;
    if (s.find("texture") != std::string::npos || s.find("depth") != std::string::npos) return kMtlDataTexture;
    if (s == "sampler") return kMtlDataSampler;
    if (s.find("visible_function_table") != std::string::npos) return kMtlDataVft;

    auto match_mat = [](const std::string &n, const char *base, uint32_t base_id) -> uint32_t {
        const size_t bl = std::strlen(base);
        if (n.size() != bl + 3u || n.compare(0, bl, base) != 0 || n[bl + 1u] != 'x') return 0u;
        const char cols = n[bl], rows = n[bl + 2u];
        if (cols < '2' || cols > '4' || rows < '2' || rows > '4') return 0u;
        return base_id + static_cast<uint32_t>((cols - '2') * 3 + (rows - '2'));
    };
    if (uint32_t m = match_mat(s, "float", kMtlDataFloat2x2)) return m;
    if (uint32_t m = match_mat(s, "half", kMtlDataHalf2x2)) return m;

    auto match_vec = [](const std::string &n, const char *base, uint32_t base_id) -> uint32_t {
        const size_t bl = std::strlen(base);
        if (n == base) return base_id;
        if (n.size() == bl + 1u && n.compare(0, bl, base) == 0 && n[bl] >= '2' && n[bl] <= '4') {
            return base_id + static_cast<uint32_t>(n[bl] - '1');
        }
        return 0u;
    };
    if (uint32_t v = match_vec(s, "float", kMtlDataFloat)) return v;
    if (uint32_t v = match_vec(s, "half", kMtlDataHalf)) return v;
    if (s == "_Float16") return kMtlDataHalf;
    if (uint32_t v = match_vec(s, "int", kMtlDataInt)) return v;
    if (s == "int32_t") return kMtlDataInt;
    if (uint32_t v = match_vec(s, "uint", kMtlDataUInt)) return v;
    if (s == "unsigned int" || s == "uint32_t") return kMtlDataUInt;
    if (uint32_t v = match_vec(s, "short", kMtlDataShort)) return v;
    if (s == "int16_t") return kMtlDataShort;
    if (uint32_t v = match_vec(s, "ushort", kMtlDataUShort)) return v;
    if (s == "unsigned short" || s == "uint16_t") return kMtlDataUShort;
    if (uint32_t v = match_vec(s, "char", kMtlDataChar)) return v;
    if (s == "signed char" || s == "int8_t") return kMtlDataChar;
    if (uint32_t v = match_vec(s, "uchar", kMtlDataUChar)) return v;
    if (s == "unsigned char" || s == "uint8_t") return kMtlDataUChar;
    if (uint32_t v = match_vec(s, "bool", kMtlDataBool)) return v;
    if (uint32_t v = match_vec(s, "long", kMtlDataLong)) return v;
    if (s == "int64_t") return kMtlDataLong;
    if (uint32_t v = match_vec(s, "ulong", kMtlDataULong)) return v;
    if (s == "unsigned long" || s == "uint64_t") return kMtlDataULong;
    return kMtlDataNone;
}

uint32_t infer_mtl_data_type_from_air_type(const nm::air::AirModule &mod, uint32_t tid) {
    if (tid >= mod.types.size()) return kMtlDataNone;
    const nm::air::AirType &t = mod.types[tid];
    switch (t.kind) {
        case nm::air::TypeKind::Float:  return kMtlDataFloat;
        case nm::air::TypeKind::Half:   return kMtlDataHalf;
        case nm::air::TypeKind::Integer:
            if (t.bit_width == 1u) return kMtlDataBool;
            if (t.bit_width <= 8u) return kMtlDataUChar;
            if (t.bit_width <= 16u) return kMtlDataUShort;
            if (t.bit_width <= 32u) return kMtlDataUInt;
            return kMtlDataULong;
        case nm::air::TypeKind::Vector: {
            const uint32_t elem = infer_mtl_data_type_from_air_type(mod, t.elem_type);
            if (t.count >= 2u && t.count <= 4u &&
                (elem == kMtlDataFloat || elem == kMtlDataHalf || elem == kMtlDataInt ||
                 elem == kMtlDataUInt || elem == kMtlDataShort || elem == kMtlDataUShort ||
                 elem == kMtlDataChar || elem == kMtlDataUChar || elem == kMtlDataBool ||
                 elem == kMtlDataLong || elem == kMtlDataULong)) {
                return elem + static_cast<uint32_t>(t.count - 1u);
            }
            return elem;
        }
        case nm::air::TypeKind::Struct:  return kMtlDataStruct;
        case nm::air::TypeKind::Array:   return kMtlDataArray;
        case nm::air::TypeKind::Pointer: return kMtlDataPointer;
        case nm::air::TypeKind::Opaque:
            if (t.name.find("texture") != std::string::npos || t.name.find("depth") != std::string::npos) {
                return kMtlDataTexture;
            }
            if (t.name.find("sampler") != std::string::npos) return kMtlDataSampler;
            return kMtlDataNone;
        default:
            return kMtlDataNone;
    }
}

struct ReflArenaBuilder {
    const nm::air::AirModule &mod;
    std::vector<NmAirReflTypeNode> types;
    std::vector<NmAirReflStructMember> members;

    const nm::air::AirMetadata *get_md(uint32_t id) const {
        if (id == 0u || id >= mod.metadata.size()) return nullptr;
        return &mod.metadata[id];
    }
    bool md_str(uint32_t id, std::string &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::String) return false;
        out = m->str;
        return true;
    }
    bool md_u64(uint32_t id, uint64_t &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::Value) return false;
        const auto *c = mod.lookup_constant(nullptr, m->val_id);
        if (!c) return false;
        if (c->kind == nm::air::ValueKind::ConstInt) { out = c->int_val; return true; }
        if (c->kind == nm::air::ValueKind::ConstNull) { out = 0u; return true; }
        return false;
    }

    uint32_t push_node(const NmAirReflTypeNode &n) {
        const uint32_t idx = static_cast<uint32_t>(types.size());
        types.push_back(n);
        return idx;
    }

    static NmAirReflTypeNode make_empty_node(uint32_t dt) {
        NmAirReflTypeNode n{};
        n.data_type = dt;
        n.element_type_idx = kReflNoneIdx;
        return n;
    }

    uint32_t build_from_air_type(uint32_t tid, int depth) {
        if (depth > 16 || tid >= mod.types.size()) return kReflNoneIdx;
        const nm::air::AirType &t = mod.types[tid];
        if (t.kind == nm::air::TypeKind::Struct) {
            std::vector<NmAirReflStructMember> local_m;
            local_m.reserve(t.fields.size());
            for (size_t fi = 0; fi < t.fields.size(); ++fi) {
                const uint32_t ftid = t.fields[fi];
                NmAirReflStructMember sm{};
                std::snprintf(sm.name, sizeof(sm.name), "field_%zu", fi);
                sm.offset = mod.struct_field_offset(tid, static_cast<uint32_t>(fi));
                sm.data_type = infer_mtl_data_type_from_air_type(mod, ftid);
                sm.type_idx = kReflNoneIdx;
                sm.argument_index = kReflNoneIdx;
                if (sm.data_type == kMtlDataStruct || sm.data_type == kMtlDataArray ||
                    sm.data_type == kMtlDataPointer || sm.data_type == kMtlDataTexture) {
                    sm.type_idx = build_from_air_type(ftid, depth + 1);
                }
                local_m.push_back(sm);
            }
            NmAirReflTypeNode sn = make_empty_node(kMtlDataStruct);
            sn.member_start = static_cast<uint32_t>(members.size());
            sn.member_count = static_cast<uint32_t>(local_m.size());
            sn.data_size = mod.type_size_bytes(tid);
            members.insert(members.end(), local_m.begin(), local_m.end());
            return push_node(sn);
        }
        if (t.kind == nm::air::TypeKind::Array) {
            const uint32_t elem_idx = build_from_air_type(t.elem_type, depth + 1);
            NmAirReflTypeNode an = make_empty_node(kMtlDataArray);
            an.element_type_idx = elem_idx;
            an.array_length = static_cast<uint32_t>(t.count);
            an.array_stride = mod.type_size_bytes(t.elem_type);
            an.data_size = mod.type_size_bytes(tid);
            return push_node(an);
        }
        if (t.kind == nm::air::TypeKind::Pointer) {
            const uint32_t elem_idx = t.is_opaque_ptr ? kReflNoneIdx : build_from_air_type(t.elem_type, depth + 1);
            NmAirReflTypeNode pn = make_empty_node(kMtlDataPointer);
            pn.element_type_idx = elem_idx;
            pn.alignment = t.is_opaque_ptr ? 1u : std::max<uint32_t>(1u, mod.type_align_bytes(t.elem_type));
            pn.data_size = t.is_opaque_ptr ? 0u : mod.type_size_bytes(t.elem_type);
            pn.access = (t.addr_space == 2u) ? kMtlAccessReadOnly : kMtlAccessReadWrite;
            return push_node(pn);
        }
        if (t.kind == nm::air::TypeKind::Opaque &&
            (t.name.find("texture") != std::string::npos || t.name.find("depth") != std::string::npos)) {
            NmAirReflTypeNode tn = make_empty_node(kMtlDataTexture);
            uint32_t is_ms = 0u;
            parse_tex_info_from_name(t.name, tn.texture_type, tn.texture_data_type, tn.is_depth_texture, is_ms);
            tn.access = kMtlAccessReadOnly;
            return push_node(tn);
        }
        const uint32_t dt = infer_mtl_data_type_from_air_type(mod, tid);
        NmAirReflTypeNode sn = make_empty_node(dt);
        sn.data_size = mod.type_size_bytes(tid);
        return push_node(sn);
    }

    uint32_t build_from_array_md(uint32_t md_id, uint32_t hint_size, int depth) {
        if (depth > 16) return kReflNoneIdx;
        const auto *amd = get_md(md_id);
        if (!amd || amd->kind != nm::air::MdKind::Node || amd->operands.empty()) return kReflNoneIdx;
        const auto &ops = amd->operands;
        uint64_t len = 0u, stride = 0u, arg_stride = 0u;
        std::string elem_tn;
        size_t j = 0u;
        if (j < ops.size() && md_u64(ops[j], len)) ++j;
        if (j < ops.size() && md_u64(ops[j], stride)) ++j;
        if (j < ops.size() && md_str(ops[j], elem_tn)) {
            ++j;
        } else {
            if (j < ops.size() && md_u64(ops[j], arg_stride)) ++j;
            if (j < ops.size() && md_str(ops[j], elem_tn)) ++j;
        }
        uint32_t elem_idx = kReflNoneIdx;
        while (j < ops.size()) {
            std::string tag;
            if (!md_str(ops[j], tag)) { ++j; continue; }
            if (tag == "air.struct_type_info" && j + 1u < ops.size()) {
                elem_idx = build_from_struct_md(ops[j + 1u], static_cast<uint32_t>(stride), depth + 1);
                j += 2u;
            } else if (tag == "air.array_type_info" && j + 1u < ops.size()) {
                elem_idx = build_from_array_md(ops[j + 1u], static_cast<uint32_t>(stride), depth + 1);
                j += 2u;
            } else {
                ++j;
            }
        }
        if (elem_idx == kReflNoneIdx) {
            const uint32_t edt = parse_mtl_data_type_name(elem_tn);
            NmAirReflTypeNode en = make_empty_node(edt);
            en.data_size = static_cast<uint32_t>(stride);
            if (edt == kMtlDataTexture) {
                uint32_t is_ms = 0u;
                parse_tex_info_from_name(elem_tn, en.texture_type, en.texture_data_type, en.is_depth_texture, is_ms);
            }
            elem_idx = push_node(en);
        }
        NmAirReflTypeNode an = make_empty_node(kMtlDataArray);
        an.element_type_idx = elem_idx;
        an.array_length = static_cast<uint32_t>(len);
        an.array_stride = static_cast<uint32_t>(stride);
        an.arg_index_stride = static_cast<uint32_t>(arg_stride);
        an.data_size = hint_size ? hint_size : static_cast<uint32_t>(len * stride);
        return push_node(an);
    }

    uint32_t build_from_struct_md(uint32_t md_id, uint32_t hint_size, int depth) {
        if (depth > 16) return kReflNoneIdx;
        const auto *sti = get_md(md_id);
        if (!sti || sti->kind != nm::air::MdKind::Node) return kReflNoneIdx;
        const auto &ops = sti->operands;
        std::vector<NmAirReflStructMember> local_m;
        uint32_t max_end = 0u;
        size_t j = 0u;
        while (j < ops.size()) {
            uint32_t prefix_struct_md = 0u;
            std::string prefix_tag;
            if (j + 1u < ops.size() && md_str(ops[j], prefix_tag) &&
                prefix_tag == "air.struct_type_info") {
                // AIR places nested struct_type_info immediately before the member's 5-tuple.
                prefix_struct_md = ops[j + 1u];
                j += 2u;
            }
            uint64_t bo = 0u, bs = 0u, arr_len = 0u;
            std::string tn, fn;
            if (j + 4u < ops.size() &&
                md_u64(ops[j], bo) &&
                md_u64(ops[j + 1u], bs) &&
                md_u64(ops[j + 2u], arr_len) &&
                md_str(ops[j + 3u], tn) &&
                md_str(ops[j + 4u], fn)) {
                j += 5u;
                NmAirReflStructMember sm{};
                std::snprintf(sm.name, sizeof(sm.name), "%s", fn.c_str());
                sm.offset = static_cast<uint32_t>(bo);
                sm.data_type = parse_mtl_data_type_name(tn);
                sm.type_idx = kReflNoneIdx;
                sm.argument_index = kReflNoneIdx;
                const uint32_t span = (arr_len > 0u)
                    ? static_cast<uint32_t>(arr_len * bs)
                    : static_cast<uint32_t>(bs);
                max_end = std::max<uint32_t>(max_end, static_cast<uint32_t>(bo) + span);

                uint32_t child_struct_md = prefix_struct_md;
                uint32_t child_array_md = 0u;
                uint32_t indirect_md = 0u;
                while (j < ops.size()) {
                    std::string tag;
                    if (!md_str(ops[j], tag)) break;
                    if (tag == "air.struct_type_info" && j + 1u < ops.size()) {
                        // Real Apple AIR places "air.struct_type_info" as a prefix before the next
                        // member's 5-tuple; synthetic fixtures may place it as a suffix on a struct
                        // member whose type_name is a struct followed by a non-struct next member.
                        std::string next_tn;
                        const bool next_is_struct =
                            (j + 5u < ops.size() && md_str(ops[j + 5u], next_tn) &&
                             parse_mtl_data_type_name(next_tn) == kMtlDataNone);
                        if (child_struct_md == 0u && sm.data_type == kMtlDataNone && !next_is_struct) {
                            child_struct_md = ops[j + 1u];
                            j += 2u;
                            continue;
                        }
                        break;
                    }
                    if (tag == "air.indirect_argument" && j + 1u < ops.size()) {
                        indirect_md = ops[j + 1u];
                        j += 2u;
                    } else if (tag == "air.array_type_info" && j + 1u < ops.size()) {
                        child_array_md = ops[j + 1u];
                        j += 2u;
                    } else if ((tag == "air.render_target" || tag == "air.raster_order_group") &&
                               j + 1u < ops.size()) {
                        j += 2u;
                    } else {
                        ++j;
                    }
                }

                // Parse optional [[id(N)]] & resource access from air.indirect_argument
                uint32_t ind_access = kMtlAccessReadOnly;
                uint32_t ind_buf_align = 1u;
                uint32_t ind_buf_size = static_cast<uint32_t>(bs);
                bool ind_is_buf = false;
                bool ind_is_argbuf = false;
                bool ind_is_tex = false;
                bool ind_is_smp = false;
                bool ind_is_const = false;
                uint64_t indirect_first_id = 0u;
                if (indirect_md != 0u) {
                    const auto *imd = get_md(indirect_md);
                    if (imd && imd->kind == nm::air::MdKind::Node) {
                        for (size_t k = 0u; k < imd->operands.size(); ++k) {
                            std::string ik;
                            if (!md_str(imd->operands[k], ik)) continue;
                            uint64_t iv = 0u;
                            if (ik == "air.location_index" && k + 1u < imd->operands.size() &&
                                md_u64(imd->operands[k + 1u], iv)) {
                                sm.argument_index = static_cast<uint32_t>(iv);
                                ++k;
                                uint64_t cnt = 0u;
                                if (k + 1u < imd->operands.size() && md_u64(imd->operands[k + 1u], cnt)) {
                                    ++k;
                                }
                            } else if (ik == "air.buffer") {
                                ind_is_buf = true;
                            } else if (ik == "air.indirect_buffer") {
                                ind_is_buf = true;
                                ind_is_argbuf = true;
                            } else if (ik == "air.texture") {
                                ind_is_tex = true;
                            } else if (ik == "air.sampler") {
                                ind_is_smp = true;
                            } else if (ik == "air.indirect_constant") {
                                ind_is_const = true;
                            } else if (ik == "air.read") {
                                ind_access = kMtlAccessReadOnly;
                            } else if (ik == "air.write") {
                                ind_access = kMtlAccessWriteOnly;
                            } else if (ik == "air.read_write") {
                                ind_access = kMtlAccessReadWrite;
                            } else if (ik == "air.arg_type_align_size" && k + 1u < imd->operands.size() &&
                                       md_u64(imd->operands[k + 1u], iv)) {
                                ind_buf_align = std::max<uint32_t>(1u, static_cast<uint32_t>(iv));
                                ++k;
                            } else if (ik == "air.arg_type_size" && k + 1u < imd->operands.size() &&
                                       md_u64(imd->operands[k + 1u], iv)) {
                                ind_buf_size = static_cast<uint32_t>(iv);
                                ++k;
                            } else if (ik == "air.struct_type_info" && k + 1u < imd->operands.size()) {
                                if (child_struct_md == 0u) child_struct_md = imd->operands[k + 1u];
                                ++k;
                            } else if (ik == "air.array_type_info" && k + 1u < imd->operands.size()) {
                                if (child_array_md == 0u) child_array_md = imd->operands[k + 1u];
                                ++k;
                            }
                        }
                    } else if (md_u64(indirect_md, indirect_first_id)) {
                        sm.argument_index = static_cast<uint32_t>(indirect_first_id);
                    }
                }

                uint32_t elem_type_idx = kReflNoneIdx;
                if (ind_is_tex || sm.data_type == kMtlDataTexture) {
                    sm.data_type = kMtlDataTexture;
                    NmAirReflTypeNode tx = make_empty_node(kMtlDataTexture);
                    uint32_t is_ms = 0u;
                    parse_tex_info_from_name(tn, tx.texture_type, tx.texture_data_type, tx.is_depth_texture, is_ms);
                    tx.access = ind_access;
                    elem_type_idx = push_node(tx);
                } else if (ind_is_smp || sm.data_type == kMtlDataSampler) {
                    sm.data_type = kMtlDataSampler;
                } else if (ind_is_buf && !ind_is_const) {
                    sm.data_type = kMtlDataPointer;
                    uint32_t elem_idx = kReflNoneIdx;
                    if (child_struct_md != 0u) {
                        elem_idx = build_from_struct_md(child_struct_md, ind_buf_size, depth + 1);
                    } else if (child_array_md != 0u) {
                        elem_idx = build_from_array_md(child_array_md, ind_buf_size, depth + 1);
                    } else {
                        NmAirReflTypeNode en = make_empty_node(parse_mtl_data_type_name(tn));
                        en.data_size = ind_buf_size;
                        elem_idx = push_node(en);
                    }
                    NmAirReflTypeNode pn = make_empty_node(kMtlDataPointer);
                    pn.element_type_idx = elem_idx;
                    pn.alignment = ind_buf_align;
                    pn.data_size = ind_buf_size;
                    pn.access = ind_access;
                    pn.is_argument_buffer = ind_is_argbuf ? 1u : 0u;
                    elem_type_idx = push_node(pn);
                } else if (child_struct_md != 0u) {
                    sm.data_type = kMtlDataStruct;
                    elem_type_idx = build_from_struct_md(child_struct_md, static_cast<uint32_t>(bs), depth + 1);
                } else if (child_array_md != 0u) {
                    sm.data_type = kMtlDataArray;
                    elem_type_idx = build_from_array_md(child_array_md, static_cast<uint32_t>(bs), depth + 1);
                }
                if (arr_len > 0u && sm.data_type != kMtlDataArray) {
                    if (elem_type_idx == kReflNoneIdx) {
                        NmAirReflTypeNode en = make_empty_node(sm.data_type);
                        en.data_size = static_cast<uint32_t>(bs);
                        elem_type_idx = push_node(en);
                    }
                    NmAirReflTypeNode an = make_empty_node(kMtlDataArray);
                    an.element_type_idx = elem_type_idx;
                    an.array_length = static_cast<uint32_t>(arr_len);
                    an.array_stride = static_cast<uint32_t>(bs);
                    an.arg_index_stride = 1u;
                    an.data_size = static_cast<uint32_t>(arr_len * bs);
                    sm.data_type = kMtlDataArray;
                    sm.type_idx = push_node(an);
                } else {
                    sm.type_idx = elem_type_idx;
                }
                local_m.push_back(sm);
            } else {
                ++j;
            }
        }
        NmAirReflTypeNode sn = make_empty_node(kMtlDataStruct);
        sn.member_start = static_cast<uint32_t>(members.size());
        sn.member_count = static_cast<uint32_t>(local_m.size());
        sn.data_size = hint_size ? hint_size : max_end;
        members.insert(members.end(), local_m.begin(), local_m.end());
        return push_node(sn);
    }
};

struct ArgBufLayoutBuilder {
    const nm::air::AirModule &mod;
    const std::unordered_map<uint32_t, NmAirFuncConstValue> &fc_map;
    std::vector<NmAirArgBufLayout> layouts;
    std::vector<NmAirArgBufSlot> slots;
    std::unordered_set<uint32_t> active_md;

    const nm::air::AirMetadata *get_md(uint32_t id) const {
        if (id == 0u || id >= mod.metadata.size()) return nullptr;
        return &mod.metadata[id];
    }
    bool md_str(uint32_t id, std::string &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::String) return false;
        out = m->str;
        return true;
    }
    bool md_u64_or_fc(uint32_t id, uint64_t &out) const {
        const auto *m = get_md(id);
        if (!m || m->kind != nm::air::MdKind::Value) return false;
        if (const auto *c = mod.lookup_constant(nullptr, m->val_id)) {
            if (c->kind == nm::air::ValueKind::ConstInt) { out = c->int_val; return true; }
            if (c->kind == nm::air::ValueKind::ConstNull) { out = 0u; return true; }
        }
        if (auto fcit = mod.global_to_fc_index.find(m->val_id); fcit != mod.global_to_fc_index.end()) {
            auto it = fc_map.find(fcit->second);
            if (it == fc_map.end()) { out = 0u; return true; }
            uint64_t raw = 0u;
            const size_t n = std::min<size_t>(
                sizeof(raw), (it->second.size > 0u && it->second.size <= sizeof(it->second.data))
                                 ? static_cast<size_t>(it->second.size)
                                 : sizeof(it->second.data));
            if (n > 0u) std::memcpy(&raw, it->second.data, n);
            out = raw;
            return true;
        }
        return false;
    }

    bool decode_struct(uint32_t md_id,
                       int depth,
                       std::vector<NmAirArgBufSlot> &out_slots,
                       uint32_t &out_id_span,
                       uint32_t &out_max_end) {
        out_slots.clear();
        out_id_span = 0u;
        out_max_end = 0u;
        if (depth > 16) return false;
        const auto *sti = get_md(md_id);
        if (!sti || sti->kind != nm::air::MdKind::Node) return false;
        if (!active_md.insert(md_id).second) return false;
        struct ScopeGuard {
            std::unordered_set<uint32_t> &s;
            uint32_t id;
            ~ScopeGuard() { s.erase(id); }
        } guard{active_md, md_id};

        const auto &ops = sti->operands;
        size_t j = 0u;
        while (j < ops.size()) {
            uint32_t prefix_struct_md = 0u;
            std::string prefix_tag;
            if (j + 1u < ops.size() && md_str(ops[j], prefix_tag) &&
                prefix_tag == "air.struct_type_info") {
                prefix_struct_md = ops[j + 1u];
                j += 2u;
            }
            uint64_t bo64 = 0u, bs64 = 0u, al64 = 0u;
            std::string tn, fn;
            if (!(j + 4u < ops.size() &&
                  md_u64_or_fc(ops[j], bo64) &&
                  md_u64_or_fc(ops[j + 1u], bs64) &&
                  md_u64_or_fc(ops[j + 2u], al64) &&
                  md_str(ops[j + 3u], tn) &&
                  md_str(ops[j + 4u], fn))) {
                return false;
            }
            j += 5u;
            if (bo64 > UINT32_MAX || bs64 > UINT32_MAX || al64 > UINT32_MAX) return false;
            const uint32_t bo = static_cast<uint32_t>(bo64);
            const uint32_t bs = static_cast<uint32_t>(bs64);
            const uint32_t arr_len = static_cast<uint32_t>(al64);
            const uint32_t outer = std::max<uint32_t>(1u, arr_len);
            if (bs > 0u && outer > (UINT32_MAX - bo) / bs) return false;
            out_max_end = std::max<uint32_t>(out_max_end, bo + outer * bs);

            uint32_t indirect_md = 0u;
            bool has_indirect = false;
            while (j < ops.size()) {
                std::string tag;
                if (!md_str(ops[j], tag)) break;
                if (tag == "air.struct_type_info") break;
                if (tag == "air.indirect_argument" && j + 1u < ops.size()) {
                    if (has_indirect) return false;
                    has_indirect = true;
                    indirect_md = ops[j + 1u];
                    j += 2u;
                } else if ((tag == "air.render_target" || tag == "air.raster_order_group" ||
                            tag == "air.array_type_info") && j + 1u < ops.size()) {
                    j += 2u;
                } else {
                    ++j;
                }
            }

            if (has_indirect) {
                uint64_t first_id64 = 0u;
                const auto *imd = get_md(indirect_md);
                if (imd && imd->kind == nm::air::MdKind::Node) {
                    bool have_kind = false;
                    uint32_t kind = NM_AIR_ARGBUF_CONSTANT;
                    bool is_argbuf = false;
                    bool have_id = false;
                    uint32_t id = 0u;
                    uint32_t per_slot = 1u;
                    uint32_t nested_struct_md = prefix_struct_md;
                    uint32_t nested_size = 0u;
                    uint32_t nested_align = 1u;
                    for (size_t k = 0u; k < imd->operands.size(); ++k) {
                        std::string ik;
                        if (!md_str(imd->operands[k], ik)) continue;
                        uint64_t iv = 0u;
                        if (ik == "air.buffer") {
                            kind = NM_AIR_ARGBUF_BUFFER; have_kind = true;
                        } else if (ik == "air.indirect_buffer") {
                            kind = NM_AIR_ARGBUF_BUFFER; have_kind = true; is_argbuf = true;
                        } else if (ik == "air.texture") {
                            kind = NM_AIR_ARGBUF_TEXTURE; have_kind = true;
                        } else if (ik == "air.sampler") {
                            kind = NM_AIR_ARGBUF_SAMPLER; have_kind = true;
                        } else if (ik == "air.visible_function_table") {
                            kind = NM_AIR_ARGBUF_VFT; have_kind = true;
                        } else if (ik == "air.indirect_constant") {
                            kind = NM_AIR_ARGBUF_CONSTANT; have_kind = true;
                        } else if (ik == "air.location_index" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            id = static_cast<uint32_t>(iv);
                            have_id = true;
                            ++k;
                            uint64_t cnt = 0u;
                            if (k + 1u < imd->operands.size() && md_u64_or_fc(imd->operands[k + 1u], cnt)) {
                                if (cnt > UINT32_MAX) return false;
                                per_slot = std::max<uint32_t>(1u, static_cast<uint32_t>(cnt));
                                ++k;
                            }
                        } else if (ik == "air.arg_type_size" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            nested_size = static_cast<uint32_t>(iv);
                            ++k;
                        } else if (ik == "air.arg_type_align_size" && k + 1u < imd->operands.size() &&
                                   md_u64_or_fc(imd->operands[k + 1u], iv)) {
                            if (iv > UINT32_MAX) return false;
                            nested_align = std::max<uint32_t>(1u, static_cast<uint32_t>(iv));
                            ++k;
                        } else if (ik == "air.struct_type_info" && k + 1u < imd->operands.size()) {
                            if (nested_struct_md == 0u) nested_struct_md = imd->operands[k + 1u];
                            ++k;
                        }
                    }
                    if (!have_kind || !have_id) return false;
                    if (arr_len > 0u && per_slot > 1u) return false;
                    if (bs == 0u || (bs % per_slot) != 0u) return false;
                    const uint32_t elem_size = bs / per_slot;
                    if (kind != NM_AIR_ARGBUF_CONSTANT && elem_size != 8u) return false;
                    if (outer > UINT32_MAX / per_slot) return false;
                    const uint32_t total_count = outer * per_slot;
                    uint32_t nested_idx = kReflNoneIdx;
                    if (is_argbuf && nested_struct_md != 0u) {
                        if (!build_layout(nested_struct_md, nested_size, nested_align, depth + 1, nested_idx)) {
                            return false;
                        }
                    }
                    for (uint32_t q = 0u; q < total_count; ++q) {
                        NmAirArgBufSlot slot{};
                        slot.argument_index = id + q;
                        slot.kind = kind;
                        slot.byte_offset = bo + q * elem_size;
                        slot.byte_size = elem_size;
                        slot.nested_layout = nested_idx;
                        out_slots.push_back(slot);
                    }
                    if (id > UINT32_MAX - total_count) return false;
                    out_id_span = std::max(out_id_span, id + total_count);
                } else if (md_u64_or_fc(indirect_md, first_id64)) {
                    if (first_id64 > UINT32_MAX || prefix_struct_md == 0u) return false;
                    const uint32_t first_id = static_cast<uint32_t>(first_id64);
                    std::vector<NmAirArgBufSlot> inner_slots;
                    uint32_t inner_span = 0u, inner_end = 0u;
                    if (!decode_struct(prefix_struct_md, depth + 1, inner_slots, inner_span, inner_end)) {
                        return false;
                    }
                    if (inner_end > bs) return false;
                    for (uint32_t e = 0u; e < outer; ++e) {
                        const uint32_t elem_off = bo + e * bs;
                        const uint32_t elem_id_base = first_id + e * inner_span;
                        for (const auto &is : inner_slots) {
                            NmAirArgBufSlot s = is;
                            s.argument_index += elem_id_base;
                            s.byte_offset += elem_off;
                            out_slots.push_back(s);
                        }
                    }
                    if (inner_span > 0u && outer > (UINT32_MAX - first_id) / inner_span) return false;
                    out_id_span = std::max(out_id_span, first_id + outer * inner_span);
                } else {
                    return false;
                }
            } else if (prefix_struct_md != 0u) {
                std::vector<NmAirArgBufSlot> inner_slots;
                uint32_t inner_span = 0u, inner_end = 0u;
                if (!decode_struct(prefix_struct_md, depth + 1, inner_slots, inner_span, inner_end)) {
                    return false;
                }
                if (inner_end > bs) return false;
                if (!inner_slots.empty()) {
                    if (arr_len > 1u) return false;
                    for (const auto &is : inner_slots) {
                        NmAirArgBufSlot s = is;
                        s.byte_offset += bo;
                        out_slots.push_back(s);
                    }
                    out_id_span = std::max(out_id_span, inner_span);
                }
            }
        }
        return true;
    }

    bool build_layout(uint32_t struct_md_id,
                      uint32_t encoded_len,
                      uint32_t alignment,
                      int depth,
                      uint32_t &out_layout_idx) {
        if (depth > 16 || struct_md_id == 0u) return false;
        const uint32_t idx = static_cast<uint32_t>(layouts.size());
        layouts.push_back(NmAirArgBufLayout{encoded_len, std::max<uint32_t>(1u, alignment), 0u, 0u});
        std::vector<NmAirArgBufSlot> local_slots;
        uint32_t span = 0u, max_end = 0u;
        if (!decode_struct(struct_md_id, depth, local_slots, span, max_end)) {
            return false;
        }
        if (layouts[idx].encoded_length == 0u) {
            const uint32_t al = layouts[idx].alignment;
            layouts[idx].encoded_length = (max_end + al - 1u) & ~(al - 1u);
        }
        for (const auto &s : local_slots) {
            if (s.byte_offset > layouts[idx].encoded_length ||
                s.byte_size > layouts[idx].encoded_length - s.byte_offset) {
                return false;
            }
        }
        layouts[idx].slot_start = static_cast<uint32_t>(slots.size());
        layouts[idx].slot_count = static_cast<uint32_t>(local_slots.size());
        slots.insert(slots.end(), local_slots.begin(), local_slots.end());
        out_layout_idx = idx;
        return true;
    }
};

NmAirStatus parse_metallib_entry(const uint8_t *metallib_bytes,
                                 size_t metallib_size,
                                 const char *function_name,
                                 nm::air::AirModule &out_mod,
                                 const nm::air::AirEntryPointMeta *&out_entry) {
    out_entry = nullptr;
    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    nm::air::MtlbArchive arc;
    std::string err;
    std::string target_fn = function_name ? function_name : "";

    if (nm::air::parse_mtlb(metallib_bytes, metallib_size, false, arc, err)) {
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (!target_fn.empty()) {
            fe = arc.find_function(target_fn);
        } else if (arc.functions.size() == 1) {
            fe = &arc.functions[0];
            target_fn = fe->name;
        }
        if (!fe) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        bc_ptr = fe->bitcode_ptr;
        bc_size = fe->bitcode_size;
    } else if (!nm::air::unwrap_bitcode(metallib_bytes, metallib_size, bc_ptr, bc_size, err)) {
        return NM_AIR_ERR_INVALID_MTLB;
    }

    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, out_mod, err) ||
        !nm::air::parse_air_metadata(out_mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    if (!target_fn.empty()) {
        for (const auto &ep : out_mod.entries) {
            if (ep.func_name == target_fn) { out_entry = &ep; break; }
        }
    } else if (out_mod.entries.size() == 1) {
        out_entry = &out_mod.entries[0];
    }
    return out_entry ? NM_AIR_OK : NM_AIR_ERR_FUNCTION_NOT_FOUND;
}

bool eval_fc_global_u32(const nm::air::AirModule &mod,
                        const std::unordered_map<uint32_t, NmAirFuncConstValue> &fc_map,
                        uint32_t gvid,
                        uint32_t &out_v) {
    if (gvid == UINT32_MAX) return false;
    if (auto fcit = mod.global_to_fc_index.find(gvid); fcit != mod.global_to_fc_index.end()) {
        auto it = fc_map.find(fcit->second);
        if (it == fc_map.end()) { out_v = 0u; return true; }
        uint32_t raw = 0u;
        const size_t n = std::min<size_t>(
            sizeof(raw), (it->second.size > 0u && it->second.size <= sizeof(it->second.data))
                             ? static_cast<size_t>(it->second.size)
                             : sizeof(it->second.data));
        if (n > 0u) std::memcpy(&raw, it->second.data, n);
        out_v = raw;
        return true;
    }
    return false;
}

} // namespace

extern "C" {

NmAirStatus nm_air_metallib_inspect_reflection(const uint8_t *metallib_bytes,
                                               size_t metallib_size,
                                               const char *function_name,
                                               const NmAirFuncConstValue *func_constants,
                                               uint32_t func_constant_count,
                                               NmAirInspectedReflection *out_refl) {
    if (!metallib_bytes || metallib_size == 0 || !out_refl ||
        (func_constant_count > 0 && !func_constants)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_refl, 0, sizeof(*out_refl));

    nm::air::AirModule mod;
    const nm::air::AirEntryPointMeta *entry = nullptr;
    const NmAirStatus pst = parse_metallib_entry(metallib_bytes, metallib_size, function_name, mod, entry);
    if (pst != NM_AIR_OK) return pst;

    std::unordered_map<uint32_t, NmAirFuncConstValue> fc_map;
    for (uint32_t i = 0; i < func_constant_count; ++i) {
        fc_map[func_constants[i].index] = func_constants[i];
    }

    const nm::air::AirFunction *afn = mod.lookup_function(entry->func_val_id);
    if (!afn) afn = mod.find_function_by_name(entry->func_name);

    ReflArenaBuilder arena{mod, {}, {}};
    std::vector<NmAirReflArgument> args_out;
    args_out.reserve(entry->inputs.size());

    for (const auto &raw_a : entry->inputs) {
        if (raw_a.kind != nm::air::AirArgKind::Buffer &&
            raw_a.kind != nm::air::AirArgKind::ArgumentBuffer &&
            raw_a.kind != nm::air::AirArgKind::Texture &&
            raw_a.kind != nm::air::AirArgKind::Sampler &&
            raw_a.kind != nm::air::AirArgKind::VisibleFunctionTable) {
            continue;
        }

        NmAirReflArgument ra{};
        std::snprintf(ra.name, sizeof(ra.name), "%s", raw_a.arg_name.c_str());
        ra.buffer_type_idx = kReflNoneIdx;
        ra.pointer_type_idx = kReflNoneIdx;
        ra.index = raw_a.location_index;
        uint32_t dyn_idx = 0u;
        if (eval_fc_global_u32(mod, fc_map, raw_a.location_index_global_val_id, dyn_idx)) ra.index = dyn_idx;

        uint32_t arr_len = raw_a.array_length;
        uint32_t dyn_al = 0u;
        if (eval_fc_global_u32(mod, fc_map, raw_a.array_length_global_val_id, dyn_al)) arr_len = dyn_al;
        // Apple Metal reports arrayLength == 1 for non-array arguments/bindings (e.g. 3DMark Wild Life Extreme
        // validates [arg arrayLength] == matched_binding_count).
        ra.array_length = (arr_len > 1u) ? arr_len : 1u;

        bool active = !raw_a.unused;
        uint32_t pred_v = 1u;
        if (active && eval_fc_global_u32(mod, fc_map, raw_a.fc_pred_global_val_id, pred_v) && pred_v == 0u) {
            active = false;
        }
        ra.active = active ? 1u : 0u;

        uint32_t pointee_tid = UINT32_MAX;
        bool is_by_val_constant = false;
        if (afn && raw_a.arg_index < afn->arg_type_ids.size()) {
            const uint32_t atid = afn->arg_type_ids[raw_a.arg_index];
            if (atid < mod.types.size()) {
                if (mod.types[atid].kind == nm::air::TypeKind::Pointer) {
                    if (!mod.types[atid].is_opaque_ptr) {
                        pointee_tid = mod.types[atid].elem_type;
                    }
                } else {
                    pointee_tid = atid;
                    is_by_val_constant = (raw_a.kind == nm::air::AirArgKind::Buffer && raw_a.address_space == 2u);
                }
            }
        }

        if (raw_a.kind == nm::air::AirArgKind::Buffer && raw_a.address_space == 3u) {
            ra.type = kMtlArgThreadgroupMemory;
            ra.access = raw_a.access ? map_air_access_to_mtl(raw_a.access) : kMtlAccessReadWrite;
            uint32_t align = raw_a.type_align;
            uint32_t sz = raw_a.type_size;
            if (pointee_tid < mod.types.size()) {
                if (align == 0u) align = mod.type_align_bytes(pointee_tid);
                if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
            }
            ra.threadgroup_alignment = std::max<uint32_t>(1u, align);
            ra.threadgroup_data_size = sz;
        } else if (raw_a.kind == nm::air::AirArgKind::Buffer ||
                   raw_a.kind == nm::air::AirArgKind::ArgumentBuffer) {
            ra.type = (raw_a.is_by_val_constant || is_by_val_constant)
                          ? 22u /* MTLArgumentTypeConstant (0x16) */
                          : kMtlArgBuffer;
            ra.access = (raw_a.address_space == 2u) ? kMtlAccessReadOnly : map_air_access_to_mtl(raw_a.access);
            uint32_t align = raw_a.type_align;
            uint32_t sz = raw_a.type_size ? raw_a.type_size : raw_a.buffer_size;
            if (pointee_tid < mod.types.size()) {
                if (align == 0u) align = mod.type_align_bytes(pointee_tid);
                if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
            }
            ra.buffer_alignment = std::max<uint32_t>(1u, align);

            uint32_t pt_idx = kReflNoneIdx;
            if (raw_a.struct_type_info_md_id != 0u) {
                pt_idx = arena.build_from_struct_md(raw_a.struct_type_info_md_id, sz, 0);
            } else if (raw_a.array_type_info_md_id != 0u) {
                pt_idx = arena.build_from_array_md(raw_a.array_type_info_md_id, sz, 0);
            } else if (pointee_tid < mod.types.size() &&
                       (mod.types[pointee_tid].kind == nm::air::TypeKind::Struct ||
                        mod.types[pointee_tid].kind == nm::air::TypeKind::Array)) {
                pt_idx = arena.build_from_air_type(pointee_tid, 0);
            }

            if (pt_idx != kReflNoneIdx) {
                ra.buffer_type_idx = pt_idx;
                ra.buffer_data_type = arena.types[pt_idx].data_type;
                if (sz == 0u) sz = arena.types[pt_idx].data_size;
            } else {
                uint32_t dt = parse_mtl_data_type_name(raw_a.type_name);
                if (dt == kMtlDataNone && pointee_tid < mod.types.size()) {
                    dt = infer_mtl_data_type_from_air_type(mod, pointee_tid);
                }
                ra.buffer_data_type = dt;
                NmAirReflTypeNode en = ReflArenaBuilder::make_empty_node(dt);
                en.data_size = sz;
                pt_idx = arena.push_node(en);
            }
            ra.buffer_data_size = sz;

            NmAirReflTypeNode pn = ReflArenaBuilder::make_empty_node(kMtlDataPointer);
            pn.element_type_idx = pt_idx;
            pn.alignment = ra.buffer_alignment;
            pn.data_size = ra.buffer_data_size;
            pn.access = ra.access;
            pn.is_argument_buffer = (raw_a.kind == nm::air::AirArgKind::ArgumentBuffer) ? 1u : 0u;
            pn.is_constant_buffer = (raw_a.address_space == 2u) ? 1u : 0u;
            ra.pointer_type_idx = arena.push_node(pn);
        } else if (raw_a.kind == nm::air::AirArgKind::Texture) {
            ra.type = kMtlArgTexture;
            ra.access = map_air_access_to_mtl(raw_a.access);
            if (!raw_a.type_name.empty()) {
                parse_tex_info_from_name(raw_a.type_name, ra.texture_type, ra.texture_data_type,
                                         ra.is_depth_texture, ra.is_multisampled);
            } else {
                ra.texture_type = map_air_tex_to_mtl_type(raw_a.tex_dim, raw_a.tex_array);
                ra.texture_data_type = kMtlDataFloat;
                ra.is_depth_texture = raw_a.tex_depth ? 1u : 0u;
                ra.is_multisampled = (raw_a.tex_dim == 6u) ? 1u : 0u;
            }
        } else if (raw_a.kind == nm::air::AirArgKind::Sampler) {
            ra.type = kMtlArgSampler;
            ra.access = kMtlAccessReadOnly;
        } else if (raw_a.kind == nm::air::AirArgKind::VisibleFunctionTable) {
            ra.type = kMtlArgVisibleFunctionTable;
            ra.access = kMtlAccessReadOnly;
        }

        args_out.push_back(ra);
    }

    switch (entry->stage) {
        case nm::air::AirStage::Vertex:   out_refl->stage = NM_AIR_STAGE_VERTEX; break;
        case nm::air::AirStage::Fragment: out_refl->stage = NM_AIR_STAGE_FRAGMENT; break;
        case nm::air::AirStage::Compute:  out_refl->stage = NM_AIR_STAGE_COMPUTE; break;
        default:                          out_refl->stage = NM_AIR_STAGE_UNKNOWN; break;
    }

    bool oom = false;
    out_refl->arguments = dup_vec(args_out, &out_refl->argument_count, oom);
    out_refl->types = dup_vec(arena.types, &out_refl->type_count, oom);
    out_refl->members = dup_vec(arena.members, &out_refl->member_count, oom);
    if (oom) {
        nm_air_free_inspected_reflection(out_refl);
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}

void nm_air_free_inspected_reflection(NmAirInspectedReflection *refl) {
    if (!refl) return;
    std::free(refl->arguments);
    std::free(refl->types);
    std::free(refl->members);
    std::memset(refl, 0, sizeof(*refl));
}

NmAirStatus nm_air_metallib_inspect_argument_buffer(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    uint32_t buffer_index,
                                                    const NmAirFuncConstValue *func_constants,
                                                    uint32_t func_constant_count,
                                                    NmAirInspectedArgBuf *out_argbuf) {
    if (!metallib_bytes || metallib_size == 0 || !out_argbuf ||
        (func_constant_count > 0 && !func_constants)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_argbuf, 0, sizeof(*out_argbuf));

    nm::air::AirModule mod;
    const nm::air::AirEntryPointMeta *entry = nullptr;
    const NmAirStatus pst = parse_metallib_entry(metallib_bytes, metallib_size, function_name, mod, entry);
    if (pst != NM_AIR_OK) return pst;

    std::unordered_map<uint32_t, NmAirFuncConstValue> fc_map;
    for (uint32_t i = 0; i < func_constant_count; ++i) {
        fc_map[func_constants[i].index] = func_constants[i];
    }

    const nm::air::AirFunction *afn = mod.lookup_function(entry->func_val_id);
    if (!afn) afn = mod.find_function_by_name(entry->func_name);

    const nm::air::AirArgMeta *found = nullptr;
    for (const auto &raw_a : entry->inputs) {
        if (raw_a.kind != nm::air::AirArgKind::ArgumentBuffer &&
            raw_a.kind != nm::air::AirArgKind::Buffer) {
            continue;
        }
        uint32_t loc = raw_a.location_index;
        (void)eval_fc_global_u32(mod, fc_map, raw_a.location_index_global_val_id, loc);
        if (loc != buffer_index) continue;

        bool active = !raw_a.unused;
        uint32_t pred_v = 1u;
        if (active && eval_fc_global_u32(mod, fc_map, raw_a.fc_pred_global_val_id, pred_v) && pred_v == 0u) {
            active = false;
        }
        if (!active) continue;
        if (found != nullptr) {
            return NM_AIR_ERR_INVALID_ARGUMENT;
        }
        found = &raw_a;
    }
    if (!found || found->kind != nm::air::AirArgKind::ArgumentBuffer ||
        found->struct_type_info_md_id == 0u) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    uint32_t pointee_tid = UINT32_MAX;
    if (afn && found->arg_index < afn->arg_type_ids.size()) {
        const uint32_t atid = afn->arg_type_ids[found->arg_index];
        if (atid < mod.types.size() && mod.types[atid].kind == nm::air::TypeKind::Pointer) {
            pointee_tid = mod.types[atid].elem_type;
        }
    }
    uint32_t align = found->type_align;
    uint32_t sz = found->type_size ? found->type_size : found->buffer_size;
    if (pointee_tid < mod.types.size()) {
        if (align == 0u) align = mod.type_align_bytes(pointee_tid);
        if (sz == 0u) sz = mod.type_size_bytes(pointee_tid);
    }
    align = std::max<uint32_t>(1u, align);

    ArgBufLayoutBuilder builder{mod, fc_map, {}, {}, {}};
    uint32_t root_idx = kReflNoneIdx;
    if (!builder.build_layout(found->struct_type_info_md_id, sz, align, 0, root_idx) ||
        root_idx != 0u || builder.layouts.empty()) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    bool oom = false;
    out_argbuf->layouts = dup_vec(builder.layouts, &out_argbuf->layout_count, oom);
    out_argbuf->slots = dup_vec(builder.slots, &out_argbuf->slot_count, oom);
    if (oom) {
        nm_air_free_inspected_argument_buffer(out_argbuf);
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}

void nm_air_free_inspected_argument_buffer(NmAirInspectedArgBuf *argbuf) {
    if (!argbuf) return;
    std::free(argbuf->layouts);
    std::free(argbuf->slots);
    std::memset(argbuf, 0, sizeof(*argbuf));
}

NmAirStatus nm_air_compile(NmAirCompiler *compiler,
                           const NmAirCompileRequest *req,
                           NmAirCompiledShader *out_shader) {
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));

    if ((req->func_constant_count > 0 && !req->func_constants) ||
        (req->linked_function_count > 0 && !req->linked_functions) ||
        (req->visible_function_table_count > 0 && !req->visible_function_tables) ||
        (req->stitched_function_count > 0 && !req->stitched_functions)) {
        out_shader->error_detail_utf8 = dup_string("non-zero count with NULL array pointer in NmAirCompileRequest");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    // Contract 7: missing linked functions MUST fail explicitly.
    if (req->missing_linked_function_count > 0) {
        std::string msg = "missing linked function(s): ";
        for (uint32_t i = 0; i < req->missing_linked_function_count; ++i) {
            if (i) msg += ", ";
            msg += (req->missing_linked_functions && req->missing_linked_functions[i])
                       ? req->missing_linked_functions[i]
                       : "<unnamed>";
        }
        out_shader->error_detail_utf8 = dup_string(msg);
        return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
    }

    auto strip_vis_suffix = [](std::string s) -> std::string {
        static constexpr char kVisSuffix[] = ".MTL_VISIBLE_FN_REF";
        static constexpr size_t kVisLen = sizeof(kVisSuffix) - 1u;
        if (s.size() > kVisLen && s.compare(s.size() - kVisLen, kVisLen, kVisSuffix) == 0) {
            s.resize(s.size() - kVisLen);
        }
        return s;
    };

    nm::air::LoweringOptions lopts;
    lopts.allow_fp16 = (req->flags & NM_AIR_FLAG_ALLOW_FP16) != 0;
    lopts.bindless = (req->flags & NM_AIR_FLAG_BINDLESS) != 0;
    lopts.fs_desc_set_1 = (req->flags & NM_AIR_FLAG_FS_DESC_SET_1) != 0;
    lopts.single_sample = (req->flags & NM_AIR_FLAG_SINGLE_SAMPLE) != 0;
    lopts.tier2_argbuf = (req->flags & NM_AIR_FLAG_TIER2_ARGBUF) != 0;
    lopts.binning_pass = (req->flags & NM_AIR_FLAG_BINNING_PASS) != 0;
    lopts.capture_disasm = (req->flags & NM_AIR_FLAG_CAPTURE_DISASM) != 0;
    lopts.capture_nir = (req->flags & NM_AIR_FLAG_CAPTURE_NIR) != 0;
    lopts.raster_sample_count = lopts.single_sample
        ? 1u
        : ((req->flags & NM_AIR_FLAG_RASTER_SAMPLES_4)
               ? 4u
               : ((req->flags & NM_AIR_FLAG_RASTER_SAMPLES_2) ? 2u : 1u));
    for (int i = 0; i < 3; ++i) lopts.local_size_override[i] = req->local_size_override[i];
    lopts.global_addr_buffer_mask = req->global_addr_buffer_mask;
    if (req->ubo_spec_count > NM_AIR_MAX_UBO_DIV_SPECS) {
        out_shader->error_detail_utf8 = dup_string("ubo_spec_count exceeds NM_AIR_MAX_UBO_DIV_SPECS");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0; i < req->ubo_spec_count; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            if (req->ubo_spec_slots[j] == req->ubo_spec_slots[i] &&
                req->ubo_spec_offsets[j] == req->ubo_spec_offsets[i]) {
                out_shader->error_detail_utf8 = dup_string("duplicate (slot, offset) in ubo_spec_*");
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
        }
        nm::air::LoweringOptions::UboScalarSpec sp{};
        sp.slot = req->ubo_spec_slots[i];
        sp.byte_offset = req->ubo_spec_offsets[i];
        sp.value = req->ubo_spec_values[i];
        lopts.ubo_specs.push_back(sp);
    }
    if (req->func_constants && req->func_constant_count > 0) {
        for (uint32_t i = 0; i < req->func_constant_count; ++i) {
            nm::air::FuncConstBinding fb;
            fb.index = req->func_constants[i].index;
            fb.type = req->func_constants[i].type;
            fb.size = req->func_constants[i].size;
            std::memcpy(fb.data, req->func_constants[i].data, sizeof(fb.data));
            lopts.func_constants[fb.index] = fb;
        }
    }

    // Parse optional MTLFunctionStitchingGraph, MTLLinkedFunctions, and MTLVisibleFunctionTable bindings!
    const bool verify_linked_sha = (req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0;
    // Multi-function MTLBs handed in as linked functions; their other functions are searched for
    // [[visible]] references the linked function itself makes (see resolve_sibling_mtlb_functions).
    struct PendingLinkedMtlb {
        nm::air::MtlbArchive arc;
        std::shared_ptr<nm::air::AirModule> mod;
        std::unordered_map<uint32_t, nm::air::FuncConstBinding> fcs;
    };
    std::vector<PendingLinkedMtlb> pending_linked_mtlbs;
    auto parse_linked_target = [&](const NmAirLinkedFunction &lf,
                                   bool allow_stitch_ref,
                                   bool allow_empty_slot,
                                   nm::air::LinkedFunctionTarget &out_t,
                                   NmAirStatus &fail_st,
                                   std::string &fail_msg) -> bool {
        if (lf.func_constant_count > 0 && !lf.func_constants) {
            fail_st = NM_AIR_ERR_INVALID_ARGUMENT;
            fail_msg = "linked function has non-zero func_constant_count with NULL func_constants";
            return false;
        }
        const std::string sym = lf.symbol_name ? lf.symbol_name : "";
        std::string entry_n = strip_vis_suffix((lf.entry_name && lf.entry_name[0]) ? std::string(lf.entry_name) : sym);

        out_t.func_constants.clear();
        out_t.is_empty_slot = false;
        out_t.stitched_symbol.clear();
        if (allow_empty_slot && sym.empty() && entry_n.empty() &&
            !lf.metallib_bytes && !lf.bitcode_bytes && lf.func_constant_count == 0) {
            out_t.module.reset();
            out_t.is_empty_slot = true;
            return true;
        }
        if (lf.func_constants && lf.func_constant_count > 0) {
            for (uint32_t fi = 0; fi < lf.func_constant_count; ++fi) {
                nm::air::FuncConstBinding fb;
                fb.index = lf.func_constants[fi].index;
                fb.type = lf.func_constants[fi].type;
                fb.size = lf.func_constants[fi].size;
                std::memcpy(fb.data, lf.func_constants[fi].data, sizeof(fb.data));
                out_t.func_constants[fb.index] = fb;
            }
        }

        const uint8_t *lbc_ptr = nullptr;
        size_t lbc_size = 0;
        nm::air::MtlbArchive larc;
        std::string lerr;
        if (lf.metallib_bytes && lf.metallib_size > 0) {
            if (!nm::air::parse_mtlb(lf.metallib_bytes, lf.metallib_size, false, larc, lerr)) {
                fail_st = NM_AIR_ERR_INVALID_MTLB;
                fail_msg = "invalid linked function MTLB for '" + entry_n + "': " +
                           (lerr.empty() ? "invalid MTLB container" : lerr);
                return false;
            }
            const nm::air::MtlbFunctionEntry *lfe = nullptr;
            if (!entry_n.empty()) lfe = larc.find_function(entry_n);
            if (!lfe && !entry_n.empty()) {
                const std::string want_m = nm::air::extract_itanium_base_name(entry_n);
                const std::string &want = want_m.empty() ? entry_n : want_m;
                for (const auto &cand : larc.functions) {
                    const std::string cname = strip_vis_suffix(cand.name);
                    if (cname == want || nm::air::extract_itanium_base_name(cname) == want) {
                        lfe = &cand;
                        entry_n = cand.name;
                        break;
                    }
                }
            }
            if (!lfe && entry_n.empty() && larc.functions.size() == 1) {
                lfe = &larc.functions[0];
                entry_n = lfe->name;
            }
            if (!lfe || !lfe->has_bitcode || !lfe->bitcode_ptr || lfe->bitcode_size == 0) {
                fail_st = NM_AIR_ERR_MISSING_LINKED_FUNCTION;
                fail_msg = "linked function not found in metallib: " + entry_n;
                return false;
            }
            if (verify_linked_sha && lfe->wrapper_ptr && lfe->wrapper_size > 0) {
                uint8_t digest[32];
                nm::air::sha256_bytes(lfe->wrapper_ptr, lfe->wrapper_size, digest);
                if (std::memcmp(digest, lfe->sha256, 32) != 0) {
                    fail_st = NM_AIR_ERR_INVALID_MTLB;
                    fail_msg = "linked function MTLB SHA-256 mismatch for " + lfe->name;
                    return false;
                }
            }
            lbc_ptr = lfe->bitcode_ptr;
            lbc_size = lfe->bitcode_size;
        } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
            lbc_ptr = lf.bitcode_bytes;
            lbc_size = lf.bitcode_size;
        } else {
            if (allow_stitch_ref && !entry_n.empty() && lopts.stitched_functions.count(entry_n)) {
                out_t.module.reset();
                out_t.entry_name = entry_n;
                out_t.stitched_symbol = entry_n;
                return true;
            }
            fail_st = NM_AIR_ERR_INVALID_ARGUMENT;
            fail_msg = "linked function '" + entry_n + "' missing metallib_bytes/bitcode_bytes";
            return false;
        }
        auto lmod = std::make_shared<nm::air::AirModule>();
        if (!nm::air::parse_air_bitcode(lbc_ptr, lbc_size, *lmod, lerr) ||
            !nm::air::parse_air_metadata(*lmod, lerr)) {
            fail_st = NM_AIR_ERR_INVALID_BITCODE;
            fail_msg = "failed parsing linked function AIR bitcode for '" + entry_n + "': " + lerr;
            return false;
        }
        const nm::air::AirFunction *lfn = entry_n.empty() ? nullptr : lmod->find_function_by_name(entry_n);
        if ((!lfn || lfn->is_declaration) && !entry_n.empty()) {
            const std::string want_m = nm::air::extract_itanium_base_name(entry_n);
            const std::string &want = want_m.empty() ? entry_n : want_m;
            for (const auto &f : lmod->functions) {
                if (f.is_declaration || f.section == "air.static_init") continue;
                const std::string fname = strip_vis_suffix(f.name);
                if (fname == want || nm::air::extract_itanium_base_name(fname) == want) {
                    lfn = &f;
                    entry_n = f.name;
                    break;
                }
            }
        }
        if (!lfn || lfn->is_declaration) {
            // Fallback to single defined non-ctor function in module if entry_name was omitted
            if (entry_n.empty()) {
                for (const auto &f : lmod->functions) {
                    if (!f.is_declaration && f.section != "air.static_init") {
                        lfn = &f;
                        entry_n = f.name;
                        break;
                    }
                }
            }
        }
        if (!lfn || lfn->is_declaration) {
            fail_st = NM_AIR_ERR_MISSING_LINKED_FUNCTION;
            fail_msg = "linked function definition missing in AIR module: " + entry_n;
            return false;
        }
        out_t.module = std::move(lmod);
        out_t.entry_name = entry_n;
        out_t.stitched_symbol.clear();
        if (larc.functions.size() > 1u && out_t.module) {
            pending_linked_mtlbs.push_back(PendingLinkedMtlb{std::move(larc), out_t.module, out_t.func_constants});
        }
        return true;
    };

    // Parse stitched functions FIRST so linked_functions / VFT entries can reference them by symbol_name!
    if (req->stitched_functions && req->stitched_function_count > 0) {
        for (uint32_t si = 0; si < req->stitched_function_count; ++si) {
            const NmAirStitchGraph &sg = req->stitched_functions[si];
            if (!sg.symbol_name || !sg.symbol_name[0] || sg.node_count == 0 || !sg.nodes ||
                sg.output_node_index >= sg.node_count ||
                (sg.function_count > 0 && !sg.functions)) {
                out_shader->error_detail_utf8 = dup_string("invalid NmAirStitchGraph descriptor");
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            nm::air::StitchGraphDef gd;
            gd.symbol_name = strip_vis_suffix(sg.symbol_name);
            gd.output_node_index = sg.output_node_index;
            gd.nodes.reserve(sg.node_count);
            for (uint32_t ni = 0; ni < sg.node_count; ++ni) {
                const NmAirStitchNode &sn = sg.nodes[ni];
                if (!sn.callee_name || !sn.callee_name[0] || (sn.arg_count > 0 && !sn.args)) {
                    out_shader->error_detail_utf8 =
                        dup_string("invalid NmAirStitchNode in stitched function: " + gd.symbol_name);
                    return NM_AIR_ERR_INVALID_ARGUMENT;
                }
                nm::air::StitchNodeDef nd;
                nd.callee_name = strip_vis_suffix(sn.callee_name);
                nd.args.reserve(sn.arg_count);
                for (uint32_t ai = 0; ai < sn.arg_count; ++ai) {
                    const NmAirStitchArg &sa = sn.args[ai];
                    if (sa.is_input == 0 && sa.index >= sg.node_count) {
                        out_shader->error_detail_utf8 =
                            dup_string("out-of-range stitch node reference in: " + gd.symbol_name);
                        return NM_AIR_ERR_INVALID_ARGUMENT;
                    }
                    nd.args.push_back(nm::air::StitchArgDef{sa.is_input != 0, sa.index});
                }
                gd.nodes.push_back(std::move(nd));
            }
            for (uint32_t fi = 0; fi < sg.function_count; ++fi) {
                const NmAirLinkedFunction &lf = sg.functions[fi];
                nm::air::LinkedFunctionTarget target;
                NmAirStatus fst = NM_AIR_OK;
                std::string fmsg;
                if (!parse_linked_target(lf, false, false, target, fst, fmsg)) {
                    out_shader->error_detail_utf8 = dup_string(fmsg);
                    return fst;
                }
                const std::string sym = strip_vis_suffix(
                    (lf.symbol_name && lf.symbol_name[0]) ? std::string(lf.symbol_name) : target.entry_name);
                gd.functions[sym] = std::move(target);
            }
            lopts.stitched_functions[gd.symbol_name] = std::move(gd);
        }
    }

    if (req->linked_functions && req->linked_function_count > 0) {
        for (uint32_t i = 0; i < req->linked_function_count; ++i) {
            const NmAirLinkedFunction &lf = req->linked_functions[i];
            nm::air::LinkedFunctionTarget target;
            NmAirStatus fst = NM_AIR_OK;
            std::string fmsg;
            if (!parse_linked_target(lf, true, false, target, fst, fmsg)) {
                out_shader->error_detail_utf8 = dup_string(fmsg);
                return fst;
            }
            const std::string sym = (lf.symbol_name && lf.symbol_name[0]) ? lf.symbol_name : target.entry_name;
            lopts.linked_functions[sym] = target;
            const std::string base = strip_vis_suffix(sym);
            lopts.linked_functions[base] = target;
            lopts.linked_functions[base + ".MTL_VISIBLE_FN_REF"] = target;
            // Also index by the unspecialized entry_name (a specialized MTLFunction's name differs from
            // the function it calls into) and by Itanium base names. try_emplace keeps these aliases from
            // replacing an explicit symbol_name binding, and an explicit binding processed later still
            // overwrites an alias, so the result does not depend on the order of req->linked_functions.
            auto register_fallback = [&](const std::string &alias) {
                if (alias.empty()) return;
                lopts.linked_functions.try_emplace(alias, target);
                lopts.linked_functions.try_emplace(alias + ".MTL_VISIBLE_FN_REF", target);
            };
            const std::string entry_base = strip_vis_suffix(target.entry_name);
            if (entry_base != base) register_fallback(entry_base);
            register_fallback(nm::air::extract_itanium_base_name(base));
            register_fallback(nm::air::extract_itanium_base_name(entry_base));
        }
    }
    if (req->visible_function_tables && req->visible_function_table_count > 0) {
        for (uint32_t ti = 0; ti < req->visible_function_table_count; ++ti) {
            const NmAirVisibleFunctionTable &vft = req->visible_function_tables[ti];
            auto &vec = lopts.visible_function_tables[vft.location_index];
            vec.clear();
            if (vft.entry_count > 0 && !vft.entries) {
                out_shader->error_detail_utf8 = dup_string("visible_function_table has non-zero entry_count with NULL entries");
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            if (vft.entries && vft.entry_count > 0) {
                vec.reserve(vft.entry_count);
                for (uint32_t ei = 0; ei < vft.entry_count; ++ei) {
                    nm::air::LinkedFunctionTarget target;
                    NmAirStatus fst = NM_AIR_OK;
                    std::string fmsg;
                    if (!parse_linked_target(vft.entries[ei], true, true, target, fst, fmsg)) {
                        out_shader->error_detail_utf8 = dup_string(fmsg);
                        return fst;
                    }
                    vec.push_back(std::move(target));
                }
            }
        }
    }

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    std::string target_fn = req->function_name ? req->function_name : "";
    nm::air::MtlbArchive arc;
    std::string err;
    nm::air::AirModule mod;
    nm::air::AirEntryPointMeta synthetic_entry;
    const nm::air::AirEntryPointMeta *entry = nullptr;

    if (req->metallib_bytes && req->metallib_size > 0) {
        // Parse index without hashing all unrelated modules, then verify target function's exact SHA-256!
        const bool verify = (req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0;
        if (!nm::air::parse_mtlb(req->metallib_bytes, req->metallib_size, false, arc, err)) {
            out_shader->error_detail_utf8 = dup_string(err.empty() ? "invalid MTLB container" : err);
            return NM_AIR_ERR_INVALID_MTLB;
        }
        lopts.mtlb_function_count = static_cast<uint32_t>(arc.functions.size());
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (!target_fn.empty()) {
            fe = arc.find_function(target_fn);
        } else if (arc.functions.size() == 1) {
            fe = &arc.functions[0];
            target_fn = fe->name;
        }
        if (!fe) {
            out_shader->error_detail_utf8 = dup_string("function not found in metallib: " + target_fn);
            return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        }
        if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            out_shader->error_detail_utf8 = dup_string("metallib function has no AIR bitcode payload: " + fe->name);
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        if (verify && fe->wrapper_ptr && fe->wrapper_size > 0) {
            uint8_t digest[32];
            nm::air::sha256_bytes(fe->wrapper_ptr, fe->wrapper_size, digest);
            if (std::memcmp(digest, fe->sha256, 32) != 0) {
                out_shader->error_detail_utf8 =
                    dup_string("MTLB module SHA-256 verification failed for " + fe->name);
                return NM_AIR_ERR_INVALID_MTLB;
            }
        }
        bc_ptr = fe->bitcode_ptr;
        bc_size = fe->bitcode_size;
    } else if (req->bitcode_bytes && req->bitcode_size > 0) {
        bc_ptr = req->bitcode_bytes;
        bc_size = req->bitcode_size;
    } else if (!lopts.stitched_functions.empty()) {
        // Standalone stitched entry function compilation!
        std::string root_sym = strip_vis_suffix(target_fn);
        if (root_sym.empty() && req->stitched_function_count == 1u) {
            root_sym = strip_vis_suffix(req->stitched_functions[0].symbol_name);
        }
        auto sit = lopts.stitched_functions.find(root_sym);
        if (sit == lopts.stitched_functions.end()) {
            out_shader->error_detail_utf8 = dup_string("stitched entry function not found: " + target_fn);
            return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        }
        // Infer stage from output node callee (recursing if output node calls another stitched graph).
        nm::air::AirStage inferred_stage = nm::air::AirStage::Fragment;
        const nm::air::StitchGraphDef *cur_g = &sit->second;
        for (int depth = 0; depth < 16 && cur_g; ++depth) {
            const std::string &cname = cur_g->nodes[cur_g->output_node_index].callee_name;
            const nm::air::LinkedFunctionTarget *lt = nullptr;
            if (auto it = cur_g->functions.find(cname); it != cur_g->functions.end()) lt = &it->second;
            else if (auto it2 = lopts.linked_functions.find(cname); it2 != lopts.linked_functions.end()) lt = &it2->second;
            if (lt && lt->module) {
                const nm::air::AirFunction *cfn = lt->module->find_function_by_name(lt->entry_name);
                bool matched_ep = false;
                for (const auto &ep : lt->module->entries) {
                    if (ep.func_name == lt->entry_name &&
                        (ep.stage == nm::air::AirStage::Vertex ||
                         ep.stage == nm::air::AirStage::Fragment ||
                         ep.stage == nm::air::AirStage::Compute)) {
                        inferred_stage = ep.stage;
                        matched_ep = true;
                        break;
                    }
                }
                if (!matched_ep && cfn && cfn->func_type_id < lt->module->types.size()) {
                    const uint32_t ret_tid = lt->module->types[cfn->func_type_id].elem_type;
                    if (ret_tid < lt->module->types.size() &&
                        lt->module->types[ret_tid].kind == nm::air::TypeKind::Void) {
                        inferred_stage = nm::air::AirStage::Compute;
                    } else {
                        inferred_stage = nm::air::AirStage::Fragment;
                    }
                }
                break;
            }
            if (lt && !lt->stitched_symbol.empty()) {
                auto git = lopts.stitched_functions.find(lt->stitched_symbol);
                cur_g = (git != lopts.stitched_functions.end()) ? &git->second : nullptr;
                continue;
            }
            if (auto git = lopts.stitched_functions.find(cname); git != lopts.stitched_functions.end()) {
                cur_g = &git->second;
                continue;
            }
            break;
        }
        lopts.standalone_stitch_symbol = root_sym;
        synthetic_entry.stage = inferred_stage;
        synthetic_entry.func_name = sit->second.symbol_name;
        entry = &synthetic_entry;
    } else {
        out_shader->error_detail_utf8 = dup_string("neither metallib_bytes, bitcode_bytes, nor stitched_functions provided");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    if (!entry) {
        if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err)) {
            out_shader->error_detail_utf8 = dup_string(err);
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        if (!nm::air::parse_air_metadata(mod, err)) {
            out_shader->error_detail_utf8 = dup_string(err);
            return NM_AIR_ERR_INVALID_BITCODE;
        }

        for (const auto &ep : mod.entries) {
            if (target_fn.empty() || ep.func_name == target_fn) {
                entry = &ep;
                break;
            }
        }
        if (!entry && target_fn.empty() && mod.entries.size() == 1) {
            entry = &mod.entries[0];
        }
        if (!entry) {
            out_shader->error_detail_utf8 = dup_string("AIR entry metadata (!air.vertex/fragment/kernel) not found for: " + target_fn);
            return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        }
        if (entry->stage != nm::air::AirStage::Vertex &&
            entry->stage != nm::air::AirStage::Fragment &&
            entry->stage != nm::air::AirStage::Compute) {
            out_shader->error_detail_utf8 = dup_string("unsupported AIR shader stage for direct pipeline compilation: " + entry->func_name);
            return NM_AIR_ERR_UNSUPPORTED_STAGE;
        }
    }

    // Resolve unresolved non-intrinsic external / *.MTL_VISIBLE_FN_REF declarations against the other
    // functions of the caller's own MTLB (and of any multi-function MTLB passed as a linked function),
    // transitively, without ever overriding explicit req->linked_functions or req->stitched_functions.
    auto resolve_sibling_mtlb_functions = [&](const nm::air::MtlbArchive &src_arc,
                                              const nm::air::AirModule &root_mod,
                                              const std::unordered_map<uint32_t, nm::air::FuncConstBinding> &inherit_fcs,
                                              bool verify_sha,
                                              NmAirStatus &fail_st,
                                              std::string &fail_msg) -> bool {
        if (src_arc.functions.size() <= 1u) return true;
        constexpr size_t kMaxSiblingResolutions = 64u;
        std::vector<const nm::air::AirModule *> worklist;
        worklist.push_back(&root_mod);
        std::unordered_set<std::string> visited_syms;
        size_t resolved_count = 0u;

        for (size_t wi = 0u; wi < worklist.size(); ++wi) {
            const nm::air::AirModule *cur = worklist[wi];
            for (const auto &fn : cur->functions) {
                if (!fn.is_declaration || fn.name.empty()) continue;
                if (fn.name.rfind("air.", 0) == 0 || fn.name.rfind("llvm.", 0) == 0) continue;

                const std::string &lookup = fn.name;
                const std::string stripped = strip_vis_suffix(lookup);
                const std::string mangled_base = nm::air::extract_itanium_base_name(stripped);
                if (lopts.linked_functions.count(lookup) ||
                    lopts.linked_functions.count(stripped) ||
                    lopts.stitched_functions.count(stripped) ||
                    (!mangled_base.empty() &&
                     (lopts.linked_functions.count(mangled_base) ||
                      lopts.stitched_functions.count(mangled_base)))) {
                    continue;
                }
                if (!visited_syms.insert(stripped).second) continue;

                const nm::air::MtlbFunctionEntry *sfe = src_arc.find_function(lookup);
                if (!sfe && stripped != lookup) sfe = src_arc.find_function(stripped);
                if (!sfe && !mangled_base.empty()) sfe = src_arc.find_function(mangled_base);
                if (!sfe) {
                    const std::string &want = mangled_base.empty() ? stripped : mangled_base;
                    for (const auto &cand : src_arc.functions) {
                        const std::string cname = strip_vis_suffix(cand.name);
                        if (cname == want || nm::air::extract_itanium_base_name(cname) == want) {
                            sfe = &cand;
                            break;
                        }
                    }
                }
                if (!sfe || !sfe->has_bitcode || !sfe->bitcode_ptr || sfe->bitcode_size == 0) continue;

                if (resolved_count >= kMaxSiblingResolutions) break;
                if (verify_sha && sfe->wrapper_ptr && sfe->wrapper_size > 0) {
                    uint8_t digest[32];
                    nm::air::sha256_bytes(sfe->wrapper_ptr, sfe->wrapper_size, digest);
                    if (std::memcmp(digest, sfe->sha256, 32) != 0) {
                        fail_st = NM_AIR_ERR_INVALID_MTLB;
                        fail_msg = "sibling MTLB SHA-256 mismatch for " + sfe->name;
                        return false;
                    }
                }

                auto smod = std::make_shared<nm::air::AirModule>();
                std::string serr;
                if (!nm::air::parse_air_bitcode(sfe->bitcode_ptr, sfe->bitcode_size, *smod, serr) ||
                    !nm::air::parse_air_metadata(*smod, serr)) {
                    fail_st = NM_AIR_ERR_INVALID_BITCODE;
                    fail_msg = "failed parsing sibling AIR bitcode for '" + sfe->name + "': " + serr;
                    return false;
                }

                const nm::air::AirFunction *sfn = smod->find_function_by_name(sfe->name);
                if (!sfn || sfn->is_declaration) sfn = smod->find_function_by_name(stripped);
                if ((!sfn || sfn->is_declaration) && stripped != lookup) sfn = smod->find_function_by_name(lookup);
                if (!sfn || sfn->is_declaration) {
                    for (const auto &cand : smod->functions) {
                        if (!cand.is_declaration && cand.section != "air.static_init") {
                            sfn = &cand;
                            break;
                        }
                    }
                }
                if (!sfn || sfn->is_declaration) continue;

                nm::air::LinkedFunctionTarget target;
                target.module = smod;
                target.entry_name = sfn->name;
                target.func_constants = inherit_fcs;
                lopts.linked_functions[lookup] = target;
                lopts.linked_functions[stripped] = target;
                lopts.linked_functions[stripped + ".MTL_VISIBLE_FN_REF"] = target;
                if (!mangled_base.empty()) {
                    lopts.linked_functions.try_emplace(mangled_base, target);
                    lopts.linked_functions.try_emplace(mangled_base + ".MTL_VISIBLE_FN_REF", target);
                }
                const std::string sfn_base = nm::air::extract_itanium_base_name(strip_vis_suffix(sfn->name));
                if (!sfn_base.empty()) {
                    lopts.linked_functions.try_emplace(sfn_base, target);
                    lopts.linked_functions.try_emplace(sfn_base + ".MTL_VISIBLE_FN_REF", target);
                }
                worklist.push_back(smod.get());
                ++resolved_count;
            }
        }
        return true;
    };

    if (req->metallib_bytes && req->metallib_size > 0 && !mod.functions.empty()) {
        NmAirStatus sst = NM_AIR_OK;
        std::string smsg;
        if (!resolve_sibling_mtlb_functions(arc, mod, lopts.func_constants, verify_linked_sha, sst, smsg)) {
            out_shader->error_detail_utf8 = dup_string(smsg);
            return sst;
        }
    }
    for (const auto &pm : pending_linked_mtlbs) {
        if (!pm.mod) continue;
        NmAirStatus sst = NM_AIR_OK;
        std::string smsg;
        if (!resolve_sibling_mtlb_functions(pm.arc, *pm.mod, pm.fcs, verify_linked_sha, sst, smsg)) {
            out_shader->error_detail_utf8 = dup_string(smsg);
            return sst;
        }
    }

#ifdef NM_AIR_HAS_MESA
    const bool use_gfx_preamble =
        compiler->ir3_gfx != nullptr &&
        (entry->stage == nm::air::AirStage::Vertex || entry->stage == nm::air::AirStage::Fragment);
    bool use_cs_nosalu = false;
    if (entry->stage == nm::air::AirStage::Compute && compiler->ir3_nosalu != nullptr) {
        const bool has_fixed_ls =
            (lopts.local_size_override[0] || lopts.local_size_override[1] || lopts.local_size_override[2]) ||
            (entry->reqd_workgroup_size[0] || entry->reqd_workgroup_size[1] || entry->reqd_workgroup_size[2]);
        if (has_fixed_ls) {
            const uint32_t ls0 = lopts.local_size_override[0] ? lopts.local_size_override[0]
                                 : (entry->reqd_workgroup_size[0] ? entry->reqd_workgroup_size[0] : 1u);
            const uint32_t ls1 = lopts.local_size_override[1] ? lopts.local_size_override[1]
                                 : (entry->reqd_workgroup_size[1] ? entry->reqd_workgroup_size[1] : 1u);
            const uint32_t ls2 = lopts.local_size_override[2] ? lopts.local_size_override[2]
                                 : (entry->reqd_workgroup_size[2] ? entry->reqd_workgroup_size[2] : 1u);
            use_cs_nosalu = (ls0 * ls1 * ls2 == 1u);
        }
    }
    void *ir3_handle = use_gfx_preamble
        ? compiler->ir3_gfx
        : (use_cs_nosalu ? compiler->ir3_nosalu : compiler->ir3);
    void *ir3_safe_handle = use_gfx_preamble
        ? compiler->ir3_gfx_safe
        : (use_cs_nosalu ? compiler->ir3_nosalu_safe : compiler->ir3_safe);
#else
    void *ir3_handle = nullptr;
    void *ir3_safe_handle = nullptr;
#endif
    nm::air::LoweringResult res = nm::air::compile_air_entry_to_ir3(
        ir3_handle, compiler->chip_id, mod, *entry, lopts, ir3_safe_handle);

    if (res.status != NM_AIR_OK) {
        out_shader->error_detail_utf8 = dup_string(res.error_detail);
        return res.status;
    }

    out_shader->ir3_bytes = static_cast<uint8_t *>(std::malloc(res.ir3_bytes.size()));
    if (!out_shader->ir3_bytes) {
        out_shader->error_detail_utf8 = dup_string("out of memory allocating IR3 binary buffer");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(out_shader->ir3_bytes, res.ir3_bytes.data(), res.ir3_bytes.size());
    out_shader->ir3_byte_count = res.ir3_bytes.size();

    out_shader->disasm_utf8 = dup_string(res.disasm_text, &out_shader->disasm_bytes);
    out_shader->nir_utf8 = dup_string(res.nir_text, &out_shader->nir_bytes);

    bool oom = false;
    out_shader->reflection = res.reflection;
    out_shader->reflection.bindings = dup_vec(res.meta.bindings, &out_shader->reflection.binding_count, oom);
    out_shader->reflection.inputs = dup_vec(res.meta.inputs, &out_shader->reflection.input_count, oom);
    out_shader->reflection.outputs = dup_vec(res.meta.outputs, &out_shader->reflection.output_count, oom);
    out_shader->reflection.func_constants = dup_vec(res.meta.func_constants, &out_shader->reflection.func_constant_count, oom);
    out_shader->reflection.ubo_ranges = dup_vec(res.ubo_ranges, &out_shader->reflection.ubo_range_count, oom);
    out_shader->reflection.inline_samplers = dup_vec(res.meta.inline_samplers, &out_shader->reflection.inline_sampler_count, oom);
    out_shader->reflection.imm_words = dup_vec(res.imm_words, &out_shader->reflection.imm_word_count, oom);
    if (oom || (!res.disasm_text.empty() && !out_shader->disasm_utf8) ||
        (!res.nir_text.empty() && !out_shader->nir_utf8)) {
        nm_air_shader_free(out_shader);
        out_shader->error_detail_utf8 = dup_string("out of memory duplicating shader reflection tables");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }

    if (std::getenv("NM_AIR_HARVEST_FC_LOG") && req->metallib_bytes && req->metallib_size > 0 &&
        !lopts.binning_pass && req->global_addr_buffer_mask == 0u && req->ubo_spec_count == 0u) {
        std::unique_ptr<NmAirMtlbIndex> owned;
        const NmAirMtlbIndex *index =
            nm::air::resolve_mtlb_index(req->metallib_index, req->metallib_bytes, req->metallib_size, owned);
        if (index) {
            const bool named = req->function_name && req->function_name[0] != '\0';
            maybe_log_fc_harvest(req, index->arc,
                                 named ? req->function_name
                                       : (index->arc.functions.size() == 1 ? index->arc.functions[0].name : ""));
        }
    }
    return NM_AIR_OK;
}

NmAirStatus nm_air_shader_clone(const NmAirCompiledShader *src,
                                NmAirCompiledShader *dst) {
    if (!src || !dst) return NM_AIR_ERR_INVALID_ARGUMENT;
    if (src == dst) return NM_AIR_OK;
    std::memset(dst, 0, sizeof(*dst));

    auto dup_raw_array = [](const void *ptr, size_t elem_size, size_t count, bool &oom) -> void * {
        if (!ptr || count == 0) return nullptr;
        void *p = std::malloc(elem_size * count);
        if (!p) {
            oom = true;
            return nullptr;
        }
        std::memcpy(p, ptr, elem_size * count);
        return p;
    };
    auto dup_cstr = [](const char *s, size_t len, bool &oom) -> char * {
        if (!s) return nullptr;
        const size_t n = (len > 0) ? len : std::strlen(s);
        char *p = static_cast<char *>(std::malloc(n + 1));
        if (!p) {
            oom = true;
            return nullptr;
        }
        if (n > 0) std::memcpy(p, s, n);
        p[n] = '\0';
        return p;
    };

    bool oom = false;
    if (src->ir3_bytes && src->ir3_byte_count > 0) {
        dst->ir3_bytes = static_cast<uint8_t *>(dup_raw_array(src->ir3_bytes, 1, src->ir3_byte_count, oom));
        dst->ir3_byte_count = dst->ir3_bytes ? src->ir3_byte_count : 0;
    }
    if (src->disasm_utf8) {
        dst->disasm_utf8 = dup_cstr(src->disasm_utf8, src->disasm_bytes, oom);
        dst->disasm_bytes = dst->disasm_utf8 ? src->disasm_bytes : 0;
    }
    if (src->nir_utf8) {
        dst->nir_utf8 = dup_cstr(src->nir_utf8, src->nir_bytes, oom);
        dst->nir_bytes = dst->nir_utf8 ? src->nir_bytes : 0;
    }
    if (src->error_detail_utf8) {
        dst->error_detail_utf8 = dup_cstr(src->error_detail_utf8, 0, oom);
    }

    dst->reflection = src->reflection;
    dst->reflection.bindings = nullptr;
    dst->reflection.inputs = nullptr;
    dst->reflection.outputs = nullptr;
    dst->reflection.func_constants = nullptr;
    dst->reflection.ubo_ranges = nullptr;
    dst->reflection.inline_samplers = nullptr;
    dst->reflection.imm_words = nullptr;

    dst->reflection.bindings = static_cast<NmAirBinding *>(
        dup_raw_array(src->reflection.bindings, sizeof(NmAirBinding), src->reflection.binding_count, oom));
    dst->reflection.inputs = static_cast<NmAirIoSlot *>(
        dup_raw_array(src->reflection.inputs, sizeof(NmAirIoSlot), src->reflection.input_count, oom));
    dst->reflection.outputs = static_cast<NmAirIoSlot *>(
        dup_raw_array(src->reflection.outputs, sizeof(NmAirIoSlot), src->reflection.output_count, oom));
    dst->reflection.func_constants = static_cast<NmAirFuncConstInfo *>(
        dup_raw_array(src->reflection.func_constants, sizeof(NmAirFuncConstInfo), src->reflection.func_constant_count, oom));
    dst->reflection.ubo_ranges = static_cast<NmAirUboRange *>(
        dup_raw_array(src->reflection.ubo_ranges, sizeof(NmAirUboRange), src->reflection.ubo_range_count, oom));
    dst->reflection.inline_samplers = static_cast<NmAirInlineSamplerInfo *>(
        dup_raw_array(src->reflection.inline_samplers, sizeof(NmAirInlineSamplerInfo), src->reflection.inline_sampler_count, oom));
    dst->reflection.imm_words = static_cast<uint32_t *>(
        dup_raw_array(src->reflection.imm_words, sizeof(uint32_t), src->reflection.imm_word_count, oom));

    if (oom) {
        nm_air_shader_free(dst);
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}

void nm_air_shader_free(NmAirCompiledShader *shader) {
    if (!shader) return;
    std::free(shader->ir3_bytes);
    std::free(shader->disasm_utf8);
    std::free(shader->nir_utf8);
    std::free(shader->error_detail_utf8);
    std::free(shader->reflection.bindings);
    std::free(shader->reflection.inputs);
    std::free(shader->reflection.outputs);
    std::free(shader->reflection.func_constants);
    std::free(shader->reflection.ubo_ranges);
    std::free(shader->reflection.inline_samplers);
    std::free(shader->reflection.imm_words);
    std::memset(shader, 0, sizeof(*shader));
}

NmAirStatus nm_air_link_vs_fs(const NmAirReflection *vs,
                              const NmAirReflection *fs,
                              NmAirVsFsLinkage *out_link) {
    if (!vs || !out_link) return NM_AIR_ERR_INVALID_ARGUMENT;
    if (vs->stage != NM_AIR_STAGE_VERTEX || (fs && fs->stage != NM_AIR_STAGE_FRAGMENT)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_link, 0, sizeof(*out_link));
    out_link->pos_loc = 0xFFu;
    out_link->psize_loc = 0xFFu;
    out_link->layer_loc = 0xFFu;
    out_link->viewport_loc = 0xFFu;
    out_link->primid_loc = fs ? fs->fs_primid_loc : 0xFFu;
    out_link->viewid_loc = fs ? fs->fs_viewid_loc : 0xFFu;
    out_link->clip_mask = 0u;
    out_link->clip_dist_03_loc = 0xFFu;
    out_link->clip_dist_47_loc = 0xFFu;
    out_link->num_nonpos_var = fs ? fs->total_in : 0u;

    // A740 combined VS+FS constant file budget check (max_const_pipeline = 512 vec4s, 4-vec4 aligned).
    {
        const uint32_t eff_vs_cl = std::max<uint32_t>(8u, (vs->constlen_vec4s + 3u) & ~3u);
        const uint32_t eff_fs_cl = fs ? std::max<uint32_t>(4u, (fs->constlen_vec4s + 3u) & ~3u) : 0u;
        if (eff_vs_cl + eff_fs_cl > 512u) {
            return NM_AIR_ERR_IR3_COMPILE_FAILED;
        }
    }

    struct LinkVar {
        uint8_t regid;
        uint8_t compmask;
        uint8_t loc;
    };
    LinkVar vars[32]{};
    uint32_t cnt = 0;
    uint32_t max_loc = 0;
    bool overflow = false;

    auto add_var = [&](uint32_t regid_v, uint32_t compmask, uint32_t loc, bool is_varying) {
        const uint32_t ncomp = last_bit_u32(compmask);
        if (is_varying) {
            for (uint32_t j = 0; j < ncomp; ++j) {
                const uint32_t comploc = loc + j;
                if (comploc < 128u) {
                    out_link->varmask[comploc / 32u] |= (1u << (comploc % 32u));
                }
            }
        }
        if (loc + ncomp > max_loc) max_loc = loc + ncomp;
        if ((regid_v & 0xFFu) != NM_AIR_INVALID_REGID) {
            if (cnt >= 32u) {
                overflow = true;
            } else {
                vars[cnt].regid = static_cast<uint8_t>(regid_v & 0xFFu);
                vars[cnt].compmask = static_cast<uint8_t>(compmask & 0xFu);
                vars[cnt].loc = static_cast<uint8_t>(loc & 0xFFu);
                ++cnt;
            }
        }
    };

    bool vs_has_gen_tags = false;
    if (vs->outputs && vs->output_count > 0) {
        for (uint32_t k = 0; k < vs->output_count; ++k) {
            if (std::strncmp(vs->outputs[k].name, "generated(", 10) == 0) {
                vs_has_gen_tags = true;
                break;
            }
        }
    }

    // 1. Link FS varying inputs (bary == 1, inloc < fs->total_in) against VS outputs (ir3_link_shaders)
    if (fs) {
        for (uint32_t w = 0; w < 4u; ++w) {
            out_link->varmask[w] = fs->fs_varmask[w];
        }
    }
    if (fs && fs->inputs && fs->input_count > 0) {
        // Adreno A6XX/A7XX VPC_VARYING_INTERP_MODE / VPC_VARYING_REPLACE_MODE
        // (a6xx.xml:3036-3048, tu_pipeline.cc:688-787): 2 bits per packed varying scalar component.
        constexpr uint32_t kInterpFlat = 1u;
#ifdef NM_AIR_HAS_MESA
        constexpr uint32_t kInterpZero = 2u;
        constexpr uint32_t kInterpOne  = 3u;
        constexpr uint32_t kPsReplS    = 1u;
        constexpr uint32_t kPsReplT    = 2u;
#endif
        auto set_mode2 = [](uint32_t arr[8], uint32_t cloc, uint32_t val2) {
            if (cloc < 128u) {
                arr[cloc / 16u] |= ((val2 & 0x3u) << ((cloc % 16u) * 2u));
            }
        };

        for (uint32_t i = 0; i < fs->input_count; ++i) {
            const NmAirIoSlot &in = fs->inputs[i];
            if (!in.bary || !in.compmask || in.inloc >= fs->total_in) continue;
            uint32_t vs_reg = NM_AIR_INVALID_REGID;
            const bool has_user_tag = (std::strncmp(in.name, "user(", 5) == 0);
            const bool has_gen_tag = (std::strncmp(in.name, "generated(", 10) == 0);
            if (vs->outputs && vs->output_count > 0) {
                if (has_user_tag || has_gen_tag) {
                    for (uint32_t k = 0; k < vs->output_count; ++k) {
                        if (std::strcmp(vs->outputs[k].name, in.name) == 0) {
                            vs_reg = vs->outputs[k].regid;
                            break;
                        }
                    }
                }
                if ((vs_reg & 0xFFu) == NM_AIR_INVALID_REGID && !has_user_tag &&
                    !(has_gen_tag && vs_has_gen_tags)) {
                    for (uint32_t k = 0; k < vs->output_count; ++k) {
                        if (vs->outputs[k].slot == in.slot) {
                            vs_reg = vs->outputs[k].regid;
                            break;
                        }
                    }
                }
            }
            // B2-P0.5 / v8: Never fall back to numeric slot or silently link an unmatched explicit user(...)/generated(...) varying!
            if ((has_user_tag || has_gen_tag) && (vs_reg & 0xFFu) == NM_AIR_INVALID_REGID) {
                return NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
            }
#ifdef NM_AIR_HAS_MESA
            if (in.slot == VARYING_SLOT_CLIP_DIST0 && out_link->clip_dist_03_loc == 0xFFu) {
                out_link->clip_dist_03_loc = in.inloc;
            } else if (in.slot == VARYING_SLOT_CLIP_DIST1 && out_link->clip_dist_47_loc == 0xFFu) {
                out_link->clip_dist_47_loc = in.inloc;
            }
#endif
            add_var(vs_reg, in.compmask, in.inloc, true);

            // Pack VPC_VARYING_INTERP_MODE / VPC_VARYING_REPLACE_MODE per set bit in compmask
            // (sparse compmask packs only active components into consecutive VPC locations,
            // matching Mesa tu6_vpc_varying_mode / tu6_emit_vpc_varying_modes).
            const uint32_t cm = in.compmask & 0xFu;
#ifdef NM_AIR_HAS_MESA
            if (in.slot == VARYING_SLOT_PNTC) {
                uint32_t cloc = in.inloc;
                if (cm & 0x1u) set_mode2(out_link->vpc_ps_repl_mode, cloc++, kPsReplS);
                if (cm & 0x2u) set_mode2(out_link->vpc_ps_repl_mode, cloc++, kPsReplT);
                if (cm & 0x4u) set_mode2(out_link->vpc_interp_mode,  cloc++, kInterpZero);
                if (cm & 0x8u) set_mode2(out_link->vpc_interp_mode,  cloc++, kInterpOne);
            } else if (in.slot == VARYING_SLOT_LAYER || in.slot == VARYING_SLOT_VIEWPORT) {
                // If VS doesn't statically write LAYER/VIEWPORT, FS must read 0 (INTERP_ZERO).
                if ((vs_reg & 0xFFu) == NM_AIR_INVALID_REGID && (cm & 0x1u)) {
                    set_mode2(out_link->vpc_interp_mode, in.inloc, kInterpZero);
                } else {
                    set_mode2(out_link->vpc_interp_mode, in.inloc, kInterpFlat);
                }
            } else
#endif
            if (in.flat) {
                uint32_t cloc = in.inloc;
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (cm & (1u << c)) {
                        set_mode2(out_link->vpc_interp_mode, cloc++, kInterpFlat);
                    }
                }
            }
        }
    }

    // Ensure fixed-function VS outputs never collide with fs->total_in (e.g. PRIMID/VIEWID or varying gaps).
    if (fs && fs->total_in > max_loc) {
        max_loc = fs->total_in;
    }

    // 2. Append fixed-function VS outputs in Turnip A7XX order: LAYER, VIEWPORT, POS, PSIZE, CLIP_DIST0/1
    //    (Mesa tu_pipeline.cc:837-886)
    if ((vs->vs_layer_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->layer_loc = max_loc;
        add_var(vs->vs_layer_regid, 0x1u, max_loc, false);
    }
    if ((vs->vs_viewport_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->viewport_loc = max_loc;
        add_var(vs->vs_viewport_regid, 0x1u, max_loc, false);
    }
    if ((vs->vs_pos_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->pos_loc = max_loc;
        add_var(vs->vs_pos_regid, 0xFu, max_loc, false);
    }
    if ((vs->vs_psize_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->psize_loc = max_loc;
        add_var(vs->vs_psize_regid, 0x1u, max_loc, false);
    }
    const uint32_t clip_mask = vs->vs_clip_mask & 0xFFu;
    out_link->clip_mask = clip_mask;
    if (out_link->clip_dist_03_loc == 0xFFu && (vs->vs_clip_dist0_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        const uint32_t m0 = (clip_mask & 0xFu) ? (clip_mask & 0xFu) : 0xFu;
        out_link->clip_dist_03_loc = max_loc;
        add_var(vs->vs_clip_dist0_regid, m0, max_loc, false);
    }
    if (out_link->clip_dist_47_loc == 0xFFu && (vs->vs_clip_dist1_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        const uint32_t m1 = ((clip_mask >> 4) & 0xFu) ? ((clip_mask >> 4) & 0xFu) : 0xFu;
        out_link->clip_dist_47_loc = max_loc;
        add_var(vs->vs_clip_dist1_regid, m1, max_loc, false);
    }

    // B2-P0.6: Never silently drop POS or overflow the 32-output SP_VS_OUTPUT_REG / 128-comp VPC table!
    if (overflow || max_loc > 128u) {
        return NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
    }

    // A7XX GPU hang guard: always emit at least 1 dummy output when cnt == 0 (tu_pipeline.cc:905)
    if (cnt == 0) {
        add_var(0u, 0x1u, max_loc, false);
    }

    out_link->stride_in_vpc = max_loc;
    out_link->vs_out_count = cnt;
    out_link->sp_out_reg_count = (cnt + 1u) / 2u;
    out_link->sp_vpc_dst_count = (cnt + 3u) / 4u;

    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t half_word =
            static_cast<uint32_t>(vars[i].regid) | (static_cast<uint32_t>(vars[i].compmask & 0xFu) << 8);
        out_link->vs_out_reg[i / 2u] |= (half_word << ((i & 1u) * 16u));
        out_link->vs_vpc_dst[i / 4u] |= (static_cast<uint32_t>(vars[i].loc) << ((i & 3u) * 8u));
    }
    return NM_AIR_OK;
}

NmAirStatus nm_air_compile_ycbcr_csc_cs(NmAirCompiler *compiler,
                                        uint32_t matrix,
                                        int full_range,
                                        int is_p010,
                                        NmAirCompiledShader *out_shader) {
    if (!compiler || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));
#ifdef NM_AIR_HAS_MESA
    void *ir3_handle = compiler->ir3;
#else
    void *ir3_handle = nullptr;
#endif
    nm::air::LoweringResult res = nm::air::compile_ycbcr_csc_cs(
        ir3_handle, compiler->chip_id, matrix, full_range != 0, is_p010 != 0);
    if (res.status != NM_AIR_OK) {
        out_shader->error_detail_utf8 = dup_string(res.error_detail);
        return res.status;
    }

    out_shader->ir3_bytes = static_cast<uint8_t *>(std::malloc(res.ir3_bytes.size()));
    if (!out_shader->ir3_bytes) {
        out_shader->error_detail_utf8 = dup_string("out of memory allocating IR3 binary buffer");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(out_shader->ir3_bytes, res.ir3_bytes.data(), res.ir3_bytes.size());
    out_shader->ir3_byte_count = res.ir3_bytes.size();

    bool oom = false;
    out_shader->reflection = res.reflection;
    out_shader->reflection.imm_words = dup_vec(res.imm_words, &out_shader->reflection.imm_word_count, oom);
    if (oom) {
        nm_air_shader_free(out_shader);
        out_shader->error_detail_utf8 = dup_string("out of memory duplicating shader reflection tables");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}

NmAirStatus nm_air_compile_ycbcr_split_csc_cs(NmAirCompiler *compiler,
                                              uint32_t eotf_mode,
                                              NmAirCompiledShader *out_shader) {
    if (!compiler || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));
#ifdef NM_AIR_HAS_MESA
    void *ir3_handle = compiler->ir3;
#else
    void *ir3_handle = nullptr;
#endif
    nm::air::LoweringResult res = nm::air::compile_ycbcr_split_csc_cs(
        ir3_handle, compiler->chip_id, eotf_mode);
    if (res.status != NM_AIR_OK) {
        out_shader->error_detail_utf8 = dup_string(res.error_detail);
        return res.status;
    }

    out_shader->ir3_bytes = static_cast<uint8_t *>(std::malloc(res.ir3_bytes.size()));
    if (!out_shader->ir3_bytes) {
        out_shader->error_detail_utf8 = dup_string("out of memory allocating IR3 binary buffer");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(out_shader->ir3_bytes, res.ir3_bytes.data(), res.ir3_bytes.size());
    out_shader->ir3_byte_count = res.ir3_bytes.size();

    bool oom = false;
    out_shader->reflection = res.reflection;
    out_shader->reflection.imm_words = dup_vec(res.imm_words, &out_shader->reflection.imm_word_count, oom);
    if (oom) {
        nm_air_shader_free(out_shader);
        out_shader->error_detail_utf8 = dup_string("out of memory duplicating shader reflection tables");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    return NM_AIR_OK;
}

} // extern "C"
