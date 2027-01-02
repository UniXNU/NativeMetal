// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "air_to_nir/air_module.hpp"
#include "air_to_nir/air_to_nir_cabi.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nm::air {

struct FuncConstBinding {
    uint32_t index = 0;
    uint32_t type = 0;
    uint32_t size = 0;
    uint8_t data[32] = {};
};

struct LinkedFunctionTarget {
    std::shared_ptr<AirModule> module;
    std::string entry_name;
    std::unordered_map<uint32_t, FuncConstBinding> func_constants;
    std::string stitched_symbol; // Non-empty when referencing a StitchGraphDef in LoweringOptions::stitched_functions
    bool is_empty_slot = false;  // True for sparse nil VFT slots
};

struct StitchArgDef {
    bool is_input = false;
    uint32_t index = 0;
};

struct StitchNodeDef {
    std::string callee_name;
    std::vector<StitchArgDef> args;
};

struct StitchGraphDef {
    std::string symbol_name;
    std::vector<StitchNodeDef> nodes;
    uint32_t output_node_index = 0;
    std::unordered_map<std::string, LinkedFunctionTarget> functions;
};

struct LoweringOptions {
    bool allow_fp16 = true;
    bool bindless = true;
    bool fs_desc_set_1 = false;
    bool single_sample = false;
    bool tier2_argbuf = false;
    bool binning_pass = false;
    bool capture_nir = false;
    bool capture_disasm = false;
    uint32_t raster_sample_count = 1u;
    uint32_t local_size_override[3] = {0, 0, 0};
    uint32_t global_addr_buffer_mask = 0u;
    struct UboScalarSpec {
        uint32_t slot = 0u;
        uint32_t byte_offset = 0u;
        uint32_t value = 0u;
    };
    std::vector<UboScalarSpec> ubo_specs;
    std::unordered_map<uint32_t, FuncConstBinding> func_constants;
    std::unordered_map<std::string, LinkedFunctionTarget> linked_functions;
    std::unordered_map<uint32_t, std::vector<LinkedFunctionTarget>> visible_function_tables;
    std::unordered_map<std::string, StitchGraphDef> stitched_functions;
    std::string standalone_stitch_symbol;
    uint32_t mtlb_function_count = 0; // Functions in the caller's MTLB (diagnostics only)
};

// Extracts the unmangled identifier from an Itanium C++ mangled symbol name:
//   "_Z16ColorConvert_f32Dv4_f"      -> "ColorConvert_f32"
//   "_ZN3PXG16ColorConvert_f32EDv4_f" -> "ColorConvert_f32"
// Returns an empty string if `sym` is not a recognized Itanium mangled name.
inline std::string extract_itanium_base_name(const std::string &sym) {
    if (sym.size() < 4 || sym[0] != '_' || sym[1] != 'Z') return {};
    size_t pos = 2;
    auto read_len_ident = [&](std::string &out) -> bool {
        if (pos >= sym.size() || sym[pos] < '1' || sym[pos] > '9') return false;
        size_t len = 0;
        while (pos < sym.size() && sym[pos] >= '0' && sym[pos] <= '9') {
            len = len * 10u + static_cast<size_t>(sym[pos] - '0');
            if (len > 4096u) return false;
            ++pos;
        }
        if (len == 0 || pos + len > sym.size()) return false;
        out.assign(sym, pos, len);
        pos += len;
        return true;
    };
    if (sym[pos] == 'N') {
        ++pos;
        // Skip optional CV/ref qualifiers (r, V, K, R, O)
        while (pos < sym.size() && (sym[pos] == 'r' || sym[pos] == 'V' || sym[pos] == 'K' ||
                                    sym[pos] == 'R' || sym[pos] == 'O')) {
            ++pos;
        }
        std::string last;
        for (int seg = 0; seg < 16 && pos < sym.size(); ++seg) {
            if (sym[pos] == 'E') return last;
            if (!read_len_ident(last)) return {};
        }
        return {};
    }
    std::string base;
    return read_len_ident(base) ? base : std::string{};
}

struct LoweredReflectionMeta {
    std::vector<NmAirBinding> bindings;
    std::vector<NmAirIoSlot> inputs;
    std::vector<NmAirIoSlot> outputs;
    std::vector<NmAirFuncConstInfo> func_constants;
    std::vector<NmAirInlineSamplerInfo> inline_samplers;
    std::unordered_map<uint32_t, uint32_t> output_compmask_by_slot;
    std::unordered_map<uint32_t, uint32_t> vertex_float_input_by_slot;
    std::unordered_map<uint32_t, std::string> input_name_by_slot;
    std::unordered_map<uint32_t, std::string> output_name_by_slot;
    std::unordered_map<uint32_t, uint32_t> input_interp_by_slot;
    uint32_t local_size[3] = {0, 0, 0};
    uint32_t fb_fetch_mask = 0;
    bool uses_bindless = false;
    bool uses_discard = false;
    bool uses_subgroups = false;
    bool uses_shared_mem = false;
    bool has_imageblock_write = false;
    bool uses_simdgroup_matrix = false;
    bool cs_reads_untracked_ptr = false;
    bool cs_writes_untracked_ptr = false;
};

struct LoweringResult {
    NmAirStatus status = NM_AIR_OK;
    std::string error_detail;
    std::string nir_text;
    std::string disasm_text;
    std::vector<uint8_t> ir3_bytes;
    NmAirReflection reflection{};
    LoweredReflectionMeta meta;
    std::vector<NmAirUboRange> ubo_ranges;
    std::vector<uint32_t> imm_words;
};

// Encodes Apple AIR !air.function_constants type strings (e.g. "bool", "uchar4", "uint4",
// "half2", "packed_float3") into NM_AIR_FC_MAKE_TYPE(base, comps).
inline uint32_t encode_air_fc_type_str(const std::string &raw) {
    std::string s = raw;
    if (s.rfind("packed_", 0) == 0) s.erase(0, 7);
    uint32_t comps = 1u;
    if (!s.empty() && s.back() >= '2' && s.back() <= '4') {
        comps = static_cast<uint32_t>(s.back() - '0');
        s.pop_back();
    }
    uint32_t base = NM_AIR_FC_FLOAT;
    if (s == "bool") base = NM_AIR_FC_BOOL;
    else if (s == "char" || s == "int8_t") base = NM_AIR_FC_INT8;
    else if (s == "uchar" || s == "uint8_t") base = NM_AIR_FC_UINT8;
    else if (s == "short" || s == "int16_t") base = NM_AIR_FC_INT16;
    else if (s == "ushort" || s == "uint16_t") base = NM_AIR_FC_UINT16;
    else if (s == "int" || s == "int32_t") base = NM_AIR_FC_INT32;
    else if (s == "uint" || s == "uint32_t") base = NM_AIR_FC_UINT32;
    else if (s == "long" || s == "int64_t") base = NM_AIR_FC_INT64;
    else if (s == "ulong" || s == "uint64_t") base = NM_AIR_FC_UINT64;
    else if (s == "bfloat") base = NM_AIR_FC_BFLOAT;
    else if (s == "half") base = NM_AIR_FC_HALF;
    else if (s == "float") base = NM_AIR_FC_FLOAT;
    return NM_AIR_FC_MAKE_TYPE(base, comps);
}

// Mesa freedreno/ir3/ir3_spill.c:compute_next_distance() allocates
// 2 * sizeof(unsigned) * block_count * definitions_count bytes (~8B per block*def pair)
// for spill distance tracking when ir3_ra exceeds hardware register pressure. Bound pathological
// CFG/SSA expansion (e.g. MXI.framework astc_enc_4x4 at ~3014*104095=313.7M post-finalize and
// astc_enc_8x8 at ~9029*387006=3.49B pre-finalize) before post-lowering optimization and before
// ir3_shader_from_nir / ir3_ra / ir3_spill, while accommodating large mutually-exclusive-branch
// compute LUT kernels (e.g. iOS SoftISP H13FastBayerProc::huemap at 3940*41319=162.8M pre-finalize).
inline constexpr uint64_t kIr3PreFinalizeBlockDefLimit = 384000000ull;
inline constexpr uint64_t kIr3PostFinalizeBlockDefLimit = 256000000ull;
// Graphics uber-shaders (e.g. QuartzCore WindowServer fixed_frag_lph_cph with fc_generic=1:
// pre-finalize 4699*31625 = 148.6M, post-finalize 3085*25976 = 80.1M, peak RSS 462 MiB) have
// mutually exclusive branches with low register pressure and compile cleanly without spill OOM.
inline constexpr uint64_t kIr3GfxPreFinalizeBlockDefLimit = 384000000ull;
inline constexpr uint64_t kIr3GfxPostFinalizeBlockDefLimit = 256000000ull;

inline constexpr uint64_t ir3_spill_matrix_limit_for_stage(bool is_compute,
                                                           bool is_post_finalize) noexcept {
    if (is_compute) {
        return is_post_finalize ? kIr3PostFinalizeBlockDefLimit : kIr3PreFinalizeBlockDefLimit;
    }
    return is_post_finalize ? kIr3GfxPostFinalizeBlockDefLimit : kIr3GfxPreFinalizeBlockDefLimit;
}

inline bool ir3_spill_matrix_exceeds_budget(uint64_t num_blocks,
                                            uint64_t num_defs,
                                            uint64_t limit) noexcept {
    if (limit == 0u || num_blocks == 0u || num_defs == 0u) return false;
    return num_defs > (limit / num_blocks);
}

// Shaders with more instructions than this keep the first result instead of compiling variants of it to pick the best.
void set_retry_instruction_limit(uint32_t instructions);

// Compiles a parsed AirModule entry function all the way through Mesa NIR -> A740 IR3.
// When NM_AIR_HAS_MESA is not defined, returns NM_AIR_ERR_BACKEND_UNAVAILABLE honestly.
LoweringResult compile_air_entry_to_ir3(void *mesa_ir3_compiler,
                                        uint32_t chip_id,
                                        const AirModule &mod,
                                        const AirEntryPointMeta &entry,
                                        const LoweringOptions &opts,
                                        void *mesa_ir3_safe_compiler = nullptr);

} // namespace nm::air
