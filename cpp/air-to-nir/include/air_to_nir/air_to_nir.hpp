// SPDX-License-Identifier: MIT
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
    uint8_t data[16] = {};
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
    bool capture_nir = false;
    bool capture_disasm = false;
    uint32_t raster_sample_count = 1u;
    uint32_t local_size_override[3] = {0, 0, 0};
    std::unordered_map<uint32_t, FuncConstBinding> func_constants;
    std::unordered_map<std::string, LinkedFunctionTarget> linked_functions;
    std::unordered_map<uint32_t, std::vector<LinkedFunctionTarget>> visible_function_tables;
    std::unordered_map<std::string, StitchGraphDef> stitched_functions;
    std::string standalone_stitch_symbol;
};

struct LoweredReflectionMeta {
    std::vector<NmAirBinding> bindings;
    std::vector<NmAirIoSlot> inputs;
    std::vector<NmAirIoSlot> outputs;
    std::vector<NmAirFuncConstInfo> func_constants;
    std::vector<NmAirInlineSamplerInfo> inline_samplers;
    std::unordered_map<uint32_t, uint32_t> output_compmask_by_slot;
    std::unordered_map<uint32_t, std::string> input_name_by_slot;
    std::unordered_map<uint32_t, std::string> output_name_by_slot;
    std::unordered_map<uint32_t, uint32_t> input_interp_by_slot;
    uint32_t local_size[3] = {0, 0, 0};
    uint32_t fb_fetch_mask = 0;
    bool uses_bindless = false;
    bool uses_discard = false;
    bool uses_subgroups = false;
    bool uses_shared_mem = false;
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
    else if (s == "half") base = NM_AIR_FC_HALF;
    else if (s == "float") base = NM_AIR_FC_FLOAT;
    return NM_AIR_FC_MAKE_TYPE(base, comps);
}

// Compiles a parsed AirModule entry function all the way through Mesa NIR -> A740 IR3.
// When NM_AIR_HAS_MESA is not defined, returns NM_AIR_ERR_BACKEND_UNAVAILABLE honestly.
LoweringResult compile_air_entry_to_ir3(void *mesa_ir3_compiler,
                                        uint32_t chip_id,
                                        const AirModule &mod,
                                        const AirEntryPointMeta &entry,
                                        const LoweringOptions &opts);

} // namespace nm::air
