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
};

struct LoweringOptions {
    bool allow_fp16 = true;
    bool bindless = true;
    bool fs_desc_set_1 = false;
    bool capture_nir = false;
    bool capture_disasm = false;
    uint32_t local_size_override[3] = {0, 0, 0};
    std::unordered_map<uint32_t, FuncConstBinding> func_constants;
    std::unordered_map<std::string, LinkedFunctionTarget> linked_functions;
    std::unordered_map<uint32_t, std::vector<LinkedFunctionTarget>> visible_function_tables;
};

struct LoweredReflectionMeta {
    std::vector<NmAirBinding> bindings;
    std::vector<NmAirIoSlot> inputs;
    std::vector<NmAirIoSlot> outputs;
    std::vector<NmAirFuncConstInfo> func_constants;
    std::vector<NmAirInlineSamplerInfo> inline_samplers;
    std::unordered_map<uint32_t, uint32_t> output_compmask_by_slot;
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

// Compiles a parsed AirModule entry function all the way through Mesa NIR -> A740 IR3.
// When NM_AIR_HAS_MESA is not defined, returns NM_AIR_ERR_BACKEND_UNAVAILABLE honestly.
LoweringResult compile_air_entry_to_ir3(void *mesa_ir3_compiler,
                                        uint32_t chip_id,
                                        const AirModule &mod,
                                        const AirEntryPointMeta &entry,
                                        const LoweringOptions &opts);

} // namespace nm::air
