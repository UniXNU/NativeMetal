// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include "air_to_nir/air_module.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace nm::air {

// Self-contained zero-LLVM-dependency Apple AIR LLVM Bitcode Reader.
// Decodes LLVM Bitstream (BC 0xC0 0xDE or 0x0B17C0DE wrapper) into AirModule,
// preserving typed pointers, half (FP16) types, constants, functions, CFG, and !air.* metadata.
bool parse_air_bitcode(const uint8_t *data, size_t size, AirModule &out, std::string &err);

// Extracts !air.vertex / !air.fragment / !air.kernel / !air.function_constants /
// air.static_init global->FC mappings into mod.entries / mod.func_constants.
bool parse_air_metadata(AirModule &mod, std::string &err);

} // namespace nm::air
