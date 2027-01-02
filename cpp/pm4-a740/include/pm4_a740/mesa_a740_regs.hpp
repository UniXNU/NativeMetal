// SPDX-License-Identifier: BSD-2-Clause-Patent
// Direct inclusion of upstream pinned Mesa generated A740 register/PM4 headers
// (commit 85fda3b36405bcaea8bffc64aa4f2651dc90770d, verified by tools/verify_mesa_pin.py).
#pragma once

#include <bit>
#include <cassert>
#include <cstdint>

// Use hardpin/direct VA mode in Mesa pack structs (same as Turnip TU_CS_H).
#ifndef TU_CS_H
#define TU_CS_H 1
#endif

#ifndef FD_NO_DEPRECATED_PACK
#define FD_NO_DEPRECATED_PACK 1
#endif

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

// Mesa's float-bits-to-uint32 helper used by float register pack builders.
static constexpr inline uint32_t fui(float f) {
    return std::bit_cast<uint32_t>(f);
}

// Required struct fd_reg_pair definition consumed by Mesa's a6xx-pack.xml.h & adreno-pm4-pack.xml.h.
struct fd_reg_pair {
    uint32_t reg;
    uint64_t value;
    void *bo;
    bool is_address;
    uint32_t bo_offset;
    uint32_t bo_shift;
    uint32_t bo_low;
};

#ifndef __bo_type
#define __bo_type void *
#endif

#include "adreno_common.xml.h"
#include "adreno_pm4.xml.h"
#include "a6xx_enums.xml.h"
#include "a7xx_enums.xml.h"
#include "a6xx_descriptors.xml.h"
#include "a6xx.xml.h"
#include "a6xx-pack.xml.h"
#include "adreno-pm4-pack.xml.h"
#include "freedreno_pm4.h"
#include "native_metal/resource_contract.h"

// Mesa packs the same register name for either generation, and packs a register that A6xx lacks
// as address 0, which IbWriter drops. So the emitters keep saying A7XX.
#if NM_A6XX
#define A7XX A6XX
#define NM_BINDLESS_ALL 0x1Fu
#else
#define NM_BINDLESS_ALL 0xFFu
#endif

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif
