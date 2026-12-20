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
#include "a8xx_enums.xml.h"
#include "a6xx_descriptors.xml.h"
#include "a8xx_descriptors.xml.h"
#include "a6xx.xml.h"
#include "a6xx-pack.xml.h"
#include "adreno-pm4-pack.xml.h"
#include "freedreno_pm4.h"

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

// Adreno 830 (A8XX) bring-up switch. Off (default): every NM_CHIP_DISPATCH compiles straight to
// the A7XX instantiation, so A740/A750 builds carry no A8XX code and no per-call chip branch.
#ifndef NM_PM4_ENABLE_A8XX
#define NM_PM4_ENABLE_A8XX 0
#endif

// Call `fn<CHIP>(args...)` for the register layout of the chip `writer` (an IbWriter) emits for.
// Functions that write chip-templated Mesa packers (`REG(CHIP, ...)`) are `template <chip CHIP>`
// bodies named `*_for`, reached through a same-signature non-template wrapper using this macro.
#if NM_PM4_ENABLE_A8XX
#define NM_CHIP_DISPATCH(writer, fn, ...) ((writer).is_a8xx() ? fn<A8XX>(__VA_ARGS__) : fn<A7XX>(__VA_ARGS__))
#else
#define NM_CHIP_DISPATCH(writer, fn, ...) ((void)(writer), fn<A7XX>(__VA_ARGS__))
#endif

// Register Mesa defines only up to A7XX (gone on A8XX): the A7XX packer result for CHIP_ == A7XX,
// an empty pair (reg 0) otherwise, so the A8XX instantiation never packs it. Callers skip reg 0.
#define NM_A7XX_ONLY(CHIP_, NAME, ...) ((CHIP_) == A7XX ? NAME(A7XX, __VA_ARGS__) : fd_reg_pair{})

// Register Mesa defines only from A8XX on (new on gen8): the A8XX packer result for CHIP_ >= A8XX,
// an empty pair (reg 0) otherwise, so A740/A750 emit nothing for it. Callers skip reg 0.
#define NM_A8XX_ONLY(CHIP_, NAME, ...) ((CHIP_) >= A8XX ? NAME(A8XX, __VA_ARGS__) : fd_reg_pair{})
