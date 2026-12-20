// SPDX-License-Identifier: BSD-2-Clause-Patent
// Per-chip GMEM cache carve-outs for the chip-templated emitter: where the CCU caches and the VPC
// attribute/position buffers live inside GMEM during SYSMEM and GMEM rendering (Mesa
// fd6_gmem_config, fd6_calc_gmem_cache_offsets). A740/A750 keep their existing constants in
// gmem_a740.h; A8XX values are Adreno 830's (the only A8XX chip the emitter accepts).
#pragma once

#include <array>
#include <cstdint>

#include "pm4_a740/mesa_a740_regs.hpp"

namespace nm::pm4 {

struct GmemCacheConfig {
    uint32_t depth_ccu_offset;
    uint32_t color_ccu_offset;
    enum a6xx_ccu_cache_size depth_cache_fraction;
    enum a6xx_ccu_cache_size color_cache_fraction;
    uint32_t vpc_pos_buf_offset;
    uint32_t vpc_pos_buf_size;
    uint32_t vpc_attr_buf_offset;
    uint32_t vpc_attr_buf_size;
    uint32_t vpc_bv_pos_buf_offset;
    uint32_t vpc_bv_pos_buf_size;
};

// Gen8 fd6_calc_gmem_cache_offsets(): every carve-out takes one slot per CCU, stacked down from the
// top of GMEM in the order BV position buffer, attribute buffer, position buffer, colour CCU,
// depth CCU. Sizes are per CCU.
constexpr GmemCacheConfig a8xx_gmem_cache_config(uint32_t gmem_bytes, uint32_t num_ccu,
                                                 uint32_t bv_pos_size, uint32_t attr_size,
                                                 uint32_t pos_size, uint32_t color_size,
                                                 enum a6xx_ccu_cache_size color_fraction,
                                                 uint32_t depth_size,
                                                 enum a6xx_ccu_cache_size depth_fraction) {
    GmemCacheConfig c{};
    c.vpc_bv_pos_buf_size = bv_pos_size;
    c.vpc_bv_pos_buf_offset = gmem_bytes - num_ccu * bv_pos_size;
    c.vpc_attr_buf_size = attr_size;
    c.vpc_attr_buf_offset = c.vpc_bv_pos_buf_offset - num_ccu * attr_size;
    c.vpc_pos_buf_size = pos_size;
    c.vpc_pos_buf_offset = c.vpc_attr_buf_offset - num_ccu * pos_size;
    c.color_cache_fraction = color_fraction;
    c.color_ccu_offset = c.vpc_pos_buf_offset - num_ccu * color_size;
    c.depth_cache_fraction = depth_fraction;
    c.depth_ccu_offset = c.color_ccu_offset - num_ccu * depth_size;
    return c;
}

// Adreno 830: FD830 num_ccu 6 with the a8xx_gen1 sysmem/gmem sizes from freedreno_devices.py, and
// 12 MiB of GMEM (onepluspad A830_GMEM_BYTES, what the Sm8750Gpu kext reports).
inline constexpr uint32_t kA830GmemBytes = 12u * 1024u * 1024u;
inline constexpr uint32_t kA830NumCcu = 6u;
inline constexpr GmemCacheConfig kA830SysmemCache = a8xx_gmem_cache_config(
    kA830GmemBytes, kA830NumCcu, 32u * 1024u, 128u * 1024u, 64u * 1024u, 128u * 1024u,
    CCU_CACHE_SIZE_FULL, 256u * 1024u, CCU_CACHE_SIZE_FULL);
inline constexpr GmemCacheConfig kA830GmemCache = a8xx_gmem_cache_config(
    kA830GmemBytes, kA830NumCcu, 32u * 1024u, 48u * 1024u, 24u * 1024u, 16u * 1024u,
    CCU_CACHE_SIZE_EIGHTH, 256u * 1024u, CCU_CACHE_SIZE_FULL);
static_assert(kA830SysmemCache.vpc_bv_pos_buf_offset == 0x00bd0000u &&
              kA830SysmemCache.vpc_attr_buf_offset == 0x00b10000u &&
              kA830SysmemCache.vpc_pos_buf_offset == 0x00ab0000u &&
              kA830SysmemCache.color_ccu_offset == 0x009f0000u &&
              kA830SysmemCache.depth_ccu_offset == 0x00870000u,
              "FD830 sysmem carve-outs");
static_assert(kA830GmemCache.vpc_bv_pos_buf_offset == 0x00bd0000u &&
              kA830GmemCache.vpc_attr_buf_offset == 0x00b88000u &&
              kA830GmemCache.vpc_pos_buf_offset == 0x00b64000u &&
              kA830GmemCache.color_ccu_offset == 0x00b4c000u &&
              kA830GmemCache.depth_ccu_offset == 0x009cc000u,
              "FD830 gmem carve-outs");
// GMEM left for tiles below the GMEM-mode carve-outs (the value fd6_calc_gmem_cache_offsets
// returns). The tile planner still uses the smaller A740 budget, which stays clear of them.
inline constexpr uint32_t kA830GmemTileBytes = kA830GmemCache.depth_ccu_offset;

template <chip CHIP>
constexpr const GmemCacheConfig &gmem_cache_config(bool gmem) {
    static_assert(CHIP >= A8XX, "A7XX carve-outs are the gmem_a740.h constants");
    return gmem ? kA830GmemCache : kA830SysmemCache;
}

// A8XX VPC attribute, position and BV position buffer placement for one config, in Turnip's
// emit_vpc_attr_buf<A8XX> order.
inline constexpr uint32_t kVpcGmemBufRegCount = 9u;
template <chip CHIP>
inline std::array<struct fd_reg_pair, kVpcGmemBufRegCount> vpc_gmem_buf_regs(const GmemCacheConfig &c) {
    static_assert(CHIP >= A8XX, "A750 has only the attribute buffer (emit_a750_vpc_attr_buf)");
    return {
        VPC_ATTR_BUF_GMEM_SIZE(CHIP, .vpc_attr_buf_gmem_size = c.vpc_attr_buf_size),
        VPC_ATTR_BUF_GMEM_BASE(CHIP, .vpc_attr_buf_gmem_base = c.vpc_attr_buf_offset),
        PC_ATTR_BUF_GMEM_SIZE(CHIP, .pc_attr_buf_gmem_size = c.vpc_attr_buf_size),
        VPC_POS_BUF_GMEM_SIZE(CHIP, .vpc_pos_buf_gmem_size = c.vpc_pos_buf_size),
        VPC_POS_BUF_GMEM_BASE(CHIP, .vpc_pos_buf_gmem_base = c.vpc_pos_buf_offset),
        PC_POS_BUF_GMEM_SIZE(CHIP, .pc_pos_buf_gmem_size = c.vpc_pos_buf_size),
        VPC_BV_POS_BUF_GMEM_BASE(CHIP, .vpc_bv_pos_buf_gmem_base = c.vpc_bv_pos_buf_offset),
        VPC_BV_POS_BUF_GMEM_SIZE(CHIP, .vpc_bv_pos_buf_gmem_size = c.vpc_bv_pos_buf_size),
        PC_BV_POS_BUF_GMEM_SIZE(CHIP, .pc_bv_pos_buf_gmem_size = c.vpc_bv_pos_buf_size),
    };
}

// RB_CCU_CACHE_CNTL for SYSMEM (gmem = false) or GMEM rendering, Turnip emit_rb_ccu_cntl<CHIP>.
// A7XX: depth CCU FULL at offset 0 plus the caller's colour CCU placement (the A740/A750 values
// stay at the call sites); A8XX: the Adreno 830 carve-outs, with absolute offsets and the depth
// CCU moved out of the tile area too.
template <chip CHIP>
inline struct fd_reg_pair rb_ccu_cache_cntl(bool gmem, uint32_t a7xx_color_offset,
                                            enum a6xx_ccu_cache_size a7xx_color_size) {
    if constexpr (CHIP >= A8XX) {
        (void)a7xx_color_offset;
        (void)a7xx_color_size;
        const GmemCacheConfig &c = gmem_cache_config<CHIP>(gmem);
        return RB_CCU_CACHE_CNTL(CHIP,
                                 .depth_cache_size = c.depth_cache_fraction,
                                 .depth_offset = c.depth_ccu_offset,
                                 .color_cache_size = c.color_cache_fraction,
                                 .color_offset = c.color_ccu_offset, );
    } else {
        (void)gmem;
        return RB_CCU_CACHE_CNTL(CHIP,
                                 .depth_offset_hi = 0,
                                 .color_offset_hi = a7xx_color_offset >> 21u,
                                 .depth_cache_size = CCU_CACHE_SIZE_FULL,
                                 .depth_offset = 0,
                                 .color_cache_size = a7xx_color_size,
                                 .color_offset = a7xx_color_offset & 0x1FFFFFu, );
    }
}

} // namespace nm::pm4
