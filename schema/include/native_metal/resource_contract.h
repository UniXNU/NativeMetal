/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Generated/frozen from schema/resource_contract.schema (ABI v1.0). */
#ifndef NATIVE_METAL_RESOURCE_CONTRACT_H
#define NATIVE_METAL_RESOURCE_CONTRACT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Locked Adreno 740 / 750 / 830 hardware constants */
#define NM_ADRENO740_CHIP_ID              UINT32_C(0x43050a01)
#define NM_ADRENO750_CHIP_ID              UINT32_C(0x43051401)
#define NM_ADRENO830_CHIP_ID              UINT32_C(0x44050001)
#define NM_ADRENO740_GMEM_BASE            UINT64_C(0x0000000001000000)
#define NM_ADRENO740_GMEM_BYTES           UINT32_C(3145728)
#define NM_ADRENO740_GMEM_USABLE_BYTES    UINT32_C(0x002F4000)
#define NM_ADRENO750_GMEM_BASE            UINT64_C(0x0000000001000000)
#define NM_ADRENO750_GMEM_BYTES           UINT32_C(3145728)
#define NM_ADRENO750_GMEM_USABLE_BYTES    UINT32_C(0x002AC000)
#define NM_ADRENO830_GMEM_BASE            UINT64_C(0x0000000004000000)
#define NM_ADRENO830_GMEM_BYTES           UINT32_C(0x00C00000) /* 12 MiB */
#define NM_ADRENO830_GMEM_USABLE_BYTES    UINT32_C(0x009CC000) /* 12 MiB - 6*(32K+48K+24K+16K+256K) */
#define NM_ADRENO740_VA_START             UINT64_C(0x0000000100000000)
#define NM_ADRENO740_VA_SIZE              UINT64_C(0x0000ffff00000000)
#define NM_ADRENO740_VA_INPUT_BITS        UINT32_C(48)
#define NM_ADRENO740_PA_OUTPUT_BITS       UINT32_C(40)
#define NM_ADRENO740_UCHE_TRAP_BASE       UINT64_C(0x0001fffffffff000)
#define NM_ADRENO830_UCHE_TRAP_BASE       UINT64_C(0x0001fffffffff000)
#define NM_ADRENO740_UBWC_VERSION         UINT32_C(4)
#define NM_ADRENO740_HIGHEST_BANK_BIT     UINT32_C(16)
#define NM_ADRENO740_UBWC_SWIZZLE         UINT32_C(6)
#define NM_ADRENO740_MACROTILE_MODE       UINT32_C(1)
#define NM_ADRENO830_UBWC_VERSION         UINT32_C(5)
#define NM_ADRENO830_HIGHEST_BANK_BIT     UINT32_C(16)
#define NM_ADRENO830_UBWC_SWIZZLE         UINT32_C(6)
#define NM_ADRENO830_MACROTILE_MODE       UINT32_C(1)
#define NM_ADRENO830_MIN_ACCESS_LENGTH    UINT32_C(32)
#define NM_ADRENO830_TILE_ALIGN_W         UINT32_C(96)
#define NM_ADRENO830_TILE_ALIGN_H         UINT32_C(32)
#define NM_ADRENO830_TILE_MAX_W           UINT32_C(16416)
#define NM_ADRENO830_TILE_MAX_H           UINT32_C(16384)
#define NM_ADRENO740_LINEAR_ALIGN_BGRA8   UINT32_C(256)
#define NM_ADRENO740_LINEAR_ALIGN_RGBA16F UINT32_C(512)
#define NM_ADRENO740_PAGE_BYTES           UINT32_C(4096)

#define NM_GOP_SCANOUT_WIDTH              UINT32_C(3048)
#define NM_GOP_SCANOUT_HEIGHT             UINT32_C(2032)
#define NM_GOP_SCANOUT_REFRESH_HZ         UINT32_C(120)
#define NM_GOP_SCANOUT_STRIDE_BYTES       UINT32_C(12192)
#define NM_GOP_SCANOUT_TOTAL_BYTES        UINT32_C(24774144)

#define NM_ADRENO830_SCANOUT_WIDTH        UINT32_C(3392)
#define NM_ADRENO830_SCANOUT_HEIGHT       UINT32_C(2400)
#define NM_ADRENO830_SCANOUT_REFRESH_HZ   UINT32_C(120)
#define NM_ADRENO830_SCANOUT_STRIDE_BYTES UINT32_C(13568)
#define NM_ADRENO830_SCANOUT_TOTAL_BYTES  UINT32_C(32563200)
#define NM_ADRENO830_SCANOUT_ROW_ALIGN    UINT32_C(64)

enum NmGpuGen {
    NM_GPU_GEN_UNKNOWN = 0,
    NM_GPU_GEN_A7XX    = 7,
    NM_GPU_GEN_A8XX    = 8,
};

enum NmGpuFeatureFlags {
    NM_GPU_FEAT_GMEM_VPC_ATTR_BUF            = 1u << 0,
    NM_GPU_FEAT_GMEM_VPC_POS_BUF             = 1u << 1,
    NM_GPU_FEAT_CONCURRENT_BINNING           = 1u << 2,
    NM_GPU_FEAT_HW_VSC_DEFAULT               = 1u << 3,
    NM_GPU_FEAT_GENERIC_SYSMEM_CLEAR         = 1u << 4,
    NM_GPU_FEAT_FLUSH_PER_OVERLAP_OVERWRITE  = 1u << 5,
    NM_GPU_FEAT_STRICT_UCHE_CLEAN_BEFORE_INV = 1u << 6,
    NM_GPU_FEAT_LARGE_SYSMEM_CCU             = 1u << 7,
    NM_GPU_FEAT_EARLY_PREAMBLE_DEFAULT       = 1u << 8,
    NM_GPU_FEAT_PREAMBLE_CONSTS_DEFAULT      = 1u << 9,
    NM_GPU_FEAT_NATIVE_MSAA_DEFAULT          = 1u << 10,
    NM_GPU_FEAT_SCHEDULED_PRESENT_DEFAULT    = 1u << 11,
    NM_GPU_FEAT_IOS_FEATURE_SETS_DEFAULT     = 1u << 12,
    NM_GPU_FEAT_SHARED_RT_UBWC_DEFAULT       = 1u << 13,
    NM_GPU_FEAT_TILED63_MIPS_DEFAULT         = 1u << 14,
    NM_GPU_FEAT_SMALL_CS_TILE63_DEFAULT      = 1u << 15,
    NM_GPU_FEAT_REEMIT_CS_CONSTS_ON_BINDLESS = 1u << 16,
    NM_GPU_FEAT_BINNING_VS_DEFAULT           = 1u << 17,
    NM_GPU_FEAT_SHORT_PRESENT_IB             = 1u << 18,
    NM_GPU_FEAT_SCANOUT_UBWC_DIRECT          = 1u << 19,
    NM_GPU_FEAT_CLIENT_LOW_PRIORITY_DEFAULT  = 1u << 20,
    NM_GPU_FEAT_SHARED_RT_IOSURFACE_WC       = 1u << 21,
    NM_GPU_FEAT_DUAL_WAVE_DISPATCH           = 1u << 22,
    NM_GPU_FEAT_PVTMEM_DOUBLE_PER_WAVE       = 1u << 23,
};

enum NmGpuSupportFlags {
    NM_GPU_SUPPORT_PROFILE_KNOWN    = 1u << 0,
    NM_GPU_SUPPORT_AIR_IR3          = 1u << 1,
    NM_GPU_SUPPORT_PM4_EMIT         = 1u << 2,
    NM_GPU_SUPPORT_XNU_SUBMIT       = 1u << 3,
    NM_GPU_SUPPORT_GMEM_PLAN        = 1u << 4,
    NM_GPU_SUPPORT_UBWC_DIRECT      = 1u << 5,
    NM_GPU_SUPPORT_PM4_COMPUTE_BLIT = 1u << 6,
    NM_GPU_SUPPORT_EXECUTION_READY  =
        NM_GPU_SUPPORT_AIR_IR3 | NM_GPU_SUPPORT_PM4_EMIT | NM_GPU_SUPPORT_XNU_SUBMIT,
};

enum NmBackendKind {
    NM_BACKEND_INVALID    = 0,
    NM_BACKEND_LINUX_MSM  = 1,
    NM_BACKEND_XNU_ADRENO = 2,
};

enum NmResourceKind {
    NM_RES_INVALID            = 0,
    NM_RES_BUFFER             = 1,
    NM_RES_TEXTURE_2D         = 2,
    NM_RES_TEXTURE_VIEW       = 3,
    NM_RES_HEAP               = 4,
    NM_RES_EXTERNAL_IOSURFACE = 5,
    NM_RES_EXTERNAL_DMABUF    = 6,
    NM_RES_DESCRIPTOR_POOL    = 7,
    NM_RES_COMMAND_BUFFER_IB  = 8,
    NM_RES_SHADER_BINARY      = 9,
};

enum NmImageLayout {
    NM_LAYOUT_LINEAR         = 0,
    NM_LAYOUT_UBWC_4         = 1,
    NM_LAYOUT_GMEM           = 2,
    NM_LAYOUT_TILED_6_3      = 3,
    NM_LAYOUT_SCANOUT_LINEAR = 4,
};

enum NmCoherencyMode {
    NM_COHERENCY_INVALID                  = 0,
    NM_COHERENCY_NON_COHERENT             = 1,
    NM_COHERENCY_OWNED_COHERENT           = 2,
    NM_COHERENCY_HOST_IMPORT_EXPLICIT_MAINT = 3,
};

enum NmVisibilityFlags {
    NM_VIS_REQUIRES_CPU_CLEAN_BEFORE_GPU      = 1u << 0,
    NM_VIS_REQUIRES_CPU_INVALIDATE_AFTER_GPU  = 1u << 1,
    NM_VIS_GMEM_APPROVED_BY_BACKEND           = 1u << 2,
    NM_VIS_UBWC_APPROVED_BY_BACKEND           = 1u << 3,
    NM_VIS_SCANOUT_COMPATIBLE                 = 1u << 4,
    NM_VIS_EXTERNAL_SHARED                    = 1u << 5,
    NM_VIS_ALIASED_IN_HEAP                    = 1u << 6,
};

enum NmPixelFormat {
    NM_FMT_NONE                   = 0,
    NM_FMT_A8_UNORM               = 1,
    NM_FMT_R8_UNORM               = 10,
    NM_FMT_R8_UNORM_SRGB          = 11,
    NM_FMT_R8_SNORM               = 12,
    NM_FMT_R8_UINT                = 13,
    NM_FMT_R8_SINT                = 14,
    NM_FMT_R16_UNORM              = 20,
    NM_FMT_R16_SNORM              = 22,
    NM_FMT_R16_UINT               = 23,
    NM_FMT_R16_SINT               = 24,
    NM_FMT_R16_FLOAT              = 25,
    NM_FMT_RG8_UNORM              = 30,
    NM_FMT_RG8_UNORM_SRGB         = 31,
    NM_FMT_RG8_SNORM              = 32,
    NM_FMT_RG8_UINT               = 33,
    NM_FMT_RG8_SINT               = 34,
    NM_FMT_B5G6R5_UNORM           = 40,
    NM_FMT_A1BGR5_UNORM           = 41,
    NM_FMT_ABGR4_UNORM            = 42,
    NM_FMT_BGR5A1_UNORM           = 43,
    NM_FMT_R32_UINT               = 53,
    NM_FMT_R32_SINT               = 54,
    NM_FMT_R32_FLOAT              = 55,
    NM_FMT_RG16_UNORM             = 60,
    NM_FMT_RG16_SNORM             = 62,
    NM_FMT_RG16_UINT              = 63,
    NM_FMT_RG16_SINT              = 64,
    NM_FMT_RG16_FLOAT             = 65,
    NM_FMT_RGBA8_UNORM            = 70,
    NM_FMT_RGBA8_UNORM_SRGB       = 71,
    NM_FMT_RGBA8_SNORM            = 72,
    NM_FMT_RGBA8_UINT             = 73,
    NM_FMT_RGBA8_SINT             = 74,
    NM_FMT_BGRA8_UNORM            = 80,
    NM_FMT_BGRA8_UNORM_SRGB       = 81,
    NM_FMT_RGB10A2_UNORM          = 90,
    NM_FMT_RGB10A2_UINT           = 91,
    NM_FMT_RG11B10_FLOAT          = 92,
    NM_FMT_RGB9E5_FLOAT           = 93,
    NM_FMT_BGR10A2_UNORM          = 94,
    NM_FMT_RG32_UINT              = 103,
    NM_FMT_RG32_SINT              = 104,
    NM_FMT_RG32_FLOAT             = 105,
    NM_FMT_RGBA16_UNORM           = 110,
    NM_FMT_RGBA16_SNORM           = 112,
    NM_FMT_RGBA16_UINT            = 113,
    NM_FMT_RGBA16_SINT            = 114,
    NM_FMT_RGBA16_FLOAT           = 115,
    NM_FMT_RGBA32_UINT            = 123,
    NM_FMT_RGBA32_SINT            = 124,
    NM_FMT_RGBA32_FLOAT           = 125,
    NM_FMT_BC1_RGBA               = 130,
    NM_FMT_BC1_RGBA_SRGB          = 131,
    NM_FMT_BC2_RGBA               = 132,
    NM_FMT_BC2_RGBA_SRGB          = 133,
    NM_FMT_BC3_RGBA               = 134,
    NM_FMT_BC3_RGBA_SRGB          = 135,
    NM_FMT_BC4_R_UNORM            = 140,
    NM_FMT_BC4_R_SNORM            = 141,
    NM_FMT_BC5_RG_UNORM           = 142,
    NM_FMT_BC5_RG_SNORM           = 143,
    NM_FMT_BC6H_RGB_FLOAT         = 150,
    NM_FMT_BC6H_RGB_UFLOAT        = 151,
    NM_FMT_BC7_RGBA_UNORM         = 152,
    NM_FMT_BC7_RGBA_UNORM_SRGB    = 153,
    NM_FMT_EAC_R11_UNORM          = 170,
    NM_FMT_EAC_R11_SNORM          = 172,
    NM_FMT_EAC_RG11_UNORM         = 174,
    NM_FMT_EAC_RG11_SNORM         = 176,
    NM_FMT_EAC_RGBA8              = 178,
    NM_FMT_EAC_RGBA8_SRGB         = 179,
    NM_FMT_ETC2_RGB8              = 180,
    NM_FMT_ETC2_RGB8_SRGB         = 181,
    NM_FMT_ETC2_RGB8A1            = 182,
    NM_FMT_ETC2_RGB8A1_SRGB       = 183,
    NM_FMT_ASTC_4X4_SRGB          = 186,
    NM_FMT_ASTC_5X4_SRGB          = 187,
    NM_FMT_ASTC_5X5_SRGB          = 188,
    NM_FMT_ASTC_6X5_SRGB          = 189,
    NM_FMT_ASTC_6X6_SRGB          = 190,
    NM_FMT_ASTC_8X5_SRGB          = 192,
    NM_FMT_ASTC_8X6_SRGB          = 193,
    NM_FMT_ASTC_8X8_SRGB          = 194,
    NM_FMT_ASTC_10X5_SRGB         = 195,
    NM_FMT_ASTC_10X6_SRGB         = 196,
    NM_FMT_ASTC_10X8_SRGB         = 197,
    NM_FMT_ASTC_10X10_SRGB        = 198,
    NM_FMT_ASTC_12X10_SRGB        = 199,
    NM_FMT_ASTC_12X12_SRGB        = 200,
    NM_FMT_ASTC_4X4_LDR           = 204,
    NM_FMT_ASTC_5X4_LDR           = 205,
    NM_FMT_ASTC_5X5_LDR           = 206,
    NM_FMT_ASTC_6X5_LDR           = 207,
    NM_FMT_ASTC_6X6_LDR           = 208,
    NM_FMT_ASTC_8X5_LDR           = 210,
    NM_FMT_ASTC_8X6_LDR           = 211,
    NM_FMT_ASTC_8X8_LDR           = 212,
    NM_FMT_ASTC_10X5_LDR          = 213,
    NM_FMT_ASTC_10X6_LDR          = 214,
    NM_FMT_ASTC_10X8_LDR          = 215,
    NM_FMT_ASTC_10X10_LDR         = 216,
    NM_FMT_ASTC_12X10_LDR         = 217,
    NM_FMT_ASTC_12X12_LDR         = 218,
    NM_FMT_ASTC_4X4_HDR           = 222,
    NM_FMT_ASTC_5X4_HDR           = 223,
    NM_FMT_ASTC_5X5_HDR           = 224,
    NM_FMT_ASTC_6X5_HDR           = 225,
    NM_FMT_ASTC_6X6_HDR           = 226,
    NM_FMT_ASTC_8X5_HDR           = 228,
    NM_FMT_ASTC_8X6_HDR           = 229,
    NM_FMT_ASTC_8X8_HDR           = 230,
    NM_FMT_ASTC_10X5_HDR          = 231,
    NM_FMT_ASTC_10X6_HDR          = 232,
    NM_FMT_ASTC_10X8_HDR          = 233,
    NM_FMT_ASTC_10X10_HDR         = 234,
    NM_FMT_ASTC_12X10_HDR         = 235,
    NM_FMT_ASTC_12X12_HDR         = 236,
    NM_FMT_GBGR422                = 240,
    NM_FMT_BGRG422                = 241,
    NM_FMT_DEPTH16_UNORM          = 250,
    NM_FMT_DEPTH32_FLOAT          = 252,
    NM_FMT_STENCIL8               = 253,
    NM_FMT_DEPTH32_FLOAT_STENCIL8 = 260,
    NM_FMT_YCBCR_420V             = 500,
    NM_FMT_YCBCR_420F             = 501,
    NM_FMT_YCBCR_P010             = 502,
};

typedef struct NmResourceToken {
    uint64_t id;
    uint32_t generation;
    uint16_t kind;
    uint16_t flags;
} NmResourceToken;

typedef struct NmGpuAddress {
    uint64_t va;
    uint64_t address_space_generation;
    uint64_t size_bytes;
    uint32_t align_bytes;
    uint32_t flags;
} NmGpuAddress;

typedef struct NmVisibilityContract {
    uint32_t coherency_mode;
    uint32_t cpu_access_mask;
    uint32_t gpu_access_mask;
    uint32_t capability_flags;
} NmVisibilityContract;

typedef struct NmResourceDescriptor {
    NmResourceToken token;
    NmGpuAddress gpu_addr;
    NmVisibilityContract visibility;
    uint16_t layout;
    uint16_t pixel_format;
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
} NmResourceDescriptor;

typedef struct NmGpuProfile {
    uint32_t chip_id;
    uint32_t gpu_gen;
    uint64_t gmem_base;
    uint64_t uche_trap_base;
    uint32_t gmem_total_bytes;
    uint32_t gmem_usable_bytes;
    uint32_t num_ccu;
    uint32_t num_slices;
    uint32_t tile_align_w;
    uint32_t tile_align_h;
    uint32_t tile_max_w;
    uint32_t tile_max_h;
    uint32_t ubwc_version;
    uint32_t highest_bank_bit;
    uint32_t ubwc_swizzle;
    uint32_t macrotile_mode;
    uint32_t min_access_length;
    uint32_t lrz_active_slots;
    uint32_t lrz_scratch_bytes;
    uint32_t vsc_min_bo_bytes;
    uint32_t scanout_width;
    uint32_t scanout_height;
    uint32_t scanout_refresh_hz;
    uint32_t scanout_row_align;
    uint32_t feature_flags;
    uint32_t support_flags;
} NmGpuProfile;

#if defined(__cplusplus)
#define NM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define NM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define NM_STATIC_ASSERT(cond, msg)
#endif

NM_STATIC_ASSERT(sizeof(NmResourceToken) == 16, "NmResourceToken must be 16 bytes");
NM_STATIC_ASSERT(offsetof(NmResourceToken, id) == 0, "NmResourceToken.id offset");
NM_STATIC_ASSERT(offsetof(NmResourceToken, generation) == 8, "NmResourceToken.generation offset");
NM_STATIC_ASSERT(offsetof(NmResourceToken, kind) == 12, "NmResourceToken.kind offset");
NM_STATIC_ASSERT(offsetof(NmResourceToken, flags) == 14, "NmResourceToken.flags offset");

NM_STATIC_ASSERT(sizeof(NmGpuAddress) == 32, "NmGpuAddress must be 32 bytes");
NM_STATIC_ASSERT(offsetof(NmGpuAddress, va) == 0, "NmGpuAddress.va offset");
NM_STATIC_ASSERT(offsetof(NmGpuAddress, address_space_generation) == 8, "NmGpuAddress.as_gen offset");
NM_STATIC_ASSERT(offsetof(NmGpuAddress, size_bytes) == 16, "NmGpuAddress.size_bytes offset");
NM_STATIC_ASSERT(offsetof(NmGpuAddress, align_bytes) == 24, "NmGpuAddress.align_bytes offset");
NM_STATIC_ASSERT(offsetof(NmGpuAddress, flags) == 28, "NmGpuAddress.flags offset");

NM_STATIC_ASSERT(sizeof(NmVisibilityContract) == 16, "NmVisibilityContract must be 16 bytes");
NM_STATIC_ASSERT(offsetof(NmVisibilityContract, coherency_mode) == 0, "NmVisibilityContract.coherency_mode");
NM_STATIC_ASSERT(offsetof(NmVisibilityContract, cpu_access_mask) == 4, "NmVisibilityContract.cpu_access_mask");
NM_STATIC_ASSERT(offsetof(NmVisibilityContract, gpu_access_mask) == 8, "NmVisibilityContract.gpu_access_mask");
NM_STATIC_ASSERT(offsetof(NmVisibilityContract, capability_flags) == 12, "NmVisibilityContract.capability_flags");

NM_STATIC_ASSERT(sizeof(NmResourceDescriptor) == 80, "NmResourceDescriptor must be 80 bytes");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, token) == 0, "NmResourceDescriptor.token");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, gpu_addr) == 16, "NmResourceDescriptor.gpu_addr");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, visibility) == 48, "NmResourceDescriptor.visibility");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, layout) == 64, "NmResourceDescriptor.layout");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, pixel_format) == 66, "NmResourceDescriptor.pixel_format");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, width) == 68, "NmResourceDescriptor.width");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, height) == 72, "NmResourceDescriptor.height");
NM_STATIC_ASSERT(offsetof(NmResourceDescriptor, stride_bytes) == 76, "NmResourceDescriptor.stride_bytes");

NM_STATIC_ASSERT(sizeof(NmGpuProfile) == 112, "NmGpuProfile must be 112 bytes");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, chip_id) == 0, "NmGpuProfile.chip_id");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, gpu_gen) == 4, "NmGpuProfile.gpu_gen");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, gmem_base) == 8, "NmGpuProfile.gmem_base");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, uche_trap_base) == 16, "NmGpuProfile.uche_trap_base");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, gmem_total_bytes) == 24, "NmGpuProfile.gmem_total_bytes");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, gmem_usable_bytes) == 28, "NmGpuProfile.gmem_usable_bytes");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, num_ccu) == 32, "NmGpuProfile.num_ccu");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, num_slices) == 36, "NmGpuProfile.num_slices");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, tile_align_w) == 40, "NmGpuProfile.tile_align_w");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, tile_align_h) == 44, "NmGpuProfile.tile_align_h");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, tile_max_w) == 48, "NmGpuProfile.tile_max_w");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, tile_max_h) == 52, "NmGpuProfile.tile_max_h");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, ubwc_version) == 56, "NmGpuProfile.ubwc_version");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, highest_bank_bit) == 60, "NmGpuProfile.highest_bank_bit");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, ubwc_swizzle) == 64, "NmGpuProfile.ubwc_swizzle");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, macrotile_mode) == 68, "NmGpuProfile.macrotile_mode");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, min_access_length) == 72, "NmGpuProfile.min_access_length");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, lrz_active_slots) == 76, "NmGpuProfile.lrz_active_slots");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, lrz_scratch_bytes) == 80, "NmGpuProfile.lrz_scratch_bytes");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, vsc_min_bo_bytes) == 84, "NmGpuProfile.vsc_min_bo_bytes");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, scanout_width) == 88, "NmGpuProfile.scanout_width");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, scanout_height) == 92, "NmGpuProfile.scanout_height");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, scanout_refresh_hz) == 96, "NmGpuProfile.scanout_refresh_hz");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, scanout_row_align) == 100, "NmGpuProfile.scanout_row_align");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, feature_flags) == 104, "NmGpuProfile.feature_flags");
NM_STATIC_ASSERT(offsetof(NmGpuProfile, support_flags) == 108, "NmGpuProfile.support_flags");

/* Authoritative GPU profile table (A740, A750, A830).
 * Keep bit-exact parity with `schema/rust/src/resource.rs`. */
static inline const NmGpuProfile *nm_gpu_profile_for_chip(uint32_t chip_id) {
    static const NmGpuProfile kA740 = {
        NM_ADRENO740_CHIP_ID,
        NM_GPU_GEN_A7XX,
        NM_ADRENO740_GMEM_BASE,
        NM_ADRENO740_UCHE_TRAP_BASE,
        NM_ADRENO740_GMEM_BYTES,
        NM_ADRENO740_GMEM_USABLE_BYTES,
        UINT32_C(6),
        UINT32_C(1),
        UINT32_C(96),
        UINT32_C(32),
        UINT32_C(2016),
        UINT32_C(2032),
        NM_ADRENO740_UBWC_VERSION,
        NM_ADRENO740_HIGHEST_BANK_BIT,
        NM_ADRENO740_UBWC_SWIZZLE,
        NM_ADRENO740_MACROTILE_MODE,
        UINT32_C(32),
        UINT32_C(12),
        UINT32_C(6 * 1024 * 1024),
        UINT32_C(0x00602000),
        NM_GOP_SCANOUT_WIDTH,
        NM_GOP_SCANOUT_HEIGHT,
        NM_GOP_SCANOUT_REFRESH_HZ,
        NM_ADRENO740_LINEAR_ALIGN_BGRA8,
        (uint32_t)(NM_GPU_FEAT_SCANOUT_UBWC_DIRECT | NM_GPU_FEAT_SHARED_RT_IOSURFACE_WC),
        (uint32_t)(NM_GPU_SUPPORT_PROFILE_KNOWN | NM_GPU_SUPPORT_AIR_IR3 | NM_GPU_SUPPORT_PM4_EMIT |
                   NM_GPU_SUPPORT_XNU_SUBMIT | NM_GPU_SUPPORT_GMEM_PLAN | NM_GPU_SUPPORT_UBWC_DIRECT |
                   NM_GPU_SUPPORT_PM4_COMPUTE_BLIT),
    };
    static const NmGpuProfile kA750 = {
        NM_ADRENO750_CHIP_ID,
        NM_GPU_GEN_A7XX,
        NM_ADRENO750_GMEM_BASE,
        NM_ADRENO740_UCHE_TRAP_BASE,
        NM_ADRENO750_GMEM_BYTES,
        NM_ADRENO750_GMEM_USABLE_BYTES,
        UINT32_C(6),
        UINT32_C(1),
        UINT32_C(96),
        UINT32_C(32),
        UINT32_C(2016),
        UINT32_C(2032),
        NM_ADRENO740_UBWC_VERSION,
        NM_ADRENO740_HIGHEST_BANK_BIT,
        NM_ADRENO740_UBWC_SWIZZLE,
        NM_ADRENO740_MACROTILE_MODE,
        UINT32_C(32),
        UINT32_C(8),
        UINT32_C(12 * 1024 * 1024),
        UINT32_C(0x02802000),
        NM_GOP_SCANOUT_WIDTH,
        NM_GOP_SCANOUT_HEIGHT,
        NM_GOP_SCANOUT_REFRESH_HZ,
        NM_ADRENO740_LINEAR_ALIGN_BGRA8,
        (uint32_t)(NM_GPU_FEAT_GMEM_VPC_ATTR_BUF | NM_GPU_FEAT_CONCURRENT_BINNING |
                   NM_GPU_FEAT_HW_VSC_DEFAULT | NM_GPU_FEAT_GENERIC_SYSMEM_CLEAR |
                   NM_GPU_FEAT_FLUSH_PER_OVERLAP_OVERWRITE | NM_GPU_FEAT_STRICT_UCHE_CLEAN_BEFORE_INV |
                   NM_GPU_FEAT_LARGE_SYSMEM_CCU | NM_GPU_FEAT_EARLY_PREAMBLE_DEFAULT |
                   NM_GPU_FEAT_PREAMBLE_CONSTS_DEFAULT | NM_GPU_FEAT_NATIVE_MSAA_DEFAULT |
                   NM_GPU_FEAT_SCHEDULED_PRESENT_DEFAULT | NM_GPU_FEAT_IOS_FEATURE_SETS_DEFAULT |
                   NM_GPU_FEAT_SHARED_RT_UBWC_DEFAULT | NM_GPU_FEAT_TILED63_MIPS_DEFAULT |
                   NM_GPU_FEAT_SMALL_CS_TILE63_DEFAULT | NM_GPU_FEAT_REEMIT_CS_CONSTS_ON_BINDLESS |
                   NM_GPU_FEAT_BINNING_VS_DEFAULT | NM_GPU_FEAT_SHORT_PRESENT_IB |
                   NM_GPU_FEAT_SCANOUT_UBWC_DIRECT | NM_GPU_FEAT_CLIENT_LOW_PRIORITY_DEFAULT),
        (uint32_t)(NM_GPU_SUPPORT_PROFILE_KNOWN | NM_GPU_SUPPORT_AIR_IR3 | NM_GPU_SUPPORT_PM4_EMIT |
                   NM_GPU_SUPPORT_XNU_SUBMIT | NM_GPU_SUPPORT_GMEM_PLAN | NM_GPU_SUPPORT_UBWC_DIRECT |
                   NM_GPU_SUPPORT_PM4_COMPUTE_BLIT),
    };
    static const NmGpuProfile kA830 = {
        NM_ADRENO830_CHIP_ID,
        NM_GPU_GEN_A8XX,
        NM_ADRENO830_GMEM_BASE,
        NM_ADRENO830_UCHE_TRAP_BASE,
        NM_ADRENO830_GMEM_BYTES,
        NM_ADRENO830_GMEM_USABLE_BYTES,
        UINT32_C(6),
        UINT32_C(3),
        NM_ADRENO830_TILE_ALIGN_W,
        NM_ADRENO830_TILE_ALIGN_H,
        NM_ADRENO830_TILE_MAX_W,
        NM_ADRENO830_TILE_MAX_H,
        NM_ADRENO830_UBWC_VERSION,
        NM_ADRENO830_HIGHEST_BANK_BIT,
        NM_ADRENO830_UBWC_SWIZZLE,
        NM_ADRENO830_MACROTILE_MODE,
        NM_ADRENO830_MIN_ACCESS_LENGTH,
        UINT32_C(8),
        UINT32_C(12 * 1024 * 1024),
        UINT32_C(0x02802000),
        NM_ADRENO830_SCANOUT_WIDTH,
        NM_ADRENO830_SCANOUT_HEIGHT,
        NM_ADRENO830_SCANOUT_REFRESH_HZ,
        NM_ADRENO830_SCANOUT_ROW_ALIGN,
        (uint32_t)(NM_GPU_FEAT_GMEM_VPC_ATTR_BUF | NM_GPU_FEAT_GMEM_VPC_POS_BUF |
                   NM_GPU_FEAT_CONCURRENT_BINNING | NM_GPU_FEAT_STRICT_UCHE_CLEAN_BEFORE_INV |
                   NM_GPU_FEAT_EARLY_PREAMBLE_DEFAULT | NM_GPU_FEAT_PREAMBLE_CONSTS_DEFAULT |
                   NM_GPU_FEAT_NATIVE_MSAA_DEFAULT | NM_GPU_FEAT_SCHEDULED_PRESENT_DEFAULT |
                   NM_GPU_FEAT_REEMIT_CS_CONSTS_ON_BINDLESS | NM_GPU_FEAT_DUAL_WAVE_DISPATCH |
                   NM_GPU_FEAT_PVTMEM_DOUBLE_PER_WAVE),
        /* Contract 7 (Phase 4): AIR->IR3, Gen8 Compute/2D Blit, Sysmem 3D, 12 MiB GMEM binning,
         * UBWC 5.0 direct surfaces, and Sm8750Gpu XNU submit verified via Mesa 6faf5977 cffdump
         * and live OPD2413 SHA-256 hardware smoke. NM_GPU_FEAT_SCANOUT_UBWC_DIRECT stays OFF
         * until Phase 6 (DPU 12.0 UBWC 5.0 direct scanout). */
        (uint32_t)(NM_GPU_SUPPORT_PROFILE_KNOWN | NM_GPU_SUPPORT_AIR_IR3 |
                   NM_GPU_SUPPORT_PM4_EMIT | NM_GPU_SUPPORT_PM4_COMPUTE_BLIT |
                   NM_GPU_SUPPORT_XNU_SUBMIT | NM_GPU_SUPPORT_GMEM_PLAN |
                   NM_GPU_SUPPORT_UBWC_DIRECT),
    };
    switch (chip_id) {
        case NM_ADRENO740_CHIP_ID:
            return &kA740;
        case NM_ADRENO750_CHIP_ID:
            return &kA750;
        case NM_ADRENO830_CHIP_ID:
            return &kA830;
        default:
            return NULL;
    }
}

static inline const NmGpuProfile *nm_gpu_profile_for_chip_or_default(uint32_t chip_id) {
    const NmGpuProfile *p = nm_gpu_profile_for_chip(chip_id);
    return p ? p : nm_gpu_profile_for_chip(NM_ADRENO740_CHIP_ID);
}

static inline int nm_gpu_profile_has_feature(const NmGpuProfile *p, uint32_t flag) {
    return (p != NULL && (p->feature_flags & flag) == flag) ? 1 : 0;
}

static inline int nm_gpu_profile_supports(const NmGpuProfile *p, uint32_t flag) {
    return (p != NULL && (p->support_flags & flag) == flag) ? 1 : 0;
}

static inline int nm_is_known_adreno_chip(uint32_t chip_id) {
    return nm_gpu_profile_for_chip(chip_id) != NULL ? 1 : 0;
}

static inline int nm_is_supported_adreno_chip(uint32_t chip_id) {
    return nm_gpu_profile_supports(nm_gpu_profile_for_chip(chip_id), NM_GPU_SUPPORT_EXECUTION_READY);
}

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_RESOURCE_CONTRACT_H */
