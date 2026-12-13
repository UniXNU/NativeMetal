/* SPDX-License-Identifier: MIT */
/* Generated/frozen from schema/resource_contract.schema (ABI v1.0). */
#ifndef NATIVE_METAL_RESOURCE_CONTRACT_H
#define NATIVE_METAL_RESOURCE_CONTRACT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Locked Adreno 740 / 750 hardware constants */
#define NM_ADRENO740_CHIP_ID              UINT32_C(0x43050a01)
#define NM_ADRENO750_CHIP_ID              UINT32_C(0x43051401)
#define NM_ADRENO740_GMEM_BASE            UINT64_C(0x0000000001000000)
#define NM_ADRENO740_GMEM_BYTES           UINT32_C(3145728)
#define NM_ADRENO740_VA_START             UINT64_C(0x0000000100000000)
#define NM_ADRENO740_VA_SIZE              UINT64_C(0x0000ffff00000000)
#define NM_ADRENO740_VA_INPUT_BITS        UINT32_C(48)
#define NM_ADRENO740_PA_OUTPUT_BITS       UINT32_C(40)
#define NM_ADRENO740_UCHE_TRAP_BASE       UINT64_C(0x0001fffffffff000)
#define NM_ADRENO740_UBWC_VERSION         UINT32_C(4)
#define NM_ADRENO740_HIGHEST_BANK_BIT     UINT32_C(16)
#define NM_ADRENO740_UBWC_SWIZZLE         UINT32_C(6)
#define NM_ADRENO740_MACROTILE_MODE       UINT32_C(1)
#define NM_ADRENO740_LINEAR_ALIGN_BGRA8   UINT32_C(256)
#define NM_ADRENO740_LINEAR_ALIGN_RGBA16F UINT32_C(512)
#define NM_ADRENO740_PAGE_BYTES           UINT32_C(4096)

#define NM_GOP_SCANOUT_WIDTH              UINT32_C(3048)
#define NM_GOP_SCANOUT_HEIGHT             UINT32_C(2032)
#define NM_GOP_SCANOUT_REFRESH_HZ         UINT32_C(120)
#define NM_GOP_SCANOUT_STRIDE_BYTES       UINT32_C(12192)
#define NM_GOP_SCANOUT_TOTAL_BYTES        UINT32_C(24774144)

/* SM8750 / Adreno 830 (Gen8 a8xx_gen1) hardware constants (Elden A830 delta 79eaf1d, MIT) */
#define NM_ADRENO830_CHIP_ID              UINT32_C(0x44050000)
#define NM_ADRENO830_CHIP_ID_KGSL         UINT32_C(0x44050001)
#define NM_ADRENO830_GMEM_BASE            UINT64_C(0x0000000004000000)
#define NM_ADRENO830_GMEM_BYTES           UINT32_C(12582912)
#define NM_ADRENO830_UCHE_TRAP_BASE       UINT64_C(0x0001fffffffff000)
#define NM_ADRENO830_VA_START_DEFAULT     UINT64_C(0x0000000020000000)
#define NM_ADRENO830_VA_SIZE_DEFAULT      UINT64_C(0x00000003e0000000)
#define NM_ADRENO830_NUM_CCU              UINT32_C(6)
#define NM_ADRENO830_NUM_SLICES           UINT32_C(3)
#define NM_ADRENO830_TILE_ALIGN_W         UINT32_C(96)
#define NM_ADRENO830_TILE_ALIGN_H         UINT32_C(32)
#define NM_ADRENO830_TILE_MAX_W           UINT32_C(16416)
#define NM_ADRENO830_TILE_MAX_H           UINT32_C(16384)
#define NM_ADRENO830_UBWC_VERSION         UINT32_C(5)
#define NM_ADRENO830_HIGHEST_BANK_BIT     UINT32_C(16)
#define NM_ADRENO830_UBWC_SWIZZLE         UINT32_C(6)
#define NM_ADRENO830_MACROTILE_MODE       UINT32_C(1)
#define NM_ADRENO830_PAGE_BYTES           UINT32_C(4096)

/* SM8850 / Adreno 840 (Gen8 a8xx_gen2): Mesa 85fda3b freedreno_devices.py:1306-1325, :1396-1415 and
 * our kernel's GetDeviceInfo answer (mirrors schema/rust/src/resource.rs ADRENO840_*) */
#define NM_ADRENO840_CHIP_ID              UINT32_C(0x44050a31)
#define NM_ADRENO840_GMEM_BASE            UINT64_C(0x0000000004000000)
#define NM_ADRENO840_GMEM_BYTES           UINT32_C(18874368)
#define NM_ADRENO840_GMEM_USABLE_BYTES    UINT32_C(0x00fcc000)
#define NM_ADRENO840_UCHE_TRAP_BASE       UINT64_C(0x0001fffffffff000)
#define NM_ADRENO840_VA_START_DEFAULT     UINT64_C(0x0000000100000000)
#define NM_ADRENO840_VA_SIZE_DEFAULT      UINT64_C(0x0000000100000000)
#define NM_ADRENO840_NUM_CCU              UINT32_C(6)
#define NM_ADRENO840_NUM_SLICES           UINT32_C(3)
#define NM_ADRENO840_TILE_ALIGN_W         UINT32_C(96)
#define NM_ADRENO840_TILE_ALIGN_H         UINT32_C(32)
#define NM_ADRENO840_TILE_MAX_W           UINT32_C(16416)
#define NM_ADRENO840_TILE_MAX_H           UINT32_C(16384)
#define NM_ADRENO840_UBWC_VERSION         UINT32_C(6)
#define NM_ADRENO840_HIGHEST_BANK_BIT     UINT32_C(16)
#define NM_ADRENO840_UBWC_SWIZZLE         UINT32_C(6)
#define NM_ADRENO840_MACROTILE_MODE       UINT32_C(1)
#define NM_ADRENO840_REG_SIZE_VEC4        UINT32_C(128)
#define NM_ADRENO840_PAGE_BYTES           UINT32_C(4096)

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
    NM_FMT_ASTC_4x4_SRGB          = 186,
    NM_FMT_ASTC_5x4_SRGB          = 187,
    NM_FMT_ASTC_5x5_SRGB          = 188,
    NM_FMT_ASTC_6x5_SRGB          = 189,
    NM_FMT_ASTC_6x6_SRGB          = 190,
    NM_FMT_ASTC_8x5_SRGB          = 192,
    NM_FMT_ASTC_8x6_SRGB          = 193,
    NM_FMT_ASTC_8x8_SRGB          = 194,
    NM_FMT_ASTC_10x5_SRGB         = 195,
    NM_FMT_ASTC_10x6_SRGB         = 196,
    NM_FMT_ASTC_10x8_SRGB         = 197,
    NM_FMT_ASTC_10x10_SRGB        = 198,
    NM_FMT_ASTC_12x10_SRGB        = 199,
    NM_FMT_ASTC_12x12_SRGB        = 200,
    NM_FMT_ASTC_4x4_LDR           = 204,
    NM_FMT_ASTC_5x4_LDR           = 205,
    NM_FMT_ASTC_5x5_LDR           = 206,
    NM_FMT_ASTC_6x5_LDR           = 207,
    NM_FMT_ASTC_6x6_LDR           = 208,
    NM_FMT_ASTC_8x5_LDR           = 210,
    NM_FMT_ASTC_8x6_LDR           = 211,
    NM_FMT_ASTC_8x8_LDR           = 212,
    NM_FMT_ASTC_10x5_LDR          = 213,
    NM_FMT_ASTC_10x6_LDR          = 214,
    NM_FMT_ASTC_10x8_LDR          = 215,
    NM_FMT_ASTC_10x10_LDR         = 216,
    NM_FMT_ASTC_12x10_LDR         = 217,
    NM_FMT_ASTC_12x12_LDR         = 218,
    NM_FMT_ASTC_4x4_HDR           = 222,
    NM_FMT_ASTC_5x4_HDR           = 223,
    NM_FMT_ASTC_5x5_HDR           = 224,
    NM_FMT_ASTC_6x5_HDR           = 225,
    NM_FMT_ASTC_6x6_HDR           = 226,
    NM_FMT_ASTC_8x5_HDR           = 228,
    NM_FMT_ASTC_8x6_HDR           = 229,
    NM_FMT_ASTC_8x8_HDR           = 230,
    NM_FMT_ASTC_10x5_HDR          = 231,
    NM_FMT_ASTC_10x6_HDR          = 232,
    NM_FMT_ASTC_10x8_HDR          = 233,
    NM_FMT_ASTC_10x10_HDR         = 234,
    NM_FMT_ASTC_12x10_HDR         = 235,
    NM_FMT_ASTC_12x12_HDR         = 236,
    NM_FMT_GBGR422                = 240,
    NM_FMT_BGRG422                = 241,
    NM_FMT_DEPTH16_UNORM          = 250,
    NM_FMT_DEPTH32_FLOAT          = 252,
    NM_FMT_STENCIL8               = 253,
    NM_FMT_DEPTH24_STENCIL8       = 255,
    NM_FMT_DEPTH32_FLOAT_STENCIL8 = 260,
    NM_FMT_X24S8_UINT             = 262,
    NM_FMT_YCBCR_420V             = 500,
    NM_FMT_YCBCR_420F             = 501,
    NM_FMT_YCBCR_P010             = 502,
    NM_FMT_BGR10_XR_UNORM         = 554,
    NM_FMT_BGR10_XR_SRGB          = 555,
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

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_RESOURCE_CONTRACT_H */
