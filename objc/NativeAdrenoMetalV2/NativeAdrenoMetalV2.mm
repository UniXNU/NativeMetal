// SPDX-License-Identifier: MIT
// NativeAdrenoMetalV2 — Ultra-thin arm64e Objective-C++ Metal plugin for Adreno 740 (0x43050a01).
// Phase 2 Compute + Blit + IOSurface + macOS 27.3 Private SPIs backed by Rust `native-metal-v2-ffi`
// and C++ `pm4-a740` + `compiler-shim`. Strictly ZERO Vulkan / Turnip / legacy translation linkage.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#include <CommonCrypto/CommonDigest.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <errno.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <algorithm>
#include <atomic>
#include <deque>
#include <map>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "NativeMetalV2FFI.h"
#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "../../cpp/pm4-a740/include/pm4_a740/descriptors_a740.h"
#include "../../cpp/pm4-a740/include/pm4_a740/ubwc_a740.h"

#if !defined(NM_V2_NO_AIR_COMPILER) && __has_include("../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h")
#define NM_V2_HAS_AIR_COMPILER 1
#include "../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h"
#if __has_include("../../cpp/air-to-nir/include/air_to_nir/air_cache_cabi.h")
#define NM_V2_HAS_AIR_CACHE 1
#include "../../cpp/air-to-nir/include/air_to_nir/air_cache_cabi.h"
#else
#define NM_V2_HAS_AIR_CACHE 0
#endif
#else
#define NM_V2_HAS_AIR_COMPILER 0
#define NM_V2_HAS_AIR_CACHE 0
#endif

#if NM_V2_HAS_AIR_CACHE
static const char *nm_v2_air_cache_dir(void) {
    static char sCacheDir[1024] = {0};
    static BOOL sCacheEnabled = NO;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *disableEnv = getenv("NATIVE_METAL_DISABLE_DISK_CACHE");
        if (disableEnv && disableEnv[0] == '1') {
            return;
        }
        NSString *dir = nil;
        const char *dirEnv = getenv("NATIVE_METAL_CACHE_DIR");
        const BOOL isExplicitEnv = (dirEnv && dirEnv[0] != '\0');
        if (isExplicitEnv) {
            dir = [NSString stringWithUTF8String:dirEnv];
        } else {
            NSString *tmp = NSTemporaryDirectory();
            if (tmp && tmp.length > 0) {
                dir = [tmp stringByAppendingPathComponent:@"NativeAdrenoMetalV2-air-cache"];
            } else {
                dir = [NSString stringWithFormat:@"/var/tmp/NativeAdrenoMetalV2-air-cache-%u",
                                                 (unsigned)getuid()];
            }
        }
        if (!dir || dir.length == 0) return;
        const char *utf8 = dir.fileSystemRepresentation;
        if (!utf8 || utf8[0] == '\0') return;
        const size_t len = strlen(utf8);
        if (len >= sizeof(sCacheDir)) return;

        BOOL isDir = NO;
        const BOOL exists = [[NSFileManager defaultManager] fileExistsAtPath:dir isDirectory:&isDir];
        if (isExplicitEnv) {
            // #228.4: Accept existing read-only precompiled cache dirs (R_OK | X_OK) without
            // attempting createDirectoryAtPath:; nm_air_compile_cached() serves read-only hits cleanly.
            if (exists) {
                if (!isDir || access(utf8, R_OK | X_OK) != 0) return;
            } else {
                NSError *mkErr = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:dir
                                               withIntermediateDirectories:YES
                                                                attributes:@{NSFilePosixPermissions: @0700}
                                                                     error:&mkErr]) {
                    return;
                }
                if (access(utf8, R_OK | X_OK) != 0) return;
            }
        } else {
            if (!exists) {
                NSError *mkErr = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:dir
                                               withIntermediateDirectories:YES
                                                                attributes:@{NSFilePosixPermissions: @0700}
                                                                     error:&mkErr]) {
                    return;
                }
            } else if (!isDir) {
                return;
            }
            if (access(utf8, W_OK | X_OK) != 0) return;
        }
        memcpy(sCacheDir, utf8, len + 1u);
        sCacheEnabled = YES;
    });
    return sCacheEnabled ? sCacheDir : nullptr;
}
#endif

static inline uint32_t nm_v2_f32_bits(double v) {
    const float f = (float)v;
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static inline BOOL nm_v2_is_depth_stencil_format(uint16_t fmt) {
    return fmt == NM_FMT_DEPTH16_UNORM ||
           fmt == NM_FMT_DEPTH32_FLOAT ||
           fmt == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
           fmt == NM_FMT_STENCIL8;
}

static inline BOOL nm_v2_is_depth_ubwc_format(uint16_t fmt) {
    return fmt == NM_FMT_DEPTH16_UNORM || fmt == NM_FMT_DEPTH32_FLOAT;
}

static inline BOOL nm_v2_is_uint_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_R16_UINT:
        case NM_FMT_R32_UINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA32_UINT:
            return YES;
        default:
            return NO;
    }
}

static inline BOOL nm_v2_is_sint_format(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_SINT:
            return YES;
        default:
            return NO;
    }
}

static inline uint32_t nm_v2_pack_clear_channel(uint16_t fmt, double v) {
    if (nm_v2_is_uint_format(fmt)) {
        if (v <= 0.0) return 0u;
        if (v >= 4294967295.0) return 0xFFFFFFFFu;
        return (uint32_t)v;
    }
    if (nm_v2_is_sint_format(fmt)) {
        if (v <= -2147483648.0) return (uint32_t)INT32_MIN;
        if (v >= 2147483647.0) return (uint32_t)INT32_MAX;
        return (uint32_t)(int32_t)v;
    }
    return nm_v2_f32_bits(v);
}

static inline uint32_t nm_v2_map_load_action(MTLLoadAction action) {
    switch (action) {
        case MTLLoadActionLoad:  return NM_LOAD_ACTION_LOAD;
        case MTLLoadActionClear: return NM_LOAD_ACTION_CLEAR;
        default:                 return NM_LOAD_ACTION_DONT_CARE;
    }
}

static inline BOOL nm_v2_map_store_action(MTLStoreAction action, uint32_t *out) {
    switch (action) {
        case MTLStoreActionDontCare:
            *out = NM_STORE_ACTION_DONT_CARE;
            return YES;
        case MTLStoreActionStore:
            *out = NM_STORE_ACTION_STORE;
            return YES;
        case MTLStoreActionMultisampleResolve:
            *out = NM_STORE_ACTION_MULTISAMPLE_RESOLVE;
            return YES;
        case MTLStoreActionStoreAndMultisampleResolve:
            *out = NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
            return YES;
        default:
            // Contract 7: reject unknown/unsupported store actions honestly.
            return NO;
    }
}

static inline BOOL nm_v2_map_prim_type(MTLPrimitiveType pt, uint32_t *out) {
    switch (pt) {
        case MTLPrimitiveTypePoint:         *out = NM_PRIM_POINT_LIST; return YES;
        case MTLPrimitiveTypeLine:          *out = NM_PRIM_LINE_LIST; return YES;
        case MTLPrimitiveTypeLineStrip:     *out = NM_PRIM_LINE_STRIP; return YES;
        case MTLPrimitiveTypeTriangle:      *out = NM_PRIM_TRIANGLE_LIST; return YES;
        case MTLPrimitiveTypeTriangleStrip: *out = NM_PRIM_TRIANGLE_STRIP; return YES;
        default:                            return NO;
    }
}

static inline uint32_t nm_v2_map_cull_mode(MTLCullMode mode) {
    switch (mode) {
        case MTLCullModeFront: return NM_CULL_FRONT;
        case MTLCullModeBack:  return NM_CULL_BACK;
        default:               return NM_CULL_NONE;
    }
}

static inline uint32_t nm_v2_map_compare_func(MTLCompareFunction fn) {
    switch (fn) {
        case MTLCompareFunctionNever:        return NM_COMPARE_NEVER;
        case MTLCompareFunctionLess:         return NM_COMPARE_LESS;
        case MTLCompareFunctionEqual:        return NM_COMPARE_EQUAL;
        case MTLCompareFunctionLessEqual:    return NM_COMPARE_LESS_EQUAL;
        case MTLCompareFunctionGreater:      return NM_COMPARE_GREATER;
        case MTLCompareFunctionNotEqual:     return NM_COMPARE_NOT_EQUAL;
        case MTLCompareFunctionGreaterEqual: return NM_COMPARE_GREATER_EQUAL;
        default:                             return NM_COMPARE_ALWAYS;
    }
}

static inline uint32_t nm_v2_map_blend_factor(MTLBlendFactor f) {
    switch (f) {
        case MTLBlendFactorZero:                     return NM_BLEND_ZERO;
        case MTLBlendFactorOne:                      return NM_BLEND_ONE;
        case MTLBlendFactorSourceColor:              return NM_BLEND_SRC_COLOR;
        case MTLBlendFactorOneMinusSourceColor:      return NM_BLEND_ONE_MINUS_SRC_COLOR;
        case MTLBlendFactorSourceAlpha:              return NM_BLEND_SRC_ALPHA;
        case MTLBlendFactorOneMinusSourceAlpha:      return NM_BLEND_ONE_MINUS_SRC_ALPHA;
        case MTLBlendFactorDestinationColor:         return NM_BLEND_DST_COLOR;
        case MTLBlendFactorOneMinusDestinationColor: return NM_BLEND_ONE_MINUS_DST_COLOR;
        case MTLBlendFactorDestinationAlpha:         return NM_BLEND_DST_ALPHA;
        case MTLBlendFactorOneMinusDestinationAlpha: return NM_BLEND_ONE_MINUS_DST_ALPHA;
        case MTLBlendFactorSourceAlphaSaturated:     return NM_BLEND_SRC_ALPHA_SATURATED;
        case MTLBlendFactorBlendColor:               return NM_BLEND_BLEND_COLOR;
        case MTLBlendFactorOneMinusBlendColor:       return NM_BLEND_ONE_MINUS_BLEND_COLOR;
        case MTLBlendFactorBlendAlpha:               return NM_BLEND_BLEND_ALPHA;
        case MTLBlendFactorOneMinusBlendAlpha:       return NM_BLEND_ONE_MINUS_BLEND_ALPHA;
        case MTLBlendFactorSource1Color:             return NM_BLEND_SRC1_COLOR;
        case MTLBlendFactorOneMinusSource1Color:     return NM_BLEND_ONE_MINUS_SRC1_COLOR;
        case MTLBlendFactorSource1Alpha:             return NM_BLEND_SRC1_ALPHA;
        case MTLBlendFactorOneMinusSource1Alpha:     return NM_BLEND_ONE_MINUS_SRC1_ALPHA;
        default:                                     return NM_BLEND_ONE;
    }
}

static inline uint32_t nm_v2_map_blend_op(MTLBlendOperation op) {
    switch (op) {
        case MTLBlendOperationSubtract:        return NM_BLEND_OP_SUBTRACT;
        case MTLBlendOperationReverseSubtract: return NM_BLEND_OP_REVERSE_SUBTRACT;
        case MTLBlendOperationMin:             return NM_BLEND_OP_MIN;
        case MTLBlendOperationMax:             return NM_BLEND_OP_MAX;
        default:                               return NM_BLEND_OP_ADD;
    }
}

static inline uint32_t nm_v2_map_vertex_format(MTLVertexFormat fmt) {
    switch (fmt) {
        case MTLVertexFormatFloat:                 return NM_VTX_FMT_FLOAT;
        case MTLVertexFormatFloat2:                return NM_VTX_FMT_FLOAT2;
        case MTLVertexFormatFloat3:                return NM_VTX_FMT_FLOAT3;
        case MTLVertexFormatFloat4:                return NM_VTX_FMT_FLOAT4;
        case MTLVertexFormatUChar:                 return NM_VTX_FMT_UCHAR;
        case MTLVertexFormatUCharNormalized:       return NM_VTX_FMT_UCHAR_NORM;
        case MTLVertexFormatUChar2:                return NM_VTX_FMT_UCHAR2;
        case MTLVertexFormatUChar2Normalized:      return NM_VTX_FMT_UCHAR2_NORM;
        case MTLVertexFormatUChar3:                return NM_VTX_FMT_UCHAR3;
        case MTLVertexFormatUChar3Normalized:      return NM_VTX_FMT_UCHAR3_NORM;
        case MTLVertexFormatUChar4:                return NM_VTX_FMT_UCHAR4;
        case MTLVertexFormatUChar4Normalized:      return NM_VTX_FMT_UCHAR4_NORM;
        case MTLVertexFormatUChar4Normalized_BGRA: return NM_VTX_FMT_UCHAR4_NORM_BGRA;
        case MTLVertexFormatChar:                  return NM_VTX_FMT_CHAR;
        case MTLVertexFormatCharNormalized:        return NM_VTX_FMT_CHAR_NORM;
        case MTLVertexFormatChar2:                 return NM_VTX_FMT_CHAR2;
        case MTLVertexFormatChar2Normalized:       return NM_VTX_FMT_CHAR2_NORM;
        case MTLVertexFormatChar3:                 return NM_VTX_FMT_CHAR3;
        case MTLVertexFormatChar3Normalized:       return NM_VTX_FMT_CHAR3_NORM;
        case MTLVertexFormatChar4:                 return NM_VTX_FMT_CHAR4;
        case MTLVertexFormatChar4Normalized:       return NM_VTX_FMT_CHAR4_NORM;
        case MTLVertexFormatUShort:                return NM_VTX_FMT_USHORT;
        case MTLVertexFormatUShortNormalized:      return NM_VTX_FMT_USHORT_NORM;
        case MTLVertexFormatUShort2:               return NM_VTX_FMT_USHORT2;
        case MTLVertexFormatUShort2Normalized:     return NM_VTX_FMT_USHORT2_NORM;
        case MTLVertexFormatUShort3:               return NM_VTX_FMT_USHORT3;
        case MTLVertexFormatUShort3Normalized:     return NM_VTX_FMT_USHORT3_NORM;
        case MTLVertexFormatUShort4:               return NM_VTX_FMT_USHORT4;
        case MTLVertexFormatUShort4Normalized:     return NM_VTX_FMT_USHORT4_NORM;
        case MTLVertexFormatShort:                 return NM_VTX_FMT_SHORT;
        case MTLVertexFormatShortNormalized:       return NM_VTX_FMT_SHORT_NORM;
        case MTLVertexFormatShort2:                return NM_VTX_FMT_SHORT2;
        case MTLVertexFormatShort2Normalized:      return NM_VTX_FMT_SHORT2_NORM;
        case MTLVertexFormatShort3:                return NM_VTX_FMT_SHORT3;
        case MTLVertexFormatShort3Normalized:      return NM_VTX_FMT_SHORT3_NORM;
        case MTLVertexFormatShort4:                return NM_VTX_FMT_SHORT4;
        case MTLVertexFormatShort4Normalized:      return NM_VTX_FMT_SHORT4_NORM;
        case MTLVertexFormatHalf:                  return NM_VTX_FMT_HALF;
        case MTLVertexFormatHalf2:                 return NM_VTX_FMT_HALF2;
        case MTLVertexFormatHalf3:                 return NM_VTX_FMT_HALF3;
        case MTLVertexFormatHalf4:                 return NM_VTX_FMT_HALF4;
        case MTLVertexFormatInt:                   return NM_VTX_FMT_INT;
        case MTLVertexFormatInt2:                  return NM_VTX_FMT_INT2;
        case MTLVertexFormatInt3:                  return NM_VTX_FMT_INT3;
        case MTLVertexFormatInt4:                  return NM_VTX_FMT_INT4;
        case MTLVertexFormatUInt:                  return NM_VTX_FMT_UINT;
        case MTLVertexFormatUInt2:                 return NM_VTX_FMT_UINT2;
        case MTLVertexFormatUInt3:                 return NM_VTX_FMT_UINT3;
        case MTLVertexFormatUInt4:                 return NM_VTX_FMT_UINT4;
        case MTLVertexFormatUInt1010102Normalized: return NM_VTX_FMT_UINT1010102_NORM;
        case MTLVertexFormatInt1010102Normalized:  return NM_VTX_FMT_INT1010102_NORM;
        default:                                   return NM_VTX_FMT_NONE;
    }
}

static inline uint32_t nm_v2_map_color_write_mask(MTLColorWriteMask mask) {
    uint32_t out = 0;
    if (mask & MTLColorWriteMaskRed)   out |= 1u << 0;
    if (mask & MTLColorWriteMaskGreen) out |= 1u << 1;
    if (mask & MTLColorWriteMaskBlue)  out |= 1u << 2;
    if (mask & MTLColorWriteMaskAlpha) out |= 1u << 3;
    return out;
}

static inline uint32_t nm_v2_map_stencil_op(MTLStencilOperation op) {
    switch (op) {
        case MTLStencilOperationZero:           return 1u;
        case MTLStencilOperationReplace:        return 2u;
        case MTLStencilOperationIncrementClamp: return 3u;
        case MTLStencilOperationDecrementClamp: return 4u;
        case MTLStencilOperationInvert:         return 5u;
        case MTLStencilOperationIncrementWrap:  return 6u;
        case MTLStencilOperationDecrementWrap:  return 7u;
        default:                                return 0u; // STENCIL_KEEP
    }
}

static inline uint32_t nm_v2_pack_stencil_word(MTLStencilDescriptor *sd) {
    if (!sd) return 0u;
    const uint32_t cmp = nm_v2_map_compare_func(sd.stencilCompareFunction) & 0x7u;
    const uint32_t fail = nm_v2_map_stencil_op(sd.stencilFailureOperation) & 0x7u;
    const uint32_t zpass = nm_v2_map_stencil_op(sd.depthStencilPassOperation) & 0x7u;
    const uint32_t zfail = nm_v2_map_stencil_op(sd.depthFailureOperation) & 0x7u;
    return (1u << 16) | cmp | (fail << 4) | (zpass << 8) | (zfail << 12);
}

static inline uint32_t nm_v2_map_tex_type(MTLTextureType tt) {
    switch (tt) {
        case MTLTextureType1D:
        case MTLTextureType1DArray:         return NM_A740_TEX_1D;
        case MTLTextureType2DArray:
        case MTLTextureType2DMultisampleArray: return NM_A740_TEX_2D_ARRAY;
        case MTLTextureType2DMultisample:   return NM_A740_TEX_2D_MS;
        case MTLTextureTypeCube:
        case MTLTextureTypeCubeArray:       return NM_A740_TEX_CUBE;
        case MTLTextureType3D:              return NM_A740_TEX_3D;
        case MTLTextureTypeTextureBuffer:   return NM_A740_TEX_BUFFER;
        default:                            return NM_A740_TEX_2D;
    }
}

static inline uint32_t nm_v2_map_sampler_addr(MTLSamplerAddressMode m) {
    switch (m) {
        case MTLSamplerAddressModeRepeat:            return NM_A740_ADDR_REPEAT;
        case MTLSamplerAddressModeMirrorRepeat:      return NM_A740_ADDR_MIRROR_REPEAT;
        case MTLSamplerAddressModeClampToBorderColor:
        case MTLSamplerAddressModeClampToZero:       return NM_A740_ADDR_CLAMP_TO_BORDER;
        case MTLSamplerAddressModeMirrorClampToEdge: return NM_A740_ADDR_MIRROR_CLAMP;
        default:                                     return NM_A740_ADDR_CLAMP_TO_EDGE;
    }
}

static inline uint32_t nm_v2_map_sampler_border(MTLSamplerBorderColor bc) {
    switch (bc) {
        case MTLSamplerBorderColorOpaqueBlack: return NM_A740_BORDER_OPAQUE_BLACK;
        case MTLSamplerBorderColorOpaqueWhite: return NM_A740_BORDER_OPAQUE_WHITE;
        default:                               return NM_A740_BORDER_TRANSPARENT_BLACK;
    }
}

static inline uint8_t nm_v2_map_tex_swizzle(MTLTextureSwizzle sw, uint8_t defaultSwiz) {
    switch (sw) {
        case MTLTextureSwizzleZero:  return NM_A740_SWIZ_ZERO;
        case MTLTextureSwizzleOne:   return NM_A740_SWIZ_ONE;
        case MTLTextureSwizzleRed:   return NM_A740_SWIZ_RED;
        case MTLTextureSwizzleGreen: return NM_A740_SWIZ_GREEN;
        case MTLTextureSwizzleBlue:  return NM_A740_SWIZ_BLUE;
        case MTLTextureSwizzleAlpha: return NM_A740_SWIZ_ALPHA;
        default:                     return defaultSwiz;
    }
}

static inline MTLTextureSwizzle nm_v2_unmap_tex_swizzle(uint8_t sw, MTLTextureSwizzle defaultSwiz) {
    switch (sw) {
        case NM_A740_SWIZ_ZERO:  return MTLTextureSwizzleZero;
        case NM_A740_SWIZ_ONE:   return MTLTextureSwizzleOne;
        case NM_A740_SWIZ_RED:   return MTLTextureSwizzleRed;
        case NM_A740_SWIZ_GREEN: return MTLTextureSwizzleGreen;
        case NM_A740_SWIZ_BLUE:  return MTLTextureSwizzleBlue;
        case NM_A740_SWIZ_ALPHA: return MTLTextureSwizzleAlpha;
        default:                 return defaultSwiz;
    }
}

static inline uint8_t nm_v2_compose_tex_swizzle(uint8_t childSwiz, const uint8_t parentSwiz[4]) {
    switch (childSwiz) {
        case NM_A740_SWIZ_RED:   return parentSwiz[0];
        case NM_A740_SWIZ_GREEN: return parentSwiz[1];
        case NM_A740_SWIZ_BLUE:  return parentSwiz[2];
        case NM_A740_SWIZ_ALPHA: return parentSwiz[3];
        default:                 return childSwiz;
    }
}

static inline void nm_v2_init_swizzle_from_channels(MTLTextureSwizzleChannels ch, uint8_t out[4]) {
    out[0] = nm_v2_map_tex_swizzle(ch.red, NM_A740_SWIZ_RED);
    out[1] = nm_v2_map_tex_swizzle(ch.green, NM_A740_SWIZ_GREEN);
    out[2] = nm_v2_map_tex_swizzle(ch.blue, NM_A740_SWIZ_BLUE);
    out[3] = nm_v2_map_tex_swizzle(ch.alpha, NM_A740_SWIZ_ALPHA);
}

static inline NSUInteger nm_v2_total_slices_for_desc(MTLTextureDescriptor *desc) {
    if (!desc) return 1;
    const NSUInteger arr = desc.arrayLength ? desc.arrayLength : 1;
    const NSUInteger faces =
        (desc.textureType == MTLTextureTypeCube || desc.textureType == MTLTextureTypeCubeArray) ? 6 : 1;
    return arr * faces;
}

static inline NSString *nm_v2_hex16(const uint8_t digest[16]) {
    char buf[33];
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) {
        buf[i * 2] = kHex[(digest[i] >> 4) & 0xFu];
        buf[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    buf[32] = '\0';
    return [NSString stringWithUTF8String:buf];
}

// Bounded (<= 64 KiB) lock-safe runtime diagnostic log (#354) persisted to
// /private/var/tmp/NativeAdrenoMetal.cache/runtime-stderr.log (or NATIVE_METAL_DIAG_LOG).
static void nm_v2_diag_logf(const char *fmt, ...) {
    static std::atomic<uint32_t> sBytesWritten{0};
    static std::atomic<bool> sFileDenied{false};
    static constexpr uint32_t kMaxDiagBytes = 65536u;
    if (!fmt || sBytesWritten.load(std::memory_order_relaxed) >= kMaxDiagBytes) return;

    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    if (n <= 0) return;

    char line[1152];
    const int ln = snprintf(line, sizeof(line), "[NM-V2 pid=%d] %s\n", (int)getpid(), msg);
    if (ln <= 0) return;
    const size_t len = (size_t)ln < sizeof(line) ? (size_t)ln : (sizeof(line) - 1u);

    fputs(line, stderr);
    const uint32_t prev = sBytesWritten.fetch_add((uint32_t)len, std::memory_order_relaxed);
    if (prev >= kMaxDiagBytes || sFileDenied.load(std::memory_order_relaxed)) return;

    const char *logPath = getenv("NATIVE_METAL_DIAG_LOG");
    if (!logPath || logPath[0] == '\0') {
        logPath = "/private/var/tmp/NativeAdrenoMetal.cache/runtime-stderr.log";
    }
    struct stat stBuf{};
    if (stat(logPath, &stBuf) == 0 && stBuf.st_size >= (off_t)(4u * kMaxDiagBytes)) {
        return;
    }
    FILE *fp = fopen(logPath, "a");
    if (fp) {
        (void)fchmod(fileno(fp), 0666);
        (void)fwrite(line, 1, len, fp);
        fclose(fp);
    } else if (errno == EPERM || errno == EACCES || errno == EROFS) {
        // Sandboxed daemons (e.g. iconservicesagent) cannot write /private/var/tmp: stop after 1 deny.
        sFileDenied.store(true, std::memory_order_relaxed);
    }
}

static const char *nm_v2_fetch_dev_err(NmV2Device *dev, char *buf, size_t bufLen) {
    if (!buf || bufLen == 0) return "";
    buf[0] = '\0';
    if (dev) {
        (void)nm_v2_device_copy_last_error(dev, buf, (uint32_t)bufLen);
    }
    return buf;
}

// Mesa tu_shader.cc:2867-2898 / freedreno_devices.py:1078-1087 exact Adreno 740 (0x43050a01)
// PVT_MEM sizing: 6 SP cores (num_ccu=6), 4096 fibers/SP (128 * 2 * 16).
static inline BOOL nm_v2_compute_a740_pvtmem_layout(uint32_t rawBytes,
                                                    uint32_t *outPerItem,
                                                    uint32_t *outPerSp,
                                                    uint64_t *outTotalBo) {
    if (rawBytes == 0u) {
        if (outPerItem) *outPerItem = 0u;
        if (outPerSp) *outPerSp = 0u;
        if (outTotalBo) *outTotalBo = 0ULL;
        return YES;
    }
    uint32_t aligned = (rawBytes + 511u) & ~511u;
    // Round up to power-of-two per Mesa `util_next_power_of_two(ALIGN(sz, 512))`.
    uint32_t perItem = 512u;
    while (perItem < aligned && perItem < (0xFFu << 9u)) {
        perItem <<= 1u;
    }
    if (perItem < aligned || (perItem & 0x1FFu) != 0u || (perItem >> 9u) > 0xFFu) {
        return NO;
    }
    const uint64_t perSp64 = (((uint64_t)perItem * 4096ULL) + 4095ULL) & ~4095ULL;
    if (perSp64 == 0ULL || perSp64 > UINT32_MAX ||
        (perSp64 >> 12u) > 0x3FFFFULL || (perSp64 >> 11u) > 0x7FFFFULL) {
        return NO;
    }
    const uint32_t perSp = (uint32_t)perSp64;
    const uint64_t totalBo = 6ULL * (uint64_t)perSp; // A740 num_sp_cores = 6
    if (outPerItem) *outPerItem = perItem;
    if (outPerSp) *outPerSp = perSp;
    if (outTotalBo) *outTotalBo = totalBo;
    return YES;
}

// D1-P0.4: Lightweight ref-counted owner of the Rust `NmV2Device *` and IOKit service port.
// Held strongly by NMV2DeviceState AND by all GPU resource / PSO / event objects so surviving
// resources NEVER UAF if MTLDevice deallocates first — without creating any retain cycle with
// NMV2DeviceState._pipelineCache!
@interface NMV2BackendBox : NSObject {
@public
    io_service_t _acceleratorPort;
    NmV2Device *_dev;
    // Pure C IOSurfaceRef handles (guaranteed back-pointer-FREE — NEVER store ObjC objects or
    // caller blocks here so no retain cycle can ever pin the kernel connection!).
    std::vector<IOSurfaceRef> _deferredIoSurfaces;
}
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
- (void)_deferIoSurfaceReleaseUntilDeviceClose:(IOSurfaceRef)surf;
@end

@implementation NMV2BackendBox
- (instancetype)initWithAcceleratorPort:(io_service_t)port {
    self = [super init];
    if (!self || !port) return nil;
    IOObjectRetain(port);
    _acceleratorPort = port;
    if (nm_v2_device_create((uint32_t)port, &_dev) != NM_V2_OK || !_dev) {
        IOObjectRelease(_acceleratorPort);
        _acceleratorPort = 0;
        return nil;
    }
    return self;
}
- (void)_deferIoSurfaceReleaseUntilDeviceClose:(IOSurfaceRef)surf {
    if (!surf) return;
    @synchronized(self) {
        _deferredIoSurfaces.push_back(surf);
    }
}
- (void)dealloc {
    // Destroy kernel connection FIRST so UniXNU `releaseAll()` drains jobs, unmaps all BOs,
    // and calls `imported_->complete()` (unwiring pages) BEFORE releasing any deferred IOSurfaces!
    if (_dev) {
        nm_v2_device_destroy(_dev);
        _dev = nullptr;
    }
    for (IOSurfaceRef surf : _deferredIoSurfaces) {
        if (surf) CFRelease(surf);
    }
    _deferredIoSurfaces.clear();
    if (_acceleratorPort) {
        IOObjectRelease(_acceleratorPort);
        _acceleratorPort = 0;
    }
}
@end

// Allocate a transient GPU buffer BO for inline set*Bytes or bindless tables, retained on cmdBuf
// so fence-retired recycling (or deferred destruction on error/uncommitted CB) never aliases live GPU reads.
@interface NMV2TransientBO : NSObject {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NmV2ResourceInfo _res;
    BOOL _poolEligible;
    BOOL _checkedOut;
    BOOL _isStandaloneWritable;
    uint64_t _poolEpoch;
    size_t _highWaterBytes;
}
@end

// Private IOGPU discovery base class resolved from IOGPU.framework at link time.
// macOS +[IOGPUMetalDevice registerAcceleratorService:] requires MetalPluginClassName to
// subclass IOGPUMetalDevice, while the returned device itself is a dynamically subclassed
// _MTLDevice so -[IOGPUMetalDevice dealloc] never tears down uninitialized _deviceRef (#179.4).
@interface IOGPUMetalDevice : NSObject
@end

static NSString *const kNMV2ErrorDomain = @"org.blu-sharky.NativeAdrenoMetalV2";
static char kNMV2DeviceStateKey = 0;

static NSError *nm_make_error(NSInteger code, NSString *msg) {
    return [NSError errorWithDomain:kNMV2ErrorDomain
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"NativeAdrenoMetalV2 error"}];
}

// Check sibling `NativeAdrenoMetal.publish` marker beside the bundle (Link Contract §1.2).
static BOOL nm_check_publish_marker(void) {
    Dl_info info{};
    if (!dladdr((const void *)&nm_check_publish_marker, &info) || !info.dli_fname) {
        return YES;
    }
    NSString *exePath = [NSString stringWithUTF8String:info.dli_fname];
    // .../GPUBundles/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal
    NSString *bundleDir = [[[exePath stringByDeletingLastPathComponent]
        stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
    NSString *gpuBundlesDir = [bundleDir stringByDeletingLastPathComponent];
    NSString *marker = [gpuBundlesDir stringByAppendingPathComponent:@"NativeAdrenoMetal.publish"];
    if (access(marker.fileSystemRepresentation, F_OK) == 0) {
        return YES;
    }
    // Also honor explicit env override for standalone CLI harness testing on macOS.
    const char *env = getenv("NATIVE_ADRENO_METAL_FORCE_PUBLISH");
    return (env && env[0] == '1') ? YES : NO;
}

// Strict Phase 5 `import ro` allowlist: ONLY map imported IOSurface textures GPU read-only
// when caller explicitly declares read/view-only usage (never Unknown=0, RenderTarget,
// ShaderWrite, ShaderAtomic, or unfamiliar SPI bits).
static inline BOOL nm_v2_is_strict_ro_texture_usage(MTLTextureUsage usage) {
    const MTLTextureUsage kAllowedRo = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    return (usage != MTLTextureUsageUnknown) && ((usage & ~kAllowedRo) == 0);
}

static inline uint64_t nm_v2_uptime_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline BOOL nm_v2_iosurface_is_non_volatile(IOSurfaceRef surf) {
    if (!surf) return NO;
    uint32_t state = kIOSurfacePurgeableEmpty;
    const kern_return_t kr = IOSurfaceSetPurgeable(surf, kIOSurfacePurgeableKeepCurrent, &state);
    return (kr == kIOReturnSuccess && state == kIOSurfacePurgeableNonVolatile);
}

typedef NS_ENUM(uint8_t, NMV2IoSurfaceRootState) {
    NMV2IoSurfaceRootStateImporting = 0,     // Reservation while BO_IMPORT+BO_MAP runs outside lock
    NMV2IoSurfaceRootStateActive = 1,        // _refCount > 0
    NMV2IoSurfaceRootStateIdle = 2,          // _refCount == 0, cached coherent RO root in LRU
    NMV2IoSurfaceRootStateDestroying = 3,    // BO_FREE in progress or deferred in metal-plan
    NMV2IoSurfaceRootStateDestroyFailed = 4, // Kernel BO_FREE failed; retained for retry
};

// Refcounted root BO for imported IOSurfaces with bounded short-TTL idle LRU cache for
// hardware-coherent `import ro` mappings (eliminating per-frame WindowServer BO_IMPORT/BO_MAP/
// BO_UNMAP churn while keeping `import rw` unpinned at refCount==0 so kernel `publishMapped()`
// never grows, and holding CFRetain(iosurface) strictly until confirmed kernel BO_FREE to prevent
// IOSurfaceID/VA recycling and int-233/234 vm_deallocate hangs without touching IOSurfaceIsInUse).
@interface NMV2IoSurfaceRoot : NSObject {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NmV2ResourceInfo _res;
    IOSurfaceRef _iosurface;
    uint64_t _pageAlignedBase;
    uint64_t _totalPinBytes;
    uint64_t _idleSinceNs;
    uint64_t _cacheEpoch;
    uint32_t _iosurfaceId;
    uint16_t _fmt;
    uint32_t _width;
    uint32_t _height;
    uint32_t _strideBytes;
    uint32_t _gpuAccessMask; // 1 = RO (import ro coherent), 3 = RW (import rw)
    uint32_t _refCount;
    NMV2IoSurfaceRootState _state;
    BOOL _chargedToIdleBudget;
    BOOL _destroyInFlight;
    BOOL _isNoCopyReservation;
}
@end

@implementation NMV2IoSurfaceRoot
- (void)dealloc {
    uint32_t destroyStatus = NM_V2_DESTROY_FREED;
    if (_res.token_id != 0) {
        NmV2Device *dev = _backendBox ? _backendBox->_dev : nullptr;
        if (dev) {
            nm_v2_resource_destroy_ex(dev, _res.token_id, _res.token_generation,
                                      _res.token_kind, _res.token_flags, &destroyStatus);
        }
        _res.token_id = 0;
    }
    if (_iosurface) {
        if (destroyStatus == NM_V2_DESTROY_FREED || !_backendBox) {
            CFRelease(_iosurface);
        } else {
            [_backendBox _deferIoSurfaceReleaseUntilDeviceClose:_iosurface];
        }
        _iosurface = nullptr;
    }
}
@end

// ============================================================================
// Device Backing State (retained via associated object on dynamic _MTLDevice)
// ============================================================================
@interface NMV2DeviceState : NSObject {
@public
    NMV2BackendBox *_backendBox;
    io_service_t _acceleratorPort;
    id _acceleratorService;
    __weak id _deviceWrapper;
    NmV2Device *_dev;
    NmV2DeviceInfo _devInfo;
    uint64_t _registryID;
    dispatch_queue_t _completionQueue;
    dispatch_queue_t _ioSurfaceMaintQueue;
    dispatch_source_t _ioSurfaceSweepTimer;
    dispatch_source_t _ioSurfaceMemPressureSource;
    NSObject *_ioSurfaceTimerLock;
    NSMutableDictionary<NSString *, id> *_pipelineCache;
    NMV2TransientBO *_wavePvtMemBO;
    NMV2TransientBO *_fiberPvtMemBO;
    NSMutableArray *_timedOutRetained;
    NSMutableArray<NMV2TransientBO *> *_transientBoPool;
    uint64_t _transientBoPoolBytes;
    uint64_t _transientBoPoolEpoch;
    NSCondition *_ioSurfaceRootCond;
    NSMutableArray<NMV2IoSurfaceRoot *> *_liveIoSurfaceRoots;
    NSMutableArray<NMV2IoSurfaceRoot *> *_idleIoSurfaceLru;
    NSMutableArray<NMV2IoSurfaceRoot *> *_pendingDestroyIoSurfaceRoots;
    uint64_t _idleAndEvictingIoSurfaceBytes;
    uint64_t _ioSurfaceCacheEpoch;
    uint64_t _ioSurfaceTimerArmedDeadlineNs;
    BOOL _ioSurfaceCacheClosing;
    BOOL _ioSurfaceCacheFaulted;
    uint64_t _diagIoSurfaceIdleHits;
    uint64_t _diagIoSurfaceActiveHits;
    uint64_t _diagIoSurfaceMisses;
    uint64_t _diagIoSurfaceEvictions;
    uint64_t _diagIoSurfacePeakIdleBytes;
    std::unordered_set<uint32_t> _rwSeenIoSurfaceIds;
    uint64_t _diagSubmitCount;
#if NM_V2_HAS_AIR_COMPILER
    NmAirCompiler *_airCompiler;
#endif
}
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
- (NMV2TransientBO *)_ensurePvtMemBOForTotalBytes:(uint64_t)totalBytes perWave:(BOOL)perWave;
- (NMV2TransientBO *)_popTransientBOForKind:(uint16_t)kind alignedBytes:(uint64_t)alignedBytes;
- (void)_recycleTransientBO:(NMV2TransientBO *)bo;
- (void)_purgeTransientBoPool;
- (void)_scheduleIoSurfaceSweepForDeadlineNs:(uint64_t)deadlineNs;
- (void)_destroyMarkedIoSurfaceRoots:(NSArray<NMV2IoSurfaceRoot *> *)roots;
- (void)_reapPendingDestroyIoSurfaceRoots;
- (void)_sweepExpiredIoSurfaceRoots;
- (BOOL)_purgeIdleIoSurfaceRootsForFault:(BOOL)faulted bumpEpoch:(BOOL)bumpEpoch;
- (BOOL)_hasIdleOrPendingIoSurfaceRoots;
- (NMV2IoSurfaceRoot *)_beginNoCopyHostImportRangeBase:(uint64_t)base
                                                 bytes:(uint64_t)bytes
                                                 outRc:(int32_t *)outRc;
- (void)_endNoCopyHostImportReservation:(NMV2IoSurfaceRoot *)reservation
                    failedRollbackInfo:(const NmV2ResourceInfo *)failedInfo;
- (NMV2IoSurfaceRoot *)_acquireIoSurfaceRootForDevice:(id<MTLDevice>)device
                                            iosurface:(IOSurfaceRef)iosurface
                                      pageAlignedBase:(uint64_t)pageAlignedBase
                                        totalPinBytes:(uint64_t)totalPinBytes
                                          iosurfaceId:(uint32_t)iosurfaceId
                                          pixelFormat:(uint16_t)fmt
                                                width:(uint32_t)width
                                               height:(uint32_t)height
                                          strideBytes:(uint32_t)bpr
                                      wantGpuReadOnly:(BOOL)wantGpuReadOnly
                                                outRc:(int32_t *)outRc;
- (void)_releaseIoSurfaceRoot:(NMV2IoSurfaceRoot *)root;
@end

static constexpr uint64_t kNMV2TransientPoolMaxBoBytes = 1024ULL * 1024ULL;
static constexpr NSUInteger kNMV2TransientPoolMaxCount = 256u;
static constexpr uint64_t kNMV2TransientPoolMaxTotalBytes = 32ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2DataArenaChunkBytes = 256ULL * 1024ULL;
static constexpr uint64_t kNMV2DescArenaChunkBytes = 1024ULL * 1024ULL;
static constexpr NSUInteger kNMV2IoSurfaceIdleMaxCount = 48u;
static constexpr uint64_t kNMV2IoSurfaceIdleMaxBytes = 256ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2IoSurfaceIdleMaxSingleBytes = 64ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2IoSurfaceIdleTtlNs = 500ULL * 1000ULL * 1000ULL;

@implementation NMV2DeviceState
- (instancetype)initWithAcceleratorPort:(io_service_t)port {
    self = [super init];
    if (!self) return nil;
    if (!port) return nil;
    _backendBox = [[NMV2BackendBox alloc] initWithAcceleratorPort:port];
    if (!_backendBox) return nil;
    _acceleratorPort = _backendBox->_acceleratorPort;
    _dev = _backendBox->_dev;
    if (IORegistryEntryGetRegistryEntryID(port, &_registryID) != KERN_SUCCESS) {
        _registryID = 0x43050a01ULL;
    }
    nm_v2_device_get_info(_dev, &_devInfo);
    dispatch_queue_attr_t compAttr = dispatch_queue_attr_make_with_autorelease_frequency(
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0),
        DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
    _completionQueue = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.completion", compAttr);
    _ioSurfaceMaintQueue = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.iosurface-maint",
                                                 DISPATCH_QUEUE_SERIAL);
    _ioSurfaceTimerLock = [[NSObject alloc] init];
    _pipelineCache = [[NSMutableDictionary alloc] init];
    _timedOutRetained = [[NSMutableArray alloc] init];
    _transientBoPool = [[NSMutableArray alloc] init];
    _transientBoPoolBytes = 0ULL;
    _transientBoPoolEpoch = 1ULL;
    _ioSurfaceRootCond = [[NSCondition alloc] init];
    _liveIoSurfaceRoots = [[NSMutableArray alloc] init];
    _idleIoSurfaceLru = [[NSMutableArray alloc] init];
    _pendingDestroyIoSurfaceRoots = [[NSMutableArray alloc] init];
    _idleAndEvictingIoSurfaceBytes = 0ULL;
    _ioSurfaceCacheEpoch = 1ULL;
    _ioSurfaceTimerArmedDeadlineNs = 0ULL;
    _ioSurfaceCacheClosing = NO;
    _ioSurfaceCacheFaulted = NO;
    if (_ioSurfaceMaintQueue) {
        _ioSurfaceSweepTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, _ioSurfaceMaintQueue);
        if (_ioSurfaceSweepTimer) {
            __weak NMV2DeviceState *weakSelf = self;
            dispatch_source_set_event_handler(_ioSurfaceSweepTimer, ^{
                NMV2DeviceState *strongSelf = weakSelf;
                if (strongSelf) {
                    [strongSelf _sweepExpiredIoSurfaceRoots];
                }
            });
            dispatch_source_set_timer(_ioSurfaceSweepTimer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER,
                                      25ULL * 1000ULL * 1000ULL);
            // Resume immediately so dealloc can always safely dispatch_source_cancel without trapping.
            dispatch_resume(_ioSurfaceSweepTimer);
        }
        _ioSurfaceMemPressureSource = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            _ioSurfaceMaintQueue);
        if (_ioSurfaceMemPressureSource) {
            __weak NMV2DeviceState *weakSelf = self;
            dispatch_source_set_event_handler(_ioSurfaceMemPressureSource, ^{
                NMV2DeviceState *strongSelf = weakSelf;
                if (strongSelf) {
                    [strongSelf _purgeIdleIoSurfaceRootsForFault:NO bumpEpoch:NO];
                    [strongSelf _purgeTransientBoPool];
                }
            });
            dispatch_resume(_ioSurfaceMemPressureSource);
        }
    }
#if NM_V2_HAS_AIR_COMPILER
    nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740, &_airCompiler);
#endif
    return self;
}

- (NMV2TransientBO *)_popTransientBOForKind:(uint16_t)kind alignedBytes:(uint64_t)alignedBytes {
    if (alignedBytes == 0ULL || alignedBytes > kNMV2TransientPoolMaxBoBytes) return nil;
    @synchronized(self) {
        for (NSInteger i = (NSInteger)_transientBoPool.count - 1; i >= 0; --i) {
            NMV2TransientBO *bo = _transientBoPool[(NSUInteger)i];
            if (bo && bo->_res.token_id != 0 && bo->_res.cpu_ptr &&
                bo->_res.token_kind == kind && bo->_res.size_bytes == alignedBytes) {
                [_transientBoPool removeObjectAtIndex:(NSUInteger)i];
                if (_transientBoPoolBytes >= bo->_res.size_bytes) {
                    _transientBoPoolBytes -= bo->_res.size_bytes;
                } else {
                    _transientBoPoolBytes = 0ULL;
                }
                bo->_checkedOut = YES;
                bo->_poolEpoch = _transientBoPoolEpoch;
                return bo;
            }
        }
    }
    return nil;
}

- (void)_recycleTransientBO:(NMV2TransientBO *)bo {
    if (!bo || !bo->_poolEligible || bo->_res.token_id == 0 || !bo->_res.cpu_ptr ||
        bo->_res.size_bytes == 0ULL || bo->_res.size_bytes > kNMV2TransientPoolMaxBoBytes) {
        return;
    }
    @synchronized(self) {
        if (!bo->_checkedOut) return;
        bo->_checkedOut = NO;
        // Never re-pool a BO checked out before a fault/purge epoch bump!
        if (bo->_poolEpoch != _transientBoPoolEpoch) return;
        if (_transientBoPool.count < kNMV2TransientPoolMaxCount &&
            _transientBoPoolBytes + bo->_res.size_bytes <= kNMV2TransientPoolMaxTotalBytes) {
            [_transientBoPool addObject:bo];
            _transientBoPoolBytes += bo->_res.size_bytes;
        }
    }
}

- (void)_purgeTransientBoPool {
    __attribute__((objc_precise_lifetime)) NSArray<NMV2TransientBO *> *evicted = nil;
    @synchronized(self) {
        _transientBoPoolEpoch += 1ULL;
        if (_transientBoPool.count > 0) {
            evicted = [_transientBoPool copy];
            [_transientBoPool removeAllObjects];
        }
        _transientBoPoolBytes = 0ULL;
    }
    // `objc_precise_lifetime` guarantees ARC releases `evicted` strictly AFTER `@synchronized(self)`.
    evicted = nil;
}

- (NMV2TransientBO *)_ensurePvtMemBOForTotalBytes:(uint64_t)totalBytes perWave:(BOOL)perWave {
    if (totalBytes == 0ULL || !_dev) return nil;
    const uint64_t alignedBytes = (totalBytes + 4095ULL) & ~4095ULL;
    @synchronized(self) {
        NMV2TransientBO *existing = perWave ? _wavePvtMemBO : _fiberPvtMemBO;
        if (existing && existing->_res.token_id != 0 && existing->_res.size_bytes >= alignedBytes) {
            return existing;
        }
        NmV2ResourceInfo info{};
        if (nm_v2_resource_alloc(_dev, NM_RES_BUFFER, alignedBytes, 4096, NM_FMT_NONE,
                                 (uint32_t)std::min<uint64_t>(alignedBytes, UINT32_MAX), 1u,
                                 (uint32_t)std::min<uint64_t>(alignedBytes, UINT32_MAX),
                                 0ULL, &info) != NM_V2_OK ||
            info.token_id == 0 || info.gpu_va == 0ULL) {
            nm_v2_diag_logf("PVT_MEM alloc failed bytes=%llu perWave=%d",
                            (unsigned long long)alignedBytes, (int)perWave);
            return nil;
        }
        NMV2TransientBO *bo = [[NMV2TransientBO alloc] init];
        bo->_backendBox = _backendBox;
        bo->_res = info;
        if (perWave) _wavePvtMemBO = bo;
        else _fiberPvtMemBO = bo;
        return bo;
    }
}

- (void)_scheduleIoSurfaceSweepForDeadlineNs:(uint64_t)deadlineNs {
    if (!_ioSurfaceTimerLock || deadlineNs == 0ULL) return;
    @synchronized(_ioSurfaceTimerLock) {
        if (!_ioSurfaceSweepTimer) return;
        if (_ioSurfaceTimerArmedDeadlineNs == 0ULL || deadlineNs < _ioSurfaceTimerArmedDeadlineNs) {
            _ioSurfaceTimerArmedDeadlineNs = deadlineNs;
            const uint64_t nowNs = nm_v2_uptime_ns();
            const uint64_t delayNs = (deadlineNs > nowNs) ? (deadlineNs - nowNs) : 1000000ULL;
            dispatch_source_set_timer(_ioSurfaceSweepTimer,
                                      dispatch_time(DISPATCH_TIME_NOW, (int64_t)delayNs),
                                      DISPATCH_TIME_FOREVER,
                                      25ULL * 1000ULL * 1000ULL);
        }
    }
}

- (BOOL)_hasIdleOrPendingIoSurfaceRoots {
    [_ioSurfaceRootCond lock];
    const BOOL any = (_idleIoSurfaceLru.count > 0 ||
                      _pendingDestroyIoSurfaceRoots.count > 0 ||
                      _idleAndEvictingIoSurfaceBytes > 0ULL);
    [_ioSurfaceRootCond unlock];
    return any;
}

// Destroy roots already marked `_state == Destroying` & `_destroyInFlight == YES` strictly OUTSIDE
// `_ioSurfaceRootCond`. Only confirms removal, returns idle budget, and calls `CFRelease(iosurface)`
// AFTER kernel `BO_FREE` returns `NM_V2_DESTROY_FREED` (preventing stale SMMU aliases & int-233/234).
- (void)_destroyMarkedIoSurfaceRoots:(NSArray<NMV2IoSurfaceRoot *> *)roots {
    if (!roots || roots.count == 0) return;
    __attribute__((objc_precise_lifetime)) NSMutableArray<NMV2IoSurfaceRoot *> *freedRoots = [[NSMutableArray alloc] init];
    __attribute__((objc_precise_lifetime)) NSMutableArray<NMV2IoSurfaceRoot *> *pendingRoots = [[NSMutableArray alloc] init];
    __attribute__((objc_precise_lifetime)) NSMutableArray<NMV2IoSurfaceRoot *> *failedRoots = [[NSMutableArray alloc] init];
    for (NMV2IoSurfaceRoot *r in roots) {
        if (!r) continue;
        NmV2Device *dev = r->_backendBox ? r->_backendBox->_dev : _dev;
        uint32_t destroyStatus = NM_V2_DESTROY_FREED;
        if (r->_res.token_id != 0 && dev) {
            (void)nm_v2_resource_destroy_ex(dev, r->_res.token_id, r->_res.token_generation,
                                            r->_res.token_kind, r->_res.token_flags,
                                            &destroyStatus);
        }
        if (destroyStatus == NM_V2_DESTROY_FREED) {
            [freedRoots addObject:r];
        } else if (destroyStatus == NM_V2_DESTROY_PENDING) {
            [pendingRoots addObject:r];
        } else {
            [failedRoots addObject:r];
        }
    }

    std::vector<IOSurfaceRef> surfsToRelease;
    surfsToRelease.reserve(freedRoots.count);
    BOOL needPendingRetryTimer = NO;
    [_ioSurfaceRootCond lock];
    for (NMV2IoSurfaceRoot *r in freedRoots) {
        r->_res.token_id = 0;
        r->_destroyInFlight = NO;
        if (r->_iosurface) {
            surfsToRelease.push_back(r->_iosurface);
            r->_iosurface = nullptr;
        }
        if (r->_chargedToIdleBudget) {
            if (_idleAndEvictingIoSurfaceBytes >= r->_totalPinBytes) {
                _idleAndEvictingIoSurfaceBytes -= r->_totalPinBytes;
            } else {
                _idleAndEvictingIoSurfaceBytes = 0ULL;
            }
            r->_chargedToIdleBudget = NO;
        }
        [_liveIoSurfaceRoots removeObjectIdenticalTo:r];
        [_pendingDestroyIoSurfaceRoots removeObjectIdenticalTo:r];
    }
    for (NMV2IoSurfaceRoot *r in pendingRoots) {
        r->_state = NMV2IoSurfaceRootStateDestroying;
        r->_destroyInFlight = NO;
        if ([_pendingDestroyIoSurfaceRoots indexOfObjectIdenticalTo:r] == NSNotFound) {
            [_pendingDestroyIoSurfaceRoots addObject:r];
        }
        needPendingRetryTimer = YES;
    }
    for (NMV2IoSurfaceRoot *r in failedRoots) {
        r->_state = NMV2IoSurfaceRootStateDestroyFailed;
        r->_destroyInFlight = NO;
        if ([_pendingDestroyIoSurfaceRoots indexOfObjectIdenticalTo:r] == NSNotFound) {
            [_pendingDestroyIoSurfaceRoots addObject:r];
        }
        needPendingRetryTimer = YES;
    }
    const BOOL closing = _ioSurfaceCacheClosing;
    [_ioSurfaceRootCond broadcast];
    [_ioSurfaceRootCond unlock];

    for (IOSurfaceRef surf : surfsToRelease) {
        if (surf) CFRelease(surf);
    }
    if (needPendingRetryTimer && !closing) {
        // P1 #5: Schedule bounded maintenance poll so a PENDING/FAILED root whose fence retired
        // concurrently can never stay stranded on an otherwise-idle device.
        const uint64_t nowNs = nm_v2_uptime_ns();
        const uint64_t retryDeadline = (nowNs <= UINT64_MAX - 100ULL * 1000ULL * 1000ULL)
            ? (nowNs + 100ULL * 1000ULL * 1000ULL)
            : UINT64_MAX;
        [self _scheduleIoSurfaceSweepForDeadlineNs:retryDeadline];
    }
    freedRoots = nil;
    pendingRoots = nil;
    failedRoots = nil;
}

- (void)_reapPendingDestroyIoSurfaceRoots {
    NSMutableArray<NMV2IoSurfaceRoot *> *toReap = nil;
    [_ioSurfaceRootCond lock];
    if (_pendingDestroyIoSurfaceRoots.count > 0) {
        for (NMV2IoSurfaceRoot *r in _pendingDestroyIoSurfaceRoots) {
            if (r && !r->_destroyInFlight) {
                r->_destroyInFlight = YES;
                if (!toReap) toReap = [[NSMutableArray alloc] init];
                [toReap addObject:r];
            }
        }
    }
    [_ioSurfaceRootCond unlock];
    if (toReap.count > 0) {
        [self _destroyMarkedIoSurfaceRoots:toReap];
    }
}

- (void)_sweepExpiredIoSurfaceRoots {
    if (_ioSurfaceTimerLock) {
        @synchronized(_ioSurfaceTimerLock) {
            _ioSurfaceTimerArmedDeadlineNs = 0ULL;
        }
    }
    NSMutableArray<NMV2IoSurfaceRoot *> *toDestroy = nil;
    const uint64_t nowNs = nm_v2_uptime_ns();
    [_ioSurfaceRootCond lock];
    if (_ioSurfaceCacheClosing) {
        [_ioSurfaceRootCond unlock];
        return;
    }
    for (NSInteger i = (NSInteger)_idleIoSurfaceLru.count - 1; i >= 0; --i) {
        NMV2IoSurfaceRoot *r = _idleIoSurfaceLru[(NSUInteger)i];
        if (!r || (nowNs >= r->_idleSinceNs && (nowNs - r->_idleSinceNs) >= kNMV2IoSurfaceIdleTtlNs)) {
            [_idleIoSurfaceLru removeObjectAtIndex:(NSUInteger)i];
            if (r) {
                r->_state = NMV2IoSurfaceRootStateDestroying;
                r->_destroyInFlight = YES;
                _diagIoSurfaceEvictions += 1ULL;
                if (!toDestroy) toDestroy = [[NSMutableArray alloc] init];
                [toDestroy addObject:r];
            }
        }
    }
    for (NMV2IoSurfaceRoot *r in _pendingDestroyIoSurfaceRoots) {
        if (r && !r->_destroyInFlight) {
            r->_destroyInFlight = YES;
            if (!toDestroy) toDestroy = [[NSMutableArray alloc] init];
            [toDestroy addObject:r];
        }
    }
    [_ioSurfaceRootCond unlock];

    if (toDestroy.count > 0) {
        [self _destroyMarkedIoSurfaceRoots:toDestroy];
    }

    uint64_t nextDeadline = UINT64_MAX;
    [_ioSurfaceRootCond lock];
    if (!_ioSurfaceCacheClosing) {
        for (NMV2IoSurfaceRoot *r in _idleIoSurfaceLru) {
            if (!r) continue;
            const uint64_t d = (r->_idleSinceNs <= UINT64_MAX - kNMV2IoSurfaceIdleTtlNs)
                ? (r->_idleSinceNs + kNMV2IoSurfaceIdleTtlNs)
                : UINT64_MAX;
            if (d < nextDeadline) nextDeadline = d;
        }
        if (_pendingDestroyIoSurfaceRoots.count > 0) {
            const uint64_t curNs = nm_v2_uptime_ns();
            const uint64_t pendingRetry = (curNs <= UINT64_MAX - 200ULL * 1000ULL * 1000ULL)
                ? (curNs + 200ULL * 1000ULL * 1000ULL)
                : UINT64_MAX;
            if (pendingRetry < nextDeadline) nextDeadline = pendingRetry;
        }
    }
    [_ioSurfaceRootCond unlock];
    if (nextDeadline != UINT64_MAX) {
        [self _scheduleIoSurfaceSweepForDeadlineNs:nextDeadline];
    }
}

- (BOOL)_purgeIdleIoSurfaceRootsForFault:(BOOL)faulted bumpEpoch:(BOOL)bumpEpoch {
    NSMutableArray<NMV2IoSurfaceRoot *> *toDestroy = nil;
    [_ioSurfaceRootCond lock];
    if (bumpEpoch) {
        _ioSurfaceCacheEpoch += 1ULL;
    }
    if (faulted) {
        _ioSurfaceCacheFaulted = YES;
    }
    if (_idleIoSurfaceLru.count > 0) {
        toDestroy = [[NSMutableArray alloc] initWithCapacity:_idleIoSurfaceLru.count];
        for (NMV2IoSurfaceRoot *r in _idleIoSurfaceLru) {
            if (!r) continue;
            r->_state = NMV2IoSurfaceRootStateDestroying;
            r->_destroyInFlight = YES;
            _diagIoSurfaceEvictions += 1ULL;
            [toDestroy addObject:r];
        }
        [_idleIoSurfaceLru removeAllObjects];
    }
    for (NMV2IoSurfaceRoot *r in _pendingDestroyIoSurfaceRoots) {
        if (r && !r->_destroyInFlight) {
            r->_destroyInFlight = YES;
            if (!toDestroy) toDestroy = [[NSMutableArray alloc] init];
            [toDestroy addObject:r];
        }
    }
    [_ioSurfaceRootCond unlock];
    if (toDestroy.count > 0) {
        [self _destroyMarkedIoSurfaceRoots:toDestroy];
        return YES;
    }
    return NO;
}

- (NMV2IoSurfaceRoot *)_beginNoCopyHostImportRangeBase:(uint64_t)base
                                                 bytes:(uint64_t)bytes
                                                 outRc:(int32_t *)outRc {
    if (outRc) *outRc = NM_V2_OK;
    if (base == 0ULL || bytes == 0ULL || bytes > UINT64_MAX - base) {
        if (outRc) *outRc = NM_V2_ERR_INVALID_ARG;
        return nil;
    }
    const uint64_t reqEnd = base + bytes;
    BOOL retriedFailedDestroy = NO;
    BOOL reapedPendingLease = NO;
    BOOL waitedIdleForPendingLease = NO;

    [_ioSurfaceRootCond lock];
    for (;;) {
        if (_ioSurfaceCacheClosing) {
            [_ioSurfaceRootCond unlock];
            if (outRc) *outRc = NM_V2_ERR_FAULT;
            return nil;
        }
        NSMutableArray<NMV2IoSurfaceRoot *> *toEvict = nil;
        BOOL mustWait = NO;
        BOOL hasDestroyFailed = NO;
        BOOL hasIdlePendingLease = NO;
        for (NMV2IoSurfaceRoot *r in _liveIoSurfaceRoots) {
            if (!r) continue;
            const uint64_t rEnd = r->_pageAlignedBase + r->_totalPinBytes;
            if (!(r->_pageAlignedBase < reqEnd && base < rEnd)) continue;
            if (r->_state == NMV2IoSurfaceRootStateIdle) {
                [_idleIoSurfaceLru removeObjectIdenticalTo:r];
                r->_state = NMV2IoSurfaceRootStateDestroying;
                r->_destroyInFlight = YES;
                _diagIoSurfaceEvictions += 1ULL;
                if (!toEvict) toEvict = [[NSMutableArray alloc] init];
                [toEvict addObject:r];
            } else if (r->_state == NMV2IoSurfaceRootStateDestroyFailed) {
                if (r->_destroyInFlight) {
                    mustWait = YES;
                } else {
                    hasDestroyFailed = YES;
                }
            } else if (r->_state == NMV2IoSurfaceRootStateImporting ||
                       r->_state == NMV2IoSurfaceRootStateDestroying) {
                mustWait = YES;
                if (r->_state == NMV2IoSurfaceRootStateDestroying && !r->_destroyInFlight &&
                    [_pendingDestroyIoSurfaceRoots indexOfObjectIdenticalTo:r] != NSNotFound) {
                    hasIdlePendingLease = YES;
                }
            }
        }
        if (toEvict.count > 0) {
            [_ioSurfaceRootCond unlock];
            [self _destroyMarkedIoSurfaceRoots:toEvict];
            [_ioSurfaceRootCond lock];
            continue;
        }
        if (mustWait) {
            if (hasIdlePendingLease) {
                if (!reapedPendingLease) {
                    reapedPendingLease = YES;
                    [_ioSurfaceRootCond unlock];
                    [self _reapPendingDestroyIoSurfaceRoots];
                    [_ioSurfaceRootCond lock];
                    continue;
                }
                if (!waitedIdleForPendingLease && _dev) {
                    waitedIdleForPendingLease = YES;
                    NmV2Device *dev = _dev;
                    [_ioSurfaceRootCond unlock];
                    (void)nm_v2_device_wait_idle(dev, 2000000000ULL);
                    [self _reapPendingDestroyIoSurfaceRoots];
                    [_ioSurfaceRootCond lock];
                    continue;
                }
                [_ioSurfaceRootCond unlock];
                if (outRc) *outRc = NM_V2_ERR_TIMEOUT;
                return nil;
            }
            [_ioSurfaceRootCond wait];
            continue;
        }
        if (hasDestroyFailed) {
            if (!retriedFailedDestroy) {
                retriedFailedDestroy = YES;
                [_ioSurfaceRootCond unlock];
                [self _reapPendingDestroyIoSurfaceRoots];
                [_ioSurfaceRootCond lock];
                continue;
            }
            [_ioSurfaceRootCond unlock];
            if (outRc) *outRc = NM_V2_ERR_BACKEND;
            return nil;
        }
        NMV2IoSurfaceRoot *reservation = [[NMV2IoSurfaceRoot alloc] init];
        reservation->_pageAlignedBase = base;
        reservation->_totalPinBytes = bytes;
        reservation->_gpuAccessMask = 3u;
        reservation->_state = NMV2IoSurfaceRootStateImporting;
        reservation->_isNoCopyReservation = YES;
        [_liveIoSurfaceRoots addObject:reservation];
        [_ioSurfaceRootCond unlock];
        return reservation;
    }
}

- (void)_endNoCopyHostImportReservation:(NMV2IoSurfaceRoot *)reservation
                    failedRollbackInfo:(const NmV2ResourceInfo *)failedInfo {
    if (!reservation) return;
    if (failedInfo && failedInfo->token_id != 0) {
        BOOL closing = NO;
        [_ioSurfaceRootCond lock];
        reservation->_backendBox = _backendBox;
        reservation->_res = *failedInfo;
        reservation->_state = NMV2IoSurfaceRootStateDestroyFailed;
        reservation->_destroyInFlight = NO;
        if ([_pendingDestroyIoSurfaceRoots indexOfObjectIdenticalTo:reservation] == NSNotFound) {
            [_pendingDestroyIoSurfaceRoots addObject:reservation];
        }
        closing = _ioSurfaceCacheClosing;
        [_ioSurfaceRootCond broadcast];
        [_ioSurfaceRootCond unlock];
        if (!closing) {
            const uint64_t nowNs = nm_v2_uptime_ns();
            [self _scheduleIoSurfaceSweepForDeadlineNs:
                (nowNs <= UINT64_MAX - 100ULL * 1000ULL * 1000ULL)
                    ? (nowNs + 100ULL * 1000ULL * 1000ULL)
                    : UINT64_MAX];
        }
        return;
    }
    [_ioSurfaceRootCond lock];
    [_liveIoSurfaceRoots removeObjectIdenticalTo:reservation];
    [_ioSurfaceRootCond broadcast];
    [_ioSurfaceRootCond unlock];
}

- (NMV2IoSurfaceRoot *)_acquireIoSurfaceRootForDevice:(id<MTLDevice>)device
                                            iosurface:(IOSurfaceRef)iosurface
                                      pageAlignedBase:(uint64_t)pageAlignedBase
                                        totalPinBytes:(uint64_t)totalPinBytes
                                          iosurfaceId:(uint32_t)iosurfaceId
                                          pixelFormat:(uint16_t)fmt
                                                width:(uint32_t)width
                                               height:(uint32_t)height
                                          strideBytes:(uint32_t)bpr
                                      wantGpuReadOnly:(BOOL)wantGpuReadOnly
                                                outRc:(int32_t *)outRc {
    if (outRc) *outRc = NM_V2_OK;
    if (!_dev || !iosurface || pageAlignedBase == 0ULL || totalPinBytes == 0ULL ||
        totalPinBytes > UINT64_MAX - pageAlignedBase) {
        if (outRc) *outRc = NM_V2_ERR_INVALID_ARG;
        return nil;
    }
    const uint64_t reqEnd = pageAlignedBase + totalPinBytes;
    // Query purgeability strictly OUTSIDE `_ioSurfaceRootCond`: volatile/empty surfaces never hit
    // or enter the idle LRU cache.
    BOOL surfaceNonVolatile = wantGpuReadOnly ? nm_v2_iosurface_is_non_volatile(iosurface) : NO;
    BOOL waitedSincePurgeCheck = NO;

    BOOL effWantRo = wantGpuReadOnly;
    NMV2IoSurfaceRoot *pending = nil;
    uint64_t importEpoch = 0ULL;
    BOOL hadIdleBeforeImport = NO;
    BOOL retriedFailedDestroy = NO;
    BOOL reapedPendingLease = NO;
    BOOL waitedIdleForPendingLease = NO;

    [_ioSurfaceRootCond lock];
    for (;;) {
        if (_ioSurfaceCacheClosing) {
            [_ioSurfaceRootCond unlock];
            if (outRc) *outRc = NM_V2_ERR_FAULT;
            return nil;
        }
        const uint64_t nowNs = nm_v2_uptime_ns();
        effWantRo = wantGpuReadOnly;
        if (effWantRo && iosurfaceId != 0u && _rwSeenIoSurfaceIds.count(iosurfaceId) != 0u) {
            effWantRo = NO;
        }
        // Pass 1: determine whether any overlapping Active entry forces RW before classifying Idle entries.
        if (effWantRo) {
            for (NMV2IoSurfaceRoot *r in _liveIoSurfaceRoots) {
                if (!r || r->_state != NMV2IoSurfaceRootStateActive) continue;
                const uint64_t rEnd = r->_pageAlignedBase + r->_totalPinBytes;
                const BOOL overlaps = (r->_pageAlignedBase < reqEnd && pageAlignedBase < rEnd) ||
                                      (iosurfaceId != 0u && r->_iosurfaceId == iosurfaceId);
                if (overlaps && ((r->_gpuAccessMask & 2u) != 0u)) {
                    effWantRo = NO;
                    break;
                }
            }
        }

        // Pass 2: full conflict/expiry scan before accepting any Active or Idle hit.
        NSMutableArray<NMV2IoSurfaceRoot *> *toEvict = nil;
        NMV2IoSurfaceRoot *activeHit = nil;
        NMV2IoSurfaceRoot *idleHit = nil;
        BOOL mustWait = NO;
        BOOL hasDestroyFailed = NO;
        BOOL hasIdlePendingLease = NO;

        for (NMV2IoSurfaceRoot *r in _liveIoSurfaceRoots) {
            if (!r) continue;
            const uint64_t rEnd = r->_pageAlignedBase + r->_totalPinBytes;
            const BOOL overlaps = (r->_pageAlignedBase < reqEnd && pageAlignedBase < rEnd) ||
                                  (iosurfaceId != 0u && r->_iosurfaceId == iosurfaceId);
            if (r->_state == NMV2IoSurfaceRootStateIdle) {
                const BOOL expired = (nowNs >= r->_idleSinceNs &&
                                      (nowNs - r->_idleSinceNs) >= kNMV2IoSurfaceIdleTtlNs);
                if (expired) {
                    [_idleIoSurfaceLru removeObjectIdenticalTo:r];
                    r->_state = NMV2IoSurfaceRootStateDestroying;
                    r->_destroyInFlight = YES;
                    _diagIoSurfaceEvictions += 1ULL;
                    if (!toEvict) toEvict = [[NSMutableArray alloc] init];
                    [toEvict addObject:r];
                    continue;
                }
                if (!overlaps) continue;
                const BOOL canHitIdle =
                    wantGpuReadOnly && effWantRo && surfaceNonVolatile && !_ioSurfaceCacheFaulted &&
                    iosurfaceId != 0u && r->_iosurfaceId == iosurfaceId &&
                    r->_pageAlignedBase == pageAlignedBase &&
                    r->_totalPinBytes == totalPinBytes &&
                    r->_res.token_id != 0 &&
                    (r->_gpuAccessMask & 2u) == 0u &&
                    r->_res.coherency_mode == NM_COHERENCY_OWNED_COHERENT &&
                    r->_cacheEpoch == _ioSurfaceCacheEpoch;
                if (canHitIdle && !idleHit) {
                    idleHit = r;
                } else {
                    // Evict ANY conflicting idle entry (RO->RW, base/size mismatch, partial overlap,
                    // volatile surface, stale epoch, or duplicate) BEFORE returning or importing!
                    [_idleIoSurfaceLru removeObjectIdenticalTo:r];
                    r->_state = NMV2IoSurfaceRootStateDestroying;
                    r->_destroyInFlight = YES;
                    _diagIoSurfaceEvictions += 1ULL;
                    if (!toEvict) toEvict = [[NSMutableArray alloc] init];
                    [toEvict addObject:r];
                }
                continue;
            }
            if (!overlaps) continue;
            if (r->_state == NMV2IoSurfaceRootStateDestroyFailed) {
                if (r->_destroyInFlight) {
                    mustWait = YES;
                } else {
                    hasDestroyFailed = YES;
                }
            } else if (r->_state == NMV2IoSurfaceRootStateImporting ||
                       r->_state == NMV2IoSurfaceRootStateDestroying) {
                mustWait = YES;
                if (r->_state == NMV2IoSurfaceRootStateDestroying && !r->_destroyInFlight &&
                    [_pendingDestroyIoSurfaceRoots indexOfObjectIdenticalTo:r] != NSNotFound) {
                    hasIdlePendingLease = YES;
                }
            } else if (r->_state == NMV2IoSurfaceRootStateActive && !activeHit &&
                       r->_res.token_id != 0 &&
                       r->_pageAlignedBase == pageAlignedBase &&
                       r->_totalPinBytes == totalPinBytes) {
                const BOOL rIsRw = ((r->_gpuAccessMask & 2u) != 0u);
                const BOOL canReuseActive = wantGpuReadOnly ||
                    (rIsRw && r->_fmt == fmt && r->_width == width &&
                     r->_height == height && r->_strideBytes == bpr);
                if (canReuseActive) {
                    activeHit = r;
                }
            }
        }

        if (toEvict.count > 0) {
            waitedSincePurgeCheck = YES;
            [_ioSurfaceRootCond unlock];
            [self _destroyMarkedIoSurfaceRoots:toEvict];
            [_ioSurfaceRootCond lock];
            continue;
        }
        if (mustWait) {
            waitedSincePurgeCheck = YES;
            if (hasIdlePendingLease) {
                if (!reapedPendingLease) {
                    reapedPendingLease = YES;
                    [_ioSurfaceRootCond unlock];
                    [self _reapPendingDestroyIoSurfaceRoots];
                    [_ioSurfaceRootCond lock];
                    continue;
                }
                if (!waitedIdleForPendingLease && _dev) {
                    waitedIdleForPendingLease = YES;
                    NmV2Device *dev = _dev;
                    [_ioSurfaceRootCond unlock];
                    (void)nm_v2_device_wait_idle(dev, 2000000000ULL);
                    [self _reapPendingDestroyIoSurfaceRoots];
                    [_ioSurfaceRootCond lock];
                    continue;
                }
                [_ioSurfaceRootCond unlock];
                if (outRc) *outRc = NM_V2_ERR_TIMEOUT;
                return nil;
            }
            [_ioSurfaceRootCond wait];
            continue;
        }
        if (hasDestroyFailed) {
            if (!retriedFailedDestroy) {
                retriedFailedDestroy = YES;
                waitedSincePurgeCheck = YES;
                [_ioSurfaceRootCond unlock];
                [self _reapPendingDestroyIoSurfaceRoots];
                [_ioSurfaceRootCond lock];
                continue;
            }
            [_ioSurfaceRootCond unlock];
            if (outRc) *outRc = NM_V2_ERR_BACKEND;
            return nil;
        }
        if (activeHit) {
            activeHit->_refCount += 1u;
            _diagIoSurfaceActiveHits += 1ULL;
            [_ioSurfaceRootCond unlock];
            return activeHit;
        }
        if (idleHit) {
            // P2 #7: Refresh purgeability outside lock if we waited or evicted before accepting
            // an idle hit so a surface marked Volatile during our wait is never reused!
            if (waitedSincePurgeCheck) {
                waitedSincePurgeCheck = NO;
                [_ioSurfaceRootCond unlock];
                surfaceNonVolatile = nm_v2_iosurface_is_non_volatile(iosurface);
                [_ioSurfaceRootCond lock];
                continue;
            }
            [_idleIoSurfaceLru removeObjectIdenticalTo:idleHit];
            if (idleHit->_chargedToIdleBudget) {
                if (_idleAndEvictingIoSurfaceBytes >= idleHit->_totalPinBytes) {
                    _idleAndEvictingIoSurfaceBytes -= idleHit->_totalPinBytes;
                } else {
                    _idleAndEvictingIoSurfaceBytes = 0ULL;
                }
                idleHit->_chargedToIdleBudget = NO;
            }
            idleHit->_state = NMV2IoSurfaceRootStateActive;
            idleHit->_refCount = 1u;
            idleHit->_idleSinceNs = 0ULL;
            _diagIoSurfaceIdleHits += 1ULL;
            [_ioSurfaceRootCond unlock];
            return idleHit;
        }

        // Cache miss: publish an `Importing` reservation BEFORE unlocking so concurrent requests
        // on overlapping VAs or the same IOSurfaceID wait cleanly instead of racing RO vs RW!
        // Retain IOSurface BEFORE unlocking (P1 #2) so even a failed rollback keeps it pinned.
        if (!effWantRo && iosurfaceId != 0u) {
            if (_rwSeenIoSurfaceIds.size() >= 4096u) {
                _rwSeenIoSurfaceIds.clear();
            }
            _rwSeenIoSurfaceIds.insert(iosurfaceId);
        }
        importEpoch = _ioSurfaceCacheEpoch;
        hadIdleBeforeImport = (_idleIoSurfaceLru.count > 0 ||
                               _pendingDestroyIoSurfaceRoots.count > 0 ||
                               _idleAndEvictingIoSurfaceBytes > 0ULL);
        pending = [[NMV2IoSurfaceRoot alloc] init];
        pending->_device = device;
        pending->_backendBox = _backendBox;
        pending->_pageAlignedBase = pageAlignedBase;
        pending->_totalPinBytes = totalPinBytes;
        pending->_iosurfaceId = iosurfaceId;
        pending->_fmt = fmt;
        pending->_width = width;
        pending->_height = height;
        pending->_strideBytes = bpr;
        pending->_gpuAccessMask = effWantRo ? 1u : 3u;
        pending->_cacheEpoch = importEpoch;
        pending->_state = NMV2IoSurfaceRootStateImporting;
        CFRetain(iosurface);
        pending->_iosurface = iosurface;
        [_liveIoSurfaceRoots addObject:pending];
        _diagIoSurfaceMisses += 1ULL;
        break;
    }
    [_ioSurfaceRootCond unlock];

    // Perform kernel BO_IMPORT + BO_MAP strictly OUTSIDE `_ioSurfaceRootCond` so deferred-retire
    // fence waits (`nm_v2_wait_fence`) can never invert lock ordering with `_releaseIoSurfaceRoot:`.
    NmV2ResourceInfo rootInfo{};
    uint32_t effGpuAccess = effWantRo ? 1u : 3u;
    int32_t rc = nm_v2_resource_alloc_ex(
        _dev, NM_RES_EXTERNAL_IOSURFACE, totalPinBytes, 4096, fmt, NM_LAYOUT_LINEAR,
        width, height, bpr, pageAlignedBase, effGpuAccess, &effGpuAccess, &rootInfo);
    if (rc != NM_V2_OK && rootInfo.token_id == 0 &&
        (rc == NM_V2_ERR_BACKEND || rc == NM_V2_ERR_PLAN)) {
        // Recover ONCE from hidden physical-page aliases (different VA/ID) or BO/IOVA/resident
        // pressure by purging all idle RO roots (also retrying if another thread concurrently
        // drained idle roots during our failed import!).
        const BOOL purged = [self _purgeIdleIoSurfaceRootsForFault:NO bumpEpoch:YES];
        if (purged || hadIdleBeforeImport) {
            [_ioSurfaceRootCond lock];
            importEpoch = _ioSurfaceCacheEpoch;
            [_ioSurfaceRootCond unlock];
            effGpuAccess = effWantRo ? 1u : 3u;
            rootInfo = NmV2ResourceInfo{};
            rc = nm_v2_resource_alloc_ex(
                _dev, NM_RES_EXTERNAL_IOSURFACE, totalPinBytes, 4096, fmt, NM_LAYOUT_LINEAR,
                width, height, bpr, pageAlignedBase, effGpuAccess, &effGpuAccess, &rootInfo);
        }
    }
    if (rc != NM_V2_OK) {
        if (rootInfo.token_id != 0) {
            // P1 #2: Kernel BO_IMPORT+BO_MAP succeeded, registry rejected, and rollback BO_FREE
            // ALSO failed! Keep `pending` as `DestroyFailed` with its retained `IOSurfaceRef` so
            // overlapping requests stay blocked and maintenance retries until BO_FREE succeeds!
            BOOL closing = NO;
            [_ioSurfaceRootCond lock];
            pending->_res = rootInfo;
            pending->_state = NMV2IoSurfaceRootStateDestroyFailed;
            pending->_destroyInFlight = NO;
            if ([_pendingDestroyIoSurfaceRoots indexOfObjectIdenticalTo:pending] == NSNotFound) {
                [_pendingDestroyIoSurfaceRoots addObject:pending];
            }
            closing = _ioSurfaceCacheClosing;
            [_ioSurfaceRootCond broadcast];
            [_ioSurfaceRootCond unlock];
            if (!closing) {
                const uint64_t nowNs = nm_v2_uptime_ns();
                [self _scheduleIoSurfaceSweepForDeadlineNs:
                    (nowNs <= UINT64_MAX - 100ULL * 1000ULL * 1000ULL)
                        ? (nowNs + 100ULL * 1000ULL * 1000ULL)
                        : UINT64_MAX];
            }
        } else {
            IOSurfaceRef surfToRelease = nullptr;
            [_ioSurfaceRootCond lock];
            surfToRelease = pending->_iosurface;
            pending->_iosurface = nullptr;
            [_liveIoSurfaceRoots removeObjectIdenticalTo:pending];
            [_ioSurfaceRootCond broadcast];
            [_ioSurfaceRootCond unlock];
            if (surfToRelease) CFRelease(surfToRelease);
        }
        if (outRc) *outRc = rc;
        return nil;
    }

    [_ioSurfaceRootCond lock];
    pending->_res = rootInfo;
    pending->_gpuAccessMask = effGpuAccess ? effGpuAccess : 3u;
    pending->_cacheEpoch = importEpoch;
    pending->_refCount = 1u;
    pending->_state = NMV2IoSurfaceRootStateActive;
    if ((pending->_gpuAccessMask & 2u) != 0u && iosurfaceId != 0u) {
        if (_rwSeenIoSurfaceIds.size() >= 4096u) {
            _rwSeenIoSurfaceIds.clear();
        }
        _rwSeenIoSurfaceIds.insert(iosurfaceId);
    }
    [_ioSurfaceRootCond broadcast];
    [_ioSurfaceRootCond unlock];
    return pending;
}

- (void)_releaseIoSurfaceRoot:(NMV2IoSurfaceRoot *)root {
    if (!root) return;
    // Fast pre-check outside lock: query purgeability ONLY for coherent RO idle-cache candidates.
    const BOOL roCandidate =
        (root->_res.token_id != 0) &&
        (root->_iosurface != nullptr) &&
        (root->_iosurfaceId != 0u) &&
        ((root->_gpuAccessMask & 2u) == 0u) &&
        (root->_res.coherency_mode == NM_COHERENCY_OWNED_COHERENT) &&
        (root->_totalPinBytes <= kNMV2IoSurfaceIdleMaxSingleBytes);
    BOOL surfaceNonVolatile = roCandidate ? nm_v2_iosurface_is_non_volatile(root->_iosurface) : NO;
    BOOL didEvictForBudget = NO;

    [_ioSurfaceRootCond lock];
    if (root->_state != NMV2IoSurfaceRootStateActive || root->_refCount == 0u) {
        [_ioSurfaceRootCond unlock];
        nm_v2_diag_logf("WARNING: unexpected _releaseIoSurfaceRoot state=%u refCount=%u id=%u",
                        (unsigned)root->_state, root->_refCount, root->_iosurfaceId);
        return;
    }
    for (;;) {
        if (root->_refCount > 1u) {
            root->_refCount -= 1u;
            [_ioSurfaceRootCond unlock];
            return;
        }
        const uint64_t nowNs = nm_v2_uptime_ns();
        BOOL eligibleForIdle =
            roCandidate && surfaceNonVolatile && (_ioSurfaceSweepTimer != nil) &&
            !_ioSurfaceCacheClosing && !_ioSurfaceCacheFaulted &&
            (root->_cacheEpoch == _ioSurfaceCacheEpoch) &&
            (_rwSeenIoSurfaceIds.count(root->_iosurfaceId) == 0u);
        if (eligibleForIdle) {
            const uint64_t rootEnd = root->_pageAlignedBase + root->_totalPinBytes;
            for (NMV2IoSurfaceRoot *other in _liveIoSurfaceRoots) {
                if (!other || other == root) continue;
                const uint64_t oEnd = other->_pageAlignedBase + other->_totalPinBytes;
                const BOOL overlaps = (other->_pageAlignedBase < rootEnd && root->_pageAlignedBase < oEnd) ||
                                      (other->_iosurfaceId == root->_iosurfaceId);
                if (overlaps) {
                    eligibleForIdle = NO;
                    break;
                }
            }
        }

        if (eligibleForIdle && !didEvictForBudget) {
            NSMutableArray<NMV2IoSurfaceRoot *> *toEvict = nil;
            uint64_t plannedFreedBytes = 0ULL;
            // 1. Sweep expired idle roots first.
            for (NSInteger i = (NSInteger)_idleIoSurfaceLru.count - 1; i >= 0; --i) {
                NMV2IoSurfaceRoot *r = _idleIoSurfaceLru[(NSUInteger)i];
                if (!r || (nowNs >= r->_idleSinceNs && (nowNs - r->_idleSinceNs) >= kNMV2IoSurfaceIdleTtlNs)) {
                    [_idleIoSurfaceLru removeObjectAtIndex:(NSUInteger)i];
                    if (r) {
                        r->_state = NMV2IoSurfaceRootStateDestroying;
                        r->_destroyInFlight = YES;
                        if (r->_chargedToIdleBudget) {
                            plannedFreedBytes += r->_totalPinBytes;
                        }
                        _diagIoSurfaceEvictions += 1ULL;
                        if (!toEvict) toEvict = [[NSMutableArray alloc] init];
                        [toEvict addObject:r];
                    }
                }
            }
            // 2. P2 #5: Evict ONLY the minimum oldest LRU victims needed for count & byte budget,
            //    keeping `root` Active (`_refCount == 1`) while freeing victims outside lock so
            //    `_idleAndEvictingIoSurfaceBytes` reflects REAL post-BO_FREE bytes before admission!
            while (_idleIoSurfaceLru.count >= kNMV2IoSurfaceIdleMaxCount ||
                   root->_totalPinBytes > kNMV2IoSurfaceIdleMaxBytes ||
                   (_idleAndEvictingIoSurfaceBytes > plannedFreedBytes &&
                    (_idleAndEvictingIoSurfaceBytes - plannedFreedBytes) >
                        kNMV2IoSurfaceIdleMaxBytes - root->_totalPinBytes)) {
                if (_idleIoSurfaceLru.count == 0) break;
                NMV2IoSurfaceRoot *victim = _idleIoSurfaceLru[0];
                [_idleIoSurfaceLru removeObjectAtIndex:0];
                if (victim) {
                    victim->_state = NMV2IoSurfaceRootStateDestroying;
                    victim->_destroyInFlight = YES;
                    if (victim->_chargedToIdleBudget) {
                        plannedFreedBytes += victim->_totalPinBytes;
                    }
                    _diagIoSurfaceEvictions += 1ULL;
                    if (!toEvict) toEvict = [[NSMutableArray alloc] init];
                    [toEvict addObject:victim];
                }
            }
            if (toEvict.count > 0) {
                didEvictForBudget = YES;
                [_ioSurfaceRootCond unlock];
                [self _destroyMarkedIoSurfaceRoots:toEvict];
                surfaceNonVolatile = nm_v2_iosurface_is_non_volatile(root->_iosurface);
                [_ioSurfaceRootCond lock];
                continue;
            }
        }

        // Commit the 1 -> 0 transition now that any needed victims are already physically freed!
        root->_refCount = 0u;
        const BOOL fitsBudget =
            eligibleForIdle &&
            (_idleIoSurfaceLru.count < kNMV2IoSurfaceIdleMaxCount) &&
            (root->_totalPinBytes <= kNMV2IoSurfaceIdleMaxBytes) &&
            (_idleAndEvictingIoSurfaceBytes <= kNMV2IoSurfaceIdleMaxBytes - root->_totalPinBytes);
        if (fitsBudget) {
            root->_state = NMV2IoSurfaceRootStateIdle;
            root->_idleSinceNs = nowNs;
            root->_chargedToIdleBudget = YES;
            [_idleIoSurfaceLru addObject:root];
            _idleAndEvictingIoSurfaceBytes += root->_totalPinBytes;
            if (_idleAndEvictingIoSurfaceBytes > _diagIoSurfacePeakIdleBytes) {
                _diagIoSurfacePeakIdleBytes = _idleAndEvictingIoSurfaceBytes;
            }
            const uint64_t deadlineNs = (nowNs <= UINT64_MAX - kNMV2IoSurfaceIdleTtlNs)
                ? (nowNs + kNMV2IoSurfaceIdleTtlNs)
                : UINT64_MAX;
            [_ioSurfaceRootCond unlock];
            [self _scheduleIoSurfaceSweepForDeadlineNs:deadlineNs];
            return;
        }

        root->_state = NMV2IoSurfaceRootStateDestroying;
        root->_destroyInFlight = YES;
        root->_chargedToIdleBudget = NO;
        [_ioSurfaceRootCond unlock];
        [self _destroyMarkedIoSurfaceRoots:@[root]];
        return;
    }
}

- (void)dealloc {
#if NM_V2_HAS_AIR_COMPILER
    if (_airCompiler) {
        nm_air_compiler_destroy(_airCompiler);
        _airCompiler = nullptr;
    }
#endif
    _wavePvtMemBO = nil;
    _fiberPvtMemBO = nil;
    _transientBoPool = nil;
    _transientBoPoolBytes = 0ULL;

    if (_ioSurfaceTimerLock) {
        @synchronized(_ioSurfaceTimerLock) {
            if (_ioSurfaceSweepTimer) {
                dispatch_source_cancel(_ioSurfaceSweepTimer);
                _ioSurfaceSweepTimer = nil;
            }
            if (_ioSurfaceMemPressureSource) {
                dispatch_source_cancel(_ioSurfaceMemPressureSource);
                _ioSurfaceMemPressureSource = nil;
            }
            _ioSurfaceTimerArmedDeadlineNs = 0ULL;
        }
    }
    NSMutableArray<NMV2IoSurfaceRoot *> *toDestroy = nil;
    __attribute__((objc_precise_lifetime)) NSArray<NMV2IoSurfaceRoot *> *remainingLive = nil;
    __attribute__((objc_precise_lifetime)) NSArray *droppedTimedOut = nil;
    [_ioSurfaceRootCond lock];
    _ioSurfaceCacheClosing = YES;
    _ioSurfaceCacheEpoch += 1ULL;
    if (_idleIoSurfaceLru.count > 0) {
        toDestroy = [[NSMutableArray alloc] initWithCapacity:_idleIoSurfaceLru.count];
        for (NMV2IoSurfaceRoot *r in _idleIoSurfaceLru) {
            if (!r) continue;
            r->_state = NMV2IoSurfaceRootStateDestroying;
            r->_destroyInFlight = YES;
            [toDestroy addObject:r];
        }
        [_idleIoSurfaceLru removeAllObjects];
    }
    for (NMV2IoSurfaceRoot *r in _pendingDestroyIoSurfaceRoots) {
        if (r && !r->_destroyInFlight) {
            r->_destroyInFlight = YES;
            if (!toDestroy) toDestroy = [[NSMutableArray alloc] init];
            [toDestroy addObject:r];
        }
    }
    [_ioSurfaceRootCond broadcast];
    [_ioSurfaceRootCond unlock];

    // Destroy idle & pending roots strictly OUTSIDE `_ioSurfaceRootCond` so ARC/FFI never runs under lock!
    if (toDestroy.count > 0) {
        [self _destroyMarkedIoSurfaceRoots:toDestroy];
    }

    [_ioSurfaceRootCond lock];
    remainingLive = [_liveIoSurfaceRoots copy];
    [_liveIoSurfaceRoots removeAllObjects];
    [_idleIoSurfaceLru removeAllObjects];
    [_pendingDestroyIoSurfaceRoots removeAllObjects];
    _idleAndEvictingIoSurfaceBytes = 0ULL;
    _rwSeenIoSurfaceIds.clear();
    [_ioSurfaceRootCond broadcast];
    [_ioSurfaceRootCond unlock];

    // Drop `_timedOutRetained` and `remainingLive` strictly OUTSIDE locks: any still-leased
    // root/buffer whose `nm_v2_resource_destroy_ex` returns PENDING/FAILED automatically hands its
    // back-pointer-FREE `IOSurfaceRef` / host deallocator to `_backendBox`, avoiding any retain cycle
    // while guaranteeing unwire before release when `_backendBox` closes the kernel connection!
    droppedTimedOut = _timedOutRetained;
    _timedOutRetained = nil;
    remainingLive = nil;
    droppedTimedOut = nil;

    _liveIoSurfaceRoots = nil;
    _idleIoSurfaceLru = nil;
    _pendingDestroyIoSurfaceRoots = nil;
    _ioSurfaceRootCond = nil;
    _ioSurfaceMaintQueue = nil;
    _ioSurfaceTimerLock = nil;
    _pipelineCache = nil;
    // `_backendBox` owns `_dev` and back-pointer-free deferred IOSurface/deallocator releases.
    _dev = nullptr;
    _acceleratorPort = 0;
}
@end

static inline NMV2DeviceState *nm_v2_state(id device) {
    if (!device) return nil;
    return (NMV2DeviceState *)objc_getAssociatedObject(device, &kNMV2DeviceStateKey);
}

static inline NmV2Device *nm_v2_dev_ptr(id device, NMV2BackendBox *box) {
    if (box && box->_dev) return box->_dev;
    NMV2DeviceState *st = nm_v2_state(device);
    return (st && st->_dev) ? st->_dev : nullptr;
}

@implementation NMV2TransientBO
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_destroy(dev, _res.token_id, _res.token_generation,
                               _res.token_kind, _res.token_flags);
    }
}
@end

static inline double nm_v2_uptime_sec(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

static inline uint64_t nm_v2_next_trace_id(void) {
    static std::atomic<uint64_t> sNextId{1};
    return sNextId.fetch_add(1, std::memory_order_relaxed);
}

// P0-3: ARM64e ABI-safe dynamic SPI fallback resolver shared by NMV2MetalDevice and NMV2Object.
// Inspects the exact ObjC method encoding on the matching macOS IOGPUMetal*/_MTL* reference class
// so methods returning structs/unions/arrays (passed via x8 / HFA / x0+x1) are NEVER bound to a
// scalar-zero stub. Declines init*/alloc*/dealloc/targetDeviceInfo to avoid bogus object/null traps.
static uint64_t nm_v2_iogpu_zero_stub(id, SEL) { return 0; }
static float nm_v2_iogpu_float_zero_stub(id, SEL) { return 0.0f; }
static double nm_v2_iogpu_double_zero_stub(id, SEL) { return 0.0; }

static BOOL nm_v2_resolve_ref_instance_method(Class cls, SEL selector, const char *refClassName) {
    if (!cls || !selector || !refClassName) return NO;
    const char *sname = sel_getName(selector);
    if (!sname || sname[0] == '\0') return NO;
    if (strcmp(sname, "targetDeviceInfo") == 0 ||
        strcmp(sname, "dealloc") == 0 ||
        strncmp(sname, "init", 4) == 0 ||
        strncmp(sname, "alloc", 5) == 0) {
        return NO;
    }
    Class ref = objc_getClass(refClassName);
    Method m = ref ? class_getInstanceMethod(ref, selector) : nullptr;
    if (!m) return NO;
    const char *enc = method_getTypeEncoding(m);
    if (!enc || enc[0] == '\0') return NO;
    const char *ret = enc;
    while (*ret == 'r' || *ret == 'n' || *ret == 'N' || *ret == 'o' ||
           *ret == 'O' || *ret == 'R' || *ret == 'V' || *ret == 'A') {
        ++ret;
    }
    IMP stub = nullptr;
    switch (*ret) {
        case 'v':
        case 'c':
        case 'i':
        case 's':
        case 'l':
        case 'q':
        case 'C':
        case 'I':
        case 'S':
        case 'L':
        case 'Q':
        case 'B':
        case '@':
        case '#':
        case ':':
        case '^':
        case '*':
            stub = (IMP)nm_v2_iogpu_zero_stub;
            break;
        case 'f':
            stub = (IMP)nm_v2_iogpu_float_zero_stub;
            break;
        case 'd':
            stub = (IMP)nm_v2_iogpu_double_zero_stub;
            break;
        default:
            fprintf(stderr,
                    "[NativeAdrenoMetalV2] SPI resolver declined non-scalar -[%s %s] (ref=%s enc=%s)\n",
                    class_getName(cls), sname, refClassName, enc);
            return NO;
    }
    const BOOL added = class_addMethod(cls, selector, stub, enc);
    if (added) {
        fprintf(stderr,
                "[NativeAdrenoMetalV2] SPI fallback stub installed: -[%s %s] (ref=%s enc=%s)\n",
                class_getName(cls), sname, refClassName, enc);
    }
    return added;
}

static void nm_v2_register_spi_protocols(void);

// ============================================================================
// Common Base Object (globalTraceObjectID + P0-3 ARM64e ABI-Safe SPI Resolver)
// ============================================================================
@interface NMV2Object : NSObject {
@public
    uint64_t _globalTraceObjectID;
}
- (uint64_t)globalTraceObjectID;
+ (const char *)nmV2ReferenceIOGPUClassName;
@end

@interface NMV2ResourceGroup : NMV2Object {
@public
    NSArray *_resources;
}
- (BOOL)containsResource:(id<MTLResource>)resource;
@end

// ============================================================================
// Resource Objects: Buffer, Texture (Linear / Aliased Buffer / IOSurface), Heap
// ============================================================================
@class NMV2Heap;

@interface NMV2Buffer : NMV2Object <MTLBuffer> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NmV2ResourceInfo _res;
    NmV2ResourceInfo _rootRes;
    NMV2IoSurfaceRoot *_iosurfaceRoot;
    IOSurfaceRef _iosurface;
    NSUInteger _length;
    MTLResourceOptions _options;
    NMV2Heap *_heap;
    NSUInteger _heapOffset;
    uint64_t _heapAllocSize;
    BOOL _aliasable;
    pid_t _responsiblePid;
    uint64_t _parentGPUAddress;
    uint64_t _parentGPUSize;
    void (^_deallocator)(void *pointer, NSUInteger length);
    void *_noCopyPtr;
    NSUInteger _noCopyLen;
    BOOL _isHostImport;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2Texture : NMV2Object <MTLTexture> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NmV2ResourceInfo _res;
    NmV2ResourceInfo _rootRes; // Non-zero only when _res is a sub-view of an owned root IOSurface BO
    NMV2IoSurfaceRoot *_iosurfaceRoot; // Live refcounted IOSurface root BO holder
    NmV2ResourceInfo _plane1Res; // Non-zero for bi-planar YCbCr (420v/420f/P010) plane 1 view
    MTLTextureDescriptor *_desc;
    NMV2Buffer *_parentBuffer; // Non-nil when aliasing a parent NMV2Buffer (#179.4)
    NMV2Texture *_parentTexture; // Non-nil for texture views (Layer 6B)
    NMV2Heap *_heap; // Non-nil when sub-allocated from NMV2Heap (Layer 6C)
    NSUInteger _heapOffset;
    uint64_t _heapAllocSize;
    IOSurfaceRef _iosurface;
    NSUInteger _iosurfacePlane;
    NSUInteger _bytesPerRow;
    NSUInteger _plane1BytesPerRow;
    NSUInteger _bytesPerImage;
    NSUInteger _bufferOffset;
    NSUInteger _baseMipLevel;
    NSUInteger _baseArrayLayer;
    NSUInteger _parentRelativeLevel;
    NSUInteger _parentRelativeSlice;
    uint32_t _layerSizeBytes;
    uint32_t _hwDescWidth;
    uint32_t _hwDescHeight;
    uint32_t _hwDescStride;
    uint32_t _hwDescMips;
    float _minLodClamp;
    uint8_t _swizzle[4];
    NmV2LinearMipLayout _mipLayout;
    BOOL _hasMipLayout;
    uint16_t _nmPixelFormat;
    uint16_t _layout;
    BOOL _gpuReadOnly;
    BOOL _aliasable;
    pid_t _responsiblePid;
}
@property(copy, nullable) NSString *label;
- (BOOL)_packA740Descriptor:(uint32_t[16])outDwords;
@end

@interface NMV2Heap : NMV2Object <MTLHeap> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NmV2ResourceInfo _res;
    MTLHeapDescriptor *_desc;
    std::vector<std::pair<uint64_t, uint64_t>> _freeRanges;
    uint64_t _usedBytes;
}
@property(copy, nullable) NSString *label;
- (BOOL)_allocateOffset:(uint64_t *)outOffset
                   size:(uint64_t)size
                  align:(uint64_t)align
         explicitOffset:(NSUInteger)explicitOff
      hasExplicitOffset:(BOOL)hasExplicit;
- (void)_reclaimAliasableRangeOffset:(uint64_t)offset size:(uint64_t)size;
@end

// ============================================================================
// Shader / Pipeline / State / Sync Objects
// ============================================================================
static constexpr uint32_t kNMV2MaxInlineSamplers = 16;

struct NMV2InlineSamplerSlot {
    uint32_t slot;          // 176..191
    uint32_t dwords[16];    // Pre-packed A740 64B sampler descriptor
};

struct NMV2FlatStitchArg {
    uint32_t isInput;
    uint32_t index;
};

struct NMV2FlatStitchNode {
    std::string calleeName;
    std::vector<NMV2FlatStitchArg> args;
};

@class NMV2Function;

@interface NMV2StitchGraphData : NSObject {
@public
    NSString *_symbolName;
    std::vector<NMV2FlatStitchNode> _nodes;
    uint32_t _outputNodeIndex;
    NSArray<NMV2Function *> *_functions;
}
@end
@implementation NMV2StitchGraphData
@end

@interface NMV2FunctionConstant : MTLFunctionConstant {
@public
    NSString *_name;
    MTLDataType _type;
    NSUInteger _index;
    BOOL _required;
}
@end

@interface NMV2Function : NMV2Object <MTLFunction> {
@public
    __weak id<MTLDevice> _device;
    NSString *_name;
    NSString *_specializedName;
    MTLFunctionType _functionType;
    MTLFunctionOptions _options;
    NSData *_metallibData; // Optional raw MTLB/FAT32 bytes for on-demand air-to-nir compilation
    BOOL _isStitched;
    NMV2StitchGraphData *_stitchData;
    MTLFunctionConstantValues *_constantValuesSnapshot;
    NSDictionary<NSString *, MTLFunctionConstant *> *_functionConstantsDictionary;
    NSSet<NSNumber *> *_declaredFunctionConstantIndices;
    BOOL _hasFunctionConstantMetadata;
    NSData *_ir3Bytecode;  // Must be non-empty compiled A740 IR3 before PSO creation (Contract 7)
    NSData *_immWordsData; // Optional IR3 immediate constant words (multiple of 4B)
    uint32_t _immConstOffsetVec4;
    int32_t _constsUboIdx;
    uint32_t _constantDataOffset;
    uint32_t _constantDataSize;
    uint32_t _constlenVec4s;
    uint32_t _instrlenBlocks;
    uint32_t _fullRegs;
    uint32_t _halfRegs;
    uint32_t _branchstack;
    uint32_t _sharedSizeBytes;
    uint32_t _pvtmemSizeBytes;
    BOOL _pvtmemPerWave;
    uint32_t _vsDriverParamOffsetVec4;
    uint32_t _vsDriverParamDwords;
    BOOL _vsWritesPsize;
    uint32_t _vsClipMask;
    uint32_t _shaderFlags;
    // Compute system-value regids (initialized to 0xFC in -init, #199.2).
    uint32_t _csLocalIdRegid;
    uint32_t _csWgidConstid;
    uint32_t _csWgsizeConstid;
    uint32_t _csNumWorkgroupsConstid;
    // Graphics VS/FS linkage metadata (initialized to 0xFC/255 in -init so r0.x==0 is valid, #199.2).
    uint32_t _vpcStride;
    uint32_t _posLoc;
    uint32_t _psizeLoc;
    uint32_t _numNonposVar;
    uint32_t _vsOutCount;
    uint32_t _vfdVertexRegid;
    uint32_t _vfdInstanceRegid;
    uint32_t _psIjPerspPixelRegid;
    uint32_t _psOutputRegid;
    uint32_t _psSysvalRegs;
    uint32_t _fsMrtRegid[8];
    uint32_t _fsMrtHalfMask;
    uint32_t _fsDepthRegid;
    uint32_t _fsSmaskOutRegid;
    // P0-1 full FS sysval / barycentric / VPC reflection fields (unused regids = 0xFC, locs = 255).
    uint32_t _fsFragcoordCompmask;
    uint32_t _fsFaceRegid;
    uint32_t _fsSampleIdRegid;
    uint32_t _fsSampleMaskInRegid;
    uint32_t _fsCoordXyRegid;
    uint32_t _fsCoordZwRegid;
    uint32_t _fsStencilrefRegid;
    uint32_t _fsIjRegid[7];
    uint32_t _fsLinkFlags;
    uint32_t _vsOutReg[4];
    uint32_t _vsVpcDst[4];
    NmV2FsPrefetchDesc _fsPrefetch;
    NMV2InlineSamplerSlot _inlineSamplers[kNMV2MaxInlineSamplers];
    uint32_t _inlineSamplerCount;
    // Binding reflection bitmasks (#203.1 UBO vs SSBO, #203.4 R/W hazard tracking,
    // Layer 2 FB fetch mask, #206 subgroup_size & argbuf slot detection).
    uint32_t _uboSlotMask;
    uint32_t _rwBufSlotMask;
    uint64_t _rwTexSlotMaskLo;
    uint64_t _rwTexSlotMaskHi;
    uint32_t _fbFetchMask;
    uint32_t _subgroupSize;
    BOOL _usesArgbufSlots;
    BOOL _usesDescSet1;
    BOOL _hasBindingReflection;
    uint8_t _bitCodeHash[32];
    uint8_t _fcHash[32];
#if NM_V2_HAS_AIR_COMPILER
    NmAirCompiledShader _airCompiled;
    BOOL _hasAirCompiled;
#endif
}
@property(copy, nullable) NSString *label;
- (const void *)bitCodeHash;
- (void)_ensureFunctionConstantMetadata;
@end

@interface NMV2FunctionHandle : NMV2Object <MTLFunctionHandle> {
@public
    __weak id<MTLDevice> _device;
    NMV2Function *_function;
    MTLFunctionType _functionType;
    NSString *_name;
}
@end

@interface NMV2VisibleFunctionTable : NMV2Object <MTLVisibleFunctionTable> {
@public
    __weak id<MTLDevice> _device;
    NSUInteger _functionCount;
    NSMutableArray *_entries;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2Library : NMV2Object <MTLLibrary> {
@public
    __weak id<MTLDevice> _device;
    NSData *_metallibData;
    NSMutableDictionary<NSString *, NMV2Function *> *_functions;
    BOOL _shaderValidationEnabled;
    NSString *_overrideTriple;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2ComputePipelineState : NMV2Object <MTLComputePipelineState> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NMV2Function *_function;
    NSArray<NMV2Function *> *_linkedFunctions;
    NmV2ResourceInfo _shaderRes;
    NMV2TransientBO *_pvtmemBO;
    uint32_t _pvtmemSizePerItem;
    uint32_t _pvtmemTotalSize;
    BOOL _pvtmemPerWave;
    BOOL _hasAirCompiled;
    uint32_t _constlenVec4s;
    uint32_t _instrlenBlocks;
    uint32_t _fullRegs;
    uint32_t _halfRegs;
    uint32_t _branchstack;
    uint32_t _sharedSizeBytes;
    uint32_t _threadsizeMode;
    uint32_t _reflectFlags;
    uint32_t _localIdRegid;
    uint32_t _wgidConstid;
    uint32_t _wgsizeConstid;
    uint32_t _wgoffsetConstid;
    int32_t _constsUboIdx;
    uint32_t _constantDataOffset;
    uint32_t _constantDataSize;
    NSData *_immWords;
    uint32_t _immConstOffsetVec4;
    uint32_t _uboSlotMask;
    uint32_t _rwBufSlotMask;
    uint64_t _rwTexSlotMaskLo;
    uint64_t _rwTexSlotMaskHi;
    uint32_t _subgroupSize;
    BOOL _usesArgbufSlots;
    BOOL _hasBindingReflection;
    NMV2InlineSamplerSlot _inlineSamplers[kNMV2MaxInlineSamplers];
    uint32_t _inlineSamplerCount;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

static constexpr uint32_t kNMV2MaxVertexBindings = 8;
static constexpr uint32_t kNMV2MaxVertexAttrs = 8;

@interface NMV2RenderPipelineState : NMV2Object <MTLRenderPipelineState> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NMV2Function *_vertexFunction;
    NMV2Function *_fragmentFunction;
    NSArray<NMV2Function *> *_vertexLinkedFunctions;
    NSArray<NMV2Function *> *_fragmentLinkedFunctions;
    NmV2ResourceInfo _vsRes;
    NmV2ResourceInfo _fsRes;
    NMV2TransientBO *_vsPvtMemBO;
    NMV2TransientBO *_fsPvtMemBO;
    NmV2RenderPipelineDesc _descTemplate;
    NmV2RenderPipelineMrtExt _mrtExt;
    BOOL _hasMrtExt;
    NmV2RenderPipelineLinkageExt _linkageExt;
    BOOL _hasLinkageExt;
    NmV2RenderPipelineExt2 _ext2;
    BOOL _hasExt2;
    NmV2FsPrefetchDesc _fsPrefetch;
    int32_t _vsConstsUboIdx;
    uint32_t _vsConstantDataOffset;
    uint32_t _vsConstantDataSize;
    int32_t _fsConstsUboIdx;
    uint32_t _fsConstantDataOffset;
    uint32_t _fsConstantDataSize;
    NSData *_vsImmWords;
    uint32_t _vsImmConstOffsetVec4;
    NSData *_fsImmWords;
    uint32_t _fsImmConstOffsetVec4;
    uint32_t _uboSlotMask;
    uint32_t _rwBufSlotMask;
    uint64_t _rwTexSlotMaskLo;
    uint64_t _rwTexSlotMaskHi;
    uint32_t _vsUboSlotMask;
    uint32_t _vsRwBufSlotMask;
    uint64_t _vsRwTexSlotMaskLo;
    uint64_t _vsRwTexSlotMaskHi;
    uint32_t _fsUboSlotMask;
    uint32_t _fsRwBufSlotMask;
    uint64_t _fsRwTexSlotMaskLo;
    uint64_t _fsRwTexSlotMaskHi;
    uint32_t _fsFbFetchMask;
    BOOL _usesArgbufSlots;
    BOOL _vsUsesArgbufSlots;
    BOOL _fsUsesArgbufSlots;
    BOOL _fsUsesDescSet1;
    BOOL _hasBindingReflection;
    BOOL _vsHasBindingReflection;
    BOOL _fsHasBindingReflection;
    NMV2InlineSamplerSlot _inlineSamplers[kNMV2MaxInlineSamplers];
    uint32_t _inlineSamplerCount;
    NMV2InlineSamplerSlot _vsInlineSamplers[kNMV2MaxInlineSamplers];
    uint32_t _vsInlineSamplerCount;
    NMV2InlineSamplerSlot _fsInlineSamplers[kNMV2MaxInlineSamplers];
    uint32_t _fsInlineSamplerCount;
    uint32_t _vertexBindingSlotMap[kNMV2MaxVertexBindings];
    uint32_t _vertexBindingStrides[kNMV2MaxVertexBindings];
    uint32_t _vertexBindingPerInstance[kNMV2MaxVertexBindings];
    uint32_t _vertexBindingCount;
    NmV2VertexAttrDesc _vertexAttrs[kNMV2MaxVertexAttrs];
    uint32_t _vertexAttrCount;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2SamplerState : NMV2Object <MTLSamplerState> {
@public
    __weak id<MTLDevice> _device;
    uint32_t _a740Descriptor[16];
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2DepthStencilState : NMV2Object <MTLDepthStencilState> {
@public
    __weak id<MTLDevice> _device;
    uint32_t _depthTestEnable;
    uint32_t _depthWriteEnable;
    uint32_t _depthCompareFunc;
    uint32_t _stencilEnable;
    uint32_t _stencilFrontWord;
    uint32_t _stencilBackWord;
    uint8_t _stencilFrontReadMask;
    uint8_t _stencilBackReadMask;
    uint8_t _stencilFrontWriteMask;
    uint8_t _stencilBackWriteMask;
    NSString *_label;
}
@property(readonly, nullable) NSString *label;
@end

@interface NMV2Event : NMV2Object <MTLEvent> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NSCondition *_cond;
    uint64_t _signaledValue;
    NmV2ResourceInfo _eventRes;
    BOOL _enableBarrier;
}
@property(copy, nullable) NSString *label;
- (BOOL)_waitForValue:(uint64_t)targetValue timeoutSeconds:(double)timeoutSec;
- (void)_signalFromGpuOrCpu:(uint64_t)newValue;
@end

@interface NMV2SharedEventListenerEntry : NSObject {
@public
    uint64_t _targetValue;
    dispatch_queue_t _queue;
    MTLSharedEventNotificationBlock _block;
}
@end
@implementation NMV2SharedEventListenerEntry
@end

@interface NMV2SharedEvent : NMV2Event <MTLSharedEvent> {
@public
    NSMutableArray<NMV2SharedEventListenerEntry *> *_listeners;
}
@property uint64_t signaledValue;
@end

@interface NMV2Fence : NMV2Object <MTLFence> {
@public
    __weak id<MTLDevice> _device;
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2BinaryArchive : NMV2Object <MTLBinaryArchive> {
@public
    __weak id<MTLDevice> _device;
}
@property(copy, nullable) NSString *label;
@end

// ============================================================================
// Queue, CommandBuffer, Blit & Compute Encoders
// ============================================================================
static char kNMV2SubmitQueueKey = 0;
static char kNMV2CustomCompQueueKey = 0;
static thread_local const void *tNMV2ActiveSubmitQueue = nullptr;
static thread_local const void *tNMV2ActiveCallbackQueue = nullptr;
static thread_local const void *tNMV2ActiveScheduledCB = nullptr;
static thread_local const void *tNMV2ActiveCompletedCB = nullptr;

struct NMV2ThreadPtrScope {
    const void **slot;
    const void *prev;
    NMV2ThreadPtrScope(const void **s, const void *v) : slot(s), prev(*s) { *slot = v; }
    ~NMV2ThreadPtrScope() { *slot = prev; }
};

@class NMV2CommandBuffer;

@interface NMV2CommandQueue : NMV2Object <MTLCommandQueue> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    dispatch_queue_t _submitQueue;
    dispatch_queue_t _callbackQueue;
    dispatch_queue_t _completionQueue;
    dispatch_queue_t _submissionQueue;
    NSCondition *_queueCond;
    NSMutableArray<NMV2CommandBuffer *> *_enqueuedOrder; // D2-P0.3: preserves strict Metal enqueue() order
    NSMutableArray<NMV2CommandBuffer *> *_readyToSubmit; // Strict FIFO ready prefix awaiting single submitter
    NSMutableSet<NMV2CommandBuffer *> *_inFlightCommitted; // Committed CBs whose submit has not yet finished
    NMV2CommandBuffer *_currentExecutingCB;              // Single CB currently inside _executeCommitOnSubmitQueue
    BOOL _submitExecuting;                               // YES strictly while a thread is inside _executeCommitOnSubmitQueue
    BOOL _submitWorkerDispatched;                        // YES while a _drainSubmitWorker block is queued/running on _submitQueue
    uint64_t _issuedSubmitSeq;                           // Monotonic seq assigned on entering _readyToSubmit
    uint64_t _finishedSubmitSeq;                         // Highest seq whose _executeCommitOnSubmitQueue returned
    uint32_t _pendingSubmitCount;                        // Ready + running CB count (protected by _queueCond)
    uint32_t _pendingEventWaitSubmitCount;               // Ready + running CBs with _waitFlagAtCommit (protected by _queueCond)
    NSUInteger _maxCommandBufferCount;
    NSUInteger _gpuPriority;
    NSUInteger _bgPriority;
    pid_t _responsiblePid;
    int _backgroundTrackingPID;
    BOOL _profilingEnabled;
    BOOL _statEnabled;
    BOOL _executionEnabled;
    BOOL _skipRender;
    uint64_t _statOptions;
    uint64_t _statLocations;
    NSUInteger _numInternalSampleCounters;
    NSUInteger _numRequestedCounters;
    id _counterInfo;
}
@property(copy, nullable) NSString *label;
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset;
- (NSUInteger)getGPUPriority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority;
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset;
- (NSUInteger)getBackgroundGPUPriority;
- (BOOL)_setGPUPriority:(NSUInteger)priority backgroundPriority:(NSUInteger)bgPriority;
- (void)setResponsibleProcess:(pid_t)pid;
- (void)setCompletionQueue:(dispatch_queue_t)queue;
- (dispatch_queue_t)completionQueue;
- (void)setSubmissionQueue:(dispatch_queue_t)queue;
- (dispatch_queue_t)commitQueue;
- (void)_commitBuffer:(NMV2CommandBuffer *)cb preferInline:(BOOL)preferInline;
- (void)_takeOverReadyOnSubmitQueueUpTo:(NMV2CommandBuffer *)targetCb;
- (void)_drainSubmitWorker;
@end

@interface NMV2PendingEventOp : NSObject {
@public
    NMV2Event *_event;
    uint64_t _value;
}
@end
@implementation NMV2PendingEventOp
@end

enum : uint32_t {
    kNMV2PresentNow = 0,
    kNMV2PresentAtTime = 1,
    kNMV2PresentAfterMinDuration = 2,
};

@interface NMV2PendingPresent : NSObject {
@public
    id<MTLDrawable> _drawable;
    NMV2Texture *_texture;
    uint32_t _mode;
    double _param;
}
@end
@implementation NMV2PendingPresent
@end

enum : uint32_t {
    kNMV2SegGpuBatch = 0,
    kNMV2SegWaitEvent = 1,
    kNMV2SegCpuBlit = 2,
};

// D2-P0.3 / D2-P0.4: Ordered command buffer execution segment so cross-queue event waits
// (`signal X` then `wait Y`) never deadlock and unaligned CPU blit fallbacks NEVER execute
// or mutate target resources until commit!
@interface NMV2CmdSegment : NSObject {
@public
    uint32_t _kind;
    NmV2CommandBatch *_batch; // owned when _kind == kNMV2SegGpuBatch
    NSMutableArray<NMV2PendingEventOp *> *_signals; // signaled upon completion of this GPU segment
    NMV2Event *_waitEvent; // used when _kind == kNMV2SegWaitEvent
    uint64_t _waitValue;
    BOOL (^_cpuAction)(NMV2DeviceState *st, NSError **outErr); // used when _kind == kNMV2SegCpuBlit
    uint64_t _cpuWriteRootToken; // root BO token written by _cpuAction (0 = unknown/conservative)
    uint32_t _cpuWriteIosurfaceId; // non-zero when _cpuAction writes an IOSurface-backed resource
}
@end
@implementation NMV2CmdSegment
- (void)dealloc {
    if (_batch) {
        nm_v2_batch_destroy(_batch);
        _batch = nullptr;
    }
}
@end

@interface NMV2CommandBuffer : NMV2Object <MTLCommandBuffer> {
@public
    __weak id<MTLDevice> _device;
    NMV2BackendBox *_backendBox;
    NMV2CommandQueue *_queue;
    NmV2CommandBatch *_batch;
    uint64_t _fenceValue;
    MTLCommandBufferStatus _status;
    NSError *_error;
    NSMutableDictionary *_userDictionary;
    NSMutableArray<MTLCommandBufferHandler> *_scheduledHandlers;
    NSMutableArray<MTLCommandBufferHandler> *_completedHandlers;
    NSMutableArray<NMV2PendingPresent *> *_presentedDrawables;
    NSMutableArray<NMV2PendingEventOp *> *_pendingEventWaits;
    NSMutableArray<NMV2PendingEventOp *> *_pendingEventSignals;
    NSMutableArray<NMV2CmdSegment *> *_segments;
    NSMutableArray *_retainedObjects;
    NMV2TransientBO *_dataArenaChunk;
    uint64_t _dataArenaOffset;
    BOOL _dataArenaMarkedForBatch;
    NMV2TransientBO *_descArenaChunk;
    uint64_t _descArenaOffset;
    BOOL _descArenaMarkedForBatch;
    NSCondition *_waitCond;
    dispatch_queue_t _resolvedCallbackQueue;
    const void *_resolvedCallbackQueuePtr;
    BOOL _submitDone;
    BOOL _completionStatePublished;
    BOOL _scheduledHandlersDone;
    BOOL _completedHandlersDone;
    BOOL _schedHandlersSealed;
    BOOL _compHandlersSealed;
    BOOL _schedDrainerActive;
    BOOL _compDrainerActive;
    BOOL _schedDispatchInFlight;
    BOOL _completePendingAfterSched;
    BOOL _committingTailBatch;
    BOOL _enqueuedInQueue;
    BOOL _committedFlag;
    BOOL _queuedForSubmit;
    BOOL _waitFlagAtCommit;
    BOOL _hasSegmentsAtCommit;
    uint64_t _submitSeq;
    BOOL _completing;
    BOOL _finished;
    BOOL _hasGpuCommands;
    BOOL _hasEventWaits;
    BOOL _retainedReferences;
    uint32_t _diagDrawCount;
    uint32_t _diagDispatchCount;
    MTLCommandBufferErrorOption _errorOptions;
    BOOL _profilingEnabled;
    BOOL _sharedIndirectionTable;
    uint64_t _protectionOptions;
    id _logs;
    id _privateData;
    NSUInteger _privateDataOffset;
    id _privateLoggingBuffer;
    CFTimeInterval _kernelStartTime;
    CFTimeInterval _kernelEndTime;
    CFTimeInterval _gpuStartTime;
    CFTimeInterval _gpuEndTime;
}
@property(copy, nullable) NSString *label;
- (NSMutableDictionary *)userDictionary;
- (void)configWithCommandBufferDescriptor:(MTLCommandBufferDescriptor *)descriptor;
- (BOOL)_sealCurrentBatchSegment;
- (BOOL)_appendDeferredCpuBlit:(BOOL (^)(NMV2DeviceState *st, NSError **outErr))block;
- (BOOL)_appendDeferredCpuBlitToRootToken:(uint64_t)dstRootToken
                              iosurfaceId:(uint32_t)dstIosurfaceId
                                    block:(BOOL (^)(NMV2DeviceState *st, NSError **outErr))block;
- (NMV2TransientBO *)_allocDataArenaSlice:(const void *)initBytes
                                  byteLen:(size_t)byteLen
                               allocBytes:(size_t)allocBytes
                                outOffset:(uint64_t *)outOffset;
- (NMV2TransientBO *)_allocDescArenaSliceBytes:(size_t)poolBytes
                                     outOffset:(uint64_t *)outOffset;
- (void)_executeCommitOnSubmitQueue;
- (void)_completeWithWaitCode:(int32_t)wrc
                 fenceRetired:(BOOL)fenceRetired
                  deviceState:(NMV2DeviceState *)capturedState;
@end

@interface NMV2BlitCommandEncoder : NMV2Object <MTLBlitCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
}
@property(copy, nullable) NSString *label;
@end

static constexpr uint32_t kNMV2MaxComputeBufferSlots = 31;
static constexpr uint32_t kNMV2MaxTextureSlots = 128;
static constexpr uint32_t kNMV2MaxSamplerSlots = 16;
static constexpr uint32_t kNMV2MaxViewports = 16;

@interface NMV2ComputeCommandEncoder : NMV2Object <MTLComputeCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
    MTLDispatchType _dispatchType;
    NMV2ComputePipelineState *_pipeline;
    uint32_t _threadgroupMemLengths[kNMV2MaxComputeBufferSlots];
    BOOL _computePipelineDirty;
    NMV2Buffer *_boundBuffers[kNMV2MaxComputeBufferSlots];
    NMV2TransientBO *_boundTransientBuffers[kNMV2MaxComputeBufferSlots];
    uint64_t _boundOffsets[kNMV2MaxComputeBufferSlots];
    uint64_t _boundSizes[kNMV2MaxComputeBufferSlots];
    NMV2Texture *_boundTextures[kNMV2MaxTextureSlots];
    NMV2SamplerState *_boundSamplers[kNMV2MaxSamplerSlots];
    NMV2VisibleFunctionTable *_boundVFTs[kNMV2MaxComputeBufferSlots];
    NSData *_boundInlineBytes[kNMV2MaxComputeBufferSlots];
}
@property(copy, nullable) NSString *label;
@end

@interface NMV2RenderCommandEncoder : NMV2Object <MTLRenderCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
    NMV2RenderPipelineState *_pipeline;
    NMV2DepthStencilState *_depthStencil;
    NMV2Texture *_colorAttachments[8];
    MTLViewport _viewports[kNMV2MaxViewports];
    MTLScissorRect _scissors[kNMV2MaxViewports];
    uint32_t _viewportCount;
    uint32_t _scissorCount;
    uint32_t _renderWidth;
    uint32_t _renderHeight;
    uint32_t _cullMode;
    uint32_t _frontFacingCw;
    uint32_t _fillMode;
    uint8_t _stencilFrontRef;
    uint8_t _stencilBackRef;
    float _depthBias;
    float _depthSlopeScale;
    float _depthBiasClamp;
    uint32_t _depthClipClamp;
    BOOL _depthBiasDirty;
    BOOL _pipelineStateDirty;
    BOOL _depthStencilDirty;
    BOOL _vertexBuffersDirty;
    BOOL _bindlessDirty;
    BOOL _hasDrawnInPass;
    BOOL _ended;
    // Phase 3 Layer 8A: Stage-isolated bindless tables:
    // VS -> SP_GFX_BINDLESS_BASE[0] (desc_set=0), FS -> SP_GFX_BINDLESS_BASE[1] (desc_set=1)
    // (fallback to unified desc_set=0 for synthetic non-AIR pipelines).
    NMV2Buffer *_vertexBuffers[kNMV2MaxComputeBufferSlots];
    NMV2TransientBO *_vertexTransientBuffers[kNMV2MaxComputeBufferSlots];
    uint64_t _vertexOffsets[kNMV2MaxComputeBufferSlots];
    uint64_t _vertexSizes[kNMV2MaxComputeBufferSlots];
    NMV2Texture *_vertexTextures[kNMV2MaxTextureSlots];
    NMV2SamplerState *_vertexSamplers[kNMV2MaxSamplerSlots];
    NMV2VisibleFunctionTable *_vertexVFTs[kNMV2MaxComputeBufferSlots];
    NMV2Buffer *_fragmentBuffers[kNMV2MaxComputeBufferSlots];
    NMV2TransientBO *_fragmentTransientBuffers[kNMV2MaxComputeBufferSlots];
    uint64_t _fragmentOffsets[kNMV2MaxComputeBufferSlots];
    uint64_t _fragmentSizes[kNMV2MaxComputeBufferSlots];
    NMV2Texture *_fragmentTextures[kNMV2MaxTextureSlots];
    NMV2SamplerState *_fragmentSamplers[kNMV2MaxSamplerSlots];
    NMV2VisibleFunctionTable *_fragmentVFTs[kNMV2MaxComputeBufferSlots];
}
@property(copy, nullable) NSString *label;
- (void)_flushViewportsAndScissors;
@end

// Method template class copied onto our dynamic `_MTLDevice` subclass `"NMV2MetalDevice"`.
@interface NMV2DeviceMethods : NSObject
@end

// Principal discovery shell (`MetalPluginClassName` in Info.plist).
@interface NativeAdrenoMetalDevice : IOGPUMetalDevice
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

// ============================================================================
// Implementations
// ============================================================================
// Metal 3/4 protocols declare 300+ optional/advanced SPIs (MTL4Compiler, MTLTensor, etc.);
// unimplemented selectors are intentionally omitted in Phase 2 and surfaced cleanly via ObjC runtime.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wobjc-protocol-property-synthesis"

@implementation NMV2Object
+ (void)initialize {
    if (self == [NMV2Object class]) {
        nm_v2_register_spi_protocols();
    }
}
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _globalTraceObjectID = nm_v2_next_trace_id();
    return self;
}
- (uint64_t)globalTraceObjectID {
    return _globalTraceObjectID;
}
+ (const char *)nmV2ReferenceIOGPUClassName {
    return nullptr;
}
+ (BOOL)resolveInstanceMethod:(SEL)sel {
    const char *refName = [self nmV2ReferenceIOGPUClassName];
    if (refName && nm_v2_resolve_ref_instance_method(self, sel, refName)) {
        return YES;
    }
    return [super resolveInstanceMethod:sel];
}
@end

@implementation NMV2ResourceGroup
- (BOOL)containsResource:(id<MTLResource>)resource {
    if (!resource || !_resources) return NO;
    return [_resources containsObject:resource];
}
@end

@implementation NMV2Buffer
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalBuffer"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)length { return _length; }
- (void *)contents {
    return ([self storageMode] == MTLStorageModePrivate) ? nullptr : _res.cpu_ptr;
}
- (uint64_t)gpuAddress { return _res.gpu_va; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_res.gpu_va}; }
- (uint64_t)allocationID { return _res.token_id; }
- (NSUInteger)allocatedSize { return (NSUInteger)_res.size_bytes; }
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)((_options & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
}
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)((_options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLResourceOptions)unfilteredResourceOptions { return _options; }
- (NSUInteger)protectionOptions { return 0; }
- (NSUInteger)resourceIndex { return 0; }
- (MTLBufferSparseTier)sparseBufferTier { return MTLBufferSparseTierNone; }
- (IOSurfaceRef)iosurface { return _iosurface; }
- (IOSurfaceRef)_aneIOSurface { return _iosurface; }
- (uint64_t)parentGPUAddress { return _parentGPUAddress ? _parentGPUAddress : _res.gpu_va; }
- (void)setParentGPUAddress:(uint64_t)addr { _parentGPUAddress = addr; }
- (uint64_t)parentGPUSize { return _parentGPUSize ? _parentGPUSize : (uint64_t)_length; }
- (void)setParentGPUSize:(uint64_t)sz { _parentGPUSize = sz; }
- (BOOL)detachBacking { return NO; }
- (void)addDebugMarker:(NSString *)marker range:(NSRange)range { (void)marker; (void)range; }
- (void)removeAllDebugMarkers {}
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (BOOL)isPurgeable { return NO; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev) {
        (void)nm_v2_device_wait_idle(dev, 5000000000ULL);
    }
}
- (BOOL)doesAliasResource:(id<MTLResource>)resource {
    if (!resource) return NO;
    if (resource == self) return YES;
    if ([resource isKindOfClass:[NMV2Buffer class]]) {
        NMV2Buffer *o = (NMV2Buffer *)resource;
        if (_heap && o->_heap == _heap && _heapAllocSize > 0 && o->_heapAllocSize > 0) {
            return (_heapOffset < o->_heapOffset + o->_heapAllocSize) &&
                   (o->_heapOffset < _heapOffset + _heapAllocSize);
        }
        if (_res.gpu_va != 0 && o->_res.gpu_va != 0 && _length > 0 && o->_length > 0) {
            return (_res.gpu_va < o->_res.gpu_va + o->_length) &&
                   (o->_res.gpu_va < _res.gpu_va + _length);
        }
    } else if ([resource isKindOfClass:[NMV2Texture class]]) {
        NMV2Texture *o = (NMV2Texture *)resource;
        if (o->_parentBuffer == self) return YES;
        if (_heap && o->_heap == _heap && _heapAllocSize > 0 && o->_heapAllocSize > 0) {
            return (_heapOffset < o->_heapOffset + o->_heapAllocSize) &&
                   (o->_heapOffset < _heapOffset + _heapAllocSize);
        }
        if (_res.gpu_va != 0 && o->_res.gpu_va != 0 && _length > 0 && o->_res.size_bytes > 0) {
            return (_res.gpu_va < o->_res.gpu_va + o->_res.size_bytes) &&
                   (o->_res.gpu_va < _res.gpu_va + _length);
        }
    }
    return NO;
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> __nonnull [__nonnull])resources count:(NSUInteger)count {
    if (!resources) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if ([self doesAliasResource:resources[i]]) return YES;
    }
    return NO;
}
- (BOOL)doesAliasAllResources:(const id<MTLResource> __nonnull [__nonnull])resources count:(NSUInteger)count {
    if (!resources || count == 0) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if (![self doesAliasResource:resources[i]]) return NO;
    }
    return YES;
}
- (void)makeAliasable {
    if (!_heap || _aliasable) return;
    _aliasable = YES;
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_make_aliasable(dev, _res.token_id, _res.token_generation,
                                      _res.token_kind, _res.token_flags);
    }
    [_heap _reclaimAliasableRangeOffset:_heapOffset size:_heapAllocSize];
}
- (BOOL)isAliasable { return _aliasable; }
- (pid_t)responsibleProcess { return _responsiblePid; }
- (void)setResponsibleProcess:(pid_t)pid { _responsiblePid = pid; }
- (int)setOwnerWithIdentity:(uint32_t)identity { (void)identity; return 46 /* KERN_NOT_SUPPORTED */; }
- (void)didModifyRange:(NSRange)range {
    (void)range;
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage {
    // True zero-copy aliased texture view over `self`, honoring multi-slice array / 3D bytesPerImage.
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (!dev || !desc || desc.width == 0 || desc.height == 0 || _res.token_id == 0) {
        return nil;
    }
    if (desc.sampleCount > 1 || (desc.mipmapLevelCount > 1)) {
        return nil;
    }
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    if (fmt == NM_FMT_NONE) return nil;
    const NSUInteger bpr = bytesPerRow
        ? bytesPerRow
        : (NSUInteger)nm_v2_required_linear_bytes_per_row(fmt, (uint32_t)desc.width);
    if (bpr == 0 || desc.height > (NSUInteger)(UINT64_MAX / bpr)) {
        return nil;
    }
    const uint64_t minSliceBytes = (uint64_t)bpr * (uint64_t)desc.height;
    const NSUInteger zOrLayers = (desc.textureType == MTLTextureType3D)
        ? (desc.depth ? desc.depth : 1)
        : nm_v2_total_slices_for_desc(desc);
    const uint64_t sliceStride = (bytesPerImage >= minSliceBytes)
        ? (uint64_t)bytesPerImage
        : ((zOrLayers > 1) ? ((minSliceBytes + 4095ULL) & ~4095ULL) : minSliceBytes);
    if (sliceStride == 0 || zOrLayers > (NSUInteger)(UINT64_MAX / sliceStride)) {
        return nil;
    }
    const uint64_t viewBytes = sliceStride * (uint64_t)zOrLayers;
    if (offset > _length || viewBytes > (uint64_t)(_length - offset)) {
        return nil;
    }
    NmV2ResourceInfo viewInfo{};
    if (nm_v2_resource_create_view(dev, _res.token_id, _res.token_generation,
                                   _res.token_kind, _res.token_flags,
                                   NM_RES_TEXTURE_2D, (uint64_t)offset, viewBytes,
                                   fmt, (uint32_t)desc.width, (uint32_t)desc.height,
                                   (uint32_t)bpr, &viewInfo) != NM_V2_OK) {
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = _device;
    tex->_backendBox = _backendBox;
    tex->_parentBuffer = self;
    tex->_res = viewInfo;
    tex->_desc = [desc copy];
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = (NSUInteger)sliceStride;
    // Stage B Run #9: single-layer linear 1D/2D buffer-backed textures (e.g. glyph/mask atlases)
    // can have non-4K `bytesPerRow * height`; only set `_layerSizeBytes` for multi-layer/3D/Cube.
    const BOOL multiLayer = (zOrLayers > 1) ||
        (desc.textureType == MTLTextureType3D) ||
        (desc.textureType == MTLTextureTypeCube) ||
        (desc.textureType == MTLTextureTypeCubeArray);
    tex->_layerSizeBytes = (multiLayer && sliceStride <= UINT32_MAX) ? (uint32_t)sliceStride : 0u;
    tex->_bufferOffset = offset;
    tex->_nmPixelFormat = fmt;
    nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
    return tex;
}
- (id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                         offset:(NSUInteger)offset
                                    bytesPerRow:(NSUInteger)bytesPerRow {
    return [self newLinearTextureWithDescriptor:desc offset:offset bytesPerRow:bytesPerRow bytesPerImage:0];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow {
    return [self newLinearTextureWithDescriptor:desc offset:offset bytesPerRow:bytesPerRow bytesPerImage:0];
}
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    uint32_t hostDestroyStatus = NM_V2_DESTROY_FREED;
    if (dev) {
        if (_res.token_id != 0) {
            if (_isHostImport) {
                (void)nm_v2_resource_destroy_ex(dev, _res.token_id, _res.token_generation,
                                                _res.token_kind, _res.token_flags,
                                                &hostDestroyStatus);
                if (hostDestroyStatus == NM_V2_DESTROY_PENDING) {
                    if (nm_v2_device_wait_idle(dev, 5000000000ULL) == NM_V2_OK) {
                        (void)nm_v2_resource_destroy_ex(dev, _res.token_id, _res.token_generation,
                                                        _res.token_kind, _res.token_flags,
                                                        &hostDestroyStatus);
                    }
                } else if (hostDestroyStatus == NM_V2_DESTROY_FAILED) {
                    (void)nm_v2_resource_destroy_ex(dev, _res.token_id, _res.token_generation,
                                                    _res.token_kind, _res.token_flags,
                                                    &hostDestroyStatus);
                }
            } else {
                nm_v2_resource_destroy(dev, _res.token_id, _res.token_generation,
                                       _res.token_kind, _res.token_flags);
            }
        }
        if (_rootRes.token_id != 0 && _rootRes.token_id != _res.token_id) {
            nm_v2_resource_destroy(dev, _rootRes.token_id, _rootRes.token_generation,
                                   _rootRes.token_kind, _rootRes.token_flags);
        }
    }
    if (_iosurfaceRoot) {
        NMV2DeviceState *st = nm_v2_state(_device);
        if (st) {
            [st _releaseIoSurfaceRoot:_iosurfaceRoot];
        }
        _iosurfaceRoot = nil;
    }
    if (_heap && !_aliasable && _heapAllocSize > 0) {
        [_heap _reclaimAliasableRangeOffset:_heapOffset size:_heapAllocSize];
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
    if (_deallocator) {
        if (_isHostImport && dev && hostDestroyStatus != NM_V2_DESTROY_FREED) {
            // P1 #3: Kernel BO_FREE is still PENDING or FAILED; NEVER release caller host pages
            // while kernel wiring may still be mapped, and NEVER retain caller blocks on `_backendBox`
            // (which could capture another buffer and pin the device connection). Intentionally leak
            // the host backing rather than risking DMA UAF or a retain cycle.
            nm_v2_diag_logf("FAULT: host-import BO_FREE status=%u in NMV2Buffer -dealloc; "
                            "skipping host deallocator for %p (%lu bytes) to avoid DMA UAF",
                            hostDestroyStatus, _noCopyPtr, (unsigned long)_noCopyLen);
        } else {
            _deallocator(_noCopyPtr, _noCopyLen);
        }
        _deallocator = nil;
    }
}
@end

@implementation NMV2Texture
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalTexture"; }
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _swizzle[0] = NM_A740_SWIZ_RED;
    _swizzle[1] = NM_A740_SWIZ_GREEN;
    _swizzle[2] = NM_A740_SWIZ_BLUE;
    _swizzle[3] = NM_A740_SWIZ_ALPHA;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (id<MTLBuffer>)buffer { return _parentBuffer; }
- (id<MTLTexture>)parentTexture { return _parentTexture; }
- (id<MTLResource>)rootResource {
    NMV2Texture *cur = self;
    while (cur->_parentTexture) {
        cur = cur->_parentTexture;
    }
    if (cur->_parentBuffer) return cur->_parentBuffer;
    return cur;
}
- (NSUInteger)parentRelativeLevel { return _parentRelativeLevel; }
- (NSUInteger)parentRelativeSlice { return _parentRelativeSlice; }
- (MTLTextureSwizzleChannels)swizzle {
    return MTLTextureSwizzleChannelsMake(
        nm_v2_unmap_tex_swizzle(_swizzle[0], MTLTextureSwizzleRed),
        nm_v2_unmap_tex_swizzle(_swizzle[1], MTLTextureSwizzleGreen),
        nm_v2_unmap_tex_swizzle(_swizzle[2], MTLTextureSwizzleBlue),
        nm_v2_unmap_tex_swizzle(_swizzle[3], MTLTextureSwizzleAlpha));
}
- (MTLTextureType)textureType { return _desc.textureType; }
- (MTLPixelFormat)pixelFormat { return _desc.pixelFormat; }
- (NSUInteger)width { return _desc.width; }
- (NSUInteger)height { return _desc.height; }
- (NSUInteger)depth { return _desc.depth; }
- (NSUInteger)mipmapLevelCount { return _desc.mipmapLevelCount; }
- (NSUInteger)sampleCount { return _desc.sampleCount; }
- (NSUInteger)arrayLength { return _desc.arrayLength; }
- (MTLTextureUsage)usage { return _desc.usage; }
- (BOOL)isFramebufferOnly { return NO; }
- (BOOL)isDrawable { return (_iosurface != nullptr); }
- (BOOL)isShareable { return (_iosurface != nullptr); }
- (BOOL)allowGPUOptimizedContents { return YES; }
- (BOOL)isCompressed { return NO; }
- (BOOL)isSparse { return NO; }
- (MTLTextureCompressionType)compressionType { return MTLTextureCompressionTypeLossless; }
- (NSInteger)compressionFeedback { return 0; }
- (NSUInteger)compressionFootprint { return 0; }
- (NSUInteger)rotation { return 0; }
- (NSUInteger)numFaces {
    return (_desc && (_desc.textureType == MTLTextureTypeCube || _desc.textureType == MTLTextureTypeCubeArray))
        ? 6 : 1;
}
- (NSUInteger)firstMipmapInTail { return 0; }
- (NSUInteger)tailSizeInBytes { return 0; }
- (MTLTextureSparseTier)sparseTextureTier { return MTLTextureSparseTierNone; }
- (NSUInteger)sparseSurfaceDefaultValue { return 0; }
- (NSUInteger)colorSpaceConversionMatrix { return 0; }
- (uint32_t)swizzleKey { return 0; }
- (NSInteger)writeAccessPattern { return 0; }
- (IOSurfaceRef)_effectiveIoSurface {
    if (_iosurface) return _iosurface;
    if (_parentBuffer && _parentBuffer->_iosurface) return _parentBuffer->_iosurface;
    if (_parentTexture) return [_parentTexture _effectiveIoSurface];
    return nullptr;
}
- (IOSurfaceRef)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _iosurfacePlane; }
- (NSUInteger)bufferOffset { return _bufferOffset; }
- (NSUInteger)bufferBytesPerRow { return _bytesPerRow; }
- (uint64_t)gpuAddress { return _res.gpu_va; }
- (uint64_t)gpuHandle { return _res.gpu_va; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_res.token_id ? _res.token_id : _globalTraceObjectID}; }
- (uint64_t)allocationID { return _res.token_id; }
- (uint64_t)uniqueIdentifier { return _res.token_id ? _res.token_id : _globalTraceObjectID; }
- (NSUInteger)resourceIndex { return 0; }
- (NSUInteger)allocatedSize { return (NSUInteger)_res.size_bytes; }
- (MTLCPUCacheMode)cpuCacheMode { return _desc ? _desc.cpuCacheMode : MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode {
    if (_desc) {
        if (_desc.storageMode == MTLStorageModeMemoryless) return MTLStorageModeMemoryless;
        if (_desc.storageMode == MTLStorageModePrivate) return MTLStorageModePrivate;
    }
    return (_layout == NM_LAYOUT_UBWC_4 || _layout == NM_LAYOUT_TILED_6_3 || (_desc && _desc.sampleCount > 1))
        ? MTLStorageModePrivate
        : MTLStorageModeShared;
}
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions {
    const MTLStorageMode sm = [self storageMode];
    if (sm == MTLStorageModeMemoryless) return MTLResourceStorageModeMemoryless;
    if (sm == MTLStorageModePrivate) return MTLResourceStorageModePrivate;
    return MTLResourceStorageModeShared;
}
- (MTLResourceOptions)unfilteredResourceOptions { return [self resourceOptions]; }
- (NSUInteger)protectionOptions { return 0; }
- (id<MTLHeap>)heap { return _heap; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (BOOL)isPurgeable { return NO; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev) {
        (void)nm_v2_device_wait_idle(dev, 5000000000ULL);
    }
}
- (BOOL)doesAliasResource:(id<MTLResource>)resource {
    if (!resource) return NO;
    if (resource == self) return YES;
    if ([resource isKindOfClass:[NMV2Texture class]]) {
        NMV2Texture *o = (NMV2Texture *)resource;
        if (_heap && o->_heap == _heap && _heapAllocSize > 0 && o->_heapAllocSize > 0) {
            return (_heapOffset < o->_heapOffset + o->_heapAllocSize) &&
                   (o->_heapOffset < _heapOffset + _heapAllocSize);
        }
        id rootA = _parentBuffer ? (id)_parentBuffer : (_parentTexture ? (id)_parentTexture : (id)self);
        while ([rootA isKindOfClass:[NMV2Texture class]]) {
            NMV2Texture *rt = (NMV2Texture *)rootA;
            if (rt->_parentBuffer) { rootA = rt->_parentBuffer; break; }
            if (!rt->_parentTexture) break;
            rootA = rt->_parentTexture;
        }
        id rootB = o->_parentBuffer ? (id)o->_parentBuffer : (o->_parentTexture ? (id)o->_parentTexture : (id)o);
        while ([rootB isKindOfClass:[NMV2Texture class]]) {
            NMV2Texture *rt = (NMV2Texture *)rootB;
            if (rt->_parentBuffer) { rootB = rt->_parentBuffer; break; }
            if (!rt->_parentTexture) break;
            rootB = rt->_parentTexture;
        }
        if (rootA == rootB && _res.gpu_va != 0 && o->_res.gpu_va != 0 &&
            _res.size_bytes > 0 && o->_res.size_bytes > 0) {
            return (_res.gpu_va < o->_res.gpu_va + o->_res.size_bytes) &&
                   (o->_res.gpu_va < _res.gpu_va + _res.size_bytes);
        }
    } else if ([resource isKindOfClass:[NMV2Buffer class]]) {
        NMV2Buffer *o = (NMV2Buffer *)resource;
        if (_parentBuffer == o) return YES;
        if (_heap && o->_heap == _heap && _heapAllocSize > 0 && o->_heapAllocSize > 0) {
            return (_heapOffset < o->_heapOffset + o->_heapAllocSize) &&
                   (o->_heapOffset < _heapOffset + _heapAllocSize);
        }
        if (_res.gpu_va != 0 && o->_res.gpu_va != 0 && _res.size_bytes > 0 && o->_length > 0) {
            return (_res.gpu_va < o->_res.gpu_va + o->_length) &&
                   (o->_res.gpu_va < _res.gpu_va + _res.size_bytes);
        }
    }
    return NO;
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> __nonnull [__nonnull])resources count:(NSUInteger)count {
    if (!resources) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if ([self doesAliasResource:resources[i]]) return YES;
    }
    return NO;
}
- (BOOL)doesAliasAllResources:(const id<MTLResource> __nonnull [__nonnull])resources count:(NSUInteger)count {
    if (!resources || count == 0) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if (![self doesAliasResource:resources[i]]) return NO;
    }
    return YES;
}
- (void)makeAliasable {
    if (!_heap || _aliasable) return;
    _aliasable = YES;
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_make_aliasable(dev, _res.token_id, _res.token_generation,
                                      _res.token_kind, _res.token_flags);
    }
    [_heap _reclaimAliasableRangeOffset:_heapOffset size:_heapAllocSize];
}
- (BOOL)isAliasable { return _aliasable; }
- (pid_t)responsibleProcess { return _responsiblePid; }
- (void)setResponsibleProcess:(pid_t)pid { _responsiblePid = pid; }
- (int)setOwnerWithIdentity:(uint32_t)identity { (void)identity; return 46 /* KERN_NOT_SUPPORTED */; }
- (void)didModifyData {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (BOOL)canGenerateMipmapLevels {
    const NSUInteger mips = _desc ? (_desc.mipmapLevelCount ? _desc.mipmapLevelCount : 1) : 1;
    return (mips > 1 && _layout == NM_LAYOUT_LINEAR && _hasMipLayout &&
            !nm_v2_is_depth_stencil_format(_nmPixelFormat) &&
            (!_desc || _desc.sampleCount <= 1));
}
- (BOOL)_resolveMipLevel:(NSUInteger)level
                   slice:(NSUInteger)slice
               outOffset:(uint64_t *)outOffset
                outPitch:(NSUInteger *)outPitch
                outWidth:(NSUInteger *)outWidth
               outHeight:(NSUInteger *)outHeight {
    const NSUInteger mipCount = _desc.mipmapLevelCount ? _desc.mipmapLevelCount : 1;
    const NSUInteger totalSlices = nm_v2_total_slices_for_desc(_desc);
    if (level >= mipCount || slice >= totalSlices) return NO;
    const NSUInteger lw = (_desc.width >> level) ? (_desc.width >> level) : 1;
    const NSUInteger lh = (_desc.height >> level) ? (_desc.height >> level) : 1;
    if (_hasMipLayout) {
        // #237.3: _res.gpu_va / _res.cpu_ptr already point to level_offset[_baseMipLevel],
        // so level `level` inside this view sits at level_offset[level + _baseMipLevel] - level_offset[_baseMipLevel].
        const NSUInteger effLvl = level + _baseMipLevel;
        if (_baseMipLevel >= _mipLayout.mip_levels || effLvl >= _mipLayout.mip_levels) return NO;
        const uint64_t baseLvlOff = (uint64_t)_mipLayout.level_offset[_baseMipLevel];
        const uint64_t effLvlOff = (uint64_t)_mipLayout.level_offset[effLvl];
        *outOffset = (uint64_t)slice * (uint64_t)_mipLayout.layer_size_bytes + (effLvlOff - baseLvlOff);
        *outPitch = (NSUInteger)_mipLayout.level_pitch[effLvl];
    } else {
        if (level != 0 || slice != 0) return NO;
        *outOffset = 0;
        *outPitch = _bytesPerRow;
    }
    *outWidth = lw;
    *outHeight = lh;
    return YES;
}
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    if (_layout == NM_LAYOUT_UBWC_4 || _layout == NM_LAYOUT_TILED_6_3 || (_desc && _desc.sampleCount > 1)) {
        return;
    }
    if (!_res.cpu_ptr || !pixelBytes || region.size.width == 0 || region.size.height == 0 ||
        region.size.depth == 0) {
        return;
    }
    uint64_t baseOff = 0;
    NSUInteger dstPitch = 0, lw = 0, lh = 0;
    if (![self _resolveMipLevel:level slice:slice outOffset:&baseOff outPitch:&dstPitch
                       outWidth:&lw outHeight:&lh]) {
        return;
    }
    const NSUInteger ld = (_desc && _desc.textureType == MTLTextureType3D)
        ? ((_desc.depth >> level) ? (_desc.depth >> level) : 1)
        : 1;
    if (region.origin.x > lw || region.size.width > lw - region.origin.x ||
        region.origin.y > lh || region.size.height > lh - region.origin.y ||
        region.origin.z > ld || region.size.depth > ld - region.origin.z) {
        return;
    }
    const uint16_t fmt = _nmPixelFormat ? _nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(fmt);
    if (bpp == 0) return;
    const NSUInteger xByteOff = region.origin.x * bpp;
    const NSUInteger copyRow = region.size.width * bpp;
    const NSUInteger srcStride = bytesPerRow ? bytesPerRow : copyRow;
    if (copyRow > srcStride || xByteOff > dstPitch || copyRow > dstPitch - xByteOff) {
        return;
    }
    const NSUInteger srcImageStride = bytesPerImage ? bytesPerImage : (srcStride * region.size.height);
    const uint64_t texSliceStride = _layerSizeBytes
        ? (uint64_t)_layerSizeBytes
        : (_bytesPerImage ? (uint64_t)_bytesPerImage : ((uint64_t)dstPitch * (uint64_t)lh));
    IOSurfaceRef backingSurf = [self _effectiveIoSurface];
    if (backingSurf && IOSurfaceLock(backingSurf, 0, nullptr) != kIOReturnSuccess) {
        return;
    }
    uint8_t *dst = (uint8_t *)_res.cpu_ptr;
    const uint8_t *src = (const uint8_t *)pixelBytes;
    for (NSUInteger z = 0; z < region.size.depth; ++z) {
        const uint64_t zBaseOff = baseOff + (uint64_t)(region.origin.z + z) * texSliceStride;
        const uint8_t *srcSlice = src + z * srcImageStride;
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            const uint64_t dstOff =
                zBaseOff + (uint64_t)(region.origin.y + y) * (uint64_t)dstPitch + (uint64_t)xByteOff;
            if (dstOff <= _res.size_bytes && (uint64_t)copyRow <= _res.size_bytes - dstOff) {
                memcpy(dst + dstOff, srcSlice + y * srcStride, copyRow);
            }
        }
    }
    if (backingSurf) {
        IOSurfaceUnlock(backingSurf, 0, nullptr);
    }
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_mark_cpu_written(dev, _res.token_id, _res.token_generation,
                                        _res.token_kind, _res.token_flags);
    }
}
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region mipmapLevel:level slice:0 withBytes:pixelBytes
            bytesPerRow:bytesPerRow bytesPerImage:0];
}
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice {
    if (_layout == NM_LAYOUT_UBWC_4 || _layout == NM_LAYOUT_TILED_6_3 || (_desc && _desc.sampleCount > 1)) {
        return;
    }
    if (!_res.cpu_ptr || !pixelBytes || region.size.width == 0 || region.size.height == 0 ||
        region.size.depth == 0) {
        return;
    }
    uint64_t baseOff = 0;
    NSUInteger srcPitch = 0, lw = 0, lh = 0;
    if (![self _resolveMipLevel:level slice:slice outOffset:&baseOff outPitch:&srcPitch
                       outWidth:&lw outHeight:&lh]) {
        return;
    }
    const NSUInteger ld = (_desc && _desc.textureType == MTLTextureType3D)
        ? ((_desc.depth >> level) ? (_desc.depth >> level) : 1)
        : 1;
    if (region.origin.x > lw || region.size.width > lw - region.origin.x ||
        region.origin.y > lh || region.size.height > lh - region.origin.y ||
        region.origin.z > ld || region.size.depth > ld - region.origin.z) {
        return;
    }
    const uint16_t fmt = _nmPixelFormat ? _nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(fmt);
    if (bpp == 0) return;
    const NSUInteger xByteOff = region.origin.x * bpp;
    const NSUInteger copyRow = region.size.width * bpp;
    const NSUInteger dstStride = bytesPerRow ? bytesPerRow : copyRow;
    if (copyRow > dstStride || xByteOff > srcPitch || copyRow > srcPitch - xByteOff) {
        return;
    }
    const NSUInteger dstImageStride = bytesPerImage ? bytesPerImage : (dstStride * region.size.height);
    const uint64_t texSliceStride = _layerSizeBytes
        ? (uint64_t)_layerSizeBytes
        : (_bytesPerImage ? (uint64_t)_bytesPerImage : ((uint64_t)srcPitch * (uint64_t)lh));
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        if (nm_v2_resource_prepare_cpu_read(dev, _res.token_id, _res.token_generation,
                                            _res.token_kind, _res.token_flags) != NM_V2_OK) {
            return;
        }
    }
    IOSurfaceRef backingSurf = [self _effectiveIoSurface];
    if (backingSurf && IOSurfaceLock(backingSurf, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
        return;
    }
    const uint8_t *src = (const uint8_t *)_res.cpu_ptr;
    uint8_t *dst = (uint8_t *)pixelBytes;
    for (NSUInteger z = 0; z < region.size.depth; ++z) {
        const uint64_t zBaseOff = baseOff + (uint64_t)(region.origin.z + z) * texSliceStride;
        uint8_t *dstSlice = dst + z * dstImageStride;
        for (NSUInteger y = 0; y < region.size.height; ++y) {
            const uint64_t srcOff =
                zBaseOff + (uint64_t)(region.origin.y + y) * (uint64_t)srcPitch + (uint64_t)xByteOff;
            if (srcOff <= _res.size_bytes && (uint64_t)copyRow <= _res.size_bytes - srcOff) {
                memcpy(dstSlice + y * dstStride, src + srcOff, copyRow);
            }
        }
    }
    if (backingSurf) {
        IOSurfaceUnlock(backingSurf, kIOSurfaceLockReadOnly, nullptr);
    }
}
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0
        fromRegion:region mipmapLevel:level slice:0];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (!dev || !_desc || _res.token_id == 0) {
        nm_v2_diag_logf("newTextureViewWithPixelFormat:%lu -> nil (invalid_parent)", (unsigned long)pixelFormat);
        return nil;
    }
    const uint16_t viewFmt = nm_v2_map_mtl_pixel_format((uint64_t)pixelFormat);
    const uint16_t parentFmt = _nmPixelFormat ? _nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)_desc.pixelFormat);
    if (viewFmt == NM_FMT_NONE || parentFmt == NM_FMT_NONE) {
        nm_v2_diag_logf("newTextureViewWithPixelFormat:%lu -> nil (unmapped_fmt view=%u parent=%u parentMtl=%lu)",
                        (unsigned long)pixelFormat, (unsigned)viewFmt, (unsigned)parentFmt,
                        (unsigned long)_desc.pixelFormat);
        return nil;
    }
    if (nm_v2_bytes_per_pixel(viewFmt) != nm_v2_bytes_per_pixel(parentFmt)) {
        nm_v2_diag_logf("newTextureViewWithPixelFormat:%lu -> nil (bpp_mismatch view=%u parent=%u)",
                        (unsigned long)pixelFormat, (unsigned)viewFmt, (unsigned)parentFmt);
        return nil;
    }

    const NSUInteger parentMips = _desc.mipmapLevelCount ? _desc.mipmapLevelCount : 1;
    const NSUInteger parentSlices = nm_v2_total_slices_for_desc(_desc);
    if (levelRange.length == 0 || levelRange.location >= parentMips ||
        levelRange.length > parentMips - levelRange.location) {
        return nil;
    }
    if (sliceRange.length == 0 || sliceRange.location >= parentSlices ||
        sliceRange.length > parentSlices - sliceRange.location) {
        return nil;
    }
    if ((textureType == MTLTextureTypeCube || textureType == MTLTextureTypeCubeArray) &&
        (sliceRange.length % 6) != 0) {
        return nil;
    }

    uint64_t viewOffset = 0;
    uint64_t viewBytes = _res.size_bytes;
    uint32_t hwW = _hwDescWidth ? _hwDescWidth : (uint32_t)_desc.width;
    uint32_t hwH = _hwDescHeight ? _hwDescHeight : (uint32_t)_desc.height;
    uint32_t hwStride = _hwDescStride ? _hwDescStride : (uint32_t)_bytesPerRow;
    uint32_t hwMips = (uint32_t)levelRange.length;
    float minLod = _minLodClamp;
    const NSUInteger viewW = (_desc.width >> levelRange.location) ? (_desc.width >> levelRange.location) : 1;
    const NSUInteger viewH = (_desc.height >> levelRange.location) ? (_desc.height >> levelRange.location) : 1;

    if (_layout == NM_LAYOUT_UBWC_4) {
        // Contract 7: UBWC_4 views only allow full-surface format/swizzle reinterpret.
        if (levelRange.location != 0 || levelRange.length != parentMips ||
            sliceRange.location != 0 || sliceRange.length != parentSlices) {
            return nil;
        }
    } else if (_layout == NM_LAYOUT_TILED_6_3) {
        // TILE6_3 allows full-surface format/swizzle reinterpret OR single-slice view (level 0, 4 KiB layer stride).
        const BOOL fullSurface =
            (levelRange.location == 0 && levelRange.length == parentMips &&
             sliceRange.location == 0 && sliceRange.length == parentSlices);
        const BOOL sliceView =
            (levelRange.location == 0 && levelRange.length == 1 && parentMips == 1 &&
             sliceRange.length >= 1 && _layerSizeBytes > 0u);
        if (!fullSurface && !sliceView) {
            return nil;
        }
        if (sliceView && !fullSurface) {
            viewOffset = (uint64_t)sliceRange.location * (uint64_t)_layerSizeBytes;
            viewBytes = (uint64_t)sliceRange.length * (uint64_t)_layerSizeBytes;
            if (viewOffset >= _res.size_bytes || viewBytes > _res.size_bytes - viewOffset) {
                return nil;
            }
        }
    } else if (_hasMipLayout) {
        // #237.3 (Mesa fd6_view.cc:161-205): point A740 base VA directly to absBaseLevel,
        // set descriptor width/height/pitch to level absBaseLevel, MIPLVLS = levelRange.length - 1,
        // and MIN_LOD_CLAMP = 0.0f so sample(level(k)), read(coord, 0), and get_width(0) are exact!
        const NSUInteger absBaseLevel = _baseMipLevel + levelRange.location;
        if (_baseMipLevel >= _mipLayout.mip_levels || absBaseLevel >= _mipLayout.mip_levels) {
            return nil;
        }
        const uint64_t sliceOff = (uint64_t)sliceRange.location * (uint64_t)_mipLayout.layer_size_bytes;
        const uint64_t parentBaseLvlOff = (uint64_t)_mipLayout.level_offset[_baseMipLevel];
        const uint64_t targetLvlOff = (uint64_t)_mipLayout.level_offset[absBaseLevel];
        viewOffset = sliceOff + (targetLvlOff - parentBaseLvlOff);
        if (levelRange.length == 1 && sliceRange.length == 1) {
            viewBytes = (uint64_t)_mipLayout.level_size[absBaseLevel];
        } else {
            viewBytes = (uint64_t)sliceRange.length * (uint64_t)_mipLayout.layer_size_bytes - targetLvlOff;
        }
        hwW = (uint32_t)viewW;
        hwH = (uint32_t)viewH;
        hwStride = _mipLayout.level_pitch[absBaseLevel];
        hwMips = (uint32_t)levelRange.length;
        minLod = 0.0f;
    } else if (levelRange.location != 0 || sliceRange.location != 0) {
        return nil;
    }

    NmV2ResourceInfo viewInfo{};
    const int32_t vrc = nm_v2_resource_create_view_with_layout(
            dev, _res.token_id, _res.token_generation, _res.token_kind, _res.token_flags,
            NM_RES_TEXTURE_VIEW, _layout, viewOffset, viewBytes,
            viewFmt, (uint32_t)viewW, (uint32_t)viewH, hwStride, &viewInfo);
    if (vrc != NM_V2_OK) {
        char errBuf[384];
        nm_v2_diag_logf("newTextureViewWithPixelFormat:%lu -> nil (ffi_view_err rc=%d layout=%u off=%llu bytes=%llu detail=%s)",
                        (unsigned long)pixelFormat, vrc, (unsigned)_layout,
                        (unsigned long long)viewOffset, (unsigned long long)viewBytes,
                        nm_v2_fetch_dev_err(dev, errBuf, sizeof(errBuf)));
        return nil;
    }

    MTLTextureDescriptor *vdesc = [_desc copy];
    vdesc.pixelFormat = pixelFormat;
    vdesc.textureType = textureType;
    vdesc.width = viewW;
    vdesc.height = viewH;
    vdesc.mipmapLevelCount = levelRange.length;
    vdesc.arrayLength =
        (textureType == MTLTextureTypeCube || textureType == MTLTextureTypeCubeArray)
            ? (sliceRange.length / 6)
            : sliceRange.length;
    vdesc.swizzle = swizzle;

    NMV2Texture *view = [[NMV2Texture alloc] init];
    view->_device = _device;
    view->_backendBox = _backendBox;
    view->_res = viewInfo;
    view->_plane1Res = _plane1Res;
    view->_desc = vdesc;
    view->_parentBuffer = _parentBuffer;
    view->_parentTexture = self;
    view->_iosurface = _iosurface;
    if (view->_iosurface) CFRetain(view->_iosurface);
    view->_iosurfacePlane = _iosurfacePlane;
    view->_bytesPerRow = hwStride;
    view->_plane1BytesPerRow = _plane1BytesPerRow;
    view->_bytesPerImage = (NSUInteger)viewBytes;
    view->_bufferOffset = _bufferOffset + (NSUInteger)viewOffset;
    view->_baseMipLevel = _baseMipLevel + levelRange.location;
    view->_baseArrayLayer = _baseArrayLayer + sliceRange.location;
    view->_parentRelativeLevel = levelRange.location;
    view->_parentRelativeSlice = sliceRange.location;
    view->_layerSizeBytes = _layerSizeBytes;
    view->_hwDescWidth = hwW;
    view->_hwDescHeight = hwH;
    view->_hwDescStride = hwStride;
    view->_hwDescMips = hwMips;
    view->_minLodClamp = minLod;
    view->_mipLayout = _mipLayout;
    view->_hasMipLayout = (_hasMipLayout && (levelRange.length > 1 || sliceRange.length > 1));
    view->_nmPixelFormat = viewFmt;
    view->_layout = _layout;
    view->_gpuReadOnly = _gpuReadOnly;

    uint8_t childSwiz[4]{};
    nm_v2_init_swizzle_from_channels(swizzle, childSwiz);
    for (int c = 0; c < 4; ++c) {
        view->_swizzle[c] = nm_v2_compose_tex_swizzle(childSwiz[c], _swizzle);
    }
    return view;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange {
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:MTLTextureSwizzleChannelsDefault];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    const NSUInteger mips = _desc.mipmapLevelCount ? _desc.mipmapLevelCount : 1;
    const NSUInteger slices = nm_v2_total_slices_for_desc(_desc);
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:_desc.textureType
                                        levels:NSMakeRange(0, mips)
                                        slices:NSMakeRange(0, slices)
                                       swizzle:MTLTextureSwizzleChannelsDefault];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                  resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                  resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle
                                  resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:swizzle];
}
- (id<MTLTexture>)newTextureViewWithDescriptor:(id)descriptor {
    if (!descriptor) return nil;
    MTLPixelFormat pf = _desc.pixelFormat;
    MTLTextureType tt = _desc.textureType;
    const NSUInteger mips = _desc.mipmapLevelCount ? _desc.mipmapLevelCount : 1;
    const NSUInteger slices = nm_v2_total_slices_for_desc(_desc);
    NSRange lvlRange = NSMakeRange(0, mips);
    NSRange slcRange = NSMakeRange(0, slices);
    MTLTextureSwizzleChannels swiz = MTLTextureSwizzleChannelsDefault;
    if ([descriptor respondsToSelector:@selector(pixelFormat)]) {
        pf = ((MTLPixelFormat (*)(id, SEL))objc_msgSend)(descriptor, @selector(pixelFormat));
    }
    if ([descriptor respondsToSelector:@selector(textureType)]) {
        tt = ((MTLTextureType (*)(id, SEL))objc_msgSend)(descriptor, @selector(textureType));
    }
    if ([descriptor respondsToSelector:@selector(levelRange)]) {
        lvlRange = ((NSRange (*)(id, SEL))objc_msgSend)(descriptor, @selector(levelRange));
    }
    if ([descriptor respondsToSelector:@selector(sliceRange)]) {
        slcRange = ((NSRange (*)(id, SEL))objc_msgSend)(descriptor, @selector(sliceRange));
    }
    if ([descriptor respondsToSelector:@selector(swizzle)]) {
        swiz = ((MTLTextureSwizzleChannels (*)(id, SEL))objc_msgSend)(descriptor, @selector(swizzle));
    }
    return [self newTextureViewWithPixelFormat:pf
                                   textureType:tt
                                        levels:lvlRange
                                        slices:slcRange
                                       swizzle:swiz];
}
- (BOOL)_packA740Descriptor:(uint32_t[16])outDwords {
    if (!outDwords || !_desc || _res.gpu_va == 0) return NO;
    NmA740TextureDescParams p{};
    p.gpu_va = _res.gpu_va;
    p.plane1_gpu_va = _plane1Res.gpu_va;
    p.width = _hwDescWidth ? _hwDescWidth : (uint32_t)_desc.width;
    p.height = _hwDescHeight ? _hwDescHeight : (uint32_t)_desc.height;
    p.depth_or_layers =
        (_desc.textureType == MTLTextureType3D)
            ? (uint32_t)(_desc.depth ? _desc.depth : 1)
            : (uint32_t)nm_v2_total_slices_for_desc(_desc);
    p.stride_bytes = _hwDescStride ? _hwDescStride : (uint32_t)_bytesPerRow;
    p.plane1_stride_bytes = (uint32_t)_plane1BytesPerRow;
    p.mip_levels = _hwDescMips ? _hwDescMips : (uint32_t)(_desc.mipmapLevelCount ? _desc.mipmapLevelCount : 1);
    p.sample_count = (uint32_t)(_desc.sampleCount ? _desc.sampleCount : 1);
    p.pixel_format = _nmPixelFormat ? _nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)_desc.pixelFormat);
    p.layout = _layout;
    p.tex_type = nm_v2_map_tex_type(_desc.textureType);
    const BOOL needsExplicitArrayPitch =
        (p.depth_or_layers > 1u) || (p.tex_type == NM_A740_TEX_3D) ||
        (p.tex_type == NM_A740_TEX_CUBE) || (_layout != NM_LAYOUT_LINEAR);
    p.array_pitch_bytes = needsExplicitArrayPitch ? _layerSizeBytes : 0u;
    p.chroma_midpoint_x = 1;
    p.chroma_midpoint_y = 1;
    return nm_a740_pack_texture_descriptor_ex(&p, _swizzle, _minLodClamp, outDwords) == NM_EMIT_OK;
}
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev) {
        if (!_parentTexture && _plane1Res.token_id != 0 && _plane1Res.token_id != _res.token_id) {
            nm_v2_resource_destroy(dev, _plane1Res.token_id, _plane1Res.token_generation,
                                   _plane1Res.token_kind, _plane1Res.token_flags);
        }
        if (_res.token_id != 0) {
            nm_v2_resource_destroy(dev, _res.token_id, _res.token_generation,
                                   _res.token_kind, _res.token_flags);
        }
        if (_rootRes.token_id != 0 && _rootRes.token_id != _res.token_id) {
            nm_v2_resource_destroy(dev, _rootRes.token_id, _rootRes.token_generation,
                                   _rootRes.token_kind, _rootRes.token_flags);
        }
    }
    if (_iosurfaceRoot) {
        NMV2DeviceState *st = nm_v2_state(_device);
        if (st) {
            [st _releaseIoSurfaceRoot:_iosurfaceRoot];
        }
        _iosurfaceRoot = nil;
    }
    if (_heap && !_aliasable && _heapAllocSize > 0) {
        [_heap _reclaimAliasableRangeOffset:_heapOffset size:_heapAllocSize];
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}
@end

@implementation NMV2Heap
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalHeap"; }
- (id<MTLDevice>)device { return _device; }
- (MTLHeapType)type { return _desc ? _desc.type : MTLHeapTypeAutomatic; }
- (MTLStorageMode)storageMode { return _desc.storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _desc.cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _desc.hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _desc.resourceOptions; }
- (MTLResourceOptions)unfilteredResourceOptions { return _desc.resourceOptions; }
- (NSUInteger)protectionOptions { return 0; }
- (NSUInteger)memoryPoolId { return 0; }
- (uint64_t)gpuAddress { return _res.gpu_va; }
- (BOOL)detachBacking { return NO; }
- (NSString *)formattedDescription:(NSUInteger)indent {
    (void)indent;
    return [NSString stringWithFormat:@"<NMV2Heap %p size=%llu used=%llu>",
                                      self, (unsigned long long)_res.size_bytes,
                                      (unsigned long long)[self usedSize]];
}
- (NSUInteger)size { return (NSUInteger)_res.size_bytes; }
- (NSUInteger)usedSize {
    @synchronized(self) {
        return (NSUInteger)_usedBytes;
    }
}
- (NSUInteger)currentAllocatedSize { return (NSUInteger)_res.size_bytes; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    const uint64_t effAlign = (alignment > 64 && (alignment & (alignment - 1)) == 0) ? (uint64_t)alignment : 64ULL;
    @synchronized(self) {
        uint64_t best = 0;
        for (const auto &r : _freeRanges) {
            const uint64_t alignedStart = (r.first + effAlign - 1ULL) & ~(effAlign - 1ULL);
            if (alignedStart < r.second) {
                const uint64_t avail = r.second - alignedStart;
                if (avail > best) best = avail;
            }
        }
        return (NSUInteger)best;
    }
}
- (BOOL)_allocateOffset:(uint64_t *)outOffset
                   size:(uint64_t)size
                  align:(uint64_t)align
         explicitOffset:(NSUInteger)explicitOff
      hasExplicitOffset:(BOOL)hasExplicit {
    if (!outOffset || size == 0 || align == 0 || (align & (align - 1ULL)) != 0ULL) return NO;
    @synchronized(self) {
        if (hasExplicit) {
            const uint64_t off = (uint64_t)explicitOff;
            if ((off & (align - 1ULL)) != 0ULL || off > _res.size_bytes || size > _res.size_bytes - off) {
                return NO;
            }
            const uint64_t end = off + size;
            std::vector<std::pair<uint64_t, uint64_t>> next;
            next.reserve(_freeRanges.size() + 1);
            for (const auto &r : _freeRanges) {
                if (r.second <= off || r.first >= end) {
                    next.push_back(r);
                } else {
                    if (r.first < off) next.push_back({r.first, off});
                    if (r.second > end) next.push_back({end, r.second});
                }
            }
            _freeRanges.swap(next);
            uint64_t freeTotal = 0;
            for (const auto &r : _freeRanges) freeTotal += (r.second - r.first);
            _usedBytes = (_res.size_bytes > freeTotal) ? (_res.size_bytes - freeTotal) : 0ULL;
            *outOffset = off;
            return YES;
        }
        for (size_t i = 0; i < _freeRanges.size(); ++i) {
            const uint64_t rStart = _freeRanges[i].first;
            const uint64_t rEnd = _freeRanges[i].second;
            const uint64_t alignedStart = (rStart + align - 1ULL) & ~(align - 1ULL);
            if (alignedStart <= rEnd && size <= rEnd - alignedStart) {
                const uint64_t allocEnd = alignedStart + size;
                _freeRanges.erase(_freeRanges.begin() + (ptrdiff_t)i);
                if (alignedStart > rStart) {
                    _freeRanges.push_back({rStart, alignedStart});
                }
                if (allocEnd < rEnd) {
                    _freeRanges.push_back({allocEnd, rEnd});
                }
                std::sort(_freeRanges.begin(), _freeRanges.end());
                uint64_t freeTotal = 0;
                for (const auto &r : _freeRanges) freeTotal += (r.second - r.first);
                _usedBytes = (_res.size_bytes > freeTotal) ? (_res.size_bytes - freeTotal) : 0ULL;
                *outOffset = alignedStart;
                return YES;
            }
        }
        return NO;
    }
}
- (void)_reclaimAliasableRangeOffset:(uint64_t)offset size:(uint64_t)size {
    if (size == 0 || offset >= _res.size_bytes) return;
    const uint64_t end = std::min<uint64_t>(_res.size_bytes, offset + size);
    @synchronized(self) {
        _freeRanges.push_back({offset, end});
        std::sort(_freeRanges.begin(), _freeRanges.end());
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        merged.reserve(_freeRanges.size());
        for (const auto &r : _freeRanges) {
            if (!merged.empty() && r.first <= merged.back().second) {
                if (r.second > merged.back().second) merged.back().second = r.second;
            } else {
                merged.push_back(r);
            }
        }
        _freeRanges.swap(merged);
        uint64_t freeTotal = 0;
        for (const auto &r : _freeRanges) freeTotal += (r.second - r.first);
        _usedBytes = (_res.size_bytes > freeTotal) ? (_res.size_bytes - freeTotal) : 0ULL;
    }
}
- (id<MTLBuffer>)_newHeapBufferWithLength:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                           explicitOffset:(NSUInteger)explicitOff
                        hasExplicitOffset:(BOOL)hasExplicit {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (!dev || length == 0 || _res.token_id == 0) return nil;
    const uint64_t alignedSize = ((uint64_t)length + 63ULL) & ~63ULL;
    uint64_t off = 0;
    if (![self _allocateOffset:&off size:alignedSize align:256ULL
                explicitOffset:explicitOff hasExplicitOffset:hasExplicit]) {
        return nil;
    }
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc_in_heap(
            dev, _res.token_id, _res.token_generation, _res.token_kind, _res.token_flags,
            NM_RES_BUFFER, off, alignedSize, 256u, NM_FMT_NONE, NM_LAYOUT_LINEAR,
            (uint32_t)length, 1u, (uint32_t)length, &info) != NM_V2_OK) {
        [self _reclaimAliasableRangeOffset:off size:alignedSize];
        return nil;
    }
    NMV2Buffer *buf = [[NMV2Buffer alloc] init];
    buf->_device = _device;
    buf->_backendBox = _backendBox;
    buf->_res = info;
    buf->_length = length;
    buf->_options = options;
    buf->_heap = self;
    buf->_heapOffset = (NSUInteger)off;
    buf->_heapAllocSize = alignedSize;
    return buf;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    return [self _newHeapBufferWithLength:length options:options explicitOffset:0 hasExplicitOffset:NO];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                             options:(MTLResourceOptions)options
                              offset:(NSUInteger)offset {
    return [self _newHeapBufferWithLength:length options:options explicitOffset:offset hasExplicitOffset:YES];
}
- (id<MTLTexture>)_newHeapTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                 explicitOffset:(NSUInteger)explicitOff
                              hasExplicitOffset:(BOOL)hasExplicit {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (!dev || !desc || desc.width == 0 || desc.height == 0 || _res.token_id == 0) return nil;
    const NSUInteger sampleCount = desc.sampleCount ? desc.sampleCount : 1;
    if (sampleCount != 1 && sampleCount != 2 && sampleCount != 4) return nil;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    if (fmt == NM_FMT_NONE) return nil;
    const NSUInteger mips = desc.mipmapLevelCount ? desc.mipmapLevelCount : 1;
    const BOOL is3D = (desc.textureType == MTLTextureType3D);
    if (is3D && mips > 1) return nil; // D1-P0.3: 3D mip pyramid layout not yet implemented
    const NSUInteger slices = is3D ? (desc.depth ? desc.depth : 1) : nm_v2_total_slices_for_desc(desc);
    const BOOL isDepthStencil = nm_v2_is_depth_stencil_format(fmt);

    uint16_t layout = NM_LAYOUT_LINEAR;
    uint32_t pitch = 0;
    uint32_t layerSizeBytes = 0;
    uint64_t totalBytes = 0;
    uint64_t align = 256ULL;
    NmV2LinearMipLayout mipLayout{};
    BOOL hasMip = NO;

    if (isDepthStencil) {
        if (mips > 1 || is3D) return nil;
        NmA740Tiled63Layout tiled{};
        if (nm_a740_compute_tiled63_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                           (uint32_t)sampleCount, (uint32_t)slices, &tiled) != NM_EMIT_OK) {
            return nil;
        }
        layout = NM_LAYOUT_TILED_6_3;
        pitch = tiled.pixel_pitch;
        layerSizeBytes = tiled.layer_size;
        totalBytes = tiled.total_bo_bytes;
        align = 4096ULL;
    } else if (sampleCount == 1 && !is3D && (mips > 1 || slices > 1)) {
        if (nm_v2_compute_linear_mip_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                            (uint32_t)mips, (uint32_t)slices, &mipLayout) != NM_V2_OK) {
            return nil;
        }
        pitch = mipLayout.level_pitch[0];
        layerSizeBytes = mipLayout.layer_size_bytes;
        totalBytes = mipLayout.total_bo_bytes;
        align = 4096ULL;
        hasMip = YES;
    } else {
        if (sampleCount > 1 && mips > 1) return nil;
        pitch = nm_v2_required_linear_bytes_per_row_msaa(fmt, (uint32_t)desc.width, (uint32_t)sampleCount);
        if (pitch == 0) return nil;
        const uint64_t rawSlice = (uint64_t)pitch * (uint64_t)desc.height;
        if (slices > 1) {
            const uint64_t sliceStride = (rawSlice + 4095ULL) & ~4095ULL;
            if (sliceStride == 0 || sliceStride > UINT32_MAX || slices > (NSUInteger)(UINT64_MAX / sliceStride)) {
                return nil;
            }
            layerSizeBytes = (uint32_t)sliceStride;
            totalBytes = sliceStride * (uint64_t)slices;
            align = 4096ULL;
        } else {
            totalBytes = (rawSlice + 255ULL) & ~255ULL;
            align = 256ULL;
        }
    }

    uint64_t off = 0;
    if (![self _allocateOffset:&off size:totalBytes align:align
                explicitOffset:explicitOff hasExplicitOffset:hasExplicit]) {
        return nil;
    }
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc_in_heap(
            dev, _res.token_id, _res.token_generation, _res.token_kind, _res.token_flags,
            NM_RES_TEXTURE_2D, off, totalBytes, (uint32_t)align, fmt, layout,
            (uint32_t)desc.width, (uint32_t)desc.height, pitch, &info) != NM_V2_OK) {
        [self _reclaimAliasableRangeOffset:off size:totalBytes];
        return nil;
    }
    if (isDepthStencil && sampleCount > 1) {
        nm_v2_resource_set_sample_count(dev, info.token_id, (uint32_t)sampleCount);
    }

    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = _device;
    tex->_backendBox = _backendBox;
    tex->_res = info;
    tex->_desc = [desc copy];
    tex->_heap = self;
    tex->_heapOffset = (NSUInteger)off;
    tex->_heapAllocSize = totalBytes;
    tex->_bytesPerRow = pitch;
    tex->_bytesPerImage = layerSizeBytes ? (NSUInteger)layerSizeBytes : (NSUInteger)totalBytes;
    tex->_layerSizeBytes = layerSizeBytes;
    tex->_mipLayout = mipLayout;
    tex->_hasMipLayout = hasMip;
    tex->_nmPixelFormat = fmt;
    tex->_layout = layout;
    nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
    return tex;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    return [self _newHeapTextureWithDescriptor:desc explicitOffset:0 hasExplicitOffset:NO];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc offset:(NSUInteger)offset {
    return [self _newHeapTextureWithDescriptor:desc explicitOffset:offset hasExplicitOffset:YES];
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return state; }
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _res.token_id != 0) {
        nm_v2_resource_destroy(dev, _res.token_id, _res.token_generation,
                               _res.token_kind, _res.token_flags);
    }
}
@end

static NMV2TransientBO *nm_v2_alloc_transient_bo_ex(id<MTLDevice> device, uint16_t kind,
                                                    const void *initBytes, size_t byteLen,
                                                    size_t allocBytes, BOOL poolable) {
    NMV2DeviceState *st = nm_v2_state(device);
    if (!st || !st->_dev || allocBytes == 0) return nil;
    const uint64_t alignedBytes = ((uint64_t)allocBytes + 4095ULL) & ~4095ULL;
    NMV2TransientBO *bo = nil;
    if (poolable && alignedBytes <= kNMV2TransientPoolMaxBoBytes) {
        bo = [st _popTransientBOForKind:kind alignedBytes:alignedBytes];
    }
    if (!bo) {
        NmV2ResourceInfo info{};
        if (nm_v2_resource_alloc(st->_dev, kind, (uint64_t)allocBytes, 4096, NM_FMT_NONE,
                                 (uint32_t)allocBytes, 1, (uint32_t)allocBytes, 0,
                                 &info) != NM_V2_OK ||
            info.token_id == 0 || !info.cpu_ptr) {
            return nil;
        }
        bo = [[NMV2TransientBO alloc] init];
        bo->_device = device;
        bo->_backendBox = st->_backendBox;
        bo->_res = info;
        bo->_poolEligible = (poolable && info.size_bytes <= kNMV2TransientPoolMaxBoBytes);
        bo->_checkedOut = bo->_poolEligible;
        bo->_highWaterBytes = 0;
        if (bo->_poolEligible) {
            @synchronized(st) {
                bo->_poolEpoch = st->_transientBoPoolEpoch;
            }
        }
    } else {
        bo->_device = device;
    }
    const size_t boCap = (size_t)bo->_res.size_bytes;
    const size_t clampedAlloc = (allocBytes < boCap) ? allocBytes : boCap;
    const size_t prevHighWater = bo->_highWaterBytes;
    const size_t zeroEnd = (prevHighWater > clampedAlloc)
        ? ((prevHighWater < boCap) ? prevHighWater : boCap)
        : clampedAlloc;
    if (initBytes && byteLen > 0) {
        const size_t n = (byteLen < clampedAlloc) ? byteLen : clampedAlloc;
        memcpy(bo->_res.cpu_ptr, initBytes, n);
        if (n < zeroEnd) {
            memset((uint8_t *)bo->_res.cpu_ptr + n, 0, zeroEnd - n);
        }
        nm_v2_resource_mark_cpu_written(st->_dev, bo->_res.token_id, bo->_res.token_generation,
                                        bo->_res.token_kind, bo->_res.token_flags);
    } else {
        if (zeroEnd > 0) {
            memset(bo->_res.cpu_ptr, 0, zeroEnd);
        }
        if (prevHighWater > 0) {
            nm_v2_resource_mark_cpu_written(st->_dev, bo->_res.token_id, bo->_res.token_generation,
                                            bo->_res.token_kind, bo->_res.token_flags);
        }
    }
    bo->_highWaterBytes = clampedAlloc;
    return bo;
}

static NMV2TransientBO *nm_v2_alloc_transient_bo(id<MTLDevice> device, uint16_t kind,
                                                 const void *initBytes, size_t byteLen,
                                                 size_t allocBytes) {
    return nm_v2_alloc_transient_bo_ex(device, kind, initBytes, byteLen, allocBytes, YES);
}

// Acquire a pooled raw arena chunk without eagerly zeroing the entire chunk; callers MUST
// initialize/zero every sub-allocated slice before GPU consumption. Sets `_highWaterBytes`
// to full capacity so if a chunk is ever popped via `nm_v2_alloc_transient_bo`, it still zeroes.
static NMV2TransientBO *nm_v2_alloc_raw_transient_chunk(id<MTLDevice> device, uint16_t kind,
                                                        uint64_t chunkBytes) {
    NMV2DeviceState *st = nm_v2_state(device);
    if (!st || !st->_dev || chunkBytes == 0ULL) return nil;
    const uint64_t alignedBytes = (chunkBytes + 4095ULL) & ~4095ULL;
    NMV2TransientBO *bo = nil;
    if (alignedBytes <= kNMV2TransientPoolMaxBoBytes) {
        bo = [st _popTransientBOForKind:kind alignedBytes:alignedBytes];
    }
    if (!bo) {
        NmV2ResourceInfo info{};
        if (nm_v2_resource_alloc(st->_dev, kind, alignedBytes, 4096, NM_FMT_NONE,
                                 (uint32_t)std::min<uint64_t>(alignedBytes, UINT32_MAX), 1,
                                 (uint32_t)std::min<uint64_t>(alignedBytes, UINT32_MAX), 0,
                                 &info) != NM_V2_OK ||
            info.token_id == 0 || !info.cpu_ptr) {
            return nil;
        }
        bo = [[NMV2TransientBO alloc] init];
        bo->_device = device;
        bo->_backendBox = st->_backendBox;
        bo->_res = info;
        bo->_poolEligible = (info.size_bytes <= kNMV2TransientPoolMaxBoBytes);
        bo->_checkedOut = bo->_poolEligible;
        if (bo->_poolEligible) {
            @synchronized(st) {
                bo->_poolEpoch = st->_transientBoPoolEpoch;
            }
        }
    } else {
        bo->_device = device;
    }
    bo->_highWaterBytes = (size_t)bo->_res.size_bytes;
    return bo;
}

static inline uint64_t nm_v2_buffer_root_token(NMV2Buffer *buf) {
    if (!buf) return 0ULL;
    if (buf->_heap && buf->_heap->_res.token_id != 0ULL) return buf->_heap->_res.token_id;
    if (buf->_iosurfaceRoot && buf->_iosurfaceRoot->_res.token_id != 0ULL) return buf->_iosurfaceRoot->_res.token_id;
    if (buf->_rootRes.token_id != 0ULL) return buf->_rootRes.token_id;
    return buf->_res.token_id;
}

static inline uint64_t nm_v2_texture_root_token(NMV2Texture *tex) {
    NMV2Texture *cur = tex;
    for (uint32_t depth = 0; cur && depth < 16u; ++depth) {
        if (cur->_parentBuffer) return nm_v2_buffer_root_token(cur->_parentBuffer);
        if (cur->_heap && cur->_heap->_res.token_id != 0ULL) return cur->_heap->_res.token_id;
        if (cur->_iosurfaceRoot && cur->_iosurfaceRoot->_res.token_id != 0ULL) return cur->_iosurfaceRoot->_res.token_id;
        if (cur->_rootRes.token_id != 0ULL) return cur->_rootRes.token_id;
        if (!cur->_parentTexture || cur->_parentTexture == cur) {
            return cur->_res.token_id;
        }
        cur = cur->_parentTexture;
    }
    return cur ? cur->_res.token_id : 0ULL;
}

static BOOL nm_v2_cb_has_write_to_buffer(NMV2DeviceState *st,
                                         NMV2CommandBuffer *cb,
                                         NMV2Buffer *buf) {
    if (!st || !st->_dev || !cb || !buf || buf->_res.token_id == 0ULL) return NO;
    const uint64_t bufRootTok = nm_v2_buffer_root_token(buf);
    const uint32_t bufSurfId = buf->_iosurface ? IOSurfaceGetID(buf->_iosurface) : 0u;
    // Hold `@synchronized(cb)` across both `_batch` and `_segments` so concurrent
    // `_sealCurrentBatchSegment` / `_executeCommitOnSubmitQueue` can never destroy a raw
    // `NmV2CommandBatch *` while we inspect it!
    @synchronized(cb) {
        if (cb->_committingTailBatch) {
            return YES;
        }
        if (cb->_batch && nm_v2_batch_has_write_to(st->_dev, cb->_batch, buf->_res.token_id) != 0) {
            return YES;
        }
        for (NMV2CmdSegment *seg in cb->_segments) {
            if (seg->_kind == kNMV2SegCpuBlit) {
                if (seg->_cpuWriteRootToken == 0ULL ||
                    seg->_cpuWriteRootToken == bufRootTok ||
                    seg->_cpuWriteRootToken == buf->_res.token_id ||
                    (bufSurfId != 0u && seg->_cpuWriteIosurfaceId == bufSurfId)) {
                    return YES;
                }
            } else if (seg->_kind == kNMV2SegGpuBatch && seg->_batch &&
                       nm_v2_batch_has_write_to(st->_dev, seg->_batch, buf->_res.token_id) != 0) {
                return YES;
            }
        }
    }
    return NO;
}

// D2-P0.2 / #354 #1: Metal allows 4B/8B-aligned constant buffer offsets (e.g. QuartzCore/AppKit
// sub-allocated uniform rings), while Adreno 740 bindless UBO descriptors require 16B alignment.
// When `(va & 15) != 0` and the buffer is CPU-mapped, stage into a 16B-aligned CB data arena slice!
static NmEmitStatus nm_v2_pack_ubo_or_stage(id<MTLDevice> device,
                                            NMV2CommandBuffer *cmdBuf,
                                            NMV2Buffer *buf,
                                            uint64_t offset,
                                            uint64_t sz,
                                            uint32_t *outSlotDwords,
                                            NmV2ResourceInfo *outBoundRes,
                                            uint64_t *outBoundOffset = nullptr,
                                            BOOL inRenderPass = NO) {
    const uint64_t va = buf->_res.gpu_va + offset;
    if ((va & 15ULL) == 0ULL) {
        *outBoundRes = buf->_res;
        if (outBoundOffset) *outBoundOffset = offset;
        return nm_a740_pack_ubo_descriptor(va, sz, outSlotDwords);
    }
    if (!buf->_res.cpu_ptr || offset > buf->_length || sz > (uint64_t)(buf->_length - offset)) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    // Bound single UBO staging size to A740 max UBO (64 KiB * 16 = 1 MiB, or cap at 256 KiB).
    const size_t copyBytes = (size_t)std::min<uint64_t>(sz, 262144ULL);
    const size_t allocBytes = (copyBytes + 63u) & ~((size_t)63u);
    NMV2DeviceState *st = nm_v2_state(device);
    const BOOL writtenInSameCB = nm_v2_cb_has_write_to_buffer(st, cmdBuf, buf);
    BOOL needsDeferredGpuStage = NO;
    if (!writtenInSameCB && st && st->_dev && buf->_res.token_id != 0 && cmdBuf && cmdBuf->_queue) {
        // Collect strictly EARLIER CBs in exact Metal queue order:
        //   _currentExecutingCB -> _readyToSubmit (stopping at cmdBuf) -> _enqueuedOrder (stopping at cmdBuf).
        // This never falsely includes CBs enqueued AFTER `cmdBuf` (even if committed early!).
        NMV2CommandQueue *q = cmdBuf->_queue;
        NSMutableArray<NMV2CommandBuffer *> *candidates = nil;
        [q->_queueCond lock];
        if (q->_currentExecutingCB || q->_readyToSubmit.count > 0 || q->_enqueuedOrder.count > 0) {
            candidates = [[NSMutableArray alloc] init];
            BOOL reachedSelf = NO;
            if (q->_currentExecutingCB) {
                if (q->_currentExecutingCB == cmdBuf) {
                    reachedSelf = YES;
                } else {
                    [candidates addObject:q->_currentExecutingCB];
                }
            }
            if (!reachedSelf) {
                for (NMV2CommandBuffer *other in q->_readyToSubmit) {
                    if (!other) continue;
                    if (other == cmdBuf) { reachedSelf = YES; break; }
                    [candidates addObject:other];
                }
            }
            if (!reachedSelf) {
                for (NMV2CommandBuffer *other in q->_enqueuedOrder) {
                    if (!other) continue;
                    if (other == cmdBuf) break;
                    [candidates addObject:other];
                }
            }
        }
        [q->_queueCond unlock];

        NSMutableArray<NMV2CommandBuffer *> *writers = nil;
        for (NMV2CommandBuffer *other in candidates) {
            if (nm_v2_cb_has_write_to_buffer(st, other, buf)) {
                if (!writers) writers = [[NSMutableArray alloc] init];
                [writers addObject:other];
            }
        }
        if (writers.count > 0) {
            const BOOL onActiveSubmit = (tNMV2ActiveSubmitQueue == (__bridge const void *)q);
            const BOOL onSubmitQ = (dispatch_get_specific(&kNMV2SubmitQueueKey) == (__bridge void *)q);
            for (;;) {
                NMV2CommandBuffer *takeOverTarget = nil;
                BOOL allDone = YES;
                BOOL canWait = !onActiveSubmit && !onSubmitQ && (q->_pendingEventWaitSubmitCount == 0u);
                [q->_queueCond lock];
                canWait = !onActiveSubmit && !onSubmitQ && (q->_pendingEventWaitSubmitCount == 0u);
                for (NMV2CommandBuffer *w in writers) {
                    const BOOL stillPending = (q->_currentExecutingCB == w) ||
                                              [q->_readyToSubmit containsObject:w] ||
                                              [q->_enqueuedOrder containsObject:w];
                    if (stillPending) {
                        allDone = NO;
                        if (!w->_committedFlag || !w->_queuedForSubmit) {
                            canWait = NO;
                        } else if (onSubmitQ && !onActiveSubmit && q->_pendingEventWaitSubmitCount == 0u &&
                                   [q->_readyToSubmit containsObject:w]) {
                            takeOverTarget = w;
                        }
                    }
                }
                if (allDone) {
                    [q->_queueCond unlock];
                    break;
                }
                if (takeOverTarget) {
                    // Caller on `commitQueue` (`_submitQueue`) can safely take over ready non-wait
                    // predecessor writers inline rather than failing valid UBO staging!
                    [q->_queueCond unlock];
                    [q _takeOverReadyOnSubmitQueueUpTo:takeOverTarget];
                    continue;
                }
                if (!canWait) {
                    [q->_queueCond unlock];
                    needsDeferredGpuStage = YES;
                    break;
                }
                [q->_queueCond wait];
                [q->_queueCond unlock];
            }
        }
    }
    if (writtenInSameCB || needsDeferredGpuStage) {
        // If outside a render pass and dword-aligned, stage via ordered GPU buffer blit so
        // earlier writes/segments in this CB (or pending event-wait producers on this queue)
        // are observed in strict GPU program order without host-side deadlocks or stale reads.
        if (!inRenderPass && cmdBuf && cmdBuf->_batch &&
            (offset & 3ULL) == 0ULL && (copyBytes & 3u) == 0u) {
            NMV2TransientBO *gpuStage = nm_v2_alloc_transient_bo_ex(
                device, NM_RES_BUFFER, nullptr, 0, allocBytes, NO);
            if (!gpuStage || gpuStage->_res.gpu_va == 0ULL) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            // Mark CPU-zeroed staging BO dirty so non-coherent cache lines are cleaned BEFORE
            // GPU blit overwrites it, preventing late dirty-line writeback from zeroing copy results.
            nm_v2_resource_mark_cpu_written(st->_dev, gpuStage->_res.token_id,
                                            gpuStage->_res.token_generation,
                                            gpuStage->_res.token_kind,
                                            gpuStage->_res.token_flags);
            const int32_t brc = nm_v2_batch_blit_copy_buffer(
                cmdBuf->_batch,
                buf->_res.token_id, buf->_res.token_generation,
                buf->_res.token_kind, buf->_res.token_flags, offset,
                gpuStage->_res.token_id, gpuStage->_res.token_generation,
                gpuStage->_res.token_kind, gpuStage->_res.token_flags, 0ULL,
                (uint64_t)copyBytes);
            if (brc != NM_V2_OK) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            @synchronized(cmdBuf) {
                [cmdBuf->_retainedObjects addObject:gpuStage];
            }
            cmdBuf->_hasGpuCommands = YES;
            *outBoundRes = gpuStage->_res;
            if (outBoundOffset) *outBoundOffset = 0ULL;
            return nm_a740_pack_ubo_descriptor(gpuStage->_res.gpu_va, (uint64_t)copyBytes, outSlotDwords);
        }
        // Inside an open render pass we cannot safely CPU-read bytes not yet written by earlier
        // GPU commands or blocked behind an uncommitted/event-wait producer on this queue.
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (st && st->_dev && buf->_res.token_id != 0) {
        if (nm_v2_resource_is_gpu_dirty(st->_dev, buf->_res.token_id, buf->_res.token_generation,
                                        buf->_res.token_kind, buf->_res.token_flags) != 0) {
            if (nm_v2_device_wait_idle(st->_dev, 5000000000ULL) != NM_V2_OK) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }
        if (nm_v2_resource_prepare_cpu_read(st->_dev, buf->_res.token_id, buf->_res.token_generation,
                                            buf->_res.token_kind, buf->_res.token_flags) != NM_V2_OK) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
    }
    uint64_t stageOff = 0ULL;
    NMV2TransientBO *staged = nil;
    if (cmdBuf) {
        staged = [cmdBuf _allocDataArenaSlice:(const uint8_t *)buf->_res.cpu_ptr + offset
                                      byteLen:copyBytes
                                   allocBytes:allocBytes
                                    outOffset:&stageOff];
    } else {
        staged = nm_v2_alloc_transient_bo(
            device, NM_RES_BUFFER, (const uint8_t *)buf->_res.cpu_ptr + offset, copyBytes, allocBytes);
    }
    if (!staged || staged->_res.gpu_va == 0ULL) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    *outBoundRes = staged->_res;
    if (outBoundOffset) *outBoundOffset = stageOff;
    return nm_a740_pack_ubo_descriptor(staged->_res.gpu_va + stageOff, (uint64_t)copyBytes, outSlotDwords);
}

// Collect resolved NMV2Function linked entries + SHA-256 hashes + missing count (Contract 7).
static NSArray<NMV2Function *> *nm_v2_collect_linked_functions(
    MTLLinkedFunctions *lf,
    std::vector<uint8_t> *outHashes32,
    uint32_t *outMissingCount) {
    if (outMissingCount) *outMissingCount = 0u;
    if (!lf) return @[];
    NSMutableArray<NMV2Function *> *resolved = [[NSMutableArray alloc] init];
    NSArray<NSArray *> *lists = @[
        lf.functions ?: @[],
        lf.binaryFunctions ?: @[],
        lf.privateFunctions ?: @[],
    ];
    for (NSArray *arr in lists) {
        for (id item in arr) {
            if ([item isKindOfClass:[NMV2Function class]]) {
                NMV2Function *fn = (NMV2Function *)item;
                const BOOL hasBitcode = (fn->_metallibData && fn->_metallibData.length > 0);
                const BOOL hasStitch = (fn->_isStitched && fn->_stitchData != nil &&
                                        !fn->_stitchData->_nodes.empty());
                if ((hasBitcode || hasStitch) && fn->_name && fn->_name.length > 0) {
                    [resolved addObject:fn];
                    if (outHashes32) {
                        uint8_t h[32]{};
                        CC_SHA256_CTX ctx;
                        CC_SHA256_Init(&ctx);
                        NSString *effSym =
                            (fn->_specializedName && fn->_specializedName.length > 0)
                                ? fn->_specializedName
                                : fn->_name;
                        const char *sym = effSym.UTF8String ?: "";
                        const char *nm = fn->_name.UTF8String ?: "";
                        CC_SHA256_Update(&ctx, sym, (CC_LONG)strlen(sym) + 1u);
                        CC_SHA256_Update(&ctx, nm, (CC_LONG)strlen(nm) + 1u);
                        CC_SHA256_Update(&ctx, fn->_bitCodeHash, 32);
                        CC_SHA256_Update(&ctx, fn->_fcHash, 32);
                        CC_SHA256_Final(h, &ctx);
                        outHashes32->insert(outHashes32->end(), h, h + 32);
                    }
                    continue;
                }
            }
            if (outMissingCount) *outMissingCount += 1u;
        }
    }
    return resolved;
}

#if NM_V2_HAS_AIR_COMPILER
static uint32_t nm_v2_map_air_inline_addr(uint32_t a) {
    switch (a) {
        case 0:  return NM_A740_ADDR_CLAMP_TO_BORDER;
        case 2:  return NM_A740_ADDR_REPEAT;
        case 3:  return NM_A740_ADDR_MIRROR_REPEAT;
        default: return NM_A740_ADDR_CLAMP_TO_EDGE;
    }
}

static uint32_t nm_v2_map_air_inline_cmp(uint32_t c, uint32_t *enableOut) {
    *enableOut = 1u;
    switch (c) {
        case 0: return NM_COMPARE_NEVER;
        case 1: return NM_COMPARE_LESS;
        case 2: return NM_COMPARE_LESS_EQUAL;
        case 3: return NM_COMPARE_GREATER;
        case 4: return NM_COMPARE_GREATER_EQUAL;
        case 5: return NM_COMPARE_EQUAL;
        case 6: return NM_COMPARE_NOT_EQUAL;
        case 7: return NM_COMPARE_ALWAYS;
        default:
            *enableOut = 0u;
            return NM_COMPARE_ALWAYS;
    }
}

static BOOL nm_v2_map_mtl_fc_type(MTLDataType dt, uint32_t *outType, uint32_t *outSize) {
    switch (dt) {
        case MTLDataTypeBool:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 1);   *outSize = 1;  return YES;
        case MTLDataTypeBool2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 2);   *outSize = 2;  return YES;
        case MTLDataTypeBool3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 3);   *outSize = 3;  return YES;
        case MTLDataTypeBool4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 4);   *outSize = 4;  return YES;
        case MTLDataTypeChar:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 1);   *outSize = 1;  return YES;
        case MTLDataTypeChar2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 2);   *outSize = 2;  return YES;
        case MTLDataTypeChar3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 3);   *outSize = 3;  return YES;
        case MTLDataTypeChar4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT8, 4);   *outSize = 4;  return YES;
        case MTLDataTypeUChar:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 1);  *outSize = 1;  return YES;
        case MTLDataTypeUChar2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 2);  *outSize = 2;  return YES;
        case MTLDataTypeUChar3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 3);  *outSize = 3;  return YES;
        case MTLDataTypeUChar4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT8, 4);  *outSize = 4;  return YES;
        case MTLDataTypeShort:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 1);  *outSize = 2;  return YES;
        case MTLDataTypeShort2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 2);  *outSize = 4;  return YES;
        case MTLDataTypeShort3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 3);  *outSize = 6;  return YES;
        case MTLDataTypeShort4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT16, 4);  *outSize = 8;  return YES;
        case MTLDataTypeUShort:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 1); *outSize = 2;  return YES;
        case MTLDataTypeUShort2: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 2); *outSize = 4;  return YES;
        case MTLDataTypeUShort3: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 3); *outSize = 6;  return YES;
        case MTLDataTypeUShort4: *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16, 4); *outSize = 8;  return YES;
        case MTLDataTypeInt:     *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 1);  *outSize = 4;  return YES;
        case MTLDataTypeInt2:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 2);  *outSize = 8;  return YES;
        case MTLDataTypeInt3:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 3);  *outSize = 12; return YES;
        case MTLDataTypeInt4:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_INT32, 4);  *outSize = 16; return YES;
        case MTLDataTypeUInt:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 1); *outSize = 4;  return YES;
        case MTLDataTypeUInt2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 2); *outSize = 8;  return YES;
        case MTLDataTypeUInt3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 3); *outSize = 12; return YES;
        case MTLDataTypeUInt4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT32, 4); *outSize = 16; return YES;
        case MTLDataTypeHalf:    *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 1);   *outSize = 2;  return YES;
        case MTLDataTypeHalf2:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 2);   *outSize = 4;  return YES;
        case MTLDataTypeHalf3:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 3);   *outSize = 6;  return YES;
        case MTLDataTypeHalf4:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_HALF, 4);   *outSize = 8;  return YES;
        case MTLDataTypeFloat:   *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 1);  *outSize = 4;  return YES;
        case MTLDataTypeFloat2:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 2);  *outSize = 8;  return YES;
        case MTLDataTypeFloat3:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 3);  *outSize = 12; return YES;
        case MTLDataTypeFloat4:  *outType = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_FLOAT, 4);  *outSize = 16; return YES;
        default:                 return NO;
    }
}

static MTLDataType nm_v2_unmap_air_fc_type(uint32_t airType) {
    const uint32_t base = NM_AIR_FC_TYPE_BASE(airType);
    const uint32_t comps = NM_AIR_FC_TYPE_COMPONENTS(airType);
    switch (base) {
        case NM_AIR_FC_BOOL:
            switch (comps) {
                case 1: return MTLDataTypeBool;
                case 2: return MTLDataTypeBool2;
                case 3: return MTLDataTypeBool3;
                case 4: return MTLDataTypeBool4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_INT8:
            switch (comps) {
                case 1: return MTLDataTypeChar;
                case 2: return MTLDataTypeChar2;
                case 3: return MTLDataTypeChar3;
                case 4: return MTLDataTypeChar4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_UINT8:
            switch (comps) {
                case 1: return MTLDataTypeUChar;
                case 2: return MTLDataTypeUChar2;
                case 3: return MTLDataTypeUChar3;
                case 4: return MTLDataTypeUChar4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_INT16:
            switch (comps) {
                case 1: return MTLDataTypeShort;
                case 2: return MTLDataTypeShort2;
                case 3: return MTLDataTypeShort3;
                case 4: return MTLDataTypeShort4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_UINT16:
            switch (comps) {
                case 1: return MTLDataTypeUShort;
                case 2: return MTLDataTypeUShort2;
                case 3: return MTLDataTypeUShort3;
                case 4: return MTLDataTypeUShort4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_INT32:
            switch (comps) {
                case 1: return MTLDataTypeInt;
                case 2: return MTLDataTypeInt2;
                case 3: return MTLDataTypeInt3;
                case 4: return MTLDataTypeInt4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_UINT32:
            switch (comps) {
                case 1: return MTLDataTypeUInt;
                case 2: return MTLDataTypeUInt2;
                case 3: return MTLDataTypeUInt3;
                case 4: return MTLDataTypeUInt4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_HALF:
            switch (comps) {
                case 1: return MTLDataTypeHalf;
                case 2: return MTLDataTypeHalf2;
                case 3: return MTLDataTypeHalf3;
                case 4: return MTLDataTypeHalf4;
                default: return MTLDataTypeNone;
            }
        case NM_AIR_FC_FLOAT:
            switch (comps) {
                case 1: return MTLDataTypeFloat;
                case 2: return MTLDataTypeFloat2;
                case 3: return MTLDataTypeFloat3;
                case 4: return MTLDataTypeFloat4;
                default: return MTLDataTypeNone;
            }
        default:
            return MTLDataTypeNone;
    }
}

#if NM_V2_HAS_AIR_CACHE
// Read-only pre-warmed seed cache shipped inside NativeAdrenoMetal.bundle/Contents/Resources/air-cache
// (or optional NATIVE_METAL_SEED_CACHE_DIR override). Never written to; serves cold-boot hits cleanly.
static const char *nm_v2_bundle_air_seed_cache_dir(void) {
    static char sSeedDir[1024] = {0};
    static BOOL sSeedEnabled = NO;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *disableEnv = getenv("NATIVE_METAL_DISABLE_DISK_CACHE");
        if (disableEnv && disableEnv[0] == '1') {
            return;
        }
        NSString *dir = nil;
        const char *seedEnv = getenv("NATIVE_METAL_SEED_CACHE_DIR");
        if (seedEnv && seedEnv[0] != '\0') {
            dir = [NSString stringWithUTF8String:seedEnv];
        } else {
            NSBundle *bundle = [NSBundle bundleForClass:[NMV2Function class]];
            NSString *resPath = bundle ? bundle.resourcePath : nil;
            if (resPath && resPath.length > 0) {
                dir = [resPath stringByAppendingPathComponent:@"air-cache"];
            }
        }
        if (!dir || dir.length == 0) return;
        const char *utf8 = dir.fileSystemRepresentation;
        if (!utf8 || utf8[0] == '\0') return;
        const size_t len = strlen(utf8);
        if (len >= sizeof(sSeedDir)) return;
        BOOL isDir = NO;
        if (![[NSFileManager defaultManager] fileExistsAtPath:dir isDirectory:&isDir] || !isDir) {
            return;
        }
        if (access(utf8, R_OK | X_OK) != 0) return;
        memcpy(sSeedDir, utf8, len + 1u);
        sSeedEnabled = YES;
    });
    return sSeedEnabled ? sSeedDir : nullptr;
}
#endif

// Extract declared Metal function constant values (named first, indexed overrides) + SHA-256 hash.
static BOOL nm_v2_extract_fc_values(NMV2Function *fn,
                                    MTLFunctionConstantValues *effectiveCV,
                                    std::vector<NmAirFuncConstValue> &outFcBuf,
                                    uint8_t outFcHash[32],
                                    NSError **error) {
    outFcBuf.clear();
    CC_SHA256_CTX fcSha;
    CC_SHA256_Init(&fcSha);

    if (effectiveCV && fn) {
        [fn _ensureFunctionConstantMetadata];
        NSDictionary<NSString *, MTLFunctionConstant *> *fcDict = fn->_functionConstantsDictionary;
        NSSet<NSNumber *> *declIndices = fn->_declaredFunctionConstantIndices;
        std::map<uint32_t, NmAirFuncConstValue> fcByIndex;

        SEL sIdx = NSSelectorFromString(@"index");
        SEL sName = NSSelectorFromString(@"name");
        SEL sType = NSSelectorFromString(@"dataType");
        SEL sData = NSSelectorFromString(@"data");

        auto recordFcEntry = [&](uint32_t idx, MTLDataType dt, const void *ptr) -> BOOL {
            uint32_t airType = 0, airSize = 0;
            if (!ptr || !nm_v2_map_mtl_fc_type(dt, &airType, &airSize) || airSize == 0 ||
                airSize > sizeof(((NmAirFuncConstValue *)nullptr)->data)) {
                if (error) {
                    *error = nm_make_error(
                        NM_V2_ERR_UNSUPPORTED,
                        [NSString stringWithFormat:@"unsupported MTLFunctionConstantValues dataType (%lu) at index %u",
                                                   (unsigned long)dt, idx]);
                }
                return NO;
            }
            NmAirFuncConstValue entry{};
            entry.index = idx;
            entry.type = airType;
            entry.size = airSize;
            memcpy(entry.data, ptr, airSize);
            fcByIndex[idx] = entry;
            return YES;
        };

        // Metal spec (Pass D1/D2 P1): named constants are applied FIRST, then indexed constants
        // override named constants at the same index (index wins).
        SEL namSel = NSSelectorFromString(@"newNamedConstantArray");
        if ([effectiveCV respondsToSelector:namSel]) {
            NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(effectiveCV, namSel));
            for (id item in arr) {
                if (![item respondsToSelector:sName] || ![item respondsToSelector:sType] ||
                    ![item respondsToSelector:sData]) {
                    continue;
                }
                NSString *nm = ((NSString *(*)(id, SEL))objc_msgSend)(item, sName);
                MTLFunctionConstant *decl = (nm && fcDict) ? fcDict[nm] : nil;
                if (!decl) {
                    continue;
                }
                const MTLDataType dt = ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType);
                const void *ptr = ((const void *(*)(id, SEL))objc_msgSend)(item, sData);
                if (!recordFcEntry((uint32_t)decl.index, dt, ptr)) {
                    return NO;
                }
            }
        }

        SEL idxSel = NSSelectorFromString(@"newIndexedConstantArray");
        if ([effectiveCV respondsToSelector:idxSel]) {
            NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(effectiveCV, idxSel));
            for (id item in arr) {
                if (![item respondsToSelector:sIdx] || ![item respondsToSelector:sType] ||
                    ![item respondsToSelector:sData]) {
                    continue;
                }
                const NSUInteger idx = ((NSUInteger (*)(id, SEL))objc_msgSend)(item, sIdx);
                // Ignore indexed constants not declared by this function (matches Apple Metal spec
                // and avoids cache-key misses when one MTLFunctionConstantValues is shared across shaders).
                if (declIndices && ![declIndices containsObject:@(idx)]) {
                    continue;
                }
                const MTLDataType dt = ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType);
                const void *ptr = ((const void *(*)(id, SEL))objc_msgSend)(item, sData);
                if (!recordFcEntry((uint32_t)idx, dt, ptr)) {
                    return NO;
                }
            }
        }

        outFcBuf.reserve(fcByIndex.size());
        for (const auto &kv : fcByIndex) {
            CC_SHA256_Update(&fcSha, &kv.second, sizeof(NmAirFuncConstValue));
            outFcBuf.push_back(kv.second);
        }
    }
    CC_SHA256_Final(outFcHash, &fcSha);
    return YES;
}

// Pointer-stable backing storage for C ABI v3 NmAirLinkedFunction / NmAirStitchGraph arrays.
struct AirLinkedCompileBundle {
    std::deque<std::string> strings;
    std::deque<std::vector<NmAirFuncConstValue>> fcArrays;
    std::deque<std::vector<NmAirStitchArg>> argArrays;
    std::deque<std::vector<NmAirStitchNode>> nodeArrays;
    std::deque<std::vector<NmAirLinkedFunction>> graphFuncArrays;
    std::vector<NmAirLinkedFunction> linkedFuncs;
    std::vector<NmAirStitchGraph> stitchedGraphs;
    std::unordered_set<std::string> visitingStitched;
    std::unordered_set<std::string> emittedStitched;

    const char *intern(const char *s) {
        strings.emplace_back(s ? s : "");
        return strings.back().c_str();
    }

    const char *internNS(NSString *s) {
        return intern((s && s.UTF8String) ? s.UTF8String : "");
    }

    BOOL appendLinkedFunction(NMV2Function *lf,
                              std::vector<NmAirLinkedFunction> &outVec,
                              BOOL allowStitchedRef,
                              NSError **error) {
        if (!lf || !lf->_name || lf->_name.length == 0) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid linked function");
            return NO;
        }
        NSString *effSym =
            (lf->_specializedName && lf->_specializedName.length > 0) ? lf->_specializedName : lf->_name;
        if (lf->_isStitched && lf->_stitchData != nil && !lf->_stitchData->_nodes.empty()) {
            if (!appendStitchedGraph(lf, effSym, error)) return NO;
            if (allowStitchedRef) {
                NmAirLinkedFunction ref{};
                const char *symPtr = internNS(effSym);
                ref.symbol_name = symPtr;
                ref.entry_name = symPtr;
                outVec.push_back(ref);
            }
            return YES;
        }
        if (!lf->_metallibData || lf->_metallibData.length == 0) {
            if (error) {
                *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"linked function lacks AIR metallib bitcode");
            }
            return NO;
        }
        NmAirLinkedFunction al{};
        al.symbol_name = internNS(effSym);
        al.metallib_bytes = (const uint8_t *)lf->_metallibData.bytes;
        al.metallib_size = lf->_metallibData.length;
        al.entry_name = internNS(lf->_name);
        if (lf->_constantValuesSnapshot) {
            fcArrays.emplace_back();
            uint8_t lfFcHash[32]{};
            if (!nm_v2_extract_fc_values(lf, lf->_constantValuesSnapshot, fcArrays.back(), lfFcHash, error)) {
                return NO;
            }
            if (!fcArrays.back().empty()) {
                al.func_constants = fcArrays.back().data();
                al.func_constant_count = (uint32_t)fcArrays.back().size();
            }
        }
        outVec.push_back(al);
        return YES;
    }

    BOOL appendStitchedGraph(NMV2Function *fn, NSString *overrideSymbol, NSError **error) {
        NMV2StitchGraphData *gd = fn ? fn->_stitchData : nil;
        if (!gd || gd->_nodes.empty() || gd->_outputNodeIndex >= gd->_nodes.size()) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid stitched function graph");
            return NO;
        }
        NSString *sym = (overrideSymbol && overrideSymbol.length > 0)
            ? overrideSymbol
            : ((gd->_symbolName && gd->_symbolName.length > 0) ? gd->_symbolName : fn->_name);
        const std::string symKey = (sym && sym.UTF8String) ? sym.UTF8String : "";
        if (emittedStitched.count(symKey)) {
            return YES;
        }
        if (visitingStitched.count(symKey)) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"cyclic nested MTLFunctionStitchingGraph");
            return NO;
        }
        visitingStitched.insert(symKey);

        nodeArrays.emplace_back();
        auto &nodes = nodeArrays.back();
        nodes.reserve(gd->_nodes.size());
        for (const auto &sn : gd->_nodes) {
            NmAirStitchNode cn{};
            cn.callee_name = intern(sn.calleeName.c_str());
            if (!sn.args.empty()) {
                argArrays.emplace_back();
                auto &args = argArrays.back();
                args.reserve(sn.args.size());
                for (const auto &sa : sn.args) {
                    args.push_back(NmAirStitchArg{sa.isInput ? 1u : 0u, sa.index});
                }
                cn.args = args.data();
                cn.arg_count = (uint32_t)args.size();
            }
            nodes.push_back(cn);
        }

        graphFuncArrays.emplace_back();
        auto &gfuncs = graphFuncArrays.back();
        gfuncs.reserve(gd->_functions.count);
        for (NMV2Function *cf in gd->_functions) {
            // Nested stitched graphs emit into stitchedGraphs without adding a bitcode-less entry to gfuncs.
            if (!appendLinkedFunction(cf, gfuncs, NO, error)) {
                visitingStitched.erase(symKey);
                return NO;
            }
        }

        NmAirStitchGraph sg{};
        sg.symbol_name = internNS(sym);
        sg.nodes = nodes.data();
        sg.node_count = (uint32_t)nodes.size();
        sg.output_node_index = gd->_outputNodeIndex;
        sg.functions = gfuncs.empty() ? nullptr : gfuncs.data();
        sg.function_count = (uint32_t)gfuncs.size();
        stitchedGraphs.push_back(sg);
        visitingStitched.erase(symKey);
        emittedStitched.insert(symKey);
        return YES;
    }
};

// Compile an NMV2Function from its raw AIR metallib bytes (or standalone stitched graph) + optional
// MTLFunctionConstantValues + optional MTLLinkedFunctions into real Adreno 740 IR3 + C ABI v3 reflection.
// P0-2: Synchronized on `fn` (lock order: always `fn` -> `st`, never `st` -> `fn`) with fast-path
// reuse so concurrent pipeline creations sharing one MTLFunction never race or double-free.
static BOOL nm_v2_compile_air_function_ex(NMV2DeviceState *st, NMV2Function *fn,
                                          MTLFunctionConstantValues *constantValues,
                                          MTLLinkedFunctions *linkedFunctions,
                                          BOOL allowDeferOnMissingLinked,
                                          BOOL forceFsDescSet1,
                                          BOOL *outDeferred,
                                          NSError **error) {
    if (outDeferred) *outDeferred = NO;
    const BOOL hasBitcode = (fn && fn->_metallibData && fn->_metallibData.length > 0);
    const BOOL hasStitch = (fn && fn->_isStitched && fn->_stitchData != nil &&
                            !fn->_stitchData->_nodes.empty());
    if (!st || !st->_airCompiler || !fn || (!hasBitcode && !hasStitch) ||
        !fn->_name || fn->_name.length == 0) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"air-to-nir compiler or metallib bitcode unavailable");
        }
        return NO;
    }

    uint32_t missingLinked = 0;
    NSArray<NMV2Function *> *resolvedLinked =
        nm_v2_collect_linked_functions(linkedFunctions, nullptr, &missingLinked);
    if (missingLinked > 0) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"MTLLinkedFunctions contains function without AIR metallib bitcode");
        }
        return NO;
    }

    @synchronized(fn) {
        // P0-2 fast-path: if another thread already compiled this unspecialized/unlinked MTLFunction,
        // reuse its immutable IR3 + reflection immediately without freeing or rewriting ivars.
        if (!constantValues && resolvedLinked.count == 0 &&
            fn->_hasAirCompiled && fn->_ir3Bytecode && fn->_ir3Bytecode.length > 0) {
            return YES;
        }

        MTLFunctionConstantValues *effectiveCV =
            constantValues ? [constantValues copy] : fn->_constantValuesSnapshot;
        std::vector<NmAirFuncConstValue> fcBuf;
        uint8_t localFcHash[32]{};
        if (hasBitcode) {
            if (!nm_v2_extract_fc_values(fn, effectiveCV, fcBuf, localFcHash, error)) {
                return NO;
            }
        } else {
            CC_SHA256("", 0, localFcHash);
        }

        AirLinkedCompileBundle bundle;
        if (hasStitch) {
            NSString *entrySym =
                (fn->_specializedName && fn->_specializedName.length > 0) ? fn->_specializedName : fn->_name;
            if (!bundle.appendStitchedGraph(fn, entrySym, error)) {
                return NO;
            }
        }
        bundle.linkedFuncs.reserve(resolvedLinked.count);
        for (NMV2Function *lf in resolvedLinked) {
            if (!bundle.appendLinkedFunction(lf, bundle.linkedFuncs, YES, error)) {
                return NO;
            }
        }

        NmAirCompileRequest req{};
        if (hasBitcode) {
            req.metallib_bytes = (const uint8_t *)fn->_metallibData.bytes;
            req.metallib_size = fn->_metallibData.length;
            req.function_name = fn->_name.UTF8String;
        } else {
            NSString *entrySym =
                (fn->_specializedName && fn->_specializedName.length > 0) ? fn->_specializedName : fn->_name;
            req.function_name = bundle.internNS(entrySym);
        }
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
        if (fn->_functionType == MTLFunctionTypeFragment || forceFsDescSet1) {
            // Phase 3 Layer 8A: Isolate Fragment bindless descriptors in desc_set=1 (SP_GFX_BINDLESS_BASE[1])
            // so VS [[buffer(0)]]/[[texture(0)]] and FS [[buffer(0)]]/[[texture(0)]] NEVER collide!
            req.flags |= NM_AIR_FLAG_FS_DESC_SET_1;
        }
        req.func_constants = fcBuf.empty() ? nullptr : fcBuf.data();
        req.func_constant_count = (uint32_t)fcBuf.size();
        req.linked_functions = bundle.linkedFuncs.empty() ? nullptr : bundle.linkedFuncs.data();
        req.linked_function_count = (uint32_t)bundle.linkedFuncs.size();
        req.stitched_functions = bundle.stitchedGraphs.empty() ? nullptr : bundle.stitchedGraphs.data();
        req.stitched_function_count = (uint32_t)bundle.stitchedGraphs.size();

        NmAirCompiledShader compiled{};
        NmAirStatus ast = NM_AIR_ERR_BACKEND_UNAVAILABLE;
#if NM_V2_HAS_AIR_CACHE
        const char *cacheDir = nm_v2_air_cache_dir();
        const char *seedDir = nm_v2_bundle_air_seed_cache_dir();
        const bool captureDebug =
            ((req.flags & (NM_AIR_FLAG_CAPTURE_DISASM | NM_AIR_FLAG_CAPTURE_NIR)) != 0u);
        NmAirCacheKey cacheKey{};
        bool haveKey = false;
        bool cacheHit = false;
        if (!captureDebug && (cacheDir || seedDir)) {
            if (nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_740, &req, &cacheKey) == NM_AIR_OK) {
                haveKey = true;
            }
        }
        if (haveKey && cacheDir) {
            if (nm_air_cache_load(cacheDir, NM_AIR_CHIP_ADRENO_740, &cacheKey, &compiled) == NM_AIR_CACHE_HIT) {
                ast = NM_AIR_OK;
                cacheHit = true;
            }
        }
        if (!cacheHit && haveKey && seedDir && (!cacheDir || strcmp(seedDir, cacheDir) != 0)) {
            if (nm_air_cache_load(seedDir, NM_AIR_CHIP_ADRENO_740, &cacheKey, &compiled) == NM_AIR_CACHE_HIT) {
                ast = NM_AIR_OK;
                cacheHit = true;
            }
        }
        if (!cacheHit) {
            @synchronized(st) {
                ast = nm_air_compile(st->_airCompiler, &req, &compiled);
            }
            if (ast == NM_AIR_OK && haveKey && cacheDir) {
                // Persist cold-compiled shaders into writable cacheDir only (never touch read-only seedDir).
                (void)nm_air_cache_store(cacheDir, &cacheKey, &compiled);
            }
        }
#else
        @synchronized(st) {
            ast = nm_air_compile(st->_airCompiler, &req, &compiled);
        }
#endif
        if (ast == NM_AIR_ERR_MISSING_LINKED_FUNCTION && allowDeferOnMissingLinked &&
            resolvedLinked.count == 0) {
            // Stage B Run #8 (#385.1): Functions referencing visible/stitched callees (e.g. RenderBox
            // custom_*_fragment -> custom_fn.MTL_VISIBLE_FN_REF) cannot compile until pipeline creation
            // attaches MTLLinkedFunctions. Retain FCs & defer cleanly without failing or spamming logs!
            nm_air_shader_free(&compiled);
            if (effectiveCV) {
                fn->_constantValuesSnapshot = effectiveCV;
            }
            memcpy(fn->_fcHash, localFcHash, 32);
            if (outDeferred) *outDeferred = YES;
            return YES;
        }
        if (ast != NM_AIR_OK || !compiled.ir3_bytes || compiled.ir3_byte_count == 0) {
            NSString *detail = compiled.error_detail_utf8
                ? [NSString stringWithUTF8String:compiled.error_detail_utf8]
                : [NSString stringWithFormat:@"nm_air_compile failed (status=%d)", (int)ast];
            nm_v2_diag_logf("AIR compile failed fn=%s stage=%lu status=%d detail=%s",
                            fn->_name.UTF8String ?: "", (unsigned long)fn->_functionType,
                            (int)ast, detail.UTF8String ?: "");
            nm_air_shader_free(&compiled);
            if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, detail);
            return NO;
        }

        if (fn->_hasAirCompiled) {
            nm_air_shader_free(&fn->_airCompiled);
            fn->_hasAirCompiled = NO;
        }
        fn->_airCompiled = compiled;
        memcpy(fn->_fcHash, localFcHash, 32);

        const NmAirReflection &r = compiled.reflection;
        memcpy(fn->_bitCodeHash, r.binary_sha256, 32);
        fn->_constlenVec4s = r.constlen_vec4s;
        fn->_instrlenBlocks = r.instrlen_blocks ? r.instrlen_blocks : (uint32_t)((compiled.ir3_byte_count + 127u) / 128u);
        fn->_fullRegs = r.full_reg_footprint;
        fn->_halfRegs = r.half_reg_footprint;
        fn->_branchstack = r.branchstack;
        fn->_sharedSizeBytes = r.shared_size_bytes;
        fn->_pvtmemSizeBytes = r.pvtmem_size_bytes;
        fn->_pvtmemPerWave = ((r.flags & NM_AIR_REFL_PVTMEM_PER_WAVE) != 0u);
        fn->_vsDriverParamOffsetVec4 = r.vs_driver_param_offset_vec4;
        fn->_vsDriverParamDwords = r.vs_driver_param_dwords;
        fn->_vsWritesPsize = ((r.flags & NM_AIR_REFL_WRITES_PSIZE) != 0u);
        fn->_vsClipMask = r.vs_clip_mask & 0xFFu;
        fn->_constsUboIdx = r.consts_ubo_idx;
        fn->_constantDataOffset = r.constant_data_offset;
        fn->_constantDataSize = r.constant_data_size;
        fn->_shaderFlags = 0;
        if (r.flags & NM_AIR_REFL_EARLY_PREAMBLE) fn->_shaderFlags |= 1u << 0;
        if (r.flags & NM_AIR_REFL_DOUBLE_THREADSIZE) fn->_shaderFlags |= 1u << 1;
        // Per @verifier-lead (#201) & tu_shader.cc:2570-2572, fs_mrt_regid[0] encodes HALF_REG_ID in bit 0x100.
        if ((r.fs_mrt_half_mask & 1u) ||
            (r.fs_mrt_regid[0] != NM_AIR_INVALID_REGID && (r.fs_mrt_regid[0] & 0x100u))) {
            fn->_shaderFlags |= 1u << 2;
        }

        if (r.imm_words && r.imm_word_count > 0) {
            fn->_immWordsData = [NSData dataWithBytes:r.imm_words length:(size_t)r.imm_word_count * 4u];
            fn->_immConstOffsetVec4 = r.imm_const_offset_vec4;
        } else {
            fn->_immWordsData = nil;
            fn->_immConstOffsetVec4 = 0;
        }

        fn->_csLocalIdRegid = r.cs_local_id_regid;
        fn->_csWgidConstid = r.cs_wgid_constid;
        fn->_csWgsizeConstid = r.cs_wgsize_constid;
        fn->_csNumWorkgroupsConstid = r.cs_num_workgroups_constid;

        fn->_vfdVertexRegid = r.vs_vertex_id_regid;
        fn->_vfdInstanceRegid = r.vs_instance_id_regid;
        fn->_psIjPerspPixelRegid = r.fs_ij_regid[0];
        // Preserve NM_AIR_INVALID_REGID (0xFC) for depth-only FS rather than turning it into r0.x (#203.6).
        fn->_psOutputRegid = (r.fs_mrt_regid[0] != NM_AIR_INVALID_REGID)
            ? (r.fs_mrt_regid[0] & 0xFFu)
            : NM_AIR_INVALID_REGID;
        for (int i = 0; i < 8; ++i) {
            fn->_fsMrtRegid[i] = r.fs_mrt_regid[i];
        }
        fn->_fsMrtHalfMask = r.fs_mrt_half_mask;
        fn->_fsDepthRegid = r.fs_depth_regid;
        fn->_fsSmaskOutRegid = r.fs_smask_out_regid;
        // P0-1: Capture full FS sysval / barycentric / reflection flags for A740 PM4 emission.
        fn->_fsFragcoordCompmask = r.fs_fragcoord_compmask & 0xFu;
        fn->_fsFaceRegid = r.fs_face_regid;
        fn->_fsSampleIdRegid = r.fs_sample_id_regid;
        fn->_fsSampleMaskInRegid = r.fs_sample_mask_in_regid;
        fn->_fsCoordXyRegid = r.fs_coord_xy_regid;
        fn->_fsCoordZwRegid = r.fs_coord_zw_regid;
        fn->_fsStencilrefRegid = r.fs_stencilref_regid;
        for (int i = 0; i < 7; ++i) {
            fn->_fsIjRegid[i] = r.fs_ij_regid[i];
        }
        fn->_fsLinkFlags = 0u;
        if (r.flags & NM_AIR_REFL_FRAG_FACE) fn->_fsLinkFlags |= NM_LINK_FLAG_FRAG_FACE;
        if (r.flags & NM_AIR_REFL_SAMPLE_SHADING) fn->_fsLinkFlags |= NM_LINK_FLAG_SAMPLE_SHADING;
        if (r.flags & NM_AIR_REFL_NEED_PIXLOD) fn->_fsLinkFlags |= NM_LINK_FLAG_NEED_PIXLOD;
        if (r.flags & NM_AIR_REFL_NEED_FULL_QUAD) fn->_fsLinkFlags |= NM_LINK_FLAG_NEED_FULL_QUAD;
        if (r.flags & NM_AIR_REFL_DUAL_SRC_BLEND) fn->_fsLinkFlags |= NM_LINK_FLAG_DUAL_SRC_BLEND;
        if (r.flags & (NM_AIR_REFL_HAS_KILL | NM_AIR_REFL_USES_DISCARD | NM_AIR_REFL_NO_EARLYZ | NM_AIR_REFL_WRITES_DEPTH)) {
            fn->_fsLinkFlags |= NM_LINK_FLAG_FORCE_LATE_Z;
        }
        if (r.prefetch_end_of_quad) {
            fn->_fsLinkFlags |= NM_LINK_FLAG_PREFETCH_END_OF_QUAD;
        }
        fn->_psSysvalRegs = r.fs_sysval_regs_count;
        fn->_numNonposVar = r.total_in;

        // Extract binding reflection masks for UBO vs SSBO descriptor packing (#203.1),
        // read/write hazard tracking (#203.4), FB fetch mask (Layer 2), and #206 argbuf/subgroup metadata.
        fn->_uboSlotMask = 0;
        fn->_rwBufSlotMask = 0;
        fn->_rwTexSlotMaskLo = 0;
        fn->_rwTexSlotMaskHi = 0;
        fn->_fbFetchMask = r.fb_fetch_mask;
        fn->_subgroupSize = r.subgroup_size;
        fn->_usesArgbufSlots = NO;
        fn->_usesDescSet1 = ((req.flags & NM_AIR_FLAG_FS_DESC_SET_1) != 0u);
        fn->_hasBindingReflection = YES;
        for (uint32_t i = 0; i < r.binding_count && r.bindings != nullptr; ++i) {
            const NmAirBinding &b = r.bindings[i];
            if (b.desc_set == 1u) {
                fn->_usesDescSet1 = YES;
            }
            if (b.desc_slot >= NM_A740_SLOT_ARGBUF_BASE) {
                fn->_usesArgbufSlots = YES;
            }
            if (b.kind == NM_AIR_BIND_BUFFER_CONSTANT && b.metal_index < kNMV2MaxComputeBufferSlots) {
                fn->_uboSlotMask |= (1u << b.metal_index);
            } else if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.metal_index < kNMV2MaxComputeBufferSlots) {
                if (b.access & NM_AIR_ACCESS_WRITE) {
                    fn->_rwBufSlotMask |= (1u << b.metal_index);
                }
            } else if (b.kind == NM_AIR_BIND_TEXTURE && b.metal_index < kNMV2MaxTextureSlots) {
                if (b.access & NM_AIR_ACCESS_WRITE) {
                    if (b.metal_index < 64u) fn->_rwTexSlotMaskLo |= (1ULL << b.metal_index);
                    else fn->_rwTexSlotMaskHi |= (1ULL << (b.metal_index - 64u));
                }
            }
        }

        memset(&fn->_fsPrefetch, 0, sizeof(fn->_fsPrefetch));
        // Always populate ij_write_disable & end_of_quad even when num_sampler_prefetch == 0
        // (Mesa tu_shader.cc:2347; QuartzCore fixed_frag_lph_cph sets eoq=1 with count=0, #337).
        // #354 #5: Check the reflected prefetch_bary_type slot (not hardcoded slot 0).
        const uint32_t pb = (r.prefetch_bary_type < 7u) ? r.prefetch_bary_type : 0u;
        fn->_fsPrefetch.ij_write_disable = (r.fs_ij_regid[pb] == NM_AIR_INVALID_REGID) ? 1u : 0u;
        fn->_fsPrefetch.end_of_quad = r.prefetch_end_of_quad ? 1u : 0u;
        if (r.num_sampler_prefetch > 0) {
            const uint32_t cnt = (r.num_sampler_prefetch <= 4u) ? r.num_sampler_prefetch : 4u;
            fn->_fsPrefetch.count = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                const NmAirSamplerPrefetch &sp = r.sampler_prefetch[i];
                fn->_fsPrefetch.cmds[i].samp_bindless_id = sp.samp_bindless_id;
                fn->_fsPrefetch.cmds[i].tex_bindless_id = sp.tex_bindless_id;
                fn->_fsPrefetch.cmds[i].src = sp.src;
                fn->_fsPrefetch.cmds[i].samp_id = sp.samp_id;
                fn->_fsPrefetch.cmds[i].tex_id = sp.tex_id;
                fn->_fsPrefetch.cmds[i].dst = sp.dst;
                fn->_fsPrefetch.cmds[i].wrmask = sp.wrmask;
                fn->_fsPrefetch.cmds[i].half_precision = sp.half_precision;
                fn->_fsPrefetch.cmds[i].bindless = sp.bindless;
                // air-to-nir exports 0 for OPC_SAM -> adreno TEX_PREFETCH_SAM = 1.
                fn->_fsPrefetch.cmds[i].cmd = (sp.tex_opc == 0u) ? 1u : sp.tex_opc;
            }
        }

        fn->_inlineSamplerCount = 0;
        for (uint32_t i = 0; i < r.inline_sampler_count && fn->_inlineSamplerCount < kNMV2MaxInlineSamplers; ++i) {
            const NmAirInlineSamplerInfo &is = r.inline_samplers[i];
            if (is.desc_slot < NM_A740_SLOT_INLINE_SAMP_BASE ||
                is.desc_slot >= NM_A740_SLOT_INLINE_SAMP_BASE + NM_A740_SLOT_INLINE_SAMP_MAX) {
                continue;
            }
            NmA740SamplerDescParams sp{};
            sp.min_filter = is.min_filter ? NM_A740_FILTER_LINEAR : NM_A740_FILTER_NEAREST;
            sp.mag_filter = is.mag_filter ? NM_A740_FILTER_LINEAR : NM_A740_FILTER_NEAREST;
            sp.mip_filter = is.mip_filter;
            sp.max_anisotropy = is.max_anisotropy ? is.max_anisotropy : 1u;
            sp.addr_s = nm_v2_map_air_inline_addr(is.address_s);
            sp.addr_t = nm_v2_map_air_inline_addr(is.address_t);
            sp.addr_r = nm_v2_map_air_inline_addr(is.address_r);
            sp.compare_func = nm_v2_map_air_inline_cmp(is.compare_func, &sp.compare_enable);
            sp.unnormalized_coords = is.unnormalized_coords ? 1u : 0u;
            sp.border_color = is.border_color;
            sp.lod_min_clamp = is.lod_min;
            sp.lod_max_clamp = is.lod_max;
            NMV2InlineSamplerSlot &outSlot = fn->_inlineSamplers[fn->_inlineSamplerCount];
            outSlot.slot = is.desc_slot;
            if (nm_a740_pack_sampler_descriptor(&sp, outSlot.dwords) == NM_EMIT_OK) {
                fn->_inlineSamplerCount += 1;
            }
        }

        // Publish compiled bytecode & ready flag LAST while holding @synchronized(fn).
        if (effectiveCV) {
            fn->_constantValuesSnapshot = effectiveCV;
        }
        fn->_ir3Bytecode = [NSData dataWithBytes:compiled.ir3_bytes length:compiled.ir3_byte_count];
        fn->_hasAirCompiled = YES;
        return YES;
    }
}

static BOOL nm_v2_compile_air_function(NMV2DeviceState *st, NMV2Function *fn,
                                       MTLFunctionConstantValues *constantValues,
                                       MTLLinkedFunctions *linkedFunctions,
                                       NSError **error) {
    return nm_v2_compile_air_function_ex(st, fn, constantValues, linkedFunctions, NO, NO, nullptr, error);
}
#endif

@implementation NMV2FunctionConstant
- (NSString *)name { return _name; }
- (MTLDataType)type { return _type; }
- (NSUInteger)index { return _index; }
- (BOOL)required { return _required; }
- (BOOL)isRequired { return _required; }
- (NSString *)description {
    return [NSString stringWithFormat:@"<NMV2FunctionConstant: name=%@ index=%lu type=%lu required=%d>",
                                      _name ?: @"", (unsigned long)_index, (unsigned long)_type, (int)_required];
}
@end

@implementation NMV2Function
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLFunction"; }
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    // CRITICAL (#199.2): initialize unused regids to 0xFC and VPC locs to 255 so valid r0.x (0)
    // is NEVER treated as unset!
    _constsUboIdx = -1;
    _csLocalIdRegid = 0xFCu;
    _csWgidConstid = 0xFCu;
    _csWgsizeConstid = 0xFCu;
    _csNumWorkgroupsConstid = 0xFCu;
    _psizeLoc = 255u;
    _vfdVertexRegid = 0xFCu;
    _vfdInstanceRegid = 0xFCu;
    _psIjPerspPixelRegid = 0xFCu;
    _psOutputRegid = 0xFCu;
    for (int i = 0; i < 8; ++i) _fsMrtRegid[i] = 0xFCu;
    _fsDepthRegid = 0xFCu;
    _fsSmaskOutRegid = 0xFCu;
    _fsFragcoordCompmask = 0u;
    _fsFaceRegid = 0xFCu;
    _fsSampleIdRegid = 0xFCu;
    _fsSampleMaskInRegid = 0xFCu;
    _fsCoordXyRegid = 0xFCu;
    _fsCoordZwRegid = 0xFCu;
    _fsStencilrefRegid = 0xFCu;
    for (int i = 0; i < 7; ++i) _fsIjRegid[i] = 0xFCu;
    _fsLinkFlags = 0u;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)name { return _specializedName ?: _name; }
- (MTLFunctionType)functionType { return _functionType; }
- (MTLFunctionOptions)options { return _options; }
- (MTLPatchType)patchType { return MTLPatchTypeNone; }
- (NSInteger)patchControlPointCount { return 0; }
- (NSArray<MTLAttribute *> *)stageInputAttributes { return @[]; }
- (NSArray<MTLVertexAttribute *> *)vertexAttributes { return @[]; }
- (void)_ensureFunctionConstantMetadata {
    @synchronized(self) {
        if (_hasFunctionConstantMetadata) return;
        if (!_metallibData || _metallibData.length == 0 || !_name || _name.length == 0) {
            _functionConstantsDictionary = @{};
            _declaredFunctionConstantIndices = [NSSet set];
            _hasFunctionConstantMetadata = YES;
            return;
        }
#if NM_V2_HAS_AIR_COMPILER
        NmAirFuncConstInfo *fcs = nullptr;
        uint32_t count = 0;
        const NmAirStatus st = nm_air_metallib_list_function_constants(
            (const uint8_t *)_metallibData.bytes, _metallibData.length, _name.UTF8String, &fcs, &count);
        if (st == NM_AIR_OK) {
            NSMutableDictionary<NSString *, MTLFunctionConstant *> *dict =
                [[NSMutableDictionary alloc] initWithCapacity:count];
            NSMutableSet<NSNumber *> *indices = [[NSMutableSet alloc] initWithCapacity:count];
            for (uint32_t i = 0; i < count && fcs != nullptr; ++i) {
                [indices addObject:@(fcs[i].index)];
                NSString *fcName = (fcs[i].name[0] != '\0')
                    ? [NSString stringWithUTF8String:fcs[i].name]
                    : @"";
                NMV2FunctionConstant *fc = [[NMV2FunctionConstant alloc] init];
                fc->_name = fcName;
                fc->_type = nm_v2_unmap_air_fc_type(fcs[i].type);
                fc->_index = fcs[i].index;
                fc->_required = (fcs[i].required != 0);
                if (fcName.length > 0) {
                    dict[fcName] = fc;
                }
            }
            if (fcs) nm_air_metallib_free_function_constants(fcs);
            _functionConstantsDictionary = [dict copy];
            _declaredFunctionConstantIndices = [indices copy];
            _hasFunctionConstantMetadata = YES;
            return;
        }
        // Pass D2 P2: Do not permanently cache transient query failure as empty metadata.
        _functionConstantsDictionary = @{};
        _declaredFunctionConstantIndices = nil;
        return;
#endif
        _functionConstantsDictionary = @{};
        _declaredFunctionConstantIndices = nil;
        _hasFunctionConstantMetadata = YES;
    }
}
- (void)_copyFunctionConstantMetadataFrom:(NMV2Function *)proto {
    if (!proto) return;
    [proto _ensureFunctionConstantMetadata];
    NSDictionary<NSString *, MTLFunctionConstant *> *dict = nil;
    NSSet<NSNumber *> *indices = nil;
    BOOL hasMeta = NO;
    @synchronized(proto) {
        dict = proto->_functionConstantsDictionary;
        indices = proto->_declaredFunctionConstantIndices;
        hasMeta = proto->_hasFunctionConstantMetadata;
    }
    @synchronized(self) {
        _functionConstantsDictionary = dict;
        _declaredFunctionConstantIndices = indices;
        _hasFunctionConstantMetadata = hasMeta;
    }
}
- (NSDictionary<NSString *, MTLFunctionConstant *> *)functionConstantsDictionary {
    [self _ensureFunctionConstantMetadata];
    @synchronized(self) {
        return _functionConstantsDictionary ?: @{};
    }
}
- (NSData *)bitcodeData { return _metallibData; }
- (NSUInteger)renderTargetArrayIndexType { return 0; }
- (NSArray *)arguments { return @[]; }
- (NSArray *)bindings { return @[]; }
- (NSArray *)importedLibraries { return @[]; }
- (NSArray *)importedSymbols { return @[]; }
- (NSArray *)relocations { return @[]; }
- (void)setRelocations:(NSArray *)relocations { (void)relocations; }
- (NSString *)filePath { return nil; }
- (NSString *)unpackedFilePath { return nil; }
- (NSInteger)lineNumber { return 0; }
- (id)returnType { return nil; }
- (id)debugInstrumentationData { return nil; }
- (const void *)bitCodeHash { return _bitCodeHash; }
- (void)dealloc {
#if NM_V2_HAS_AIR_COMPILER
    if (_hasAirCompiled) {
        nm_air_shader_free(&_airCompiled);
        _hasAirCompiled = NO;
    }
#endif
}
@end

static NSError *nm_make_library_error(MTLLibraryError code, NSString *msg) {
    return [NSError errorWithDomain:MTLLibraryErrorDomain
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTLLibrary error"}];
}

@implementation NMV2Library
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLLibrary"; }
- (id<MTLDevice>)device { return _device; }
- (MTLLibraryType)type { return MTLLibraryTypeExecutable; }
- (NSString *)installName { return nil; }
- (NSArray<NSString *> *)functionNames { return _functions.allKeys ?: @[]; }
- (NSArray<NSString *> *)externFunctionNames { return @[]; }
- (NSData *)bitcodeData { return _metallibData; }
- (BOOL)shaderValidationEnabled { return _shaderValidationEnabled; }
- (void)setShaderValidationEnabled:(BOOL)enabled { _shaderValidationEnabled = enabled; }
- (NSString *)overrideTriple { return _overrideTriple; }
- (void)setOverrideTriple:(NSString *)triple { _overrideTriple = [triple copy]; }
- (id)libraryIdentifier { return nil; }
- (id<MTLFunction>)newExternFunctionWithName:(NSString *)name {
    return [self newFunctionWithName:name];
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    // Contract 7 strict honesty: NEVER fabricate dummy functions (#179.4).
    if (!functionName) return nil;
    NMV2Function *proto = _functions[functionName];
    if (!proto) return nil;
    if (proto->_ir3Bytecode.length > 0) return proto;
#if NM_V2_HAS_AIR_COMPILER
    NMV2Function *fn = [[NMV2Function alloc] init];
    fn->_device = _device;
    fn->_name = [proto->_name copy];
    fn->_functionType = proto->_functionType;
    fn->_metallibData = _metallibData;
    fn->_isStitched = proto->_isStitched;
    fn->_stitchData = proto->_stitchData;
    memcpy(fn->_bitCodeHash, proto->_bitCodeHash, 32);
    [fn _copyFunctionConstantMetadataFrom:proto];
    return fn;
#else
    return proto;
#endif
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)functionName
                        constantValues:(MTLFunctionConstantValues *)constantValues
                                 error:(NSError **)error {
    if (!functionName) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorFunctionNotFound, @"functionName is nil");
        return nil;
    }
    NMV2Function *proto = _functions[functionName];
    if (!proto) {
        if (error) {
            *error = nm_make_library_error(
                MTLLibraryErrorFunctionNotFound,
                [NSString stringWithFormat:@"function '%@' not found in library", functionName]);
        }
        return nil;
    }
#if NM_V2_HAS_AIR_COMPILER
    NMV2DeviceState *st = nm_v2_state(_device);
    NMV2Function *fn = [[NMV2Function alloc] init];
    fn->_device = _device;
    fn->_name = [proto->_name copy];
    fn->_functionType = proto->_functionType;
    fn->_metallibData = _metallibData;
    fn->_isStitched = proto->_isStitched;
    fn->_stitchData = proto->_stitchData;
    fn->_constantValuesSnapshot = constantValues ? [constantValues copy] : nil;
    memcpy(fn->_bitCodeHash, proto->_bitCodeHash, 32);
    [fn _copyFunctionConstantMetadataFrom:proto];

    // Stage B Run #8 (#385.1): Visible, intersection, and stitched functions are NOT standalone
    // GPU entry points — validate & snapshot their function constants + fcHash for later inlining
    // via MTLLinkedFunctions / MTLStitchedLibraryDescriptor without invoking standalone IR3 compile!
    if (fn->_isStitched ||
        fn->_functionType == MTLFunctionTypeVisible ||
        fn->_functionType == MTLFunctionTypeIntersection) {
        if (fn->_metallibData && fn->_metallibData.length > 0 && fn->_constantValuesSnapshot) {
            std::vector<NmAirFuncConstValue> fcBuf;
            if (!nm_v2_extract_fc_values(fn, fn->_constantValuesSnapshot, fcBuf, fn->_fcHash, error)) {
                return nil;
            }
        }
        return fn;
    }

    // For entry-point functions (Vertex/Fragment/Kernel), allow clean deferral when the shader
    // references linked/visible callees (NM_AIR_ERR_MISSING_LINKED_FUNCTION) that will be supplied
    // at newRenderPipelineStateWithDescriptor: / newComputePipelineStateWithDescriptor: time!
    BOOL deferred = NO;
    if (!nm_v2_compile_air_function_ex(st, fn, constantValues, nil, YES, NO, &deferred, error)) {
        return nil;
    }
    return fn;
#else
    (void)constantValues;
    if (error) {
        *error = nm_make_library_error(MTLLibraryErrorUnsupported,
                                       @"MTLFunctionConstantValues specialization requires cpp/air-to-nir");
    }
    return nil;
#endif
}
- (void)newFunctionWithName:(NSString *)name
             constantValues:(MTLFunctionConstantValues *)constantValues
          completionHandler:(void (^)(id<MTLFunction> __nullable function, NSError * __nullable error))completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLFunction> fn = constantValues
            ? [self newFunctionWithName:name constantValues:constantValues error:&err]
            : [self newFunctionWithName:name];
        if (!fn && !err) {
            err = nm_make_library_error(
                MTLLibraryErrorFunctionNotFound,
                [NSString stringWithFormat:@"function '%@' not found", name ?: @""]);
        }
        if (completionHandler) completionHandler(fn, err);
    });
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name
                        constantValues:(MTLFunctionConstantValues *)constantValues
                       pipelineLibrary:(id)pipelineLibrary
                                 error:(NSError **)error {
    (void)pipelineLibrary;
    if (constantValues) {
        return [self newFunctionWithName:name constantValues:constantValues error:error];
    }
    id<MTLFunction> fn = [self newFunctionWithName:name];
    if (!fn && error) {
        *error = nm_make_library_error(
            MTLLibraryErrorFunctionNotFound,
            [NSString stringWithFormat:@"function '%@' not found", name ?: @""]);
    }
    return fn;
}
- (void)newFunctionWithName:(NSString *)name
             constantValues:(MTLFunctionConstantValues *)constantValues
            pipelineLibrary:(id)pipelineLibrary
          completionHandler:(void (^)(id<MTLFunction> __nullable function, NSError * __nullable error))completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLFunction> fn = [self newFunctionWithName:name
                                        constantValues:constantValues
                                       pipelineLibrary:pipelineLibrary
                                                 error:&err];
        if (completionHandler) completionHandler(fn, err);
    });
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name
                        constantValues:(MTLFunctionConstantValues *)constantValues
                         functionCache:(id)functionCache
                                 error:(NSError **)error {
    (void)functionCache;
    return [self newFunctionWithName:name constantValues:constantValues pipelineLibrary:nil error:error];
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                                       error:(NSError **)error {
    if (!descriptor || !descriptor.name) {
        if (error) {
            *error = nm_make_library_error(MTLLibraryErrorFunctionNotFound,
                                           @"MTLFunctionDescriptor missing name");
        }
        return nil;
    }
    id<MTLFunction> fn = nil;
    if (descriptor.constantValues) {
        fn = [self newFunctionWithName:descriptor.name
                        constantValues:descriptor.constantValues
                                 error:error];
    } else {
        fn = [self newFunctionWithName:descriptor.name];
        if (!fn && error) {
            *error = nm_make_library_error(
                MTLLibraryErrorFunctionNotFound,
                [NSString stringWithFormat:@"function '%@' not found", descriptor.name]);
        }
    }
    if (fn && [fn isKindOfClass:[NMV2Function class]]) {
        NMV2Function *nvFn = (NMV2Function *)fn;
        nvFn->_options = descriptor.options;
        if (descriptor.specializedName && descriptor.specializedName.length > 0) {
            nvFn->_specializedName = [descriptor.specializedName copy];
        }
    }
    return fn;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                completionHandler:(void (^)(id<MTLFunction> __nullable function, NSError * __nullable error))completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLFunction> fn = [self newFunctionWithDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(fn, err);
    });
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          destinationArchive:(id)archive
                                       error:(NSError **)error {
    (void)archive;
    return [self newFunctionWithDescriptor:descriptor error:error];
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    if (!url || !_metallibData) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"serializeToURL: missing URL or metallib data");
        return NO;
    }
    return [_metallibData writeToURL:url options:NSDataWritingAtomic error:error];
}
@end

@implementation NMV2FunctionHandle
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLFunctionHandle"; }
- (id<MTLDevice>)device { return _device; }
- (MTLFunctionType)functionType { return _functionType; }
- (NSString *)name { return _name; }
@end

@implementation NMV2VisibleFunctionTable
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalVisibleFunctionTable"; }
- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (MTLResourceOptions)unfilteredResourceOptions { return MTLResourceStorageModeShared; }
- (NSUInteger)protectionOptions { return 0; }
- (uint64_t)allocationID { return _globalTraceObjectID; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_globalTraceObjectID}; }
- (NSUInteger)allocatedSize { return _functionCount * 8u; }
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if (index >= _functionCount || !_entries) return;
    _entries[index] = function ? (id)function : (id)[NSNull null];
}
- (void)setFunctions:(const id<MTLFunctionHandle> __nullable [__nonnull])functions
           withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFunction:(functions ? functions[i] : nil) atIndex:(range.location + i)];
    }
}
@end

@implementation NMV2ComputePipelineState
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLComputePipelineState"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)threadExecutionWidth { return _threadsizeMode ? 128 : 64; }
- (NSUInteger)staticThreadgroupMemoryLength { return _sharedSizeBytes; }
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (MTLShaderValidation)shaderValidation { return MTLShaderValidationDefault; }
- (NSInteger)shaderValidationState { return 0; }
- (NSInteger)textureWriteRoundingMode { return 0; }
- (NSUInteger)allocatedSize { return (NSUInteger)_shaderRes.size_bytes; }
- (uint64_t)uniqueIdentifier { return _shaderRes.token_id ? _shaderRes.token_id : _globalTraceObjectID; }
- (uint64_t)gpuHandle { return _shaderRes.gpu_va; }
- (uint64_t)gpuAddress { return _shaderRes.gpu_va; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_shaderRes.gpu_va}; }
- (NSUInteger)resourceIndex { return 0; }
- (id)reflection { return nil; }
- (id)debugInstrumentationData { return nil; }
- (id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function];
}
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name {
    if (!name) return nil;
    if (_function && (([_function name] && [[_function name] isEqualToString:name]) ||
                      (_function->_name && [_function->_name isEqualToString:name]))) {
        return [self functionHandleWithFunction:_function];
    }
    for (NMV2Function *lf in _linkedFunctions) {
        if (([lf name] && [[lf name] isEqualToString:name]) ||
            (lf->_name && [lf->_name isEqualToString:name])) {
            return [self functionHandleWithFunction:lf];
        }
    }
    return nil;
}
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    if (![function isKindOfClass:[NMV2Function class]]) return nil;
    NMV2Function *fn = (NMV2Function *)function;
    NSString *fnSym = [fn name];
    BOOL match = (fn == _function) ||
        (_function && fnSym && [_function name] && [fnSym isEqualToString:[_function name]]) ||
        (fn->_name && _function && [fn->_name isEqualToString:_function->_name]);
    if (!match) {
        for (NMV2Function *lf in _linkedFunctions) {
            if (lf == fn ||
                (fnSym && [lf name] && [fnSym isEqualToString:[lf name]]) ||
                (lf->_name && fn->_name && [lf->_name isEqualToString:fn->_name])) {
                match = YES;
                break;
            }
        }
    }
    if (!match) return nil;
    NMV2FunctionHandle *h = [[NMV2FunctionHandle alloc] init];
    h->_device = _device;
    h->_function = fn;
    h->_functionType = fn->_functionType;
    h->_name = [fnSym copy];
    return h;
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    if (!descriptor) return nil;
    NMV2VisibleFunctionTable *vft = [[NMV2VisibleFunctionTable alloc] init];
    vft->_device = _device;
    vft->_functionCount = descriptor.functionCount;
    vft->_entries = [[NSMutableArray alloc] initWithCapacity:descriptor.functionCount];
    for (NSUInteger i = 0; i < descriptor.functionCount; ++i) {
        [vft->_entries addObject:[NSNull null]];
    }
    return vft;
}
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _shaderRes.token_id != 0) {
        nm_v2_resource_destroy(dev, _shaderRes.token_id, _shaderRes.token_generation,
                               _shaderRes.token_kind, _shaderRes.token_flags);
    }
}
@end

@implementation NMV2RenderPipelineState
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLRenderPipelineState"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (BOOL)threadgroupSizeMatchesTileSize { return NO; }
- (NSUInteger)imageblockSampleLength { return 0; }
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)imageblockDimensions {
    (void)imageblockDimensions;
    return 0;
}
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (MTLShaderValidation)shaderValidation { return MTLShaderValidationDefault; }
- (NSInteger)shaderValidationState { return 0; }
- (NSInteger)textureWriteRoundingMode { return 0; }
- (NSUInteger)allocatedSize { return (NSUInteger)(_vsRes.size_bytes + _fsRes.size_bytes); }
- (uint64_t)uniqueIdentifier { return _vsRes.token_id ? _vsRes.token_id : _globalTraceObjectID; }
- (uint64_t)gpuHandle { return _vsRes.gpu_va; }
- (uint64_t)gpuAddress { return _vsRes.gpu_va; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_vsRes.gpu_va}; }
- (NSUInteger)resourceIndex { return 0; }
- (id)reflection { return nil; }
- (BOOL)usesMeshShaderEmulation { return NO; }
- (id)vertexDebugInstrumentationData { return nil; }
- (id)fragmentDebugInstrumentationData { return nil; }
- (id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageVertex];
}
- (id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageFragment];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageVertex];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageFragment];
}
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
                                              stage:(MTLRenderStages)stage {
    if (![function isKindOfClass:[NMV2Function class]]) return nil;
    NMV2Function *fn = (NMV2Function *)function;
    NSString *fnSym = [fn name];
    NSArray<NMV2Function *> *list =
        (stage == MTLRenderStageVertex) ? _vertexLinkedFunctions : _fragmentLinkedFunctions;
    NMV2Function *primary = (stage == MTLRenderStageVertex) ? _vertexFunction : _fragmentFunction;
    BOOL match = (fn == primary) ||
        (primary && fnSym && [primary name] && [fnSym isEqualToString:[primary name]]) ||
        (fn->_name && primary && [fn->_name isEqualToString:primary->_name]);
    if (!match) {
        for (NMV2Function *lf in list) {
            if (lf == fn ||
                (fnSym && [lf name] && [fnSym isEqualToString:[lf name]]) ||
                (lf->_name && fn->_name && [lf->_name isEqualToString:fn->_name])) {
                match = YES;
                break;
            }
        }
    }
    if (!match) return nil;
    NMV2FunctionHandle *h = [[NMV2FunctionHandle alloc] init];
    h->_device = _device;
    h->_function = fn;
    h->_functionType = fn->_functionType;
    h->_name = [fnSym copy];
    return h;
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor
                                                               stage:(MTLRenderStages)stage {
    (void)stage;
    if (!descriptor) return nil;
    NMV2VisibleFunctionTable *vft = [[NMV2VisibleFunctionTable alloc] init];
    vft->_device = _device;
    vft->_functionCount = descriptor.functionCount;
    vft->_entries = [[NSMutableArray alloc] initWithCapacity:descriptor.functionCount];
    for (NSUInteger i = 0; i < descriptor.functionCount; ++i) {
        [vft->_entries addObject:[NSNull null]];
    }
    return vft;
}
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev) {
        if (_vsRes.token_id != 0) {
            nm_v2_resource_destroy(dev, _vsRes.token_id, _vsRes.token_generation,
                                   _vsRes.token_kind, _vsRes.token_flags);
        }
        if (_fsRes.token_id != 0) {
            nm_v2_resource_destroy(dev, _fsRes.token_id, _fsRes.token_generation,
                                   _fsRes.token_kind, _fsRes.token_flags);
        }
    }
}
@end

@implementation NMV2SamplerState
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLSamplerState"; }
- (id<MTLDevice>)device { return _device; }
- (MTLPixelFormat)pixelFormat { return MTLPixelFormatInvalid; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_globalTraceObjectID}; }
- (uint64_t)gpuHandle { return _globalTraceObjectID; }
- (uint64_t)gpuAddress { return 0; }
- (NSUInteger)resourceIndex { return 0; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
@end

@implementation NMV2DepthStencilState
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLDepthStencilState"; }
- (id<MTLDevice>)device { return _device; }
- (BOOL)readsDepth { return (_depthTestEnable != 0); }
- (BOOL)writesDepth { return (_depthWriteEnable != 0); }
- (BOOL)readsStencil { return (_stencilEnable != 0); }
- (BOOL)writesStencil {
    return (_stencilEnable != 0 && (_stencilFrontWriteMask != 0 || _stencilBackWriteMask != 0));
}
- (MTLResourceID)gpuResourceID { return MTLResourceID{_globalTraceObjectID}; }
- (NSUInteger)resourceIndex { return 0; }
- (uint64_t)uniqueIdentifier { return _globalTraceObjectID; }
@end

@implementation NMV2Event
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalEvent"; }
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _cond = [[NSCondition alloc] init];
    _signaledValue = 0;
    _enableBarrier = YES;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (BOOL)enableBarrier { return _enableBarrier; }
- (void)setEnableBarrier:(BOOL)enable { _enableBarrier = enable; }
- (BOOL)supportsRollback { return NO; }
- (BOOL)_waitForValue:(uint64_t)targetValue timeoutSeconds:(double)timeoutSec {
    // Pass D1/D2 P1: timeoutSec == 0.0 MUST poll immediately without blocking!
    // Pass negative timeoutSec (< 0.0) for infinite wait.
    [_cond lock];
    if (_signaledValue >= targetValue) {
        [_cond unlock];
        return YES;
    }
    if (timeoutSec == 0.0) {
        [_cond unlock];
        return NO;
    }
    NSDate *deadline = (timeoutSec > 0.0) ? [NSDate dateWithTimeIntervalSinceNow:timeoutSec] : nil;
    while (_signaledValue < targetValue) {
        if (deadline) {
            if (![_cond waitUntilDate:deadline]) {
                const BOOL met = (_signaledValue >= targetValue);
                [_cond unlock];
                return met;
            }
        } else {
            [_cond wait];
        }
    }
    [_cond unlock];
    return YES;
}
- (void)_signalFromGpuOrCpu:(uint64_t)newValue {
    [_cond lock];
    if (newValue > _signaledValue) {
        _signaledValue = newValue;
        if (_eventRes.cpu_ptr) {
            memcpy(_eventRes.cpu_ptr, &newValue, sizeof(newValue));
            NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
            if (dev && _eventRes.token_id != 0) {
                nm_v2_resource_mark_cpu_written(dev, _eventRes.token_id,
                                                _eventRes.token_generation,
                                                _eventRes.token_kind, _eventRes.token_flags);
            }
        }
    }
    [_cond broadcast];
    [_cond unlock];
}
- (void)dealloc {
    NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
    if (dev && _eventRes.token_id != 0) {
        nm_v2_resource_destroy(dev, _eventRes.token_id, _eventRes.token_generation,
                               _eventRes.token_kind, _eventRes.token_flags);
    }
}
@end

@implementation NMV2SharedEvent
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalSharedEvent"; }
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _listeners = [[NSMutableArray alloc] init];
    return self;
}
- (MTLSharedEventHandle *)newSharedEventHandle { return nil; }
- (id)IOSurfaceSharedEvent { return nil; }
- (BOOL)supportsRollback { return NO; }
- (uint64_t)signaledValue {
    [_cond lock];
    const uint64_t v = _signaledValue;
    [_cond unlock];
    return v;
}
- (void)setSignaledValue:(uint64_t)value {
    [self _signalFromGpuOrCpu:value];
}
- (void)_signalFromGpuOrCpu:(uint64_t)newValue {
    NSMutableArray<NMV2SharedEventListenerEntry *> *toFire = nil;
    uint64_t firedVal = 0;
    [_cond lock];
    if (newValue > _signaledValue) {
        _signaledValue = newValue;
        if (_eventRes.cpu_ptr) {
            memcpy(_eventRes.cpu_ptr, &newValue, sizeof(newValue));
            NmV2Device *dev = nm_v2_dev_ptr(_device, _backendBox);
            if (dev && _eventRes.token_id != 0) {
                nm_v2_resource_mark_cpu_written(dev, _eventRes.token_id,
                                                _eventRes.token_generation,
                                                _eventRes.token_kind, _eventRes.token_flags);
            }
        }
    }
    firedVal = _signaledValue;
    if (_listeners.count > 0) {
        toFire = [[NSMutableArray alloc] init];
        NSMutableArray<NMV2SharedEventListenerEntry *> *remaining = [[NSMutableArray alloc] init];
        for (NMV2SharedEventListenerEntry *entry in _listeners) {
            if (firedVal >= entry->_targetValue) {
                [toFire addObject:entry];
            } else {
                [remaining addObject:entry];
            }
        }
        _listeners = remaining;
    }
    [_cond broadcast];
    [_cond unlock];

    for (NMV2SharedEventListenerEntry *entry in toFire) {
        dispatch_queue_t q = entry->_queue ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
        MTLSharedEventNotificationBlock blk = entry->_block;
        if (blk) {
            dispatch_async(q, ^{
                blk(self, firedVal);
            });
        }
    }
}
- (void)notifyListener:(MTLSharedEventListener *)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block {
    if (!block) return;
    dispatch_queue_t q = (listener && listener.dispatchQueue)
        ? listener.dispatchQueue
        : dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    MTLSharedEventNotificationBlock copied = [block copy];
    uint64_t curVal = 0;
    BOOL fireNow = NO;
    [_cond lock];
    curVal = _signaledValue;
    if (curVal >= value) {
        fireNow = YES;
    } else {
        NMV2SharedEventListenerEntry *entry = [[NMV2SharedEventListenerEntry alloc] init];
        entry->_targetValue = value;
        entry->_queue = q;
        entry->_block = copied;
        [_listeners addObject:entry];
    }
    [_cond unlock];
    if (fireNow) {
        dispatch_async(q, ^{
            copied(self, curVal);
        });
    }
}
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds {
    if (milliseconds == 0ULL) {
        return [self _waitForValue:value timeoutSeconds:0.0];
    }
    if (milliseconds == UINT64_MAX) {
        return [self _waitForValue:value timeoutSeconds:-1.0];
    }
    return [self _waitForValue:value timeoutSeconds:((double)milliseconds / 1000.0)];
}
@end

@implementation NMV2Fence
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalFence"; }
- (id<MTLDevice>)device { return _device; }
@end

@implementation NMV2BinaryArchive
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLBinaryArchive"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)options { return 0; }
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            error:(NSError **)error {
    (void)descriptor;
    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"MTLBinaryArchive is unsupported");
    return NO;
}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                           error:(NSError **)error {
    (void)descriptor;
    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"MTLBinaryArchive is unsupported");
    return NO;
}
- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError **)error {
    (void)descriptor; (void)library;
    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"MTLBinaryArchive is unsupported");
    return NO;
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    (void)url;
    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"MTLBinaryArchive is unsupported");
    return NO;
}
@end

@implementation NMV2CommandQueue
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalCommandQueue"; }
- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _maxCommandBufferCount = 64;
    _executionEnabled = YES;
    _queueCond = [[NSCondition alloc] init];
    _enqueuedOrder = [[NSMutableArray alloc] init];
    _readyToSubmit = [[NSMutableArray alloc] init];
    _inFlightCommitted = [[NSMutableSet alloc] init];
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)maxCommandBufferCount { return _maxCommandBufferCount ? _maxCommandBufferCount : 64; }
- (int)backgroundTrackingPID { return _backgroundTrackingPID; }
- (void)setBackgroundTrackingPID:(int)pid { _backgroundTrackingPID = pid; }
- (BOOL)isOpenGLQueue { return NO; }
- (BOOL)isProfilingEnabled { return _profilingEnabled; }
- (void)setProfilingEnabled:(BOOL)enabled { _profilingEnabled = enabled; }
- (BOOL)isStatEnabled { return _statEnabled; }
- (void)setStatEnabled:(BOOL)enabled { _statEnabled = enabled; }
- (uint64_t)getStatOptions { return _statOptions; }
- (uint64_t)StatOptions { return _statOptions; }
- (void)setStatOptions:(uint64_t)opts { _statOptions = opts; }
- (uint64_t)getStatLocations { return _statLocations; }
- (uint64_t)StatLocations { return _statLocations; }
- (void)setStatLocations:(uint64_t)locs { _statLocations = locs; }
- (NSUInteger)numInternalSampleCounters { return _numInternalSampleCounters; }
- (void)setNumInternalSampleCounters:(NSUInteger)n { _numInternalSampleCounters = n; }
- (NSUInteger)numRequestedCounters { return _numRequestedCounters; }
- (void)setNumRequestedCounters:(NSUInteger)n { _numRequestedCounters = n; }
- (id)counterInfo { return _counterInfo; }
- (void)setCounterInfo:(id)info { _counterInfo = info; }
- (NSArray *)availableCounters { return @[]; }
- (NSArray *)availableCountersAndDict { return @[]; }
- (NSArray *)getRequestedCounters { return @[]; }
- (NSArray *)subdivideCounterList:(NSArray *)list { (void)list; return @[]; }
- (int)requestCounters:(NSArray *)counters { (void)counters; return 0; }
- (int)requestCounters:(NSArray *)counters withIndex:(NSUInteger)idx { (void)counters; (void)idx; return 0; }
- (void)addPerfSampleHandler:(id)handler { (void)handler; }
- (BOOL)executionEnabled { return _executionEnabled; }
- (void)setExecutionEnabled:(BOOL)enabled { _executionEnabled = enabled; }
- (BOOL)skipRender { return _skipRender; }
- (void)setSkipRender:(BOOL)skip { _skipRender = skip; }
- (BOOL)commitSynchronously { return NO; }
- (BOOL)commitsWithQoS { return NO; }
- (BOOL)disableCrossQueueHazardTracking { return NO; }
- (NSUInteger)qosLevel { return 0; }
- (BOOL)supportsBackgroundAppRole { return NO; }
- (void)setCompletionQueue:(dispatch_queue_t)queue {
    if (queue) {
        // Tag custom completion queues with our private key so `waitUntilScheduled` /
        // `waitUntilCompleted` can detect callers directly occupying a custom serial queue!
        dispatch_queue_set_specific(queue, &kNMV2CustomCompQueueKey, (__bridge void *)queue, nullptr);
    }
    @synchronized(self) {
        _completionQueue = queue;
    }
}
- (dispatch_queue_t)completionQueue {
    @synchronized(self) {
        return _completionQueue;
    }
}
- (void)setSubmissionQueue:(dispatch_queue_t)queue {
    @synchronized(self) {
        _submissionQueue = queue;
    }
}
- (dispatch_queue_t)commitQueue {
    @synchronized(self) {
        return _submissionQueue ? _submissionQueue : _submitQueue;
    }
}
- (void)_takeOverReadyOnSubmitQueueUpTo:(NMV2CommandBuffer *)targetCb {
    if (dispatch_get_specific(&kNMV2SubmitQueueKey) != (__bridge void *)self ||
        tNMV2ActiveSubmitQueue == (__bridge const void *)self) {
        return;
    }
    for (;;) {
        NSMutableArray<NMV2CommandBuffer *> *drainNow = nil;
        [_queueCond lock];
        // Wait if an external inline thread is actively executing; otherwise take over
        // pending FIFO work directly on `_submitQueue` so queued `_drainSubmitWorker` blocks
        // behind us on `_submitQueue` can never deadlock us.
        while (_submitExecuting) {
            [_queueCond wait];
        }
        if (_readyToSubmit.count == 0) {
            [_queueCond unlock];
            return;
        }
        NSUInteger takeCount = _readyToSubmit.count;
        if (targetCb) {
            const NSUInteger idx = [_readyToSubmit indexOfObjectIdenticalTo:targetCb];
            if (idx == NSNotFound) {
                [_queueCond unlock];
                return;
            }
            takeCount = idx + 1;
        }
        const NSRange range = NSMakeRange(0, takeCount);
        drainNow = [[_readyToSubmit subarrayWithRange:range] mutableCopy];
        [_readyToSubmit removeObjectsInRange:range];
        _submitExecuting = YES;
        [_queueCond unlock];

        {
            NMV2ThreadPtrScope submitScope(&tNMV2ActiveSubmitQueue, (__bridge const void *)self);
            for (NMV2CommandBuffer *item in drainNow) {
                [_queueCond lock];
                _currentExecutingCB = item;
                [_queueCond unlock];
                [item _executeCommitOnSubmitQueue];
                [_queueCond lock];
                _currentExecutingCB = nil;
                [_inFlightCommitted removeObject:item];
                if (_pendingSubmitCount > 0u) _pendingSubmitCount -= 1u;
                if (item->_waitFlagAtCommit && _pendingEventWaitSubmitCount > 0u) {
                    _pendingEventWaitSubmitCount -= 1u;
                }
                if (item->_submitSeq > _finishedSubmitSeq) {
                    _finishedSubmitSeq = item->_submitSeq;
                }
                [_queueCond broadcast];
                [_queueCond unlock];
            }
        }

        [_queueCond lock];
        _submitExecuting = NO;
        if (_readyToSubmit.count > 0 && !_submitWorkerDispatched) {
            _submitWorkerDispatched = YES;
            dispatch_async(_submitQueue, ^{
                [self _drainSubmitWorker];
            });
        }
        [_queueCond broadcast];
        [_queueCond unlock];
        if (targetCb) return;
    }
}
- (void)finish {
    if (tNMV2ActiveSubmitQueue != (__bridge const void *)self) {
        const BOOL onSubmitQ = (dispatch_get_specific(&kNMV2SubmitQueueKey) == (__bridge void *)self);
        [_queueCond lock];
        NSSet<NMV2CommandBuffer *> *snapshotSet = [_inFlightCommitted copy];
        [_queueCond unlock];
        for (;;) {
            NMV2CommandBuffer *takeOverTarget = nil;
            [_queueCond lock];
            BOOL anyLeft = NO;
            for (NMV2CommandBuffer *cb in snapshotSet) {
                if ([_inFlightCommitted containsObject:cb]) {
                    anyLeft = YES;
                    break;
                }
            }
            if (!anyLeft) {
                [_queueCond unlock];
                break;
            }
            if (onSubmitQ) {
                // Only take over ready CBs up to the LAST CB belonging to `snapshotSet` so
                // CBs committed AFTER `finish` was called are never executed/waited on by `finish`!
                for (NSInteger i = (NSInteger)_readyToSubmit.count - 1; i >= 0; --i) {
                    NMV2CommandBuffer *cand = _readyToSubmit[(NSUInteger)i];
                    if ([snapshotSet containsObject:cand]) {
                        takeOverTarget = cand;
                        break;
                    }
                }
            }
            if (takeOverTarget) {
                [_queueCond unlock];
                [self _takeOverReadyOnSubmitQueueUpTo:takeOverTarget];
                continue;
            }
            [_queueCond wait];
            [_queueCond unlock];
        }
    }
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        (void)nm_v2_device_wait_idle(st->_dev, 5000000000ULL);
    }
}
- (void)insertDebugCaptureBoundary {}
- (void)dispatchAvailableCompletionNotifications {}
- (void)addResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)addResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)removeResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (void)addInternalResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)addInternalResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (void)removeInternalResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)removeInternalResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (BOOL)setGPUPriority:(NSUInteger)priority {
    return [self setGPUPriority:priority offset:0];
}
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset {
    (void)offset;
    if (priority == 3 || priority > 5) return NO;
    _gpuPriority = priority;
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        nm_v2_device_set_priority(st->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (NSUInteger)getGPUPriority { return _gpuPriority; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority {
    return [self setBackgroundGPUPriority:priority offset:0];
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset {
    (void)offset;
    if (priority > 5) return NO;
    _bgPriority = priority;
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        nm_v2_device_set_priority(st->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (NSUInteger)getBackgroundGPUPriority { return _bgPriority; }
- (BOOL)_setGPUPriority:(NSUInteger)priority backgroundPriority:(NSUInteger)bgPriority {
    if (priority == 3 || priority > 5 || bgPriority > 5) return NO;
    _gpuPriority = priority;
    _bgPriority = bgPriority;
    NMV2DeviceState *st = nm_v2_state(_device);
    if (st && st->_dev) {
        nm_v2_device_set_priority(st->_dev, (uint32_t)_gpuPriority, (uint32_t)_bgPriority);
    }
    return YES;
}
- (pid_t)responsibleProcess { return _responsiblePid; }
- (void)setResponsibleProcess:(pid_t)pid { _responsiblePid = pid; }
- (void)_commitBuffer:(NMV2CommandBuffer *)cb preferInline:(BOOL)preferInline {
    if (!cb) return;
    NSMutableArray<NMV2CommandBuffer *> *inlinePrefix = nil;
    BOOL runInline = NO;

    [_queueCond lock];
    if (!cb->_enqueuedInQueue) {
        cb->_enqueuedInQueue = YES;
        [_enqueuedOrder addObject:cb];
    }
    if (!cb->_committedFlag) {
        @synchronized(cb) {
            if (cb->_status < MTLCommandBufferStatusCommitted) {
                cb->_status = MTLCommandBufferStatusCommitted;
            }
            cb->_waitFlagAtCommit = cb->_hasEventWaits;
            cb->_hasSegmentsAtCommit = (cb->_segments.count > 0);
        }
        cb->_committedFlag = YES;
        [_inFlightCommitted addObject:cb];
    }

    // Move continuous committed prefix from `_enqueuedOrder` into `_readyToSubmit`
    // in strict Metal enqueue order while holding `_queueCond`.
    BOOL movedAnyToReady = NO;
    while (_enqueuedOrder.count > 0) {
        NMV2CommandBuffer *head = _enqueuedOrder[0];
        if (!head->_committedFlag) break;
        [_enqueuedOrder removeObjectAtIndex:0];
        if (!head->_queuedForSubmit) {
            head->_queuedForSubmit = YES;
            head->_submitSeq = ++_issuedSubmitSeq;
            [_readyToSubmit addObject:head];
            _pendingSubmitCount += 1u;
            if (head->_waitFlagAtCommit) {
                _pendingEventWaitSubmitCount += 1u;
            }
            movedAnyToReady = YES;
        }
    }

    // Inline caller-thread fast-path for `commitAndWaitUntilSubmitted` (eliminates the
    // 48-level XNU priority inversion between pri-79 WindowServer and background submit workers!):
    // Claim the single `_submitExecuting` token and pop ONLY the prefix `[0..idx(cb)]`
    // when no active submitter holds the token, caller is not re-entering `_executeCommitOnSubmitQueue`,
    // and `cb` reached `_readyToSubmit`.
    // Also allow callers already executing directly on `commitQueue` (`_submitQueue`) to take over
    // `[0..idx(cb)]` inline (even with waits/segments) so they never deadlock waiting behind themselves!
    const BOOL onSubmitQ = (dispatch_get_specific(&kNMV2SubmitQueueKey) == (__bridge void *)self);
    if (preferInline && !_submitExecuting &&
        tNMV2ActiveSubmitQueue != (__bridge const void *)self) {
        const NSUInteger idx = [_readyToSubmit indexOfObjectIdenticalTo:cb];
        if (idx != NSNotFound) {
            BOOL prefixAllowed = YES;
            if (!onSubmitQ) {
                for (NSUInteger i = 0; i <= idx; ++i) {
                    NMV2CommandBuffer *item = _readyToSubmit[i];
                    if (item->_waitFlagAtCommit || item->_hasSegmentsAtCommit) {
                        prefixAllowed = NO;
                        break;
                    }
                }
            }
            if (prefixAllowed) {
                const NSRange range = NSMakeRange(0, idx + 1);
                inlinePrefix = [[_readyToSubmit subarrayWithRange:range] mutableCopy];
                [_readyToSubmit removeObjectsInRange:range];
                _submitExecuting = YES;
                runInline = YES;
            }
        }
    }

    // Schedule `_submitQueue` INSIDE `_queueCond` so no two threads can race dispatch order.
    if (!runInline && !_submitExecuting && !_submitWorkerDispatched && _readyToSubmit.count > 0) {
        _submitWorkerDispatched = YES;
        dispatch_async(_submitQueue, ^{
            [self _drainSubmitWorker];
        });
    }
    if (movedAnyToReady) {
        // Wake any waiter on `_queueCond` (e.g. `finish` or `commitQueue` waiting for a blocked CB).
        [_queueCond broadcast];
    }
    [_queueCond unlock];

    if (runInline) {
        NMV2ThreadPtrScope submitScope(&tNMV2ActiveSubmitQueue, (__bridge const void *)self);
        for (NMV2CommandBuffer *item in inlinePrefix) {
            [_queueCond lock];
            _currentExecutingCB = item;
            [_queueCond unlock];
            [item _executeCommitOnSubmitQueue];
            [_queueCond lock];
            _currentExecutingCB = nil;
            [_inFlightCommitted removeObject:item];
            if (_pendingSubmitCount > 0u) _pendingSubmitCount -= 1u;
            if (item->_waitFlagAtCommit && _pendingEventWaitSubmitCount > 0u) {
                _pendingEventWaitSubmitCount -= 1u;
            }
            if (item->_submitSeq > _finishedSubmitSeq) {
                _finishedSubmitSeq = item->_submitSeq;
            }
            [_queueCond broadcast];
            [_queueCond unlock];
        }
        // Release `_submitExecuting`, and schedule `_submitQueue` if new CBs arrived behind us.
        [_queueCond lock];
        _submitExecuting = NO;
        if (_readyToSubmit.count > 0 && !_submitWorkerDispatched) {
            _submitWorkerDispatched = YES;
            dispatch_async(_submitQueue, ^{
                [self _drainSubmitWorker];
            });
        }
        [_queueCond broadcast];
        [_queueCond unlock];
    }
}
- (void)_drainSubmitWorker {
    NMV2ThreadPtrScope submitScope(&tNMV2ActiveSubmitQueue, (__bridge const void *)self);
    for (;;) {
        NMV2CommandBuffer *item = nil;
        [_queueCond lock];
        while (_submitExecuting) {
            [_queueCond wait];
        }
        if (_readyToSubmit.count > 0) {
            item = _readyToSubmit[0];
            [_readyToSubmit removeObjectAtIndex:0];
            _submitExecuting = YES;
            _currentExecutingCB = item;
        } else {
            _submitWorkerDispatched = NO;
            [_queueCond broadcast];
            [_queueCond unlock];
            return;
        }
        [_queueCond unlock];

        [item _executeCommitOnSubmitQueue];

        [_queueCond lock];
        _currentExecutingCB = nil;
        _submitExecuting = NO;
        [_inFlightCommitted removeObject:item];
        if (_pendingSubmitCount > 0u) _pendingSubmitCount -= 1u;
        if (item->_waitFlagAtCommit && _pendingEventWaitSubmitCount > 0u) {
            _pendingEventWaitSubmitCount -= 1u;
        }
        if (item->_submitSeq > _finishedSubmitSeq) {
            _finishedSubmitSeq = item->_submitSeq;
        }
        [_queueCond broadcast];
        [_queueCond unlock];
    }
}
- (id<MTLCommandBuffer>)commandBuffer {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev) return nil;
    NMV2CommandBuffer *cb = [[NMV2CommandBuffer alloc] init];
    cb->_device = _device;
    cb->_backendBox = st->_backendBox;
    cb->_queue = self;
    cb->_status = MTLCommandBufferStatusNotEnqueued;
    cb->_retainedReferences = YES;
    cb->_userDictionary = [[NSMutableDictionary alloc] init];
    cb->_scheduledHandlers = [[NSMutableArray alloc] init];
    cb->_completedHandlers = [[NSMutableArray alloc] init];
    cb->_presentedDrawables = [[NSMutableArray alloc] init];
    cb->_pendingEventWaits = [[NSMutableArray alloc] init];
    cb->_pendingEventSignals = [[NSMutableArray alloc] init];
    cb->_segments = [[NSMutableArray alloc] init];
    cb->_retainedObjects = [[NSMutableArray alloc] init];
    cb->_waitCond = [[NSCondition alloc] init];
    if (nm_v2_batch_create(st->_dev, &cb->_batch) != NM_V2_OK) {
        return nil;
    }
    return cb;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)[self commandBuffer];
    if (cb) cb->_retainedReferences = NO;
    return cb;
}
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)[self commandBuffer];
    if (!cb) return nil;
    if (descriptor) {
        [cb configWithCommandBufferDescriptor:descriptor];
    }
    return cb;
}
@end

@implementation NMV2CommandBuffer
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalCommandBuffer"; }
- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (MTLCommandBufferStatus)status {
    @synchronized(self) { return _status; }
}
- (NSError *)error {
    @synchronized(self) { return _error; }
}
- (BOOL)retainedReferences { return _retainedReferences; }
- (MTLCommandBufferErrorOption)errorOptions { return _errorOptions; }
- (void)configWithCommandBufferDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    if (!descriptor) return;
    _retainedReferences = descriptor.retainedReferences;
    _errorOptions = descriptor.errorOptions;
}
- (id)logs { return _logs ? _logs : @[]; }
- (void)setLogs:(id)logs { _logs = logs; }
- (BOOL)isProfilingEnabled { return _profilingEnabled; }
- (void)setProfilingEnabled:(BOOL)enabled { _profilingEnabled = enabled; }
- (NSDictionary *)profilingResults { return @{}; }
- (id)deadlineProfile { return nil; }
- (BOOL)sharedIndirectionTable { return _sharedIndirectionTable; }
- (void)setSharedIndirectionTable:(BOOL)flag { _sharedIndirectionTable = flag; }
- (NSUInteger)protectionOptions { return (NSUInteger)_protectionOptions; }
- (void)setProtectionOptions:(NSUInteger)opts { _protectionOptions = (uint64_t)opts; }
- (id)privateData { return _privateData; }
- (void)setPrivateData:(id)data { _privateData = data; }
- (NSUInteger)privateDataOffset { return _privateDataOffset; }
- (void)setPrivateDataOffset:(NSUInteger)offset { _privateDataOffset = offset; }
- (id)privateLoggingBuffer { return _privateLoggingBuffer; }
- (void)setPrivateLoggingBuffer:(id)buf { _privateLoggingBuffer = buf; }
- (NSUInteger)getListIndex { return 0; }
- (CFTimeInterval)kernelStartTime { @synchronized(self) { return _kernelStartTime; } }
- (CFTimeInterval)kernelEndTime { @synchronized(self) { return _kernelEndTime; } }
- (CFTimeInterval)GPUStartTime { @synchronized(self) { return _gpuStartTime; } }
- (CFTimeInterval)GPUEndTime { @synchronized(self) { return _gpuEndTime; } }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)setResponsibleTaskIDs:(const uint32_t *)taskIDs count:(uint32_t)count {
    (void)taskIDs; (void)count;
}
- (void)addPurgedResource:(id<MTLResource>)resource { (void)resource; }
- (void)addPurgedHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)encodeCacheHintTag:(NSUInteger)tag resourceGroups:(const id __nonnull [__nonnull])groups count:(NSUInteger)count {
    (void)tag; (void)groups; (void)count;
}
- (void)encodeCacheHintFinalize:(NSUInteger)tag resourceGroups:(const id __nonnull [__nonnull])groups count:(NSUInteger)count {
    (void)tag; (void)groups; (void)count;
}
- (void)setResourceGroups:(const id __nonnull [__nonnull])groups count:(NSUInteger)count {
    (void)groups; (void)count;
}
- (void)dropResourceGroups:(const id __nonnull [__nonnull])groups count:(NSUInteger)count {
    (void)groups; (void)count;
}
- (void)encodeDashboardTagForResourceGroup:(id)group { (void)group; }
- (void)encodeDashboardFinalizeForResourceGroup:(id)group dashboard:(NSUInteger)dashboard value:(NSUInteger)value forIndex:(NSUInteger)index {
    (void)group; (void)dashboard; (void)value; (void)index;
}
- (void)encodeDashboardFinalizeForResourceGroup:(id)group dashboard:(NSUInteger)dashboard values:(const NSUInteger *)values indices:(const NSUInteger *)indices count:(NSUInteger)count {
    (void)group; (void)dashboard; (void)values; (void)indices; (void)count;
}
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event { (void)event; }
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (NSMutableDictionary *)userDictionary {
    @synchronized(self) {
        if (!_userDictionary) {
            _userDictionary = [[NSMutableDictionary alloc] init];
        }
        return _userDictionary;
    }
}
- (void)enqueue {
    NMV2CommandQueue *q = _queue;
    if (q) {
        [q->_queueCond lock];
        @synchronized(self) {
            if (_status == MTLCommandBufferStatusNotEnqueued) {
                _status = MTLCommandBufferStatusEnqueued;
            }
        }
        if (!_enqueuedInQueue) {
            _enqueuedInQueue = YES;
            [q->_enqueuedOrder addObject:self];
        }
        [q->_queueCond unlock];
    } else {
        @synchronized(self) {
            if (_status == MTLCommandBufferStatusNotEnqueued) {
                _status = MTLCommandBufferStatusEnqueued;
            }
        }
    }
}
- (void)_markSubmitDoneWithQueue:(dispatch_queue_t)cbQ {
    [_waitCond lock];
    _resolvedCallbackQueuePtr = (__bridge const void *)cbQ;
    _submitDone = YES;
    [_waitCond broadcast];
    [_waitCond unlock];
}
- (void)_markCompletionStatePublished {
    [_waitCond lock];
    _completionStatePublished = YES;
    [_waitCond broadcast];
    [_waitCond unlock];
}
- (void)_markScheduledHandlersDoneWithQueue:(dispatch_queue_t)cbQ {
    [_waitCond lock];
    _resolvedCallbackQueuePtr = (__bridge const void *)cbQ;
    _submitDone = YES;
    _scheduledHandlersDone = YES;
    [_waitCond broadcast];
    [_waitCond unlock];
}
- (void)_markCompletedHandlersDone {
    [_waitCond lock];
    _completionStatePublished = YES;
    _completedHandlersDone = YES;
    [_waitCond broadcast];
    [_waitCond unlock];
}
- (void)_runCompletedDrainerOnQueue:(dispatch_queue_t)cbQ {
    void (^runBlock)(void) = ^{
        NMV2ThreadPtrScope qScope(&tNMV2ActiveCallbackQueue, cbQ ? (__bridge const void *)cbQ : tNMV2ActiveCallbackQueue);
        NMV2ThreadPtrScope cbScope(&tNMV2ActiveCompletedCB, (__bridge const void *)self);
        for (;;) {
            NSArray<MTLCommandBufferHandler> *batch = nil;
            @synchronized(self) {
                if (_completedHandlers.count > 0) {
                    batch = [_completedHandlers copy];
                    [_completedHandlers removeAllObjects];
                } else {
                    _compHandlersSealed = YES;
                    _compDrainerActive = NO;
                    break;
                }
            }
            for (MTLCommandBufferHandler h in batch) {
                h(self);
            }
        }
        [self _markCompletedHandlersDone];
    };
    if (cbQ) {
        dispatch_async(cbQ, runBlock);
    } else {
        runBlock();
    }
}
- (void)_startCompletedDeliveryOnQueue:(dispatch_queue_t)cbQ {
    BOOL emptyFastPath = NO;
    BOOL shouldLaunch = NO;
    @synchronized(self) {
        if (_completedHandlers.count == 0) {
            _compHandlersSealed = YES;
            emptyFastPath = YES;
        } else if (!_compDrainerActive) {
            _compDrainerActive = YES;
            shouldLaunch = YES;
        }
    }
    if (emptyFastPath) {
        [self _markCompletedHandlersDone];
        return;
    }
    if (shouldLaunch) {
        [self _runCompletedDrainerOnQueue:cbQ];
    }
}
- (void)_runScheduledDrainerOnQueue:(dispatch_queue_t)cbQ {
    void (^runBlock)(void) = ^{
        NMV2ThreadPtrScope qScope(&tNMV2ActiveCallbackQueue, cbQ ? (__bridge const void *)cbQ : tNMV2ActiveCallbackQueue);
        NMV2ThreadPtrScope cbScope(&tNMV2ActiveScheduledCB, (__bridge const void *)self);
        BOOL triggerComp = NO;
        for (;;) {
            NSArray<MTLCommandBufferHandler> *batch = nil;
            @synchronized(self) {
                if (_scheduledHandlers.count > 0) {
                    batch = [_scheduledHandlers copy];
                    [_scheduledHandlers removeAllObjects];
                } else {
                    _schedHandlersSealed = YES;
                    _schedDrainerActive = NO;
                    _schedDispatchInFlight = NO;
                    if (_completePendingAfterSched) {
                        _completePendingAfterSched = NO;
                        triggerComp = YES;
                    }
                    break;
                }
            }
            for (MTLCommandBufferHandler h in batch) {
                h(self);
            }
        }
        [self _markScheduledHandlersDoneWithQueue:cbQ];
        if (triggerComp) {
            [self _startCompletedDeliveryOnQueue:cbQ];
        }
    };
    if (cbQ) {
        dispatch_async(cbQ, runBlock);
    } else {
        runBlock();
    }
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    MTLCommandBufferHandler copied = [block copy];
    BOOL launchDrainer = NO;
    dispatch_queue_t cbQ = nil;
    @synchronized(self) {
        [_scheduledHandlers addObject:copied];
        if (_schedHandlersSealed && !_schedDrainerActive) {
            // Post-seal late handler: keep strict per-CB FIFO even on concurrent custom `compQ`
            // by routing through the single active drainer loop on `_resolvedCallbackQueue`!
            _schedDrainerActive = YES;
            launchDrainer = YES;
            cbQ = _resolvedCallbackQueue;
        }
    }
    if (launchDrainer) {
        [self _runScheduledDrainerOnQueue:cbQ];
    }
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    MTLCommandBufferHandler copied = [block copy];
    BOOL launchDrainer = NO;
    dispatch_queue_t cbQ = nil;
    @synchronized(self) {
        [_completedHandlers addObject:copied];
        if (_compHandlersSealed && !_compDrainerActive) {
            _compDrainerActive = YES;
            launchDrainer = YES;
            cbQ = _resolvedCallbackQueue;
        }
    }
    if (launchDrainer) {
        [self _runCompletedDrainerOnQueue:cbQ];
    }
}
- (void)__waitUntilScheduledAsync:(MTLCommandBufferHandler)handler {
    [self addScheduledHandler:handler];
}
- (void)__waitUntilCompletedAsync:(MTLCommandBufferHandler)handler {
    [self addCompletedHandler:handler];
}
- (void)_enqueuePresentDrawable:(id<MTLDrawable>)drawable mode:(uint32_t)mode param:(double)param {
    if (!drawable) return;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted) return;
    }
    NMV2Texture *nmTex = nil;
    if ([drawable respondsToSelector:@selector(texture)]) {
        id<MTLTexture> dtex = ((id<MTLTexture> (*)(id, SEL))objc_msgSend)(drawable, @selector(texture));
        if ([dtex isKindOfClass:[NMV2Texture class]]) {
            nmTex = (NMV2Texture *)dtex;
        }
    }
    if (nmTex && _batch && nmTex->_res.token_id != 0) {
        // Phase 3 Layer 4: emit A740 CCU clean + CACHE_FLUSH7 + WAIT_MEM_WRITES + WFI
        // and reject direct UBWC compressed scanout (Contract 7) before display handoff.
        const int32_t rc = nm_v2_batch_present_drawable(
            _batch,
            nmTex->_res.token_id,
            nmTex->_res.token_generation,
            nmTex->_res.token_kind,
            nmTex->_res.token_flags);
        if (rc != NM_V2_OK) {
            @synchronized(self) {
                if (!_error) {
                    _error = nm_make_error(rc, @"presentDrawable rejected by scanout contract (e.g. UBWC or invalid target)");
                }
            }
            return;
        }
        [_retainedObjects addObject:nmTex];
        _hasGpuCommands = YES;
    }
    NMV2PendingPresent *pending = [[NMV2PendingPresent alloc] init];
    pending->_drawable = drawable;
    pending->_texture = nmTex;
    pending->_mode = mode;
    pending->_param = param;
    @synchronized(self) {
        [_presentedDrawables addObject:pending];
        [_retainedObjects addObject:drawable];
    }
}
- (void)presentDrawable:(id<MTLDrawable>)drawable {
    [self _enqueuePresentDrawable:drawable mode:kNMV2PresentNow param:0.0];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime {
    [self _enqueuePresentDrawable:drawable mode:kNMV2PresentAtTime param:(double)presentationTime];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    [self _enqueuePresentDrawable:drawable mode:kNMV2PresentAfterMinDuration param:(double)duration];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable options:(NSDictionary *)options {
    (void)options;
    [self presentDrawable:drawable];
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (![event isKindOfClass:[NMV2Event class]] || !_batch) return;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted) return;
    }
    NMV2Event *ev = (NMV2Event *)event;
    const int32_t rc = nm_v2_batch_signal_event(
        _batch, ev->_eventRes.token_id, ev->_eventRes.token_generation,
        ev->_eventRes.token_kind, ev->_eventRes.token_flags, 0ULL, value);
    if (rc != NM_V2_OK) {
        @synchronized(self) {
            if (!_error) _error = nm_make_error(rc, @"encodeSignalEvent failed");
        }
        return;
    }
    NMV2PendingEventOp *op = [[NMV2PendingEventOp alloc] init];
    op->_event = ev;
    op->_value = value;
    @synchronized(self) {
        [_pendingEventSignals addObject:op];
        [_retainedObjects addObject:ev];
    }
    _hasGpuCommands = YES;
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)agentMask {
    (void)agentMask;
    [self encodeSignalEvent:event value:value];
}
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value {
    [self encodeSignalEvent:event value:value];
}
- (BOOL)_sealCurrentBatchSegment {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev || !_batch) return NO;
    NmV2CommandBatch *fresh = nullptr;
    if (nm_v2_batch_create(st->_dev, &fresh) != NM_V2_OK || !fresh) {
        @synchronized(self) {
            if (!_error) _error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to create split command batch");
        }
        return NO;
    }
    NMV2CmdSegment *seg = [[NMV2CmdSegment alloc] init];
    seg->_kind = kNMV2SegGpuBatch;
    @synchronized(self) {
        seg->_batch = _batch;
        if (_pendingEventSignals.count > 0) {
            seg->_signals = [_pendingEventSignals mutableCopy];
            [_pendingEventSignals removeAllObjects];
        }
        [_segments addObject:seg];
        _batch = fresh;
        // A later GPU batch segment writing new slices into the same arena chunk must
        // re-mark the chunk CPU-dirty before the later segment commits.
        _dataArenaMarkedForBatch = NO;
        _descArenaMarkedForBatch = NO;
    }
    _hasGpuCommands = NO;
    return YES;
}
- (NMV2TransientBO *)_allocDataArenaSlice:(const void *)initBytes
                                  byteLen:(size_t)byteLen
                               allocBytes:(size_t)allocBytes
                                outOffset:(uint64_t *)outOffset {
    if (outOffset) *outOffset = 0ULL;
    if (allocBytes == 0 || allocBytes > SIZE_MAX - 63u || !_device) return nil;
    const size_t sliceBytes = (allocBytes + 63u) & ~((size_t)63u);
    if (sliceBytes > (size_t)kNMV2DataArenaChunkBytes) {
        NMV2TransientBO *standalone = nm_v2_alloc_transient_bo(
            _device, NM_RES_BUFFER, initBytes, byteLen, sliceBytes);
        if (!standalone) return nil;
        @synchronized(self) {
            [_retainedObjects addObject:standalone];
        }
        return standalone;
    }
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev) return nil;
    NMV2TransientBO *chunk = nil;
    uint64_t off = 0ULL;
    @synchronized(self) {
        if (!_dataArenaChunk || !_dataArenaChunk->_res.cpu_ptr ||
            _dataArenaOffset + (uint64_t)sliceBytes > _dataArenaChunk->_res.size_bytes) {
            NMV2TransientBO *fresh = nm_v2_alloc_raw_transient_chunk(
                _device, NM_RES_BUFFER, kNMV2DataArenaChunkBytes);
            if (!fresh || !fresh->_res.cpu_ptr) return nil;
            _dataArenaChunk = fresh;
            _dataArenaOffset = 0ULL;
            _dataArenaMarkedForBatch = NO;
            [_retainedObjects addObject:fresh];
        }
        chunk = _dataArenaChunk;
        off = _dataArenaOffset;
        _dataArenaOffset += (uint64_t)sliceBytes;
        if (!_dataArenaMarkedForBatch) {
            nm_v2_resource_mark_cpu_written(st->_dev, chunk->_res.token_id,
                                            chunk->_res.token_generation,
                                            chunk->_res.token_kind,
                                            chunk->_res.token_flags);
            _dataArenaMarkedForBatch = YES;
        }
    }
    uint8_t *dst = (uint8_t *)chunk->_res.cpu_ptr + off;
    if (initBytes && byteLen > 0) {
        const size_t n = (byteLen < sliceBytes) ? byteLen : sliceBytes;
        memcpy(dst, initBytes, n);
        if (n < sliceBytes) {
            memset(dst + n, 0, sliceBytes - n);
        }
    } else {
        memset(dst, 0, sliceBytes);
    }
    if (outOffset) *outOffset = off;
    return chunk;
}
- (NMV2TransientBO *)_allocDescArenaSliceBytes:(size_t)poolBytes
                                     outOffset:(uint64_t *)outOffset {
    if (outOffset) *outOffset = 0ULL;
    if (poolBytes == 0 || poolBytes > SIZE_MAX - 4095u || !_device) return nil;
    // A740 SP_*_BINDLESS_BASE requires 4096-byte page alignment.
    const size_t sliceBytes = (poolBytes + 4095u) & ~((size_t)4095u);
    if (sliceBytes > (size_t)kNMV2DescArenaChunkBytes) {
        NMV2TransientBO *standalone = nm_v2_alloc_transient_bo(
            _device, NM_RES_DESCRIPTOR_POOL, nullptr, 0, sliceBytes);
        if (!standalone) return nil;
        NMV2DeviceState *st = nm_v2_state(_device);
        if (st && st->_dev) {
            nm_v2_resource_mark_cpu_written(st->_dev, standalone->_res.token_id,
                                            standalone->_res.token_generation,
                                            standalone->_res.token_kind,
                                            standalone->_res.token_flags);
        }
        @synchronized(self) {
            [_retainedObjects addObject:standalone];
        }
        return standalone;
    }
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st || !st->_dev) return nil;
    NMV2TransientBO *chunk = nil;
    uint64_t off = 0ULL;
    @synchronized(self) {
        if (!_descArenaChunk || !_descArenaChunk->_res.cpu_ptr ||
            _descArenaOffset + (uint64_t)sliceBytes > _descArenaChunk->_res.size_bytes) {
            NMV2TransientBO *fresh = nm_v2_alloc_raw_transient_chunk(
                _device, NM_RES_DESCRIPTOR_POOL, kNMV2DescArenaChunkBytes);
            if (!fresh || !fresh->_res.cpu_ptr) return nil;
            _descArenaChunk = fresh;
            _descArenaOffset = 0ULL;
            _descArenaMarkedForBatch = NO;
            [_retainedObjects addObject:fresh];
        }
        chunk = _descArenaChunk;
        off = _descArenaOffset;
        _descArenaOffset += (uint64_t)sliceBytes;
        if (!_descArenaMarkedForBatch) {
            nm_v2_resource_mark_cpu_written(st->_dev, chunk->_res.token_id,
                                            chunk->_res.token_generation,
                                            chunk->_res.token_kind,
                                            chunk->_res.token_flags);
            _descArenaMarkedForBatch = YES;
        }
    }
    memset((uint8_t *)chunk->_res.cpu_ptr + off, 0, poolBytes);
    if (outOffset) *outOffset = off;
    return chunk;
}
- (BOOL)_appendDeferredCpuBlit:(BOOL (^)(NMV2DeviceState *st, NSError **outErr))block {
    return [self _appendDeferredCpuBlitToRootToken:0ULL iosurfaceId:0u block:block];
}
- (BOOL)_appendDeferredCpuBlitToRootToken:(uint64_t)dstRootToken
                              iosurfaceId:(uint32_t)dstIosurfaceId
                                    block:(BOOL (^)(NMV2DeviceState *st, NSError **outErr))block {
    if (!block) return YES;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted) return NO;
    }
    if (_hasGpuCommands || _pendingEventSignals.count > 0) {
        if (![self _sealCurrentBatchSegment]) return NO;
    }
    NMV2CmdSegment *seg = [[NMV2CmdSegment alloc] init];
    seg->_kind = kNMV2SegCpuBlit;
    seg->_cpuAction = [block copy];
    seg->_cpuWriteRootToken = dstRootToken;
    seg->_cpuWriteIosurfaceId = dstIosurfaceId;
    @synchronized(self) {
        [_segments addObject:seg];
    }
    return YES;
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (![event isKindOfClass:[NMV2Event class]] || !_batch) return;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted) return;
    }
    NMV2Event *ev = (NMV2Event *)event;
    // Detect same-command-buffer self-dependency (signal >= value already encoded on `self`).
    // D2-P0.3: Track the LATEST signal value encoded on `self` for `ev` (including sealed segments)
    // so `signal(>32-bit)` followed by `wait(<=32-bit)` NEVER uses 32-bit `CP_WAIT_REG_MEM`!
    BOOL signaledInSelf = NO;
    uint64_t latestSignaledVal = 0ULL;
    BOOL latestInCurrentBatch = NO;
    @synchronized(self) {
        for (NMV2CmdSegment *seg in _segments) {
            if (seg->_kind == kNMV2SegGpuBatch && seg->_signals) {
                for (NMV2PendingEventOp *s in seg->_signals) {
                    if (s->_event == ev && s->_value >= latestSignaledVal) {
                        latestSignaledVal = s->_value;
                        if (s->_value >= value) {
                            signaledInSelf = YES;
                            latestInCurrentBatch = NO;
                        }
                    }
                }
            }
        }
        for (NMV2PendingEventOp *s in _pendingEventSignals) {
            if (s->_event == ev && s->_value >= latestSignaledVal) {
                latestSignaledVal = s->_value;
                if (s->_value >= value) {
                    signaledInSelf = YES;
                    latestInCurrentBatch = YES;
                }
            }
        }
    }
    if (signaledInSelf) {
        // #237.4 + D2-P0.3: CP_WAIT_REG_MEM(WRITE_GE) is a 32-bit hardware compare on A740.
        // Only enable gpuPoll=1 when BOTH the waited value AND the latest signaled value fit in 32 bits
        // and sit in the current unsealed GPU batch.
        const uint32_t gpuPoll = (latestInCurrentBatch && ev->_eventRes.token_id != 0 &&
                                  value <= UINT32_MAX && latestSignaledVal <= UINT32_MAX) ? 1u : 0u;
        const int32_t rc = nm_v2_batch_wait_event(
            _batch, ev->_eventRes.token_id, ev->_eventRes.token_generation,
            ev->_eventRes.token_kind, ev->_eventRes.token_flags, 0ULL, value, gpuPoll);
        if (rc != NM_V2_OK) {
            @synchronized(self) {
                if (!_error) _error = nm_make_error(rc, @"encodeWaitForEvent failed");
            }
            return;
        }
        @synchronized(self) {
            [_retainedObjects addObject:ev];
        }
        _hasGpuCommands = YES;
        return;
    }

    // Cross-queue / CPU-signaled wait:
    // D2-P0.3: If we already encoded GPU commands or event signals before this wait, seal them
    // into an earlier segment so `CB A (signal X, wait Y)` submits & signals X BEFORE waiting on Y!
    BOOL needsSegmentSplit = NO;
    @synchronized(self) {
        needsSegmentSplit = (_hasGpuCommands || _pendingEventSignals.count > 0 || _segments.count > 0);
    }
    if (needsSegmentSplit) {
        if (_hasGpuCommands || _pendingEventSignals.count > 0) {
            if (![self _sealCurrentBatchSegment]) return;
        }
        NMV2CmdSegment *wseg = [[NMV2CmdSegment alloc] init];
        wseg->_kind = kNMV2SegWaitEvent;
        wseg->_waitEvent = ev;
        wseg->_waitValue = value;
        @synchronized(self) {
            [_segments addObject:wseg];
            [_retainedObjects addObject:ev];
            _hasEventWaits = YES;
        }
        // Emit a GPU barrier on the new batch after the host wait resolves.
        const int32_t rc = nm_v2_batch_wait_event(
            _batch, ev->_eventRes.token_id, ev->_eventRes.token_generation,
            ev->_eventRes.token_kind, ev->_eventRes.token_flags, 0ULL, value, 0u);
        if (rc != NM_V2_OK) {
            @synchronized(self) {
                if (!_error) _error = nm_make_error(rc, @"encodeWaitForEvent failed");
            }
            return;
        }
        _hasGpuCommands = YES;
        return;
    }

    const int32_t rc = nm_v2_batch_wait_event(
        _batch, ev->_eventRes.token_id, ev->_eventRes.token_generation,
        ev->_eventRes.token_kind, ev->_eventRes.token_flags, 0ULL, value, 0u);
    if (rc != NM_V2_OK) {
        @synchronized(self) {
            if (!_error) _error = nm_make_error(rc, @"encodeWaitForEvent failed");
        }
        return;
    }
    @synchronized(self) {
        NMV2PendingEventOp *op = [[NMV2PendingEventOp alloc] init];
        op->_event = ev;
        op->_value = value;
        [_pendingEventWaits addObject:op];
        [_retainedObjects addObject:ev];
        _hasEventWaits = YES;
    }
    _hasGpuCommands = YES;
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint32_t)timeout {
    (void)timeout;
    [self encodeWaitForEvent:event value:value];
}
- (void)_completeWithWaitCode:(int32_t)wrc
                 fenceRetired:(BOOL)fenceRetired
                  deviceState:(NMV2DeviceState *)capturedState {
    NSArray<NMV2PendingPresent *> *presents = nil;
    NSArray<NMV2PendingEventOp *> *signals = nil;
    BOOL shouldPresent = NO;
    const double nowSec = nm_v2_uptime_sec();
    @synchronized(self) {
        if (_completing || _finished) return;
        _completing = YES;
        _gpuEndTime = nowSec;
        if (_gpuStartTime == 0.0) _gpuStartTime = nowSec;
        if (_kernelEndTime == 0.0) _kernelEndTime = nowSec;
        if (_kernelStartTime == 0.0) _kernelStartTime = nowSec;
        if (wrc != NM_V2_OK) {
            _status = MTLCommandBufferStatusError;
            if (!_error) {
                _error = nm_make_error(wrc, @"nm_v2_wait_fence failed");
            }
        } else if (_status != MTLCommandBufferStatusError) {
            _status = MTLCommandBufferStatusCompleted;
            shouldPresent = YES;
        }
        presents = [_presentedDrawables copy];
        [_presentedDrawables removeAllObjects];
        signals = [_pendingEventSignals copy];
        [_pendingEventSignals removeAllObjects];
        [_pendingEventWaits removeAllObjects];
    }
    if (shouldPresent && signals.count > 0) {
        for (NMV2PendingEventOp *sig in signals) {
            if (sig->_event) {
                [sig->_event _signalFromGpuOrCpu:sig->_value];
            }
        }
    }
    if (shouldPresent && presents.count > 0) {
        static BOOL sForcePresentCpuSync = NO;
        static dispatch_once_t sPresentSyncOnce;
        dispatch_once(&sPresentSyncOnce, ^{
            const char *env = getenv("NATIVE_METAL_PRESENT_CPU_SYNC");
            sForcePresentCpuSync = (env && env[0] == '1') ? YES : NO;
        });
        NMV2DeviceState *st = capturedState ?: nm_v2_state(_device);
        for (NMV2PendingPresent *p in presents) {
            // Stage B Run #9 Phase 5 120 Hz win: presented CAMetalDrawables are consumed by
            // WindowServer (Adreno GPU TPL1) or GopFramebuffer DPU DMA (`dpu-scanout=2`) / GPU copy
            // (`fb-gpu=1`), and UniXNU's legacy CPU copy fallback explicitly calls `flush_dcache64`
            // (NativeLegacyDisplay.cpp:717). Keeping `GpuDirty` intact in sync.rs ensures any
            // explicit Metal CPU `getBytes:` readback still invalidates CPU cache on demand while
            // eliminating hundreds of MiB/s of redundant ARM64 `dc civac` on every presentDrawable!
            if (sForcePresentCpuSync && p->_texture && st && st->_dev && p->_texture->_res.token_id != 0) {
                nm_v2_resource_prepare_cpu_read(
                    st->_dev,
                    p->_texture->_res.token_id,
                    p->_texture->_res.token_generation,
                    p->_texture->_res.token_kind,
                    p->_texture->_res.token_flags);
            }
            if (p->_drawable) {
                if (p->_mode == kNMV2PresentAtTime &&
                    [p->_drawable respondsToSelector:@selector(presentAtTime:)]) {
                    [p->_drawable presentAtTime:p->_param];
                } else if (p->_mode == kNMV2PresentAfterMinDuration &&
                           [p->_drawable respondsToSelector:@selector(presentAfterMinimumDuration:)]) {
                    [p->_drawable presentAfterMinimumDuration:p->_param];
                } else {
                    [p->_drawable present];
                }
            }
        }
    }
    if (wrc != NM_V2_OK) {
        nm_v2_diag_logf("CB complete error wrc=%d fence=%llu draws=%u dispatches=%u err=%s",
                        wrc, (unsigned long long)_fenceValue, _diagDrawCount, _diagDispatchCount,
                        _error.localizedDescription.UTF8String ?: "");
    }
    NMV2DeviceState *recycleSt = capturedState ?: nm_v2_state(_device);
    __attribute__((objc_precise_lifetime)) NSArray *retiredToRecycle = nil;
    __attribute__((objc_precise_lifetime)) NSArray *droppedRetained = nil;
    __attribute__((objc_precise_lifetime)) NSArray *toQuarantine = nil;
    @synchronized(self) {
        _finished = YES;
        _dataArenaChunk = nil;
        _dataArenaOffset = 0ULL;
        _dataArenaMarkedForBatch = NO;
        _descArenaChunk = nil;
        _descArenaOffset = 0ULL;
        _descArenaMarkedForBatch = NO;
        // Pass D1/D2 P1 + Phase 5 P0: Whenever any submitted kernel fence is NOT confirmed retired
        // (whether timeout OR fault/I/O error), the GPU may STILL be reading transient/arena BOs!
        // Quarantine ALL _retainedObjects on NMV2DeviceState (no retain cycle with `_backendBox`;
        // on device teardown, each unretired root/buffer transfers its back-pointer-free IOSurface
        // or host deallocator to `_backendBox` until kernel connection close!).
        if (!fenceRetired) {
            if (_retainedObjects.count > 0) {
                toQuarantine = [_retainedObjects copy];
            }
        } else if (wrc == NM_V2_OK && recycleSt && _retainedObjects.count > 0) {
            retiredToRecycle = [_retainedObjects copy];
        } else if (_retainedObjects.count > 0) {
            // Release strictly outside `@synchronized(self)` so wrapper dealloc -> `_releaseIoSurfaceRoot:`
            // never nests inside CB lock.
            droppedRetained = [_retainedObjects copy];
        }
        [_retainedObjects removeAllObjects];
    }
    if (toQuarantine.count > 0 && recycleSt) {
        @synchronized(recycleSt) {
            [recycleSt->_timedOutRetained addObjectsFromArray:toQuarantine];
        }
    }
    // `objc_precise_lifetime` guarantees ARC releases these snapshots strictly AFTER `@synchronized(self)`.
    toQuarantine = nil;
    droppedRetained = nil;
    if (wrc != NM_V2_OK && recycleSt) {
        [recycleSt _purgeTransientBoPool];
        // Bump epoch and purge idle RO roots (never touches quarantined objects!). Disable future
        // idle admission only on an actual GPU fault or unretired fence (not a CPU event wait timeout).
        [recycleSt _purgeIdleIoSurfaceRootsForFault:(wrc == NM_V2_ERR_FAULT || !fenceRetired)
                                          bumpEpoch:YES];
    } else if (recycleSt) {
        if (retiredToRecycle) {
            for (id obj in retiredToRecycle) {
                if ([obj isKindOfClass:[NMV2TransientBO class]]) {
                    NMV2TransientBO *tbo = (NMV2TransientBO *)obj;
                    if (tbo->_poolEligible) {
                        [recycleSt _recycleTransientBO:tbo];
                    }
                }
            }
        }
        // Fast no-op when empty; reaps any deferred-destroy IOSurface root now that this fence retired.
        [recycleSt _reapPendingDestroyIoSurfaceRoots];
    }
    retiredToRecycle = nil;
    // Publish completion state BEFORE delivering completedHandlers (for normal retirement this
    // happens strictly after `nm_v2_wait_fence == NM_V2_OK`; on 5s timeout/error, resources are
    // quarantined above and callers observe `MTLCommandBufferStatusError`).
    [self _markCompletionStatePublished];
    BOOL deferUntilSchedFinishes = NO;
    dispatch_queue_t cbQ = nil;
    @synchronized(self) {
        cbQ = _resolvedCallbackQueue;
        if (_schedDispatchInFlight) {
            _completePendingAfterSched = YES;
            deferUntilSchedFinishes = YES;
        }
    }
    if (!deferUntilSchedFinishes) {
        [self _startCompletedDeliveryOnQueue:cbQ];
    }
}
- (void)_executeCommitOnSubmitQueue {
    NSArray<NMV2PendingEventOp *> *waits = nil;
    NSArray<NMV2CmdSegment *> *segs = nil;
    NMV2DeviceState *st = nm_v2_state(_device);
    uint64_t submittedFence = 0;
    int32_t commitRc = NM_V2_OK;
    BOOL hasExistingError = NO;
    BOOL allSubmittedFencesRetired = YES;

    @synchronized(self) {
        _kernelStartTime = nm_v2_uptime_sec();
        hasExistingError = (_error != nil);
        waits = [_pendingEventWaits copy];
        // Keep `_segments` attached on `self` until after waits and commit finish so concurrent
        // `nm_v2_cb_has_write_to_buffer` checks remain safe and observe CPU-blit/split writes!
        segs = [_segments copy];
        // Seal per-CB arenas on commit; chunks remain retained in `_retainedObjects` until all
        // submitted segments finish (or are quarantined on timeout).
        _dataArenaChunk = nil;
        _dataArenaOffset = 0ULL;
        _dataArenaMarkedForBatch = NO;
        _descArenaChunk = nil;
        _descArenaOffset = 0ULL;
        _descArenaMarkedForBatch = NO;
    }

    // Phase 3 Layer 7: Wait on leading cross-queue / CPU-signaled MTLEvent / MTLSharedEvent conditions
    // BEFORE submitting to the single-ring A740 hardware queue -> 100% deadlock-free across queues!
    if (!hasExistingError && waits.count > 0) {
        for (NMV2PendingEventOp *w in waits) {
            if (w->_event && ![w->_event _waitForValue:w->_value timeoutSeconds:10.0]) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_TIMEOUT, @"encodeWaitForEvent timed out waiting for signal");
                }
                hasExistingError = YES;
                commitRc = NM_V2_ERR_TIMEOUT;
                break;
            }
        }
    }

    // D2-P0.3 / D2-P0.4: Execute any earlier ordered segments (split GPU batches, mid-CB event waits,
    // and deferred CPU blit fallbacks) strictly in program order BEFORE committing the tail `_batch`.
    if (!hasExistingError && segs.count > 0) {
        if (!st || !st->_dev) {
            hasExistingError = YES;
            commitRc = NM_V2_ERR_BACKEND;
            @synchronized(self) {
                if (!_error) _error = nm_make_error(NM_V2_ERR_BACKEND, @"device unavailable during segment execution");
            }
        } else {
            for (NMV2CmdSegment *seg in segs) {
                if (seg->_kind == kNMV2SegGpuBatch && seg->_batch) {
                    uint64_t segFence = 0;
                    const int32_t crc = nm_v2_batch_commit(st->_dev, seg->_batch, &segFence);
                    if (crc != NM_V2_OK) {
                        char errBuf[512];
                        nm_v2_diag_logf("split segment commit failed rc=%d fence=%llu draws=%u dispatches=%u detail=%s",
                                        crc, (unsigned long long)segFence, _diagDrawCount, _diagDispatchCount,
                                        nm_v2_fetch_dev_err(st->_dev, errBuf, sizeof(errBuf)));
                        commitRc = crc;
                        // If kernel submit_ibs succeeded before post-submit error, wait for
                        // segFence; if wait does NOT confirm retirement, quarantine BOs.
                        if (segFence != 0) {
                            const int32_t wrc = nm_v2_wait_fence(st->_dev, segFence, 5000000000ULL);
                            if (wrc != NM_V2_OK) {
                                allSubmittedFencesRetired = NO;
                                if (wrc == NM_V2_ERR_TIMEOUT) {
                                    commitRc = NM_V2_ERR_TIMEOUT;
                                }
                            }
                        }
                        hasExistingError = YES;
                        @synchronized(self) {
                            if (!_error) _error = nm_make_error(commitRc, @"split segment nm_v2_batch_commit failed");
                        }
                        break;
                    }
                    if (segFence != 0) {
                        const int32_t wrc = nm_v2_wait_fence(st->_dev, segFence, 5000000000ULL);
                        if (wrc != NM_V2_OK) {
                            allSubmittedFencesRetired = NO;
                            commitRc = wrc;
                            hasExistingError = YES;
                            @synchronized(self) {
                                if (!_error) _error = nm_make_error(wrc, @"split segment nm_v2_wait_fence failed");
                            }
                            break;
                        }
                    }
                    for (NMV2PendingEventOp *sig in seg->_signals) {
                        if (sig->_event) {
                            [sig->_event _signalFromGpuOrCpu:sig->_value];
                        }
                    }
                } else if (seg->_kind == kNMV2SegWaitEvent && seg->_waitEvent) {
                    if (![seg->_waitEvent _waitForValue:seg->_waitValue timeoutSeconds:10.0]) {
                        commitRc = NM_V2_ERR_TIMEOUT;
                        hasExistingError = YES;
                        @synchronized(self) {
                            if (!_error) _error = nm_make_error(NM_V2_ERR_TIMEOUT, @"mid-CB encodeWaitForEvent timed out");
                        }
                        break;
                    }
                } else if (seg->_kind == kNMV2SegCpuBlit && seg->_cpuAction) {
                    // Drain any earlier asynchronously submitted GPU batches on this device before
                    // host CPU blit reads/writes shared memory so cross-CB ordering is strictly preserved!
                    const int32_t idleRc = nm_v2_device_wait_idle(st->_dev, 5000000000ULL);
                    if (idleRc != NM_V2_OK) {
                        commitRc = idleRc;
                        hasExistingError = YES;
                        @synchronized(self) {
                            if (!_error) _error = nm_make_error(idleRc, @"device wait idle failed before deferred CPU blit");
                        }
                        break;
                    }
                    NSError *cpuErr = nil;
                    if (!seg->_cpuAction(st, &cpuErr)) {
                        commitRc = cpuErr ? (int32_t)cpuErr.code : NM_V2_ERR_BACKEND;
                        hasExistingError = YES;
                        @synchronized(self) {
                            if (!_error) _error = cpuErr ?: nm_make_error(NM_V2_ERR_BACKEND, @"deferred CPU blit failed");
                        }
                        break;
                    }
                }
            }
        }
    }

    if (hasExistingError) {
        if (commitRc == NM_V2_OK) commitRc = NM_V2_ERR_UNSUPPORTED;
        @synchronized(self) {
            _kernelEndTime = nm_v2_uptime_sec();
            _gpuStartTime = _kernelEndTime;
            _status = MTLCommandBufferStatusError;
            [_segments removeAllObjects];
        }
    } else if (!st || !st->_dev || !_batch) {
        commitRc = NM_V2_ERR_BACKEND;
        @synchronized(self) {
            _kernelEndTime = nm_v2_uptime_sec();
            _gpuStartTime = _kernelEndTime;
            _status = MTLCommandBufferStatusError;
            _error = nm_make_error(NM_V2_ERR_BACKEND, @"device or batch unavailable");
            [_segments removeAllObjects];
        }
    } else {
        @synchronized(self) {
            _committingTailBatch = YES;
        }
        commitRc = nm_v2_batch_commit(st->_dev, _batch, &submittedFence);
        const double tSched = nm_v2_uptime_sec();
        uint64_t subNo = 0;
        @synchronized(st) {
            subNo = ++st->_diagSubmitCount;
        }
        if (commitRc != NM_V2_OK) {
            char errBuf[512];
            nm_v2_diag_logf("submit #%llu rc=%d fence=%llu draws=%u dispatches=%u segs=%lu detail=%s",
                            (unsigned long long)subNo, commitRc, (unsigned long long)submittedFence,
                            _diagDrawCount, _diagDispatchCount, (unsigned long)segs.count,
                            nm_v2_fetch_dev_err(st->_dev, errBuf, sizeof(errBuf)));
        } else if (subNo <= 16ULL) {
            nm_v2_diag_logf("submit #%llu rc=%d fence=%llu draws=%u dispatches=%u segs=%lu",
                            (unsigned long long)subNo, commitRc, (unsigned long long)submittedFence,
                            _diagDrawCount, _diagDispatchCount, (unsigned long)segs.count);
        }
        @synchronized(self) {
            _committingTailBatch = NO;
            [_segments removeAllObjects];
            _kernelEndTime = tSched;
            _gpuStartTime = tSched;
            if (commitRc != NM_V2_OK) {
                _status = MTLCommandBufferStatusError;
                _error = nm_make_error(commitRc, @"nm_v2_batch_commit failed");
            } else {
                _fenceValue = submittedFence;
                _status = MTLCommandBufferStatusScheduled;
            }
        }
    }

    // Fix one immutable callback queue per CB for both scheduled and completed phases so
    // concurrent/switched completionQueues still strictly order scheduled BEFORE completed!
    dispatch_queue_t cbQ = _queue ? ([_queue completionQueue] ?: _queue->_callbackQueue) : nil;
    BOOL needSchedDrainer = NO;
    @synchronized(self) {
        _resolvedCallbackQueue = cbQ;
        if (_scheduledHandlers.count == 0) {
            _schedHandlersSealed = YES;
            _schedDrainerActive = NO;
            _schedDispatchInFlight = NO;
        } else {
            _schedDrainerActive = YES;
            _schedDispatchInFlight = YES;
            needSchedDrainer = YES;
        }
    }
    if (needSchedDrainer) {
        [self _markSubmitDoneWithQueue:cbQ];
        [self _runScheduledDrainerOnQueue:cbQ];
    } else {
        // Fast path (99.9% of WindowServer/CA frames): zero scheduledHandlers -> mark done inline!
        [self _markScheduledHandlersDoneWithQueue:cbQ];
    }

    // Drive fence retirement & completedHandlers asynchronously on the device's serial
    // completion queue so WindowServer/CA/MPS callers using commit+addCompletedHandler
    // NEVER leak in-flight batches or stall on max_inflight_batches=64 (#179.4).
    // Always track `fenceRetired` separately from `finalRc` so ANY unconfirmed fence wait
    // (timeout OR fault/I/O error) quarantines _retainedObjects rather than freeing active DMA BOs.
    if (submittedFence != 0 && st && st->_dev) {
        if (st->_completionQueue) {
            dispatch_async(st->_completionQueue, ^{
                const int32_t wrc = nm_v2_wait_fence(st->_dev, submittedFence, 5000000000ULL);
                const BOOL tailRetired = (wrc == NM_V2_OK);
                const int32_t finalRc = (wrc == NM_V2_ERR_TIMEOUT)
                    ? NM_V2_ERR_TIMEOUT
                    : ((commitRc != NM_V2_OK) ? commitRc : wrc);
                [self _completeWithWaitCode:finalRc
                               fenceRetired:(allSubmittedFencesRetired && tailRetired)
                                deviceState:st];
            });
        } else {
            const int32_t wrc = nm_v2_wait_fence(st->_dev, submittedFence, 5000000000ULL);
            const BOOL tailRetired = (wrc == NM_V2_OK);
            const int32_t finalRc = (wrc == NM_V2_ERR_TIMEOUT)
                ? NM_V2_ERR_TIMEOUT
                : ((commitRc != NM_V2_OK) ? commitRc : wrc);
            [self _completeWithWaitCode:finalRc
                           fenceRetired:(allSubmittedFencesRetired && tailRetired)
                            deviceState:st];
        }
    } else {
        [self _completeWithWaitCode:commitRc fenceRetired:allSubmittedFencesRetired deviceState:st];
    }
}
- (void)commit {
    if (_queue) {
        [_queue _commitBuffer:self preferInline:NO];
        return;
    }
    BOOL shouldRun = NO;
    @synchronized(self) {
        if (_status < MTLCommandBufferStatusCommitted) {
            _status = MTLCommandBufferStatusCommitted;
            _committedFlag = YES;
            shouldRun = YES;
        }
    }
    if (shouldRun) {
        [self _executeCommitOnSubmitQueue];
    }
}
- (void)commitAndHold {
    [self commit];
}
- (void)commitWithDeadline:(uint64_t)deadline {
    (void)deadline;
    [self commit];
}
- (BOOL)commitAndWaitUntilSubmitted {
    if (_queue) {
        [_queue _commitBuffer:self preferInline:YES];
    } else {
        [self commit];
    }
    [self waitUntilScheduled];
    return ([self status] != MTLCommandBufferStatusError);
}
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline {
    (void)deadline;
    return [self commitAndWaitUntilSubmitted];
}
- (BOOL)_isOccupyingCallbackQueueLocked {
    // Caller MUST hold `_waitCond`. Uses only leaf checks (TLS, dispatch_get_specific,
    // pthread_main_np, and `_resolvedCallbackQueuePtr` protected by `_waitCond`).
    if (tNMV2ActiveScheduledCB == (__bridge const void *)self ||
        tNMV2ActiveCompletedCB == (__bridge const void *)self) {
        return YES;
    }
    const void *resolvedPtr = _resolvedCallbackQueuePtr;
    if (resolvedPtr) {
        if (tNMV2ActiveCallbackQueue == resolvedPtr) return YES;
        if (dispatch_get_specific(&kNMV2CustomCompQueueKey) == resolvedPtr) return YES;
        if (resolvedPtr == (__bridge const void *)dispatch_get_main_queue() && pthread_main_np() != 0) {
            return YES;
        }
        if (_queue && resolvedPtr == (__bridge const void *)_queue->_submitQueue &&
            dispatch_get_specific(&kNMV2SubmitQueueKey) == (__bridge void *)_queue) {
            return YES;
        }
    }
    if (_queue && _queue->_callbackQueue &&
        tNMV2ActiveCallbackQueue == (__bridge const void *)_queue->_callbackQueue) {
        return YES;
    }
    return NO;
}
- (void)_ensureSubmittedIfOnSubmitQueue {
    NMV2CommandQueue *q = _queue;
    if (!q ||
        dispatch_get_specific(&kNMV2SubmitQueueKey) != (__bridge void *)q ||
        tNMV2ActiveSubmitQueue == (__bridge const void *)q) {
        return;
    }
    for (;;) {
        [_waitCond lock];
        const BOOL done = _submitDone;
        [_waitCond unlock];
        if (done) return;

        [q->_queueCond lock];
        if ([q->_readyToSubmit containsObject:self]) {
            [q->_queueCond unlock];
            [q _takeOverReadyOnSubmitQueueUpTo:self];
            continue;
        }
        // Check again if another thread finished submitting `self` (or `self` is still behind
        // an uncommitted predecessor in `_enqueuedOrder`, waiting for another thread to commit).
        const BOOL stillTracked = (q->_currentExecutingCB == self) ||
                                  [q->_enqueuedOrder containsObject:self] ||
                                  [q->_inFlightCommitted containsObject:self];
        if (!stillTracked) {
            [q->_queueCond unlock];
            return;
        }
        [q->_queueCond wait];
        [q->_queueCond unlock];
    }
}
- (void)waitUntilScheduled {
    if ([self status] < MTLCommandBufferStatusCommitted) {
        if (_queue) {
            [_queue _commitBuffer:self preferInline:YES];
        } else {
            [self commit];
        }
    }
    [self _ensureSubmittedIfOnSubmitQueue];
    [_waitCond lock];
    for (;;) {
        const BOOL reentrant = [self _isOccupyingCallbackQueueLocked];
        if (reentrant ? _submitDone : _scheduledHandlersDone) {
            break;
        }
        [_waitCond wait];
    }
    [_waitCond unlock];
}
- (void)waitUntilCompleted {
    if ([self status] < MTLCommandBufferStatusCommitted) {
        if (_queue) {
            [_queue _commitBuffer:self preferInline:YES];
        } else {
            [self commit];
        }
    }
    [self _ensureSubmittedIfOnSubmitQueue];
    [_waitCond lock];
    for (;;) {
        const BOOL reentrant = [self _isOccupyingCallbackQueueLocked];
        if (reentrant ? _completionStatePublished : _completedHandlersDone) {
            break;
        }
        [_waitCond wait];
    }
    [_waitCond unlock];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    NMV2BlitCommandEncoder *enc = [[NMV2BlitCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    return enc;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)descriptor {
    (void)descriptor;
    return [self blitCommandEncoder];
}
- (id<MTLBlitCommandEncoder>)sampledBlitCommandEncoder:(void *)programInfoBuffer capacity:(NSUInteger)capacity {
    (void)programInfoBuffer; (void)capacity;
    return [self blitCommandEncoder];
}
- (id<MTLBlitCommandEncoder>)sampledBlitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)descriptor
                                                   programInfoBuffer:(void *)programInfoBuffer
                                                            capacity:(NSUInteger)capacity {
    (void)descriptor; (void)programInfoBuffer; (void)capacity;
    return [self blitCommandEncoder];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    NMV2ComputeCommandEncoder *enc = [[NMV2ComputeCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    enc->_dispatchType = dispatchType;
    return enc;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType
                                                       substreamCount:(uint32_t)substreamCount {
    (void)substreamCount;
    return [self computeCommandEncoderWithDispatchType:dispatchType];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)descriptor {
    const MTLDispatchType dt = descriptor ? descriptor.dispatchType : MTLDispatchTypeSerial;
    return [self computeCommandEncoderWithDispatchType:dt];
}
- (id<MTLComputeCommandEncoder>)sampledComputeCommandEncoderWithProgramInfoBuffer:(void *)programInfoBuffer
                                                                         capacity:(NSUInteger)capacity {
    (void)programInfoBuffer; (void)capacity;
    return [self computeCommandEncoder];
}
- (id<MTLComputeCommandEncoder>)sampledComputeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType
                                                           programInfoBuffer:(void *)programInfoBuffer
                                                                    capacity:(NSUInteger)capacity {
    (void)programInfoBuffer; (void)capacity;
    return [self computeCommandEncoderWithDispatchType:dispatchType];
}
- (id<MTLComputeCommandEncoder>)sampledComputeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)descriptor
                                                         programInfoBuffer:(void *)programInfoBuffer
                                                                  capacity:(NSUInteger)capacity {
    (void)programInfoBuffer; (void)capacity;
    return [self computeCommandEncoderWithDescriptor:descriptor];
}
- (id<MTLRenderCommandEncoder>)sampledRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)descriptor
                                                       programInfoBuffer:(void *)programInfoBuffer
                                                                capacity:(NSUInteger)capacity {
    (void)programInfoBuffer; (void)capacity;
    return [self renderCommandEncoderWithDescriptor:descriptor];
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)desc {
    if (!desc || !_batch) {
        @synchronized(self) {
            _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"renderCommandEncoderWithDescriptor: invalid descriptor or batch");
        }
        return nil;
    }

    NmV2RenderPassDesc rp{};
    // Phase 3 Layer 2: default to GMEM Binning & Resolve (breaking m2v's 0% GMEM wall).
    // Rust metal-plan safely auto-downgrades individual passes to SYSMEM ONLY when genuinely
    // ineligible (real self-feedback loop, unpadded external IOSurface, or missing approval).
    // Diagnostic override: NATIVE_METAL_FORCE_SYSMEM=1.
    static BOOL sForceSysmem = NO;
    static dispatch_once_t sForceSysmemOnce;
    dispatch_once(&sForceSysmemOnce, ^{
        const char *env = getenv("NATIVE_METAL_FORCE_SYSMEM");
        sForceSysmem = (env != nullptr && env[0] == '1');
    });
    rp.render_mode = sForceSysmem ? NM_RENDER_MODE_SYSMEM : NM_RENDER_MODE_GMEM;
    rp.sample_count = 1;
    uint32_t passSampleCount = 0;
    uint32_t resolveMask = 0u;
    NmV2RenderAttachmentDesc resolveColors[8]{};
    NSMutableArray *passTextures = [[NSMutableArray alloc] init];

    const BOOL explicitWidth = (desc.renderTargetWidth > 0);
    const BOOL explicitHeight = (desc.renderTargetHeight > 0);
    uint32_t derivedWidth = explicitWidth ? (uint32_t)desc.renderTargetWidth : 0u;
    uint32_t derivedHeight = explicitHeight ? (uint32_t)desc.renderTargetHeight : 0u;
    NMV2Texture *colorTextures[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
    NMV2Texture *depth0Tex = nil;
    id<MTLTexture> depthRawTex = nil;
    NSUInteger depthRawLevel = 0;
    NSUInteger depthRawSlice = 0;
    uint32_t activeColorCount = 0u;

    // Phase 3 Layer 7: Multi-MRT (1..8) including sparse unused slots and per-MRT resolve targets!
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = desc.colorAttachments[i];
        id<MTLTexture> texObj = att ? att.texture : nil;
        if (!texObj) continue;
        if (![texObj isKindOfClass:[NMV2Texture class]]) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"color attachment is not a NativeAdrenoMetalV2 texture");
            }
            return nil;
        }
        NMV2Texture *tex = (NMV2Texture *)texObj;
        if (att.level > 0 || att.slice > 0) {
            id<MTLTexture> subTex = [tex newTextureViewWithPixelFormat:tex.pixelFormat
                                                           textureType:MTLTextureType2D
                                                                levels:NSMakeRange(att.level, 1)
                                                                slices:NSMakeRange(att.slice, 1)];
            if (![subTex isKindOfClass:[NMV2Texture class]]) {
                @synchronized(self) {
                    _error = nm_make_error(
                        NM_V2_ERR_UNSUPPORTED,
                        @"color attachment mip level/slice sub-view targeting failed or is unsupported for this layout");
                }
                return nil;
            }
            tex = (NMV2Texture *)subTex;
        }
        if (tex->_res.token_id == 0) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"color attachment texture lacks backing BO");
            }
            return nil;
        }
        const uint32_t cSamples = tex->_desc.sampleCount ? (uint32_t)tex->_desc.sampleCount : 1u;
        if (cSamples != 1u && cSamples != 2u && cSamples != 4u) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"color attachment MSAA sampleCount only supports 1, 2, or 4 on Adreno 740");
            }
            return nil;
        }
        if (passSampleCount != 0u && cSamples != passSampleCount) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                       @"all color attachments must share the same MSAA sampleCount");
            }
            return nil;
        }
        passSampleCount = cSamples;
        uint32_t cStore = 0;
        if (att.storeAction == MTLStoreActionUnknown) {
            cStore = (tex->_desc && tex->_desc.storageMode == MTLStorageModeMemoryless)
                ? NM_STORE_ACTION_DONT_CARE
                : NM_STORE_ACTION_STORE;
        } else if (!nm_v2_map_store_action(att.storeAction, &cStore)) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"unsupported color attachment MTLStoreAction");
            }
            return nil;
        }
        const BOOL wantsResolve =
            (cStore == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
             cStore == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE);
        if (wantsResolve) {
            if (cSamples <= 1u) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"MultisampleResolve storeAction requires MSAA sampleCount > 1");
                }
                return nil;
            }
            if (!att.resolveTexture || ![att.resolveTexture isKindOfClass:[NMV2Texture class]]) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"MultisampleResolve requires a valid NativeAdrenoMetalV2 resolveTexture");
                }
                return nil;
            }
            NMV2Texture *rtex = (NMV2Texture *)att.resolveTexture;
            if (att.resolveLevel > 0 || att.resolveSlice > 0) {
                id<MTLTexture> subR = [rtex newTextureViewWithPixelFormat:rtex.pixelFormat
                                                              textureType:MTLTextureType2D
                                                                   levels:NSMakeRange(att.resolveLevel, 1)
                                                                   slices:NSMakeRange(att.resolveSlice, 1)];
                if (![subR isKindOfClass:[NMV2Texture class]]) {
                    @synchronized(self) {
                        _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                               @"resolveTexture level/slice sub-view targeting failed");
                    }
                    return nil;
                }
                rtex = (NMV2Texture *)subR;
            }
            const uint32_t rSamples = rtex->_desc.sampleCount ? (uint32_t)rtex->_desc.sampleCount : 1u;
            if (rtex->_res.token_id == 0 || rSamples != 1u) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"resolveTexture must be a 1x non-MSAA texture with backing BO");
                }
                return nil;
            }
            if (rtex == tex || rtex->_res.token_id == tex->_res.token_id) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"resolveTexture must not alias multisample color attachment");
                }
                return nil;
            }
            if (rtex->_nmPixelFormat != tex->_nmPixelFormat) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"resolveTexture pixelFormat must match color attachment pixelFormat");
                }
                return nil;
            }
            if (rtex->_desc.width < tex->_desc.width || rtex->_desc.height < tex->_desc.height) {
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"resolveTexture dimensions must cover color attachment dimensions");
                }
                return nil;
            }
            resolveColors[i].token_id = rtex->_res.token_id;
            resolveColors[i].token_generation = rtex->_res.token_generation;
            resolveColors[i].token_kind = rtex->_res.token_kind;
            resolveColors[i].token_flags = rtex->_res.token_flags;
            resolveColors[i].load_action = NM_LOAD_ACTION_DONT_CARE;
            resolveColors[i].store_action = NM_STORE_ACTION_STORE;
            resolveMask |= (1u << (uint32_t)i);
            [passTextures addObject:rtex];
        }
        if (!explicitWidth) {
            const uint32_t w = (uint32_t)tex->_desc.width;
            derivedWidth = (derivedWidth == 0u || w < derivedWidth) ? w : derivedWidth;
        }
        if (!explicitHeight) {
            const uint32_t h = (uint32_t)tex->_desc.height;
            derivedHeight = (derivedHeight == 0u || h < derivedHeight) ? h : derivedHeight;
        }

        NmV2RenderAttachmentDesc &dst = rp.colors[i];
        dst.token_id = tex->_res.token_id;
        dst.token_generation = tex->_res.token_generation;
        dst.token_kind = tex->_res.token_kind;
        dst.token_flags = tex->_res.token_flags;
        dst.load_action = nm_v2_map_load_action(att.loadAction);
        dst.store_action = cStore;
        const MTLClearColor cc = att.clearColor;
        const uint16_t cFmt = tex->_nmPixelFormat;
        dst.clear_value[0] = nm_v2_pack_clear_channel(cFmt, cc.red);
        dst.clear_value[1] = nm_v2_pack_clear_channel(cFmt, cc.green);
        dst.clear_value[2] = nm_v2_pack_clear_channel(cFmt, cc.blue);
        dst.clear_value[3] = nm_v2_pack_clear_channel(cFmt, cc.alpha);
        rp.color_count = (uint32_t)(i + 1u);
        activeColorCount += 1u;
        colorTextures[i] = tex;
        [passTextures addObject:tex];
    }

    MTLRenderPassDepthAttachmentDescriptor *depthAtt = desc.depthAttachment;
    if (depthAtt && depthAtt.texture) {
        if (![depthAtt.texture isKindOfClass:[NMV2Texture class]]) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"depth attachment is not a NativeAdrenoMetalV2 texture");
            }
            return nil;
        }
        NMV2Texture *dtex = (NMV2Texture *)depthAtt.texture;
        depthRawTex = depthAtt.texture;
        depthRawLevel = depthAtt.level;
        depthRawSlice = depthAtt.slice;
        if (depthAtt.level > 0 || depthAtt.slice > 0) {
            id<MTLTexture> subD = [dtex newTextureViewWithPixelFormat:dtex.pixelFormat
                                                          textureType:MTLTextureType2D
                                                               levels:NSMakeRange(depthAtt.level, 1)
                                                               slices:NSMakeRange(depthAtt.slice, 1)];
            if (![subD isKindOfClass:[NMV2Texture class]]) {
                @synchronized(self) {
                    _error = nm_make_error(
                        NM_V2_ERR_UNSUPPORTED,
                        @"depth attachment mip level/slice sub-view targeting failed or is unsupported for tiled/UBWC depth");
                }
                return nil;
            }
            dtex = (NMV2Texture *)subD;
        }
        if (dtex->_res.token_id == 0) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"depth attachment texture lacks backing BO");
            }
            return nil;
        }
        if (dtex->_nmPixelFormat == NM_FMT_STENCIL8) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"MTLPixelFormatStencil8 cannot be used as depthAttachment");
            }
            return nil;
        }
        const uint32_t dSamples = dtex->_desc.sampleCount ? (uint32_t)dtex->_desc.sampleCount : 1u;
        if (dSamples != 1u && dSamples != 2u && dSamples != 4u) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"depth attachment MSAA sampleCount only supports 1, 2, or 4 on Adreno 740");
            }
            return nil;
        }
        if (passSampleCount != 0u && dSamples != passSampleCount) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                       @"depth attachment sampleCount must match color attachment sampleCount");
            }
            return nil;
        }
        passSampleCount = dSamples;
        if (depthAtt.resolveTexture != nil) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"MSAA depth resolveTexture is not yet supported");
            }
            return nil;
        }
        uint32_t dStore = 0;
        if (depthAtt.storeAction == MTLStoreActionUnknown) {
            dStore = (dtex->_desc && dtex->_desc.storageMode == MTLStorageModeMemoryless)
                ? NM_STORE_ACTION_DONT_CARE
                : NM_STORE_ACTION_STORE;
        } else if (!nm_v2_map_store_action(depthAtt.storeAction, &dStore) ||
                   dStore == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                   dStore == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"unsupported depth attachment MTLStoreAction (e.g. MultisampleResolve)");
            }
            return nil;
        }
        if (!explicitWidth) {
            const uint32_t w = (uint32_t)dtex->_desc.width;
            derivedWidth = (derivedWidth == 0u || w < derivedWidth) ? w : derivedWidth;
        }
        if (!explicitHeight) {
            const uint32_t h = (uint32_t)dtex->_desc.height;
            derivedHeight = (derivedHeight == 0u || h < derivedHeight) ? h : derivedHeight;
        }
        rp.has_depth_stencil = 1;
        rp.depth_stencil.token_id = dtex->_res.token_id;
        rp.depth_stencil.token_generation = dtex->_res.token_generation;
        rp.depth_stencil.token_kind = dtex->_res.token_kind;
        rp.depth_stencil.token_flags = dtex->_res.token_flags;
        rp.depth_stencil.load_action = nm_v2_map_load_action(depthAtt.loadAction);
        rp.depth_stencil.store_action = dStore;
        rp.depth_stencil.clear_value[0] = nm_v2_f32_bits(depthAtt.clearDepth);
        depth0Tex = dtex;
        [passTextures addObject:dtex];
    }

    // Stage B Run #8: Support BOTH standalone MTLPixelFormatStencil8 (253) (RenderBox / WidgetKit /
    // NotificationCenter / ControlCenter) AND persistent TILE6_3 Depth32Float_Stencil8 (260) in both
    // GMEM (transient & DDR LOAD/STORE) and SYSMEM. Reject mismatched separate depth+stencil textures
    // or non-TILE6_3 stencil DDR I/O honestly per Contract 7.
    MTLRenderPassStencilAttachmentDescriptor *stencilAtt = desc.stencilAttachment;
    if (stencilAtt && stencilAtt.texture) {
        if (![stencilAtt.texture isKindOfClass:[NMV2Texture class]]) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"stencil attachment is not a NativeAdrenoMetalV2 texture");
            }
            return nil;
        }
        NMV2Texture *stex = (NMV2Texture *)stencilAtt.texture;
        if (stencilAtt.level > 0 || stencilAtt.slice > 0) {
            id<MTLTexture> subS = [stex newTextureViewWithPixelFormat:stex.pixelFormat
                                                          textureType:MTLTextureType2D
                                                               levels:NSMakeRange(stencilAtt.level, 1)
                                                               slices:NSMakeRange(stencilAtt.slice, 1)];
            if (![subS isKindOfClass:[NMV2Texture class]]) {
                @synchronized(self) {
                    _error = nm_make_error(
                        NM_V2_ERR_UNSUPPORTED,
                        @"stencil attachment mip level/slice sub-view targeting failed or is unsupported");
                }
                return nil;
            }
            stex = (NMV2Texture *)subS;
        }
        if (stex->_res.token_id == 0) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"stencil attachment texture lacks backing BO");
            }
            return nil;
        }
        const uint32_t sSamples = stex->_desc.sampleCount ? (uint32_t)stex->_desc.sampleCount : 1u;
        if (sSamples != 1u && sSamples != 2u && sSamples != 4u) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"stencil attachment MSAA sampleCount only supports 1, 2, or 4 on Adreno 740");
            }
            return nil;
        }
        if (passSampleCount != 0u && sSamples != passSampleCount) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                       @"stencil attachment sampleCount must match render pass sampleCount");
            }
            return nil;
        }
        passSampleCount = sSamples;
        if (stencilAtt.resolveTexture != nil) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"MSAA stencil resolveTexture is not yet supported");
            }
            return nil;
        }
        uint32_t sStore = 0;
        if (stencilAtt.storeAction == MTLStoreActionUnknown) {
            sStore = (stex->_desc && stex->_desc.storageMode == MTLStorageModeMemoryless)
                ? NM_STORE_ACTION_DONT_CARE
                : NM_STORE_ACTION_STORE;
        } else if (!nm_v2_map_store_action(stencilAtt.storeAction, &sStore) ||
                   sStore == NM_STORE_ACTION_MULTISAMPLE_RESOLVE ||
                   sStore == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"unsupported stencil attachment MTLStoreAction");
            }
            return nil;
        }
        const uint32_t sLoad = nm_v2_map_load_action(stencilAtt.loadAction);
        if (depth0Tex != nil) {
            // Pass D1/D2 P1: Compare raw texture/level/slice identity so non-zero mip/slice subviews match!
            const BOOL sameCombinedDS =
                (stencilAtt.texture == depthRawTex) &&
                (stencilAtt.level == depthRawLevel) &&
                (stencilAtt.slice == depthRawSlice) &&
                (depth0Tex->_nmPixelFormat == NM_FMT_DEPTH32_FLOAT_STENCIL8);
            if (!sameCombinedDS) {
                @synchronized(self) {
                    _error = nm_make_error(
                        NM_V2_ERR_UNSUPPORTED,
                        @"separate distinct depth and stencil attachment textures are unsupported (requires combined Depth32Float_Stencil8)");
                }
                return nil;
            }
            const BOOL dsNeedsIo =
                (rp.render_mode == NM_RENDER_MODE_SYSMEM ||
                 sLoad == NM_LOAD_ACTION_LOAD || sStore == NM_STORE_ACTION_STORE ||
                 rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD ||
                 rp.depth_stencil.store_action == NM_STORE_ACTION_STORE);
            if (dsNeedsIo && depth0Tex->_layout != NM_LAYOUT_TILED_6_3) {
                nm_v2_diag_logf("renderCommandEncoder -> nil (non-TILE6_3 D32S8 layout=%u mode=%u dLoad=%u dStore=%u sLoad=%u sStore=%u)",
                                (unsigned)depth0Tex->_layout, rp.render_mode, rp.depth_stencil.load_action,
                                rp.depth_stencil.store_action, sLoad, sStore);
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                           @"Depth32Float_Stencil8 DDR LOAD/STORE or SYSMEM requires TILE6_3 layout");
                }
                return nil;
            }
        } else {
            // Stencil-only pass (depthAttachment == nil): accepts STENCIL8 (253) or DEPTH32_FLOAT_STENCIL8 (260).
            if (stex->_nmPixelFormat != NM_FMT_STENCIL8 &&
                stex->_nmPixelFormat != NM_FMT_DEPTH32_FLOAT_STENCIL8) {
                @synchronized(self) {
                    _error = nm_make_error(
                        NM_V2_ERR_UNSUPPORTED,
                        @"stencil-only attachment requires MTLPixelFormatStencil8 or MTLPixelFormatDepth32Float_Stencil8");
                }
                return nil;
            }
            const BOOL sNeedsIo =
                (rp.render_mode == NM_RENDER_MODE_SYSMEM ||
                 sLoad == NM_LOAD_ACTION_LOAD || sStore == NM_STORE_ACTION_STORE);
            if (sNeedsIo && stex->_layout != NM_LAYOUT_TILED_6_3) {
                nm_v2_diag_logf("renderCommandEncoder -> nil (non-TILE6_3 stencil-only fmt=%u layout=%u mode=%u sLoad=%u sStore=%u)",
                                (unsigned)stex->_nmPixelFormat, (unsigned)stex->_layout,
                                rp.render_mode, sLoad, sStore);
                @synchronized(self) {
                    _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                           @"stencil attachment DDR LOAD/STORE or SYSMEM requires TILE6_3 layout");
                }
                return nil;
            }
            if (!explicitWidth) {
                const uint32_t w = (uint32_t)stex->_desc.width;
                derivedWidth = (derivedWidth == 0u || w < derivedWidth) ? w : derivedWidth;
            }
            if (!explicitHeight) {
                const uint32_t h = (uint32_t)stex->_desc.height;
                derivedHeight = (derivedHeight == 0u || h < derivedHeight) ? h : derivedHeight;
            }
            rp.has_depth_stencil = 1;
            rp.depth_stencil.token_id = stex->_res.token_id;
            rp.depth_stencil.token_generation = stex->_res.token_generation;
            rp.depth_stencil.token_kind = stex->_res.token_kind;
            rp.depth_stencil.token_flags = stex->_res.token_flags;
            rp.depth_stencil.load_action = NM_LOAD_ACTION_DONT_CARE;
            rp.depth_stencil.store_action = NM_STORE_ACTION_DONT_CARE;
            rp.depth_stencil.clear_value[0] = nm_v2_f32_bits(1.0);
            [passTextures addObject:stex];
        }
        rp.stencil_clear_value = (uint32_t)(stencilAtt.clearStencil & 0xFFu);
        rp.stencil_flags = NM_V2_STENCIL_FLAG_HAS_ACTIONS |
                           ((sLoad & NM_V2_STENCIL_LOAD_MASK) << NM_V2_STENCIL_LOAD_SHIFT) |
                           ((sStore & NM_V2_STENCIL_STORE_MASK) << NM_V2_STENCIL_STORE_SHIFT);
    } else if (depth0Tex && depth0Tex->_nmPixelFormat == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        const BOOL dNeedsIo =
            (rp.render_mode == NM_RENDER_MODE_SYSMEM ||
             rp.depth_stencil.load_action == NM_LOAD_ACTION_LOAD ||
             rp.depth_stencil.store_action == NM_STORE_ACTION_STORE);
        if (dNeedsIo && depth0Tex->_layout != NM_LAYOUT_TILED_6_3) {
            @synchronized(self) {
                _error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       @"Depth32Float_Stencil8 DDR LOAD/STORE or SYSMEM requires TILE6_3 layout");
            }
            return nil;
        }
        rp.stencil_flags = NM_V2_STENCIL_FLAG_HAS_ACTIONS |
                           ((NM_LOAD_ACTION_DONT_CARE & NM_V2_STENCIL_LOAD_MASK) << NM_V2_STENCIL_LOAD_SHIFT) |
                           ((NM_STORE_ACTION_DONT_CARE & NM_V2_STENCIL_STORE_MASK) << NM_V2_STENCIL_STORE_SHIFT);
    }

    if ((activeColorCount == 0 && rp.has_depth_stencil == 0) || derivedWidth == 0 || derivedHeight == 0) {
        @synchronized(self) {
            _error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                   @"render pass requires at least one color or depth attachment with non-zero size");
        }
        return nil;
    }
    rp.render_width = derivedWidth;
    rp.render_height = derivedHeight;
    rp.sample_count = passSampleCount ? passSampleCount : 1u;

    const uint32_t renderArrayLen = (uint32_t)desc.renderTargetArrayLength;
    const int32_t rc = nm_v2_batch_begin_render_pass_mrt_ex(
        _batch, &rp, resolveMask ? resolveColors : nullptr, resolveMask, renderArrayLen);
    if (rc != NM_V2_OK) {
        nm_v2_diag_logf("begin_render_pass_mrt_ex failed rc=%d %ux%u colors=%u ds=%u mode=%u arr=%u",
                        rc, rp.render_width, rp.render_height, rp.color_count,
                        rp.has_depth_stencil, rp.render_mode, renderArrayLen);
        @synchronized(self) {
            _error = nm_make_error(rc, @"nm_v2_batch_begin_render_pass_mrt_ex failed");
        }
        return nil;
    }

    [_retainedObjects addObjectsFromArray:passTextures];
    _hasGpuCommands = YES;

    NMV2RenderCommandEncoder *enc = [[NMV2RenderCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    for (int i = 0; i < 8; ++i) {
        enc->_colorAttachments[i] = colorTextures[i];
    }
    enc->_renderWidth = derivedWidth;
    enc->_renderHeight = derivedHeight;
    enc->_viewports[0] = MTLViewport{0.0, 0.0, (double)derivedWidth, (double)derivedHeight, 0.0, 1.0};
    enc->_scissors[0] = MTLScissorRect{0, 0, derivedWidth, derivedHeight};
    enc->_viewportCount = 1u;
    enc->_scissorCount = 1u;
    enc->_cullMode = NM_CULL_NONE;
    // Pass D1/D2 P1: Metal default front-facing winding is MTLWindingClockwise (1), NOT CCW (0)!
    enc->_frontFacingCw = 1u;
    enc->_fillMode = 0u;
    enc->_stencilFrontRef = 0;
    enc->_stencilBackRef = 0;
    enc->_depthBias = 0.0f;
    enc->_depthSlopeScale = 0.0f;
    enc->_depthBiasClamp = 0.0f;
    enc->_depthClipClamp = 0u;
    enc->_depthBiasDirty = NO;
    enc->_pipelineStateDirty = NO;
    enc->_depthStencilDirty = NO;
    enc->_vertexBuffersDirty = NO;
    enc->_bindlessDirty = YES;
    enc->_hasDrawnInPass = NO;
    enc->_ended = NO;

    // Emit Metal spec default viewport & scissor matching attachment dimensions.
    [enc _flushViewportsAndScissors];
    return enc;
}
- (void)dealloc {
    if (_batch) {
        nm_v2_batch_destroy(_batch);
        _batch = nullptr;
    }
}
@end

@implementation NMV2BlitCommandEncoder
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalBlitCommandEncoder"; }
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (void)synchronizeResource:(id<MTLResource>)resource {
    (void)resource;
    // Pass D1/D2 P1: Emit barrier even when _hasGpuCommands == NO to sync prior CBs on the queue.
    if (_cmdBuf && _cmdBuf->_batch) {
        const int32_t rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1u, 1u);
        if (rc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(rc, @"synchronizeResource barrier failed");
            }
            return;
        }
        _cmdBuf->_hasGpuCommands = YES;
    }
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)slice; (void)level;
    [self synchronizeResource:texture];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture { (void)texture; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)texture; (void)slice; (void)level;
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    [self synchronizeResource:texture];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [self synchronizeTexture:texture slice:slice level:level];
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern readAccessor:(NSInteger)accessor {
    (void)texture; (void)pattern; (void)accessor;
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern readAccessor:(NSInteger)accessor slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)texture; (void)pattern; (void)accessor; (void)slice; (void)level;
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture { (void)texture; }
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)texture; (void)slice; (void)level;
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern4 {
    if (![buffer isKindOfClass:[NMV2Buffer class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (range.length == 0 || range.location > b->_length ||
        range.length > b->_length - range.location) {
        return;
    }
    if (((range.location & 3u) != 0) || ((range.length & 3u) != 0)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"fillBuffer:pattern4: requires 4-byte aligned range");
        }
        return;
    }
    [_cmdBuf->_retainedObjects addObject:b];
    const int32_t frc = nm_v2_batch_blit_fill_buffer(
        _cmdBuf->_batch, b->_res.token_id, b->_res.token_generation,
        b->_res.token_kind, b->_res.token_flags,
        (uint64_t)range.location, (uint64_t)range.length, pattern4);
    if (frc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(frc, @"nm_v2_batch_blit_fill_buffer failed");
        }
        return;
    }
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
                options:(MTLBlitOption)options {
    if (options != MTLBlitOptionNone) {
        if (_cmdBuf) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                @"copyFromTexture:toTexture: non-default MTLBlitOption is unsupported");
            }
        }
        return;
    }
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin sourceSize:sourceSize toTexture:destinationTexture
         destinationSlice:destinationSlice destinationLevel:destinationLevel
        destinationOrigin:destinationOrigin];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    if (!sourceTexture || !destinationTexture || sliceCount == 0 || levelCount == 0) return;
    for (NSUInteger s = 0; s < sliceCount; ++s) {
        for (NSUInteger l = 0; l < levelCount; ++l) {
            const NSUInteger srcLvl = sourceLevel + l;
            const NSUInteger dstLvl = destinationLevel + l;
            const NSUInteger lw = (sourceTexture.width >> srcLvl) ? (sourceTexture.width >> srcLvl) : 1;
            const NSUInteger lh = (sourceTexture.height >> srcLvl) ? (sourceTexture.height >> srcLvl) : 1;
            const NSUInteger ld = (sourceTexture.textureType == MTLTextureType3D)
                ? ((sourceTexture.depth >> srcLvl) ? (sourceTexture.depth >> srcLvl) : 1)
                : 1;
            [self copyFromTexture:sourceTexture
                      sourceSlice:(sourceSlice + s)
                      sourceLevel:srcLvl
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(lw, lh, ld)
                        toTexture:destinationTexture
                 destinationSlice:(destinationSlice + s)
                 destinationLevel:dstLvl
                destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    if (!sourceTexture || !destinationTexture) return;
    const NSUInteger sLevels = sourceTexture.mipmapLevelCount ? sourceTexture.mipmapLevelCount : 1;
    const NSUInteger dLevels = destinationTexture.mipmapLevelCount ? destinationTexture.mipmapLevelCount : 1;
    const NSUInteger levels = (sLevels < dLevels) ? sLevels : dLevels;
    // D2-P0.5: Cube / CubeArray textures have 6 * arrayLength slices, not arrayLength!
    const NSUInteger sFaces =
        (sourceTexture.textureType == MTLTextureTypeCube || sourceTexture.textureType == MTLTextureTypeCubeArray) ? 6 : 1;
    const NSUInteger dFaces =
        (destinationTexture.textureType == MTLTextureTypeCube || destinationTexture.textureType == MTLTextureTypeCubeArray) ? 6 : 1;
    const NSUInteger sSlices = (sourceTexture.arrayLength ? sourceTexture.arrayLength : 1) * sFaces;
    const NSUInteger dSlices = (destinationTexture.arrayLength ? destinationTexture.arrayLength : 1) * dFaces;
    const NSUInteger slices = (sSlices < dSlices) ? sSlices : dSlices;
    [self copyFromTexture:sourceTexture sourceSlice:0 sourceLevel:0
                toTexture:destinationTexture destinationSlice:0 destinationLevel:0
               sliceCount:slices levelCount:levels];
}
- (void)endEncoding {}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (![buffer isKindOfClass:[NMV2Buffer class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (range.length == 0 || range.location > b->_length ||
        range.length > b->_length - range.location) {
        return;
    }
    [_cmdBuf->_retainedObjects addObject:b];

    // Exact 4-byte aligned range: pure GPU CP_MEM_WRITE with ZERO over-rounding (#179.4).
    if (((range.location & 3u) == 0) && ((range.length & 3u) == 0)) {
        const uint32_t dw = (uint32_t)value * 0x01010101u;
        const int32_t frc = nm_v2_batch_blit_fill_buffer(
            _cmdBuf->_batch, b->_res.token_id, b->_res.token_generation,
            b->_res.token_kind, b->_res.token_flags,
            (uint64_t)range.location, (uint64_t)range.length, dw);
        if (frc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(frc, @"nm_v2_batch_blit_fill_buffer failed");
            }
            return;
        }
        _cmdBuf->_hasGpuCommands = YES;
        return;
    }

    // D2-P0.4: Unaligned byte fill is DEFERRED into an ordered commit segment so an uncommitted
    // command buffer NEVER mutates the destination buffer or flushes GPU work on the encode thread!
    if (!b->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"unaligned fillBuffer on non-CPU-mapped buffer");
        }
        return;
    }
    [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_buffer_root_token(b)
                                   iosurfaceId:(b->_iosurface ? IOSurfaceGetID(b->_iosurface) : 0u)
                                         block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
        if (!st || !st->_dev || !b->_res.cpu_ptr) {
            if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred fillBuffer device unavailable");
            return NO;
        }
        const int32_t prepRc = nm_v2_resource_prepare_cpu_read(
            st->_dev, b->_res.token_id, b->_res.token_generation,
            b->_res.token_kind, b->_res.token_flags);
        if (prepRc != NM_V2_OK) {
            if (outErr) *outErr = nm_make_error(prepRc, @"prepare_cpu_read failed on deferred fillBuffer");
            return NO;
        }
        memset((uint8_t *)b->_res.cpu_ptr + range.location, value, range.length);
        nm_v2_resource_mark_cpu_written(st->_dev, b->_res.token_id, b->_res.token_generation,
                                        b->_res.token_kind, b->_res.token_flags);
        return YES;
    }];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    if (![sourceBuffer isKindOfClass:[NMV2Buffer class]] ||
        ![destinationBuffer isKindOfClass:[NMV2Buffer class]] ||
        !_cmdBuf || !_cmdBuf->_batch || size == 0) {
        return;
    }
    NMV2Buffer *s = (NMV2Buffer *)sourceBuffer;
    NMV2Buffer *d = (NMV2Buffer *)destinationBuffer;
    if (sourceOffset > s->_length || size > s->_length - sourceOffset ||
        destinationOffset > d->_length || size > d->_length - destinationOffset) {
        return;
    }
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];
    const int32_t crc = nm_v2_batch_blit_copy_buffer(
        _cmdBuf->_batch, s->_res.token_id, s->_res.token_generation,
        s->_res.token_kind, s->_res.token_flags, (uint64_t)sourceOffset,
        d->_res.token_id, d->_res.token_generation, d->_res.token_kind,
        d->_res.token_flags, (uint64_t)destinationOffset, (uint64_t)size);
    if (crc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(crc, @"nm_v2_batch_blit_copy_buffer failed");
        }
        return;
    }
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    if (![sourceTexture isKindOfClass:[NMV2Texture class]] ||
        ![destinationTexture isKindOfClass:[NMV2Texture class]] ||
        !_cmdBuf || !_cmdBuf->_batch || sourceSize.width == 0 || sourceSize.height == 0 ||
        sourceSize.depth == 0) {
        return;
    }
    NMV2Texture *s = (NMV2Texture *)sourceTexture;
    NMV2Texture *d = (NMV2Texture *)destinationTexture;
    const BOOL isFullLevel0Slice0 =
        (sourceSlice == 0 && sourceLevel == 0 && destinationSlice == 0 && destinationLevel == 0 &&
         sourceOrigin.x == 0 && sourceOrigin.y == 0 && sourceOrigin.z == 0 &&
         destinationOrigin.x == 0 && destinationOrigin.y == 0 && destinationOrigin.z == 0 &&
         sourceSize.depth == 1 &&
         sourceSize.width == s->_desc.width && sourceSize.height == s->_desc.height &&
         sourceSize.width == d->_desc.width && sourceSize.height == d->_desc.height);

    if (isFullLevel0Slice0 && !d->_gpuReadOnly) {
        [_cmdBuf->_retainedObjects addObject:s];
        [_cmdBuf->_retainedObjects addObject:d];
        const int32_t crc = nm_v2_batch_blit_copy_texture(
            _cmdBuf->_batch, s->_res.token_id, s->_res.token_generation,
            s->_res.token_kind, s->_res.token_flags,
            d->_res.token_id, d->_res.token_generation,
            d->_res.token_kind, d->_res.token_flags,
            (uint32_t)sourceSize.width, (uint32_t)sourceSize.height);
        if (crc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(crc, @"nm_v2_batch_blit_copy_texture failed");
            }
            return;
        }
        _cmdBuf->_hasGpuCommands = YES;
        return;
    }

    // Phase 5 `import ro` safety: GPU-detile tiled/UBWC source -> staging BO, then deferred CPU
    // memcpy into a GPU-read-only Linear IOSurface destination (zero SMMU write fault!).
    if (d->_gpuReadOnly && d->_layout == NM_LAYOUT_LINEAR && d->_res.cpu_ptr &&
        (s->_layout == NM_LAYOUT_UBWC_4 || s->_layout == NM_LAYOUT_TILED_6_3) &&
        !(s->_desc && s->_desc.sampleCount > 1) && !(d->_desc && d->_desc.sampleCount > 1)) {
        if (sourceLevel != 0 || sourceOrigin.z != 0 || sourceSize.depth != 1 || destinationOrigin.z != 0 ||
            (sourceSlice > 0 && s->_layerSizeBytes == 0u)) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                @"tiled/UBWC -> read-only IOSurface copy requires level=0 depth=1");
            }
            return;
        }
        const uint64_t srcSliceOff = (uint64_t)sourceSlice * (uint64_t)s->_layerSizeBytes;
        if (srcSliceOff >= s->_res.size_bytes) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture tiled source slice out of bounds");
            }
            return;
        }
        uint64_t dstBase = 0;
        NSUInteger dstPitch = 0, dw = 0, dh = 0;
        if (![d _resolveMipLevel:destinationLevel slice:destinationSlice outOffset:&dstBase outPitch:&dstPitch
                        outWidth:&dw outHeight:&dh]) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture dst mip/slice out of range");
            }
            return;
        }
        const NSUInteger sw = s->_desc.width, sh = s->_desc.height;
        if (sourceOrigin.x > sw || sourceSize.width > sw - sourceOrigin.x ||
            sourceOrigin.y > sh || sourceSize.height > sh - sourceOrigin.y ||
            destinationOrigin.x > dw || sourceSize.width > dw - destinationOrigin.x ||
            destinationOrigin.y > dh || sourceSize.height > dh - destinationOrigin.y) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture region out of bounds");
            }
            return;
        }
        const uint16_t sFmt = s->_nmPixelFormat ? s->_nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)s->_desc.pixelFormat);
        const uint16_t dFmt = d->_nmPixelFormat ? d->_nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)d->_desc.pixelFormat);
        const uint32_t bpp = nm_v2_bytes_per_pixel(sFmt);
        if (bpp == 0 || bpp != nm_v2_bytes_per_pixel(dFmt)) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"copyFromTexture mismatched or unsupported pixelFormat");
            }
            return;
        }
        const uint64_t rowBytes = (uint64_t)sourceSize.width * (uint64_t)bpp;
        const uint64_t lastDstRowOff =
            dstBase +
            (uint64_t)(destinationOrigin.y + sourceSize.height - 1u) * (uint64_t)dstPitch +
            (uint64_t)destinationOrigin.x * (uint64_t)bpp;
        if (lastDstRowOff > d->_res.size_bytes || rowBytes > d->_res.size_bytes - lastDstRowOff) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture destination range exceeds backing view");
            }
            return;
        }
        const uint64_t stagePitch = (rowBytes + 63ULL) & ~63ULL;
        const uint64_t stageBytes = ((stagePitch * (uint64_t)sourceSize.height) + 4095ULL) & ~4095ULL;
        NMV2TransientBO *stage = nm_v2_alloc_transient_bo_ex(_cmdBuf->_device, NM_RES_BUFFER,
                                                             nullptr, 0, (size_t)stageBytes, NO);
        if (!stage || !stage->_res.cpu_ptr) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate staging BO for tiled->RO texture copy");
            }
            return;
        }
        [_cmdBuf->_retainedObjects addObject:s];
        [_cmdBuf->_retainedObjects addObject:d];
        [_cmdBuf->_retainedObjects addObject:stage];
        const int32_t rc = nm_v2_batch_blit_copy_texture_to_buffer(
            _cmdBuf->_batch,
            s->_res.token_id, s->_res.token_generation, s->_res.token_kind, s->_res.token_flags,
            srcSliceOff, (uint32_t)sw, (uint32_t)sh, (uint32_t)s->_bytesPerRow,
            (uint32_t)sourceOrigin.x, (uint32_t)sourceOrigin.y,
            (uint32_t)sourceSize.width, (uint32_t)sourceSize.height,
            stage->_res.token_id, stage->_res.token_generation, stage->_res.token_kind, stage->_res.token_flags,
            0ULL, (uint32_t)stagePitch);
        if (rc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(rc, @"staged tiled->RO copyFromTexture detile failed");
            }
            return;
        }
        _cmdBuf->_hasGpuCommands = YES;
        [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_texture_root_token(d)
                                       iosurfaceId:(d->_iosurface ? IOSurfaceGetID(d->_iosurface) : 0u)
                                             block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
            if (!st || !st->_dev || !stage->_res.cpu_ptr || !d->_res.cpu_ptr) {
                if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred staged tiled->RO copy unavailable");
                return NO;
            }
            const int32_t prepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, stage->_res.token_id, stage->_res.token_generation,
                stage->_res.token_kind, stage->_res.token_flags);
            if (prepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(prepRc, @"prepare_cpu_read failed on staged tiled->RO blit");
                return NO;
            }
            const int32_t dstPrepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, d->_res.token_id, d->_res.token_generation,
                d->_res.token_kind, d->_res.token_flags);
            if (dstPrepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(dstPrepRc, @"prepare_cpu_read failed on staged tiled->RO blit dst");
                return NO;
            }
            if (d->_iosurface && IOSurfaceLock(d->_iosurface, 0, nullptr) != kIOReturnSuccess) {
                if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"IOSurfaceLock failed on RO blit destination");
                return NO;
            }
            const uint8_t *sp = (const uint8_t *)stage->_res.cpu_ptr;
            uint8_t *dp = (uint8_t *)d->_res.cpu_ptr + dstBase;
            for (NSUInteger y = 0; y < sourceSize.height; ++y) {
                const uint64_t dOff = (uint64_t)(destinationOrigin.y + y) * (uint64_t)dstPitch +
                                      (uint64_t)destinationOrigin.x * (uint64_t)bpp;
                memcpy(dp + dOff, sp + y * stagePitch, (size_t)rowBytes);
            }
            if (d->_iosurface) IOSurfaceUnlock(d->_iosurface, 0, nullptr);
            nm_v2_resource_mark_cpu_written(st->_dev, d->_res.token_id, d->_res.token_generation,
                                            d->_res.token_kind, d->_res.token_flags);
            return YES;
        }];
        return;
    }

    // D2-P0.5: Non-zero origin / mip / slice / 3D depth / sub-rect copy.
    if (s->_layout != NM_LAYOUT_LINEAR || d->_layout != NM_LAYOUT_LINEAR ||
        (s->_desc && s->_desc.sampleCount > 1) || (d->_desc && d->_desc.sampleCount > 1)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"sub-rect/mip/slice copyFromTexture on tiled/UBWC/MSAA texture is unsupported");
        }
        return;
    }
    uint64_t srcBase = 0, dstBase = 0;
    NSUInteger srcPitch = 0, sw = 0, sh = 0, dstPitch = 0, dw = 0, dh = 0;
    if (![s _resolveMipLevel:sourceLevel slice:sourceSlice outOffset:&srcBase outPitch:&srcPitch
                    outWidth:&sw outHeight:&sh] ||
        ![d _resolveMipLevel:destinationLevel slice:destinationSlice outOffset:&dstBase outPitch:&dstPitch
                    outWidth:&dw outHeight:&dh]) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture mip level or slice out of range");
        }
        return;
    }
    const NSUInteger sd = (s->_desc && s->_desc.textureType == MTLTextureType3D)
        ? ((s->_desc.depth >> sourceLevel) ? (s->_desc.depth >> sourceLevel) : 1) : 1;
    const NSUInteger dd = (d->_desc && d->_desc.textureType == MTLTextureType3D)
        ? ((d->_desc.depth >> destinationLevel) ? (d->_desc.depth >> destinationLevel) : 1) : 1;
    if (sourceOrigin.x > sw || sourceSize.width > sw - sourceOrigin.x ||
        sourceOrigin.y > sh || sourceSize.height > sh - sourceOrigin.y ||
        sourceOrigin.z > sd || sourceSize.depth > sd - sourceOrigin.z ||
        destinationOrigin.x > dw || sourceSize.width > dw - destinationOrigin.x ||
        destinationOrigin.y > dh || sourceSize.height > dh - destinationOrigin.y ||
        destinationOrigin.z > dd || sourceSize.depth > dd - destinationOrigin.z) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture source or destination region out of bounds");
        }
        return;
    }
    const uint16_t sFmt = s->_nmPixelFormat ? s->_nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)s->_desc.pixelFormat);
    const uint16_t dFmt = d->_nmPixelFormat ? d->_nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)d->_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(sFmt);
    if (bpp == 0 || bpp != nm_v2_bytes_per_pixel(dFmt)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"copyFromTexture mismatched or unsupported pixelFormat");
        }
        return;
    }
    if (!s->_res.cpu_ptr || !d->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"sub-rect linear copyFromTexture requires CPU-mapped textures");
        }
        return;
    }
    const uint64_t rowBytes = (uint64_t)sourceSize.width * (uint64_t)bpp;
    const uint64_t srcSliceStride = s->_layerSizeBytes
        ? (uint64_t)s->_layerSizeBytes : ((uint64_t)srcPitch * (uint64_t)sh);
    const uint64_t dstSliceStride = d->_layerSizeBytes
        ? (uint64_t)d->_layerSizeBytes : ((uint64_t)dstPitch * (uint64_t)dh);
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];
    [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_texture_root_token(d)
                                   iosurfaceId:(d->_iosurface ? IOSurfaceGetID(d->_iosurface) : 0u)
                                         block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
        if (!st || !st->_dev || !s->_res.cpu_ptr || !d->_res.cpu_ptr) {
            if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred copyFromTexture unavailable");
            return NO;
        }
        const int32_t sPrepRc = nm_v2_resource_prepare_cpu_read(
            st->_dev, s->_res.token_id, s->_res.token_generation,
            s->_res.token_kind, s->_res.token_flags);
        if (sPrepRc != NM_V2_OK) {
            if (outErr) *outErr = nm_make_error(sPrepRc, @"prepare_cpu_read failed on copyFromTexture source");
            return NO;
        }
        if (s != d) {
            const int32_t dPrepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, d->_res.token_id, d->_res.token_generation,
                d->_res.token_kind, d->_res.token_flags);
            if (dPrepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(dPrepRc, @"prepare_cpu_read failed on copyFromTexture destination");
                return NO;
            }
        }
        const uint32_t sSurfId = s->_iosurface ? IOSurfaceGetID(s->_iosurface) : 0u;
        const uint32_t dSurfId = d->_iosurface ? IOSurfaceGetID(d->_iosurface) : 0u;
        const BOOL sameSurf = (s->_iosurface != nullptr && d->_iosurface != nullptr) &&
                              (s->_iosurface == d->_iosurface || (sSurfId != 0u && sSurfId == dSurfId));
        IOSurfaceRef firstLockSurf = nullptr;
        IOSurfaceLockOptions firstLockOpts = 0;
        IOSurfaceRef secondLockSurf = nullptr;
        IOSurfaceLockOptions secondLockOpts = 0;
        if (sameSurf) {
            firstLockSurf = d->_iosurface;
            firstLockOpts = 0;
        } else if (s->_iosurface && d->_iosurface) {
            // Canonical cross-process IOSurfaceID order (tie-broken by pointer) avoids AB-BA deadlocks.
            if (sSurfId < dSurfId || (sSurfId == dSurfId && (uintptr_t)s->_iosurface < (uintptr_t)d->_iosurface)) {
                firstLockSurf = s->_iosurface;  firstLockOpts = kIOSurfaceLockReadOnly;
                secondLockSurf = d->_iosurface; secondLockOpts = 0;
            } else {
                firstLockSurf = d->_iosurface;  firstLockOpts = 0;
                secondLockSurf = s->_iosurface; secondLockOpts = kIOSurfaceLockReadOnly;
            }
        } else if (s->_iosurface) {
            firstLockSurf = s->_iosurface;
            firstLockOpts = kIOSurfaceLockReadOnly;
        } else if (d->_iosurface) {
            firstLockSurf = d->_iosurface;
            firstLockOpts = 0;
        }
        if (firstLockSurf && IOSurfaceLock(firstLockSurf, firstLockOpts, nullptr) != kIOReturnSuccess) {
            if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"IOSurfaceLock failed on copyFromTexture");
            return NO;
        }
        if (secondLockSurf && IOSurfaceLock(secondLockSurf, secondLockOpts, nullptr) != kIOReturnSuccess) {
            IOSurfaceUnlock(firstLockSurf, firstLockOpts, nullptr);
            if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"IOSurfaceLock failed on copyFromTexture");
            return NO;
        }
        const uint8_t *sp = (const uint8_t *)s->_res.cpu_ptr;
        uint8_t *dp = (uint8_t *)d->_res.cpu_ptr;
        for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
            const uint64_t szOff = srcBase + (uint64_t)(sourceOrigin.z + z) * srcSliceStride;
            const uint64_t dzOff = dstBase + (uint64_t)(destinationOrigin.z + z) * dstSliceStride;
            for (NSUInteger y = 0; y < sourceSize.height; ++y) {
                const uint64_t sOff = szOff + (uint64_t)(sourceOrigin.y + y) * (uint64_t)srcPitch +
                                      (uint64_t)sourceOrigin.x * (uint64_t)bpp;
                const uint64_t dOff = dzOff + (uint64_t)(destinationOrigin.y + y) * (uint64_t)dstPitch +
                                      (uint64_t)destinationOrigin.x * (uint64_t)bpp;
                if (sOff <= s->_res.size_bytes && rowBytes <= s->_res.size_bytes - sOff &&
                    dOff <= d->_res.size_bytes && rowBytes <= d->_res.size_bytes - dOff) {
                    memmove(dp + dOff, sp + sOff, (size_t)rowBytes);
                }
            }
        }
        if (secondLockSurf) IOSurfaceUnlock(secondLockSurf, secondLockOpts, nullptr);
        if (firstLockSurf) IOSurfaceUnlock(firstLockSurf, firstLockOpts, nullptr);
        nm_v2_resource_mark_cpu_written(st->_dev, d->_res.token_id, d->_res.token_generation,
                                        d->_res.token_kind, d->_res.token_flags);
        return YES;
    }];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options {
    if (options != MTLBlitOptionNone) {
        if (_cmdBuf) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                @"copyFromBuffer:toTexture: non-default MTLBlitOption is unsupported");
            }
        }
        return;
    }
    if (![sourceBuffer isKindOfClass:[NMV2Buffer class]] ||
        ![destinationTexture isKindOfClass:[NMV2Texture class]] ||
        !_cmdBuf || !_cmdBuf->_batch || sourceSize.width == 0 || sourceSize.height == 0 ||
        sourceSize.depth == 0) {
        return;
    }
    NMV2Buffer *s = (NMV2Buffer *)sourceBuffer;
    NMV2Texture *d = (NMV2Texture *)destinationTexture;
    if (s->_res.token_id == 0 || d->_res.token_id == 0) return;
    if ((d->_desc && d->_desc.sampleCount > 1) || nm_v2_is_depth_stencil_format(d->_nmPixelFormat)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"copyFromBuffer:toTexture: MSAA or depth/stencil textures are unsupported");
        }
        return;
    }
    const uint16_t fmt = d->_nmPixelFormat ? d->_nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)d->_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(fmt);
    if (bpp == 0) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"copyFromBuffer:toTexture: unsupported pixelFormat");
        }
        return;
    }
    uint64_t mipOff = 0;
    NSUInteger texPitch = 0, lw = 0, lh = 0;
    if (d->_layout == NM_LAYOUT_UBWC_4 || d->_layout == NM_LAYOUT_TILED_6_3) {
        if (destinationLevel != 0 || destinationSlice != 0 || destinationOrigin.z != 0 || sourceSize.depth != 1) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                @"copyFromBuffer:toTexture: non-zero mip/slice/3D on tiled/UBWC texture unsupported");
            }
            return;
        }
        mipOff = 0;
        texPitch = d->_bytesPerRow;
        lw = d->_desc.width;
        lh = d->_desc.height;
    } else if (![d _resolveMipLevel:destinationLevel slice:destinationSlice outOffset:&mipOff
                           outPitch:&texPitch outWidth:&lw outHeight:&lh]) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromBuffer:toTexture: mip level or slice out of range");
        }
        return;
    }
    const NSUInteger ld = (d->_desc && d->_desc.textureType == MTLTextureType3D)
        ? ((d->_desc.depth >> destinationLevel) ? (d->_desc.depth >> destinationLevel) : 1)
        : 1;
    if (destinationOrigin.x > lw || sourceSize.width > lw - destinationOrigin.x ||
        destinationOrigin.y > lh || sourceSize.height > lh - destinationOrigin.y ||
        destinationOrigin.z > ld || sourceSize.depth > ld - destinationOrigin.z) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromBuffer:toTexture: destination rect out of bounds");
        }
        return;
    }
    const uint64_t rowBytes = (uint64_t)sourceSize.width * (uint64_t)bpp;
    const uint64_t effBpr = sourceBytesPerRow ? (uint64_t)sourceBytesPerRow : rowBytes;
    if (effBpr < rowBytes || effBpr > UINT32_MAX || sourceOffset > s->_length) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromBuffer:toTexture: invalid sourceBytesPerRow or offset");
        }
        return;
    }
    const uint64_t sliceSpan = (sourceSize.height > 1)
        ? ((uint64_t)(sourceSize.height - 1u) * effBpr + rowBytes)
        : rowBytes;
    const uint64_t effBpi = sourceBytesPerImage
        ? (uint64_t)sourceBytesPerImage
        : (effBpr * (uint64_t)sourceSize.height);
    if (sourceSize.depth > 1 && effBpi < sliceSpan) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromBuffer:toTexture: invalid sourceBytesPerImage");
        }
        return;
    }
    const uint64_t totalSrcSpan = (sourceSize.depth > 1)
        ? ((uint64_t)(sourceSize.depth - 1u) * effBpi + sliceSpan)
        : sliceSpan;
    if (totalSrcSpan > (uint64_t)(s->_length - sourceOffset)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromBuffer:toTexture: source buffer range out of bounds");
        }
        return;
    }
    const uint64_t texSliceStride = d->_layerSizeBytes
        ? (uint64_t)d->_layerSizeBytes
        : ((uint64_t)texPitch * (uint64_t)lh);
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];

    // Check if ALL Z-slices satisfy GPU alignment.
    BOOL allGpuAligned = YES;
    for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
        const uint64_t zSrcOff = (uint64_t)sourceOffset + (uint64_t)z * effBpi;
        const uint64_t zTexOff = mipOff + (uint64_t)(destinationOrigin.z + z) * texSliceStride;
        const BOOL a2dAligned =
            (((s->_res.gpu_va + zSrcOff) & 63ULL) == 0ULL) &&
            ((effBpr & 63ULL) == 0ULL) &&
            (((d->_res.gpu_va + zTexOff) & 63ULL) == 0ULL) &&
            (((uint64_t)texPitch & 63ULL) == 0ULL);
        const BOOL m2mAligned =
            (d->_layout == NM_LAYOUT_LINEAR) &&
            (((s->_res.gpu_va + zSrcOff) & 3ULL) == 0ULL) &&
            ((effBpr & 3ULL) == 0ULL) &&
            (((d->_res.gpu_va + zTexOff) & 3ULL) == 0ULL) &&
            (((uint64_t)texPitch & 3ULL) == 0ULL) &&
            ((((uint64_t)destinationOrigin.x * (uint64_t)bpp) & 3ULL) == 0ULL) &&
            ((rowBytes & 3ULL) == 0ULL);
        if (!a2dAligned && !m2mAligned) {
            allGpuAligned = NO;
            break;
        }
    }

    if (allGpuAligned && !d->_gpuReadOnly) {
        for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
            const uint64_t zSrcOff = (uint64_t)sourceOffset + (uint64_t)z * effBpi;
            const uint64_t zTexOff = mipOff + (uint64_t)(destinationOrigin.z + z) * texSliceStride;
            const int32_t rc = nm_v2_batch_blit_copy_buffer_to_texture(
                _cmdBuf->_batch,
                s->_res.token_id, s->_res.token_generation, s->_res.token_kind, s->_res.token_flags,
                zSrcOff, (uint32_t)effBpr,
                d->_res.token_id, d->_res.token_generation, d->_res.token_kind, d->_res.token_flags,
                zTexOff, (uint32_t)lw, (uint32_t)lh, (uint32_t)texPitch,
                (uint32_t)destinationOrigin.x, (uint32_t)destinationOrigin.y,
                (uint32_t)sourceSize.width, (uint32_t)sourceSize.height);
            if (rc != NM_V2_OK) {
                @synchronized(_cmdBuf) {
                    _cmdBuf->_error = nm_make_error(rc, @"nm_v2_batch_blit_copy_buffer_to_texture failed");
                }
                return;
            }
        }
        _cmdBuf->_hasGpuCommands = YES;
        return;
    }

    if (!s->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"unaligned copyFromBuffer:toTexture: requires CPU-mapped source buffer");
        }
        return;
    }

    // D2-P0.4: Defer CPU copy into ordered commit segment (never mutate before commit!).
    if (d->_layout == NM_LAYOUT_LINEAR && d->_res.cpu_ptr) {
        const uint64_t lastDstOff =
            mipOff +
            (uint64_t)(destinationOrigin.z + sourceSize.depth - 1u) * texSliceStride +
            (uint64_t)(destinationOrigin.y + sourceSize.height - 1u) * (uint64_t)texPitch +
            (uint64_t)destinationOrigin.x * (uint64_t)bpp;
        if (lastDstOff > d->_res.size_bytes || rowBytes > d->_res.size_bytes - lastDstOff) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                                @"copyFromBuffer:toTexture: destination range exceeds backing view");
            }
            return;
        }
        [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_texture_root_token(d)
                                       iosurfaceId:(d->_iosurface ? IOSurfaceGetID(d->_iosurface) : 0u)
                                             block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
            if (!st || !st->_dev || !s->_res.cpu_ptr || !d->_res.cpu_ptr) {
                if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred buffer->texture unavailable");
                return NO;
            }
            const int32_t prepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, s->_res.token_id, s->_res.token_generation,
                s->_res.token_kind, s->_res.token_flags);
            if (prepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(prepRc, @"prepare_cpu_read failed on copyFromBuffer:toTexture:");
                return NO;
            }
            const int32_t dstPrepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, d->_res.token_id, d->_res.token_generation,
                d->_res.token_kind, d->_res.token_flags);
            if (dstPrepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(dstPrepRc, @"prepare_cpu_read failed on copyFromBuffer:toTexture: dst");
                return NO;
            }
            if (d->_iosurface && IOSurfaceLock(d->_iosurface, 0, nullptr) != kIOReturnSuccess) {
                if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"IOSurfaceLock failed on copyFromBuffer:toTexture:");
                return NO;
            }
            for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
                const uint8_t *srcBase = (const uint8_t *)s->_res.cpu_ptr + sourceOffset + z * effBpi;
                const uint64_t zTexOff = mipOff + (uint64_t)(destinationOrigin.z + z) * texSliceStride;
                uint8_t *dstBase = (uint8_t *)d->_res.cpu_ptr + zTexOff;
                for (NSUInteger y = 0; y < sourceSize.height; ++y) {
                    const uint64_t dstRowOff =
                        (uint64_t)(destinationOrigin.y + y) * (uint64_t)texPitch +
                        (uint64_t)destinationOrigin.x * (uint64_t)bpp;
                    memcpy(dstBase + dstRowOff, srcBase + y * effBpr, (size_t)rowBytes);
                }
            }
            if (d->_iosurface) IOSurfaceUnlock(d->_iosurface, 0, nullptr);
            nm_v2_resource_mark_cpu_written(st->_dev, d->_res.token_id, d->_res.token_generation,
                                            d->_res.token_kind, d->_res.token_flags);
            return YES;
        }];
        return;
    }

    // Unaligned upload into UBWC_4 / TILED_6_3 texture: defer packing s -> 64B-aligned staging BO
    // until commit, then issue hardware A2D CP_BLIT stage -> tiled/UBWC texture in the next segment!
    const uint64_t stagePitch = (rowBytes + 63ULL) & ~63ULL;
    const uint64_t stageBytes = ((stagePitch * (uint64_t)sourceSize.height) + 4095ULL) & ~4095ULL;
    NMV2TransientBO *stage = nm_v2_alloc_transient_bo_ex(_cmdBuf->_device, NM_RES_BUFFER,
                                                         nullptr, 0, (size_t)stageBytes, NO);
    if (!stage || !stage->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate staging BO for buffer->texture copy");
        }
        return;
    }
    [_cmdBuf->_retainedObjects addObject:stage];
    if (![_cmdBuf _appendDeferredCpuBlitToRootToken:stage->_res.token_id
                                        iosurfaceId:0u
                                              block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
        if (!st || !st->_dev || !s->_res.cpu_ptr || !stage->_res.cpu_ptr) {
            if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred staging pack unavailable");
            return NO;
        }
        const int32_t prepRc = nm_v2_resource_prepare_cpu_read(
            st->_dev, s->_res.token_id, s->_res.token_generation,
            s->_res.token_kind, s->_res.token_flags);
        if (prepRc != NM_V2_OK) {
            if (outErr) *outErr = nm_make_error(prepRc, @"prepare_cpu_read failed on deferred staging pack");
            return NO;
        }
        const uint8_t *srcBase = (const uint8_t *)s->_res.cpu_ptr + sourceOffset;
        uint8_t *stageBase = (uint8_t *)stage->_res.cpu_ptr;
        for (NSUInteger y = 0; y < sourceSize.height; ++y) {
            memcpy(stageBase + y * stagePitch, srcBase + y * effBpr, (size_t)rowBytes);
        }
        nm_v2_resource_mark_cpu_written(st->_dev, stage->_res.token_id, stage->_res.token_generation,
                                        stage->_res.token_kind, stage->_res.token_flags);
        return YES;
    }]) {
        return;
    }
    const int32_t rc = nm_v2_batch_blit_copy_buffer_to_texture(
        _cmdBuf->_batch,
        stage->_res.token_id, stage->_res.token_generation, stage->_res.token_kind, stage->_res.token_flags,
        0ULL, (uint32_t)stagePitch,
        d->_res.token_id, d->_res.token_generation, d->_res.token_kind, d->_res.token_flags,
        mipOff, (uint32_t)lw, (uint32_t)lh, (uint32_t)texPitch,
        (uint32_t)destinationOrigin.x, (uint32_t)destinationOrigin.y,
        (uint32_t)sourceSize.width, (uint32_t)sourceSize.height);
    if (rc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(rc, @"staged nm_v2_batch_blit_copy_buffer_to_texture failed");
        }
        return;
    }
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    [self copyFromBuffer:sourceBuffer sourceOffset:sourceOffset
       sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage
              sourceSize:sourceSize toTexture:destinationTexture
        destinationSlice:destinationSlice destinationLevel:destinationLevel
       destinationOrigin:destinationOrigin options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options {
    if (options != MTLBlitOptionNone) {
        if (_cmdBuf) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                @"copyFromTexture:toBuffer: non-default MTLBlitOption is unsupported");
            }
        }
        return;
    }
    if (![sourceTexture isKindOfClass:[NMV2Texture class]] ||
        ![destinationBuffer isKindOfClass:[NMV2Buffer class]] ||
        !_cmdBuf || !_cmdBuf->_batch || sourceSize.width == 0 || sourceSize.height == 0 ||
        sourceSize.depth == 0) {
        return;
    }
    NMV2Texture *s = (NMV2Texture *)sourceTexture;
    NMV2Buffer *d = (NMV2Buffer *)destinationBuffer;
    if (s->_res.token_id == 0 || d->_res.token_id == 0) return;
    if ((s->_desc && s->_desc.sampleCount > 1) || nm_v2_is_depth_stencil_format(s->_nmPixelFormat)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"copyFromTexture:toBuffer: MSAA or depth/stencil textures are unsupported");
        }
        return;
    }
    const uint16_t fmt = s->_nmPixelFormat ? s->_nmPixelFormat : nm_v2_map_mtl_pixel_format((uint64_t)s->_desc.pixelFormat);
    const uint32_t bpp = nm_v2_bytes_per_pixel(fmt);
    if (bpp == 0) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"copyFromTexture:toBuffer: unsupported pixelFormat");
        }
        return;
    }
    uint64_t mipOff = 0;
    NSUInteger texPitch = 0, lw = 0, lh = 0;
    if (s->_layout == NM_LAYOUT_UBWC_4 || s->_layout == NM_LAYOUT_TILED_6_3) {
        if (sourceLevel != 0 || sourceSlice != 0 || sourceOrigin.z != 0 || sourceSize.depth != 1) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                @"copyFromTexture:toBuffer: non-zero mip/slice/3D on tiled/UBWC texture unsupported");
            }
            return;
        }
        mipOff = 0;
        texPitch = s->_bytesPerRow;
        lw = s->_desc.width;
        lh = s->_desc.height;
    } else if (![s _resolveMipLevel:sourceLevel slice:sourceSlice outOffset:&mipOff
                           outPitch:&texPitch outWidth:&lw outHeight:&lh]) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture:toBuffer: mip level or slice out of range");
        }
        return;
    }
    const NSUInteger ld = (s->_desc && s->_desc.textureType == MTLTextureType3D)
        ? ((s->_desc.depth >> sourceLevel) ? (s->_desc.depth >> sourceLevel) : 1)
        : 1;
    if (sourceOrigin.x > lw || sourceSize.width > lw - sourceOrigin.x ||
        sourceOrigin.y > lh || sourceSize.height > lh - sourceOrigin.y ||
        sourceOrigin.z > ld || sourceSize.depth > ld - sourceOrigin.z) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture:toBuffer: source rect out of bounds");
        }
        return;
    }
    const uint64_t rowBytes = (uint64_t)sourceSize.width * (uint64_t)bpp;
    const uint64_t effBpr = destinationBytesPerRow ? (uint64_t)destinationBytesPerRow : rowBytes;
    if (effBpr < rowBytes || effBpr > UINT32_MAX || destinationOffset > d->_length) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture:toBuffer: invalid destinationBytesPerRow or offset");
        }
        return;
    }
    const uint64_t sliceSpan = (sourceSize.height > 1)
        ? ((uint64_t)(sourceSize.height - 1u) * effBpr + rowBytes)
        : rowBytes;
    const uint64_t effBpi = destinationBytesPerImage
        ? (uint64_t)destinationBytesPerImage
        : (effBpr * (uint64_t)sourceSize.height);
    if (sourceSize.depth > 1 && effBpi < sliceSpan) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture:toBuffer: invalid destinationBytesPerImage");
        }
        return;
    }
    const uint64_t totalDstSpan = (sourceSize.depth > 1)
        ? ((uint64_t)(sourceSize.depth - 1u) * effBpi + sliceSpan)
        : sliceSpan;
    if (totalDstSpan > (uint64_t)(d->_length - destinationOffset)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyFromTexture:toBuffer: destination buffer range out of bounds");
        }
        return;
    }
    const uint64_t texSliceStride = s->_layerSizeBytes
        ? (uint64_t)s->_layerSizeBytes
        : ((uint64_t)texPitch * (uint64_t)lh);
    [_cmdBuf->_retainedObjects addObject:s];
    [_cmdBuf->_retainedObjects addObject:d];

    BOOL allGpuAligned = YES;
    for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
        const uint64_t zDstOff = (uint64_t)destinationOffset + (uint64_t)z * effBpi;
        const uint64_t zTexOff = mipOff + (uint64_t)(sourceOrigin.z + z) * texSliceStride;
        const BOOL a2dAligned =
            (((d->_res.gpu_va + zDstOff) & 63ULL) == 0ULL) &&
            ((effBpr & 63ULL) == 0ULL) &&
            (((s->_res.gpu_va + zTexOff) & 63ULL) == 0ULL) &&
            (((uint64_t)texPitch & 63ULL) == 0ULL);
        const BOOL m2mAligned =
            (s->_layout == NM_LAYOUT_LINEAR) &&
            (((d->_res.gpu_va + zDstOff) & 3ULL) == 0ULL) &&
            ((effBpr & 3ULL) == 0ULL) &&
            (((s->_res.gpu_va + zTexOff) & 3ULL) == 0ULL) &&
            (((uint64_t)texPitch & 3ULL) == 0ULL) &&
            ((((uint64_t)sourceOrigin.x * (uint64_t)bpp) & 3ULL) == 0ULL) &&
            ((rowBytes & 3ULL) == 0ULL);
        if (!a2dAligned && !m2mAligned) {
            allGpuAligned = NO;
            break;
        }
    }

    if (allGpuAligned) {
        for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
            const uint64_t zDstOff = (uint64_t)destinationOffset + (uint64_t)z * effBpi;
            const uint64_t zTexOff = mipOff + (uint64_t)(sourceOrigin.z + z) * texSliceStride;
            const int32_t rc = nm_v2_batch_blit_copy_texture_to_buffer(
                _cmdBuf->_batch,
                s->_res.token_id, s->_res.token_generation, s->_res.token_kind, s->_res.token_flags,
                zTexOff, (uint32_t)lw, (uint32_t)lh, (uint32_t)texPitch,
                (uint32_t)sourceOrigin.x, (uint32_t)sourceOrigin.y,
                (uint32_t)sourceSize.width, (uint32_t)sourceSize.height,
                d->_res.token_id, d->_res.token_generation, d->_res.token_kind, d->_res.token_flags,
                zDstOff, (uint32_t)effBpr);
            if (rc != NM_V2_OK) {
                @synchronized(_cmdBuf) {
                    _cmdBuf->_error = nm_make_error(rc, @"nm_v2_batch_blit_copy_texture_to_buffer failed");
                }
                return;
            }
        }
        _cmdBuf->_hasGpuCommands = YES;
        return;
    }

    if (!d->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"unaligned copyFromTexture:toBuffer: requires CPU-mapped destination buffer");
        }
        return;
    }

    // D2-P0.4: Defer CPU readback into an ordered commit segment!
    if (s->_layout == NM_LAYOUT_LINEAR && s->_res.cpu_ptr) {
        [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_buffer_root_token(d)
                                       iosurfaceId:(d->_iosurface ? IOSurfaceGetID(d->_iosurface) : 0u)
                                             block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
            if (!st || !st->_dev || !s->_res.cpu_ptr || !d->_res.cpu_ptr) {
                if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred texture->buffer unavailable");
                return NO;
            }
            const int32_t prepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, s->_res.token_id, s->_res.token_generation,
                s->_res.token_kind, s->_res.token_flags);
            if (prepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(prepRc, @"prepare_cpu_read failed on copyFromTexture:toBuffer:");
                return NO;
            }
            const int32_t dstPrepRc = nm_v2_resource_prepare_cpu_read(
                st->_dev, d->_res.token_id, d->_res.token_generation,
                d->_res.token_kind, d->_res.token_flags);
            if (dstPrepRc != NM_V2_OK) {
                if (outErr) *outErr = nm_make_error(dstPrepRc, @"prepare_cpu_read failed on copyFromTexture:toBuffer: dst");
                return NO;
            }
            if (s->_iosurface && IOSurfaceLock(s->_iosurface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
                if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"IOSurfaceLock failed on copyFromTexture:toBuffer:");
                return NO;
            }
            for (NSUInteger z = 0; z < sourceSize.depth; ++z) {
                const uint64_t zTexOff = mipOff + (uint64_t)(sourceOrigin.z + z) * texSliceStride;
                const uint8_t *srcBase = (const uint8_t *)s->_res.cpu_ptr + zTexOff;
                uint8_t *dstBase = (uint8_t *)d->_res.cpu_ptr + destinationOffset + z * effBpi;
                for (NSUInteger y = 0; y < sourceSize.height; ++y) {
                    const uint64_t srcRowOff =
                        (uint64_t)(sourceOrigin.y + y) * (uint64_t)texPitch +
                        (uint64_t)sourceOrigin.x * (uint64_t)bpp;
                    memcpy(dstBase + y * effBpr, srcBase + srcRowOff, (size_t)rowBytes);
                }
            }
            if (s->_iosurface) IOSurfaceUnlock(s->_iosurface, kIOSurfaceLockReadOnly, nullptr);
            nm_v2_resource_mark_cpu_written(st->_dev, d->_res.token_id, d->_res.token_generation,
                                            d->_res.token_kind, d->_res.token_flags);
            return YES;
        }];
        return;
    }

    // Unaligned readback from UBWC_4 / TILED_6_3 texture: emit GPU A2D detile into 64B-aligned
    // staging BO, then defer copying stage -> destination buffer until after GPU A2D completes on commit!
    const uint64_t stagePitch = (rowBytes + 63ULL) & ~63ULL;
    const uint64_t stageBytes = ((stagePitch * (uint64_t)sourceSize.height) + 4095ULL) & ~4095ULL;
    NMV2TransientBO *stage = nm_v2_alloc_transient_bo_ex(_cmdBuf->_device, NM_RES_BUFFER,
                                                         nullptr, 0, (size_t)stageBytes, NO);
    if (!stage || !stage->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate staging BO for texture->buffer copy");
        }
        return;
    }
    [_cmdBuf->_retainedObjects addObject:stage];
    const int32_t rc = nm_v2_batch_blit_copy_texture_to_buffer(
        _cmdBuf->_batch,
        s->_res.token_id, s->_res.token_generation, s->_res.token_kind, s->_res.token_flags,
        mipOff, (uint32_t)lw, (uint32_t)lh, (uint32_t)texPitch,
        (uint32_t)sourceOrigin.x, (uint32_t)sourceOrigin.y,
        (uint32_t)sourceSize.width, (uint32_t)sourceSize.height,
        stage->_res.token_id, stage->_res.token_generation, stage->_res.token_kind, stage->_res.token_flags,
        0ULL, (uint32_t)stagePitch);
    if (rc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(rc, @"staged nm_v2_batch_blit_copy_texture_to_buffer failed");
        }
        return;
    }
    _cmdBuf->_hasGpuCommands = YES;
    [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_buffer_root_token(d)
                                   iosurfaceId:(d->_iosurface ? IOSurfaceGetID(d->_iosurface) : 0u)
                                         block:^BOOL(NMV2DeviceState *st, NSError **outErr) {
        if (!st || !st->_dev || !stage->_res.cpu_ptr || !d->_res.cpu_ptr) {
            if (outErr) *outErr = nm_make_error(NM_V2_ERR_BACKEND, @"deferred staged readback unavailable");
            return NO;
        }
        const int32_t prepRc = nm_v2_resource_prepare_cpu_read(
            st->_dev, stage->_res.token_id, stage->_res.token_generation,
            stage->_res.token_kind, stage->_res.token_flags);
        if (prepRc != NM_V2_OK) {
            if (outErr) *outErr = nm_make_error(prepRc, @"prepare_cpu_read failed on deferred staged readback");
            return NO;
        }
        const int32_t dstPrepRc = nm_v2_resource_prepare_cpu_read(
            st->_dev, d->_res.token_id, d->_res.token_generation,
            d->_res.token_kind, d->_res.token_flags);
        if (dstPrepRc != NM_V2_OK) {
            if (outErr) *outErr = nm_make_error(dstPrepRc, @"prepare_cpu_read failed on deferred staged readback dst");
            return NO;
        }
        const uint8_t *stageBase = (const uint8_t *)stage->_res.cpu_ptr;
        uint8_t *dstBase = (uint8_t *)d->_res.cpu_ptr + destinationOffset;
        for (NSUInteger y = 0; y < sourceSize.height; ++y) {
            memcpy(dstBase + y * effBpr, stageBase + y * stagePitch, (size_t)rowBytes);
        }
        nm_v2_resource_mark_cpu_written(st->_dev, d->_res.token_id, d->_res.token_generation,
                                        d->_res.token_kind, d->_res.token_flags);
        return YES;
    }];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin sourceSize:sourceSize toBuffer:destinationBuffer
        destinationOffset:destinationOffset destinationBytesPerRow:destinationBytesPerRow
 destinationBytesPerImage:destinationBytesPerImage options:MTLBlitOptionNone];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    if (![texture isKindOfClass:[NMV2Texture class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    NMV2Texture *tex = (NMV2Texture *)texture;
    const NSUInteger mips = tex->_desc ? (tex->_desc.mipmapLevelCount ? tex->_desc.mipmapLevelCount : 1) : 1;
    if (mips <= 1) return;
    const BOOL isDepth = nm_v2_is_depth_stencil_format(tex->_nmPixelFormat);
    // Contract 7 strict honesty: reject UBWC/tiled/MSAA/depth mipmap generation honestly.
    if (tex->_res.token_id == 0 || tex->_layout != NM_LAYOUT_LINEAR || !tex->_hasMipLayout ||
        isDepth || (tex->_desc && tex->_desc.sampleCount > 1)) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(
                NM_V2_ERR_UNSUPPORTED,
                @"generateMipmapsForTexture requires a 1x Linear color texture with mipmapLevelCount > 1");
        }
        return;
    }
    const uint32_t slices = (uint32_t)nm_v2_total_slices_for_desc(tex->_desc);
    [_cmdBuf->_retainedObjects addObject:tex];
    const int32_t rc = nm_v2_batch_blit_generate_mipmaps(
        _cmdBuf->_batch, tex->_res.token_id, tex->_res.token_generation,
        tex->_res.token_kind, tex->_res.token_flags, (uint32_t)mips, slices);
    if (rc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(rc, @"nm_v2_batch_blit_generate_mipmaps failed");
        }
        return;
    }
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)updateFence:(id<MTLFence>)fence {
    if (![fence isKindOfClass:[NMV2Fence class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    [_cmdBuf->_retainedObjects addObject:fence];
    nm_v2_batch_fence_sync(_cmdBuf->_batch, 1u);
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)waitForFence:(id<MTLFence>)fence {
    if (![fence isKindOfClass:[NMV2Fence class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    [_cmdBuf->_retainedObjects addObject:fence];
    nm_v2_batch_fence_sync(_cmdBuf->_batch, 0u);
    _cmdBuf->_hasGpuCommands = YES;
}
@end

@implementation NMV2ComputeCommandEncoder
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalComputeCommandEncoder"; }
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (MTLDispatchType)dispatchType { return _dispatchType; }
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    // D2-P0.6: Track dynamic threadgroup memory per buffer slot (16B aligned) and re-bind PSO.
    const uint32_t aligned = (length > 0) ? (uint32_t)(((uint64_t)length + 15ULL) & ~15ULL) : 0u;
    if (_threadgroupMemLengths[index] != aligned) {
        _threadgroupMemLengths[index] = aligned;
        if (_pipeline) _computePipelineDirty = YES;
    }
}
- (void)setStageInRegion:(MTLRegion)region { (void)region; }
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)offset {
    (void)indirectBuffer; (void)offset;
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { (void)width; (void)height; }
- (void)setSamplerState:(id<MTLSamplerState>)sampler
            lodMinClamp:(float)lodMinClamp
            lodMaxClamp:(float)lodMaxClamp
                atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setSamplerState:sampler atIndex:index];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
            lodMinClamps:(const float [__nonnull])lodMinClamps
            lodMaxClamps:(const float [__nonnull])lodMaxClamps
               withRange:(NSRange)range {
    (void)lodMinClamps; (void)lodMaxClamps;
    [self setSamplerStates:samplers withRange:range];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    if (_cmdBuf && _cmdBuf->_batch) {
        const int32_t rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1u, 1u);
        if (rc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(rc, @"compute memoryBarrier failed");
            }
            return;
        }
        _cmdBuf->_hasGpuCommands = YES;
    }
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __nonnull [__nonnull])resources count:(NSUInteger)count {
    (void)resources; (void)count;
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
- (void)setThreadgroupDistributionMode:(NSInteger)mode { (void)mode; }
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)clusterGroupIndex { (void)clusterGroupIndex; }
- (void)setThreadgroupPackingDisabled:(BOOL)disabled { (void)disabled; }
- (void)enableNullBufferBinds:(BOOL)enable { (void)enable; }
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index { (void)buffer; (void)index; }
- (id)newKernelDebugInfo { return nil; }
- (void)useResourceGroup:(id)group usage:(MTLResourceUsage)usage {
    if (![group isKindOfClass:[NMV2ResourceGroup class]]) return;
    NMV2ResourceGroup *rg = (NMV2ResourceGroup *)group;
    for (id res in rg->_resources) {
        [self useResource:res usage:usage];
    }
}
- (void)insertCompressedTextureReinterpretationFlush {}
- (void)insertUncompressedToCompressedFlush {}
- (void)endEncoding {
    for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
        _boundTransientBuffers[i] = nil;
    }
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (![state isKindOfClass:[NMV2ComputePipelineState class]] || !_cmdBuf || !_cmdBuf->_batch) {
        return;
    }
    NMV2ComputePipelineState *pso = (NMV2ComputePipelineState *)state;
    if (pso->_shaderRes.token_id == 0) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"compute pipeline state lacks compiled IR3 shader BO");
        }
        return;
    }
    _pipeline = pso;
    [_cmdBuf->_retainedObjects addObject:_pipeline];
    if (_pipeline->_pvtmemBO) {
        [_cmdBuf->_retainedObjects addObject:_pipeline->_pvtmemBO];
    }
    _computePipelineDirty = YES;
}
- (BOOL)_flushComputePipeline {
    if (!_pipeline || !_cmdBuf || !_cmdBuf->_batch) return NO;
    if (!_computePipelineDirty) return YES;

    uint64_t dynamicShared = 0ULL;
    for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
        dynamicShared += (uint64_t)_threadgroupMemLengths[i];
    }
    const uint64_t totalShared = (uint64_t)_pipeline->_sharedSizeBytes + dynamicShared;
    if (totalShared > 32768ULL) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                            @"compute total threadgroup memory exceeds 32 KiB Adreno 740 limit");
        }
        return NO;
    }
    const NmV2ResourceInfo pvtRes = _pipeline->_pvtmemBO ? _pipeline->_pvtmemBO->_res : NmV2ResourceInfo{};
    const int32_t rc = nm_v2_batch_bind_compute_pipeline_ex2(
        _cmdBuf->_batch,
        _pipeline->_shaderRes.token_id,
        _pipeline->_shaderRes.token_generation,
        _pipeline->_shaderRes.token_kind,
        _pipeline->_shaderRes.token_flags,
        0,
        _pipeline->_constlenVec4s,
        _pipeline->_fullRegs,
        _pipeline->_halfRegs,
        _pipeline->_branchstack,
        _pipeline->_instrlenBlocks,
        (uint32_t)totalShared,
        _pipeline->_threadsizeMode,
        _pipeline->_reflectFlags,
        _pipeline->_localIdRegid,
        _pipeline->_wgidConstid,
        // #237.5 (Mesa tu_shader.cc:2227-2230): SP_CS_WIE_CNTL_0.{WGSIZE,WGOFFSET}CONSTID target
        // hardware GPRs (must stay 0xFC = r63.x), NEVER c[] driver-param offsets (which clobber r0.x!).
        // _pipeline->_wgoffsetConstid is used strictly for ir3_driver_params_cs (c[dpVec4]) & SS6_INDIRECT.
        0xFCu,
        0xFCu,
        pvtRes.token_id, pvtRes.token_generation, pvtRes.token_kind, pvtRes.token_flags,
        _pipeline->_pvtmemSizePerItem,
        _pipeline->_pvtmemTotalSize,
        _pipeline->_pvtmemTotalSize,
        _pipeline->_pvtmemPerWave ? 1u : 0u);
    if (rc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(rc, @"nm_v2_batch_bind_compute_pipeline_ex2 failed");
        }
        return NO;
    }
    if (_pipeline->_constsUboIdx >= 0 && _pipeline->_constantDataSize > 0) {
        // Stage 5 = SB6_CS_SHADER in pm4-a740 emit_shader_ubo_state.
        const int32_t urc = nm_v2_batch_set_shader_ubo(
            _cmdBuf->_batch, 5u, (uint32_t)_pipeline->_constsUboIdx,
            _pipeline->_shaderRes.token_id, _pipeline->_shaderRes.token_generation,
            _pipeline->_shaderRes.token_kind, _pipeline->_shaderRes.token_flags,
            (uint64_t)_pipeline->_constantDataOffset, (uint64_t)_pipeline->_constantDataSize);
        if (urc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(urc, @"compute embedded constant-data UBO bind failed");
            }
            return NO;
        }
    }
    // #203.2: Upload compute immediate constant words (SB6_CS_SHADER, dst_off = _immConstOffsetVec4).
    if (_pipeline->_immWords.length > 0) {
        const int32_t irc = nm_v2_batch_set_graphics_constants(
            _cmdBuf->_batch, 5u /* SB6_CS_SHADER */, _pipeline->_immConstOffsetVec4,
            (const uint8_t *)_pipeline->_immWords.bytes,
            (uint32_t)_pipeline->_immWords.length);
        if (irc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(irc, @"compute immediate constants upload failed");
            }
            return NO;
        }
    }
    _computePipelineDirty = NO;
    _cmdBuf->_hasGpuCommands = YES;
    return YES;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    _boundInlineBytes[index] = nil;
    _boundTransientBuffers[index] = nil;
    if (!buffer) {
        _boundBuffers[index] = nil;
        _boundOffsets[index] = 0;
        _boundSizes[index] = 0;
        return;
    }
    if (![buffer isKindOfClass:[NMV2Buffer class]]) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (offset > b->_length) return;
    _boundBuffers[index] = b;
    _boundOffsets[index] = (uint64_t)offset;
    _boundSizes[index] = (uint64_t)(b->_length - offset);
    if (_cmdBuf) {
        [_cmdBuf->_retainedObjects addObject:b];
    }
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    NMV2Buffer *b = _boundBuffers[index];
    if (b && offset <= b->_length) {
        _boundOffsets[index] = (uint64_t)offset;
        _boundSizes[index] = (uint64_t)(b->_length - offset);
    }
}
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger [__nonnull])offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:(buffers ? buffers[i] : nil)
                 offset:(offsets ? offsets[i] : 0)
                atIndex:(range.location + i)];
    }
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    _boundBuffers[index] = nil;
    _boundTransientBuffers[index] = nil;
    _boundOffsets[index] = 0;
    _boundSizes[index] = 0;
    if (!bytes || length == 0) {
        _boundInlineBytes[index] = nil;
        return;
    }
    if (length > 4096) {
        if (_cmdBuf) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                                @"compute setBytes exceeds 4096-byte Metal limit");
            }
        }
        return;
    }
    _boundInlineBytes[index] = [NSData dataWithBytes:bytes length:length];
    if (_cmdBuf) {
        const size_t allocLen = ((size_t)length + 63u) & ~63u;
        uint64_t sliceOff = 0ULL;
        NMV2TransientBO *tbo = [_cmdBuf _allocDataArenaSlice:bytes
                                                     byteLen:(size_t)length
                                                  allocBytes:allocLen
                                                   outOffset:&sliceOff];
        if (!tbo) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND, @"compute setBytes transient arena alloc failed");
            }
            return;
        }
        _boundTransientBuffers[index] = tbo;
        _boundOffsets[index] = sliceOff;
        _boundSizes[index] = (uint64_t)length;
    }
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxTextureSlots) return;
    if (!texture) {
        _boundTextures[index] = nil;
        return;
    }
    if (![texture isKindOfClass:[NMV2Texture class]]) return;
    NMV2Texture *t = (NMV2Texture *)texture;
    _boundTextures[index] = t;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:t];
}
- (void)setTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index >= kNMV2MaxSamplerSlots) return;
    if (!sampler) {
        _boundSamplers[index] = nil;
        return;
    }
    if (![sampler isKindOfClass:[NMV2SamplerState class]]) return;
    NMV2SamplerState *s = (NMV2SamplerState *)sampler;
    _boundSamplers[index] = s;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:s];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)bufferIndex {
    if (bufferIndex >= kNMV2MaxComputeBufferSlots) return;
    if (!visibleFunctionTable) {
        _boundVFTs[bufferIndex] = nil;
        return;
    }
    if (![visibleFunctionTable isKindOfClass:[NMV2VisibleFunctionTable class]]) return;
    _boundVFTs[bufferIndex] = (NMV2VisibleFunctionTable *)visibleFunctionTable;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:visibleFunctionTable];
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable [__nonnull])visibleFunctionTables
                 withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVisibleFunctionTable:(visibleFunctionTables ? visibleFunctionTables[i] : nil)
                        atBufferIndex:(range.location + i)];
    }
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (!_cmdBuf || !_cmdBuf->_batch || !resource) return;
    const uint32_t isWrite = (usage & MTLResourceUsageWrite) ? 1u : 0u;
    if ([resource isKindOfClass:[NMV2Buffer class]]) {
        NMV2Buffer *b = (NMV2Buffer *)resource;
        if (b->_res.token_id != 0) {
            nm_v2_batch_use_resource(_cmdBuf->_batch, b->_res.token_id, b->_res.token_generation,
                                     b->_res.token_kind, b->_res.token_flags, isWrite);
            [_cmdBuf->_retainedObjects addObject:b];
        }
    } else if ([resource isKindOfClass:[NMV2Texture class]]) {
        NMV2Texture *t = (NMV2Texture *)resource;
        if (t->_res.token_id != 0) {
            const int32_t rc = nm_v2_batch_use_resource(
                _cmdBuf->_batch, t->_res.token_id, t->_res.token_generation,
                t->_res.token_kind, t->_res.token_flags, isWrite);
            if (rc != NM_V2_OK) {
                @synchronized(_cmdBuf) {
                    if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(rc, @"compute useResource texture failed");
                }
            }
            if (t->_plane1Res.token_id != 0) {
                const int32_t p1rc = nm_v2_batch_use_resource(
                    _cmdBuf->_batch, t->_plane1Res.token_id, t->_plane1Res.token_generation,
                    t->_plane1Res.token_kind, t->_plane1Res.token_flags, isWrite);
                if (p1rc != NM_V2_OK) {
                    @synchronized(_cmdBuf) {
                        if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(p1rc, @"compute useResource YCbCr plane1 failed");
                    }
                }
            }
            [_cmdBuf->_retainedObjects addObject:t];
        }
    }
}
- (void)useResources:(const id<MTLResource> __nonnull [__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    for (NSUInteger i = 0; i < count; ++i) {
        [self useResource:(resources ? resources[i] : nil) usage:usage];
    }
}
- (void)useHeap:(id<MTLHeap>)heap {
    if (!_cmdBuf || !_cmdBuf->_batch || ![heap isKindOfClass:[NMV2Heap class]]) return;
    NMV2Heap *h = (NMV2Heap *)heap;
    if (h->_res.token_id != 0) {
        const int32_t rc = nm_v2_batch_use_resource(
            _cmdBuf->_batch, h->_res.token_id, h->_res.token_generation,
            h->_res.token_kind, h->_res.token_flags, 1u);
        if (rc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(rc, @"compute useHeap failed");
            }
            return;
        }
        [_cmdBuf->_retainedObjects addObject:h];
    }
}
- (void)useHeaps:(const id<MTLHeap> __nonnull [__nonnull])heaps count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) {
        [self useHeap:(heaps ? heaps[i] : nil)];
    }
}
- (void)_dispatchInternalWithGrid:(MTLSize)threadgroupsPerGrid
                nonUniformThreads:(MTLSize)nonUniformThreads
                   indirectBuffer:(NMV2Buffer *)indirectBuf
                   indirectOffset:(NSUInteger)indirectOffset
            threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_cmdBuf || !_cmdBuf->_batch) return;
    if (!_pipeline || _pipeline->_shaderRes.token_id == 0) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                            @"dispatchThreadgroups without valid compiled compute PSO");
        }
        return;
    }
    if (![self _flushComputePipeline]) return;
    if (indirectBuf) {
        // A-P0.5: Metal MTLDispatchThreadgroupsIndirectArguments is 12 bytes (3x u32) at any
        // 4B-aligned offset! When num_wg_constid != 0xFC and the indirect VA is not 16B-aligned or
        // sits in the last 12B of a BO, we pass a 16B-aligned transient scratch BO to pm4-a740.
        if (indirectBuf->_res.token_id == 0 || (indirectOffset & 3u) != 0 ||
            indirectOffset > indirectBuf->_length ||
            12ULL > (uint64_t)(indirectBuf->_length - indirectOffset)) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(
                    NM_V2_ERR_INVALID_ARG,
                    @"dispatchThreadgroupsWithIndirectBuffer invalid alignment or range (requires 4B-aligned 12B)");
            }
            return;
        }
        [_cmdBuf->_retainedObjects addObject:indirectBuf];
    }
    // Pack a fresh A740 bindless descriptor table for desc_set=0 matching @air-compiler (#192/#206).
    const size_t csPoolBytes = _pipeline->_usesArgbufSlots
        ? (size_t)NM_A740_BINDLESS_ARGBUF_TABLE_BYTES
        : (size_t)NM_A740_BINDLESS_TABLE_BYTES;
    uint64_t descPoolOff = 0ULL;
    NMV2TransientBO *descPool = [_cmdBuf _allocDescArenaSliceBytes:csPoolBytes outOffset:&descPoolOff];
    if (!descPool || !descPool->_res.cpu_ptr) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate compute bindless pool");
        }
        return;
    }
    uint8_t *poolBase = (uint8_t *)descPool->_res.cpu_ptr + descPoolOff;
    auto slotPtr = [&](uint32_t slot) -> uint32_t * {
        return reinterpret_cast<uint32_t *>(poolBase + (size_t)slot * NM_A740_BINDLESS_DESC_BYTES);
    };

    uint64_t ids[kNMV2MaxComputeBufferSlots];
    uint32_t gens[kNMV2MaxComputeBufferSlots];
    uint16_t kinds[kNMV2MaxComputeBufferSlots];
    uint64_t offsets[kNMV2MaxComputeBufferSlots];
    uint32_t slots[kNMV2MaxComputeBufferSlots];
    uint8_t boundIsWrite[kNMV2MaxComputeBufferSlots];
    uint32_t boundCount = 0;

    uint8_t pushConsts[256];
    uint32_t pushConstBytes = 0;

    // Collect EVERY bindless-referenced BO (buffers, transient BOs, textures, YCbCr plane 1)
    // for CommandPlan explicit_leases, HazardTracker, CacheOwnershipTracker, and submit.bos (#203.4).
    std::vector<uint64_t> refIds;
    std::vector<uint32_t> refGens;
    std::vector<uint16_t> refKinds;
    std::vector<uint16_t> refFlags;
    std::vector<uint8_t> refWrites;
    auto pushRef = [&](const NmV2ResourceInfo &r, uint8_t isWrite) {
        if (r.token_id == 0) return;
        refIds.push_back(r.token_id);
        refGens.push_back(r.token_generation);
        refKinds.push_back(r.token_kind);
        refFlags.push_back(r.token_flags);
        refWrites.push_back(isWrite);
    };

    for (uint32_t slot = 0; slot < kNMV2MaxComputeBufferSlots; ++slot) {
        NMV2Buffer *b = _boundBuffers[slot];
        NMV2TransientBO *tb = _boundTransientBuffers[slot];
        const BOOL isUbo = (_pipeline->_uboSlotMask & (1u << slot)) != 0u;
        const uint8_t isWrite =
            isUbo ? 0u
                  : ((!_pipeline->_hasBindingReflection || (_pipeline->_rwBufSlotMask & (1u << slot))) ? 1u : 0u);
        if (b && b->_res.token_id != 0) {
            const uint64_t va = b->_res.gpu_va + _boundOffsets[slot];
            const uint64_t sz = _boundSizes[slot] ? _boundSizes[slot] : (b->_length - _boundOffsets[slot]);
            NmV2ResourceInfo boundRes = b->_res;
            uint64_t boundOff = _boundOffsets[slot];
            if (va != 0 && sz > 0) {
                const NmEmitStatus pst = isUbo
                    ? nm_v2_pack_ubo_or_stage(_cmdBuf->_device, _cmdBuf, b, _boundOffsets[slot], sz,
                                              slotPtr(NM_A740_SLOT_BUFFER_BASE + slot), &boundRes, &boundOff)
                    : nm_a740_pack_buffer_descriptor(va, sz, slotPtr(NM_A740_SLOT_BUFFER_BASE + slot));
                if (pst != NM_EMIT_OK) {
                    @synchronized(_cmdBuf) {
                        _cmdBuf->_error = nm_make_error(
                            NM_V2_ERR_INVALID_ARG,
                            [NSString stringWithFormat:@"compute buffer slot %u descriptor pack failed (status=%d, va=0x%llx, sz=%llu)",
                                                       slot, (int)pst, (unsigned long long)va, (unsigned long long)sz]);
                    }
                    return;
                }
            }
            pushRef(boundRes, isWrite);
            ids[boundCount] = boundRes.token_id;
            gens[boundCount] = boundRes.token_generation;
            kinds[boundCount] = boundRes.token_kind;
            offsets[boundCount] = boundOff;
            slots[boundCount] = slot;
            boundIsWrite[boundCount] = isWrite;
            boundCount += 1;
        } else if (tb && tb->_res.token_id != 0) {
            uint64_t tbOff = _boundOffsets[slot];
            uint64_t sz = _boundSizes[slot] ? _boundSizes[slot] : (tb->_res.size_bytes - tbOff);
            NmV2ResourceInfo boundTbRes = tb->_res;
            uint8_t tbWrite = 0u;
            // P1 Fix: If shader reflection marks this non-UBO setBytes: slot writable (or lacks
            // reflection), promote the RO data arena slice ONCE to a dedicated non-arena writable
            // transient BO and replace the encoder slot so consecutive dispatches observe prior writes.
            if (isWrite != 0u) {
                if (!tb->_isStandaloneWritable) {
                    if (sz > (uint64_t)(SIZE_MAX - 63u)) {
                        @synchronized(_cmdBuf) {
                            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                                            @"compute writable setBytes size overflow");
                        }
                        return;
                    }
                    const size_t copyLen = (size_t)sz;
                    const size_t allocLen = (copyLen + 63u) & ~((size_t)63u);
                    const void *srcPtr = (tb->_res.cpu_ptr && tbOff + copyLen <= tb->_res.size_bytes)
                        ? ((const uint8_t *)tb->_res.cpu_ptr + tbOff)
                        : nullptr;
                    NMV2TransientBO *rwBo = nm_v2_alloc_transient_bo_ex(
                        _cmdBuf->_device, NM_RES_BUFFER, srcPtr, copyLen, allocLen ? allocLen : 64u, NO);
                    if (!rwBo || rwBo->_res.token_id == 0 || rwBo->_res.gpu_va == 0ULL) {
                        @synchronized(_cmdBuf) {
                            _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND,
                                                            @"compute writable setBytes staging BO alloc failed");
                        }
                        return;
                    }
                    rwBo->_isStandaloneWritable = YES;
                    @synchronized(_cmdBuf) {
                        [_cmdBuf->_retainedObjects addObject:rwBo];
                    }
                    _boundTransientBuffers[slot] = rwBo;
                    _boundOffsets[slot] = 0ULL;
                    tb = rwBo;
                    tbOff = 0ULL;
                }
                boundTbRes = tb->_res;
                tbWrite = 1u;
            }
            const uint64_t tbVa = boundTbRes.gpu_va + tbOff;
            if (boundTbRes.gpu_va != 0 && sz > 0) {
                const NmEmitStatus pst = isUbo
                    ? nm_a740_pack_ubo_descriptor(tbVa, sz,
                                                  slotPtr(NM_A740_SLOT_BUFFER_BASE + slot))
                    : nm_a740_pack_buffer_descriptor(tbVa, sz,
                                                     slotPtr(NM_A740_SLOT_BUFFER_BASE + slot));
                if (pst != NM_EMIT_OK) {
                    @synchronized(_cmdBuf) {
                        _cmdBuf->_error = nm_make_error(
                            NM_V2_ERR_INVALID_ARG,
                            [NSString stringWithFormat:@"compute transient buffer slot %u descriptor pack failed (status=%d)",
                                                       slot, (int)pst]);
                    }
                    return;
                }
            }
            pushRef(boundTbRes, tbWrite);
            ids[boundCount] = boundTbRes.token_id;
            gens[boundCount] = boundTbRes.token_generation;
            kinds[boundCount] = boundTbRes.token_kind;
            offsets[boundCount] = tbOff;
            slots[boundCount] = slot;
            boundIsWrite[boundCount] = tbWrite;
            boundCount += 1;
            // #214.2: Reserve dst_off=0 pushConsts strictly for legacy non-reflected microkernels.
            // Reflected air-to-nir CS shaders read setBytes: via bindless UBO (ldc.u) and keep
            // ir3_driver_params_cs (c0..c3, incl. subgroup_size @ dp+7) in SB6_CS_SHADER consts.
            if (!_pipeline->_hasBindingReflection &&
                _boundInlineBytes[slot].length > 0 && pushConstBytes < sizeof(pushConsts)) {
                const NSUInteger avail = sizeof(pushConsts) - pushConstBytes;
                const NSUInteger copyLen =
                    (_boundInlineBytes[slot].length < avail) ? _boundInlineBytes[slot].length : avail;
                memcpy(pushConsts + pushConstBytes, _boundInlineBytes[slot].bytes, copyLen);
                pushConstBytes += (uint32_t)copyLen;
            }
        }
    }
    for (uint32_t t = 0; t < kNMV2MaxTextureSlots; ++t) {
        NMV2Texture *tex = _boundTextures[t];
        if (tex) {
            if (![tex _packA740Descriptor:slotPtr(NM_A740_SLOT_TEXTURE_BASE + t)]) {
                // Log clearly without aborting unrelated dispatches if a stale/unused slot fails pack.
                nm_v2_diag_logf("compute texture slot %u descriptor pack failed fmt=%u %lux%lu stride=%lu layer=%u",
                                t, (unsigned)tex->_nmPixelFormat, (unsigned long)tex->_desc.width,
                                (unsigned long)tex->_desc.height, (unsigned long)tex->_bytesPerRow,
                                (unsigned)tex->_layerSizeBytes);
            }
            const BOOL texWritable = !_pipeline->_hasBindingReflection
                ? ((tex->_desc.usage & MTLTextureUsageShaderWrite) != 0)
                : ((t < 64u) ? ((_pipeline->_rwTexSlotMaskLo & (1ULL << t)) != 0ULL)
                             : ((_pipeline->_rwTexSlotMaskHi & (1ULL << (t - 64u))) != 0ULL));
            const uint8_t tw = texWritable ? 1u : 0u;
            pushRef(tex->_res, tw);
            if (tex->_plane1Res.token_id != 0) pushRef(tex->_plane1Res, tw);
        }
    }
    for (uint32_t s = 0; s < kNMV2MaxSamplerSlots; ++s) {
        NMV2SamplerState *samp = _boundSamplers[s];
        if (samp) {
            memcpy(slotPtr(NM_A740_SLOT_SAMPLER_BASE + s), samp->_a740Descriptor,
                   NM_A740_BINDLESS_DESC_BYTES);
        }
    }
    for (uint32_t i = 0; i < _pipeline->_inlineSamplerCount && i < kNMV2MaxInlineSamplers; ++i) {
        const NMV2InlineSamplerSlot &is = _pipeline->_inlineSamplers[i];
        if (is.slot >= NM_A740_SLOT_INLINE_SAMP_BASE &&
            is.slot < NM_A740_SLOT_INLINE_SAMP_BASE + NM_A740_SLOT_INLINE_SAMP_MAX) {
            memcpy(slotPtr(is.slot), is.dwords, NM_A740_BINDLESS_DESC_BYTES);
        }
    }

    const int32_t brc = nm_v2_batch_set_compute_bindless_at(
        _cmdBuf->_batch, 0u, descPool->_res.token_id, descPool->_res.token_generation,
        descPool->_res.token_kind, descPool->_res.token_flags,
        descPoolOff, (uint64_t)csPoolBytes,
        refIds.empty() ? nullptr : refIds.data(),
        refGens.empty() ? nullptr : refGens.data(),
        refKinds.empty() ? nullptr : refKinds.data(),
        refFlags.empty() ? nullptr : refFlags.data(),
        refWrites.empty() ? nullptr : refWrites.data(),
        (uint32_t)refIds.size());
    if (brc != NM_V2_OK) {
        @synchronized(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(brc, @"nm_v2_batch_set_compute_bindless_at failed");
        }
        return;
    }

    // #206.3b + Phase 5A (#241): Populate IR3 CS driver params:
    //   dp+0..2  = num_work_groups
    //   dp+3     = work_dim (3)
    //   dp+4..6  = non-uniform threads_per_grid (IR3_DP_CS(base_group_x..z), 0 for dispatchThreadgroups:)
    //   dp+7     = subgroup_size
    //   dp+8..10 = local_group_size (threadsPerThreadgroup)
    //   dp+11    = subgroup_id_shift
    if (_pipeline->_wgoffsetConstid != 0xFCu) {
        const uint32_t dpVec4 = _pipeline->_wgoffsetConstid / 4u;
        const uint32_t sgSize = _pipeline->_subgroupSize
            ? _pipeline->_subgroupSize
            : (_pipeline->_threadsizeMode ? 128u : 64u);
        const uint32_t sgShift = (sgSize >= 128u) ? 7u : 6u;
        const uint32_t dpWords[16] = {
            (uint32_t)threadgroupsPerGrid.width,
            (uint32_t)threadgroupsPerGrid.height,
            (uint32_t)threadgroupsPerGrid.depth,
            3u, // work_dim
            (uint32_t)nonUniformThreads.width,  // IR3_DP_CS(base_group_x): exact threads_per_grid.x (0 => nwg*wgs)
            (uint32_t)nonUniformThreads.height, // IR3_DP_CS(base_group_y): exact threads_per_grid.y (0 => nwg*wgs)
            (uint32_t)nonUniformThreads.depth,  // IR3_DP_CS(base_group_z): exact threads_per_grid.z (0 => nwg*wgs)
            sgSize, // IR3_DP_CS(subgroup_size) = dp_base + 7
            (uint32_t)threadsPerThreadgroup.width,
            (uint32_t)threadsPerThreadgroup.height,
            (uint32_t)threadsPerThreadgroup.depth,
            sgShift, // IR3_DP_CS(subgroup_id_shift) = dp_base + 11
            0u, 0u, 0u, 0u,
        };
        const uint32_t availVec4 = (_pipeline->_constlenVec4s > dpVec4)
            ? (_pipeline->_constlenVec4s - dpVec4)
            : 4u;
        const uint32_t sendVec4 = (availVec4 < 4u) ? availVec4 : 4u;
        if (sendVec4 > 0u) {
            const int32_t dprc = nm_v2_batch_set_graphics_constants(
                _cmdBuf->_batch, 5u /* SB6_CS_SHADER */,
                dpVec4, reinterpret_cast<const uint8_t *>(dpWords),
                sendVec4 * 16u);
            if (dprc != NM_V2_OK) {
                @synchronized(_cmdBuf) {
                    if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(dprc, @"compute driver params upload failed");
                }
                return;
            }
        }
    }

    const uint8_t *dispatchPushConsts = _pipeline->_hasBindingReflection ? nullptr : pushConsts;
    const uint32_t dispatchPushConstBytes = _pipeline->_hasBindingReflection ? 0u : pushConstBytes;
    if (indirectBuf) {
        // #237.1 + A-P0.5: _wgoffsetConstid is in scalar dword units (like dpVec4 = _wgoffsetConstid / 4u above),
        // while pm4-a740 CP_LOAD_STATE6_FRAG(SS6_INDIRECT) takes dst_off in vec4 units!
        const uint32_t numWgConstVec4 =
            (_pipeline->_wgoffsetConstid != 0xFCu) ? (_pipeline->_wgoffsetConstid / 4u) : 0xFCu;
        const uint64_t indVa = indirectBuf->_res.gpu_va + (uint64_t)indirectOffset;
        const uint64_t indRem = (uint64_t)(indirectBuf->_length - indirectOffset);
        NmV2ResourceInfo scratchRes{};
        if (numWgConstVec4 != 0xFCu && (((indVa & 15ULL) != 0ULL) || indRem < 16ULL)) {
            NMV2TransientBO *scratchBo = nm_v2_alloc_transient_bo_ex(
                _cmdBuf->_device, NM_RES_BUFFER, nullptr, 0, 64u, NO);
            if (!scratchBo) {
                @synchronized(_cmdBuf) {
                    _cmdBuf->_error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate 16B indirect CS scratch BO");
                }
                return;
            }
            [_cmdBuf->_retainedObjects addObject:scratchBo];
            scratchRes = scratchBo->_res;
        }
        const int32_t irc = nm_v2_batch_dispatch_compute_indirect_ex2(
            _cmdBuf->_batch,
            indirectBuf->_res.token_id, indirectBuf->_res.token_generation,
            indirectBuf->_res.token_kind, indirectBuf->_res.token_flags,
            (uint64_t)indirectOffset,
            (uint32_t)threadsPerThreadgroup.width,
            (uint32_t)threadsPerThreadgroup.height,
            (uint32_t)threadsPerThreadgroup.depth,
            numWgConstVec4,
            ids, gens, kinds, offsets, slots, boundIsWrite, boundCount,
            dispatchPushConsts, dispatchPushConstBytes,
            scratchRes.token_id, scratchRes.token_generation,
            scratchRes.token_kind, scratchRes.token_flags, 0ULL);
        if (irc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(irc, @"nm_v2_batch_dispatch_compute_indirect_ex2 failed");
            }
            return;
        }
    } else {
        const int32_t drc = nm_v2_batch_dispatch_compute_ex(
            _cmdBuf->_batch,
            (uint32_t)threadgroupsPerGrid.width,
            (uint32_t)threadgroupsPerGrid.height,
            (uint32_t)threadgroupsPerGrid.depth,
            (uint32_t)threadsPerThreadgroup.width,
            (uint32_t)threadsPerThreadgroup.height,
            (uint32_t)threadsPerThreadgroup.depth,
            ids, gens, kinds, offsets, slots, boundIsWrite, boundCount,
            dispatchPushConsts, dispatchPushConstBytes);
        if (drc != NM_V2_OK) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(drc, @"nm_v2_batch_dispatch_compute_ex failed");
            }
            return;
        }
    }
    _cmdBuf->_diagDispatchCount += 1u;
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [self _dispatchInternalWithGrid:threadgroupsPerGrid
                  nonUniformThreads:MTLSizeMake(0, 0, 0)
                     indirectBuffer:nil
                     indirectOffset:0
              threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (threadsPerGrid.width == 0 || threadsPerGrid.height == 0 || threadsPerGrid.depth == 0 ||
        threadsPerThreadgroup.width == 0 || threadsPerThreadgroup.height == 0 ||
        threadsPerThreadgroup.depth == 0) {
        return;
    }
    const MTLSize groups = MTLSizeMake(
        (threadsPerGrid.width + threadsPerThreadgroup.width - 1u) / threadsPerThreadgroup.width,
        (threadsPerGrid.height + threadsPerThreadgroup.height - 1u) / threadsPerThreadgroup.height,
        (threadsPerGrid.depth + threadsPerThreadgroup.depth - 1u) / threadsPerThreadgroup.depth);
    [self _dispatchInternalWithGrid:groups
                  nonUniformThreads:threadsPerGrid
                     indirectBuffer:nil
                     indirectOffset:0
              threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (![indirectBuffer isKindOfClass:[NMV2Buffer class]]) {
        if (_cmdBuf) {
            @synchronized(_cmdBuf) {
                _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                                @"indirectBuffer is not a NativeAdrenoMetalV2 buffer");
            }
        }
        return;
    }
    [self _dispatchInternalWithGrid:MTLSizeMake(0, 0, 0)
                  nonUniformThreads:MTLSizeMake(0, 0, 0)
                     indirectBuffer:(NMV2Buffer *)indirectBuffer
                     indirectOffset:indirectBufferOffset
              threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)updateFence:(id<MTLFence>)fence {
    if (![fence isKindOfClass:[NMV2Fence class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    [_cmdBuf->_retainedObjects addObject:fence];
    nm_v2_batch_fence_sync(_cmdBuf->_batch, 1u);
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)waitForFence:(id<MTLFence>)fence {
    if (![fence isKindOfClass:[NMV2Fence class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    [_cmdBuf->_retainedObjects addObject:fence];
    nm_v2_batch_fence_sync(_cmdBuf->_batch, 0u);
    _cmdBuf->_hasGpuCommands = YES;
}
@end

@implementation NMV2RenderCommandEncoder
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalRenderCommandEncoder"; }
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (NSUInteger)tileWidth { return 32; }
- (NSUInteger)tileHeight { return 32; }
- (BOOL)isMemorylessRender { return NO; }
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet> __nonnull [__nonnull])residencySets count:(NSUInteger)count {
    (void)residencySets; (void)count;
}
- (void)setFragmentTexture:(id<MTLTexture>)texture
            atTextureIndex:(NSUInteger)textureIndex
              samplerState:(id<MTLSamplerState>)sampler
            atSamplerIndex:(NSUInteger)samplerIndex {
    [self setFragmentTexture:texture atIndex:textureIndex];
    [self setFragmentSamplerState:sampler atIndex:samplerIndex];
}
- (void)setDepthClipModeSPI:(NSUInteger)mode {
    [self setDepthClipMode:(MTLDepthClipMode)mode];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    if (_ended) return;
    const uint32_t mapped = (fillMode == MTLTriangleFillModeLines) ? 1u : 0u;
    if (_fillMode != mapped) {
        _fillMode = mapped;
        if (_pipeline) _pipelineStateDirty = YES;
    }
}
- (void)setTriangleFrontFillMode:(MTLTriangleFillMode)frontFillMode backFillMode:(MTLTriangleFillMode)backFillMode {
    (void)backFillMode;
    [self setTriangleFillMode:frontFillMode];
}
- (void)setLineWidth:(float)width { (void)width; }
- (void)setPointSize:(float)size { (void)size; }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    (void)mode; (void)offset;
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setVertexSamplerState:sampler atIndex:index];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      lodBias:(float)lodBias
                      atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp; (void)lodBias;
    [self setVertexSamplerState:sampler atIndex:index];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                  lodMinClamps:(const float [__nonnull])lodMinClamps
                  lodMaxClamps:(const float [__nonnull])lodMaxClamps
                     withRange:(NSRange)range {
    (void)lodMinClamps; (void)lodMaxClamps;
    [self setVertexSamplerStates:samplers withRange:range];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler
                    lodMinClamp:(float)lodMinClamp
                    lodMaxClamp:(float)lodMaxClamp
                        atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp;
    [self setFragmentSamplerState:sampler atIndex:index];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler
                    lodMinClamp:(float)lodMinClamp
                    lodMaxClamp:(float)lodMaxClamp
                        lodBias:(float)lodBias
                        atIndex:(NSUInteger)index {
    (void)lodMinClamp; (void)lodMaxClamp; (void)lodBias;
    [self setFragmentSamplerState:sampler atIndex:index];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                    lodMinClamps:(const float [__nonnull])lodMinClamps
                    lodMaxClamps:(const float [__nonnull])lodMaxClamps
                       withRange:(NSRange)range {
    (void)lodMinClamps; (void)lodMaxClamps;
    [self setFragmentSamplerStates:samplers withRange:range];
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeAction; (void)colorAttachmentIndex;
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeActionOptions; (void)colorAttachmentIndex;
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setStencilStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)scope; (void)after; (void)before;
    if (!_ended && _cmdBuf && _cmdBuf->_batch) {
        const int32_t rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1u, 1u);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"render memoryBarrier failed"];
            return;
        }
        _cmdBuf->_hasGpuCommands = YES;
    }
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __nonnull [__nonnull])resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before {
    (void)resources; (void)count;
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:after beforeStages:before];
}
- (void)textureBarrier {
    [self memoryBarrierWithScope:MTLBarrierScopeRenderTargets
                     afterStages:MTLRenderStageFragment
                    beforeStages:MTLRenderStageFragment];
}
- (void)useResourceGroup:(id)group usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    if (![group isKindOfClass:[NMV2ResourceGroup class]]) return;
    NMV2ResourceGroup *rg = (NMV2ResourceGroup *)group;
    for (id res in rg->_resources) {
        [self useResource:res usage:usage stages:stages];
    }
}
- (void)enableNullBufferBinds:(BOOL)enable { (void)enable; }
- (void)addSplitHandler:(id)handler { (void)handler; }
- (void)setDepthCleared {}
- (void)setStencilCleared {}
- (void)setPrimitiveRestartEnabled:(BOOL)enabled { (void)enabled; }
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index { (void)enabled; (void)index; }
- (void)setProvokingVertexMode:(NSUInteger)mode { (void)mode; }
- (void)setViewportTransformEnabled:(BOOL)enabled { (void)enabled; }
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings {
    (void)count; (void)viewMappings;
}
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value { (void)mode; (void)value; }
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index stages:(MTLRenderStages)stages {
    (void)buffer; (void)index; (void)stages;
}

- (void)_recordError:(int32_t)code message:(NSString *)msg {
    nm_v2_diag_logf("render encoder err=%d msg=%s", code, msg.UTF8String ?: "");
    if (_cmdBuf) {
        @synchronized(_cmdBuf) {
            if (!_cmdBuf->_error) {
                _cmdBuf->_error = nm_make_error(code, msg);
            }
        }
    }
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    if (![pipelineState isKindOfClass:[NMV2RenderPipelineState class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"invalid render pipeline state"];
        return;
    }
    NMV2RenderPipelineState *pso = (NMV2RenderPipelineState *)pipelineState;
    if (pso->_vsRes.token_id == 0 || pso->_fsRes.token_id == 0) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"render pipeline lacks compiled VS/FS IR3 shader BOs"];
        return;
    }
    _pipeline = pso;
    [_cmdBuf->_retainedObjects addObject:pso];
    _pipelineStateDirty = YES;
    if (pso->_vertexAttrCount > 0) {
        _vertexBuffersDirty = YES;
    }
}

- (void)_flushViewportsAndScissors {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    const uint32_t vpCount = (_viewportCount > 0 && _viewportCount <= kNMV2MaxViewports) ? _viewportCount : 1u;
    const uint32_t scCount = (_scissorCount > 0 && _scissorCount <= kNMV2MaxViewports) ? _scissorCount : 1u;
    const uint32_t count = (vpCount >= scCount) ? vpCount : scCount;
    NmV2ViewportScissorEntry entries[kNMV2MaxViewports]{};
    for (uint32_t i = 0; i < count; ++i) {
        const MTLViewport &vp = _viewports[(i < vpCount) ? i : (vpCount - 1u)];
        const MTLScissorRect &sc = _scissors[(i < scCount) ? i : (scCount - 1u)];
        entries[i].origin_x = (float)vp.originX;
        entries[i].origin_y = (float)vp.originY;
        entries[i].width = (float)vp.width;
        entries[i].height = (float)vp.height;
        entries[i].znear = (float)vp.znear;
        entries[i].zfar = (float)vp.zfar;
        entries[i].scissor_x = (uint32_t)sc.x;
        entries[i].scissor_y = (uint32_t)sc.y;
        entries[i].scissor_w = (uint32_t)sc.width;
        entries[i].scissor_h = (uint32_t)sc.height;
        entries[i].viewport_index = i;
        entries[i].reserved = 0u;
    }
    const int32_t rc = nm_v2_batch_set_viewports_scissors(_cmdBuf->_batch, entries, count);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setViewports/setScissorRects failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)setViewport:(MTLViewport)viewport {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    _viewports[0] = viewport;
    _viewportCount = 1u;
    [self _flushViewportsAndScissors];
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    if (!viewports || count == 0 || count > kNMV2MaxViewports) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"setViewports:count: requires count in 1..16"];
        return;
    }
    for (NSUInteger i = 0; i < count; ++i) {
        _viewports[i] = viewports[i];
    }
    _viewportCount = (uint32_t)count;
    [self _flushViewportsAndScissors];
}

- (void)setScissorRect:(MTLScissorRect)rect {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    _scissors[0] = rect;
    _scissorCount = 1u;
    [self _flushViewportsAndScissors];
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    if (!scissorRects || count == 0 || count > kNMV2MaxViewports) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"setScissorRects:count: requires count in 1..16"];
        return;
    }
    for (NSUInteger i = 0; i < count; ++i) {
        _scissors[i] = scissorRects[i];
    }
    _scissorCount = (uint32_t)count;
    [self _flushViewportsAndScissors];
}

- (void)setCullMode:(MTLCullMode)cullMode {
    if (_ended) return;
    const uint32_t mapped = nm_v2_map_cull_mode(cullMode);
    if (_cullMode != mapped) {
        _cullMode = mapped;
        if (_pipeline) _pipelineStateDirty = YES;
    }
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    if (_ended) return;
    const uint32_t cw = (frontFacingWinding == MTLWindingClockwise) ? 1u : 0u;
    if (_frontFacingCw != cw) {
        _frontFacingCw = cw;
        if (_pipeline) _pipelineStateDirty = YES;
    }
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    if (_ended) return;
    _depthBias = depthBias;
    _depthSlopeScale = slopeScale;
    _depthBiasClamp = clamp;
    _depthBiasDirty = YES;
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    if (_ended) return;
    _depthClipClamp = (depthClipMode == MTLDepthClipModeClamp) ? 1u : 0u;
    _depthBiasDirty = YES;
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    if (_ended) return;
    if (!depthStencilState) {
        _depthStencil = nil;
        _depthStencilDirty = YES;
        return;
    }
    if (![depthStencilState isKindOfClass:[NMV2DepthStencilState class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"invalid depth-stencil state"];
        return;
    }
    _depthStencil = (NMV2DepthStencilState *)depthStencilState;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:_depthStencil];
    _depthStencilDirty = YES;
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    if (_ended) return;
    _stencilFrontRef = (uint8_t)(referenceValue & 0xFFu);
    _stencilBackRef = (uint8_t)(referenceValue & 0xFFu);
    _depthStencilDirty = YES;
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue {
    if (_ended) return;
    _stencilFrontRef = (uint8_t)(frontReferenceValue & 0xFFu);
    _stencilBackRef = (uint8_t)(backReferenceValue & 0xFFu);
    _depthStencilDirty = YES;
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    const int32_t rc = nm_v2_batch_set_blend_color(_cmdBuf->_batch, red, green, blue, alpha);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"setBlendColor failed"];
    }
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxComputeBufferSlots) return;
    _vertexTransientBuffers[index] = nil;
    if (!buffer) {
        _vertexBuffers[index] = nil;
        _vertexOffsets[index] = 0;
        _vertexSizes[index] = 0;
        _vertexBuffersDirty = YES;
        _bindlessDirty = YES;
        return;
    }
    if (![buffer isKindOfClass:[NMV2Buffer class]]) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (offset > b->_length) return;
    _vertexBuffers[index] = b;
    _vertexOffsets[index] = (uint64_t)offset;
    _vertexSizes[index] = (uint64_t)(b->_length - offset);
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:b];
    _vertexBuffersDirty = YES;
    _bindlessDirty = YES;
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxComputeBufferSlots) return;
    NMV2Buffer *b = _vertexBuffers[index];
    if (b && offset <= b->_length) {
        _vertexOffsets[index] = (uint64_t)offset;
        _vertexSizes[index] = (uint64_t)(b->_length - offset);
        _vertexBuffersDirty = YES;
        _bindlessDirty = YES;
    }
}

- (void)setVertexBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
                 offsets:(const NSUInteger [__nonnull])offsets
               withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexBuffer:(buffers ? buffers[i] : nil)
                       offset:(offsets ? offsets[i] : 0)
                      atIndex:(range.location + i)];
    }
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch || index >= kNMV2MaxComputeBufferSlots) return;
    _vertexBuffers[index] = nil;
    _vertexTransientBuffers[index] = nil;
    _vertexOffsets[index] = 0;
    _vertexSizes[index] = 0;
    if (!bytes || length == 0) {
        _vertexBuffersDirty = YES;
        _bindlessDirty = YES;
        return;
    }
    if (length > 4096) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"setVertexBytes exceeds 4096-byte Metal limit"];
        return;
    }
    // Sub-allocate into CB linear data arena so multiple setVertexBytes indices NEVER clobber
    // and desktop frames avoid per-draw BO_ALLOC/BO_MAP/BO_FREE churn (#199.4 + Phase 5).
    const size_t allocLen = ((size_t)length + 63u) & ~63u;
    uint64_t sliceOff = 0ULL;
    NMV2TransientBO *tbo = [_cmdBuf _allocDataArenaSlice:bytes
                                                 byteLen:(size_t)length
                                              allocBytes:allocLen
                                               outOffset:&sliceOff];
    if (!tbo) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"setVertexBytes transient arena alloc failed"];
        return;
    }
    _vertexTransientBuffers[index] = tbo;
    _vertexOffsets[index] = sliceOff;
    _vertexSizes[index] = (uint64_t)length;
    _vertexBuffersDirty = YES;
    _bindlessDirty = YES;
}

- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxTextureSlots) return;
    if (!texture) {
        _vertexTextures[index] = nil;
        _bindlessDirty = YES;
        return;
    }
    if (![texture isKindOfClass:[NMV2Texture class]]) return;
    NMV2Texture *t = (NMV2Texture *)texture;
    _vertexTextures[index] = t;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:t];
    _bindlessDirty = YES;
}

- (void)setVertexTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxSamplerSlots) return;
    if (!sampler) {
        _vertexSamplers[index] = nil;
        _bindlessDirty = YES;
        return;
    }
    if (![sampler isKindOfClass:[NMV2SamplerState class]]) return;
    NMV2SamplerState *s = (NMV2SamplerState *)sampler;
    _vertexSamplers[index] = s;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:s];
    _bindlessDirty = YES;
}

- (void)setVertexSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setVertexVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable
                        atBufferIndex:(NSUInteger)bufferIndex {
    if (_ended || bufferIndex >= kNMV2MaxComputeBufferSlots) return;
    if (!functionTable) {
        _vertexVFTs[bufferIndex] = nil;
        return;
    }
    if (![functionTable isKindOfClass:[NMV2VisibleFunctionTable class]]) return;
    _vertexVFTs[bufferIndex] = (NMV2VisibleFunctionTable *)functionTable;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:functionTable];
}

- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable [__nonnull])functionTables
                       withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVertexVisibleFunctionTable:(functionTables ? functionTables[i] : nil)
                              atBufferIndex:(range.location + i)];
    }
}

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxComputeBufferSlots) return;
    _fragmentTransientBuffers[index] = nil;
    if (!buffer) {
        _fragmentBuffers[index] = nil;
        _fragmentOffsets[index] = 0;
        _fragmentSizes[index] = 0;
        _bindlessDirty = YES;
        return;
    }
    if (![buffer isKindOfClass:[NMV2Buffer class]]) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    if (offset > b->_length) return;
    _fragmentBuffers[index] = b;
    _fragmentOffsets[index] = (uint64_t)offset;
    _fragmentSizes[index] = (uint64_t)(b->_length - offset);
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:b];
    _bindlessDirty = YES;
}

- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxComputeBufferSlots) return;
    NMV2Buffer *b = _fragmentBuffers[index];
    if (b && offset <= b->_length) {
        _fragmentOffsets[index] = (uint64_t)offset;
        _fragmentSizes[index] = (uint64_t)(b->_length - offset);
        _bindlessDirty = YES;
    }
}

- (void)setFragmentBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
                   offsets:(const NSUInteger [__nonnull])offsets
                 withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentBuffer:(buffers ? buffers[i] : nil)
                         offset:(offsets ? offsets[i] : 0)
                        atIndex:(range.location + i)];
    }
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch || index >= kNMV2MaxComputeBufferSlots) return;
    _fragmentBuffers[index] = nil;
    _fragmentTransientBuffers[index] = nil;
    _fragmentOffsets[index] = 0;
    _fragmentSizes[index] = 0;
    if (!bytes || length == 0) {
        _bindlessDirty = YES;
        return;
    }
    if (length > 4096) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"setFragmentBytes exceeds 4096-byte Metal limit"];
        return;
    }
    // Sub-allocate into CB linear data arena so multiple setFragmentBytes indices NEVER clobber
    // and desktop frames avoid per-draw BO_ALLOC/BO_MAP/BO_FREE churn (#199.4 + Phase 5).
    const size_t allocLen = ((size_t)length + 63u) & ~63u;
    uint64_t sliceOff = 0ULL;
    NMV2TransientBO *tbo = [_cmdBuf _allocDataArenaSlice:bytes
                                                 byteLen:(size_t)length
                                              allocBytes:allocLen
                                               outOffset:&sliceOff];
    if (!tbo) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"setFragmentBytes transient arena alloc failed"];
        return;
    }
    _fragmentTransientBuffers[index] = tbo;
    _fragmentOffsets[index] = sliceOff;
    _fragmentSizes[index] = (uint64_t)length;
    _bindlessDirty = YES;
}

- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxTextureSlots) return;
    if (!texture) {
        _fragmentTextures[index] = nil;
        _bindlessDirty = YES;
        return;
    }
    if (![texture isKindOfClass:[NMV2Texture class]]) return;
    NMV2Texture *t = (NMV2Texture *)texture;
    _fragmentTextures[index] = t;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:t];
    _bindlessDirty = YES;
}

- (void)setFragmentTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_ended || index >= kNMV2MaxSamplerSlots) return;
    if (!sampler) {
        _fragmentSamplers[index] = nil;
        _bindlessDirty = YES;
        return;
    }
    if (![sampler isKindOfClass:[NMV2SamplerState class]]) return;
    NMV2SamplerState *s = (NMV2SamplerState *)sampler;
    _fragmentSamplers[index] = s;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:s];
    _bindlessDirty = YES;
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setFragmentVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable
                          atBufferIndex:(NSUInteger)bufferIndex {
    if (_ended || bufferIndex >= kNMV2MaxComputeBufferSlots) return;
    if (!functionTable) {
        _fragmentVFTs[bufferIndex] = nil;
        return;
    }
    if (![functionTable isKindOfClass:[NMV2VisibleFunctionTable class]]) return;
    _fragmentVFTs[bufferIndex] = (NMV2VisibleFunctionTable *)functionTable;
    if (_cmdBuf) [_cmdBuf->_retainedObjects addObject:functionTable];
}

- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable [__nonnull])functionTables
                         withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFragmentVisibleFunctionTable:(functionTables ? functionTables[i] : nil)
                                atBufferIndex:(range.location + i)];
    }
}

- (BOOL)_flushDrawState {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return NO;
    if (!_pipeline || _pipeline->_vsRes.token_id == 0 || _pipeline->_fsRes.token_id == 0) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED
                   message:@"draw issued without valid compiled render pipeline state"];
        return NO;
    }

    if (_pipelineStateDirty) {
        NmV2RenderPipelineDesc d = _pipeline->_descTemplate;
        d.cull_mode = _cullMode;
        d.front_facing_cw = _frontFacingCw;
        if (_pipeline->_vsPvtMemBO) [_cmdBuf->_retainedObjects addObject:_pipeline->_vsPvtMemBO];
        if (_pipeline->_fsPvtMemBO) [_cmdBuf->_retainedObjects addObject:_pipeline->_fsPvtMemBO];
        const NmV2ResourceInfo vsPvt = _pipeline->_vsPvtMemBO ? _pipeline->_vsPvtMemBO->_res : NmV2ResourceInfo{};
        const NmV2ResourceInfo fsPvt = _pipeline->_fsPvtMemBO ? _pipeline->_fsPvtMemBO->_res : NmV2ResourceInfo{};
        const int32_t rc = nm_v2_batch_bind_render_pipeline_full_ext2(
            _cmdBuf->_batch, &d,
            _pipeline->_hasMrtExt ? &_pipeline->_mrtExt : nullptr,
            _pipeline->_hasLinkageExt ? &_pipeline->_linkageExt : nullptr,
            _pipeline->_hasExt2 ? &_pipeline->_ext2 : nullptr,
            vsPvt.token_id, vsPvt.token_generation, vsPvt.token_kind, vsPvt.token_flags,
            fsPvt.token_id, fsPvt.token_generation, fsPvt.token_kind, fsPvt.token_flags,
            _fillMode);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_bind_render_pipeline_full_ext2 failed"];
            return NO;
        }
        if (_pipeline->_fsPrefetch.count > 0 || _pipeline->_fsPrefetch.end_of_quad != 0) {
            const int32_t prc = nm_v2_batch_set_fs_prefetch(_cmdBuf->_batch, &_pipeline->_fsPrefetch);
            if (prc != NM_V2_OK) {
                [self _recordError:prc message:@"nm_v2_batch_set_fs_prefetch failed"];
                return NO;
            }
        }
        if (_pipeline->_vsConstsUboIdx >= 0 && _pipeline->_vsConstantDataSize > 0) {
            const int32_t urc = nm_v2_batch_set_shader_ubo(
                _cmdBuf->_batch, 0u /* SB6_VS_SHADER */, (uint32_t)_pipeline->_vsConstsUboIdx,
                _pipeline->_vsRes.token_id, _pipeline->_vsRes.token_generation,
                _pipeline->_vsRes.token_kind, _pipeline->_vsRes.token_flags,
                (uint64_t)_pipeline->_vsConstantDataOffset, (uint64_t)_pipeline->_vsConstantDataSize);
            if (urc != NM_V2_OK) {
                [self _recordError:urc message:@"VS embedded constant-data UBO bind failed"];
                return NO;
            }
        }
        if (_pipeline->_fsConstsUboIdx >= 0 && _pipeline->_fsConstantDataSize > 0) {
            const int32_t urc = nm_v2_batch_set_shader_ubo(
                _cmdBuf->_batch, 4u /* SB6_FS_SHADER */, (uint32_t)_pipeline->_fsConstsUboIdx,
                _pipeline->_fsRes.token_id, _pipeline->_fsRes.token_generation,
                _pipeline->_fsRes.token_kind, _pipeline->_fsRes.token_flags,
                (uint64_t)_pipeline->_fsConstantDataOffset, (uint64_t)_pipeline->_fsConstantDataSize);
            if (urc != NM_V2_OK) {
                [self _recordError:urc message:@"FS embedded constant-data UBO bind failed"];
                return NO;
            }
        }
        if (_pipeline->_vsImmWords.length > 0) {
            const int32_t irc = nm_v2_batch_set_graphics_constants(
                _cmdBuf->_batch, 0u, _pipeline->_vsImmConstOffsetVec4,
                (const uint8_t *)_pipeline->_vsImmWords.bytes,
                (uint32_t)_pipeline->_vsImmWords.length);
            if (irc != NM_V2_OK) {
                [self _recordError:irc message:@"VS immediate constants upload failed"];
                return NO;
            }
        }
        if (_pipeline->_fsImmWords.length > 0) {
            const int32_t irc = nm_v2_batch_set_graphics_constants(
                _cmdBuf->_batch, 4u, _pipeline->_fsImmConstOffsetVec4,
                (const uint8_t *)_pipeline->_fsImmWords.bytes,
                (uint32_t)_pipeline->_fsImmWords.length);
            if (irc != NM_V2_OK) {
                [self _recordError:irc message:@"FS immediate constants upload failed"];
                return NO;
            }
        }
        _pipelineStateDirty = NO;
        _bindlessDirty = YES;
        if (_depthBias != 0.0f || _depthSlopeScale != 0.0f || _depthClipClamp != 0u) {
            _depthBiasDirty = YES;
        }
    }

    if (_depthBiasDirty) {
        uint32_t dbFlags = NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE;
        if (_depthBias != 0.0f || _depthSlopeScale != 0.0f) {
            dbFlags |= NM_DEPTH_BIAS_FLAG_POLY_OFFSET_EN;
        }
        const int32_t rc = nm_v2_batch_set_depth_bias(
            _cmdBuf->_batch, _depthBias, _depthSlopeScale, _depthBiasClamp,
            _depthClipClamp, dbFlags);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_set_depth_bias failed"];
            return NO;
        }
        _depthBiasDirty = NO;
    }

    if (_depthStencilDirty) {
        const uint32_t dt = _depthStencil ? _depthStencil->_depthTestEnable : 0u;
        const uint32_t dw = _depthStencil ? _depthStencil->_depthWriteEnable : 0u;
        const uint32_t df = _depthStencil ? _depthStencil->_depthCompareFunc : NM_COMPARE_ALWAYS;
        const uint32_t se = _depthStencil ? _depthStencil->_stencilEnable : 0u;
        const uint32_t sfw = _depthStencil ? _depthStencil->_stencilFrontWord : 0u;
        const uint32_t sbw = _depthStencil ? _depthStencil->_stencilBackWord : 0u;
        const uint8_t sfrm = _depthStencil ? _depthStencil->_stencilFrontReadMask : 0xFFu;
        const uint8_t sbrm = _depthStencil ? _depthStencil->_stencilBackReadMask : 0xFFu;
        const uint8_t sfwm = _depthStencil ? _depthStencil->_stencilFrontWriteMask : 0xFFu;
        const uint8_t sbwm = _depthStencil ? _depthStencil->_stencilBackWriteMask : 0xFFu;
        const int32_t rc = nm_v2_batch_set_depth_stencil_ex(
            _cmdBuf->_batch, dt, dw, df, se, sfw, sbw,
            sfrm, sbrm, sfwm, sbwm, _stencilFrontRef, _stencilBackRef);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_set_depth_stencil_ex failed"];
            return NO;
        }
        _depthStencilDirty = NO;
    }

    if (_bindlessDirty) {
        auto emitStageBindless = [&](uint32_t bindlessSlot,
                                     BOOL usesArgbuf,
                                     BOOL hasRefl,
                                     uint32_t uboMask,
                                     uint32_t rwBufMask,
                                     uint64_t rwTexLo,
                                     uint64_t rwTexHi,
                                     NMV2Buffer *const *bufs,
                                     NMV2TransientBO *__strong *tbufs,
                                     uint64_t *offs,
                                     const uint64_t *szs,
                                     NMV2Buffer *const *fallbackBufs,
                                     NMV2TransientBO *__strong *fallbackTbufs,
                                     uint64_t *fallbackOffs,
                                     const uint64_t *fallbackSzs,
                                     NMV2Texture *const *texs,
                                     NMV2Texture *const *fallbackTexs,
                                     NMV2SamplerState *const *samps,
                                     NMV2SamplerState *const *fallbackSamps,
                                     const NMV2InlineSamplerSlot *inlineSamps,
                                     uint32_t inlineSampCount,
                                     uint32_t fbFetchMask) -> BOOL {
            const size_t poolBytes = usesArgbuf
                ? (size_t)NM_A740_BINDLESS_ARGBUF_TABLE_BYTES
                : (size_t)NM_A740_BINDLESS_TABLE_BYTES;
            uint64_t descPoolOff = 0ULL;
            NMV2TransientBO *descPool = [_cmdBuf _allocDescArenaSliceBytes:poolBytes outOffset:&descPoolOff];
            if (!descPool || !descPool->_res.cpu_ptr) {
                [self _recordError:NM_V2_ERR_BACKEND message:@"failed to allocate graphics bindless pool"];
                return NO;
            }
            uint8_t *poolBase = (uint8_t *)descPool->_res.cpu_ptr + descPoolOff;
            auto slotPtr = [&](uint32_t slot) -> uint32_t * {
                return reinterpret_cast<uint32_t *>(poolBase + (size_t)slot * NM_A740_BINDLESS_DESC_BYTES);
            };

            std::vector<uint64_t> refIds;
            std::vector<uint32_t> refGens;
            std::vector<uint16_t> refKinds;
            std::vector<uint16_t> refFlags;
            std::vector<uint8_t> refWrites;
            auto pushRef = [&](const NmV2ResourceInfo &r, uint8_t isWrite) {
                if (r.token_id == 0) return;
                refIds.push_back(r.token_id);
                refGens.push_back(r.token_generation);
                refKinds.push_back(r.token_kind);
                refFlags.push_back(r.token_flags);
                refWrites.push_back(isWrite);
            };

            for (uint32_t slot = 0; slot < kNMV2MaxComputeBufferSlots; ++slot) {
                uint64_t va = 0;
                uint64_t sz = 0;
                NMV2Buffer *chosenBuf = nil;
                uint64_t chosenOff = 0;
                NmV2ResourceInfo chosenResVal{};
                BOOL hasChosenRes = NO;
                BOOL isTransient = NO;
                BOOL usedFallbackTbuf = NO;
                NMV2TransientBO *chosenTbuf = nil;
                if (bufs && bufs[slot] && bufs[slot]->_res.gpu_va != 0) {
                    chosenBuf = bufs[slot];
                    chosenOff = offs[slot];
                    va = chosenBuf->_res.gpu_va + chosenOff;
                    sz = szs[slot] ? szs[slot] : (chosenBuf->_length - chosenOff);
                    chosenResVal = chosenBuf->_res;
                    hasChosenRes = YES;
                } else if (tbufs && tbufs[slot] && tbufs[slot]->_res.gpu_va != 0) {
                    chosenTbuf = tbufs[slot];
                    chosenOff = offs ? offs[slot] : 0ULL;
                    va = chosenTbuf->_res.gpu_va + chosenOff;
                    sz = szs[slot] ? szs[slot] : (chosenTbuf->_res.size_bytes - chosenOff);
                    chosenResVal = chosenTbuf->_res;
                    hasChosenRes = YES;
                    isTransient = YES;
                } else if (fallbackBufs && fallbackBufs[slot] && fallbackBufs[slot]->_res.gpu_va != 0) {
                    chosenBuf = fallbackBufs[slot];
                    chosenOff = fallbackOffs[slot];
                    va = chosenBuf->_res.gpu_va + chosenOff;
                    sz = fallbackSzs[slot] ? fallbackSzs[slot] : (chosenBuf->_length - chosenOff);
                    chosenResVal = chosenBuf->_res;
                    hasChosenRes = YES;
                } else if (fallbackTbufs && fallbackTbufs[slot] && fallbackTbufs[slot]->_res.gpu_va != 0) {
                    chosenTbuf = fallbackTbufs[slot];
                    chosenOff = fallbackOffs ? fallbackOffs[slot] : 0ULL;
                    va = chosenTbuf->_res.gpu_va + chosenOff;
                    sz = fallbackSzs[slot] ? fallbackSzs[slot] : (chosenTbuf->_res.size_bytes - chosenOff);
                    chosenResVal = chosenTbuf->_res;
                    hasChosenRes = YES;
                    isTransient = YES;
                    usedFallbackTbuf = YES;
                }
                if (va != 0 && sz > 0) {
                    const BOOL isUbo = (uboMask & (1u << slot)) != 0u;
                    const uint8_t slotIsWrite = isUbo
                        ? 0u
                        : ((!hasRefl || (rwBufMask & (1u << slot))) ? 1u : 0u);
                    if (isTransient && slotIsWrite != 0u && chosenTbuf) {
                        if (!chosenTbuf->_isStandaloneWritable) {
                            if (sz > (uint64_t)(SIZE_MAX - 63u)) {
                                [self _recordError:NM_V2_ERR_INVALID_ARG
                                           message:@"graphics writable setBytes size overflow"];
                                return NO;
                            }
                            const size_t copyLen = (size_t)sz;
                            const size_t allocLen = (copyLen + 63u) & ~((size_t)63u);
                            const void *srcPtr = (chosenTbuf->_res.cpu_ptr &&
                                                  chosenOff + copyLen <= chosenTbuf->_res.size_bytes)
                                ? ((const uint8_t *)chosenTbuf->_res.cpu_ptr + chosenOff)
                                : nullptr;
                            NMV2TransientBO *rwBo = nm_v2_alloc_transient_bo_ex(
                                _cmdBuf->_device, NM_RES_BUFFER, srcPtr, copyLen, allocLen ? allocLen : 64u, NO);
                            if (!rwBo || rwBo->_res.token_id == 0 || rwBo->_res.gpu_va == 0ULL) {
                                [self _recordError:NM_V2_ERR_BACKEND
                                           message:@"graphics writable setBytes staging BO alloc failed"];
                                return NO;
                            }
                            rwBo->_isStandaloneWritable = YES;
                            @synchronized(_cmdBuf) {
                                [_cmdBuf->_retainedObjects addObject:rwBo];
                            }
                            if (usedFallbackTbuf) {
                                fallbackTbufs[slot] = rwBo;
                                if (fallbackOffs) fallbackOffs[slot] = 0ULL;
                                if (fallbackTbufs == _vertexTransientBuffers) _vertexBuffersDirty = YES;
                            } else {
                                tbufs[slot] = rwBo;
                                if (offs) offs[slot] = 0ULL;
                                if (tbufs == _vertexTransientBuffers) _vertexBuffersDirty = YES;
                            }
                            chosenTbuf = rwBo;
                            chosenOff = 0ULL;
                        }
                        chosenResVal = chosenTbuf->_res;
                        va = chosenTbuf->_res.gpu_va + chosenOff;
                    }
                    const NmEmitStatus pst = (isUbo && chosenBuf)
                        ? nm_v2_pack_ubo_or_stage(_cmdBuf->_device, _cmdBuf, chosenBuf, chosenOff, sz,
                                                  slotPtr(NM_A740_SLOT_BUFFER_BASE + slot), &chosenResVal,
                                                  nullptr, YES)
                        : (isUbo
                            ? nm_a740_pack_ubo_descriptor(va, sz, slotPtr(NM_A740_SLOT_BUFFER_BASE + slot))
                            : nm_a740_pack_buffer_descriptor(va, sz, slotPtr(NM_A740_SLOT_BUFFER_BASE + slot)));
                    if (pst != NM_EMIT_OK) {
                        [self _recordError:NM_V2_ERR_INVALID_ARG
                                   message:[NSString stringWithFormat:@"graphics set %u buffer slot %u descriptor pack failed (status=%d, va=0x%llx, sz=%llu)",
                                                                      bindlessSlot, slot, (int)pst, (unsigned long long)va, (unsigned long long)sz]];
                        return NO;
                    }
                    if (hasChosenRes) {
                        pushRef(chosenResVal, slotIsWrite);
                    }
                }
            }
            for (uint32_t t = 0; t < kNMV2MaxTextureSlots; ++t) {
                NMV2Texture *tex = (texs && texs[t]) ? texs[t] : ((fallbackTexs && fallbackTexs[t]) ? fallbackTexs[t] : nil);
                if (tex) {
                    if (![tex _packA740Descriptor:slotPtr(NM_A740_SLOT_TEXTURE_BASE + t)]) {
                        // Log clearly without aborting unrelated draws if a stale/unused slot fails pack
                        // (e.g. non-64B-stride IOSurface bound on an unreferenced slot).
                        nm_v2_diag_logf("graphics set %u texture slot %u descriptor pack failed fmt=%u %lux%lu stride=%lu layer=%u",
                                        bindlessSlot, t, (unsigned)tex->_nmPixelFormat,
                                        (unsigned long)tex->_desc.width, (unsigned long)tex->_desc.height,
                                        (unsigned long)tex->_bytesPerRow, (unsigned)tex->_layerSizeBytes);
                    }
                    const BOOL texWritable = hasRefl
                        ? ((t < 64u) ? ((rwTexLo & (1ULL << t)) != 0ULL)
                                     : ((rwTexHi & (1ULL << (t - 64u))) != 0ULL))
                        : ((tex->_desc.usage & MTLTextureUsageShaderWrite) != 0);
                    const uint8_t tw = texWritable ? 1u : 0u;
                    pushRef(tex->_res, tw);
                    if (tex->_plane1Res.token_id != 0) pushRef(tex->_plane1Res, tw);
                }
            }
            for (uint32_t s = 0; s < kNMV2MaxSamplerSlots; ++s) {
                NMV2SamplerState *samp = (samps && samps[s]) ? samps[s] : ((fallbackSamps && fallbackSamps[s]) ? fallbackSamps[s] : nil);
                if (samp) {
                    memcpy(slotPtr(NM_A740_SLOT_SAMPLER_BASE + s), samp->_a740Descriptor,
                           NM_A740_BINDLESS_DESC_BYTES);
                }
            }
            for (uint32_t i = 0; i < inlineSampCount && i < kNMV2MaxInlineSamplers; ++i) {
                const NMV2InlineSamplerSlot &is = inlineSamps[i];
                if (is.slot >= NM_A740_SLOT_INLINE_SAMP_BASE &&
                    is.slot < NM_A740_SLOT_INLINE_SAMP_BASE + NM_A740_SLOT_INLINE_SAMP_MAX) {
                    memcpy(slotPtr(is.slot), is.dwords, NM_A740_BINDLESS_DESC_BYTES);
                }
            }
            // Layer 2/7 GMEM: ONLY bind/ref _colorAttachments[0..7] into FB fetch slots 192..199 when
            // the fragment shader genuinely declares [[color(i)]] framebuffer fetch.
            for (uint32_t mi = 0; mi < 8u; ++mi) {
                if (_colorAttachments[mi] && (fbFetchMask & (1u << mi)) != 0u) {
                    if (![_colorAttachments[mi] _packA740Descriptor:slotPtr(NM_A740_SLOT_FB_FETCH_BASE + mi)]) {
                        [self _recordError:NM_V2_ERR_INVALID_ARG
                                   message:[NSString stringWithFormat:@"graphics FB-fetch color[%u] descriptor pack failed", mi]];
                        return NO;
                    }
                    pushRef(_colorAttachments[mi]->_res, 0u);
                }
            }

            const int32_t brc = nm_v2_batch_set_graphics_bindless_at(
                _cmdBuf->_batch, bindlessSlot, descPool->_res.token_id, descPool->_res.token_generation,
                descPool->_res.token_kind, descPool->_res.token_flags,
                descPoolOff, (uint64_t)poolBytes,
                refIds.empty() ? nullptr : refIds.data(),
                refGens.empty() ? nullptr : refGens.data(),
                refKinds.empty() ? nullptr : refKinds.data(),
                refFlags.empty() ? nullptr : refFlags.data(),
                refWrites.empty() ? nullptr : refWrites.data(),
                (uint32_t)refIds.size());
            if (brc != NM_V2_OK) {
                [self _recordError:brc message:@"nm_v2_batch_set_graphics_bindless_at failed"];
                return NO;
            }
            return YES;
        };

        if (_pipeline->_fsUsesDescSet1) {
            // Phase 3 Layer 8A: Full VS/FS bindless isolation:
            //   desc_set=0 (SP_GFX_BINDLESS_BASE[0]) = Vertex stage ONLY
            //   desc_set=1 (SP_GFX_BINDLESS_BASE[1]) = Fragment stage ONLY (+ FB fetch)
            if (!emitStageBindless(0u, _pipeline->_vsUsesArgbufSlots, _pipeline->_vsHasBindingReflection,
                                   _pipeline->_vsUboSlotMask, _pipeline->_vsRwBufSlotMask,
                                   _pipeline->_vsRwTexSlotMaskLo, _pipeline->_vsRwTexSlotMaskHi,
                                   _vertexBuffers, _vertexTransientBuffers, _vertexOffsets, _vertexSizes,
                                   nullptr, nullptr, nullptr, nullptr,
                                   _vertexTextures, nullptr,
                                   _vertexSamplers, nullptr,
                                   _pipeline->_vsInlineSamplers, _pipeline->_vsInlineSamplerCount,
                                   0u)) {
                return NO;
            }
            if (!emitStageBindless(1u, _pipeline->_fsUsesArgbufSlots, _pipeline->_fsHasBindingReflection,
                                   _pipeline->_fsUboSlotMask, _pipeline->_fsRwBufSlotMask,
                                   _pipeline->_fsRwTexSlotMaskLo, _pipeline->_fsRwTexSlotMaskHi,
                                   _fragmentBuffers, _fragmentTransientBuffers, _fragmentOffsets, _fragmentSizes,
                                   nullptr, nullptr, nullptr, nullptr,
                                   _fragmentTextures, nullptr,
                                   _fragmentSamplers, nullptr,
                                   _pipeline->_fsInlineSamplers, _pipeline->_fsInlineSamplerCount,
                                   _pipeline->_fsFbFetchMask)) {
                return NO;
            }
        } else {
            // Legacy/synthetic non-AIR fallback: unified desc_set=0 merging FS over VS.
            if (!emitStageBindless(0u, _pipeline->_usesArgbufSlots, _pipeline->_hasBindingReflection,
                                   _pipeline->_uboSlotMask, _pipeline->_rwBufSlotMask,
                                   _pipeline->_rwTexSlotMaskLo, _pipeline->_rwTexSlotMaskHi,
                                   _fragmentBuffers, _fragmentTransientBuffers, _fragmentOffsets, _fragmentSizes,
                                   _vertexBuffers, _vertexTransientBuffers, _vertexOffsets, _vertexSizes,
                                   _fragmentTextures, _vertexTextures,
                                   _fragmentSamplers, _vertexSamplers,
                                   _pipeline->_inlineSamplers, _pipeline->_inlineSamplerCount,
                                   _pipeline->_fsFbFetchMask)) {
                return NO;
            }
        }
        _bindlessDirty = NO;
    }

    // Emit VFD vertex buffers AFTER bindless so any writable setVertexBytes: slot promoted from
    // the RO data arena into a standalone writable BO is bound with its updated BO & offset!
    if (_vertexBuffersDirty && _pipeline->_vertexAttrCount > 0 && _pipeline->_vertexBindingCount > 0) {
        NmV2VertexBindingDesc bindings[kNMV2MaxVertexBindings]{};
        uint64_t bindingSizes[kNMV2MaxVertexBindings]{};
        for (uint32_t i = 0; i < _pipeline->_vertexBindingCount; ++i) {
            const uint32_t slot = _pipeline->_vertexBindingSlotMap[i];
            NMV2Buffer *buf = (slot < kNMV2MaxComputeBufferSlots) ? _vertexBuffers[slot] : nil;
            NMV2TransientBO *tbuf =
                (!buf && slot < kNMV2MaxComputeBufferSlots) ? _vertexTransientBuffers[slot] : nil;
            const NmV2ResourceInfo *res = buf ? &buf->_res : (tbuf ? &tbuf->_res : nullptr);
            if (!res || res->token_id == 0) {
                [self _recordError:NM_V2_ERR_INVALID_ARG
                           message:@"required vertex buffer slot is unbound before draw"];
                return NO;
            }
            bindings[i].token_id = res->token_id;
            bindings[i].token_generation = res->token_generation;
            bindings[i].token_kind = res->token_kind;
            bindings[i].token_flags = res->token_flags;
            bindings[i].offset = (buf || tbuf) ? _vertexOffsets[slot] : 0u;
            bindings[i].stride = _pipeline->_vertexBindingStrides[i];
            bindings[i].per_instance = _pipeline->_vertexBindingPerInstance[i];
            bindingSizes[i] = _vertexSizes[slot];
        }
        const int32_t rc = nm_v2_batch_set_vertex_buffers_ex(
            _cmdBuf->_batch, bindings, bindingSizes, _pipeline->_vertexBindingCount,
            _pipeline->_vertexAttrs, _pipeline->_vertexAttrCount);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_set_vertex_buffers_ex failed"];
            return NO;
        }
        _vertexBuffersDirty = NO;
    }
    // #354 #5: When the fragment shader uses framebuffer fetch [[color(i)]] and earlier draws have
    // already rendered into the pass attachments, flush CCU color + invalidate UCHE before reading.
    if (_pipeline->_fsFbFetchMask != 0u && _hasDrawnInPass) {
        const int32_t fbrc = nm_v2_batch_barrier(_cmdBuf->_batch, 1u, 1u);
        if (fbrc != NM_V2_OK) {
            [self _recordError:fbrc message:@"framebuffer fetch coherency barrier failed"];
            return NO;
        }
    }
    return YES;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (vertexCount == 0 || instanceCount == 0) return;
    if (![self _flushDrawState]) return;
    uint32_t pt = NM_PRIM_TRIANGLE_LIST;
    if (!nm_v2_map_prim_type(primitiveType, &pt)) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"unsupported MTLPrimitiveType"];
        return;
    }
    const int32_t rc = nm_v2_batch_draw_primitives(
        _cmdBuf->_batch, pt,
        (uint32_t)vertexStart, (uint32_t)vertexCount,
        (uint32_t)instanceCount, (uint32_t)baseInstance);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"nm_v2_batch_draw_primitives failed"];
        return;
    }
    _hasDrawnInPass = YES;
    _cmdBuf->_diagDrawCount += 1u;
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount
            baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:1
            baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (indexCount == 0 || instanceCount == 0) return;
    if (![self _flushDrawState]) return;
    if (![indexBuffer isKindOfClass:[NMV2Buffer class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indexBuffer is not a NativeAdrenoMetalV2 buffer"];
        return;
    }
    NMV2Buffer *ib = (NMV2Buffer *)indexBuffer;
    const uint32_t it = (indexType == MTLIndexTypeUInt32) ? NM_INDEX_TYPE_UINT32 : NM_INDEX_TYPE_UINT16;
    const uint64_t elemBytes = (it == NM_INDEX_TYPE_UINT32) ? 4ULL : 2ULL;
    // Pass D2 P2: Check alignment and multiplication overflow on direct indexed draw!
    if ((indexBufferOffset & (elemBytes - 1ULL)) != 0ULL ||
        (uint64_t)indexCount > (UINT64_MAX / elemBytes)) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indexBuffer offset misaligned or indexCount overflow"];
        return;
    }
    const uint64_t reqBytes = (uint64_t)indexCount * elemBytes;
    if (ib->_res.token_id == 0 || indexBufferOffset > ib->_length ||
        reqBytes > (uint64_t)(ib->_length - indexBufferOffset)) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indexBuffer range out of bounds"];
        return;
    }
    uint32_t pt = NM_PRIM_TRIANGLE_LIST;
    if (!nm_v2_map_prim_type(primitiveType, &pt)) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"unsupported MTLPrimitiveType"];
        return;
    }
    [_cmdBuf->_retainedObjects addObject:ib];
    const int32_t rc = nm_v2_batch_draw_indexed_primitives(
        _cmdBuf->_batch, pt,
        ib->_res.token_id, ib->_res.token_generation, ib->_res.token_kind, ib->_res.token_flags,
        (uint64_t)indexBufferOffset, it,
        (uint32_t)indexCount, (uint32_t)instanceCount,
        (int32_t)baseVertex, (uint32_t)baseInstance);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"nm_v2_batch_draw_indexed_primitives failed"];
        return;
    }
    _hasDrawnInPass = YES;
    _cmdBuf->_diagDrawCount += 1u;
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:instanceCount
                     baseVertex:0
                   baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:1
                     baseVertex:0
                   baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (![self _flushDrawState]) return;
    if (![indirectBuffer isKindOfClass:[NMV2Buffer class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indirectBuffer is not a NativeAdrenoMetalV2 buffer"];
        return;
    }
    NMV2Buffer *ind = (NMV2Buffer *)indirectBuffer;
    if (ind->_res.token_id == 0 || (indirectBufferOffset & 3u) != 0 ||
        indirectBufferOffset > ind->_length || 16u > ind->_length - indirectBufferOffset) {
        [self _recordError:NM_V2_ERR_INVALID_ARG
                   message:@"drawPrimitives indirectBuffer misaligned or out of bounds (requires 4B-aligned 16B)"];
        return;
    }
    uint32_t pt = NM_PRIM_TRIANGLE_LIST;
    if (!nm_v2_map_prim_type(primitiveType, &pt)) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"unsupported MTLPrimitiveType"];
        return;
    }
    [_cmdBuf->_retainedObjects addObject:ind];
    const int32_t rc = nm_v2_batch_draw_primitives_indirect(
        _cmdBuf->_batch, pt,
        ind->_res.token_id, ind->_res.token_generation, ind->_res.token_kind, ind->_res.token_flags,
        (uint64_t)indirectBufferOffset, 1u, 16u);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"nm_v2_batch_draw_primitives_indirect failed"];
        return;
    }
    _hasDrawnInPass = YES;
    _cmdBuf->_diagDrawCount += 1u;
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (![self _flushDrawState]) return;
    if (![indexBuffer isKindOfClass:[NMV2Buffer class]] ||
        ![indirectBuffer isKindOfClass:[NMV2Buffer class]]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG
                   message:@"indexBuffer or indirectBuffer is not a NativeAdrenoMetalV2 buffer"];
        return;
    }
    NMV2Buffer *ib = (NMV2Buffer *)indexBuffer;
    NMV2Buffer *ind = (NMV2Buffer *)indirectBuffer;
    const uint32_t it = (indexType == MTLIndexTypeUInt32) ? NM_INDEX_TYPE_UINT32 : NM_INDEX_TYPE_UINT16;
    const uint64_t idxAlignMask = (it == NM_INDEX_TYPE_UINT32) ? 3ULL : 1ULL;
    if (ib->_res.token_id == 0 || (indexBufferOffset & idxAlignMask) != 0 ||
        indexBufferOffset >= ib->_length) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indirect draw indexBuffer misaligned or out of bounds"];
        return;
    }
    if (ind->_res.token_id == 0 || (indirectBufferOffset & 3u) != 0 ||
        indirectBufferOffset > ind->_length || 20u > ind->_length - indirectBufferOffset) {
        [self _recordError:NM_V2_ERR_INVALID_ARG
                   message:@"drawIndexedPrimitives indirectBuffer misaligned or out of bounds (requires 4B-aligned 20B)"];
        return;
    }
    uint32_t pt = NM_PRIM_TRIANGLE_LIST;
    if (!nm_v2_map_prim_type(primitiveType, &pt)) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"unsupported MTLPrimitiveType"];
        return;
    }
    [_cmdBuf->_retainedObjects addObject:ib];
    [_cmdBuf->_retainedObjects addObject:ind];
    const int32_t rc = nm_v2_batch_draw_indexed_primitives_indirect(
        _cmdBuf->_batch, pt,
        ib->_res.token_id, ib->_res.token_generation, ib->_res.token_kind, ib->_res.token_flags,
        (uint64_t)indexBufferOffset, it,
        ind->_res.token_id, ind->_res.token_generation, ind->_res.token_kind, ind->_res.token_flags,
        (uint64_t)indirectBufferOffset, 1u, 20u);
    if (rc != NM_V2_OK) {
        [self _recordError:rc message:@"nm_v2_batch_draw_indexed_primitives_indirect failed"];
        return;
    }
    _hasDrawnInPass = YES;
    _cmdBuf->_diagDrawCount += 1u;
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    if (_ended || !_cmdBuf || !_cmdBuf->_batch || !resource) return;
    const uint32_t isWrite = (usage & MTLResourceUsageWrite) ? 1u : 0u;
    if ([resource isKindOfClass:[NMV2Buffer class]]) {
        NMV2Buffer *b = (NMV2Buffer *)resource;
        if (b->_res.token_id != 0) {
            nm_v2_batch_use_resource(_cmdBuf->_batch, b->_res.token_id, b->_res.token_generation,
                                     b->_res.token_kind, b->_res.token_flags, isWrite);
            [_cmdBuf->_retainedObjects addObject:b];
        }
    } else if ([resource isKindOfClass:[NMV2Texture class]]) {
        NMV2Texture *t = (NMV2Texture *)resource;
        if (t->_res.token_id != 0) {
            const int32_t rc = nm_v2_batch_use_resource(
                _cmdBuf->_batch, t->_res.token_id, t->_res.token_generation,
                t->_res.token_kind, t->_res.token_flags, isWrite);
            if (rc != NM_V2_OK) {
                @synchronized(_cmdBuf) {
                    if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(rc, @"compute useResource texture failed");
                }
            }
            if (t->_plane1Res.token_id != 0) {
                const int32_t p1rc = nm_v2_batch_use_resource(
                    _cmdBuf->_batch, t->_plane1Res.token_id, t->_plane1Res.token_generation,
                    t->_plane1Res.token_kind, t->_plane1Res.token_flags, isWrite);
                if (p1rc != NM_V2_OK) {
                    @synchronized(_cmdBuf) {
                        if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(p1rc, @"compute useResource YCbCr plane1 failed");
                    }
                }
            }
            [_cmdBuf->_retainedObjects addObject:t];
        }
    }
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    [self useResource:resource usage:usage stages:(MTLRenderStageVertex | MTLRenderStageFragment)];
}
- (void)useResources:(const id<MTLResource> __nonnull [__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
              stages:(MTLRenderStages)stages {
    for (NSUInteger i = 0; i < count; ++i) {
        [self useResource:(resources ? resources[i] : nil) usage:usage stages:stages];
    }
}
- (void)useResources:(const id<MTLResource> __nonnull [__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    [self useResources:resources count:count usage:usage
                stages:(MTLRenderStageVertex | MTLRenderStageFragment)];
}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {
    (void)stages;
    if (_ended || !_cmdBuf || !_cmdBuf->_batch || ![heap isKindOfClass:[NMV2Heap class]]) return;
    NMV2Heap *h = (NMV2Heap *)heap;
    if (h->_res.token_id != 0) {
        const int32_t rc = nm_v2_batch_use_resource(
            _cmdBuf->_batch, h->_res.token_id, h->_res.token_generation,
            h->_res.token_kind, h->_res.token_flags, 1u);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"render useHeap failed"];
            return;
        }
        [_cmdBuf->_retainedObjects addObject:h];
    }
}
- (void)useHeap:(id<MTLHeap>)heap {
    [self useHeap:heap stages:(MTLRenderStageVertex | MTLRenderStageFragment)];
}
- (void)useHeaps:(const id<MTLHeap> __nonnull [__nonnull])heaps
           count:(NSUInteger)count
          stages:(MTLRenderStages)stages {
    for (NSUInteger i = 0; i < count; ++i) {
        [self useHeap:(heaps ? heaps[i] : nil) stages:stages];
    }
}
- (void)useHeaps:(const id<MTLHeap> __nonnull [__nonnull])heaps count:(NSUInteger)count {
    [self useHeaps:heaps count:count stages:(MTLRenderStageVertex | MTLRenderStageFragment)];
}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {
    (void)stages;
    if (_ended || ![fence isKindOfClass:[NMV2Fence class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    [_cmdBuf->_retainedObjects addObject:fence];
    nm_v2_batch_fence_sync(_cmdBuf->_batch, 1u);
    _cmdBuf->_hasGpuCommands = YES;
}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {
    (void)stages;
    if (_ended || ![fence isKindOfClass:[NMV2Fence class]] || !_cmdBuf || !_cmdBuf->_batch) return;
    [_cmdBuf->_retainedObjects addObject:fence];
    nm_v2_batch_fence_sync(_cmdBuf->_batch, 0u);
    _cmdBuf->_hasGpuCommands = YES;
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
        _vertexTransientBuffers[i] = nil;
        _fragmentTransientBuffers[i] = nil;
    }
    if (_cmdBuf && _cmdBuf->_batch) {
        const int32_t rc = nm_v2_batch_end_render_pass(_cmdBuf->_batch);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"nm_v2_batch_end_render_pass failed"];
        }
    }
}

- (void)dealloc {
    if (!_ended) {
        [self endEncoding];
    }
}
@end

// ============================================================================
// Dynamic _MTLDevice Subclass Methods (WindowServer / CoreAnimation / MPS SPIs)
// ============================================================================
static BOOL nm_v2_resolve_iogpu_instance_method(id cls, SEL, SEL selector) {
    return nm_v2_resolve_ref_instance_method((Class)cls, selector, "IOGPUMetalDevice");
}

@implementation NMV2DeviceMethods

- (BOOL)respondsToSelector:(SEL)selector {
    if (selector == sel_registerName("targetDeviceInfo")) return NO;
    Class superCls = class_getSuperclass(object_getClass(self));
    struct objc_super sup = { self, superCls };
    return ((BOOL (*)(struct objc_super *, SEL, SEL))objc_msgSendSuper)(
        &sup, @selector(respondsToSelector:), selector);
}

- (io_service_t)acceleratorPort {
    NMV2DeviceState *st = nm_v2_state(self);
    return st ? st->_acceleratorPort : 0;
}
- (void)_setAcceleratorService:(id)service {
    NMV2DeviceState *st = nm_v2_state(self);
    if (st) st->_acceleratorService = service;
}
- (void)_setDeviceWrapper:(id)wrapper {
    NMV2DeviceState *st = nm_v2_state(self);
    if (st) st->_deviceWrapper = wrapper;
}
- (id)_deviceWrapper {
    NMV2DeviceState *st = nm_v2_state(self);
    id w = st ? st->_deviceWrapper : nil;
    return w ? w : self;
}

- (NSString *)name { return @"Qualcomm Adreno 740 (NativeMetal V2)"; }
- (uint64_t)registryID {
    NMV2DeviceState *st = nm_v2_state(self);
    return st ? st->_registryID : 0x43050a01ULL;
}
- (BOOL)isBuiltIn { return YES; }
- (BOOL)isSystemDefaultDevice { return YES; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)supportPriorityBand { return NO; }
- (BOOL)supportsBackgroundAppRole { return NO; }
- (BOOL)isSlotted { return NO; }
- (BOOL)supportsResourceDetachBacking { return NO; }
- (BOOL)supportsVertexAmplification { return NO; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count { return count == 1; }
- (uint64_t)maxTransferRate { return 0; }
- (uint64_t)location { return 0; }
- (uint64_t)locationNumber { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 1; }
- (uint64_t)dedicatedMemorySize { return 0; }
- (uint32_t)hwResourcePoolCount { return 0; }
- (uint64_t)cmdBufArgsSize { return 48; }
// Report MTLFeatureProfileMac2 (10002) + vendor metadata so Apple's _MTLDevice
// MTLCompilerService XPC compiles live MSL -> AIR bitcode cleanly without m2v (#197).
- (uint64_t)featureProfile { return 10002; }
- (NSString *)productName { return @"Qualcomm Adreno 740"; }
- (NSString *)vendorName { return @"Qualcomm"; }
- (NSString *)familyName { return @"Adreno740"; }
- (BOOL)supportsFeatureSet:(NSUInteger)featureSet {
    return (featureSet >= 10000 && featureSet <= 10005);
}
- (BOOL)deviceSupportsFeatureSet:(NSUInteger)featureSet {
    return [self supportsFeatureSet:featureSet];
}
- (BOOL)deviceOrFeatureProfileSupportsFeatureSet:(NSUInteger)featureSet {
    return [self supportsFeatureSet:featureSet];
}
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount {
    return [self supportsTextureSampleCount:sampleCount];
}
- (BOOL)supportsPrimitiveType:(MTLPrimitiveType)primitiveType {
    return (primitiveType <= MTLPrimitiveTypeTriangleStrip);
}
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint {
    (void)samplingPoint;
    return NO;
}
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount {
    (void)layerCount;
    return NO;
}
- (void)getDefaultSamplePositions:(MTLSamplePosition *)positions count:(NSUInteger)count {
    if (!positions || count == 0) return;
    if (count == 1) {
        positions[0] = MTLSamplePositionMake(0.5f, 0.5f);
    } else if (count == 2) {
        positions[0] = MTLSamplePositionMake(0.75f, 0.75f);
        positions[1] = MTLSamplePositionMake(0.25f, 0.25f);
    } else if (count == 4) {
        positions[0] = MTLSamplePositionMake(0.375f, 0.125f);
        positions[1] = MTLSamplePositionMake(0.875f, 0.375f);
        positions[2] = MTLSamplePositionMake(0.125f, 0.625f);
        positions[3] = MTLSamplePositionMake(0.625f, 0.875f);
    } else {
        for (NSUInteger i = 0; i < count; ++i) {
            positions[i] = MTLSamplePositionMake(0.5f, 0.5f);
        }
    }
}
- (void)sampleTimestamps:(MTLTimestamp *)cpuTimestamp gpuTimestamp:(MTLTimestamp *)gpuTimestamp {
    const uint64_t ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (cpuTimestamp) *cpuTimestamp = (MTLTimestamp)ns;
    if (gpuTimestamp) *gpuTimestamp = (MTLTimestamp)ns;
}
// CRITICAL non-zero linear/IOSurface alignment SPIs: SkyLight/QuartzCore/CoreImage divide by
// iosurfaceReadOnlyTextureAlignmentBytes (0 causes SIGFPE crash).
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 64; }
- (NSUInteger)linearTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 64; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return 4096; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }
- (NSUInteger)minLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
- (NSUInteger)minLinearTextureBaseAddressAlignmentForDescriptor:(MTLTextureDescriptor *)desc {
    (void)desc;
    return 64;
}
- (NSUInteger)minLinearTexturePitchAlignmentForDescriptor:(MTLTextureDescriptor *)desc
                                         mustMatchExactly:(NSUInteger *)mustMatchExactly {
    (void)desc;
    if (mustMatchExactly) *mustMatchExactly = 0;
    return 64;
}
// Explicit A740 hardware limits & honest capabilities (Contract 7).
- (NSUInteger)maxColorAttachments { return 8; }
- (NSUInteger)maxVertexBuffers { return kNMV2MaxComputeBufferSlots; }
- (NSUInteger)maxFragmentBuffers { return kNMV2MaxComputeBufferSlots; }
- (NSUInteger)maxComputeBuffers { return kNMV2MaxComputeBufferSlots; }
- (NSUInteger)maxVertexTextures { return kNMV2MaxTextureSlots; }
- (NSUInteger)maxFragmentTextures { return kNMV2MaxTextureSlots; }
- (NSUInteger)maxComputeTextures { return kNMV2MaxTextureSlots; }
- (NSUInteger)maxVertexSamplers { return kNMV2MaxSamplerSlots; }
- (NSUInteger)maxFragmentSamplers { return kNMV2MaxSamplerSlots; }
- (NSUInteger)maxComputeSamplers { return kNMV2MaxSamplerSlots; }
- (NSUInteger)maxVertexInlineDataSize { return 4096; }
- (NSUInteger)maxFragmentInlineDataSize { return 4096; }
- (NSUInteger)maxComputeInlineDataSize { return 4096; }
- (NSUInteger)maxVertexAttributes { return kNMV2MaxVertexAttrs; }
- (NSUInteger)maxInterpolants { return 32; }
- (NSUInteger)maxInterpolatedComponents { return 128; }
- (NSUInteger)maxViewportCount { return kNMV2MaxViewports; }
- (NSUInteger)maxTextureWidth1D { return 16384; }
- (NSUInteger)maxTextureWidth2D { return 16384; }
- (NSUInteger)maxTextureHeight2D { return 16384; }
- (NSUInteger)maxTextureDimensionCube { return 16384; }
- (NSUInteger)maxTextureWidth3D { return 2048; }
- (NSUInteger)maxTextureHeight3D { return 2048; }
- (NSUInteger)maxTextureDepth3D { return 2048; }
- (NSUInteger)maxTextureLayers { return 2048; }
- (NSUInteger)maxTextureBufferWidth { return 65536; }
- (NSUInteger)maxTotalComputeThreadsPerThreadgroup { return 1024; }
- (NSUInteger)maxComputeThreadgroupMemory { return 32768; }
- (NSUInteger)maxComputeThreadgroupMemoryAlignmentBytes { return 16; }
- (NSUInteger)maxConstantBufferArguments { return kNMV2MaxComputeBufferSlots; }
- (NSUInteger)maxFunctionConstantIndices { return 65536; }
- (NSUInteger)maxVertexAmplificationCount { return 1; }
- (NSUInteger)maxVertexAmplificationFactor { return 1; }
- (NSUInteger)maxTessellationFactor { return 0; }
- (NSUInteger)maxCustomSamplePositions { return 0; }
- (float)maxLineWidth { return 1.0f; }
- (float)maxPointSize { return 511.0f; }
- (NSUInteger)commandQueueLimit { return 64; }
- (NSUInteger)currentCommandQueueCount { return 1; }
- (NSInteger)defaultTextureWriteRoundingMode { return 0; }
- (NSUInteger)bufferRobustnessSupport { return 0; }
- (NSUInteger)sparseTexturesSupport { return 0; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier1; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)supportsPullModelInterpolation { return NO; }
- (BOOL)supportsDynamicLibraries { return NO; }
- (BOOL)supportsRenderDynamicLibraries { return NO; }
- (BOOL)supportsRaytracing { return NO; }
- (BOOL)supportsRaytracingFromRender { return NO; }
- (BOOL)supportsFunctionPointers { return NO; }
- (BOOL)supportsFunctionPointersFromRender { return NO; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)isFloat32FilteringSupported { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)isMsaa32bSupported { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsBCTextureCompression { return NO; }
- (BOOL)isBCTextureCompressionSupported { return NO; }
- (BOOL)supportsASTCTextureCompression { return NO; }
- (BOOL)isASTCPixelFormatsSupported { return NO; }
- (BOOL)supportsMeshShaders { return NO; }
- (BOOL)supportsTileShaders { return NO; }
- (BOOL)supportsImageBlocks { return NO; }
- (BOOL)supportsProgrammableBlending { return NO; }
// Contract 7 honest reporting (Stage B Run #8): RenderBox checks isFramebufferReadSupported to set
// bit 0x4000 in its UInt4 FC and drop MTLTextureUsageShaderRead; since framebuffer fetch bindings
// (slots 192..199) are not wired yet, report NO so RenderBox uses standard texture sampling cleanly!
- (BOOL)isFramebufferReadSupported { return NO; }
// Contract 7 honest reporting (Stage B Run #7): Adreno 740 Sysmem fallback requires DDR backing,
// so we do not claim zero-DDR Apple-TBDR memoryless render targets (matches Mac2 GPUs &
// isMemorylessRender == NO, prevents SkyLight MetalContext::StartComposite AddMemorylessTarget
// from allocating 50 MiB RGBA16F MRT1 targets per composite and shrinking GMEM tile area 3x).
// Explicit MTLStorageModeMemoryless textures remain fully supported if requested directly.
- (BOOL)supportsMemorylessRenderTargets { return NO; }
- (BOOL)supportsPlacementHeaps { return YES; }
- (BOOL)isPlacementHeapSupported { return YES; }
- (BOOL)supportsResourceHeaps { return YES; }
- (BOOL)supportsSharedStorageHeapResources { return YES; }
- (BOOL)supportsSharedStorageTextures { return YES; }
- (BOOL)supportsRenderToLinearTextures { return YES; }
- (BOOL)supportsLinearTextureFromSharedBuffer { return YES; }
- (BOOL)supportsLinearTexture2DArray { return YES; }
- (BOOL)supports2DLinearTexArraySPI { return YES; }
- (BOOL)supportsTextureSwizzle { return YES; }
- (BOOL)supportsSRGBwrites { return YES; }
- (BOOL)supportsBGR10A2 { return YES; }
- (BOOL)supportsNonUniformThreadgroupSize { return YES; }
- (BOOL)supportsBaseVertexInstanceDrawing { return YES; }
- (BOOL)supportsIndirectDrawAndDispatch { return YES; }
- (BOOL)supportsDepthClipMode { return YES; }
- (BOOL)supportsSamplerCompareFunction { return YES; }
- (BOOL)supportsBlackOrWhiteSamplerBorderColors { return YES; }
- (BOOL)supportsReadWriteBufferArguments { return YES; }
- (BOOL)supportsReadWriteTextureArguments { return YES; }
- (BOOL)supportsReadWriteTextureArgumentsTier2 { return YES; }
- (BOOL)supportsFragmentBufferWrites { return YES; }
- (BOOL)supportsRenderMemoryBarrier { return YES; }
- (BOOL)supportsComputeMemoryBarrier { return YES; }
- (BOOL)supportsConcurrentComputeDispatch { return YES; }
- (BOOL)supportsCombinedMSAAStoreAndResolveAction { return YES; }
- (BOOL)supportsViewportAndScissorArray { return YES; }
- (BOOL)supportsArrayOfTextures { return YES; }
- (BOOL)supportsArrayOfSamplers { return YES; }
- (BOOL)supportsArgumentBuffers { return YES; }
- (BOOL)supportsArgumentBuffersTier2 { return NO; }
- (BOOL)supportsNativeHardwareFP16 { return YES; }
- (BOOL)supportsSIMDGroup { return YES; }
- (BOOL)supportsSIMDShufflesAndBroadcast { return YES; }
- (BOOL)supportsSIMDReduction { return YES; }
- (BOOL)supportsQuadGroup { return YES; }
- (BOOL)supportsQuadShufflesAndBroadcast { return YES; }
- (BOOL)supportsQuadReduction { return YES; }
- (BOOL)supportsInt64 { return YES; }
- (BOOL)supportsYCBCRFormats { return YES; }
- (BOOL)supportsBufferWithIOSurface { return YES; }
- (BOOL)supportsBinaryArchives { return NO; }
- (BOOL)supportsPipelineLibraries { return NO; }
- (BOOL)supportsLargeFramebufferConfigs { return YES; }
- (BOOL)isLargeMRTSupported { return YES; }
- (BOOL)supportsRenderPassWithoutRenderTarget { return NO; }
- (BOOL)supportsLayeredRendering { return YES; }
- (BOOL)supportsFragmentOnlyEncoders { return NO; }
- (BOOL)supportsDepthBoundsTesting { return NO; }
- (BOOL)supportsSparseTextures { return NO; }
- (BOOL)supportsSparseHeaps { return NO; }
- (BOOL)supportsVariableRateRasterization { return NO; }
- (BOOL)areWritableHeapsEnabled { return NO; }
- (BOOL)areGPUAssertionsEnabled { return NO; }
- (BOOL)metalAssertionsEnabled { return NO; }
- (BOOL)requiresBFloat16Emulation { return YES; }
- (BOOL)requiresMeshShaderEmulation { return NO; }
- (BOOL)requiresRaytracingEmulation { return NO; }
- (BOOL)supportsMTL4CommandQueue { return NO; }
- (BOOL)supportsMTL4CommandAllocator { return NO; }
- (BOOL)supportsMTL4Compiler { return NO; }
- (BOOL)supportsMTL4ComputeCommandEncoder { return NO; }
- (BOOL)supportsMTL4RenderCommandEncoder { return NO; }
- (BOOL)supportsMTL4Counters { return NO; }
- (BOOL)supportsTensors { return NO; }
- (void)unloadShaderCaches {}
- (void)kickCleanupQueue {}
- (void)updateGPUSelectionProperties {}
- (void)updateResourcePoolPurgeability {}
- (void)periodicUpdateResourcePoolPurgeability {}
- (void)cancelPeriodicUpdateResourcePoolPurgeability {}

- (NSUInteger)gpuCoreCount {
    NMV2DeviceState *st = nm_v2_state(self);
    return (st && st->_devInfo.gpu_core_count) ? st->_devInfo.gpu_core_count : 8;
}
- (uint64_t)recommendedMaxWorkingSetSize {
    return (NSProcessInfo.processInfo.physicalMemory / 3) * 2;
}
- (uint64_t)sharedMemorySize {
    return (NSProcessInfo.processInfo.physicalMemory / 3) * 2;
}
- (NSUInteger)currentAllocatedSize {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) return 0;
    NmV2MemoryStats ms{};
    if (nm_v2_device_memory_stats(st->_dev, &ms) != NM_V2_OK) return 0;
    return (NSUInteger)ms.allocated_bytes;
}
- (NSDictionary<NSString *, NSNumber *> *)nmTelemetrySnapshot {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) return @{};
    NmV2TelemetrySnapshot snap{};
    if (nm_v2_device_get_telemetry(st->_dev, &snap) != NM_V2_OK) return @{};
    return @{
        @"gmem_pass_count": @(snap.gmem_pass_count),
        @"sysmem_pass_count": @(snap.sysmem_pass_count),
        @"ubwc_alloc_count": @(snap.ubwc_alloc_count),
        @"linear_alloc_count": @(snap.linear_alloc_count),
        @"tiled_alloc_count": @(snap.tiled_alloc_count),
        @"ubwc_pass_count": @(snap.ubwc_pass_count),
        @"cache_clean_calls": @(snap.cache_clean_calls),
        @"cache_clean_bytes": @(snap.cache_clean_bytes),
        @"cache_invalidate_calls": @(snap.cache_invalidate_calls),
        @"cache_invalidate_bytes": @(snap.cache_invalidate_bytes),
        @"submit_count": @(snap.submit_count),
        @"completed_count": @(snap.completed_count),
        @"last_submit_ns": @(snap.last_submit_ns),
        @"last_complete_ns": @(snap.last_complete_ns),
        @"allocated_bytes": @(snap.allocated_bytes),
        @"resident_bytes": @(snap.resident_bytes),
        @"inflight_bytes": @(snap.inflight_bytes),
        @"gmem_fused_pass_count": @(snap.gmem_fused_pass_count),
        @"active_resources": @(snap.active_resources),
        @"inflight_batches": @(snap.inflight_batches),
    };
}
- (void)nmResetTelemetry {
    NMV2DeviceState *st = nm_v2_state(self);
    if (st && st->_dev) {
        nm_v2_device_reset_telemetry(st->_dev);
    }
}
- (NSUInteger)maxBufferLength {
    NMV2DeviceState *st = nm_v2_state(self);
    return (st && st->_devInfo.max_bo_bytes)
        ? (NSUInteger)st->_devInfo.max_bo_bytes
        : (512u * 1024u * 1024u);
}
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    switch (gpuFamily) {
        case MTLGPUFamilyCommon1:
        case MTLGPUFamilyCommon2:
        case MTLGPUFamilyCommon3:
        case MTLGPUFamilyMac2:
        case MTLGPUFamilyMetal3:
            return YES;
        default:
            // Honest capability reporting: do NOT claim unsupported Apple imageblock tile families.
            return NO;
    }
}

- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount {
    return sampleCount == 1 || sampleCount == 2 || sampleCount == 4;
}

- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)format);
    return (NSUInteger)nm_v2_required_linear_bytes_per_row(fmt, 1);
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc) return 256;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const uint32_t samples = desc.sampleCount ? (uint32_t)desc.sampleCount : 1u;
    return (NSUInteger)nm_v2_required_linear_bytes_per_row_msaa(fmt, (uint32_t)desc.width, samples);
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || length == 0) return nil;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_BUFFER, (uint64_t)length, 4096, NM_FMT_NONE,
                             (uint32_t)length, 1, (uint32_t)length, 0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Buffer *buf = [[NMV2Buffer alloc] init];
    buf->_device = (id<MTLDevice>)self;
    buf->_backendBox = st->_backendBox;
    buf->_res = info;
    buf->_length = length;
    buf->_options = options;
    return buf;
}

- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                             length:(NSUInteger)length
                            options:(MTLResourceOptions)options {
    NMV2Buffer *buf = (NMV2Buffer *)[self newBufferWithLength:length options:options];
    if (!buf) return nil;
    NMV2DeviceState *st = nm_v2_state(self);
    if (pointer && buf->_res.cpu_ptr && st && st->_dev) {
        memcpy(buf->_res.cpu_ptr, pointer, length);
        nm_v2_resource_mark_cpu_written(st->_dev, buf->_res.token_id, buf->_res.token_generation,
                                        buf->_res.token_kind, buf->_res.token_flags);
    }
    return buf;
}

- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                   length:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                              deallocator:(void (^)(void *pointer, NSUInteger length))deallocator {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !pointer || length == 0) return nil;
    // Contract 7 / Metal spec (#240.6): zero-copy requires 4 KiB page-aligned pointer & length
    // AND real kernel/backend host-page import; NEVER silently fall back to copying into a detached BO.
    const uintptr_t addr = (uintptr_t)pointer;
    if ((addr & 4095u) != 0u || (length & 4095u) != 0u) {
        return nil;
    }
    int32_t resRc = NM_V2_OK;
    NMV2IoSurfaceRoot *noCopyRes = [st _beginNoCopyHostImportRangeBase:(uint64_t)addr
                                                                 bytes:(uint64_t)length
                                                                 outRc:&resRc];
    if (!noCopyRes) {
        return nil;
    }
    const BOOL hadIdleBeforeNoCopy = [st _hasIdleOrPendingIoSurfaceRoots];
    NmV2ResourceInfo info{};
    int32_t allocRc = nm_v2_resource_alloc(st->_dev, NM_RES_BUFFER, (uint64_t)length, 4096,
                                           NM_FMT_NONE, (uint32_t)length, 1, (uint32_t)length,
                                           (uint64_t)addr, &info);
    if (allocRc != NM_V2_OK && info.token_id == 0 &&
        (allocRc == NM_V2_ERR_BACKEND || allocRc == NM_V2_ERR_PLAN)) {
        const BOOL purged = [st _purgeIdleIoSurfaceRootsForFault:NO bumpEpoch:YES];
        if (purged || hadIdleBeforeNoCopy) {
            info = NmV2ResourceInfo{};
            allocRc = nm_v2_resource_alloc(st->_dev, NM_RES_BUFFER, (uint64_t)length, 4096,
                                           NM_FMT_NONE, (uint32_t)length, 1, (uint32_t)length,
                                           (uint64_t)addr, &info);
        }
    }
    [st _endNoCopyHostImportReservation:noCopyRes
                     failedRollbackInfo:(allocRc != NM_V2_OK && info.token_id != 0) ? &info : nullptr];
    if (allocRc != NM_V2_OK) {
        // Metal API contract: returning nil MUST NEVER invoke or retain the caller's deallocator.
        return nil;
    }
    if (!info.cpu_ptr) {
        info.cpu_ptr = pointer;
    } else if (info.cpu_ptr != pointer) {
        nm_v2_resource_destroy(st->_dev, info.token_id, info.token_generation,
                               info.token_kind, info.token_flags);
        return nil;
    }
    nm_v2_resource_mark_cpu_written(st->_dev, info.token_id, info.token_generation,
                                    info.token_kind, info.token_flags);
    NMV2Buffer *buf = [[NMV2Buffer alloc] init];
    buf->_device = (id<MTLDevice>)self;
    buf->_backendBox = st->_backendBox;
    buf->_res = info;
    buf->_length = length;
    buf->_options = options;
    buf->_deallocator = [deallocator copy];
    buf->_noCopyPtr = pointer;
    buf->_noCopyLen = length;
    buf->_isHostImport = YES;
    return buf;
}

- (id<MTLBuffer>)newBufferWithDescriptor:(id)descriptor {
    if (!descriptor) return nil;
    NSUInteger length = 0;
    MTLResourceOptions options = MTLResourceStorageModeShared;
    void *contents = nullptr;
    BOOL noCopy = NO;
    void (^deallocator)(void *, NSUInteger) = nil;
    if ([descriptor respondsToSelector:@selector(length)]) {
        length = ((NSUInteger (*)(id, SEL))objc_msgSend)(descriptor, @selector(length));
    }
    if ([descriptor respondsToSelector:@selector(resourceOptions)]) {
        options = ((MTLResourceOptions (*)(id, SEL))objc_msgSend)(descriptor, @selector(resourceOptions));
    }
    if ([descriptor respondsToSelector:@selector(contents)]) {
        contents = ((void *(*)(id, SEL))objc_msgSend)(descriptor, @selector(contents));
    }
    if ([descriptor respondsToSelector:@selector(noCopy)]) {
        noCopy = ((BOOL (*)(id, SEL))objc_msgSend)(descriptor, @selector(noCopy));
    }
    if ([descriptor respondsToSelector:@selector(deallocator)]) {
        deallocator = ((void (^(*)(id, SEL))(void *, NSUInteger))objc_msgSend)(descriptor, @selector(deallocator));
    }
    if (length == 0) return nil;
    if (contents) {
        if (noCopy) {
            return [self newBufferWithBytesNoCopy:contents length:length options:options deallocator:deallocator];
        }
        return [self newBufferWithBytes:contents length:length options:options];
    }
    return [self newBufferWithLength:length options:options];
}

- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !iosurface) return nil;
    if (IOSurfaceLock(iosurface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
        return nil;
    }
    void *surfBase = IOSurfaceGetBaseAddress(iosurface);
    const size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);
    if (!surfBase || allocSize == 0) return nil;

    const uintptr_t surfAddr = (uintptr_t)surfBase;
    const uint64_t pageAlignedBase = ((uint64_t)surfAddr) & ~4095ULL;
    const uint64_t headSlack = (uint64_t)surfAddr - pageAlignedBase;
    if ((uint64_t)allocSize > UINT64_MAX - headSlack - 4095ULL) return nil;
    const uint64_t totalPinBytes = (headSlack + (uint64_t)allocSize + 4095ULL) & ~4095ULL;
    if (totalPinBytes == 0ULL || totalPinBytes > UINT64_MAX - pageAlignedBase) return nil;

    const uint32_t surfId = IOSurfaceGetID(iosurface);
    int32_t rootRc = NM_V2_OK;
    NMV2IoSurfaceRoot *root = [st _acquireIoSurfaceRootForDevice:(id<MTLDevice>)self
                                                       iosurface:iosurface
                                                 pageAlignedBase:pageAlignedBase
                                                   totalPinBytes:totalPinBytes
                                                     iosurfaceId:surfId
                                                     pixelFormat:NM_FMT_NONE
                                                           width:(uint32_t)allocSize
                                                          height:1u
                                                     strideBytes:(uint32_t)allocSize
                                                 wantGpuReadOnly:NO
                                                           outRc:&rootRc];
    if (!root) {
        return nil;
    }
    NmV2ResourceInfo activeInfo{};
    if (nm_v2_resource_create_view(st->_dev, root->_res.token_id, root->_res.token_generation,
                                   root->_res.token_kind, root->_res.token_flags,
                                   NM_RES_EXTERNAL_IOSURFACE, headSlack, (uint64_t)allocSize,
                                   NM_FMT_NONE, (uint32_t)allocSize, 1, (uint32_t)allocSize,
                                   &activeInfo) != NM_V2_OK) {
        [st _releaseIoSurfaceRoot:root];
        return nil;
    }
    NMV2Buffer *buf = [[NMV2Buffer alloc] init];
    buf->_device = (id<MTLDevice>)self;
    buf->_backendBox = st->_backendBox;
    buf->_res = activeInfo;
    buf->_iosurfaceRoot = root;
    CFRetain(iosurface);
    buf->_iosurface = iosurface;
    buf->_length = (NSUInteger)allocSize;
    buf->_options = MTLResourceStorageModeShared;
    return buf;
}

static void nm_v2_log_nil_tex(const char *method, const char *reason,
                              MTLTextureDescriptor *desc, uint16_t nmFmt, int32_t rc,
                              NmV2Device *dev = nullptr) {
    char errBuf[384];
    const char *detail = nm_v2_fetch_dev_err(dev, errBuf, sizeof(errBuf));
    nm_v2_diag_logf("%s -> nil (%s rc=%d mtlFmt=%lu nmFmt=%u type=%lu %lux%lu mips=%lu arr=%lu samp=%lu storage=%lu usage=0x%lx%s%s)",
                    method, reason, rc,
                    (unsigned long)(desc ? desc.pixelFormat : 0),
                    (unsigned)nmFmt,
                    (unsigned long)(desc ? desc.textureType : 0),
                    (unsigned long)(desc ? desc.width : 0),
                    (unsigned long)(desc ? desc.height : 0),
                    (unsigned long)(desc ? desc.mipmapLevelCount : 0),
                    (unsigned long)(desc ? desc.arrayLength : 0),
                    (unsigned long)(desc ? desc.sampleCount : 0),
                    (unsigned long)(desc ? desc.storageMode : 0),
                    (unsigned long)(desc ? desc.usage : 0),
                    detail[0] ? " detail=" : "",
                    detail);
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !desc || desc.width == 0 || desc.height == 0) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:", "invalid_dev_or_desc", desc, 0, 0);
        return nil;
    }
    const NSUInteger sampleCount = desc.sampleCount ? desc.sampleCount : 1;
    if (sampleCount != 1 && sampleCount != 2 && sampleCount != 4) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:", "unsupported_sample_count", desc, 0, 0);
        return nil;
    }

    // Phase 3 Layer 3: Automatically enable Adreno 740 UBWC 4.0 lossless bandwidth compression
    // for owned GPU-only MTLStorageModePrivate single-mip 1x 2D textures (width >= 16).
    // CPU-accessible Shared/Managed, MSAA, IOSurface, scanout, and buffer-aliased textures stay Linear.
    // Diagnostic override: NATIVE_METAL_DISABLE_UBWC=1.
    static BOOL sDisableUbwc = NO;
    static dispatch_once_t sDisableUbwcOnce;
    dispatch_once(&sDisableUbwcOnce, ^{
        const char *env = getenv("NATIVE_METAL_DISABLE_UBWC");
        sDisableUbwc = (env != nullptr && env[0] == '1');
    });

    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const NSUInteger mips = desc.mipmapLevelCount ? desc.mipmapLevelCount : 1;
    const BOOL is3D = (desc.textureType == MTLTextureType3D);
    if (is3D && mips > 1) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:", "3d_mips_unsupported", desc, fmt, 0);
        return nil;
    }
    const NSUInteger layers = is3D ? (desc.depth ? desc.depth : 1) : nm_v2_total_slices_for_desc(desc);
    const BOOL isDepthStencil = nm_v2_is_depth_stencil_format(fmt);
    const BOOL is2dOrMsaa =
        (desc.textureType == MTLTextureType2D || desc.textureType == MTLTextureType2DMultisample);

    // Phase 3 Layer 3 + #228.2 + Layer 8A:
    // - Depth/Stencil NEVER uses NM_LAYOUT_LINEAR on Adreno 740 HW (Mesa fd6_layout.c:158,163;
    //   tu_cmd_buffer.cc:798): allocate D32F/D16 (1x/2x/4x MSAA, width >= 16) as UBWC 4.0 when
    //   eligible, otherwise ALWAYS allocate Depth/Stencil as NM_LAYOUT_TILED_6_3.
    // - Color Private/Memoryless 1x 2D textures (width >= 16, mips == 1, layers == 1) use UBWC 4.0
    //   when format supports UBWC unless NATIVE_METAL_DISABLE_UBWC=1.
    NmA740Ubwc4Layout ubwc{};
    const BOOL ubwcEligible =
        !sDisableUbwc &&
        is2dOrMsaa &&
        mips == 1 && layers == 1 &&
        desc.width >= NM_A740_UBWC_MIN_WIDTH &&
        ((isDepthStencil && nm_v2_is_depth_ubwc_format(fmt) &&
          (desc.storageMode == MTLStorageModePrivate || desc.storageMode == MTLStorageModeMemoryless)) ||
         (!isDepthStencil && sampleCount == 1 &&
          (desc.storageMode == MTLStorageModePrivate || desc.storageMode == MTLStorageModeMemoryless)));
    if (ubwcEligible &&
        nm_a740_compute_ubwc4_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                     (uint32_t)sampleCount, 1, 1, &ubwc) == NM_EMIT_OK) {
        NmV2ResourceInfo info{};
        if (nm_v2_resource_alloc_with_layout(st->_dev, NM_RES_TEXTURE_2D, ubwc.total_bo_bytes, 4096,
                                             fmt, NM_LAYOUT_UBWC_4,
                                             (uint32_t)desc.width, (uint32_t)desc.height,
                                             ubwc.pixel_pitch, 0, &info) == NM_V2_OK) {
            NMV2Texture *tex = [[NMV2Texture alloc] init];
            tex->_device = (id<MTLDevice>)self;
            tex->_backendBox = st->_backendBox;
            tex->_res = info;
            tex->_desc = [desc copy];
            tex->_bytesPerRow = ubwc.pixel_pitch;
            tex->_bytesPerImage = (NSUInteger)ubwc.total_bo_bytes;
            tex->_bufferOffset = 0;
            tex->_nmPixelFormat = fmt;
            tex->_layout = NM_LAYOUT_UBWC_4;
            nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
            return tex;
        }
    }

    if (isDepthStencil) {
        // D1-P0.3: Tiled 6_3 depth/stencil mip pyramids are not yet implemented; reject mips > 1 honestly.
        if (mips > 1 || is3D) {
            nm_v2_log_nil_tex("newTextureWithDescriptor:", "tiled63_depth_mips_unsupported", desc, fmt, 0);
            return nil;
        }
        NmA740Tiled63Layout tiled{};
        const NmEmitStatus tst = nm_a740_compute_tiled63_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                                                (uint32_t)sampleCount, (uint32_t)layers, &tiled);
        if (tst != NM_EMIT_OK) {
            nm_v2_log_nil_tex("newTextureWithDescriptor:", "tiled63_layout_err", desc, fmt, (int32_t)tst);
            return nil;
        }
        NmV2ResourceInfo info{};
        const int32_t arc = nm_v2_resource_alloc_with_layout(st->_dev, NM_RES_TEXTURE_2D, tiled.total_bo_bytes, 4096,
                                                             fmt, NM_LAYOUT_TILED_6_3,
                                                             (uint32_t)desc.width, (uint32_t)desc.height,
                                                             tiled.pixel_pitch, 0, &info);
        if (arc != NM_V2_OK) {
            nm_v2_log_nil_tex("newTextureWithDescriptor:", "depth_alloc_err", desc, fmt, arc, st->_dev);
            return nil;
        }
        if (sampleCount > 1) {
            nm_v2_resource_set_sample_count(st->_dev, info.token_id, (uint32_t)sampleCount);
        }
        NMV2Texture *tex = [[NMV2Texture alloc] init];
        tex->_device = (id<MTLDevice>)self;
        tex->_backendBox = st->_backendBox;
        tex->_res = info;
        tex->_desc = [desc copy];
        tex->_bytesPerRow = tiled.pixel_pitch;
        tex->_bytesPerImage = (NSUInteger)tiled.layer_size;
        tex->_layerSizeBytes = tiled.layer_size;
        tex->_bufferOffset = 0;
        tex->_nmPixelFormat = fmt;
        tex->_layout = NM_LAYOUT_TILED_6_3;
        nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
        return tex;
    }

    // Phase 3 Layer 6: Multi-mip and/or multi-slice (2DArray / Cube) Linear color texture layout.
    if (sampleCount == 1 && !is3D && (mips > 1 || layers > 1)) {
        NmV2LinearMipLayout mipLayout{};
        const int32_t mrc = nm_v2_compute_linear_mip_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                                            (uint32_t)mips, (uint32_t)layers, &mipLayout);
        if (mrc != NM_V2_OK) {
            nm_v2_log_nil_tex("newTextureWithDescriptor:", "linear_mip_layout_err", desc, fmt, mrc);
            return nil;
        }
        NmV2ResourceInfo info{};
        const int32_t arc = nm_v2_resource_alloc(st->_dev, NM_RES_TEXTURE_2D, mipLayout.total_bo_bytes, 4096, fmt,
                                                 (uint32_t)desc.width, (uint32_t)desc.height, mipLayout.level_pitch[0],
                                                 0, &info);
        if (arc != NM_V2_OK) {
            nm_v2_log_nil_tex("newTextureWithDescriptor:", "linear_mip_alloc_err", desc, fmt, arc, st->_dev);
            return nil;
        }
        NMV2Texture *tex = [[NMV2Texture alloc] init];
        tex->_device = (id<MTLDevice>)self;
        tex->_backendBox = st->_backendBox;
        tex->_res = info;
        tex->_desc = [desc copy];
        tex->_bytesPerRow = mipLayout.level_pitch[0];
        tex->_bytesPerImage = (NSUInteger)mipLayout.layer_size_bytes;
        tex->_layerSizeBytes = mipLayout.layer_size_bytes;
        tex->_mipLayout = mipLayout;
        tex->_hasMipLayout = YES;
        tex->_bufferOffset = 0;
        tex->_nmPixelFormat = fmt;
        tex->_layout = NM_LAYOUT_LINEAR;
        nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
        return tex;
    }

    if (sampleCount > 1 && mips > 1) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:", "msaa_mips_unsupported", desc, fmt, 0);
        return nil;
    }

    const NSUInteger bpr = [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    const uint64_t rawSlice = (uint64_t)bpr * (uint64_t)desc.height;
    const uint64_t bpi = (layers > 1) ? ((rawSlice + 4095ULL) & ~4095ULL) : rawSlice;
    return [self newLinearTextureWithDescriptor:desc offset:0 bytesPerRow:bpr bytesPerImage:(NSUInteger)bpi];
}

- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !desc || desc.width == 0 || desc.height == 0) return nil;
    // Phase 3 Layer 5: allow 1x/2x/4x MSAA; Contract 7 rejects unsupported sample counts (e.g. 3/8).
    const NSUInteger sampleCount = desc.sampleCount ? desc.sampleCount : 1;
    if (sampleCount != 1 && sampleCount != 2 && sampleCount != 4) return nil;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const NSUInteger bpr = bytesPerRow ? bytesPerRow : [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    if (bpr == 0 || desc.height > (NSUInteger)(UINT64_MAX / bpr)) {
        nm_v2_log_nil_tex("newLinearTextureWithDescriptor:", "zero_bpr_or_unmapped_fmt", desc, fmt, 0);
        return nil;
    }
    const BOOL is3D = (desc.textureType == MTLTextureType3D);
    const NSUInteger zOrLayers = is3D ? (desc.depth ? desc.depth : 1) : nm_v2_total_slices_for_desc(desc);
    const uint64_t minSliceBytes = (uint64_t)bpr * (uint64_t)desc.height;
    const uint64_t sliceStride = (bytesPerImage >= minSliceBytes)
        ? (uint64_t)bytesPerImage
        : ((zOrLayers > 1) ? ((minSliceBytes + 4095ULL) & ~4095ULL) : minSliceBytes);
    if (sliceStride == 0 || zOrLayers > (NSUInteger)(UINT64_MAX / sliceStride)) {
        nm_v2_log_nil_tex("newLinearTextureWithDescriptor:", "slice_stride_overflow", desc, fmt, 0);
        return nil;
    }
    // D1-P0.3: Allocate ALL Z-slices for 3D textures and ALL layers for MSAA arrays!
    const uint64_t totalBytes = sliceStride * (uint64_t)zOrLayers;
    NmV2ResourceInfo info{};
    const int32_t arc = nm_v2_resource_alloc(st->_dev, NM_RES_TEXTURE_2D, totalBytes, 4096, fmt,
                                             (uint32_t)desc.width, (uint32_t)desc.height, (uint32_t)bpr,
                                             0, &info);
    if (arc != NM_V2_OK) {
        nm_v2_log_nil_tex("newLinearTextureWithDescriptor:", "resource_alloc_err", desc, fmt, arc, st->_dev);
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = (id<MTLDevice>)self;
    tex->_backendBox = st->_backendBox;
    tex->_res = info;
    tex->_desc = [desc copy];
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = (NSUInteger)sliceStride;
    tex->_layerSizeBytes = (zOrLayers > 1 && sliceStride <= UINT32_MAX) ? (uint32_t)sliceStride : 0u;
    tex->_bufferOffset = offset;
    tex->_nmPixelFormat = fmt;
    nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
    return tex;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !desc || !iosurface || desc.width == 0 || desc.height == 0) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "invalid_args", desc, 0, 0);
        return nil;
    }
    if (desc.sampleCount > 1) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "msaa_iosurface_unsupported", desc, 0, 0);
        return nil;
    }

    const size_t planeCount = IOSurfaceGetPlaneCount(iosurface);
    if ((planeCount == 0 && plane != 0) || (planeCount > 0 && plane >= planeCount)) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "plane_oob", desc, 0, (int32_t)plane);
        return nil;
    }

    const OSType surfFourCC = IOSurfaceGetPixelFormat(iosurface);
    uint16_t ycbcrFmt = NM_FMT_NONE;
    if (planeCount == 2 && plane == 0) {
        if (surfFourCC == 0x34323076u /* '420v' */) ycbcrFmt = NM_FMT_YCBCR_420V;
        else if (surfFourCC == 0x34323066u /* '420f' */) ycbcrFmt = NM_FMT_YCBCR_420F;
        else if (surfFourCC == 0x78343230u /* 'x420' */ ||
                 surfFourCC == 0x78663230u /* 'xf20' */) ycbcrFmt = NM_FMT_YCBCR_P010;
    }
    const uint64_t rawMtlFmt = (uint64_t)desc.pixelFormat;
    // Detect explicit bi-planar YCbCr request (invalid/Apple private YCbCr 500..505) vs explicit
    // single-plane R8/RG8 views (which AVFoundation/CoreAnimation also use on '420v' IOSurfaces).
    const BOOL bindBiPlanarYCbCr =
        (ycbcrFmt != NM_FMT_NONE) &&
        (rawMtlFmt == (uint64_t)MTLPixelFormatInvalid || (rawMtlFmt >= 500u && rawMtlFmt <= 505u));

    // Bracket IOSurface address queries with IOSurfaceLock/Unlock and preserve exact sub-page
    // plane offsets by pinning the page-aligned surface root and creating sub-views (#179.4).
    const IOReturn lockRc = IOSurfaceLock(iosurface, kIOSurfaceLockReadOnly, nullptr);
    if (lockRc != kIOReturnSuccess) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "iosurface_lock_err", desc, 0, (int32_t)lockRc);
        return nil;
    }
    void *surfBase = IOSurfaceGetBaseAddress(iosurface);
    void *planeBase = (planeCount > 0) ? IOSurfaceGetBaseAddressOfPlane(iosurface, plane) : surfBase;
    const size_t bpr = (planeCount > 0)
        ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane)
        : IOSurfaceGetBytesPerRow(iosurface);
    const size_t planeHeight = (planeCount > 0)
        ? IOSurfaceGetHeightOfPlane(iosurface, plane)
        : IOSurfaceGetHeight(iosurface);
    void *plane1Base = bindBiPlanarYCbCr ? IOSurfaceGetBaseAddressOfPlane(iosurface, 1) : nullptr;
    const size_t plane1Bpr = bindBiPlanarYCbCr ? IOSurfaceGetBytesPerRowOfPlane(iosurface, 1) : 0;
    const size_t plane1Height = bindBiPlanarYCbCr ? IOSurfaceGetHeightOfPlane(iosurface, 1) : 0;
    const size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);

    if (!surfBase || !planeBase || allocSize == 0 || bpr == 0 || planeHeight == 0) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "iosurface_empty_geom", desc, 0, 0);
        return nil;
    }
    const uintptr_t surfAddr = (uintptr_t)surfBase;
    const uintptr_t planeAddr = (uintptr_t)planeBase;
    if (planeAddr < surfAddr) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "plane_before_surf", desc, 0, 0);
        return nil;
    }
    const uint64_t planeRelToSurf = (uint64_t)(planeAddr - surfAddr);
    if (planeRelToSurf >= (uint64_t)allocSize) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "plane_past_alloc", desc, 0, 0);
        return nil;
    }

    const uint64_t pageAlignedBase = ((uint64_t)surfAddr) & ~4095ULL;
    const uint64_t headSlack = (uint64_t)surfAddr - pageAlignedBase;
    if ((uint64_t)allocSize > UINT64_MAX - headSlack - 4095ULL) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "pin_size_overflow", desc, 0, 0);
        return nil;
    }
    const uint64_t totalPinBytes = (headSlack + (uint64_t)allocSize + 4095ULL) & ~4095ULL;
    if (totalPinBytes == 0ULL || totalPinBytes > UINT64_MAX - pageAlignedBase) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "pin_range_overflow", desc, 0, 0);
        return nil;
    }
    const uint64_t planeOffsetFromPage = (uint64_t)planeAddr - pageAlignedBase;
    const uint64_t remainingAlloc = (uint64_t)allocSize - planeRelToSurf;
    const uint64_t rawPlaneBytes = (uint64_t)bpr * (uint64_t)planeHeight;
    const uint64_t planeBytes = (rawPlaneBytes <= remainingAlloc) ? rawPlaneBytes : remainingAlloc;
    if (planeBytes == 0) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "zero_plane_bytes", desc, 0, 0);
        return nil;
    }

    const uint16_t fmt = bindBiPlanarYCbCr ? ycbcrFmt : nm_v2_map_mtl_pixel_format(rawMtlFmt);
    const uint32_t surfId = IOSurfaceGetID(iosurface);
    const BOOL wantRo = nm_v2_is_strict_ro_texture_usage(desc.usage);
    int32_t rootRc = NM_V2_OK;
    NMV2IoSurfaceRoot *root = [st _acquireIoSurfaceRootForDevice:(id<MTLDevice>)self
                                                       iosurface:iosurface
                                                 pageAlignedBase:pageAlignedBase
                                                   totalPinBytes:totalPinBytes
                                                     iosurfaceId:surfId
                                                     pixelFormat:fmt
                                                           width:(uint32_t)desc.width
                                                          height:(uint32_t)desc.height
                                                     strideBytes:(uint32_t)bpr
                                                 wantGpuReadOnly:wantRo
                                                           outRc:&rootRc];
    if (!root) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "iosurface_alloc_err", desc, fmt, rootRc, st->_dev);
        return nil;
    }

    NmV2ResourceInfo activeInfo{};
    const int32_t viewRc = nm_v2_resource_create_view(st->_dev, root->_res.token_id, root->_res.token_generation,
                                                      root->_res.token_kind, root->_res.token_flags,
                                                      NM_RES_EXTERNAL_IOSURFACE, planeOffsetFromPage, planeBytes,
                                                      fmt, (uint32_t)desc.width, (uint32_t)desc.height,
                                                      (uint32_t)bpr, &activeInfo);
    if (viewRc != NM_V2_OK) {
        nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "iosurface_view_err", desc, fmt, viewRc, st->_dev);
        [st _releaseIoSurfaceRoot:root];
        return nil;
    }

    NmV2ResourceInfo plane1Info{};
    if (bindBiPlanarYCbCr) {
        BOOL plane1Ok = NO;
        if (plane1Base && plane1Bpr > 0 && plane1Height > 0 &&
            (uintptr_t)plane1Base >= surfAddr) {
            const uint64_t p1Rel = (uint64_t)((uintptr_t)plane1Base - surfAddr);
            if (p1Rel < (uint64_t)allocSize) {
                const uint64_t p1OffPage = (uint64_t)((uintptr_t)plane1Base) - pageAlignedBase;
                const uint64_t p1Rem = (uint64_t)allocSize - p1Rel;
                const uint64_t p1Raw = (uint64_t)plane1Bpr * (uint64_t)plane1Height;
                const uint64_t p1Bytes = (p1Raw <= p1Rem) ? p1Raw : p1Rem;
                const uint32_t uvW = (uint32_t)((desc.width + 1u) / 2u);
                const uint32_t uvH = (uint32_t)plane1Height;
                const uint16_t plane1Fmt =
                    (ycbcrFmt == NM_FMT_YCBCR_P010) ? NM_FMT_RG16_UNORM : NM_FMT_RG8_UNORM;
                if (p1Bytes > 0 &&
                    nm_v2_resource_create_view(st->_dev, root->_res.token_id, root->_res.token_generation,
                                               root->_res.token_kind, root->_res.token_flags,
                                               NM_RES_EXTERNAL_IOSURFACE, p1OffPage, p1Bytes,
                                               plane1Fmt, uvW, uvH, (uint32_t)plane1Bpr,
                                               &plane1Info) == NM_V2_OK &&
                    plane1Info.token_id != 0 && plane1Info.gpu_va != 0ULL) {
                    plane1Ok = YES;
                }
            }
        }
        // Pass D1/D2 P1: Never publish a bi-planar YCbCr texture with plane1_gpu_va == 0!
        if (!plane1Ok) {
            nm_v2_log_nil_tex("newTextureWithDescriptor:iosurface:plane:", "ycbcr_plane1_err", desc, fmt, -1);
            nm_v2_resource_destroy(st->_dev, activeInfo.token_id, activeInfo.token_generation,
                                   activeInfo.token_kind, activeInfo.token_flags);
            [st _releaseIoSurfaceRoot:root];
            return nil;
        }
    }

    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = (id<MTLDevice>)self;
    tex->_backendBox = st->_backendBox;
    tex->_res = activeInfo;
    tex->_iosurfaceRoot = root;
    tex->_plane1Res = plane1Info;
    tex->_desc = [desc copy];
    CFRetain(iosurface);
    tex->_iosurface = iosurface;
    tex->_iosurfacePlane = plane;
    tex->_bytesPerRow = bpr;
    tex->_plane1BytesPerRow = plane1Bpr;
    tex->_bytesPerImage = (NSUInteger)planeBytes;
    tex->_bufferOffset = (NSUInteger)planeOffsetFromPage;
    tex->_nmPixelFormat = fmt;
    tex->_gpuReadOnly = ((root->_gpuAccessMask & 2u) == 0u);
    nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
    return tex;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane
                                     slice:(NSUInteger)slice {
    if (slice == 0) {
        return [self newTextureWithDescriptor:desc iosurface:iosurface plane:plane];
    }
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !desc || !iosurface || desc.width == 0 || desc.height == 0 || desc.sampleCount > 1) {
        return nil;
    }
    const size_t planeCount = IOSurfaceGetPlaneCount(iosurface);
    if ((planeCount == 0 && plane != 0) || (planeCount > 0 && plane >= planeCount)) return nil;
    if (IOSurfaceLock(iosurface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) return nil;
    void *surfBase = IOSurfaceGetBaseAddress(iosurface);
    void *planeBase = (planeCount > 0) ? IOSurfaceGetBaseAddressOfPlane(iosurface, plane) : surfBase;
    const size_t bpr = (planeCount > 0) ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane)
                                        : IOSurfaceGetBytesPerRow(iosurface);
    const size_t planeHeight = (planeCount > 0) ? IOSurfaceGetHeightOfPlane(iosurface, plane)
                                                : IOSurfaceGetHeight(iosurface);
    const size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    IOSurfaceUnlock(iosurface, kIOSurfaceLockReadOnly, nullptr);
    if (!surfBase || !planeBase || allocSize == 0 || bpr == 0 || planeHeight == 0) return nil;

    const uintptr_t surfAddr = (uintptr_t)surfBase;
    const uintptr_t planeAddr = (uintptr_t)planeBase;
    if (planeAddr < surfAddr) return nil;
    const uint64_t planeRel = (uint64_t)(planeAddr - surfAddr);
    if (planeRel >= (uint64_t)allocSize) return nil;
    if ((uint64_t)bpr > UINT64_MAX / (uint64_t)planeHeight) return nil;
    const uint64_t sliceBytes = (uint64_t)bpr * (uint64_t)planeHeight;
    const uint64_t remAlloc = (uint64_t)allocSize - planeRel;
    if (sliceBytes == 0 || sliceBytes > remAlloc) return nil;
    if ((uint64_t)slice > (remAlloc - sliceBytes) / sliceBytes) return nil;
    const uint64_t sliceOff = (uint64_t)slice * sliceBytes;
    const uint64_t relBase = planeRel + sliceOff;

    const uint64_t pageAlignedBase = ((uint64_t)surfAddr) & ~4095ULL;
    const uint64_t headSlack = (uint64_t)surfAddr - pageAlignedBase;
    if ((uint64_t)allocSize > UINT64_MAX - headSlack - 4095ULL) return nil;
    const uint64_t totalPinBytes = (headSlack + (uint64_t)allocSize + 4095ULL) & ~4095ULL;
    if (totalPinBytes == 0ULL || totalPinBytes > UINT64_MAX - pageAlignedBase) return nil;
    const uint64_t sliceOffsetFromPage = headSlack + relBase;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);

    const uint32_t surfId = IOSurfaceGetID(iosurface);
    const BOOL wantRo = nm_v2_is_strict_ro_texture_usage(desc.usage);
    int32_t rootRc = NM_V2_OK;
    NMV2IoSurfaceRoot *root = [st _acquireIoSurfaceRootForDevice:(id<MTLDevice>)self
                                                       iosurface:iosurface
                                                 pageAlignedBase:pageAlignedBase
                                                   totalPinBytes:totalPinBytes
                                                     iosurfaceId:surfId
                                                     pixelFormat:fmt
                                                           width:(uint32_t)desc.width
                                                          height:(uint32_t)desc.height
                                                     strideBytes:(uint32_t)bpr
                                                 wantGpuReadOnly:wantRo
                                                           outRc:&rootRc];
    if (!root) {
        return nil;
    }
    NmV2ResourceInfo activeInfo{};
    if (nm_v2_resource_create_view(st->_dev, root->_res.token_id, root->_res.token_generation,
                                   root->_res.token_kind, root->_res.token_flags,
                                   NM_RES_EXTERNAL_IOSURFACE, sliceOffsetFromPage, sliceBytes,
                                   fmt, (uint32_t)desc.width, (uint32_t)desc.height,
                                   (uint32_t)bpr, &activeInfo) != NM_V2_OK) {
        [st _releaseIoSurfaceRoot:root];
        return nil;
    }
    NMV2Texture *tex = [[NMV2Texture alloc] init];
    tex->_device = (id<MTLDevice>)self;
    tex->_backendBox = st->_backendBox;
    tex->_res = activeInfo;
    tex->_iosurfaceRoot = root;
    tex->_desc = [desc copy];
    CFRetain(iosurface);
    tex->_iosurface = iosurface;
    tex->_iosurfacePlane = plane;
    tex->_bytesPerRow = bpr;
    tex->_bytesPerImage = (NSUInteger)sliceBytes;
    tex->_bufferOffset = (NSUInteger)sliceOffsetFromPage;
    tex->_nmPixelFormat = fmt;
    tex->_gpuReadOnly = ((root->_gpuAccessMask & 2u) == 0u);
    nm_v2_init_swizzle_from_channels(desc.swizzle, tex->_swizzle);
    return tex;
}

- (id<MTLTexture>)newTextureWithBytesNoCopy:(void *)bytes
                                     length:(NSUInteger)length
                                 descriptor:(MTLTextureDescriptor *)desc
                                deallocator:(void (^)(void *pointer, NSUInteger length))deallocator {
    if (!bytes || length == 0 || !desc || desc.width == 0 || desc.height == 0 || desc.sampleCount > 1) {
        return nil;
    }
    id<MTLBuffer> buf = [self newBufferWithBytesNoCopy:bytes
                                                length:length
                                               options:MTLResourceStorageModeShared
                                           deallocator:deallocator];
    if (!buf) return nil;
    const NSUInteger bpr = [self requiredLinearTextureBytesPerRowForDescriptor:desc];
    return [buf newTextureWithDescriptor:desc offset:0 bytesPerRow:bpr];
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length
                                            options:(MTLResourceOptions)options {
    (void)options;
    const NSUInteger sz = (length + 63u) & ~((NSUInteger)63u);
    return MTLSizeAndAlign{ sz ? sz : 64u, 256u };
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc {
    if (!desc || desc.width == 0 || desc.height == 0) {
        return MTLSizeAndAlign{ 0, 256u };
    }
    const NSUInteger sampleCount = desc.sampleCount ? desc.sampleCount : 1;
    const uint16_t fmt = nm_v2_map_mtl_pixel_format((uint64_t)desc.pixelFormat);
    const NSUInteger mips = desc.mipmapLevelCount ? desc.mipmapLevelCount : 1;
    const BOOL is3D = (desc.textureType == MTLTextureType3D);
    if (is3D && mips > 1) return MTLSizeAndAlign{ 0, 4096u };
    const NSUInteger slices = is3D ? (desc.depth ? desc.depth : 1) : nm_v2_total_slices_for_desc(desc);
    const BOOL isDepthStencil = nm_v2_is_depth_stencil_format(fmt);
    if (isDepthStencil) {
        if (mips > 1 || is3D) return MTLSizeAndAlign{ 0, 4096u };
        NmA740Tiled63Layout tiled{};
        if (nm_a740_compute_tiled63_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                           (uint32_t)sampleCount, (uint32_t)slices, &tiled) == NM_EMIT_OK) {
            return MTLSizeAndAlign{ (NSUInteger)tiled.total_bo_bytes, 4096u };
        }
        return MTLSizeAndAlign{ 0, 4096u };
    }
    if (sampleCount == 1 && !is3D && (mips > 1 || slices > 1)) {
        NmV2LinearMipLayout ml{};
        if (nm_v2_compute_linear_mip_layout((uint32_t)desc.width, (uint32_t)desc.height, fmt,
                                            (uint32_t)mips, (uint32_t)slices, &ml) == NM_V2_OK) {
            return MTLSizeAndAlign{ (NSUInteger)ml.total_bo_bytes, 4096u };
        }
        return MTLSizeAndAlign{ 0, 4096u };
    }
    const uint32_t pitch =
        nm_v2_required_linear_bytes_per_row_msaa(fmt, (uint32_t)desc.width, (uint32_t)sampleCount);
    if (pitch == 0) return MTLSizeAndAlign{ 0, 256u };
    const uint64_t rawSlice = (uint64_t)pitch * (uint64_t)desc.height;
    if (slices > 1) {
        const uint64_t sliceStride = (rawSlice + 4095ULL) & ~4095ULL;
        const uint64_t total = sliceStride * (uint64_t)slices;
        return MTLSizeAndAlign{ (NSUInteger)total, 4096u };
    }
    const uint64_t total = (rawSlice + 255ULL) & ~255ULL;
    return MTLSizeAndAlign{ (NSUInteger)total, 256u };
}

- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev || !descriptor || descriptor.size == 0) return nil;
    const uint64_t alignedSize = ((uint64_t)descriptor.size + 4095ULL) & ~4095ULL;
    NmV2ResourceInfo info{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_HEAP, alignedSize, 4096, NM_FMT_NONE,
                             (uint32_t)alignedSize, 1, (uint32_t)alignedSize,
                             0, &info) != NM_V2_OK) {
        return nil;
    }
    NMV2Heap *heap = [[NMV2Heap alloc] init];
    heap->_device = (id<MTLDevice>)self;
    heap->_backendBox = st->_backendBox;
    heap->_res = info;
    heap->_desc = [descriptor copy];
    heap->_freeRanges.push_back({0ULL, info.size_bytes});
    heap->_usedBytes = 0ULL;
    return heap;
}

- (id<MTLCommandQueue>)newCommandQueue {
    NMV2DeviceState *st = nm_v2_state(self);
    NMV2CommandQueue *q = [[NMV2CommandQueue alloc] init];
    if (!q) return nil;
    q->_device = (id<MTLDevice>)self;
    q->_backendBox = st ? st->_backendBox : nil;
    dispatch_queue_attr_t qAttr = dispatch_queue_attr_make_with_autorelease_frequency(
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0),
        DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
    q->_submitQueue = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.submit", qAttr);
    q->_callbackQueue = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.callback", qAttr);
    if (!q->_submitQueue || !q->_callbackQueue) {
        return nil;
    }
    dispatch_queue_set_specific(q->_submitQueue, &kNMV2SubmitQueueKey, (__bridge void *)q, nullptr);
    q->_maxCommandBufferCount = 64;
    q->_gpuPriority = 1;
    q->_bgPriority = 2;
    return q;
}

- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCount {
    NMV2CommandQueue *q = (NMV2CommandQueue *)[self newCommandQueue];
    if (q && maxCount > 0) q->_maxCommandBufferCount = maxCount;
    return q;
}

- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(id)descriptor {
    NSUInteger maxCount = 64;
    if (descriptor && [descriptor respondsToSelector:@selector(maxCommandBufferCount)]) {
        const NSUInteger mc = ((NSUInteger (*)(id, SEL))objc_msgSend)(descriptor, @selector(maxCommandBufferCount));
        if (mc > 0) maxCount = mc;
    }
    return [self newCommandQueueWithMaxCommandBufferCount:maxCount];
}

- (id)newResourceGroupFromResources:(const id<MTLResource> __nonnull [__nonnull])resources
                              count:(NSUInteger)count {
    NMV2ResourceGroup *rg = [[NMV2ResourceGroup alloc] init];
    NSMutableArray *held = [[NSMutableArray alloc] initWithCapacity:count];
    if (resources) {
        for (NSUInteger i = 0; i < count; ++i) {
            if (resources[i]) [held addObject:resources[i]];
        }
    }
    rg->_resources = [held copy];
    return rg;
}

- (id)newPipelineLibraryWithFilePath:(NSString *)filepath error:(NSError **)error {
    // RenderBox/CoreAnimation look up precompiled Apple-GPU `.pipelinelib` binaries here.
    // Returning nil + NSError cleanly triggers RenderBox's AIR metallib compilation path!
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                               [NSString stringWithFormat:@"precompiled Apple pipeline library unsupported (%@)",
                                                          filepath ?: @""]);
    }
    return nil;
}

- (id<MTLLibrary>)_newLibraryFromMetallibNSData:(NSData *)data error:(NSError **)error {
    if (!data || data.length < 4) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"empty or invalid metallib data");
        return nil;
    }
#if NM_V2_HAS_AIR_COMPILER
    NmAirFunctionDesc *funcs = nullptr;
    uint32_t count = 0;
    const NmAirStatus st = nm_air_metallib_list_functions(
        (const uint8_t *)data.bytes, data.length, 0, &funcs, &count);
    if (st != NM_AIR_OK || !funcs || count == 0) {
        if (funcs) nm_air_metallib_free_functions(funcs);
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   [NSString stringWithFormat:@"nm_air_metallib_list_functions failed (status=%d)", (int)st]);
        }
        return nil;
    }
    NMV2Library *lib = [[NMV2Library alloc] init];
    lib->_device = (id<MTLDevice>)self;
    lib->_metallibData = [data copy];
    lib->_functions = [[NSMutableDictionary alloc] initWithCapacity:count];
    for (uint32_t i = 0; i < count; ++i) {
        NSString *fnName = [NSString stringWithUTF8String:funcs[i].name];
        if (!fnName || fnName.length == 0) continue;
        NMV2Function *fn = [[NMV2Function alloc] init];
        fn->_device = (id<MTLDevice>)self;
        fn->_name = fnName;
        fn->_metallibData = lib->_metallibData;
        switch (funcs[i].stage) {
            case NM_AIR_STAGE_VERTEX:   fn->_functionType = MTLFunctionTypeVertex; break;
            case NM_AIR_STAGE_FRAGMENT: fn->_functionType = MTLFunctionTypeFragment; break;
            case NM_AIR_STAGE_COMPUTE:  fn->_functionType = MTLFunctionTypeKernel; break;
            default:                    fn->_functionType = MTLFunctionTypeVisible; break;
        }
        memcpy(fn->_bitCodeHash, funcs[i].sha256, 32);
        lib->_functions[fnName] = fn;
    }
    nm_air_metallib_free_functions(funcs);
    if (lib->_functions.count == 0) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"metallib contained zero valid functions");
        return nil;
    }
    return lib;
#else
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                               @"AIR metallib loading requires cpp/air-to-nir compiler linked");
    }
    return nil;
#endif
}

- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    if (!data) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"dispatch_data_t is nil");
        return nil;
    }
    NSMutableData *buf = [[NSMutableData alloc] initWithCapacity:dispatch_data_get_size(data)];
    dispatch_data_apply(data, ^bool(dispatch_data_t region, size_t offset, const void *buffer, size_t size) {
        (void)region; (void)offset;
        if (buffer && size > 0) [buf appendBytes:buffer length:size];
        return true;
    });
    return [self _newLibraryFromMetallibNSData:buf error:error];
}

- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    if (!url) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"metallib URL is nil");
        return nil;
    }
    NSData *data = [NSData dataWithContentsOfURL:url options:0 error:error];
    if (!data) return nil;
    return [self _newLibraryFromMetallibNSData:data error:error];
}

- (id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath error:(NSError **)error {
    if (!filepath || filepath.length == 0) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"metallib filepath is empty");
        return nil;
    }
    NSData *data = [NSData dataWithContentsOfFile:filepath options:0 error:error];
    if (!data) return nil;
    return [self _newLibraryFromMetallibNSData:data error:error];
}

- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
    NSURL *url = [bundle URLForResource:@"default" withExtension:@"metallib"];
    if (!url) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"default.metallib not found in bundle");
        }
        return nil;
    }
    return [self newLibraryWithURL:url error:error];
}

- (id<MTLLibrary>)newDefaultLibrary {
    // Contract 7 strict honesty: load real default.metallib if present; NEVER fabricate dummy functions.
    return [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];
}

- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                               options:(MTLCompileOptions *)options
                                 error:(NSError **)error {
    if (!source || source.length == 0) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"MSL source string is empty");
        return nil;
    }
#if NM_V2_HAS_AIR_COMPILER
    // Invoke Apple's built-in _MTLDevice -> MTLCompilerService XPC frontend to compile MSL -> AIR
    // bitcode (MTLB), then parse and expose functions for NativeMetal's zero-m2v air-to-nir compiler!
    Class superCls = class_getSuperclass(object_getClass(self));
    if (!superCls || !class_respondsToSelector(superCls, @selector(newLibraryWithSource:options:error:))) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"_MTLDevice online MSL compiler unavailable");
        return nil;
    }
    struct objc_super sup = { self, superCls };
    id mtlLib = CFBridgingRelease(
        ((void *(*)(struct objc_super *, SEL, NSString *, MTLCompileOptions *, NSError **))objc_msgSendSuper)(
            &sup, @selector(newLibraryWithSource:options:error:), source, options, error));
    if (!mtlLib) return nil;

    NSData *mtlbData = nil;
    SEL selContents = NSSelectorFromString(@"libraryDataContents");
    if ([mtlLib respondsToSelector:selContents]) {
        mtlbData = ((id (*)(id, SEL))objc_msgSend)(mtlLib, selContents);
    }
    if (![mtlbData isKindOfClass:[NSData class]] || mtlbData.length < 4) {
        SEL selBitcode = NSSelectorFromString(@"bitcodeData");
        if ([mtlLib respondsToSelector:selBitcode]) {
            mtlbData = ((id (*)(id, SEL))objc_msgSend)(mtlLib, selBitcode);
        }
    }
    if (![mtlbData isKindOfClass:[NSData class]] || mtlbData.length < 4) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"MTLCompilerService returned library without extractable MTLB bytes");
        }
        return nil;
    }
    return [self _newLibraryFromMetallibNSData:mtlbData error:error];
#else
    (void)options;
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                               @"Online MSL->AIR->NIR->IR3 compilation requires cpp/air-to-nir linked");
    }
    return nil;
#endif
}

- (void)newLibraryWithSource:(NSString *)source
                     options:(MTLCompileOptions *)options
           completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithSource:source options:options error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

- (void)newLibraryWithData:(dispatch_data_t)data
         completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithData:data error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

#if NM_V2_HAS_AIR_COMPILER
static NMV2StitchGraphData *nm_v2_flatten_stitch_graph(MTLFunctionStitchingGraph *graph,
                                                       NSArray<NMV2Function *> *functions,
                                                       uint8_t outHash32[32],
                                                       NSError **error) {
    if (!graph || ![graph isKindOfClass:[MTLFunctionStitchingGraph class]]) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorCompileFailure, @"invalid MTLFunctionStitchingGraph");
        return nil;
    }
    NSString *fnName = graph.functionName;
    if (!fnName || fnName.length == 0 || !fnName.UTF8String) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorCompileFailure, @"MTLFunctionStitchingGraph missing functionName");
        return nil;
    }
    MTLFunctionStitchingFunctionNode *rootNode = graph.outputNode;
    if (!rootNode && graph.nodes.count > 0) {
        rootNode = graph.nodes.lastObject;
    }
    if (!rootNode) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorCompileFailure, @"MTLFunctionStitchingGraph has no outputNode");
        return nil;
    }

    struct StitchFlattener {
        std::vector<NMV2FlatStitchNode> nodes;
        std::unordered_map<const void *, uint32_t> visited;
        std::unordered_map<const void *, uint8_t> state;
        NSString *errMsg = nil;

        int32_t visit(MTLFunctionStitchingFunctionNode *node) {
            if (!node || ![node isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                errMsg = @"MTLFunctionStitchingGraph contains nil or invalid function node";
                return -1;
            }
            const void *key = (__bridge const void *)node;
            auto sit = state.find(key);
            if (sit != state.end()) {
                if (sit->second == 1u) {
                    errMsg = @"MTLFunctionStitchingGraph contains a cycle";
                    return -1;
                }
                return (int32_t)visited[key];
            }
            NSString *callee = node.name;
            if (!callee || callee.length == 0 || !callee.UTF8String) {
                errMsg = @"MTLFunctionStitchingFunctionNode missing callee name";
                return -1;
            }
            state[key] = 1u;
            for (MTLFunctionStitchingFunctionNode *dep in (node.controlDependencies ?: @[])) {
                if (visit(dep) < 0) return -1;
            }
            NMV2FlatStitchNode flat;
            flat.calleeName = callee.UTF8String;
            NSArray<id<MTLFunctionStitchingNode>> *args = node.arguments ?: @[];
            flat.args.reserve(args.count);
            for (id arg in args) {
                if ([arg isKindOfClass:[MTLFunctionStitchingInputNode class]]) {
                    MTLFunctionStitchingInputNode *inNode = (MTLFunctionStitchingInputNode *)arg;
                    flat.args.push_back(NMV2FlatStitchArg{1u, (uint32_t)inNode.argumentIndex});
                } else if ([arg isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                    const int32_t childIdx = visit((MTLFunctionStitchingFunctionNode *)arg);
                    if (childIdx < 0) return -1;
                    flat.args.push_back(NMV2FlatStitchArg{0u, (uint32_t)childIdx});
                } else {
                    errMsg = @"MTLFunctionStitchingFunctionNode argument has unsupported node type";
                    return -1;
                }
            }
            const uint32_t myIdx = (uint32_t)nodes.size();
            nodes.push_back(std::move(flat));
            visited[key] = myIdx;
            state[key] = 2u;
            return (int32_t)myIdx;
        }
    };

    StitchFlattener fl;
    const int32_t outIdx = fl.visit(rootNode);
    if (outIdx < 0 || fl.nodes.empty()) {
        if (error) {
            *error = nm_make_library_error(MTLLibraryErrorCompileFailure,
                                           fl.errMsg ?: @"failed to flatten MTLFunctionStitchingGraph");
        }
        return nil;
    }

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    static const char kTag[] = "NM-STITCH-V1";
    CC_SHA256_Update(&ctx, kTag, (CC_LONG)sizeof(kTag));
    const char *symUtf8 = fnName.UTF8String;
    CC_SHA256_Update(&ctx, symUtf8, (CC_LONG)strlen(symUtf8) + 1u);
    const uint32_t uOutIdx = (uint32_t)outIdx;
    const uint32_t uNodeCnt = (uint32_t)fl.nodes.size();
    CC_SHA256_Update(&ctx, &uOutIdx, sizeof(uOutIdx));
    CC_SHA256_Update(&ctx, &uNodeCnt, sizeof(uNodeCnt));
    for (const auto &sn : fl.nodes) {
        CC_SHA256_Update(&ctx, sn.calleeName.c_str(), (CC_LONG)sn.calleeName.size() + 1u);
        const uint32_t ac = (uint32_t)sn.args.size();
        CC_SHA256_Update(&ctx, &ac, sizeof(ac));
        if (ac > 0) {
            CC_SHA256_Update(&ctx, sn.args.data(), (CC_LONG)(ac * sizeof(NMV2FlatStitchArg)));
        }
    }
    const uint32_t fCnt = (uint32_t)functions.count;
    CC_SHA256_Update(&ctx, &fCnt, sizeof(fCnt));
    for (NMV2Function *cf in functions) {
        NSString *csym = (cf->_specializedName && cf->_specializedName.length > 0) ? cf->_specializedName : cf->_name;
        const char *cs = (csym && csym.UTF8String) ? csym.UTF8String : "";
        const char *cn = (cf->_name && cf->_name.UTF8String) ? cf->_name.UTF8String : "";
        CC_SHA256_Update(&ctx, cs, (CC_LONG)strlen(cs) + 1u);
        CC_SHA256_Update(&ctx, cn, (CC_LONG)strlen(cn) + 1u);
        CC_SHA256_Update(&ctx, cf->_bitCodeHash, 32);
        CC_SHA256_Update(&ctx, cf->_fcHash, 32);
    }
    CC_SHA256_Final(outHash32, &ctx);

    NMV2StitchGraphData *gd = [[NMV2StitchGraphData alloc] init];
    gd->_symbolName = [fnName copy];
    gd->_nodes = std::move(fl.nodes);
    gd->_outputNodeIndex = uOutIdx;
    gd->_functions = [functions copy];
    return gd;
}
#endif

- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                                             error:(NSError **)error {
    if (!descriptor || ![descriptor isKindOfClass:[MTLStitchedLibraryDescriptor class]]) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorCompileFailure, @"MTLStitchedLibraryDescriptor is nil or invalid");
        return nil;
    }
#if NM_V2_HAS_AIR_COMPILER
    NSArray<MTLFunctionStitchingGraph *> *graphs = descriptor.functionGraphs;
    if (!graphs || graphs.count == 0) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorCompileFailure, @"MTLStitchedLibraryDescriptor has no functionGraphs");
        return nil;
    }
    NSArray<id<MTLFunction>> *rawFuncs = descriptor.functions ?: @[];
    NSMutableArray<NMV2Function *> *resolvedFuncs = [[NSMutableArray alloc] initWithCapacity:rawFuncs.count];
    for (id item in rawFuncs) {
        if (![item isKindOfClass:[NMV2Function class]]) {
            if (error) {
                *error = nm_make_library_error(MTLLibraryErrorCompileFailure,
                                               @"MTLStitchedLibraryDescriptor contains non-NativeAdrenoMetalV2 function");
            }
            return nil;
        }
        NMV2Function *cf = (NMV2Function *)item;
        const BOOL hasBitcode = (cf->_metallibData && cf->_metallibData.length > 0);
        const BOOL hasStitch = (cf->_isStitched && cf->_stitchData != nil && !cf->_stitchData->_nodes.empty());
        if ((!hasBitcode && !hasStitch) || !cf->_name || cf->_name.length == 0) {
            if (error) {
                *error = nm_make_library_error(MTLLibraryErrorCompileFailure,
                                               @"MTLStitchedLibraryDescriptor function lacks AIR metallib bitcode or stitch graph");
            }
            return nil;
        }
        [resolvedFuncs addObject:cf];
    }

    NMV2Library *lib = [[NMV2Library alloc] init];
    lib->_device = (id<MTLDevice>)self;
    lib->_functions = [[NSMutableDictionary alloc] initWithCapacity:graphs.count];
    for (MTLFunctionStitchingGraph *g in graphs) {
        uint8_t hash32[32]{};
        NMV2StitchGraphData *gd = nm_v2_flatten_stitch_graph(g, resolvedFuncs, hash32, error);
        if (!gd) {
            return nil;
        }
        NMV2Function *fn = [[NMV2Function alloc] init];
        fn->_device = (id<MTLDevice>)self;
        fn->_name = [gd->_symbolName copy];
        fn->_functionType = MTLFunctionTypeVisible;
        fn->_isStitched = YES;
        fn->_stitchData = gd;
        memcpy(fn->_bitCodeHash, hash32, 32);
        lib->_functions[fn->_name] = fn;
    }
    return lib;
#else
    if (error) {
        *error = nm_make_library_error(MTLLibraryErrorUnsupported,
                                       @"MTLStitchedLibraryDescriptor requires cpp/air-to-nir linked");
    }
    return nil;
#endif
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                       completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithStitchedDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

- (id<MTLLibrary>)newLibraryWithStitchedDescriptorSPI:(MTLStitchedLibraryDescriptor *)descriptor
                                                error:(NSError **)error {
    return [self newLibraryWithStitchedDescriptor:descriptor error:error];
}

- (id<MTLLibrary>)newLibraryWithDescriptor:(id)descriptor error:(NSError **)error {
    if (!descriptor) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"library descriptor is nil");
        return nil;
    }
    if ([descriptor isKindOfClass:[MTLStitchedLibraryDescriptor class]]) {
        return [self newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:error];
    }
    SEL sSource = NSSelectorFromString(@"source");
    if ([descriptor respondsToSelector:sSource]) {
        NSString *src = ((id (*)(id, SEL))objc_msgSend)(descriptor, sSource);
        if ([src isKindOfClass:[NSString class]] && src.length > 0) {
            MTLCompileOptions *opts = nil;
            SEL sOpts = NSSelectorFromString(@"compileOptions");
            if ([descriptor respondsToSelector:sOpts]) {
                opts = ((id (*)(id, SEL))objc_msgSend)(descriptor, sOpts);
            } else if ([descriptor respondsToSelector:@selector(options)]) {
                opts = ((id (*)(id, SEL))objc_msgSend)(descriptor, @selector(options));
            }
            return [self newLibraryWithSource:src options:opts error:error];
        }
    }
    SEL sData = NSSelectorFromString(@"data");
    if ([descriptor respondsToSelector:sData]) {
        id d = ((id (*)(id, SEL))objc_msgSend)(descriptor, sData);
        if ([d isKindOfClass:[NSData class]]) {
            return [self _newLibraryFromMetallibNSData:(NSData *)d error:error];
        }
        if (d) {
            return [self newLibraryWithData:(dispatch_data_t)d error:error];
        }
    }
    SEL sUrl = NSSelectorFromString(@"URL");
    if ([descriptor respondsToSelector:sUrl]) {
        NSURL *u = ((id (*)(id, SEL))objc_msgSend)(descriptor, sUrl);
        if ([u isKindOfClass:[NSURL class]]) {
            return [self newLibraryWithURL:u error:error];
        }
    }
    SEL sPath = NSSelectorFromString(@"filePath");
    if ([descriptor respondsToSelector:sPath]) {
        NSString *fp = ((id (*)(id, SEL))objc_msgSend)(descriptor, sPath);
        if ([fp isKindOfClass:[NSString class]] && fp.length > 0) {
            return [self newLibraryWithFile:fp error:error];
        }
    }
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"unsupported MTLLibraryDescriptor variant");
    }
    return nil;
}

- (id<MTLLibrary>)newLibraryWithDescriptorSPI:(id)descriptor error:(NSError **)error {
    return [self newLibraryWithDescriptor:descriptor error:error];
}

- (void)newLibraryWithDescriptor:(id)descriptor
               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(lib, err);
    });
}

static const char *nm_v2_compiler_rev_str(void) {
#if NM_V2_HAS_AIR_COMPILER
    const char *rev = nm_air_compiler_revision();
    return rev ? rev : "air-to-nir-v2";
#else
    return "nm-v2-no-air";
#endif
}

#if NM_V2_HAS_AIR_COMPILER
static NMV2Function *nm_v2_clone_function_for_compile(NMV2Function *src) {
    NMV2Function *fn = [[NMV2Function alloc] init];
    fn->_device = src->_device;
    fn->_name = [src->_name copy];
    fn->_specializedName = [src->_specializedName copy];
    fn->_functionType = src->_functionType;
    fn->_options = src->_options;
    fn->_metallibData = src->_metallibData;
    fn->_isStitched = src->_isStitched;
    fn->_stitchData = src->_stitchData;
    fn->_constantValuesSnapshot = src->_constantValuesSnapshot;
    [fn _copyFunctionConstantMetadataFrom:src];
    memcpy(fn->_bitCodeHash, src->_bitCodeHash, 32);
    memcpy(fn->_fcHash, src->_fcHash, 32);
    return fn;
}
#endif

static NMV2Function *nm_v2_make_empty_depth_only_fs(id<MTLDevice> device) {
    NMV2Function *fn = [[NMV2Function alloc] init];
    fn->_device = device;
    fn->_name = @"__nm_empty_depth_only_fs";
    fn->_functionType = MTLFunctionTypeFragment;
    // Exact A740 IR3 cat0 OPC_END (6 << 55 => hi word 0x03000000) + nops, 128B (1 instrlen block).
    uint32_t stub[32]{};
    stub[1] = 0x03000000u;
    fn->_ir3Bytecode = [NSData dataWithBytes:stub length:sizeof(stub)];
    fn->_instrlenBlocks = 1u;
    // Mesa freedreno_devices.py:822 (a7xx_gen2 A740 fs_must_have_non_zero_constlen_quirk, #240.3):
    // FS CONSTLEN must be >= 4 vec4s on Adreno 740.
    fn->_constlenVec4s = 4u;
    fn->_fullRegs = 0u;
    fn->_halfRegs = 0u;
    fn->_branchstack = 0u;
    fn->_usesDescSet1 = YES;
    fn->_hasBindingReflection = YES;
    const char *tag = "nm-a740-empty-depth-only-fs-v1";
    CC_SHA256(tag, (CC_LONG)strlen(tag), fn->_bitCodeHash);
    return fn;
}

- (id<MTLComputePipelineState>)_newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                    linkedFunctions:(MTLLinkedFunctions *)linkedFunctions
                                                              label:(NSString *)label
                                                              error:(NSError **)error {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"device unavailable");
        return nil;
    }
    if (![computeFunction isKindOfClass:[NMV2Function class]]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid compute function");
        return nil;
    }
    std::vector<uint8_t> linkedHashes;
    uint32_t missingLinked = 0;
    NSArray<NMV2Function *> *resolvedLinked =
        nm_v2_collect_linked_functions(linkedFunctions, &linkedHashes, &missingLinked);

    NMV2Function *fn = (NMV2Function *)computeFunction;
#if NM_V2_HAS_AIR_COMPILER
    const BOOL hasAirSource =
        (fn->_metallibData && fn->_metallibData.length > 0) ||
        (fn->_isStitched && fn->_stitchData != nil && !fn->_stitchData->_nodes.empty());
    const BOOL needsLinkedRecompile = (resolvedLinked.count > 0 && missingLinked == 0 && hasAirSource);
    if (needsLinkedRecompile) {
        NMV2Function *linkedFn = nm_v2_clone_function_for_compile(fn);
        if (!nm_v2_compile_air_function(st, linkedFn, nil, linkedFunctions, error)) {
            return nil;
        }
        fn = linkedFn;
    } else if (hasAirSource) {
        // P0-2: Always route through @synchronized(fn) inside nm_v2_compile_air_function (fast-path
        // returns immediately if already compiled) to avoid unsynchronized reads of _ir3Bytecode/ivars.
        if (!nm_v2_compile_air_function(st, fn, nil, linkedFunctions, error)) {
            return nil;
        }
    }
#else
    if (resolvedLinked.count > 0) {
        missingLinked += (uint32_t)resolvedLinked.count;
    }
#endif
    // Contract 7 strict honesty: NEVER succeed with token_id == 0 / missing IR3 bytecode (#179.4).
    if (!fn->_ir3Bytecode || fn->_ir3Bytecode.length == 0) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"compute function has no compiled A740 IR3 bytecode");
        }
        return nil;
    }

    // 10-dimensional PipelineCacheKey (Contract 7 rejects unresolved linked functions).
    uint8_t layoutHash[32]{};
    {
        const uint32_t layoutWords[4] = {
            (uint32_t)fn->_constsUboIdx, fn->_constantDataOffset, fn->_constantDataSize,
            fn->_inlineSamplerCount,
        };
        CC_SHA256(layoutWords, (CC_LONG)sizeof(layoutWords), layoutHash);
    }
    uint8_t specHash[32]{};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        const uint32_t specWords[18] = {
            fn->_constlenVec4s, fn->_fullRegs, fn->_halfRegs, fn->_branchstack,
            fn->_sharedSizeBytes, fn->_shaderFlags,
            fn->_pvtmemSizeBytes, fn->_pvtmemPerWave ? 1u : 0u,
            fn->_csLocalIdRegid, fn->_csWgidConstid, fn->_csWgsizeConstid,
            fn->_csNumWorkgroupsConstid, fn->_immConstOffsetVec4,
            fn->_uboSlotMask, fn->_rwBufSlotMask, fn->_subgroupSize,
            fn->_usesArgbufSlots ? 1u : 0u, fn->_hasBindingReflection ? 1u : 0u,
        };
        CC_SHA256_Update(&ctx, specWords, (CC_LONG)sizeof(specWords));
        const uint64_t rwTexMasks[2] = { fn->_rwTexSlotMaskLo, fn->_rwTexSlotMaskHi };
        CC_SHA256_Update(&ctx, rwTexMasks, (CC_LONG)sizeof(rwTexMasks));
        const uint32_t isCnt = std::min(fn->_inlineSamplerCount, kNMV2MaxInlineSamplers);
        CC_SHA256_Update(&ctx, &isCnt, (CC_LONG)sizeof(isCnt));
        if (isCnt > 0u) {
            CC_SHA256_Update(&ctx, fn->_inlineSamplers, (CC_LONG)(isCnt * sizeof(NMV2InlineSamplerSlot)));
        }
        const uint32_t immLen = (uint32_t)fn->_immWordsData.length;
        CC_SHA256_Update(&ctx, &immLen, (CC_LONG)sizeof(immLen));
        if (immLen > 0u && fn->_immWordsData.bytes) {
            CC_SHA256_Update(&ctx, fn->_immWordsData.bytes, (CC_LONG)immLen);
        }
        CC_SHA256_Final(specHash, &ctx);
    }
    uint8_t cacheDigest[16]{};
    const uint64_t featureBits = 0x43050a01ULL | (1ULL << 32); // A740 + bindless desc_set=0
    const uint32_t linkedHashCount = (uint32_t)(linkedHashes.size() / 32u);
    const int32_t krc = nm_v2_pipeline_cache_key_digest_ex(
        nm_v2_compiler_rev_str(), 2u, fn->_bitCodeHash, fn->_fcHash,
        nullptr, 0u, 1u,
        linkedHashCount ? linkedHashes.data() : nullptr, linkedHashCount,
        layoutHash, specHash, featureBits, missingLinked, cacheDigest);
    if (krc != NM_V2_OK) {
        if (error) {
            *error = nm_make_error(krc, @"compute pipeline cache key rejected (missing linked functions or invalid key)");
        }
        return nil;
    }
    NSString *cacheKey = [NSString stringWithFormat:@"cs:%@", nm_v2_hex16(cacheDigest)];
    @synchronized(st) {
        id cached = st->_pipelineCache[cacheKey];
        if ([cached isKindOfClass:[NMV2ComputePipelineState class]]) {
            return (id<MTLComputePipelineState>)cached;
        }
    }

    // C2-P0.6: Ensure device-level A740 PVT_MEM scratch BO BEFORE publishing compute PSO.
    NMV2TransientBO *pvtBO = nil;
    uint32_t pvtPerItem = 0u, pvtPerSp = 0u;
    if (fn->_pvtmemSizeBytes > 0u) {
        uint64_t pvtTotalBo = 0ULL;
        if (!nm_v2_compute_a740_pvtmem_layout(fn->_pvtmemSizeBytes, &pvtPerItem, &pvtPerSp, &pvtTotalBo)) {
            if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"compute shader pvtmem size exceeds Adreno 740 limit");
            return nil;
        }
        pvtBO = [st _ensurePvtMemBOForTotalBytes:pvtTotalBo perWave:fn->_pvtmemPerWave];
        if (!pvtBO) {
            if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate Adreno 740 compute PVT_MEM scratch BO");
            return nil;
        }
    }

    const uint64_t codeBytes = (uint64_t)fn->_ir3Bytecode.length;
    NmV2ResourceInfo shaderInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_SHADER_BINARY, codeBytes, 4096, NM_FMT_NONE,
                             (uint32_t)codeBytes, 1, (uint32_t)codeBytes, 0,
                             &shaderInfo) != NM_V2_OK ||
        shaderInfo.token_id == 0 || !shaderInfo.cpu_ptr) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate shader binary BO");
        return nil;
    }
    memcpy(shaderInfo.cpu_ptr, fn->_ir3Bytecode.bytes, (size_t)codeBytes);
    nm_v2_resource_mark_cpu_written(st->_dev, shaderInfo.token_id, shaderInfo.token_generation,
                                    shaderInfo.token_kind, shaderInfo.token_flags);

    BOOL isAirCompiled = NO;
#if NM_V2_HAS_AIR_COMPILER
    isAirCompiled = fn->_hasAirCompiled;
#endif
    NMV2ComputePipelineState *pso = [[NMV2ComputePipelineState alloc] init];
    pso->_device = (id<MTLDevice>)self;
    pso->_backendBox = st->_backendBox;
    pso->_function = fn;
    pso->_linkedFunctions = [resolvedLinked copy];
    pso->_shaderRes = shaderInfo;
    pso->_pvtmemBO = pvtBO;
    pso->_pvtmemSizePerItem = pvtPerItem;
    pso->_pvtmemTotalSize = pvtPerSp;
    pso->_pvtmemPerWave = fn->_pvtmemPerWave;
    pso->_hasAirCompiled = isAirCompiled;
    pso->_constlenVec4s = fn->_constlenVec4s;
    pso->_instrlenBlocks = fn->_instrlenBlocks ? fn->_instrlenBlocks : (uint32_t)((codeBytes + 127u) / 128u);
    pso->_fullRegs = fn->_fullRegs;
    pso->_halfRegs = fn->_halfRegs;
    pso->_branchstack = fn->_branchstack;
    pso->_sharedSizeBytes = fn->_sharedSizeBytes;
    // D1-P0.2: Trust reflected NM_AIR_REFL_DOUBLE_THREADSIZE exclusively when compiled via air-to-nir
    // (on A740 a7xx_gen2, full_regs > 12 MUST stay THREAD64 — never override to THREAD128!).
    pso->_threadsizeMode = isAirCompiled
        ? ((fn->_shaderFlags & (1u << 1)) ? 1u : 0u)
        : ((fn->_shaderFlags & (1u << 1)) ? 1u : (fn->_fullRegs <= 12u ? 1u : 0u));
    // Match NM_CS_REFLECT_* bits in ib_writer.hpp: EARLY_PREAMBLE(0), BINDLESS_{TEX,SAMP,UAV,UBO}(1..4).
    pso->_reflectFlags = ((fn->_shaderFlags & 1u) ? (1u << 0) : 0u) |
                         (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4);
    pso->_localIdRegid = fn->_csLocalIdRegid;
    pso->_wgidConstid = fn->_csWgidConstid;
    pso->_wgsizeConstid = fn->_csWgsizeConstid;
    pso->_wgoffsetConstid = fn->_csNumWorkgroupsConstid;
    pso->_constsUboIdx = fn->_constsUboIdx;
    pso->_constantDataOffset = fn->_constantDataOffset;
    pso->_constantDataSize = fn->_constantDataSize;
    pso->_immWords = fn->_immWordsData;
    pso->_immConstOffsetVec4 = fn->_immConstOffsetVec4;
    pso->_uboSlotMask = fn->_uboSlotMask;
    pso->_rwBufSlotMask = fn->_rwBufSlotMask;
    pso->_rwTexSlotMaskLo = fn->_rwTexSlotMaskLo;
    pso->_rwTexSlotMaskHi = fn->_rwTexSlotMaskHi;
    pso->_subgroupSize = fn->_subgroupSize;
    pso->_usesArgbufSlots = fn->_usesArgbufSlots;
    pso->_hasBindingReflection = fn->_hasBindingReflection;
    pso->_inlineSamplerCount =
        (fn->_inlineSamplerCount <= kNMV2MaxInlineSamplers) ? fn->_inlineSamplerCount : kNMV2MaxInlineSamplers;
    for (uint32_t i = 0; i < pso->_inlineSamplerCount; ++i) {
        pso->_inlineSamplers[i] = fn->_inlineSamplers[i];
    }
    pso->_label = [label copy];
    @synchronized(st) {
        st->_pipelineCache[cacheKey] = pso;
    }
    return pso;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                             error:(NSError **)error {
    return [self _newComputePipelineStateWithFunction:computeFunction linkedFunctions:nil label:nil error:error];
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                                             error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:computeFunction error:error];
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        MTLComputePipelineReflection *refl = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction
                                                                            options:options
                                                                         reflection:&refl
                                                                              error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                               error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:error];
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                             options:(MTLPipelineOption)options
                                                          reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                                               error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    if (!descriptor) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"compute pipeline descriptor is nil");
        return nil;
    }
    return [self _newComputePipelineStateWithFunction:descriptor.computeFunction
                                      linkedFunctions:descriptor.linkedFunctions
                                                label:descriptor.label
                                                error:error];
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        MTLComputePipelineReflection *refl = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor
                                                                              options:options
                                                                           reflection:&refl
                                                                                error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                             error:(NSError **)error {
    NMV2DeviceState *st = nm_v2_state(self);
    if (!st || !st->_dev) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"device unavailable");
        return nil;
    }
    if (!descriptor) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"render pipeline descriptor is nil");
        return nil;
    }
    if (![descriptor.vertexFunction isKindOfClass:[NMV2Function class]]) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                   @"render pipeline requires valid NativeAdrenoMetalV2 vertex function");
        }
        return nil;
    }

    BOOL hasAnyColorAttachment = NO;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = descriptor.colorAttachments[i];
        if (ca && ca.pixelFormat != MTLPixelFormatInvalid) {
            hasAnyColorAttachment = YES;
            break;
        }
    }

    NMV2Function *vsFn = (NMV2Function *)descriptor.vertexFunction;
    NMV2Function *fsFn = nil;
    BOOL synthesizedEmptyDepthFs = NO;
    if (!descriptor.fragmentFunction) {
        // #237.2: Metal allows fragmentFunction == nil for depth-only / shadow-map pipelines!
        if (hasAnyColorAttachment) {
            if (error) {
                *error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                       @"render pipeline with color attachments requires a fragment function");
            }
            return nil;
        }
        fsFn = nm_v2_make_empty_depth_only_fs((id<MTLDevice>)self);
        synthesizedEmptyDepthFs = YES;
    } else if (![descriptor.fragmentFunction isKindOfClass:[NMV2Function class]]) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                   @"render pipeline requires valid NativeAdrenoMetalV2 fragment function");
        }
        return nil;
    } else {
        fsFn = (NMV2Function *)descriptor.fragmentFunction;
    }

    std::vector<uint8_t> linkedHashes;
    uint32_t vsMissingLinked = 0, fsMissingLinked = 0;
    NSArray<NMV2Function *> *vsResolvedLinked =
        nm_v2_collect_linked_functions(descriptor.vertexLinkedFunctions, &linkedHashes, &vsMissingLinked);
    NSArray<NMV2Function *> *fsResolvedLinked =
        nm_v2_collect_linked_functions(descriptor.fragmentLinkedFunctions, &linkedHashes, &fsMissingLinked);
    uint32_t missingLinked = vsMissingLinked + fsMissingLinked;

#if NM_V2_HAS_AIR_COMPILER
    const BOOL vsHasAirSource =
        (vsFn->_metallibData && vsFn->_metallibData.length > 0) ||
        (vsFn->_isStitched && vsFn->_stitchData != nil && !vsFn->_stitchData->_nodes.empty());
    if (vsResolvedLinked.count > 0 && vsMissingLinked == 0 && vsHasAirSource) {
        NMV2Function *linkedVs = nm_v2_clone_function_for_compile(vsFn);
        if (!nm_v2_compile_air_function(st, linkedVs, nil, descriptor.vertexLinkedFunctions, error)) return nil;
        vsFn = linkedVs;
    } else if (vsHasAirSource) {
        // P0-2: Always synchronize via nm_v2_compile_air_function fast-path on shared MTLFunctions.
        if (!nm_v2_compile_air_function(st, vsFn, nil, descriptor.vertexLinkedFunctions, error)) return nil;
    }
    if (!synthesizedEmptyDepthFs) {
        const BOOL fsHasAirSource =
            (fsFn->_metallibData && fsFn->_metallibData.length > 0) ||
            (fsFn->_isStitched && fsFn->_stitchData != nil && !fsFn->_stitchData->_nodes.empty());
        if (fsResolvedLinked.count > 0 && fsMissingLinked == 0 && fsHasAirSource) {
            NMV2Function *linkedFs = nm_v2_clone_function_for_compile(fsFn);
            if (!nm_v2_compile_air_function_ex(st, linkedFs, nil, descriptor.fragmentLinkedFunctions,
                                               NO, YES, nullptr, error)) return nil;
            fsFn = linkedFs;
        } else if (fsHasAirSource) {
            if (!nm_v2_compile_air_function_ex(st, fsFn, nil, descriptor.fragmentLinkedFunctions,
                                               NO, YES, nullptr, error)) return nil;
        }
    }
#else
    (void)synthesizedEmptyDepthFs;
    if (vsResolvedLinked.count > 0) missingLinked += (uint32_t)vsResolvedLinked.count;
    if (fsResolvedLinked.count > 0) missingLinked += (uint32_t)fsResolvedLinked.count;
#endif
    // Contract 7 strict honesty: NEVER succeed without compiled A740 IR3 bytecode for BOTH stages.
    if (!vsFn->_ir3Bytecode || vsFn->_ir3Bytecode.length == 0 ||
        !fsFn->_ir3Bytecode || fsFn->_ir3Bytecode.length == 0) {
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"render pipeline vertex or fragment function lacks compiled A740 IR3 bytecode");
        }
        return nil;
    }

    // Parse optional MTLVertexDescriptor before allocating shader BOs so errors fail cleanly.
    uint32_t bindingSlotMap[kNMV2MaxVertexBindings]{};
    uint32_t bindingStrides[kNMV2MaxVertexBindings]{};
    uint32_t bindingPerInstance[kNMV2MaxVertexBindings]{};
    uint32_t bindingCount = 0;
    NmV2VertexAttrDesc parsedAttrs[kNMV2MaxVertexAttrs]{};
    uint32_t attrCount = 0;

    MTLVertexDescriptor *vdesc = descriptor.vertexDescriptor;
    if (vdesc) {
        int32_t slotToBinding[kNMV2MaxComputeBufferSlots];
        for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) slotToBinding[i] = -1;

        for (NSUInteger a = 0; a < 31; ++a) {
            MTLVertexAttributeDescriptor *ad = vdesc.attributes[a];
            if (!ad || ad.format == MTLVertexFormatInvalid) continue;
            // #203.6 / #206.1: resolve real IR3 VS input regid from reflection.inputs[] BEFORE
            // allocating VFD binding slots. When air-to-nir compiled the VS and attribute `a`
            // is absent from vr.inputs[] (dead/stripped by IR3), skip it completely instead of
            // falling back to a*4 (which collides with VERTEX_ID in r0.x).
            uint32_t attrDstRegid = (uint32_t)(a * 4u);
#if NM_V2_HAS_AIR_COMPILER
            if (vsFn->_hasAirCompiled) {
                const NmAirReflection &vr = vsFn->_airCompiled.reflection;
                BOOL foundAttr = NO;
                for (uint32_t k = 0; k < vr.input_count && vr.inputs != nullptr; ++k) {
                    if (!vr.inputs[k].sysval && vr.inputs[k].location == (uint32_t)a) {
                        attrDstRegid = vr.inputs[k].regid & 0xFFu;
                        foundAttr = YES;
                        break;
                    }
                }
                if (!foundAttr) {
                    continue;
                }
            }
#endif
            if (attrCount >= kNMV2MaxVertexAttrs) {
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Layer 2 supports at most 8 active vertex attributes");
                return nil;
            }
            const uint32_t vfmt = nm_v2_map_vertex_format(ad.format);
            if (vfmt == NM_VTX_FMT_NONE) {
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"unsupported MTLVertexFormat");
                return nil;
            }
            const NSUInteger bufIdx = ad.bufferIndex;
            if (bufIdx >= kNMV2MaxComputeBufferSlots) {
                if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"vertex attribute bufferIndex out of range");
                return nil;
            }
            int32_t packedBinding = slotToBinding[bufIdx];
            if (packedBinding < 0) {
                if (bindingCount >= kNMV2MaxVertexBindings) {
                    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Layer 2 supports at most 8 vertex buffer bindings");
                    return nil;
                }
                MTLVertexBufferLayoutDescriptor *ld = vdesc.layouts[bufIdx];
                if (ld) {
                    // Support PerVertex, PerInstance (stepRate==1), and Constant (stride=0, stepRate==0).
                    if ((ld.stepFunction != MTLVertexStepFunctionPerVertex &&
                         ld.stepFunction != MTLVertexStepFunctionPerInstance &&
                         ld.stepFunction != MTLVertexStepFunctionConstant) ||
                        (ld.stepFunction == MTLVertexStepFunctionConstant && ld.stepRate != 0) ||
                        (ld.stepFunction == MTLVertexStepFunctionPerInstance && ld.stepRate != 1)) {
                        if (error) {
                            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                                   @"unsupported MTLVertexStepFunction or stepRate");
                        }
                        return nil;
                    }
                }
                packedBinding = (int32_t)bindingCount;
                slotToBinding[bufIdx] = packedBinding;
                bindingSlotMap[bindingCount] = (uint32_t)bufIdx;
                bindingStrides[bindingCount] =
                    (ld && ld.stepFunction != MTLVertexStepFunctionConstant) ? (uint32_t)ld.stride : 0u;
                bindingPerInstance[bindingCount] =
                    (ld && ld.stepFunction == MTLVertexStepFunctionPerInstance) ? 1u : 0u;
                bindingCount += 1;
            }
            parsedAttrs[attrCount].buffer_index = (uint32_t)packedBinding;
            parsedAttrs[attrCount].offset = (uint32_t)ad.offset;
            parsedAttrs[attrCount].vertex_format = vfmt;
            parsedAttrs[attrCount].dst_regid = attrDstRegid;
            attrCount += 1;
        }
    }

    // Phase 3 Layer 7 + #237.2: Extract Multi-MRT (0..8) formats, blend states, write masks, and FS output regids.
    NmV2RenderPipelineMrtExt mrtExt{};
    mrtExt.fs_depth_regid = fsFn->_fsDepthRegid;
    mrtExt.fs_smask_regid = fsFn->_fsSmaskOutRegid;
    for (int i = 0; i < 8; ++i) {
        mrtExt.mrts[i].ps_output_regid = 0xFCu;
        mrtExt.mrts[i].color_write_mask = 0xFu;
        mrtExt.mrts[i].src_rgb_factor = NM_BLEND_ONE;
        mrtExt.mrts[i].dst_rgb_factor = NM_BLEND_ZERO;
        mrtExt.mrts[i].rgb_blend_op = NM_BLEND_OP_ADD;
        mrtExt.mrts[i].src_alpha_factor = NM_BLEND_ONE;
        mrtExt.mrts[i].dst_alpha_factor = NM_BLEND_ZERO;
        mrtExt.mrts[i].alpha_blend_op = NM_BLEND_OP_ADD;
    }
    uint32_t mrtCount = 0u;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = descriptor.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) continue;
        const uint16_t mapped = nm_v2_map_mtl_pixel_format((uint64_t)ca.pixelFormat);
        if (mapped == NM_FMT_NONE) {
            nm_v2_diag_logf("newRenderPipelineState -> nil (unsupported colorAttachments[%lu] mtlFmt=%lu vs=%s fs=%s)",
                            (unsigned long)i, (unsigned long)ca.pixelFormat,
                            vsFn->_name.UTF8String ?: "", fsFn->_name.UTF8String ?: "");
            if (error) {
                *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                       [NSString stringWithFormat:@"unsupported colorAttachments[%lu] pixelFormat %lu",
                                                                  (unsigned long)i, (unsigned long)ca.pixelFormat]);
            }
            return nil;
        }
        NmV2RenderPipelineMrtState &ms = mrtExt.mrts[i];
        ms.pixel_format = mapped;
        ms.color_write_mask = (uint8_t)nm_v2_map_color_write_mask(ca.writeMask);
        ms.blend_enable = ca.isBlendingEnabled ? 1u : 0u;
        ms.src_rgb_factor = (uint8_t)nm_v2_map_blend_factor(ca.sourceRGBBlendFactor);
        ms.dst_rgb_factor = (uint8_t)nm_v2_map_blend_factor(ca.destinationRGBBlendFactor);
        ms.rgb_blend_op = (uint8_t)nm_v2_map_blend_op(ca.rgbBlendOperation);
        ms.src_alpha_factor = (uint8_t)nm_v2_map_blend_factor(ca.sourceAlphaBlendFactor);
        ms.dst_alpha_factor = (uint8_t)nm_v2_map_blend_factor(ca.destinationAlphaBlendFactor);
        ms.alpha_blend_op = (uint8_t)nm_v2_map_blend_op(ca.alphaBlendOperation);
        uint32_t regid = fsFn->_fsMrtRegid[i];
        if (i == 0 && regid == 0xFCu && fsFn->_psOutputRegid != 0xFCu) {
            regid = fsFn->_psOutputRegid;
        }
        ms.ps_output_regid = (regid != 0xFCu) ? (uint8_t)(regid & 0xFFu) : 0xFCu;
        const BOOL isHalf = ((fsFn->_fsMrtHalfMask & (1u << i)) != 0u) ||
                            (regid != 0xFCu && (regid & 0x100u) != 0u) ||
                            (i == 0 && (fsFn->_shaderFlags & (1u << 2)) != 0u);
        ms.ps_output_half = isHalf ? 1u : 0u;
        mrtCount = (uint32_t)(i + 1u);
    }
    mrtExt.mrt_count = mrtCount;
    if (mrtCount == 1u && (fsFn->_fsLinkFlags & NM_LINK_FLAG_DUAL_SRC_BLEND) != 0u &&
        fsFn->_fsMrtRegid[1] != 0xFCu) {
        const uint32_t reg1 = fsFn->_fsMrtRegid[1];
        mrtExt.mrts[1].ps_output_regid = (uint8_t)(reg1 & 0xFFu);
        mrtExt.mrts[1].ps_output_half =
            (((fsFn->_fsMrtHalfMask & (1u << 1)) != 0u) || ((reg1 & 0x100u) != 0u)) ? 1u : 0u;
    }

    // #237.2: NEVER fabricate a phantom BGRA8 MRT0 when mrtCount == 0 (depth-only pipeline)!
    const uint16_t mrt0Fmt = (mrtCount > 0u) ? mrtExt.mrts[0].pixel_format : NM_FMT_NONE;
    const uint32_t colorWriteMask = (mrtCount > 0u) ? mrtExt.mrts[0].color_write_mask : 0u;
    const uint32_t blendEnable = (mrtCount > 0u) ? mrtExt.mrts[0].blend_enable : 0u;
    const uint32_t srcRgb = mrtExt.mrts[0].src_rgb_factor;
    const uint32_t dstRgb = mrtExt.mrts[0].dst_rgb_factor;
    const uint32_t rgbOp = mrtExt.mrts[0].rgb_blend_op;
    const uint32_t srcAlpha = mrtExt.mrts[0].src_alpha_factor;
    const uint32_t dstAlpha = mrtExt.mrts[0].dst_alpha_factor;
    const uint32_t alphaOp = mrtExt.mrts[0].alpha_blend_op;

    // 10-dimensional PipelineCacheKey (Contract 7 rejects unresolved linked functions).
    uint8_t combinedShaderHash[32]{};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, vsFn->_bitCodeHash, 32);
        CC_SHA256_Update(&ctx, fsFn->_bitCodeHash, 32);
        CC_SHA256_Final(combinedShaderHash, &ctx);
    }
    uint8_t combinedFcHash[32]{};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, vsFn->_fcHash, 32);
        CC_SHA256_Update(&ctx, fsFn->_fcHash, 32);
        CC_SHA256_Final(combinedFcHash, &ctx);
    }
    uint8_t layoutHash[32]{};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, &bindingCount, sizeof(bindingCount));
        CC_SHA256_Update(&ctx, bindingSlotMap, sizeof(bindingSlotMap));
        CC_SHA256_Update(&ctx, bindingStrides, sizeof(bindingStrides));
        CC_SHA256_Update(&ctx, bindingPerInstance, sizeof(bindingPerInstance));
        CC_SHA256_Update(&ctx, &attrCount, sizeof(attrCount));
        CC_SHA256_Update(&ctx, parsedAttrs, sizeof(parsedAttrs));
        CC_SHA256_Final(layoutHash, &ctx);
    }
    uint8_t specHash[32]{};
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        const uint32_t topo = (uint32_t)descriptor.inputPrimitiveTopology;
        const uint32_t rastBits =
            (descriptor.isAlphaToCoverageEnabled ? (1u << 0) : 0u) |
            (descriptor.isAlphaToOneEnabled ? (1u << 1) : 0u) |
            (!descriptor.isRasterizationEnabled ? (1u << 2) : 0u) |
            (vsFn->_pvtmemPerWave ? (1u << 3) : 0u) |
            (fsFn->_pvtmemPerWave ? (1u << 4) : 0u) |
            (vsFn->_vsWritesPsize ? (1u << 5) : 0u);
        const uint32_t extraWords[6] = {
            topo, rastBits, vsFn->_pvtmemSizeBytes, fsFn->_pvtmemSizeBytes,
            vsFn->_vsDriverParamOffsetVec4, vsFn->_vsDriverParamDwords,
        };
        CC_SHA256_Update(&ctx, extraWords, sizeof(extraWords));
        CC_SHA256_Update(&ctx, &mrtExt, sizeof(mrtExt));
        // Stage B Run #9: include non-bytecode shader state (inline samplers, FS hardware prefetch,
        // immediate constant pools, VPC linkage/sysvals, and binding reflection masks) so two PSOs
        // with identical IR3 bytecode bytes but distinct prefetch/sampler/constant metadata NEVER collide!
        const uint32_t vsIsCnt = std::min(vsFn->_inlineSamplerCount, kNMV2MaxInlineSamplers);
        const uint32_t fsIsCnt = std::min(fsFn->_inlineSamplerCount, kNMV2MaxInlineSamplers);
        CC_SHA256_Update(&ctx, &vsIsCnt, (CC_LONG)sizeof(vsIsCnt));
        if (vsIsCnt > 0u) {
            CC_SHA256_Update(&ctx, vsFn->_inlineSamplers, (CC_LONG)(vsIsCnt * sizeof(NMV2InlineSamplerSlot)));
        }
        CC_SHA256_Update(&ctx, &fsIsCnt, (CC_LONG)sizeof(fsIsCnt));
        if (fsIsCnt > 0u) {
            CC_SHA256_Update(&ctx, fsFn->_inlineSamplers, (CC_LONG)(fsIsCnt * sizeof(NMV2InlineSamplerSlot)));
        }
        CC_SHA256_Update(&ctx, &fsFn->_fsPrefetch, (CC_LONG)sizeof(fsFn->_fsPrefetch));
        const uint32_t linkMetaWords[34] = {
            vsFn->_vpcStride, vsFn->_posLoc, vsFn->_psizeLoc, vsFn->_numNonposVar,
            vsFn->_vsOutCount, vsFn->_vfdVertexRegid, vsFn->_vfdInstanceRegid,
            vsFn->_immConstOffsetVec4, vsFn->_uboSlotMask, vsFn->_rwBufSlotMask,
            vsFn->_usesArgbufSlots ? 1u : 0u, vsFn->_hasBindingReflection ? 1u : 0u,
            (uint32_t)vsFn->_constsUboIdx, vsFn->_constantDataOffset, vsFn->_constantDataSize,
            fsFn->_fsLinkFlags, fsFn->_fsFragcoordCompmask, fsFn->_fsFaceRegid,
            fsFn->_fsSampleIdRegid, fsFn->_fsSampleMaskInRegid, fsFn->_fsCoordXyRegid,
            fsFn->_fsCoordZwRegid, fsFn->_fsDepthRegid, fsFn->_fsSmaskOutRegid,
            fsFn->_fsStencilrefRegid, fsFn->_immConstOffsetVec4, fsFn->_fbFetchMask,
            fsFn->_uboSlotMask, fsFn->_rwBufSlotMask,
            fsFn->_usesArgbufSlots ? 1u : 0u, fsFn->_hasBindingReflection ? 1u : 0u,
            (uint32_t)fsFn->_constsUboIdx, fsFn->_constantDataOffset, fsFn->_constantDataSize,
        };
        CC_SHA256_Update(&ctx, linkMetaWords, (CC_LONG)sizeof(linkMetaWords));
        const uint64_t gfxRwTexMasks[4] = {
            vsFn->_rwTexSlotMaskLo, vsFn->_rwTexSlotMaskHi,
            fsFn->_rwTexSlotMaskLo, fsFn->_rwTexSlotMaskHi,
        };
        CC_SHA256_Update(&ctx, gfxRwTexMasks, (CC_LONG)sizeof(gfxRwTexMasks));
        CC_SHA256_Update(&ctx, vsFn->_vsOutReg, (CC_LONG)sizeof(vsFn->_vsOutReg));
        CC_SHA256_Update(&ctx, vsFn->_vsVpcDst, (CC_LONG)sizeof(vsFn->_vsVpcDst));
        CC_SHA256_Update(&ctx, fsFn->_fsIjRegid, (CC_LONG)sizeof(fsFn->_fsIjRegid));
#if NM_V2_HAS_AIR_COMPILER
        if (vsFn->_hasAirCompiled) {
            const uint32_t voCnt = vsFn->_airCompiled.reflection.output_count;
            CC_SHA256_Update(&ctx, &voCnt, (CC_LONG)sizeof(voCnt));
            if (voCnt > 0u && vsFn->_airCompiled.reflection.outputs) {
                CC_SHA256_Update(&ctx, vsFn->_airCompiled.reflection.outputs,
                                 (CC_LONG)(voCnt * sizeof(NmAirIoSlot)));
            }
        }
        if (fsFn->_hasAirCompiled) {
            const uint32_t fiCnt = fsFn->_airCompiled.reflection.input_count;
            CC_SHA256_Update(&ctx, &fiCnt, (CC_LONG)sizeof(fiCnt));
            if (fiCnt > 0u && fsFn->_airCompiled.reflection.inputs) {
                CC_SHA256_Update(&ctx, fsFn->_airCompiled.reflection.inputs,
                                 (CC_LONG)(fiCnt * sizeof(NmAirIoSlot)));
            }
        }
#endif
        const uint32_t vsImmLen = (uint32_t)vsFn->_immWordsData.length;
        const uint32_t fsImmLen = (uint32_t)fsFn->_immWordsData.length;
        CC_SHA256_Update(&ctx, &vsImmLen, (CC_LONG)sizeof(vsImmLen));
        if (vsImmLen > 0u && vsFn->_immWordsData.bytes) {
            CC_SHA256_Update(&ctx, vsFn->_immWordsData.bytes, (CC_LONG)vsImmLen);
        }
        CC_SHA256_Update(&ctx, &fsImmLen, (CC_LONG)sizeof(fsImmLen));
        if (fsImmLen > 0u && fsFn->_immWordsData.bytes) {
            CC_SHA256_Update(&ctx, fsFn->_immWordsData.bytes, (CC_LONG)fsImmLen);
        }
        CC_SHA256_Final(specHash, &ctx);
    }
    uint16_t attFmts[10]{};
    for (int i = 0; i < 8; ++i) attFmts[i] = mrtExt.mrts[i].pixel_format;
    attFmts[8] = nm_v2_map_mtl_pixel_format((uint64_t)descriptor.depthAttachmentPixelFormat);
    attFmts[9] = nm_v2_map_mtl_pixel_format((uint64_t)descriptor.stencilAttachmentPixelFormat);
    const uint32_t sampleCount = descriptor.rasterSampleCount ? (uint32_t)descriptor.rasterSampleCount : 1u;
    if (sampleCount != 1u && sampleCount != 2u && sampleCount != 4u) {
        nm_v2_diag_logf("newRenderPipelineState -> nil (unsupported sampleCount=%u vs=%s fs=%s)",
                        sampleCount, vsFn->_name.UTF8String ?: "", fsFn->_name.UTF8String ?: "");
        if (error) {
            *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
                                   @"MSAA rasterSampleCount only supports 1, 2, or 4 on Adreno 740");
        }
        return nil;
    }
    uint8_t cacheDigest[16]{};
    const uint64_t featureBits =
        0x43050a01ULL | (1ULL << 32) | (fsFn->_usesDescSet1 ? (1ULL << 33) : 0ULL);
    const uint32_t linkedHashCount = (uint32_t)(linkedHashes.size() / 32u);
    const int32_t krc = nm_v2_pipeline_cache_key_digest_ex(
        nm_v2_compiler_rev_str(), 2u, combinedShaderHash, combinedFcHash,
        attFmts, 10u, sampleCount,
        linkedHashCount ? linkedHashes.data() : nullptr, linkedHashCount,
        layoutHash, specHash, featureBits, missingLinked, cacheDigest);
    if (krc != NM_V2_OK) {
        if (error) {
            *error = nm_make_error(krc, @"render pipeline cache key rejected (missing linked functions or invalid key)");
        }
        return nil;
    }
    NSString *cacheKey = [NSString stringWithFormat:@"gr:%@", nm_v2_hex16(cacheDigest)];
    @synchronized(st) {
        id cached = st->_pipelineCache[cacheKey];
        if ([cached isKindOfClass:[NMV2RenderPipelineState class]]) {
            return (id<MTLRenderPipelineState>)cached;
        }
    }

    const uint64_t vsBytes = (uint64_t)vsFn->_ir3Bytecode.length;
    NmV2ResourceInfo vsInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_SHADER_BINARY, vsBytes, 4096, NM_FMT_NONE,
                             (uint32_t)vsBytes, 1, (uint32_t)vsBytes, 0,
                             &vsInfo) != NM_V2_OK ||
        vsInfo.token_id == 0 || !vsInfo.cpu_ptr) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate vertex shader BO");
        return nil;
    }
    memcpy(vsInfo.cpu_ptr, vsFn->_ir3Bytecode.bytes, (size_t)vsBytes);
    nm_v2_resource_mark_cpu_written(st->_dev, vsInfo.token_id, vsInfo.token_generation,
                                    vsInfo.token_kind, vsInfo.token_flags);

    const uint64_t fsBytes = (uint64_t)fsFn->_ir3Bytecode.length;
    NmV2ResourceInfo fsInfo{};
    if (nm_v2_resource_alloc(st->_dev, NM_RES_SHADER_BINARY, fsBytes, 4096, NM_FMT_NONE,
                             (uint32_t)fsBytes, 1, (uint32_t)fsBytes, 0,
                             &fsInfo) != NM_V2_OK ||
        fsInfo.token_id == 0 || !fsInfo.cpu_ptr) {
        nm_v2_resource_destroy(st->_dev, vsInfo.token_id, vsInfo.token_generation,
                               vsInfo.token_kind, vsInfo.token_flags);
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate fragment shader BO");
        return nil;
    }
    memcpy(fsInfo.cpu_ptr, fsFn->_ir3Bytecode.bytes, (size_t)fsBytes);
    nm_v2_resource_mark_cpu_written(st->_dev, fsInfo.token_id, fsInfo.token_generation,
                                    fsInfo.token_kind, fsInfo.token_flags);

    NmV2RenderPipelineDesc tpl{};
    tpl.vs_token_id = vsInfo.token_id;
    tpl.vs_token_generation = vsInfo.token_generation;
    tpl.vs_token_kind = vsInfo.token_kind;
    tpl.vs_token_flags = vsInfo.token_flags;
    tpl.vs_constlen_vec4s = vsFn->_constlenVec4s;
    tpl.vs_instrlen = vsFn->_instrlenBlocks ? vsFn->_instrlenBlocks : (uint32_t)((vsBytes + 127u) / 128u);
    tpl.vs_full_regs = vsFn->_fullRegs;
    tpl.vs_half_regs = vsFn->_halfRegs;
    tpl.vs_branchstack = vsFn->_branchstack;
    tpl.vs_flags = vsFn->_shaderFlags;

    tpl.fs_token_id = fsInfo.token_id;
    tpl.fs_token_generation = fsInfo.token_generation;
    tpl.fs_token_kind = fsInfo.token_kind;
    tpl.fs_token_flags = fsInfo.token_flags;
    tpl.fs_constlen_vec4s = fsFn->_constlenVec4s;
    tpl.fs_instrlen = fsFn->_instrlenBlocks ? fsFn->_instrlenBlocks : (uint32_t)((fsBytes + 127u) / 128u);
    tpl.fs_full_regs = fsFn->_fullRegs;
    tpl.fs_half_regs = fsFn->_halfRegs;
    tpl.fs_branchstack = fsFn->_branchstack;
    tpl.fs_flags = fsFn->_shaderFlags;

    BOOL linkedFromAir = NO;
    NmV2RenderPipelineLinkageExt linkExt{};
    linkExt.layer_loc = 255u;
    linkExt.viewport_loc = 255u;
    linkExt.primid_loc = 255u;
    linkExt.viewid_loc = 255u;
    linkExt.fs_face_regid = 0xFCu;
    linkExt.fs_sample_id_regid = 0xFCu;
    linkExt.fs_sample_mask_in_regid = 0xFCu;
    linkExt.fs_coord_xy_regid = 0xFCu;
    linkExt.fs_coord_zw_regid = 0xFCu;
    linkExt.fs_stencilref_regid = 0xFCu;
    for (int i = 0; i < 7; ++i) linkExt.fs_ij_regid[i] = 0xFCu;

    NmV2RenderPipelineExt2 ext2{};
    ext2.clip_dist_03_loc = 255u;
    ext2.clip_dist_47_loc = 255u;
    ext2.vs_driver_param_offset_vec4 = vsFn->_vsDriverParamOffsetVec4;
    ext2.vs_driver_param_dwords = vsFn->_vsDriverParamDwords;
    if (vsFn->_vsWritesPsize) ext2.ext2_flags |= NM_V2_RP_EXT2_HAS_PSIZE;
    if (descriptor.isAlphaToCoverageEnabled) ext2.ext2_flags |= NM_V2_RP_EXT2_ALPHA_TO_COVERAGE;
    if (descriptor.isAlphaToOneEnabled) ext2.ext2_flags |= NM_V2_RP_EXT2_ALPHA_TO_ONE;
    if (!descriptor.isRasterizationEnabled) ext2.ext2_flags |= NM_V2_RP_EXT2_RASTER_DISCARD;

    // A-P0.2 / B2-P0.3: Ensure VS & FS device-level PVT_MEM scratch BOs when shaders spill.
    NMV2TransientBO *vsPvtBO = nil;
    NMV2TransientBO *fsPvtBO = nil;
    if (vsFn->_pvtmemSizeBytes > 0u) {
        uint32_t perItem = 0u, perSp = 0u;
        uint64_t totalBo = 0ULL;
        if (!nm_v2_compute_a740_pvtmem_layout(vsFn->_pvtmemSizeBytes, &perItem, &perSp, &totalBo) ||
            !(vsPvtBO = [st _ensurePvtMemBOForTotalBytes:totalBo perWave:vsFn->_pvtmemPerWave])) {
            nm_v2_resource_destroy(st->_dev, vsInfo.token_id, vsInfo.token_generation, vsInfo.token_kind, vsInfo.token_flags);
            nm_v2_resource_destroy(st->_dev, fsInfo.token_id, fsInfo.token_generation, fsInfo.token_kind, fsInfo.token_flags);
            if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate VS PVT_MEM scratch BO");
            return nil;
        }
        ext2.vs_pvtmem_va = vsPvtBO->_res.gpu_va;
        ext2.vs_pvtmem_size_per_item = perItem;
        ext2.vs_pvtmem_total_size = perSp;
        if (vsFn->_pvtmemPerWave) ext2.ext2_flags |= NM_V2_RP_EXT2_VS_PVT_PER_WAVE;
    }
    if (fsFn->_pvtmemSizeBytes > 0u) {
        uint32_t perItem = 0u, perSp = 0u;
        uint64_t totalBo = 0ULL;
        if (!nm_v2_compute_a740_pvtmem_layout(fsFn->_pvtmemSizeBytes, &perItem, &perSp, &totalBo) ||
            !(fsPvtBO = [st _ensurePvtMemBOForTotalBytes:totalBo perWave:fsFn->_pvtmemPerWave])) {
            nm_v2_resource_destroy(st->_dev, vsInfo.token_id, vsInfo.token_generation, vsInfo.token_kind, vsInfo.token_flags);
            nm_v2_resource_destroy(st->_dev, fsInfo.token_id, fsInfo.token_generation, fsInfo.token_kind, fsInfo.token_flags);
            if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"failed to allocate FS PVT_MEM scratch BO");
            return nil;
        }
        ext2.fs_pvtmem_va = fsPvtBO->_res.gpu_va;
        ext2.fs_pvtmem_size_per_item = perItem;
        ext2.fs_pvtmem_total_size = perSp;
        if (fsFn->_pvtmemPerWave) ext2.ext2_flags |= NM_V2_RP_EXT2_FS_PVT_PER_WAVE;
    }

#if NM_V2_HAS_AIR_COMPILER
    if (vsFn->_hasAirCompiled && (fsFn->_hasAirCompiled || synthesizedEmptyDepthFs)) {
        NmAirReflection emptyFsRefl{};
        emptyFsRefl.stage = NM_AIR_STAGE_FRAGMENT;
        emptyFsRefl.fs_face_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_sample_id_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_sample_mask_in_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_coord_xy_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_coord_zw_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_depth_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_smask_out_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_stencilref_regid = NM_AIR_INVALID_REGID;
        emptyFsRefl.fs_primid_loc = 255u;
        emptyFsRefl.fs_viewid_loc = 255u;
        for (int i = 0; i < 8; ++i) emptyFsRefl.fs_mrt_regid[i] = NM_AIR_INVALID_REGID;
        for (int i = 0; i < 7; ++i) emptyFsRefl.fs_ij_regid[i] = NM_AIR_INVALID_REGID;
        const NmAirReflection *fsReflPtr =
            fsFn->_hasAirCompiled ? &fsFn->_airCompiled.reflection : &emptyFsRefl;
        NmAirVsFsLinkage link{};
        const NmAirStatus linkSt = nm_air_link_vs_fs(&vsFn->_airCompiled.reflection, fsReflPtr, &link);
        if (linkSt != NM_AIR_OK) {
            // D1-P0.1: NEVER silently fall back to broken legacy 4-slot linkage when AIR VS-FS link fails!
            nm_v2_diag_logf("nm_air_link_vs_fs FAILED status=%d vs=%s fs=%s",
                            (int)linkSt, vsFn->_name.UTF8String ?: "", fsFn->_name.UTF8String ?: "");
            nm_v2_resource_destroy(st->_dev, vsInfo.token_id, vsInfo.token_generation, vsInfo.token_kind, vsInfo.token_flags);
            nm_v2_resource_destroy(st->_dev, fsInfo.token_id, fsInfo.token_generation, fsInfo.token_kind, fsInfo.token_flags);
            if (error) {
                *error = nm_make_error(
                    NM_V2_ERR_UNSUPPORTED,
                    [NSString stringWithFormat:@"VS/FS AIR linkage failed (status=%d, vs=%@, fs=%@)",
                                               (int)linkSt, vsFn->_name ?: @"", fsFn->_name ?: @""]);
            }
            return nil;
        }
        tpl.vpc_stride = link.stride_in_vpc ? link.stride_in_vpc : 4u;
        tpl.pos_loc = link.pos_loc;
        tpl.psize_loc = link.psize_loc;
        if (link.psize_loc != 255u) ext2.ext2_flags |= NM_V2_RP_EXT2_HAS_PSIZE;
        tpl.num_nonpos_var = link.num_nonpos_var;
        tpl.vs_out_count = link.vs_out_count ? link.vs_out_count : 1u;
        for (int i = 0; i < 4; ++i) {
            tpl.vs_out_reg[i] = link.vs_out_reg[i];
            tpl.vs_vpc_dst[i] = link.vs_vpc_dst[i];
        }
        // P0-1: Populate full 32-output VS->VPC->FS linkage + FS sysvals without truncation.
        linkExt.flags = fsFn->_fsLinkFlags | NM_LINK_FLAG_HAS_VARMASK;
        linkExt.sp_out_reg_count = link.sp_out_reg_count;
        linkExt.sp_vpc_dst_count = link.sp_vpc_dst_count;
        linkExt.layer_loc = link.layer_loc;
        linkExt.viewport_loc = link.viewport_loc;
        linkExt.primid_loc = link.primid_loc;
        linkExt.viewid_loc = link.viewid_loc;
        linkExt.fs_fragcoord_compmask = fsFn->_fsFragcoordCompmask;
        linkExt.fs_face_regid = fsFn->_fsFaceRegid;
        linkExt.fs_sample_id_regid = fsFn->_fsSampleIdRegid;
        linkExt.fs_sample_mask_in_regid = fsFn->_fsSampleMaskInRegid;
        linkExt.fs_coord_xy_regid = fsFn->_fsCoordXyRegid;
        linkExt.fs_coord_zw_regid = fsFn->_fsCoordZwRegid;
        linkExt.fs_stencilref_regid = fsFn->_fsStencilrefRegid;
        for (int i = 0; i < 7; ++i) linkExt.fs_ij_regid[i] = fsFn->_fsIjRegid[i];
        for (int i = 0; i < 16; ++i) linkExt.vs_out_reg[i] = link.vs_out_reg[i];
        for (int i = 0; i < 8; ++i) {
            linkExt.vs_vpc_dst[i] = link.vs_vpc_dst[i];
            linkExt.vpc_interp_mode[i] = link.vpc_interp_mode[i];
            linkExt.vpc_ps_repl_mode[i] = link.vpc_ps_repl_mode[i];
        }
        for (int i = 0; i < 4; ++i) linkExt.varmask[i] = link.varmask[i];
        ext2.clip_mask = link.clip_mask & 0xFFu;
        ext2.clip_dist_03_loc = link.clip_dist_03_loc;
        ext2.clip_dist_47_loc = link.clip_dist_47_loc;
        linkedFromAir = YES;
    }
#endif
    if (!linkedFromAir) {
        tpl.vpc_stride = vsFn->_vpcStride ? vsFn->_vpcStride : 4u;
        tpl.pos_loc = vsFn->_posLoc;
        // CRITICAL (#199.2): NEVER use ternary `?:` on regids or psize_loc — r0.x == 0 is valid!
        tpl.psize_loc = vsFn->_psizeLoc;
        tpl.num_nonpos_var = vsFn->_numNonposVar;
        tpl.vs_out_count = vsFn->_vsOutCount ? vsFn->_vsOutCount : 1u;
        for (int i = 0; i < 4; ++i) {
            tpl.vs_out_reg[i] = vsFn->_vsOutReg[i];
            tpl.vs_vpc_dst[i] = vsFn->_vsVpcDst[i];
        }
    }
    // CRITICAL (#199.2): copy regids directly; NMV2Function -init sets unused sentinel to 0xFC.
    tpl.vfd_vertex_regid = vsFn->_vfdVertexRegid;
    tpl.vfd_instance_regid = vsFn->_vfdInstanceRegid;
    tpl.ps_ij_persp_pixel_regid = fsFn->_psIjPerspPixelRegid;
    tpl.ps_output_regid = fsFn->_psOutputRegid;
    tpl.ps_sysval_regs = fsFn->_psSysvalRegs;
    tpl.cull_mode = NM_CULL_NONE;
    // Pass D1/D2 P1: Metal default front-facing winding is MTLWindingClockwise (1).
    tpl.front_facing_cw = 1u;
    tpl.sample_count = sampleCount;
    tpl.color_write_mask = colorWriteMask;
    tpl.mrt0_format = mrt0Fmt;
    tpl.blend_enable = blendEnable;
    tpl.src_rgb_factor = srcRgb;
    tpl.dst_rgb_factor = dstRgb;
    tpl.rgb_blend_op = rgbOp;
    tpl.src_alpha_factor = srcAlpha;
    tpl.dst_alpha_factor = dstAlpha;
    tpl.alpha_blend_op = alphaOp;

    NMV2RenderPipelineState *pso = [[NMV2RenderPipelineState alloc] init];
    pso->_device = (id<MTLDevice>)self;
    pso->_backendBox = st->_backendBox;
    pso->_vertexFunction = vsFn;
    pso->_fragmentFunction = fsFn;
    pso->_vertexLinkedFunctions = [vsResolvedLinked copy];
    pso->_fragmentLinkedFunctions = [fsResolvedLinked copy];
    pso->_vsRes = vsInfo;
    pso->_fsRes = fsInfo;
    pso->_vsPvtMemBO = vsPvtBO;
    pso->_fsPvtMemBO = fsPvtBO;
    pso->_descTemplate = tpl;
    pso->_mrtExt = mrtExt;
    // #237.2: ALWAYS pass mrtExt (including mrt_count == 0 for depth-only PSOs) so pm4-a740
    // explicitly zeroes all 8 MRTs and never leaks stale MRT0..7 state across PSO switches!
    pso->_hasMrtExt = YES;
    pso->_linkageExt = linkExt;
    pso->_hasLinkageExt = linkedFromAir;
    pso->_ext2 = ext2;
    pso->_hasExt2 = YES;
    pso->_fsPrefetch = fsFn->_fsPrefetch;
    pso->_vsConstsUboIdx = vsFn->_constsUboIdx;
    pso->_vsConstantDataOffset = vsFn->_constantDataOffset;
    pso->_vsConstantDataSize = vsFn->_constantDataSize;
    pso->_fsConstsUboIdx = fsFn->_constsUboIdx;
    pso->_fsConstantDataOffset = fsFn->_constantDataOffset;
    pso->_fsConstantDataSize = fsFn->_constantDataSize;
    pso->_vsImmWords = vsFn->_immWordsData;
    pso->_vsImmConstOffsetVec4 = vsFn->_immConstOffsetVec4;
    pso->_fsImmWords = fsFn->_immWordsData;
    pso->_fsImmConstOffsetVec4 = fsFn->_immConstOffsetVec4;
    pso->_uboSlotMask = vsFn->_uboSlotMask | fsFn->_uboSlotMask;
    pso->_rwBufSlotMask = vsFn->_rwBufSlotMask | fsFn->_rwBufSlotMask;
    pso->_rwTexSlotMaskLo = vsFn->_rwTexSlotMaskLo | fsFn->_rwTexSlotMaskLo;
    pso->_rwTexSlotMaskHi = vsFn->_rwTexSlotMaskHi | fsFn->_rwTexSlotMaskHi;
    pso->_vsUboSlotMask = vsFn->_uboSlotMask;
    pso->_vsRwBufSlotMask = vsFn->_rwBufSlotMask;
    pso->_vsRwTexSlotMaskLo = vsFn->_rwTexSlotMaskLo;
    pso->_vsRwTexSlotMaskHi = vsFn->_rwTexSlotMaskHi;
    pso->_fsUboSlotMask = fsFn->_uboSlotMask;
    pso->_fsRwBufSlotMask = fsFn->_rwBufSlotMask;
    pso->_fsRwTexSlotMaskLo = fsFn->_rwTexSlotMaskLo;
    pso->_fsRwTexSlotMaskHi = fsFn->_rwTexSlotMaskHi;
    pso->_fsFbFetchMask = fsFn->_fbFetchMask;
    pso->_usesArgbufSlots = (vsFn->_usesArgbufSlots || fsFn->_usesArgbufSlots);
    pso->_vsUsesArgbufSlots = vsFn->_usesArgbufSlots;
    pso->_fsUsesArgbufSlots = fsFn->_usesArgbufSlots;
    pso->_fsUsesDescSet1 = fsFn->_usesDescSet1;
    pso->_hasBindingReflection = (vsFn->_hasBindingReflection && fsFn->_hasBindingReflection);
    pso->_vsHasBindingReflection = vsFn->_hasBindingReflection;
    pso->_fsHasBindingReflection = fsFn->_hasBindingReflection;
    pso->_inlineSamplerCount = 0;
    pso->_vsInlineSamplerCount = 0;
    pso->_fsInlineSamplerCount = 0;
    for (uint32_t i = 0; i < vsFn->_inlineSamplerCount && pso->_vsInlineSamplerCount < kNMV2MaxInlineSamplers; ++i) {
        pso->_vsInlineSamplers[pso->_vsInlineSamplerCount++] = vsFn->_inlineSamplers[i];
        if (pso->_inlineSamplerCount < kNMV2MaxInlineSamplers) {
            pso->_inlineSamplers[pso->_inlineSamplerCount++] = vsFn->_inlineSamplers[i];
        }
    }
    for (uint32_t i = 0; i < fsFn->_inlineSamplerCount && pso->_fsInlineSamplerCount < kNMV2MaxInlineSamplers; ++i) {
        pso->_fsInlineSamplers[pso->_fsInlineSamplerCount++] = fsFn->_inlineSamplers[i];
        if (pso->_inlineSamplerCount < kNMV2MaxInlineSamplers) {
            pso->_inlineSamplers[pso->_inlineSamplerCount++] = fsFn->_inlineSamplers[i];
        }
    }
    pso->_vertexBindingCount = bindingCount;
    for (uint32_t i = 0; i < bindingCount; ++i) {
        pso->_vertexBindingSlotMap[i] = bindingSlotMap[i];
        pso->_vertexBindingStrides[i] = bindingStrides[i];
        pso->_vertexBindingPerInstance[i] = bindingPerInstance[i];
    }
    pso->_vertexAttrCount = attrCount;
    for (uint32_t i = 0; i < attrCount; ++i) {
        pso->_vertexAttrs[i] = parsedAttrs[i];
    }
    pso->_label = [descriptor.label copy];
    @synchronized(st) {
        st->_pipelineCache[cacheKey] = pso;
    }
    return pso;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                                             error:(NSError **)error {
    (void)options;
    if (reflection) *reflection = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor error:&err];
        if (completionHandler) completionHandler(pso, err);
    });
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *err = nil;
        MTLRenderPipelineReflection *refl = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor
                                                                            options:options
                                                                         reflection:&refl
                                                                              error:&err];
        if (completionHandler) completionHandler(pso, refl, err);
    });
}

- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    NMV2SamplerState *s = [[NMV2SamplerState alloc] init];
    s->_device = (id<MTLDevice>)self;
    NmA740SamplerDescParams sp{};
    sp.max_anisotropy = 1u;
    sp.lod_min_clamp = 0.0f;
    sp.lod_max_clamp = 1000.0f;
    if (descriptor) {
        sp.min_filter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear)
            ? NM_A740_FILTER_LINEAR : NM_A740_FILTER_NEAREST;
        sp.mag_filter = (descriptor.magFilter == MTLSamplerMinMagFilterLinear)
            ? NM_A740_FILTER_LINEAR : NM_A740_FILTER_NEAREST;
        switch (descriptor.mipFilter) {
            case MTLSamplerMipFilterNearest: sp.mip_filter = NM_A740_MIP_NEAREST; break;
            case MTLSamplerMipFilterLinear:  sp.mip_filter = NM_A740_MIP_LINEAR; break;
            default:                         sp.mip_filter = NM_A740_MIP_NONE; break;
        }
        sp.max_anisotropy = descriptor.maxAnisotropy ? (uint32_t)descriptor.maxAnisotropy : 1u;
        sp.addr_s = nm_v2_map_sampler_addr(descriptor.sAddressMode);
        sp.addr_t = nm_v2_map_sampler_addr(descriptor.tAddressMode);
        sp.addr_r = nm_v2_map_sampler_addr(descriptor.rAddressMode);
        if (descriptor.compareFunction != MTLCompareFunctionNever) {
            sp.compare_enable = 1u;
            sp.compare_func = nm_v2_map_compare_func(descriptor.compareFunction);
        }
        sp.unnormalized_coords = descriptor.normalizedCoordinates ? 0u : 1u;
        sp.border_color = nm_v2_map_sampler_border(descriptor.borderColor);
        sp.lod_min_clamp = descriptor.lodMinClamp;
        sp.lod_max_clamp = descriptor.lodMaxClamp;
        s->_label = [descriptor.label copy];
    }
    if (nm_a740_pack_sampler_descriptor(&sp, s->_a740Descriptor) != NM_EMIT_OK) {
        return nil;
    }
    return s;
}

- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    NMV2DepthStencilState *ds = [[NMV2DepthStencilState alloc] init];
    ds->_device = (id<MTLDevice>)self;
    if (descriptor) {
        ds->_depthCompareFunc = nm_v2_map_compare_func(descriptor.depthCompareFunction);
        ds->_depthWriteEnable = descriptor.isDepthWriteEnabled ? 1u : 0u;
        ds->_depthTestEnable =
            (descriptor.depthCompareFunction != MTLCompareFunctionAlways || descriptor.isDepthWriteEnabled)
                ? 1u
                : 0u;
        // Pass D1/D2 P1: NEVER mirror front onto back when backFaceStencil == nil!
        // Leaving back nil packs 0 (disabled) for back-face stencil while keeping front enabled.
        MTLStencilDescriptor *front = descriptor.frontFaceStencil;
        MTLStencilDescriptor *back = descriptor.backFaceStencil;
        ds->_stencilEnable = (front != nil || back != nil) ? 1u : 0u;
        ds->_stencilFrontWord = nm_v2_pack_stencil_word(front);
        ds->_stencilBackWord = nm_v2_pack_stencil_word(back);
        ds->_stencilFrontReadMask = (uint8_t)(front ? (front.readMask & 0xFFu) : 0xFFu);
        ds->_stencilBackReadMask = (uint8_t)(back ? (back.readMask & 0xFFu) : 0xFFu);
        ds->_stencilFrontWriteMask = (uint8_t)(front ? (front.writeMask & 0xFFu) : 0x00u);
        ds->_stencilBackWriteMask = (uint8_t)(back ? (back.writeMask & 0xFFu) : 0x00u);
        ds->_label = [descriptor.label copy];
    } else {
        ds->_depthCompareFunc = NM_COMPARE_ALWAYS;
        ds->_stencilFrontReadMask = 0xFFu;
        ds->_stencilBackReadMask = 0xFFu;
        ds->_stencilFrontWriteMask = 0x00u;
        ds->_stencilBackWriteMask = 0x00u;
    }
    return ds;
}

- (id<MTLEvent>)newEvent {
    NMV2Event *ev = [[NMV2Event alloc] init];
    ev->_device = (id<MTLDevice>)self;
    NMV2DeviceState *st = nm_v2_state(self);
    if (st && st->_dev) {
        ev->_backendBox = st->_backendBox;
        NmV2ResourceInfo info{};
        if (nm_v2_resource_alloc(st->_dev, NM_RES_BUFFER, 4096, 4096, NM_FMT_NONE,
                                 4096, 1, 4096, 0, &info) == NM_V2_OK) {
            if (info.cpu_ptr) {
                memset(info.cpu_ptr, 0, 64);
                nm_v2_resource_mark_cpu_written(st->_dev, info.token_id, info.token_generation,
                                                info.token_kind, info.token_flags);
            }
            ev->_eventRes = info;
        }
    }
    return ev;
}

- (id<MTLEvent>)newEventWithOptions:(NSInteger)options {
    (void)options;
    return [self newEvent];
}

- (id<MTLSharedEvent>)newSharedEvent {
    NMV2SharedEvent *ev = [[NMV2SharedEvent alloc] init];
    ev->_device = (id<MTLDevice>)self;
    NMV2DeviceState *st = nm_v2_state(self);
    if (st && st->_dev) {
        ev->_backendBox = st->_backendBox;
        NmV2ResourceInfo info{};
        if (nm_v2_resource_alloc(st->_dev, NM_RES_BUFFER, 4096, 4096, NM_FMT_NONE,
                                 4096, 1, 4096, 0, &info) == NM_V2_OK) {
            if (info.cpu_ptr) {
                memset(info.cpu_ptr, 0, 64);
                nm_v2_resource_mark_cpu_written(st->_dev, info.token_id, info.token_generation,
                                                info.token_kind, info.token_flags);
            }
            ev->_eventRes = info;
        }
    }
    return ev;
}

- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSInteger)options {
    (void)options;
    return [self newSharedEvent];
}

- (id<MTLFence>)newFence {
    NMV2Fence *f = [[NMV2Fence alloc] init];
    f->_device = (id<MTLDevice>)self;
    return f;
}

- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                 error:(NSError **)error {
    (void)descriptor;
    // Contract 7 honesty: do not return a fake empty binary archive claiming success.
    if (error) {
        *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"MTLBinaryArchive is unsupported");
    }
    return nil;
}

@end

static void nm_v2_register_spi_protocols(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        struct Entry {
            const char *className;
            const char *protoName;
        };
        const Entry entries[] = {
            {"NMV2CommandQueue", "MTLCommandQueueSPI"},
            {"NMV2CommandBuffer", "MTLCommandBufferSPI"},
            {"NMV2Buffer", "MTLResourceSPI"},
            {"NMV2Buffer", "MTLBufferSPI"},
            {"NMV2Texture", "MTLResourceSPI"},
            {"NMV2Texture", "MTLTextureSPI"},
            {"NMV2Heap", "MTLHeapSPI"},
            {"NMV2RenderCommandEncoder", "MTLRenderCommandEncoderSPI"},
            {"NMV2ComputeCommandEncoder", "MTLComputeCommandEncoderSPI"},
            {"NMV2BlitCommandEncoder", "MTLBlitCommandEncoderSPI"},
            {"NMV2RenderPipelineState", "MTLRenderPipelineStateSPI"},
            {"NMV2ComputePipelineState", "MTLComputePipelineStateSPI"},
            {"NMV2SamplerState", "MTLSamplerStateSPI"},
            {"NMV2DepthStencilState", "MTLDepthStencilStateSPI"},
            {"NMV2Fence", "MTLFenceSPI"},
            {"NMV2Event", "MTLEventSPI"},
            {"NMV2SharedEvent", "MTLEventSPI"},
            {"NMV2SharedEvent", "MTLSharedEventSPI"},
            {"NMV2Library", "MTLLibrarySPI"},
            {"NMV2Function", "MTLFunctionSPI"},
            {"NMV2ResourceGroup", "MTLResourceGroupSPI"},
            {"NMV2VisibleFunctionTable", "MTLResourceSPI"},
            {"NMV2VisibleFunctionTable", "MTLVisibleFunctionTableSPI"},
        };
        for (const Entry &e : entries) {
            Class c = objc_getClass(e.className);
            Protocol *p = objc_getProtocol(e.protoName);
            if (c && p) {
                class_addProtocol(c, p);
            }
        }
    });
}

static Class nm_v2_metal_device_class(void) {
    static Class deviceCls = Nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        nm_v2_register_spi_protocols();
        Class base = objc_getClass("_MTLDevice");
        if (!base) base = [NSObject class];
        Class cls = objc_allocateClassPair(base, "NMV2MetalDevice", 0);
        if (!cls) {
            cls = objc_getClass("NMV2MetalDevice");
            deviceCls = cls;
            return;
        }
        unsigned count = 0;
        Method *methods = class_copyMethodList([NMV2DeviceMethods class], &count);
        for (unsigned i = 0; i < count; ++i) {
            class_addMethod(cls, method_getName(methods[i]), method_getImplementation(methods[i]),
                            method_getTypeEncoding(methods[i]));
        }
        free(methods);
        class_addProtocol(cls, @protocol(MTLDevice));
        if (Protocol *spi = objc_getProtocol("MTLDeviceSPI")) {
            class_addProtocol(cls, spi);
        }
        class_addMethod(object_getClass(cls), @selector(resolveInstanceMethod:),
                        (IMP)nm_v2_resolve_iogpu_instance_method, "B24@0:8:16");
        objc_registerClassPair(cls);
        deviceCls = cls;
    });
    return deviceCls;
}

@implementation NativeAdrenoMetalDevice

- (instancetype)initWithAcceleratorPort:(io_service_t)port {
    // Keep this IOGPUMetalDevice discovery shell alive forever because -[IOGPUMetalDevice dealloc]
    // crashes tearing down uninitialized _deviceRef state when IOGPUMetalDevice's own private
    // initializer was not run. The registered Metal device returned to callers is our separate
    // dynamically-subclassed _MTLDevice instance (`NMV2MetalDevice`, #179.4).
    static NSMutableArray *keptShells = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ keptShells = [[NSMutableArray alloc] init]; });
    @synchronized(keptShells) {
        [keptShells addObject:self];
    }

    if (!port || !nm_check_publish_marker()) {
        return nil;
    }
    NMV2DeviceState *state = [[NMV2DeviceState alloc] initWithAcceleratorPort:port];
    if (!state) {
        return nil;
    }
    Class cls = nm_v2_metal_device_class();
    if (!cls) {
        return nil;
    }
    id deviceObj = [[cls alloc] init];
    if (!deviceObj) {
        return nil;
    }
    objc_setAssociatedObject(deviceObj, &kNMV2DeviceStateKey, state,
                             OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return (NativeAdrenoMetalDevice *)deviceObj;
}

@end

#pragma clang diagnostic pop
