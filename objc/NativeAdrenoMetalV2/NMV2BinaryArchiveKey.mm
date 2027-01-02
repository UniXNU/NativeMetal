// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "NMV2BinaryArchiveKey.h"
#include "NMV2BinaryArchiveCodec.h"

#if __has_include("air_to_nir/le_codec.hpp")
#include "air_to_nir/le_codec.hpp"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/le_codec.hpp"
#endif

#import <objc/message.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

uint32_t nmba_mtl_data_type_byte_size(MTLDataType dt) {
    switch (dt) {
        case MTLDataTypeBool:
        case MTLDataTypeChar:
        case MTLDataTypeUChar:   return 1u;
        case MTLDataTypeBool2:
        case MTLDataTypeChar2:
        case MTLDataTypeUChar2:
        case MTLDataTypeShort:
        case MTLDataTypeUShort:
        case MTLDataTypeHalf:
        case MTLDataTypeBFloat:  return 2u;
        case MTLDataTypeBool3:
        case MTLDataTypeChar3:
        case MTLDataTypeUChar3:  return 3u;
        case MTLDataTypeBool4:
        case MTLDataTypeChar4:
        case MTLDataTypeUChar4:
        case MTLDataTypeShort2:
        case MTLDataTypeUShort2:
        case MTLDataTypeHalf2:
        case MTLDataTypeBFloat2:
        case MTLDataTypeInt:
        case MTLDataTypeUInt:
        case MTLDataTypeFloat:   return 4u;
        case MTLDataTypeShort3:
        case MTLDataTypeUShort3:
        case MTLDataTypeHalf3:
        case MTLDataTypeBFloat3: return 6u;
        case MTLDataTypeShort4:
        case MTLDataTypeUShort4:
        case MTLDataTypeHalf4:
        case MTLDataTypeBFloat4:
        case MTLDataTypeInt2:
        case MTLDataTypeUInt2:
        case MTLDataTypeFloat2:
        case MTLDataTypeLong:
        case MTLDataTypeULong:   return 8u;
        case MTLDataTypeInt3:
        case MTLDataTypeUInt3:
        case MTLDataTypeFloat3:  return 12u;
        case MTLDataTypeInt4:
        case MTLDataTypeUInt4:
        case MTLDataTypeFloat4:
        case MTLDataTypeLong2:
        case MTLDataTypeULong2:  return 16u;
        case MTLDataTypeLong3:
        case MTLDataTypeULong3:  return 24u;
        case MTLDataTypeLong4:
        case MTLDataTypeULong4:  return 32u;
        default:                 return 0u;
    }
}

void nmba_append_common_key_prefix(std::vector<uint8_t> &buf,
                                   uint32_t entryKind,
                                   uint32_t chipId,
                                   uint32_t abiVersion,
                                   const char *compilerRev) {
    static constexpr char kDom[] = "NMBA-PIPE-KEY-V1";
    nm::le::put_bytes(buf, kDom, sizeof(kDom));
    nm::le::put_u32(buf, entryKind);
    nm::le::put_u32(buf, chipId);
    nm::le::put_u32(buf, abiVersion);
    nm::le::put_lstr(buf, std::string(compilerRev ? compilerRev : ""));
    const char *ir3Dbg = std::getenv("IR3_SHADER_DEBUG");
    nm::le::put_lstr(buf, std::string(ir3Dbg ? ir3Dbg : ""));
}

void nmba_append_buffer_mutabilities(std::vector<uint8_t> &buf,
                                     MTLPipelineBufferDescriptorArray *buffers) {
    for (NSUInteger i = 0u; i < 31u; ++i) {
        MTLPipelineBufferDescriptor *bd = buffers ? buffers[i] : nil;
        nm::le::put_u32(buf, bd ? static_cast<uint32_t>(bd.mutability) : 0u);
    }
}

} // namespace

void nmba_hash_mtl_fc_values(MTLFunctionConstantValues *cv, uint8_t outHash[32]) {
    std::vector<uint8_t> buf;
    static constexpr char kTag[] = "NMBA-FCV-V1";
    nm::le::put_bytes(buf, kTag, sizeof(kTag));
    if (cv) {
        SEL sIdx = NSSelectorFromString(@"index");
        SEL sName = NSSelectorFromString(@"name");
        SEL sType = NSSelectorFromString(@"dataType");
        SEL sData = NSSelectorFromString(@"data");
        struct CanonFc {
            uint32_t dt = 0u;
            uint32_t sz = 0u;
            uint8_t bytes[32]{};
        };
        std::map<std::string, CanonFc> namedMap;
        SEL namSel = NSSelectorFromString(@"newNamedConstantArray");
        if ([cv respondsToSelector:namSel]) {
            NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(cv, namSel));
            for (id item in arr) {
                if (![item respondsToSelector:sName] || ![item respondsToSelector:sType] ||
                    ![item respondsToSelector:sData]) {
                    continue;
                }
                NSString *nm = ((NSString *(*)(id, SEL))objc_msgSend)(item, sName);
                const MTLDataType dt = ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType);
                const void *ptr = ((const void *(*)(id, SEL))objc_msgSend)(item, sData);
                const uint32_t sz = nmba_mtl_data_type_byte_size(dt);
                if (!nm || !ptr || sz == 0u || sz > 32u) continue;
                CanonFc cf{};
                cf.dt = static_cast<uint32_t>(dt);
                cf.sz = sz;
                std::memcpy(cf.bytes, ptr, sz);
                namedMap[std::string(nm.UTF8String ?: "")] = cf;
            }
        }
        std::map<uint32_t, CanonFc> indexedMap;
        SEL idxSel = NSSelectorFromString(@"newIndexedConstantArray");
        if ([cv respondsToSelector:idxSel]) {
            NSArray *arr = CFBridgingRelease(((void *(*)(id, SEL))objc_msgSend)(cv, idxSel));
            for (id item in arr) {
                if (![item respondsToSelector:sIdx] || ![item respondsToSelector:sType] ||
                    ![item respondsToSelector:sData]) {
                    continue;
                }
                const NSUInteger idx = ((NSUInteger (*)(id, SEL))objc_msgSend)(item, sIdx);
                const MTLDataType dt = ((MTLDataType (*)(id, SEL))objc_msgSend)(item, sType);
                const void *ptr = ((const void *(*)(id, SEL))objc_msgSend)(item, sData);
                const uint32_t sz = nmba_mtl_data_type_byte_size(dt);
                if (!ptr || sz == 0u || sz > 32u) continue;
                CanonFc cf{};
                cf.dt = static_cast<uint32_t>(dt);
                cf.sz = sz;
                std::memcpy(cf.bytes, ptr, sz);
                indexedMap[static_cast<uint32_t>(idx)] = cf;
            }
        }
        nm::le::put_u32(buf, static_cast<uint32_t>(namedMap.size()));
        for (const auto &[k, v] : namedMap) {
            nm::le::put_lstr(buf, k);
            nm::le::put_u32(buf, v.dt);
            nm::le::put_u32(buf, v.sz);
            nm::le::put_bytes(buf, v.bytes, v.sz);
        }
        nm::le::put_u32(buf, static_cast<uint32_t>(indexedMap.size()));
        for (const auto &[idx, v] : indexedMap) {
            nm::le::put_u32(buf, idx);
            nm::le::put_u32(buf, v.dt);
            nm::le::put_u32(buf, v.sz);
            nm::le::put_bytes(buf, v.bytes, v.sz);
        }
    }
    nmba_sha256_bytes(buf.data(), buf.size(), outHash);
}

void nmba_finalize_compute_pipeline_key(uint32_t chipId,
                                        uint32_t abiVersion,
                                        const char *compilerRev,
                                        const uint8_t csStageKey[32],
                                        MTLComputePipelineDescriptor *descriptor,
                                        std::array<uint8_t, 32> &outPipeKey) {
    std::vector<uint8_t> buf;
    buf.reserve(512u);
    nmba_append_common_key_prefix(buf, kNMV2ArchiveEntryCompute, chipId, abiVersion, compilerRev);
    nm::le::put_bytes(buf, csStageKey, 32u);
    nm::le::put_u8(buf, descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth ? 1u : 0u);
    nm::le::put_u32(buf, static_cast<uint32_t>(descriptor.maxTotalThreadsPerThreadgroup));
    nm::le::put_u32(buf, static_cast<uint32_t>(descriptor.maxCallStackDepth));
    nm::le::put_u8(buf, descriptor.supportIndirectCommandBuffers ? 1u : 0u);
    MTLStageInputOutputDescriptor *sio = descriptor.stageInputDescriptor;
    if (sio) {
        nm::le::put_u8(buf, 1u);
        nm::le::put_u32(buf, static_cast<uint32_t>(sio.indexType));
        nm::le::put_u32(buf, static_cast<uint32_t>(sio.indexBufferIndex));
        for (NSUInteger a = 0u; a < 31u; ++a) {
            MTLAttributeDescriptor *ad = sio.attributes[a];
            if (ad && ad.format != MTLAttributeFormatInvalid) {
                nm::le::put_u32(buf, static_cast<uint32_t>(a));
                nm::le::put_u32(buf, static_cast<uint32_t>(ad.format));
                nm::le::put_u32(buf, static_cast<uint32_t>(ad.offset));
                nm::le::put_u32(buf, static_cast<uint32_t>(ad.bufferIndex));
            }
        }
        nm::le::put_u32(buf, 0xFFFFFFFFu);
        for (NSUInteger l = 0u; l < 31u; ++l) {
            MTLBufferLayoutDescriptor *ld = sio.layouts[l];
            if (ld && (ld.stride != 0u || ld.stepFunction != MTLStepFunctionConstant || ld.stepRate != 1u)) {
                nm::le::put_u32(buf, static_cast<uint32_t>(l));
                nm::le::put_u64(buf, static_cast<uint64_t>(ld.stride));
                nm::le::put_u32(buf, static_cast<uint32_t>(ld.stepFunction));
                nm::le::put_u32(buf, static_cast<uint32_t>(ld.stepRate));
            }
        }
        nm::le::put_u32(buf, 0xFFFFFFFFu);
    } else {
        nm::le::put_u8(buf, 0u);
    }
    nmba_append_buffer_mutabilities(buf, descriptor.buffers);
    nmba_sha256_bytes(buf.data(), buf.size(), outPipeKey.data());
}

void nmba_finalize_render_pipeline_key(uint32_t chipId,
                                       uint32_t abiVersion,
                                       const char *compilerRev,
                                       const uint8_t vsStageKey[32],
                                       BOOL hasFs,
                                       const uint8_t fsStageKey[32],
                                       uint32_t reqSamples,
                                       uint32_t effSamples,
                                       MTLRenderPipelineDescriptor *descriptor,
                                       std::array<uint8_t, 32> &outPipeKey) {
    std::vector<uint8_t> buf;
    buf.reserve(1024u);
    nmba_append_common_key_prefix(buf, kNMV2ArchiveEntryRender, chipId, abiVersion, compilerRev);
    nm::le::put_bytes(buf, vsStageKey, 32u);
    nm::le::put_u8(buf, hasFs ? 1u : 0u);
    if (hasFs) nm::le::put_bytes(buf, fsStageKey, 32u);

    // Vertex descriptor (attributes + layouts).
    MTLVertexDescriptor *vd = descriptor.vertexDescriptor;
    if (vd) {
        nm::le::put_u8(buf, 1u);
        uint32_t usedBufMask = 0u;
        for (NSUInteger a = 0u; a < 31u; ++a) {
            MTLVertexAttributeDescriptor *ad = vd.attributes[a];
            if (ad && ad.format != MTLVertexFormatInvalid) {
                nm::le::put_u32(buf, static_cast<uint32_t>(a));
                nm::le::put_u32(buf, static_cast<uint32_t>(ad.format));
                nm::le::put_u32(buf, static_cast<uint32_t>(ad.offset));
                nm::le::put_u32(buf, static_cast<uint32_t>(ad.bufferIndex));
                if (ad.bufferIndex < 31u) usedBufMask |= (1u << static_cast<uint32_t>(ad.bufferIndex));
            }
        }
        nm::le::put_u32(buf, 0xFFFFFFFFu);
        for (NSUInteger l = 0u; l < 31u; ++l) {
            MTLVertexBufferLayoutDescriptor *ld = vd.layouts[l];
            const bool active = ((usedBufMask & (1u << static_cast<uint32_t>(l))) != 0u) ||
                                (ld && (ld.stride != 0u || ld.stepFunction != MTLVertexStepFunctionPerVertex || ld.stepRate != 1u));
            if (ld && active) {
                nm::le::put_u32(buf, static_cast<uint32_t>(l));
                nm::le::put_u64(buf, static_cast<uint64_t>(ld.stride));
                nm::le::put_u32(buf, static_cast<uint32_t>(ld.stepFunction));
                nm::le::put_u32(buf, static_cast<uint32_t>(ld.stepRate));
            }
        }
        nm::le::put_u32(buf, 0xFFFFFFFFu);
    } else {
        nm::le::put_u8(buf, 0u);
    }

    // Color attachments 0..7 + depth/stencil formats.
    for (NSUInteger i = 0u; i < 8u; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = descriptor.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) {
            nm::le::put_u32(buf, 0u);
            continue;
        }
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.pixelFormat));
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.writeMask));
        nm::le::put_u8(buf, ca.isBlendingEnabled ? 1u : 0u);
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.sourceRGBBlendFactor));
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.destinationRGBBlendFactor));
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.rgbBlendOperation));
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.sourceAlphaBlendFactor));
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.destinationAlphaBlendFactor));
        nm::le::put_u32(buf, static_cast<uint32_t>(ca.alphaBlendOperation));
    }
    nm::le::put_u32(buf, static_cast<uint32_t>(descriptor.depthAttachmentPixelFormat));
    nm::le::put_u32(buf, static_cast<uint32_t>(descriptor.stencilAttachmentPixelFormat));

    // Sample count & rasterization options.
    nm::le::put_u32(buf, reqSamples);
    nm::le::put_u32(buf, effSamples);
    nm::le::put_u8(buf, descriptor.isAlphaToCoverageEnabled ? 1u : 0u);
    nm::le::put_u8(buf, descriptor.isAlphaToOneEnabled ? 1u : 0u);
    nm::le::put_u8(buf, descriptor.isRasterizationEnabled ? 1u : 0u);
    nm::le::put_u32(buf, static_cast<uint32_t>(descriptor.inputPrimitiveTopology));
    nm::le::put_u8(buf, descriptor.supportIndirectCommandBuffers ? 1u : 0u);

    BOOL logicOpEnabled = NO;
    uint32_t logicOpCode = 3u;
    {
        SEL enSel = sel_registerName("isLogicOperationEnabled");
        SEL opSel = sel_registerName("logicOperation");
        if ([descriptor respondsToSelector:enSel] && ((BOOL (*)(id, SEL))objc_msgSend)(descriptor, enSel)) {
            logicOpEnabled = YES;
            if ([descriptor respondsToSelector:opSel]) {
                logicOpCode = static_cast<uint32_t>(((NSUInteger (*)(id, SEL))objc_msgSend)(descriptor, opSel) & 0xFu);
            }
        }
    }
    BOOL openGLModeEnabled = NO;
    {
        SEL glModeSel = sel_registerName("openGLModeEnabled");
        if ([descriptor respondsToSelector:glModeSel]) {
            openGLModeEnabled = ((BOOL (*)(id, SEL))objc_msgSend)(descriptor, glModeSel);
        }
    }
    nm::le::put_u8(buf, logicOpEnabled ? 1u : 0u);
    nm::le::put_u32(buf, logicOpCode);
    nm::le::put_u8(buf, openGLModeEnabled ? 1u : 0u);
    nmba_append_buffer_mutabilities(buf, descriptor.vertexBuffers);
    nmba_append_buffer_mutabilities(buf, descriptor.fragmentBuffers);

    nmba_sha256_bytes(buf.data(), buf.size(), outPipeKey.data());
}
