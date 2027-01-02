// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal descriptor canonicalization & pipeline cache key hashing for MTLBinaryArchive.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>

void nmba_hash_mtl_fc_values(MTLFunctionConstantValues *cv, uint8_t outHash[32]);

void nmba_finalize_compute_pipeline_key(uint32_t chipId,
                                        uint32_t abiVersion,
                                        const char *compilerRev,
                                        const uint8_t csStageKey[32],
                                        MTLComputePipelineDescriptor *descriptor,
                                        std::array<uint8_t, 32> &outPipeKey);

void nmba_finalize_render_pipeline_key(uint32_t chipId,
                                       uint32_t abiVersion,
                                       const char *compilerRev,
                                       const uint8_t vsStageKey[32],
                                       BOOL hasFs,
                                       const uint8_t fsStageKey[32],
                                       uint32_t reqSamples,
                                       uint32_t effSamples,
                                       MTLRenderPipelineDescriptor *descriptor,
                                       std::array<uint8_t, 32> &outPipeKey);
