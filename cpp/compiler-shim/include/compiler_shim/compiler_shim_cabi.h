/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Thin C ABI shim wrapping Mesa AIR -> SPIR-V -> NIR -> IR3 for Adreno 740 (0x43050a01).
 * Zero Turnip / Vulkan runtime linkage. Cache keys, concurrency, and timeouts live in Rust. */
#ifndef NATIVE_METAL_COMPILER_SHIM_CABI_H
#define NATIVE_METAL_COMPILER_SHIM_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "native_metal/resource_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NM_SPIRV_MAGIC UINT32_C(0x07230203)

typedef struct NmCompilerContext NmCompilerContext;

typedef enum NmShaderStage {
    NM_SHADER_STAGE_VERTEX   = 0,
    NM_SHADER_STAGE_FRAGMENT = 4,
    NM_SHADER_STAGE_COMPUTE  = 5,
} NmShaderStage;

typedef enum NmCompilerStatus {
    NM_COMPILER_OK                         = 0,
    NM_COMPILER_ERR_INVALID_ARGUMENT       = -1,
    NM_COMPILER_ERR_UNSUPPORTED_CHIP       = -2,
    NM_COMPILER_ERR_INVALID_SPIRV          = -3,
    NM_COMPILER_ERR_MISSING_LINKED_FUNCTION = -4,
    NM_COMPILER_ERR_SPIRV_TO_NIR_FAILED    = -5,
    NM_COMPILER_ERR_IR3_COMPILE_FAILED     = -6,
    NM_COMPILER_ERR_BACKEND_UNAVAILABLE    = -7,
    NM_COMPILER_ERR_INVALID_IR3_BINARY     = -8,
    NM_COMPILER_ERR_OUT_OF_MEMORY          = -9,
} NmCompilerStatus;

enum NmCompileFlags {
    NM_COMPILE_FLAG_ALLOW_FP16     = 1u << 0,
    NM_COMPILE_FLAG_CAPTURE_DISASM = 1u << 1,
};

enum NmIr3ReflectionFlags {
    NM_IR3_REFL_USES_FP16              = 1u << 0,
    NM_IR3_REFL_USES_BINDLESS          = 1u << 1,
    NM_IR3_REFL_DOUBLE_THREADSIZE      = 1u << 2,
    NM_IR3_REFL_PVTMEM_PER_WAVE        = 1u << 3,
    NM_IR3_REFL_PVTMEM_DOUBLE_PER_WAVE = 1u << 4,
};

typedef struct NmSpecConstant {
    uint32_t id;
    uint32_t value_u32;
} NmSpecConstant;

typedef struct NmSpirvCompileRequest {
    const uint32_t *spirv_words;
    size_t spirv_word_count;
    const char *entry_point;
    uint32_t stage;
    uint32_t flags;
    const char *const *missing_linked_functions;
    uint32_t missing_linked_function_count;
    const NmSpecConstant *specializations;
    uint32_t specialization_count;
} NmSpirvCompileRequest;

typedef struct NmIr3Reflection {
    uint32_t chip_id;
    uint32_t stage;
    uint32_t sizedwords;
    uint32_t binary_bytes;
    uint32_t constlen_vec4s;
    uint32_t instrlen_blocks;
    int32_t max_full_reg;
    int32_t max_half_reg;
    uint32_t branchstack;
    uint32_t shared_size_bytes;
    uint32_t local_size[3];
    uint32_t flags;
    uint8_t binary_sha256[32];
} NmIr3Reflection;

NM_STATIC_ASSERT(sizeof(NmIr3Reflection) == 88, "NmIr3Reflection must be 88 bytes");

typedef struct NmCompiledShader {
    uint8_t *ir3_bytes;
    size_t ir3_byte_count;
    char *disasm_utf8;
    size_t disasm_bytes;
    NmIr3Reflection reflection;
} NmCompiledShader;

NmCompilerStatus nm_compiler_create(uint32_t chip_id, NmCompilerContext **out_ctx);
void nm_compiler_destroy(NmCompilerContext *ctx);
int nm_compiler_backend_available(const NmCompilerContext *ctx);
const char *nm_compiler_revision(void);

NmCompilerStatus nm_compiler_compile_spirv_to_ir3(NmCompilerContext *ctx,
                                                  const NmSpirvCompileRequest *req,
                                                  NmCompiledShader *out_shader);

/* Direct NIR -> IR3 compilation entry point for zero-m2v AIR -> NIR frontends (`cpp/air-to-nir`).
 * Takes ownership of `opaque_nir_shader` (a Mesa `nir_shader*`) when returning OK or IR3 failure. */
NmCompilerStatus nm_compiler_compile_nir_to_ir3(NmCompilerContext *ctx,
                                                void *opaque_nir_shader,
                                                uint32_t stage,
                                                uint32_t flags,
                                                NmCompiledShader *out_shader);

/* Validates an existing A740 IR3 machine-code blob (8-byte instruction framing) and hashes it. */
NmCompilerStatus nm_compiler_validate_precompiled_ir3(const uint8_t *ir3_bytes, size_t len,
                                                      uint32_t stage,
                                                      NmIr3Reflection *out_refl);

void nm_compiler_shader_free(NmCompiledShader *shader);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_COMPILER_SHIM_CABI_H */
