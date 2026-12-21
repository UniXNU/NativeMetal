// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "compiler_shim/compiler_shim_cabi.h"

#include <cstdlib>
#include <cstring>

#ifdef NM_COMPILER_HAS_MESA
#ifndef NDEBUG
/* Mesa's prebuilt libnir.a is compiled with NDEBUG; NIR_PASS must match its ABI. */
#define NDEBUG 1
#endif
#ifndef HAVE_FUNC_ATTRIBUTE_UNUSED
#define HAVE_FUNC_ATTRIBUTE_UNUSED 1
#endif
#ifndef HAVE_FUNC_ATTRIBUTE_PACKED
/* Mesa's prebuilt libnir.a (Linux & macOS) is compiled with -DHAVE_FUNC_ATTRIBUTE_PACKED,
 * making ENUM_PACKED enums (e.g. nir_instr_type) 1-byte wide. Must match on ALL targets (#192). */
#define HAVE_FUNC_ATTRIBUTE_PACKED 1
#endif
#if defined(__APPLE__) || defined(__linux__)
#ifndef HAVE_PTHREAD
#define HAVE_PTHREAD 1
#endif
#ifndef HAVE_TIMESPEC_GET
#define HAVE_TIMESPEC_GET 1
#endif
#ifndef HAVE_STRUCT_TIMESPEC
#define HAVE_STRUCT_TIMESPEC 1
#endif
#endif
#if !defined(UTIL_ARCH_LITTLE_ENDIAN) && !defined(UTIL_ARCH_BIG_ENDIAN)
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define UTIL_ARCH_LITTLE_ENDIAN 1
#define UTIL_ARCH_BIG_ENDIAN 0
#endif
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
static_assert(sizeof(nir_instr_type) == 1,
              "Mesa libnir.a ENUM_PACKED ABI mismatch: define HAVE_FUNC_ATTRIBUTE_PACKED=1");
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "freedreno/common/freedreno_dev_info.h"
#include "freedreno/ir3/ir3_compiler.h"
#include "freedreno/ir3/ir3_nir.h"
#include "freedreno/ir3/ir3_shader.h"
#include "util/ralloc.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

namespace {

constexpr const char *kCompilerRev = "mesa-6faf5977d56fb4d7b859a6047590e30b2573f811";

// Self-contained FIPS 180-4 SHA-256 (zero external dependencies).
void sha256_compute(const uint8_t *data, size_t len, uint8_t out[32]) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](uint32_t x, unsigned n) -> uint32_t { return (x >> n) | (x << (32u - n)); };

    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    auto compress = [&](const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4 + 0]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = s0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t offset = 0;
    while (len - offset >= 64) {
        compress(data + offset);
        offset += 64;
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - offset;
    if (rem > 0) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t total_tail = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    compress(tail);
    if (total_tail == 128) {
        compress(tail + 64);
    }

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
}

bool valid_stage(uint32_t stage) {
    return stage == NM_SHADER_STAGE_VERTEX ||
           stage == NM_SHADER_STAGE_FRAGMENT ||
           stage == NM_SHADER_STAGE_COMPUTE;
}

} // namespace

struct NmCompilerContext {
    uint32_t chip_id = 0;
#ifdef NM_COMPILER_HAS_MESA
    struct fd_dev_id dev_id{};
    struct ir3_compiler *ir3 = nullptr;
#endif
};

#ifdef NM_COMPILER_HAS_MESA
namespace {

static bool lower_vulkan_io_intr(nir_builder *b, nir_intrinsic_instr *intr, void * /*data*/) {
    if (intr->intrinsic == nir_intrinsic_load_push_constant) {
        b->cursor = nir_before_instr(&intr->instr);
        const int base_dwords = static_cast<int>(nir_intrinsic_base(intr) / 4u);
        nir_def *dword_off = nir_ushr_imm(b, intr->src[0].ssa, 2);
        _nir_load_const_ir3_indices idx{};
        idx.base = base_dwords;
        nir_def *load = _nir_build_load_const_ir3(b, intr->num_components, intr->def.bit_size,
                                                  dword_off, idx);
        nir_def_replace(&intr->def, load);
        return true;
    }
    if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
        b->cursor = nir_before_instr(&intr->instr);
        nir_def *slot = nir_iadd_imm(b, intr->src[0].ssa, static_cast<int>(nir_intrinsic_binding(intr)));
        struct _nir_bindless_resource_ir3_indices idx{};
        idx.desc_set = nir_intrinsic_desc_set(intr);
        nir_def *handle = _nir_build_bindless_resource_ir3(b, 32, slot, idx);
        nir_def *res = (intr->def.num_components == 2u)
                           ? nir_vec2(b, handle, nir_imm_int(b, 0))
                           : handle;
        nir_def_replace(&intr->def, res);
        return true;
    }
    if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
        nir_def_replace(&intr->def, intr->src[0].ssa);
        return true;
    }
    return false;
}

// Full Mesa SPIR-V/AIR -> NIR lowering pipeline required before ir3_shader_from_nir
// (derived from Mesa 6faf5977d56f freedreno/vulkan/tu_shader.cc).
void run_mesa_nir_lowering_for_ir3(struct ir3_compiler *compiler, nir_shader *nir) {
    // 1. Lower local constant initializers & inline functions before SSA conversion.
    NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
    NIR_PASS(_, nir, nir_lower_returns);
    NIR_PASS(_, nir, nir_inline_functions);
    nir_remove_non_entrypoints(nir);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_deref);

    // 2. Eliminate constant data & remaining variable initializers.
    nir_lower_constant_to_temp(nir);
    NIR_PASS(_, nir, nir_lower_variable_initializers, static_cast<nir_variable_mode>(~0u));
    NIR_PASS(_, nir, nir_lower_global_vars_to_local);

    // 3. Lower variable copies & preserve native 16-bit FP16 ALU ops (Milestone 0B!).
    NIR_PASS(_, nir, nir_opt_find_array_copies);
    NIR_PASS(_, nir, nir_opt_copy_prop_vars);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_split_var_copies);
    NIR_PASS(_, nir, nir_lower_var_copies);
    NIR_PASS(_, nir, nir_lower_mediump_vars,
             static_cast<nir_variable_mode>(nir_var_function_temp | nir_var_shader_temp | nir_var_mem_shared));
    NIR_PASS(_, nir, nir_opt_copy_prop_vars);
    NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

    // 4. Convert variables to SSA & lower system values + explicit I/O.
    NIR_PASS(_, nir, nir_lower_vars_to_ssa);
    NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, nullptr);
    NIR_PASS(_, nir, nir_lower_system_values);
    if (nir->info.stage == MESA_SHADER_COMPUTE) {
        nir_lower_compute_system_values_options cs_opts{};
        NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
        NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
                 glsl_get_natural_size_align_bytes);
        NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
                 nir_address_format_32bit_offset);
    }
    NIR_PASS(_, nir, nir_lower_explicit_io,
             static_cast<nir_variable_mode>(nir_var_mem_ssbo | nir_var_mem_ubo),
             nir_address_format_32bit_index_offset);
    NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
             nir_address_format_32bit_offset);
    NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_vulkan_io_intr,
             nir_metadata_control_flow, nullptr);
    NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
             nir_address_format_64bit_global);

    // 5. Gather final shader info and run ir3 optimization + finalization passes.
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    struct ir3_optimize_options opt_opts{};
    ir3_optimize_loop(compiler, &opt_opts, nir);

    struct ir3_shader_nir_options ir3_nir_opts{};
    ir3_finalize_nir(compiler, &ir3_nir_opts, nir);
}

NmCompilerStatus compile_lowered_nir_to_ir3(NmCompilerContext *ctx, nir_shader *nir,
                                            uint32_t stage, uint32_t flags,
                                            NmCompiledShader *out_shader) {
    run_mesa_nir_lowering_for_ir3(ctx->ir3, nir);

    struct ir3_shader_options sh_opts{};
    if (ctx->ir3->info->props.supports_double_threadsize) {
        sh_opts.api_wavesize = IR3_SINGLE_OR_DOUBLE;
        sh_opts.real_wavesize = IR3_SINGLE_OR_DOUBLE;
    } else {
        sh_opts.api_wavesize = IR3_SINGLE_ONLY;
        sh_opts.real_wavesize = IR3_SINGLE_ONLY;
    }
    struct ir3_shader *shader = ir3_shader_from_nir(ctx->ir3, nir, &sh_opts);
    if (!shader) {
        ralloc_free(nir);
        return NM_COMPILER_ERR_IR3_COMPILE_FAILED;
    }

    struct ir3_shader_key key{};
    const bool keep_disasm = (flags & NM_COMPILE_FLAG_CAPTURE_DISASM) != 0;
    struct ir3_shader_variant *v =
        ir3_shader_get_variant(shader, &key, false, keep_disasm, nullptr, nullptr);
    if (!v || !v->bin || v->info.size == 0 || v->info.sizedwords == 0) {
        ir3_shader_destroy(shader);
        return NM_COMPILER_ERR_IR3_COMPILE_FAILED;
    }

    out_shader->ir3_bytes = static_cast<uint8_t *>(std::malloc(v->info.size));
    if (!out_shader->ir3_bytes) {
        ir3_shader_destroy(shader);
        return NM_COMPILER_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(out_shader->ir3_bytes, v->bin, v->info.size);
    out_shader->ir3_byte_count = v->info.size;

    if (keep_disasm && v->disasm_info.disasm) {
        const size_t dlen = std::strlen(v->disasm_info.disasm);
        out_shader->disasm_utf8 = static_cast<char *>(std::malloc(dlen + 1));
        if (out_shader->disasm_utf8) {
            std::memcpy(out_shader->disasm_utf8, v->disasm_info.disasm, dlen + 1);
            out_shader->disasm_bytes = dlen;
        }
    }

    NmIr3Reflection &refl = out_shader->reflection;
    refl.chip_id = ctx->chip_id;
    refl.stage = stage;
    refl.sizedwords = v->info.sizedwords;
    refl.binary_bytes = v->info.size;
    refl.constlen_vec4s = v->constlen;
    refl.instrlen_blocks = v->instrlen;
    refl.max_full_reg = v->info.max_reg;
    refl.max_half_reg = v->info.max_half_reg;
    refl.branchstack = v->branchstack;
    refl.shared_size_bytes = v->shared_size;
    refl.local_size[0] = v->local_size[0];
    refl.local_size[1] = v->local_size[1];
    refl.local_size[2] = v->local_size[2];
    refl.flags = 0;
    if (v->info.max_half_reg >= 0) refl.flags |= NM_IR3_REFL_USES_FP16;
    if (v->info.double_threadsize) refl.flags |= NM_IR3_REFL_DOUBLE_THREADSIZE;
    if (v->pvtmem_per_wave) {
        refl.flags |= NM_IR3_REFL_PVTMEM_PER_WAVE;
        if (v->pvtmem_size > 0u && FD_QUIRK(ctx->ir3->info, QCTDD10982019_double_pvtmem_size)) {
            refl.flags |= NM_IR3_REFL_PVTMEM_DOUBLE_PER_WAVE;
        }
    }
    sha256_compute(out_shader->ir3_bytes, out_shader->ir3_byte_count, refl.binary_sha256);

    ir3_shader_destroy(shader);
    return NM_COMPILER_OK;
}

} // namespace
#endif

extern "C" {

NmCompilerStatus nm_compiler_create(uint32_t chip_id, NmCompilerContext **out_ctx) {
    if (!out_ctx) {
        return NM_COMPILER_ERR_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    const NmGpuProfile *profile = nm_gpu_profile_for_chip(chip_id);
    if (!profile || !nm_gpu_profile_supports(profile, NM_GPU_SUPPORT_AIR_IR3)) {
        return NM_COMPILER_ERR_UNSUPPORTED_CHIP;
    }
    auto *ctx = static_cast<NmCompilerContext *>(std::calloc(1, sizeof(NmCompilerContext)));
    if (!ctx) {
        return NM_COMPILER_ERR_OUT_OF_MEMORY;
    }
    ctx->chip_id = chip_id;

#ifdef NM_COMPILER_HAS_MESA
    ctx->dev_id.chip_id = chip_id;
    const struct fd_dev_info *info = fd_dev_info_raw(&ctx->dev_id);
    if (!info || fd_dev_gen(&ctx->dev_id) != profile->gpu_gen) {
        std::free(ctx);
        return NM_COMPILER_ERR_UNSUPPORTED_CHIP;
    }
    struct ir3_compiler_options opts{};
    opts.disable_cache = true;
    opts.bindless_fb_read_descriptor = -1;
    opts.bindless_fb_read_slot = -1;
    opts.storage_16bit = info->props.storage_16bit;
    opts.uche_trap_base = profile->uche_trap_base;
    ctx->ir3 = ir3_compiler_create(nullptr, &ctx->dev_id, info, &opts);
    if (!ctx->ir3) {
        std::free(ctx);
        return NM_COMPILER_ERR_IR3_COMPILE_FAILED;
    }
    glsl_type_singleton_init_or_ref();
#endif

    *out_ctx = ctx;
    return NM_COMPILER_OK;
}

void nm_compiler_destroy(NmCompilerContext *ctx) {
    if (!ctx) return;
#ifdef NM_COMPILER_HAS_MESA
    glsl_type_singleton_decref();
    if (ctx->ir3) {
        ir3_compiler_destroy(ctx->ir3);
    }
#endif
    std::free(ctx);
}

int nm_compiler_backend_available(const NmCompilerContext *ctx) {
    if (!ctx) return 0;
#ifdef NM_COMPILER_HAS_MESA
    return ctx->ir3 != nullptr ? 1 : 0;
#else
    return 0;
#endif
}

const char *nm_compiler_revision(void) {
    return kCompilerRev;
}

NmCompilerStatus nm_compiler_compile_spirv_to_ir3(NmCompilerContext *ctx,
                                                  const NmSpirvCompileRequest *req,
                                                  NmCompiledShader *out_shader) {
    if (!ctx || !req || !out_shader) {
        return NM_COMPILER_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_shader, 0, sizeof(*out_shader));

    // Contract 7: Missing linked functions MUST fail explicitly (never emit empty stubs).
    if (req->missing_linked_function_count > 0) {
        return NM_COMPILER_ERR_MISSING_LINKED_FUNCTION;
    }
    if (!req->spirv_words || req->spirv_word_count < 5 || !req->entry_point ||
        req->entry_point[0] == '\0' || !valid_stage(req->stage)) {
        return NM_COMPILER_ERR_INVALID_SPIRV;
    }
    if (req->spirv_words[0] != NM_SPIRV_MAGIC) {
        return NM_COMPILER_ERR_INVALID_SPIRV;
    }

#ifdef NM_COMPILER_HAS_MESA
    if (!ctx->ir3) {
        return NM_COMPILER_ERR_BACKEND_UNAVAILABLE;
    }

    mesa_shader_stage mesa_stage = MESA_SHADER_COMPUTE;
    if (req->stage == NM_SHADER_STAGE_VERTEX) mesa_stage = MESA_SHADER_VERTEX;
    else if (req->stage == NM_SHADER_STAGE_FRAGMENT) mesa_stage = MESA_SHADER_FRAGMENT;

    struct spirv_capabilities spirv_caps{};
    spirv_caps.Shader = true;
    spirv_caps.Float16 = (req->flags & NM_COMPILE_FLAG_ALLOW_FP16) != 0;
    spirv_caps.Int16 = true;
    spirv_caps.StorageBuffer16BitAccess = true;
    spirv_caps.UniformAndStorageBuffer16BitAccess = true;

    struct spirv_to_nir_options spirv_opts{};
    spirv_opts.environment = NIR_SPIRV_VULKAN;
    spirv_opts.mediump_16bit_alu = (req->flags & NM_COMPILE_FLAG_ALLOW_FP16) != 0;
    spirv_opts.ubo_addr_format = nir_address_format_32bit_index_offset;
    spirv_opts.ssbo_addr_format = nir_address_format_32bit_index_offset;
    spirv_opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
    spirv_opts.push_const_addr_format = nir_address_format_32bit_offset;
    spirv_opts.shared_addr_format = nir_address_format_32bit_offset;
    spirv_opts.capabilities = &spirv_caps;

    struct nir_spirv_specialization *spec = nullptr;
    if (req->specialization_count > 0 && req->specializations) {
        spec = vtn_alloc_specialization(req->specialization_count);
        if (!spec) {
            return NM_COMPILER_ERR_OUT_OF_MEMORY;
        }
        for (uint32_t i = 0; i < req->specialization_count; ++i) {
            const uint32_t val = req->specializations[i].value_u32;
            if (!vtn_add_specialization_entry(spec, i, req->specializations[i].id,
                                              sizeof(uint32_t), &val, true)) {
                vtn_free_specialization(spec);
                return NM_COMPILER_ERR_OUT_OF_MEMORY;
            }
        }
    }

    nir_shader *nir = spirv_to_nir(req->spirv_words, req->spirv_word_count,
                                   spec, mesa_stage, req->entry_point,
                                   &spirv_opts, ir3_get_compiler_options(ctx->ir3));
    if (spec) {
        vtn_free_specialization(spec);
    }
    if (!nir) {
        return NM_COMPILER_ERR_SPIRV_TO_NIR_FAILED;
    }

    return compile_lowered_nir_to_ir3(ctx, nir, req->stage, req->flags, out_shader);
#else
    // Contract 7 strict honesty: never synthesize fake IR3 when Mesa compiler libs are unlinked.
    return NM_COMPILER_ERR_BACKEND_UNAVAILABLE;
#endif
}

NmCompilerStatus nm_compiler_compile_nir_to_ir3(NmCompilerContext *ctx,
                                                void *opaque_nir_shader,
                                                uint32_t stage,
                                                uint32_t flags,
                                                NmCompiledShader *out_shader) {
    if (!ctx || !opaque_nir_shader || !out_shader || !valid_stage(stage)) {
        return NM_COMPILER_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_shader, 0, sizeof(*out_shader));
#ifdef NM_COMPILER_HAS_MESA
    if (!ctx->ir3) {
        return NM_COMPILER_ERR_BACKEND_UNAVAILABLE;
    }
    return compile_lowered_nir_to_ir3(ctx, static_cast<nir_shader *>(opaque_nir_shader),
                                      stage, flags, out_shader);
#else
    (void)flags;
    return NM_COMPILER_ERR_BACKEND_UNAVAILABLE;
#endif
}

NmCompilerStatus nm_compiler_validate_precompiled_ir3(const uint8_t *ir3_bytes, size_t len,
                                                      uint32_t stage,
                                                      NmIr3Reflection *out_refl) {
    if (!ir3_bytes || !out_refl || !valid_stage(stage)) {
        return NM_COMPILER_ERR_INVALID_ARGUMENT;
    }
    // Adreno A7xx IR3 instructions are 64-bit (8 bytes) packed in 32-dword (128B) icache blocks.
    if (len < 8 || (len % 8) != 0) {
        return NM_COMPILER_ERR_INVALID_IR3_BINARY;
    }
    std::memset(out_refl, 0, sizeof(*out_refl));
    out_refl->chip_id = NM_ADRENO740_CHIP_ID;
    out_refl->stage = stage;
    out_refl->binary_bytes = static_cast<uint32_t>(len);
    out_refl->sizedwords = static_cast<uint32_t>(len / 4);
    out_refl->instrlen_blocks = static_cast<uint32_t>((len + 127u) / 128u);
    out_refl->max_full_reg = -1;
    out_refl->max_half_reg = -1;
    sha256_compute(ir3_bytes, len, out_refl->binary_sha256);
    return NM_COMPILER_OK;
}

void nm_compiler_shader_free(NmCompiledShader *shader) {
    if (!shader) return;
    std::free(shader->ir3_bytes);
    std::free(shader->disasm_utf8);
    std::memset(shader, 0, sizeof(*shader));
}

} // extern "C"
