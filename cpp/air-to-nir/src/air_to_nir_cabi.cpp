// SPDX-License-Identifier: MIT
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/air_to_nir.hpp"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"
#include "air_to_nir_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

constexpr const char *kRevision = "air-to-nir-v6+mesa-85fda3b36405bcaea8bffc64aa4f2651dc90770d";

char *dup_string(const std::string &s, size_t *out_len = nullptr) {
    if (s.empty()) {
        if (out_len) *out_len = 0;
        return nullptr;
    }
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    if (out_len) *out_len = s.size();
    return p;
}

template <typename T>
T *dup_vec(const std::vector<T> &v, uint32_t *out_count, bool &oom) {
    if (v.empty()) {
        if (out_count) *out_count = 0;
        return nullptr;
    }
    T *p = static_cast<T *>(std::malloc(v.size() * sizeof(T)));
    if (!p) {
        oom = true;
        if (out_count) *out_count = 0;
        return nullptr;
    }
    std::memcpy(p, v.data(), v.size() * sizeof(T));
    if (out_count) *out_count = static_cast<uint32_t>(v.size());
    return p;
}

uint32_t last_bit_u32(uint32_t mask) {
    uint32_t b = 0;
    while (mask) {
        mask >>= 1;
        ++b;
    }
    return b;
}

} // namespace

struct NmAirCompiler {
    uint32_t chip_id = 0;
#ifdef NM_AIR_HAS_MESA
    struct fd_dev_id dev_id{};
    struct ir3_compiler *ir3 = nullptr;
#endif
};

extern "C" {

NmAirStatus nm_air_compiler_create(uint32_t chip_id, NmAirCompiler **out_compiler) {
    if (!out_compiler) return NM_AIR_ERR_INVALID_ARGUMENT;
    *out_compiler = nullptr;
    if (chip_id != NM_AIR_CHIP_ADRENO_740) return NM_AIR_ERR_UNSUPPORTED_CHIP;

    auto *ctx = static_cast<NmAirCompiler *>(std::calloc(1, sizeof(NmAirCompiler)));
    if (!ctx) return NM_AIR_ERR_OUT_OF_MEMORY;
    ctx->chip_id = chip_id;

#ifdef NM_AIR_HAS_MESA
    ctx->dev_id.chip_id = chip_id;
    const struct fd_dev_info *info = fd_dev_info_raw(&ctx->dev_id);
    if (!info || fd_dev_gen(&ctx->dev_id) != 7) {
        std::free(ctx);
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }
    struct ir3_compiler_options opts{};
    opts.disable_cache = true;
    opts.push_ubo_with_preamble = true;
    opts.bindless_fb_read_descriptor = -1;
    opts.bindless_fb_read_slot = -1;
    opts.storage_16bit = info->props.storage_16bit;
    opts.storage_8bit = info->props.storage_8bit;
    opts.uche_trap_base = 0x0001fffffffff000ull;
    ctx->ir3 = ir3_compiler_create(nullptr, &ctx->dev_id, info, &opts);
    if (!ctx->ir3) {
        std::free(ctx);
        return NM_AIR_ERR_IR3_COMPILE_FAILED;
    }
    glsl_type_singleton_init_or_ref();
#endif

    *out_compiler = ctx;
    return NM_AIR_OK;
}

void nm_air_compiler_destroy(NmAirCompiler *compiler) {
    if (!compiler) return;
#ifdef NM_AIR_HAS_MESA
    glsl_type_singleton_decref();
    if (compiler->ir3) ir3_compiler_destroy(compiler->ir3);
#endif
    std::free(compiler);
}

int nm_air_compiler_has_mesa_backend(const NmAirCompiler *compiler) {
    if (!compiler) return 0;
#ifdef NM_AIR_HAS_MESA
    return compiler->ir3 != nullptr ? 1 : 0;
#else
    return 0;
#endif
}

const char *nm_air_compiler_revision(void) {
    return kRevision;
}

NmAirStatus nm_air_metallib_list_functions(const uint8_t *metallib_bytes,
                                           size_t metallib_size,
                                           int verify_sha256,
                                           NmAirFunctionDesc **out_funcs,
                                           uint32_t *out_count) {
    if (!metallib_bytes || metallib_size == 0 || !out_funcs || !out_count) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    *out_funcs = nullptr;
    *out_count = 0;

    nm::air::MtlbArchive arc;
    std::string err;
    if (!nm::air::parse_mtlb(metallib_bytes, metallib_size, verify_sha256 != 0, arc, err)) {
        return NM_AIR_ERR_INVALID_MTLB;
    }

    if (arc.functions.empty()) return NM_AIR_OK;

    auto *arr = static_cast<NmAirFunctionDesc *>(
        std::calloc(arc.functions.size(), sizeof(NmAirFunctionDesc)));
    if (!arr) return NM_AIR_ERR_OUT_OF_MEMORY;

    for (size_t i = 0; i < arc.functions.size(); ++i) {
        const auto &f = arc.functions[i];
        std::snprintf(arr[i].name, sizeof(arr[i].name), "%s", f.name.c_str());
        arr[i].stage = f.type;
        arr[i].air_major = f.air_major;
        arr[i].air_minor = f.air_minor;
        arr[i].lang_major = f.lang_major;
        arr[i].lang_minor = f.lang_minor;
        arr[i].bitcode_size = f.bitcode_size;
        std::memcpy(arr[i].sha256, f.sha256, 32);
    }

    *out_funcs = arr;
    *out_count = static_cast<uint32_t>(arc.functions.size());
    return NM_AIR_OK;
}

void nm_air_metallib_free_functions(NmAirFunctionDesc *funcs) {
    std::free(funcs);
}

NmAirStatus nm_air_metallib_list_function_constants(const uint8_t *metallib_bytes,
                                                    size_t metallib_size,
                                                    const char *function_name,
                                                    NmAirFuncConstInfo **out_fcs,
                                                    uint32_t *out_count) {
    if (!metallib_bytes || metallib_size == 0 || !out_fcs || !out_count) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    *out_fcs = nullptr;
    *out_count = 0;

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    nm::air::MtlbArchive arc;
    std::string err;

    if (nm::air::parse_mtlb(metallib_bytes, metallib_size, false, arc, err)) {
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (function_name && function_name[0] != '\0') {
            fe = arc.find_function(function_name);
        } else if (arc.functions.size() == 1) {
            fe = &arc.functions[0];
        }
        if (!fe) return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        bc_ptr = fe->bitcode_ptr;
        bc_size = fe->bitcode_size;
    } else if (!nm::air::unwrap_bitcode(metallib_bytes, metallib_size, bc_ptr, bc_size, err)) {
        return NM_AIR_ERR_INVALID_MTLB;
    }

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }
    if (!nm::air::parse_air_metadata(mod, err)) {
        return NM_AIR_ERR_INVALID_BITCODE;
    }
    if (mod.func_constants.empty()) {
        return NM_AIR_OK;
    }

    auto *arr = static_cast<NmAirFuncConstInfo *>(
        std::calloc(mod.func_constants.size(), sizeof(NmAirFuncConstInfo)));
    if (!arr) return NM_AIR_ERR_OUT_OF_MEMORY;

    for (size_t i = 0; i < mod.func_constants.size(); ++i) {
        const auto &fc = mod.func_constants[i];
        arr[i].index = fc.index;
        arr[i].type = nm::air::encode_air_fc_type_str(fc.type_name);
        arr[i].required = fc.required ? 1u : 0u;
        arr[i].specialized = 0u;
        std::snprintf(arr[i].name, sizeof(arr[i].name), "%s", fc.user_name.c_str());
    }

    *out_fcs = arr;
    *out_count = static_cast<uint32_t>(mod.func_constants.size());
    return NM_AIR_OK;
}

void nm_air_metallib_free_function_constants(NmAirFuncConstInfo *fcs) {
    std::free(fcs);
}

NmAirStatus nm_air_compile(NmAirCompiler *compiler,
                           const NmAirCompileRequest *req,
                           NmAirCompiledShader *out_shader) {
    if (!compiler || !req || !out_shader) return NM_AIR_ERR_INVALID_ARGUMENT;
    std::memset(out_shader, 0, sizeof(*out_shader));

    if ((req->func_constant_count > 0 && !req->func_constants) ||
        (req->linked_function_count > 0 && !req->linked_functions) ||
        (req->visible_function_table_count > 0 && !req->visible_function_tables)) {
        out_shader->error_detail_utf8 = dup_string("non-zero count with NULL array pointer in NmAirCompileRequest");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    // Contract 7: missing linked functions MUST fail explicitly.
    if (req->missing_linked_function_count > 0) {
        std::string msg = "missing linked function(s): ";
        for (uint32_t i = 0; i < req->missing_linked_function_count; ++i) {
            if (i) msg += ", ";
            msg += (req->missing_linked_functions && req->missing_linked_functions[i])
                       ? req->missing_linked_functions[i]
                       : "<unnamed>";
        }
        out_shader->error_detail_utf8 = dup_string(msg);
        return NM_AIR_ERR_MISSING_LINKED_FUNCTION;
    }

    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    std::string target_fn = req->function_name ? req->function_name : "";
    nm::air::MtlbArchive arc;
    std::string err;

    if (req->metallib_bytes && req->metallib_size > 0) {
        // Parse index without hashing all unrelated modules, then verify target function's exact SHA-256!
        const bool verify = (req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0;
        if (!nm::air::parse_mtlb(req->metallib_bytes, req->metallib_size, false, arc, err)) {
            out_shader->error_detail_utf8 = dup_string(err.empty() ? "invalid MTLB container" : err);
            return NM_AIR_ERR_INVALID_MTLB;
        }
        const nm::air::MtlbFunctionEntry *fe = nullptr;
        if (!target_fn.empty()) {
            fe = arc.find_function(target_fn);
        } else if (arc.functions.size() == 1) {
            fe = &arc.functions[0];
            target_fn = fe->name;
        }
        if (!fe) {
            out_shader->error_detail_utf8 = dup_string("function not found in metallib: " + target_fn);
            return NM_AIR_ERR_FUNCTION_NOT_FOUND;
        }
        if (!fe->has_bitcode || !fe->bitcode_ptr || fe->bitcode_size == 0) {
            out_shader->error_detail_utf8 = dup_string("metallib function has no AIR bitcode payload: " + fe->name);
            return NM_AIR_ERR_INVALID_BITCODE;
        }
        if (verify && fe->wrapper_ptr && fe->wrapper_size > 0) {
            uint8_t digest[32];
            nm::air::sha256_bytes(fe->wrapper_ptr, fe->wrapper_size, digest);
            if (std::memcmp(digest, fe->sha256, 32) != 0) {
                out_shader->error_detail_utf8 =
                    dup_string("MTLB module SHA-256 verification failed for " + fe->name);
                return NM_AIR_ERR_INVALID_MTLB;
            }
        }
        bc_ptr = fe->bitcode_ptr;
        bc_size = fe->bitcode_size;
    } else if (req->bitcode_bytes && req->bitcode_size > 0) {
        bc_ptr = req->bitcode_bytes;
        bc_size = req->bitcode_size;
    } else {
        out_shader->error_detail_utf8 = dup_string("neither metallib_bytes nor bitcode_bytes provided");
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }

    nm::air::AirModule mod;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err)) {
        out_shader->error_detail_utf8 = dup_string(err);
        return NM_AIR_ERR_INVALID_BITCODE;
    }
    if (!nm::air::parse_air_metadata(mod, err)) {
        out_shader->error_detail_utf8 = dup_string(err);
        return NM_AIR_ERR_INVALID_BITCODE;
    }

    const nm::air::AirEntryPointMeta *entry = nullptr;
    for (const auto &ep : mod.entries) {
        if (target_fn.empty() || ep.func_name == target_fn) {
            entry = &ep;
            break;
        }
    }
    if (!entry && target_fn.empty() && mod.entries.size() == 1) {
        entry = &mod.entries[0];
    }
    if (!entry) {
        out_shader->error_detail_utf8 = dup_string("AIR entry metadata (!air.vertex/fragment/kernel) not found for: " + target_fn);
        return NM_AIR_ERR_FUNCTION_NOT_FOUND;
    }
    if (entry->stage != nm::air::AirStage::Vertex &&
        entry->stage != nm::air::AirStage::Fragment &&
        entry->stage != nm::air::AirStage::Compute) {
        out_shader->error_detail_utf8 = dup_string("unsupported AIR shader stage for direct pipeline compilation: " + entry->func_name);
        return NM_AIR_ERR_UNSUPPORTED_STAGE;
    }

    nm::air::LoweringOptions lopts;
    lopts.allow_fp16 = (req->flags & NM_AIR_FLAG_ALLOW_FP16) != 0;
    lopts.bindless = (req->flags & NM_AIR_FLAG_BINDLESS) != 0;
    lopts.fs_desc_set_1 = (req->flags & NM_AIR_FLAG_FS_DESC_SET_1) != 0;
    lopts.capture_disasm = (req->flags & NM_AIR_FLAG_CAPTURE_DISASM) != 0;
    lopts.capture_nir = (req->flags & NM_AIR_FLAG_CAPTURE_NIR) != 0;
    for (int i = 0; i < 3; ++i) lopts.local_size_override[i] = req->local_size_override[i];
    if (req->func_constants && req->func_constant_count > 0) {
        for (uint32_t i = 0; i < req->func_constant_count; ++i) {
            nm::air::FuncConstBinding fb;
            fb.index = req->func_constants[i].index;
            fb.type = req->func_constants[i].type;
            fb.size = req->func_constants[i].size;
            std::memcpy(fb.data, req->func_constants[i].data, 16);
            lopts.func_constants[fb.index] = fb;
        }
    }

    // Parse optional MTLLinkedFunctions and MTLVisibleFunctionTable bindings!
    const bool verify_linked_sha = (req->flags & NM_AIR_FLAG_VERIFY_MTLB_SHA) != 0;
    auto parse_linked_target = [&](const NmAirLinkedFunction &lf,
                                   nm::air::LinkedFunctionTarget &out_t,
                                   NmAirStatus &fail_st,
                                   std::string &fail_msg) -> bool {
        const std::string sym = lf.symbol_name ? lf.symbol_name : "";
        std::string entry_n = (lf.entry_name && lf.entry_name[0]) ? lf.entry_name : sym;
        const std::string kVisSuffix = ".MTL_VISIBLE_FN_REF";
        if (entry_n.size() > kVisSuffix.size() &&
            entry_n.compare(entry_n.size() - kVisSuffix.size(), kVisSuffix.size(), kVisSuffix) == 0) {
            entry_n.resize(entry_n.size() - kVisSuffix.size());
        }
        const uint8_t *lbc_ptr = nullptr;
        size_t lbc_size = 0;
        nm::air::MtlbArchive larc;
        std::string lerr;
        if (lf.metallib_bytes && lf.metallib_size > 0) {
            if (!nm::air::parse_mtlb(lf.metallib_bytes, lf.metallib_size, false, larc, lerr)) {
                fail_st = NM_AIR_ERR_INVALID_MTLB;
                fail_msg = "invalid linked function MTLB for '" + entry_n + "': " +
                           (lerr.empty() ? "invalid MTLB container" : lerr);
                return false;
            }
            const nm::air::MtlbFunctionEntry *lfe = nullptr;
            if (!entry_n.empty()) lfe = larc.find_function(entry_n);
            if (!lfe && entry_n.empty() && larc.functions.size() == 1) {
                lfe = &larc.functions[0];
                entry_n = lfe->name;
            }
            if (!lfe || !lfe->has_bitcode || !lfe->bitcode_ptr || lfe->bitcode_size == 0) {
                fail_st = NM_AIR_ERR_MISSING_LINKED_FUNCTION;
                fail_msg = "linked function not found in metallib: " + entry_n;
                return false;
            }
            if (verify_linked_sha && lfe->wrapper_ptr && lfe->wrapper_size > 0) {
                uint8_t digest[32];
                nm::air::sha256_bytes(lfe->wrapper_ptr, lfe->wrapper_size, digest);
                if (std::memcmp(digest, lfe->sha256, 32) != 0) {
                    fail_st = NM_AIR_ERR_INVALID_MTLB;
                    fail_msg = "linked function MTLB SHA-256 mismatch for " + lfe->name;
                    return false;
                }
            }
            lbc_ptr = lfe->bitcode_ptr;
            lbc_size = lfe->bitcode_size;
        } else if (lf.bitcode_bytes && lf.bitcode_size > 0) {
            lbc_ptr = lf.bitcode_bytes;
            lbc_size = lf.bitcode_size;
        } else {
            fail_st = NM_AIR_ERR_INVALID_ARGUMENT;
            fail_msg = "linked function '" + entry_n + "' missing metallib_bytes/bitcode_bytes";
            return false;
        }
        auto lmod = std::make_shared<nm::air::AirModule>();
        if (!nm::air::parse_air_bitcode(lbc_ptr, lbc_size, *lmod, lerr) ||
            !nm::air::parse_air_metadata(*lmod, lerr)) {
            fail_st = NM_AIR_ERR_INVALID_BITCODE;
            fail_msg = "failed parsing linked function AIR bitcode for '" + entry_n + "': " + lerr;
            return false;
        }
        const nm::air::AirFunction *lfn = entry_n.empty() ? nullptr : lmod->find_function_by_name(entry_n);
        if (!lfn || lfn->is_declaration) {
            // Fallback to single defined non-ctor function in module if entry_name was omitted
            if (entry_n.empty()) {
                for (const auto &f : lmod->functions) {
                    if (!f.is_declaration && f.section != "air.static_init") {
                        lfn = &f;
                        entry_n = f.name;
                        break;
                    }
                }
            }
        }
        if (!lfn || lfn->is_declaration) {
            fail_st = NM_AIR_ERR_MISSING_LINKED_FUNCTION;
            fail_msg = "linked function definition missing in AIR module: " + entry_n;
            return false;
        }
        out_t.module = std::move(lmod);
        out_t.entry_name = entry_n;
        return true;
    };

    if (req->linked_functions && req->linked_function_count > 0) {
        for (uint32_t i = 0; i < req->linked_function_count; ++i) {
            const NmAirLinkedFunction &lf = req->linked_functions[i];
            nm::air::LinkedFunctionTarget target;
            NmAirStatus fst = NM_AIR_OK;
            std::string fmsg;
            if (!parse_linked_target(lf, target, fst, fmsg)) {
                out_shader->error_detail_utf8 = dup_string(fmsg);
                return fst;
            }
            const std::string sym = (lf.symbol_name && lf.symbol_name[0]) ? lf.symbol_name : target.entry_name;
            lopts.linked_functions[sym] = target;
            const std::string kVisSuffix = ".MTL_VISIBLE_FN_REF";
            if (sym.size() > kVisSuffix.size() &&
                sym.compare(sym.size() - kVisSuffix.size(), kVisSuffix.size(), kVisSuffix) == 0) {
                lopts.linked_functions[sym.substr(0, sym.size() - kVisSuffix.size())] = target;
            } else {
                lopts.linked_functions[sym + kVisSuffix] = target;
            }
        }
    }
    if (req->visible_function_tables && req->visible_function_table_count > 0) {
        for (uint32_t ti = 0; ti < req->visible_function_table_count; ++ti) {
            const NmAirVisibleFunctionTable &vft = req->visible_function_tables[ti];
            auto &vec = lopts.visible_function_tables[vft.location_index];
            vec.clear();
            if (vft.entry_count > 0 && !vft.entries) {
                out_shader->error_detail_utf8 = dup_string("visible_function_table has non-zero entry_count with NULL entries");
                return NM_AIR_ERR_INVALID_ARGUMENT;
            }
            if (vft.entries && vft.entry_count > 0) {
                vec.reserve(vft.entry_count);
                for (uint32_t ei = 0; ei < vft.entry_count; ++ei) {
                    nm::air::LinkedFunctionTarget target;
                    NmAirStatus fst = NM_AIR_OK;
                    std::string fmsg;
                    if (!parse_linked_target(vft.entries[ei], target, fst, fmsg)) {
                        out_shader->error_detail_utf8 = dup_string(fmsg);
                        return fst;
                    }
                    vec.push_back(std::move(target));
                }
            }
        }
    }

#ifdef NM_AIR_HAS_MESA
    void *ir3_handle = compiler->ir3;
#else
    void *ir3_handle = nullptr;
#endif
    nm::air::LoweringResult res = nm::air::compile_air_entry_to_ir3(
        ir3_handle, compiler->chip_id, mod, *entry, lopts);

    if (res.status != NM_AIR_OK) {
        out_shader->error_detail_utf8 = dup_string(res.error_detail);
        return res.status;
    }

    out_shader->ir3_bytes = static_cast<uint8_t *>(std::malloc(res.ir3_bytes.size()));
    if (!out_shader->ir3_bytes) {
        out_shader->error_detail_utf8 = dup_string("out of memory allocating IR3 binary buffer");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }
    std::memcpy(out_shader->ir3_bytes, res.ir3_bytes.data(), res.ir3_bytes.size());
    out_shader->ir3_byte_count = res.ir3_bytes.size();

    out_shader->disasm_utf8 = dup_string(res.disasm_text, &out_shader->disasm_bytes);
    out_shader->nir_utf8 = dup_string(res.nir_text, &out_shader->nir_bytes);

    bool oom = false;
    out_shader->reflection = res.reflection;
    out_shader->reflection.bindings = dup_vec(res.meta.bindings, &out_shader->reflection.binding_count, oom);
    out_shader->reflection.inputs = dup_vec(res.meta.inputs, &out_shader->reflection.input_count, oom);
    out_shader->reflection.outputs = dup_vec(res.meta.outputs, &out_shader->reflection.output_count, oom);
    out_shader->reflection.func_constants = dup_vec(res.meta.func_constants, &out_shader->reflection.func_constant_count, oom);
    out_shader->reflection.ubo_ranges = dup_vec(res.ubo_ranges, &out_shader->reflection.ubo_range_count, oom);
    out_shader->reflection.inline_samplers = dup_vec(res.meta.inline_samplers, &out_shader->reflection.inline_sampler_count, oom);
    out_shader->reflection.imm_words = dup_vec(res.imm_words, &out_shader->reflection.imm_word_count, oom);
    if (oom || (!res.disasm_text.empty() && !out_shader->disasm_utf8) ||
        (!res.nir_text.empty() && !out_shader->nir_utf8)) {
        nm_air_shader_free(out_shader);
        out_shader->error_detail_utf8 = dup_string("out of memory duplicating shader reflection tables");
        return NM_AIR_ERR_OUT_OF_MEMORY;
    }

    return NM_AIR_OK;
}

void nm_air_shader_free(NmAirCompiledShader *shader) {
    if (!shader) return;
    std::free(shader->ir3_bytes);
    std::free(shader->disasm_utf8);
    std::free(shader->nir_utf8);
    std::free(shader->error_detail_utf8);
    std::free(shader->reflection.bindings);
    std::free(shader->reflection.inputs);
    std::free(shader->reflection.outputs);
    std::free(shader->reflection.func_constants);
    std::free(shader->reflection.ubo_ranges);
    std::free(shader->reflection.inline_samplers);
    std::free(shader->reflection.imm_words);
    std::memset(shader, 0, sizeof(*shader));
}

NmAirStatus nm_air_link_vs_fs(const NmAirReflection *vs,
                              const NmAirReflection *fs,
                              NmAirVsFsLinkage *out_link) {
    if (!vs || !out_link) return NM_AIR_ERR_INVALID_ARGUMENT;
    if (vs->stage != NM_AIR_STAGE_VERTEX || (fs && fs->stage != NM_AIR_STAGE_FRAGMENT)) {
        return NM_AIR_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_link, 0, sizeof(*out_link));
    out_link->pos_loc = 0xFFu;
    out_link->psize_loc = 0xFFu;
    out_link->layer_loc = 0xFFu;
    out_link->viewport_loc = 0xFFu;
    out_link->primid_loc = fs ? fs->fs_primid_loc : 0xFFu;
    out_link->viewid_loc = fs ? fs->fs_viewid_loc : 0xFFu;
    out_link->clip_mask = 0u;
    out_link->clip_dist_03_loc = 0xFFu;
    out_link->clip_dist_47_loc = 0xFFu;
    out_link->num_nonpos_var = fs ? fs->total_in : 0u;

    // A740 combined VS+FS constant file budget check (max_const_pipeline = 512 vec4s, 4-vec4 aligned).
    {
        const uint32_t eff_vs_cl = std::max<uint32_t>(8u, (vs->constlen_vec4s + 3u) & ~3u);
        const uint32_t eff_fs_cl = fs ? std::max<uint32_t>(4u, (fs->constlen_vec4s + 3u) & ~3u) : 0u;
        if (eff_vs_cl + eff_fs_cl > 512u) {
            return NM_AIR_ERR_IR3_COMPILE_FAILED;
        }
    }

    struct LinkVar {
        uint8_t regid;
        uint8_t compmask;
        uint8_t loc;
    };
    LinkVar vars[32]{};
    uint32_t cnt = 0;
    uint32_t max_loc = 0;
    bool overflow = false;

    auto add_var = [&](uint32_t regid_v, uint32_t compmask, uint32_t loc, bool is_varying) {
        const uint32_t ncomp = last_bit_u32(compmask);
        if (is_varying) {
            for (uint32_t j = 0; j < ncomp; ++j) {
                const uint32_t comploc = loc + j;
                if (comploc < 128u) {
                    out_link->varmask[comploc / 32u] |= (1u << (comploc % 32u));
                }
            }
        }
        if (loc + ncomp > max_loc) max_loc = loc + ncomp;
        if ((regid_v & 0xFFu) != NM_AIR_INVALID_REGID) {
            if (cnt >= 32u) {
                overflow = true;
            } else {
                vars[cnt].regid = static_cast<uint8_t>(regid_v & 0xFFu);
                vars[cnt].compmask = static_cast<uint8_t>(compmask & 0xFu);
                vars[cnt].loc = static_cast<uint8_t>(loc & 0xFFu);
                ++cnt;
            }
        }
    };

    bool vs_has_gen_tags = false;
    if (vs->outputs && vs->output_count > 0) {
        for (uint32_t k = 0; k < vs->output_count; ++k) {
            if (std::strncmp(vs->outputs[k].name, "generated(", 10) == 0) {
                vs_has_gen_tags = true;
                break;
            }
        }
    }

    // 1. Link FS varying inputs (bary == 1, inloc < fs->total_in) against VS outputs (ir3_link_shaders)
    if (fs) {
        for (uint32_t w = 0; w < 4u; ++w) {
            out_link->varmask[w] = fs->fs_varmask[w];
        }
    }
    if (fs && fs->inputs && fs->input_count > 0) {
        // Adreno A6XX/A7XX VPC_VARYING_INTERP_MODE / VPC_VARYING_REPLACE_MODE
        // (a6xx.xml:3036-3048, tu_pipeline.cc:688-787): 2 bits per packed varying scalar component.
        constexpr uint32_t kInterpFlat = 1u;
#ifdef NM_AIR_HAS_MESA
        constexpr uint32_t kInterpZero = 2u;
        constexpr uint32_t kInterpOne  = 3u;
        constexpr uint32_t kPsReplS    = 1u;
        constexpr uint32_t kPsReplT    = 2u;
#endif
        auto set_mode2 = [](uint32_t arr[8], uint32_t cloc, uint32_t val2) {
            if (cloc < 128u) {
                arr[cloc / 16u] |= ((val2 & 0x3u) << ((cloc % 16u) * 2u));
            }
        };

        for (uint32_t i = 0; i < fs->input_count; ++i) {
            const NmAirIoSlot &in = fs->inputs[i];
            if (!in.bary || !in.compmask || in.inloc >= fs->total_in) continue;
            uint32_t vs_reg = NM_AIR_INVALID_REGID;
            const bool has_user_tag = (std::strncmp(in.name, "user(", 5) == 0);
            const bool has_gen_tag = (std::strncmp(in.name, "generated(", 10) == 0);
            if (vs->outputs && vs->output_count > 0) {
                if (has_user_tag || has_gen_tag) {
                    for (uint32_t k = 0; k < vs->output_count; ++k) {
                        if (std::strcmp(vs->outputs[k].name, in.name) == 0) {
                            vs_reg = vs->outputs[k].regid;
                            break;
                        }
                    }
                }
                if ((vs_reg & 0xFFu) == NM_AIR_INVALID_REGID && !has_user_tag &&
                    !(has_gen_tag && vs_has_gen_tags)) {
                    for (uint32_t k = 0; k < vs->output_count; ++k) {
                        if (vs->outputs[k].slot == in.slot) {
                            vs_reg = vs->outputs[k].regid;
                            break;
                        }
                    }
                }
            }
            // B2-P0.5: Never fall back to numeric slot or silently link an unmatched explicit user(...) varying!
            if (has_user_tag && (vs_reg & 0xFFu) == NM_AIR_INVALID_REGID) {
                return NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
            }
#ifdef NM_AIR_HAS_MESA
            if (in.slot == VARYING_SLOT_CLIP_DIST0 && out_link->clip_dist_03_loc == 0xFFu) {
                out_link->clip_dist_03_loc = in.inloc;
            } else if (in.slot == VARYING_SLOT_CLIP_DIST1 && out_link->clip_dist_47_loc == 0xFFu) {
                out_link->clip_dist_47_loc = in.inloc;
            }
#endif
            add_var(vs_reg, in.compmask, in.inloc, true);

            // Pack VPC_VARYING_INTERP_MODE / VPC_VARYING_REPLACE_MODE per set bit in compmask
            // (sparse compmask packs only active components into consecutive VPC locations,
            // matching Mesa tu6_vpc_varying_mode / tu6_emit_vpc_varying_modes).
            const uint32_t cm = in.compmask & 0xFu;
#ifdef NM_AIR_HAS_MESA
            if (in.slot == VARYING_SLOT_PNTC) {
                uint32_t cloc = in.inloc;
                if (cm & 0x1u) set_mode2(out_link->vpc_ps_repl_mode, cloc++, kPsReplS);
                if (cm & 0x2u) set_mode2(out_link->vpc_ps_repl_mode, cloc++, kPsReplT);
                if (cm & 0x4u) set_mode2(out_link->vpc_interp_mode,  cloc++, kInterpZero);
                if (cm & 0x8u) set_mode2(out_link->vpc_interp_mode,  cloc++, kInterpOne);
            } else if (in.slot == VARYING_SLOT_LAYER || in.slot == VARYING_SLOT_VIEWPORT) {
                // If VS doesn't statically write LAYER/VIEWPORT, FS must read 0 (INTERP_ZERO).
                if ((vs_reg & 0xFFu) == NM_AIR_INVALID_REGID && (cm & 0x1u)) {
                    set_mode2(out_link->vpc_interp_mode, in.inloc, kInterpZero);
                } else {
                    set_mode2(out_link->vpc_interp_mode, in.inloc, kInterpFlat);
                }
            } else
#endif
            if (in.flat) {
                uint32_t cloc = in.inloc;
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (cm & (1u << c)) {
                        set_mode2(out_link->vpc_interp_mode, cloc++, kInterpFlat);
                    }
                }
            }
        }
    }

    // Ensure fixed-function VS outputs never collide with fs->total_in (e.g. PRIMID/VIEWID or varying gaps).
    if (fs && fs->total_in > max_loc) {
        max_loc = fs->total_in;
    }

    // 2. Append fixed-function VS outputs in Turnip A7XX order: LAYER, VIEWPORT, POS, PSIZE, CLIP_DIST0/1
    //    (Mesa tu_pipeline.cc:837-886)
    if ((vs->vs_layer_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->layer_loc = max_loc;
        add_var(vs->vs_layer_regid, 0x1u, max_loc, false);
    }
    if ((vs->vs_viewport_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->viewport_loc = max_loc;
        add_var(vs->vs_viewport_regid, 0x1u, max_loc, false);
    }
    if ((vs->vs_pos_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->pos_loc = max_loc;
        add_var(vs->vs_pos_regid, 0xFu, max_loc, false);
    }
    if ((vs->vs_psize_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        out_link->psize_loc = max_loc;
        add_var(vs->vs_psize_regid, 0x1u, max_loc, false);
    }
    const uint32_t clip_mask = vs->vs_clip_mask & 0xFFu;
    out_link->clip_mask = clip_mask;
    if (out_link->clip_dist_03_loc == 0xFFu && (vs->vs_clip_dist0_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        const uint32_t m0 = (clip_mask & 0xFu) ? (clip_mask & 0xFu) : 0xFu;
        out_link->clip_dist_03_loc = max_loc;
        add_var(vs->vs_clip_dist0_regid, m0, max_loc, false);
    }
    if (out_link->clip_dist_47_loc == 0xFFu && (vs->vs_clip_dist1_regid & 0xFFu) != NM_AIR_INVALID_REGID) {
        const uint32_t m1 = ((clip_mask >> 4) & 0xFu) ? ((clip_mask >> 4) & 0xFu) : 0xFu;
        out_link->clip_dist_47_loc = max_loc;
        add_var(vs->vs_clip_dist1_regid, m1, max_loc, false);
    }

    // B2-P0.6: Never silently drop POS or overflow the 32-output SP_VS_OUTPUT_REG / 128-comp VPC table!
    if (overflow || max_loc > 128u) {
        return NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
    }

    // A7XX GPU hang guard: always emit at least 1 dummy output when cnt == 0 (tu_pipeline.cc:905)
    if (cnt == 0) {
        add_var(0u, 0x1u, max_loc, false);
    }

    out_link->stride_in_vpc = max_loc;
    out_link->vs_out_count = cnt;
    out_link->sp_out_reg_count = (cnt + 1u) / 2u;
    out_link->sp_vpc_dst_count = (cnt + 3u) / 4u;

    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t half_word =
            static_cast<uint32_t>(vars[i].regid) | (static_cast<uint32_t>(vars[i].compmask & 0xFu) << 8);
        out_link->vs_out_reg[i / 2u] |= (half_word << ((i & 1u) * 16u));
        out_link->vs_vpc_dst[i / 4u] |= (static_cast<uint32_t>(vars[i].loc) << ((i & 3u) * 8u));
    }
    return NM_AIR_OK;
}

} // extern "C"
