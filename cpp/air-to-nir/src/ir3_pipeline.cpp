// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "air_to_nir_internal.hpp"
#include "air_to_nir/mtlb_parser.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace nm::air {

#ifdef NM_AIR_HAS_MESA
namespace {

std::string nir_to_string(nir_shader *s) {
    char *buf = nullptr;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    if (!f) return {};
    nir_print_shader(s, f);
    std::fclose(f);
    std::string out(buf ? buf : "", len);
    std::free(buf);
    return out;
}

uint32_t stage_to_cabi(AirStage st) {
    switch (st) {
        case AirStage::Vertex:   return NM_AIR_STAGE_VERTEX;
        case AirStage::Fragment: return NM_AIR_STAGE_FRAGMENT;
        case AirStage::Compute:  return NM_AIR_STAGE_COMPUTE;
        case AirStage::Visible:  return NM_AIR_STAGE_VISIBLE;
        default:                 return NM_AIR_STAGE_UNKNOWN;
    }
}

void format_io_tag(const std::string &tag, char dst[64]) {
    if (tag.size() < 64u) {
        std::snprintf(dst, 64u, "%s", tag.c_str());
        return;
    }
    uint8_t digest[32]{};
    sha256_bytes(reinterpret_cast<const uint8_t *>(tag.data()), tag.size(), digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::memcpy(dst, tag.data(), 45u);
    dst[45] = '#';
    for (size_t i = 0; i < 8u; ++i) {
        dst[46u + i * 2u] = kHex[(digest[i] >> 4) & 0xFu];
        dst[46u + i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    dst[62] = '\0';
}

void mark_readonly_global_loads(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_PREAMBLE_GLOBAL_OPT");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable) return;

    bool has_global_write = false;
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
                if (op == nir_intrinsic_store_global ||
                    op == nir_intrinsic_global_atomic ||
                    op == nir_intrinsic_global_atomic_swap ||
                    op == nir_intrinsic_store_ssbo ||
                    op == nir_intrinsic_ssbo_atomic ||
                    op == nir_intrinsic_ssbo_atomic_swap) {
                    has_global_write = true;
                    break;
                }
            }
            if (has_global_write) break;
        }
        if (has_global_write) break;
    }
    nir_foreach_function_impl (impl, nir) {
        nir_block *entry_block = nir_start_block(impl);
        nir_foreach_block (block, impl) {
            const bool is_entry = (block == entry_block);
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_global) {
                    unsigned acc = static_cast<unsigned>(nir_intrinsic_access(intr));
                    if (!has_global_write) {
                        acc |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
                    }
                    if (is_entry &&
                        (acc & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) ==
                            (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) {
                        acc |= ACCESS_CAN_SPECULATE;
                    }
                    nir_intrinsic_set_access(intr, static_cast<enum gl_access_qualifier>(acc));
                }
            }
        }
    }
}

// Peel small constant 32-bit field offsets out of i2i64/u2u64(iadd/ior(dyn32, imm))
// in load_global/store_global address expressions so Mesa's nir_opt_load_store_vectorize
// coalesces scalar struct/matrix loads into vec4 ldg and ir3 uses hardware imm offsets.
void peel_global_const_offset(nir_shader *nir) {
    static const bool s_enable = []() {
        const char *e = std::getenv("NM_AIR_PEEL_GLOBAL_OFF");
        return !e || !e[0] || e[0] != '0';
    }();
    if (!s_enable) return;

    auto extract_peelable_off32 = [](nir_def *ext_def,
                                     nir_op &out_ext_op,
                                     nir_def *&out_dyn32,
                                     uint64_t &out_k) -> bool {
        if (!ext_def || ext_def->bit_size != 64 || ext_def->num_components != 1) return false;
        nir_instr *ei = nir_def_instr(ext_def);
        if (!ei || ei->type != nir_instr_type_alu) return false;
        nir_alu_instr *ealu = nir_instr_as_alu(ei);
        if (ealu->op != nir_op_i2i64 && ealu->op != nir_op_u2u64) return false;
        nir_def *in32 = ealu->src[0].src.ssa;
        if (!in32 || in32->bit_size != 32 || in32->num_components != 1) return false;
        nir_instr *ii = nir_def_instr(in32);
        if (!ii || ii->type != nir_instr_type_alu) return false;
        nir_alu_instr *ialu = nir_instr_as_alu(ii);
        if (ialu->op != nir_op_iadd && ialu->op != nir_op_ior) return false;

        int const_idx = -1;
        uint32_t k = 0;
        for (int s = 0; s < 2; ++s) {
            if (nir_src_is_const(ialu->src[s].src)) {
                const uint32_t v = nir_src_as_uint(ialu->src[s].src);
                if (v > 0u && v <= 65536u) {
                    const_idx = s;
                    k = v;
                    break;
                }
            }
        }
        if (const_idx < 0) return false;
        nir_def *dyn = ialu->src[1 - const_idx].src.ssa;
        if (!dyn || dyn->bit_size != 32 || dyn->num_components != 1) return false;

        if (ialu->op == nir_op_ior) {
            // Only peel ior(dyn, k) when dyn's low bits covering k are provably zero.
            nir_instr *di = nir_def_instr(dyn);
            if (!di || di->type != nir_instr_type_alu) return false;
            nir_alu_instr *dalu = nir_instr_as_alu(di);
            bool disjoint = false;
            if (dalu->op == nir_op_ishl && nir_src_is_const(dalu->src[1].src)) {
                const uint32_t sh = nir_src_as_uint(dalu->src[1].src) & 31u;
                disjoint = (sh < 32u && k < (1u << sh));
            } else if (dalu->op == nir_op_iand) {
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(dalu->src[s].src)) {
                        const uint32_t mask = nir_src_as_uint(dalu->src[s].src);
                        if ((mask & k) == 0u) {
                            disjoint = true;
                            break;
                        }
                    }
                }
            }
            if (!disjoint) return false;
        }

        out_ext_op = ealu->op;
        out_dyn32 = dyn;
        out_k = static_cast<uint64_t>(k);
        return true;
    };

    bool progress = false;
    nir_foreach_function_impl (impl, nir) {
        bool impl_progress = false;
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                nir_src *addr_src = nullptr;
                if (intr->intrinsic == nir_intrinsic_load_global) {
                    addr_src = &intr->src[0];
                } else if (intr->intrinsic == nir_intrinsic_store_global) {
                    addr_src = &intr->src[1];
                } else {
                    continue;
                }
                nir_def *addr = addr_src->ssa;
                if (!addr || addr->bit_size != 64 || addr->num_components != 1) continue;
                nir_instr *ai = nir_def_instr(addr);
                if (!ai || ai->type != nir_instr_type_alu) continue;
                nir_alu_instr *aalu = nir_instr_as_alu(ai);
                if (aalu->op != nir_op_iadd) continue;

                nir_op ext_op = nir_op_i2i64;
                nir_def *dyn32 = nullptr;
                nir_def *base64 = nullptr;
                uint64_t k = 0;
                if (extract_peelable_off32(aalu->src[1].src.ssa, ext_op, dyn32, k)) {
                    base64 = aalu->src[0].src.ssa;
                } else if (extract_peelable_off32(aalu->src[0].src.ssa, ext_op, dyn32, k)) {
                    base64 = aalu->src[1].src.ssa;
                } else {
                    continue;
                }
                if (!base64 || base64->bit_size != 64 || base64->num_components != 1) continue;

                nir_builder b = nir_builder_at(nir_before_instr(instr));
                nir_def *ext = (ext_op == nir_op_i2i64) ? nir_i2i64(&b, dyn32) : nir_u2u64(&b, dyn32);
                nir_def *new_base = nir_iadd(&b, base64, ext);
                nir_def *new_addr = nir_iadd_imm(&b, new_base, k);
                nir_src_rewrite(addr_src, new_addr);
                impl_progress = true;
            }
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
}

// A read-only buffer load may be reordered when nothing in the shader writes buffer or image memory
// (a write through another binding could alias it). ACCESS_CAN_REORDER lets ir3 hoist uniform loads
// into the preamble and use isam.v for the rest.
void promote_readonly_ssbo_can_reorder(nir_shader *nir) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                switch (nir_instr_as_intrinsic(instr)->intrinsic) {
                    case nir_intrinsic_store_ssbo:
                    case nir_intrinsic_ssbo_atomic:
                    case nir_intrinsic_ssbo_atomic_swap:
                    case nir_intrinsic_store_global:
                    case nir_intrinsic_store_global_ir3:
                    case nir_intrinsic_global_atomic:
                    case nir_intrinsic_global_atomic_swap:
                    case nir_intrinsic_image_store:
                    case nir_intrinsic_image_atomic:
                    case nir_intrinsic_image_atomic_swap:
                    case nir_intrinsic_bindless_image_store:
                    case nir_intrinsic_bindless_image_atomic:
                    case nir_intrinsic_bindless_image_atomic_swap:
                        return;
                    default:
                        break;
                }
            }
        }
    }
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_ssbo) continue;
                const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
                if ((acc & ACCESS_NON_WRITEABLE) && !(acc & ACCESS_CAN_REORDER)) {
                    nir_intrinsic_set_access(intr, static_cast<enum gl_access_qualifier>(acc | ACCESS_CAN_REORDER));
                }
            }
        }
    }
}

bool count_ssa_def_cb(nir_def *def, void *state) {
    (void)def;
    (*static_cast<uint64_t *>(state))++;
    return true;
}

bool exceeds_ir3_spill_matrix_budget(const nir_shader *nir,
                                     uint64_t limit,
                                     const char *phase,
                                     std::string &detail) {
    nir_foreach_function_impl(impl, nir) {
        uint64_t nblocks = 0u;
        uint64_t ndefs = 0u;
        nir_foreach_block(block, impl) {
            ++nblocks;
            nir_foreach_instr(instr, block) {
                nir_foreach_def(instr, count_ssa_def_cb, &ndefs);
            }
        }
        if (ir3_spill_matrix_exceeds_budget(nblocks, ndefs, limit)) {
            detail = std::string("IR3 spill-matrix complexity budget exceeded (") + phase +
                     ", blocks=" + std::to_string(nblocks) +
                     ", defs=" + std::to_string(ndefs) +
                     ", limit=" + std::to_string(limit) + ")";
            return true;
        }
    }
    return false;
}

// Greatest-fixed-point pass that collapses closed SSA cycles of `phi`, `csel`, `mov`, `vec`,
// and `pack`/`unpack` instructions whose only external inputs are `nir_undef`.
// Mesa's `nir_opt_remove_phis` only inspects one phi at a time and `nir_opt_undef` refuses to
// replace `nir_undef` when any user is a `phi`. In shaders with structured-CFG state machines
// (e.g., VideoToolbox's `VTMTSComputeFunction` 3-plane `v0a8` path), mutually-recursive loop
// phis seeded solely by `nir_undef` survive all the way into `ir3` as uninitialized hardware
// registers reading stale Adreno SP register-file state from prior dispatches.
// Collapsing provably pure-undef cycles to `nir_undef` lets `nir_opt_undef` + `nir_opt_algebraic`
// fold dead FP comparisons (matching LLVM's `InstSimplify` / `SCCP`) and eliminates the dead CF.
bool is_undef_forwarding_alu(nir_op op) {
    if (nir_op_is_selection(op) || nir_op_is_vec_or_mov(op)) return true;
    switch (op) {
        case nir_op_pack_32_2x16:
        case nir_op_pack_32_2x16_split:
        case nir_op_pack_32_4x8:
        case nir_op_pack_32_4x8_split:
        case nir_op_pack_64_2x32:
        case nir_op_pack_64_2x32_split:
        case nir_op_pack_64_4x16:
        case nir_op_unpack_32_2x16:
        case nir_op_unpack_32_2x16_split_x:
        case nir_op_unpack_32_2x16_split_y:
        case nir_op_unpack_32_4x8:
        case nir_op_unpack_64_2x32:
        case nir_op_unpack_64_2x32_split_x:
        case nir_op_unpack_64_2x32_split_y:
        case nir_op_unpack_64_4x16:
            return true;
        default:
            return false;
    }
}

bool opt_undef_phi_cycles(nir_shader *nir) {
    bool any_progress = false;
    nir_foreach_function_impl (impl, nir) {
        nir_index_ssa_defs(impl);
        const uint32_t num_defs = impl->ssa_alloc;
        if (num_defs == 0u) continue;

        std::vector<uint8_t> is_undef(num_defs, 0u);
        std::vector<nir_instr *> candidates;
        candidates.reserve(64u);

        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type == nir_instr_type_undef) {
                    nir_undef_instr *u = nir_instr_as_undef(instr);
                    if (u->def.index < num_defs) is_undef[u->def.index] = 1u;
                } else if (instr->type == nir_instr_type_phi) {
                    nir_phi_instr *phi = nir_instr_as_phi(instr);
                    if (phi->def.index < num_defs && !exec_list_is_empty(&phi->srcs)) {
                        is_undef[phi->def.index] = 1u;
                        candidates.push_back(instr);
                    }
                } else if (instr->type == nir_instr_type_alu) {
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (alu->def.index < num_defs && is_undef_forwarding_alu(alu->op)) {
                        is_undef[alu->def.index] = 1u;
                        candidates.push_back(instr);
                    }
                }
            }
        }

        if (candidates.empty()) continue;

        bool changed = true;
        while (changed) {
            changed = false;
            for (nir_instr *instr : candidates) {
                if (instr->type == nir_instr_type_phi) {
                    nir_phi_instr *phi = nir_instr_as_phi(instr);
                    if (!is_undef[phi->def.index]) continue;
                    nir_foreach_phi_src (src, phi) {
                        if (!src->src.ssa || src->src.ssa->index >= num_defs ||
                            !is_undef[src->src.ssa->index]) {
                            is_undef[phi->def.index] = 0u;
                            changed = true;
                            break;
                        }
                    }
                } else {
                    nir_alu_instr *alu = nir_instr_as_alu(instr);
                    if (!is_undef[alu->def.index]) continue;
                    const unsigned n = nir_op_infos[alu->op].num_inputs;
                    const unsigned start = nir_op_is_selection(alu->op) ? 1u : 0u;
                    for (unsigned i = start; i < n; ++i) {
                        nir_def *s = alu->src[i].src.ssa;
                        if (!s || s->index >= num_defs || !is_undef[s->index]) {
                            is_undef[alu->def.index] = 0u;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }

        bool impl_progress = false;
        nir_builder b = nir_builder_at(nir_before_impl(impl));
        for (nir_instr *instr : candidates) {
            nir_def *def = (instr->type == nir_instr_type_phi)
                               ? &nir_instr_as_phi(instr)->def
                               : &nir_instr_as_alu(instr)->def;
            if (!is_undef[def->index]) continue;
            b.cursor = nir_before_impl(impl);
            nir_def *u = nir_undef(&b, def->num_components, def->bit_size);
            nir_def_rewrite_uses(def, u);
            nir_instr_remove(instr);
            impl_progress = true;
        }
        if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            any_progress = true;
        }
    }
    return any_progress;
}

bool run_frontend_nir_passes(nir_shader *nir, std::string &budget_err) {
    promote_readonly_ssbo_can_reorder(nir);
    mark_readonly_global_loads(nir);
    nir_lower_global_vars_to_local(nir);
    nir_opt_deref(nir);
    nir_opt_find_array_copies(nir);
    nir_opt_copy_prop_vars(nir);
    nir_opt_dead_write_vars(nir);
    nir_split_var_copies(nir);
    nir_lower_var_copies(nir);
    nir_opt_copy_prop_vars(nir);
    nir_opt_combine_stores(nir, nir_var_all);
    nir_lower_vars_to_ssa(nir);
    nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);

    nir_lower_system_values(nir);
    if (nir->info.stage == MESA_SHADER_COMPUTE) {
        nir_lower_compute_system_values_options cs_opts{};
        // Preserve nir_intrinsic_load_base_workgroup_id (IR3_DP_CS(base_group_x..z) = c1.xyz),
        // which NativeMetal uses to pass exact non-uniform dispatchThreads (W,H,D) for [[threads_per_grid]].
        // Note: AirArgKind::ThreadPosInGrid lowers directly to wgid * wgs + lid so gid never adds base_group!
        cs_opts.has_base_workgroup_id = true;
        nir_lower_compute_system_values(nir, &cs_opts);
    }

    nir_opt_peephole_select_options peephole_opts{};
    peephole_opts.limit = 16;
    peephole_opts.indirect_load_ok = true;
    peephole_opts.expensive_alu_ok = true;

    // Force unrolling of loops with indirect accesses to function-local arrays so nested tile
    // loops promote to SSA rather than lowering to relative GPR loads (`mov r_full, r<a0.x + K>`),
    // which suffer a +4-cycle MERGEDREGS half-register read-after-write hazard on Adreno 740/750.
    if (nir->options && (nir->options->force_indirect_unrolling & nir_var_function_temp) == 0) {
        nir_shader_compiler_options *custom_opts = ralloc(nir, nir_shader_compiler_options);
        if (custom_opts) {
            *custom_opts = *nir->options;
            custom_opts->force_indirect_unrolling = static_cast<nir_variable_mode>(
                custom_opts->force_indirect_unrolling | nir_var_function_temp);
            nir->options = custom_opts;
        }
    }

    for (int iter = 0; iter < 8; ++iter) {
        bool progress = false;
        progress |= nir_opt_copy_prop(nir);
        progress |= nir_opt_constant_folding(nir);
        progress |= nir_opt_algebraic(nir);
        progress |= nir_opt_peephole_select(nir, &peephole_opts);
        progress |= nir_opt_intrinsics(nir);
        progress |= nir_opt_shrink_vectors(nir, false);
        progress |= nir_opt_dce(nir);
        progress |= nir_opt_cse(nir);
        progress |= nir_opt_dead_cf(nir);
        progress |= nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
        if (nir_opt_loop(nir)) {
            progress = true;
            nir_opt_copy_prop(nir);
            nir_opt_dce(nir);
        }
        if (nir_opt_loop_unroll(nir)) {
            progress = true;
            nir_opt_constant_folding(nir);
            nir_opt_deref(nir);
            nir_opt_copy_prop_vars(nir);
            nir_opt_dead_write_vars(nir);
            nir_split_var_copies(nir);
            nir_lower_var_copies(nir);
            nir_opt_combine_stores(nir, nir_var_function_temp);
            nir_lower_vars_to_ssa(nir);
            nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
            const uint64_t pre_limit = ir3_spill_matrix_limit_for_stage(
                nir->info.stage == MESA_SHADER_COMPUTE, false);
            if (exceeds_ir3_spill_matrix_budget(nir, pre_limit, "post-unroll", budget_err)) {
                return false;
            }
        }
        progress |= nir_opt_remove_phis(nir);
        progress |= opt_undef_phi_cycles(nir);
        progress |= nir_opt_undef(nir);
        if (!progress) break;
    }

    // Lower any remaining runtime-indexed local arrays (up to 128 elements) to if-else trees so
    // ir3_finalize_nir never lowers them to relative GPR (`r<a0.x + K>`) accesses.
    if (!exec_list_is_empty(&nir_shader_get_entrypoint(nir)->locals)) {
        if (nir_lower_indirect_derefs_to_if_else_trees(nir, nir_var_function_temp, 128)) {
            nir_opt_deref(nir);
            nir_opt_copy_prop_vars(nir);
            nir_opt_dead_write_vars(nir);
            nir_split_var_copies(nir);
            nir_lower_var_copies(nir);
            nir_opt_combine_stores(nir, nir_var_function_temp);
            nir_lower_vars_to_ssa(nir);
            nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
            for (int iter = 0; iter < 4; ++iter) {
                bool progress = false;
                progress |= nir_opt_copy_prop(nir);
                progress |= nir_opt_constant_folding(nir);
                progress |= nir_opt_algebraic(nir);
                progress |= nir_opt_peephole_select(nir, &peephole_opts);
                progress |= nir_opt_intrinsics(nir);
                progress |= nir_opt_shrink_vectors(nir, false);
                progress |= nir_opt_dce(nir);
                progress |= nir_opt_cse(nir);
                progress |= nir_opt_dead_cf(nir);
                progress |= nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
                progress |= nir_opt_remove_phis(nir);
                progress |= opt_undef_phi_cycles(nir);
                progress |= nir_opt_undef(nir);
                if (!progress) break;
            }
        }
    }

    mark_readonly_global_loads(nir);
    peel_global_const_offset(nir);

    // Sink constants, copies, and UBO loads into their consuming basic blocks to shorten live
    // ranges and skip cold-branch loads before SSBO sub-16 lowering and ir3_finalize_nir.
    nir_opt_sink(nir, static_cast<nir_move_options>(
                          nir_move_const_undef | nir_move_copies | nir_move_load_ubo));

    const uint64_t pre_limit = ir3_spill_matrix_limit_for_stage(
        nir->info.stage == MESA_SHADER_COMPUTE, false);
    if (exceeds_ir3_spill_matrix_budget(nir, pre_limit, "pre-finalize", budget_err)) {
        return false;
    }
    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return true;
}

// NativeMetal packs a single FMT6_16_UINT SSBO descriptor (kElemSize=2, 2B-aligned gpu_va,
// no dedicated FMT6_8_UINT slot+1 descriptor). Mesa ir3_a6xx.c emits ldib/stib.b.typed.1d.u16
// (shift=0) for any 8-bit SSBO, which indexes 2-byte elements by byte offset (2x wrong offset,
// OOB zero for the second half of the buffer). Lower all 8-bit and sub-2B-aligned SSBO accesses
// before ir3_finalize_nir so every SSBO intrinsic reaching ir3 has bit_size >= 16 and align >= 2.
nir_mem_access_size_align nm_ssbo_no8bit_size_align(nir_intrinsic_op intrin,
                                                    uint8_t bytes,
                                                    uint8_t bit_size,
                                                    uint32_t align_mul,
                                                    uint32_t align_offset,
                                                    bool offset_is_const,
                                                    enum gl_access_qualifier access,
                                                    const void *cb_data) {
    (void)offset_is_const;
    (void)access;
    (void)cb_data;
    const uint32_t combined = nir_combined_align(align_mul, align_offset);

    if (bit_size == 16u && combined >= 2u && (bytes & 1u) == 0u) {
        const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / 2u, 4u)));
        return nir_mem_access_size_align{nc, 16u, 2u, nir_mem_access_shift_method_scalar};
    }

    if (bytes >= 4u && combined >= 4u) {
        const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / 4u, 4u)));
        return nir_mem_access_size_align{nc, 32u, 4u, nir_mem_access_shift_method_scalar};
    }

    if (bytes >= 2u && combined >= 2u) {
        const uint8_t nc = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(bytes / 2u, 4u)));
        return nir_mem_access_size_align{nc, 16u, 2u, nir_mem_access_shift_method_scalar};
    }

    if (intrin == nir_intrinsic_load_ssbo) {
        // Odd/1B or align==1 load: align down to 2B (FMT6_16_UINT elem) and extract byte(s).
        // Because descriptors_a740.cpp uses elements=(size_bytes+1)/2, (byte_off>>1) < elements
        // is guaranteed in-bounds for every valid byte of any buffer with size_bytes >= 1.
        return nir_mem_access_size_align{1u, 16u, 2u, nir_mem_access_shift_method_scalar};
    }

    // Sub-16-bit (1B) or align==1 store: lower via 32-bit ssbo_atomic AND+OR so adjacent bytes
    // are preserved atomically and no stib.b.typed.1d.u16 is ever emitted.
    return nir_mem_access_size_align{1u, 32u, 4u, nir_mem_access_shift_method_scalar};
}

void lower_ssbo_sub16_and_unaligned(nir_shader *nir) {
    nir_lower_mem_access_bit_sizes_options opts{};
    opts.callback = nm_ssbo_no8bit_size_align;
    opts.modes = nir_var_mem_ssbo;
    opts.may_lower_unaligned_stores_to_atomics = true;
    opts.cb_data = nullptr;
    if (nir_lower_mem_access_bit_sizes(nir, &opts)) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_dce(nir);
        nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    }
}

bool has_illegal_8bit_or_unaligned_ssbo(const nir_shader *nir, std::string &detail) {
    nir_foreach_function_impl (impl, nir) {
        nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                    const uint32_t bs = intr->def.bit_size;
                    const uint32_t bytes = intr->def.num_components * (bs / 8u);
                    const uint32_t al = nir_intrinsic_align(intr);
                    if (bs < 16u || (bytes & 1u) != 0u || al < 2u) {
                        detail = "internal compiler error: illegal sub-16-bit or align-1 load_ssbo survived lowering (bs=" +
                                 std::to_string(bs) + ", bytes=" + std::to_string(bytes) +
                                 ", align=" + std::to_string(al) + ")";
                        return true;
                    }
                } else if (intr->intrinsic == nir_intrinsic_store_ssbo) {
                    const uint32_t bs = intr->src[0].ssa->bit_size;
                    const uint32_t bytes = intr->num_components * (bs / 8u);
                    const uint32_t al = nir_intrinsic_align(intr);
                    if (bs < 16u || (bytes & 1u) != 0u || al < 2u) {
                        detail = "internal compiler error: illegal sub-16-bit or align-1 store_ssbo survived lowering (bs=" +
                                 std::to_string(bs) + ", bytes=" + std::to_string(bytes) +
                                 ", align=" + std::to_string(al) + ")";
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Metal (MSL / AIR) allows divergent indexing into bindless texture/sampler/image/buffer arrays
// without an explicit NonUniform annotation (unlike SPIR-V). Mesa ir3 only emits the hardware
// `.nonuniform` flag (IR3_INSTR_NONUNIF) when `tex->texture_non_uniform`, `tex->sampler_non_uniform`,
// or `ACCESS_NON_UNIFORM` is set in NIR. Without it, Adreno A7xx executes `.uniform.base2`
// fetches using a single lane's descriptor index (including stale GPR contents from inactive lanes
// inside divergent control flow), causing out-of-bounds descriptor table reads / SMMU faults.
void mark_nonuniform_bindless_accesses(nir_shader *nir) {
    for (int iter = 0; iter < 4; ++iter) {
        nir_divergence_analysis(nir);
        bool changed = false;

        nir_foreach_function_impl (impl, nir) {
            nir_foreach_block (block, impl) {
                nir_foreach_instr (instr, block) {
                    if (instr->type == nir_instr_type_tex) {
                        nir_tex_instr *tex = nir_instr_as_tex(instr);
                        for (unsigned i = 0; i < tex->num_srcs; ++i) {
                            const nir_tex_src &s = tex->src[i];
                            if (!s.src.ssa || !s.src.ssa->divergent) continue;
                            if ((s.src_type == nir_tex_src_texture_handle ||
                                 s.src_type == nir_tex_src_texture_2_handle ||
                                 s.src_type == nir_tex_src_texture_offset) &&
                                !tex->texture_non_uniform) {
                                tex->texture_non_uniform = true;
                                changed = true;
                            } else if ((s.src_type == nir_tex_src_sampler_handle ||
                                        s.src_type == nir_tex_src_sampler_2_handle ||
                                        s.src_type == nir_tex_src_sampler_offset) &&
                                       !tex->sampler_non_uniform) {
                                tex->sampler_non_uniform = true;
                                changed = true;
                            }
                        }
                    } else if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (!nir_intrinsic_has_access(intr)) continue;
                        const unsigned acc = static_cast<unsigned>(nir_intrinsic_access(intr));
                        if (acc & ACCESS_NON_UNIFORM) continue;

                        int rsrc_src = -1;
                        switch (intr->intrinsic) {
                            case nir_intrinsic_store_ssbo:
                                rsrc_src = 1;
                                break;
                            case nir_intrinsic_load_ubo:
                            case nir_intrinsic_load_ubo_vec4:
                            case nir_intrinsic_load_ssbo:
                            case nir_intrinsic_load_ssbo_ir3:
                            case nir_intrinsic_ssbo_atomic:
                            case nir_intrinsic_ssbo_atomic_swap:
                            case nir_intrinsic_get_ssbo_size:
                            case nir_intrinsic_bindless_image_load:
                            case nir_intrinsic_bindless_image_store:
                            case nir_intrinsic_bindless_image_atomic:
                            case nir_intrinsic_bindless_image_atomic_swap:
                            case nir_intrinsic_bindless_image_size:
                            case nir_intrinsic_bindless_image_samples:
                            case nir_intrinsic_bindless_image_samples_identical:
                            case nir_intrinsic_bindless_image_texel_address:
                                rsrc_src = 0;
                                break;
                            default:
                                break;
                        }
                        if (rsrc_src >= 0 && intr->src[rsrc_src].ssa &&
                            intr->src[rsrc_src].ssa->divergent) {
                            nir_intrinsic_set_access(
                                intr,
                                static_cast<enum gl_access_qualifier>(acc | ACCESS_NON_UNIFORM));
                            changed = true;
                        }
                    }
                }
            }
        }
        if (!changed) break;
    }
}

// Detect Adreno cat1 relative GPR mov (`mov-relgpr`: `r<a0.x+k>` src or DST_REL dst) in
// encoded 64-bit IR3 machine code (exact bit layout from Mesa ir3-cat1.xml:125-400).
bool ir3_bin_uses_relgpr_a0(const uint32_t *bin, uint32_t sizedwords) {
    if (!bin || sizedwords < 2u) return false;
    const uint32_t n_insns = sizedwords / 2u;
    for (uint32_t i = 0u; i < n_insns; ++i) {
        const uint64_t w = static_cast<uint64_t>(bin[i * 2u]) |
                           (static_cast<uint64_t>(bin[i * 2u + 1u]) << 32u);
        if (((w >> 61u) & 7u) != 1u) continue; // cat1 only
        if (((w >> 57u) & 3u) != 0u) continue; // mov/cov/mova only
        // mov-relgpr: bits[54:53]==00, bit 11==1, bit 10==0, bits[31:12]==0
        if (((w >> 53u) & 3u) == 0u && ((w >> 10u) & 0x3FFFFFu) == 2u) return true;
        // DST_REL (bit 49): relative dest r<a0.x+k>
        if (((w >> 49u) & 1u) != 0u) return true;
    }
    return false;
}

} // namespace
#endif

LoweringResult compile_air_entry_to_ir3(void *mesa_ir3_compiler,
                                        uint32_t chip_id,
                                        const AirModule &mod,
                                        const AirEntryPointMeta &entry,
                                        const LoweringOptions &opts,
                                        void *mesa_ir3_safe_compiler) {
    LoweringResult res;
#ifndef NM_AIR_HAS_MESA
    (void)mesa_ir3_compiler;
    (void)mesa_ir3_safe_compiler;
    (void)chip_id;
    (void)mod;
    (void)entry;
    (void)opts;
    res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
    res.error_detail = "air-to-nir compiled without NM_AIR_HAS_MESA backend";
    return res;
#else
    auto *compiler = static_cast<struct ir3_compiler *>(mesa_ir3_compiler);
    auto *safe_compiler = static_cast<struct ir3_compiler *>(mesa_ir3_safe_compiler);
    if (!compiler) {
        res.status = NM_AIR_ERR_BACKEND_UNAVAILABLE;
        res.error_detail = "null Mesa ir3_compiler handle";
        return res;
    }

    NirBuildOutput built = lower_air_to_nir(compiler, mod, entry, opts);
    if (built.status != NM_AIR_OK || !built.nir) {
        res.status = built.status != NM_AIR_OK ? built.status : NM_AIR_ERR_NIR_LOWERING_FAILED;
        res.error_detail = built.error_detail;
        if (built.nir) ralloc_free(built.nir);
        return res;
    }

    nir_shader *nir = built.nir;
    res.meta = std::move(built.meta);

#ifndef NDEBUG
    nir_validate_shader(nir, "air-to-nir raw");
#endif
    std::string budget_err;
    if (!run_frontend_nir_passes(nir, budget_err)) {
        ralloc_free(nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = std::move(budget_err);
        return res;
    }
    lower_ssbo_sub16_and_unaligned(nir);
    mark_nonuniform_bindless_accesses(nir);
#ifndef NDEBUG
    nir_validate_shader(nir, "air-to-nir post-frontend");
#endif

    struct ir3_shader_nir_options ir3_nir_opts{};
    ir3_finalize_nir(compiler, &ir3_nir_opts, nir);
    mark_nonuniform_bindless_accesses(nir);

    // Hard compile-time safety invariant (v9): ensure no 8-bit or align-1 SSBO intrinsic reaches
    // ir3_shader_from_nir / ir3_mem_access_size_align (which would emit ldib/stib.b.typed.1d.u16
    // expecting a dedicated FMT6_8_UINT descriptor that NativeMetal does not pack).
    std::string ssbo_err;
    if (has_illegal_8bit_or_unaligned_ssbo(nir, ssbo_err)) {
        ralloc_free(nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = std::move(ssbo_err);
        return res;
    }

    // Hard compile-time safety invariant (R5): Adreno a6xx/a7xx ir3_a6xx.c:emit_atomic() only
    // supports integer atomic ops; float atomics (fadd/fmin/fmax) hit UNREACHABLE("boo").
    // Reject unsupported atomic ops cleanly before calling ir3_shader_from_nir().
    {
        bool unsupported_atomic = false;
        nir_atomic_op bad_op = nir_atomic_op_iadd;
        nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    switch (intr->intrinsic) {
                        case nir_intrinsic_ssbo_atomic:
                        case nir_intrinsic_ssbo_atomic_swap:
                        case nir_intrinsic_global_atomic:
                        case nir_intrinsic_global_atomic_swap:
                        case nir_intrinsic_image_atomic:
                        case nir_intrinsic_image_atomic_swap:
                        case nir_intrinsic_bindless_image_atomic:
                        case nir_intrinsic_bindless_image_atomic_swap:
                        case nir_intrinsic_shared_atomic:
                        case nir_intrinsic_shared_atomic_swap: {
                            const nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
                            switch (aop) {
                                case nir_atomic_op_iadd:
                                case nir_atomic_op_imin:
                                case nir_atomic_op_umin:
                                case nir_atomic_op_imax:
                                case nir_atomic_op_umax:
                                case nir_atomic_op_iand:
                                case nir_atomic_op_ior:
                                case nir_atomic_op_ixor:
                                case nir_atomic_op_xchg:
                                case nir_atomic_op_cmpxchg:
                                    break;
                                default:
                                    unsupported_atomic = true;
                                    bad_op = aop;
                                    break;
                            }
                            break;
                        }
                        default:
                            break;
                    }
                    if (unsupported_atomic) break;
                }
                if (unsupported_atomic) break;
            }
            if (unsupported_atomic) break;
        }
        if (unsupported_atomic) {
            ralloc_free(nir);
            res.status = NM_AIR_ERR_UNSUPPORTED_INTRINSIC;
            res.error_detail = "unsupported Adreno atomic op=" + std::to_string(static_cast<unsigned>(bad_op));
            return res;
        }
    }

    // Hard compile-time memory safety guard (#387): bound live NIR blocks * SSA defs before
    // ir3_shader_from_nir -> ir3_ra -> ir3_spill::compute_next_distance() allocates
    // 2 * sizeof(unsigned) * block_count * definitions_count (~8B per pair).
    std::string spill_budget_err;
    const uint64_t post_limit = ir3_spill_matrix_limit_for_stage(
        nir->info.stage == MESA_SHADER_COMPUTE, true);
    if (exceeds_ir3_spill_matrix_budget(nir, post_limit, "post-finalize", spill_budget_err)) {
        ralloc_free(nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = std::move(spill_budget_err);
        return res;
    }

    const bool nir_uses_fp16 = (nir->info.bit_sizes_float & 16u) != 0;

    if (opts.capture_nir) {
        res.nir_text = nir_to_string(nir);
    }

    struct ir3_shader_options sh_opts{};
    if (entry.stage == AirStage::Fragment && res.meta.uses_subgroups) {
        // Force single wavesize (64) for FS subgroup shaders so nir_load_subgroup_size folds to
        // immediate 64 instead of reading unpopulated IR3_DP_FS(subgroup_size) driver params.
        sh_opts.api_wavesize = IR3_SINGLE_ONLY;
        sh_opts.real_wavesize = IR3_SINGLE_ONLY;
    } else {
        sh_opts.api_wavesize = IR3_SINGLE_OR_DOUBLE;
        sh_opts.real_wavesize = IR3_SINGLE_OR_DOUBLE;
    }

    static const bool s_single_on_spill = []() {
        const char *e = std::getenv("NM_AIR_CS_SINGLE_ON_SPILL");
        return !e || !e[0] || e[0] != '0';
    }();
    static const bool s_log_fs_spill = []() {
        const char *e = std::getenv("NATIVE_METAL_LOG_FS_SPILL");
        return e && e[0] && e[0] != '0';
    }();
    const bool eligible_single_on_spill =
        s_single_on_spill &&
        (entry.stage == AirStage::Compute || entry.stage == AirStage::Fragment) &&
        sh_opts.real_wavesize == IR3_SINGLE_OR_DOUBLE;
    nir_shader *spill_retry_nir =
        eligible_single_on_spill ? nir_shader_clone(nullptr, nir) : nullptr;
    nir_shader *safe_delay_nir =
        (safe_compiler && safe_compiler != compiler && nir_uses_fp16)
            ? nir_shader_clone(nullptr, nir)
            : nullptr;

    // ir3_shader_from_nir takes ownership of `nir`!
    struct ir3_shader *shader = ir3_shader_from_nir(compiler, nir, &sh_opts);
    if (!shader) {
        ralloc_free(nir);
        if (spill_retry_nir) ralloc_free(spill_retry_nir);
        if (safe_delay_nir) ralloc_free(safe_delay_nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_from_nir returned null";
        return res;
    }

    struct ir3_shader_key key{};
    struct ir3_shader_variant *v =
        ir3_shader_get_variant(shader, &key, false, opts.capture_disasm, nullptr, nullptr);
    if (!v || !v->bin || v->info.size == 0 || v->info.sizedwords == 0) {
        ir3_shader_destroy(shader);
        if (spill_retry_nir) ralloc_free(spill_retry_nir);
        if (safe_delay_nir) ralloc_free(safe_delay_nir);
        res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
        res.error_detail = "ir3_shader_get_variant failed to emit Adreno 740 IR3 binary";
        return res;
    }

    struct ir3_shader_options final_sh_opts = sh_opts;
    if (spill_retry_nir) {
        if (v->info.double_threadsize && v->pvtmem_size > 0u) {
            struct ir3_shader_options single_opts = sh_opts;
            single_opts.api_wavesize = IR3_SINGLE_ONLY;
            single_opts.real_wavesize = IR3_SINGLE_ONLY;
            struct ir3_shader *s2 = ir3_shader_from_nir(compiler, spill_retry_nir, &single_opts);
            spill_retry_nir = nullptr;
            if (s2) {
                struct ir3_shader_variant *v2 =
                    ir3_shader_get_variant(s2, &key, false, opts.capture_disasm, nullptr, nullptr);
                if (v2 && v2->bin && v2->info.size > 0 && v2->info.sizedwords > 0 &&
                    v2->pvtmem_size < v->pvtmem_size) {
                    if (s_log_fs_spill && entry.stage == AirStage::Fragment) {
                        std::fprintf(stderr,
                                     "[NM-AIR] FS-SINGLE-ON-SPILL fn=%s pvt=%u->%u regs=%d->%d instr=%u->%u\n",
                                     entry.func_name.c_str(), v->pvtmem_size, v2->pvtmem_size,
                                     v->info.max_reg + 1, v2->info.max_reg + 1,
                                     v->info.sizedwords / 2u, v2->info.sizedwords / 2u);
                    }
                    ir3_shader_destroy(shader);
                    shader = s2;
                    v = v2;
                    final_sh_opts = single_opts;
                } else {
                    ir3_shader_destroy(s2);
                }
            }
        } else {
            ralloc_free(spill_retry_nir);
            spill_retry_nir = nullptr;
        }
    }

    if (safe_delay_nir) {
        if ((v->info.max_half_reg >= 0 || nir_uses_fp16) &&
            ir3_bin_uses_relgpr_a0(v->bin, v->info.sizedwords)) {
            struct ir3_shader *s_safe = ir3_shader_from_nir(safe_compiler, safe_delay_nir, &final_sh_opts);
            safe_delay_nir = nullptr;
            if (s_safe) {
                struct ir3_shader_variant *v_safe =
                    ir3_shader_get_variant(s_safe, &key, false, opts.capture_disasm, nullptr, nullptr);
                if (v_safe && v_safe->bin && v_safe->info.size > 0 && v_safe->info.sizedwords > 0) {
                    ir3_shader_destroy(shader);
                    shader = s_safe;
                    v = v_safe;
                } else {
                    ir3_shader_destroy(s_safe);
                }
            }
        } else {
            ralloc_free(safe_delay_nir);
            safe_delay_nir = nullptr;
        }
    }

    res.ir3_bytes.resize(v->info.size);
    std::memcpy(res.ir3_bytes.data(), v->bin, v->info.size);

    if (opts.capture_disasm && v->disasm_info.disasm) {
        res.disasm_text = v->disasm_info.disasm;
    }

    NmAirReflection &refl = res.reflection;
    std::memset(&refl, 0, sizeof(refl));
    refl.chip_id = chip_id;
    refl.stage = stage_to_cabi(entry.stage);
    refl.sizedwords = v->info.sizedwords;
    refl.binary_bytes = v->info.size;
    refl.constlen_vec4s = v->constlen;
    refl.instrlen_blocks = v->instrlen;
    refl.max_full_reg = v->info.max_reg;
    refl.max_half_reg = v->info.max_half_reg;
    refl.full_reg_footprint = (v->info.max_reg >= 0) ? static_cast<uint32_t>(v->info.max_reg + 1) : 0u;
    refl.half_reg_footprint = (v->info.max_half_reg >= 0) ? static_cast<uint32_t>(v->info.max_half_reg + 1) : 0u;
    refl.branchstack = ir3_shader_branchstack_hw(v);
    refl.shared_size_bytes = v->shared_size;
    refl.pvtmem_size_bytes = v->pvtmem_size;
    refl.subgroup_size = v->info.subgroup_size;
    refl.max_waves = v->info.max_waves;
    refl.local_size[0] = v->local_size[0] ? v->local_size[0] : res.meta.local_size[0];
    refl.local_size[1] = v->local_size[1] ? v->local_size[1] : res.meta.local_size[1];
    refl.local_size[2] = v->local_size[2] ? v->local_size[2] : res.meta.local_size[2];

    refl.total_in = v->total_in;
    refl.sysval_in = v->sysval_in;
    refl.varying_in = v->varying_in;
    refl.attr_in = v->attr_in;
    refl.num_uavs = v->num_uavs;
    refl.num_samp = (v->num_samp > 0) ? static_cast<uint32_t>(v->num_samp) : 0u;
    refl.fb_fetch_mask = res.meta.fb_fetch_mask;

    const bool has_kill = v->has_kill || res.meta.uses_discard;
    if (v->info.max_half_reg >= 0 || nir_uses_fp16) refl.flags |= NM_AIR_REFL_USES_FP16;
    if (res.meta.uses_bindless)    refl.flags |= NM_AIR_REFL_USES_BINDLESS;
    if (v->info.double_threadsize) refl.flags |= NM_AIR_REFL_DOUBLE_THREADSIZE;
    if (v->writes_pos)             refl.flags |= NM_AIR_REFL_WRITES_POSITION;
    if (has_kill)                  refl.flags |= (NM_AIR_REFL_USES_DISCARD | NM_AIR_REFL_HAS_KILL);
    if (v->early_preamble)         refl.flags |= NM_AIR_REFL_EARLY_PREAMBLE;
    if (res.meta.uses_subgroups)   refl.flags |= NM_AIR_REFL_USES_SUBGROUPS;
    if (v->shared_size > 0 || res.meta.uses_shared_mem) refl.flags |= NM_AIR_REFL_USES_SHARED_MEM;
    if (v->mergedregs)             refl.flags |= NM_AIR_REFL_MERGED_REGS;
    if (v->need_pixlod)            refl.flags |= NM_AIR_REFL_NEED_PIXLOD;
    if (v->need_full_quad)         refl.flags |= NM_AIR_REFL_NEED_FULL_QUAD;
    if (v->no_earlyz)              refl.flags |= NM_AIR_REFL_NO_EARLYZ;
    if (v->sample_shading)         refl.flags |= NM_AIR_REFL_SAMPLE_SHADING;
    if (v->dual_src_blend)         refl.flags |= NM_AIR_REFL_DUAL_SRC_BLEND;
    if (v->writes_smask)           refl.flags |= NM_AIR_REFL_WRITES_SMASK;
    if (v->writes_psize)           refl.flags |= NM_AIR_REFL_WRITES_PSIZE;
    if (v->pvtmem_per_wave)        refl.flags |= NM_AIR_REFL_PVTMEM_PER_WAVE;
    if (v->frag_face)              refl.flags |= NM_AIR_REFL_FRAG_FACE;
    if (entry.stage == AirStage::Compute && (v->cs.force_linear_dispatch || res.meta.uses_subgroups)) refl.flags |= NM_AIR_REFL_CS_FORCE_LINEAR;
    if (entry.stage == AirStage::Compute && v->cs.round_robin_mode)      refl.flags |= NM_AIR_REFL_CS_ROUND_ROBIN;
    if (entry.stage == AirStage::Compute && v->has_barrier)              refl.flags |= NM_AIR_REFL_CS_HAS_BARRIER;

    sha256_bytes(res.ir3_bytes.data(), res.ir3_bytes.size(), refl.binary_sha256);

    // Initialize all hardware regids/locs to unused sentinels (0xFC for regids, 0xFF for VPC locs).
    constexpr uint32_t kInvalidReg = NM_AIR_INVALID_REGID;
    constexpr uint32_t kInvalidLoc = 0xFFu;
    refl.consts_ubo_idx = -1;
    refl.constant_data_offset = v->info.constant_data_offset;
    refl.constant_data_size = v->constant_data_size;

    refl.cs_local_id_regid = kInvalidReg;
    refl.cs_wgid_constid = kInvalidReg;
    refl.cs_wgsize_constid = kInvalidReg;
    refl.cs_num_workgroups_constid = kInvalidReg;

    refl.vs_vertex_id_regid = kInvalidReg;
    refl.vs_instance_id_regid = kInvalidReg;
    refl.vs_pos_regid = kInvalidReg;
    refl.vs_psize_regid = kInvalidReg;
    refl.vs_layer_regid = kInvalidReg;
    refl.vs_viewport_regid = kInvalidReg;
    refl.vs_driver_param_offset_vec4 = 0u;
    refl.vs_driver_param_dwords = 0u;
    refl.vs_clip_dist0_regid = kInvalidReg;
    refl.vs_clip_dist1_regid = kInvalidReg;
    refl.vs_clip_mask = 0u;

    refl.fs_face_regid = kInvalidReg;
    refl.fs_sample_id_regid = kInvalidReg;
    refl.fs_sample_mask_in_regid = kInvalidReg;
    refl.fs_coord_xy_regid = kInvalidReg;
    refl.fs_coord_zw_regid = kInvalidReg;
    for (int i = 0; i < 7; ++i) refl.fs_ij_regid[i] = kInvalidReg;
    refl.fs_depth_regid = kInvalidReg;
    refl.fs_smask_out_regid = kInvalidReg;
    refl.fs_stencilref_regid = kInvalidReg;
    for (int i = 0; i < 8; ++i) refl.fs_mrt_regid[i] = kInvalidReg;
    refl.fs_primid_loc = kInvalidLoc;
    refl.fs_viewid_loc = kInvalidLoc;

    const struct ir3_const_state *cs = ir3_const_state(v);
    if (cs) {
        refl.consts_ubo_idx = cs->consts_ubo.idx;
    }

    if (entry.stage == AirStage::Compute) {
        // On A740, ir3 allocates SYSTEM_VALUE_WORKGROUP_ID in shared reg r48.x (0xC0), NOT driver params!
        // Leave cs_wgid_constid = 0xFC when unused (Mesa tu_shader.cc:2227) — never overwrite with dp_base!
        refl.cs_local_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
        refl.cs_wgid_constid = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);
        if (cs && cs->num_driver_params > 0) {
            const uint32_t dp_base = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4 * 4u;
            refl.cs_wgsize_constid = dp_base + IR3_DP_CS(local_group_size_x);
            refl.cs_num_workgroups_constid = dp_base + IR3_DP_CS(num_work_groups_x);
        }
    } else if (entry.stage == AirStage::Vertex) {
        refl.vs_vertex_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_VERTEX_ID);
        refl.vs_instance_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_INSTANCE_ID);
        refl.vs_pos_regid = ir3_find_output_regid(v, VARYING_SLOT_POS);
        refl.vs_psize_regid = ir3_find_output_regid(v, VARYING_SLOT_PSIZ);
        refl.vs_layer_regid = ir3_find_output_regid(v, VARYING_SLOT_LAYER);
        refl.vs_viewport_regid = ir3_find_output_regid(v, VARYING_SLOT_VIEWPORT);
        refl.vs_clip_dist0_regid = ir3_find_output_regid(v, VARYING_SLOT_CLIP_DIST0);
        refl.vs_clip_dist1_regid = ir3_find_output_regid(v, VARYING_SLOT_CLIP_DIST1);
        uint32_t cmask = v->clip_mask;
        if (cmask == 0u) {
            if (VALIDREG(refl.vs_clip_dist0_regid)) {
                auto it = res.meta.output_compmask_by_slot.find(VARYING_SLOT_CLIP_DIST0);
                cmask |= (it != res.meta.output_compmask_by_slot.end() && it->second) ? (it->second & 0xFu) : 0xFu;
            }
            if (VALIDREG(refl.vs_clip_dist1_regid)) {
                auto it = res.meta.output_compmask_by_slot.find(VARYING_SLOT_CLIP_DIST1);
                cmask |= ((it != res.meta.output_compmask_by_slot.end() && it->second) ? (it->second & 0xFu) : 0xFu) << 4;
            }
        }
        refl.vs_clip_mask = cmask & 0xFFu;
        if (cs && cs->num_driver_params > 0 &&
            ir3_const_can_upload(&cs->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS, v->constlen)) {
            refl.vs_driver_param_offset_vec4 = cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
            refl.vs_driver_param_dwords = cs->num_driver_params;
        }

        // Hard compile-time safety invariant (v8 / #403): on Adreno A6XX/A7XX, neither
        // VFD_DEST_CNTL_INSTR nor SP_VS_OUTPUT_REG has a HALF_PRECISION bit — both always read/write
        // 32-bit full registers (rN.c), and VPC interpolators are always 32-bit.
        for (unsigned i = 0; i < v->inputs_count; ++i) {
            if (!v->inputs[i].sysval && v->inputs[i].half) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: VS input allocated to 16-bit half register (VFD requires 32-bit full reg)";
                return res;
            }
        }
        for (unsigned i = 0; i < v->outputs_count; ++i) {
            if (v->outputs[i].half) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: VS output allocated to 16-bit half register (SP_VS_OUTPUT_REG/VPC requires 32-bit full reg)";
                return res;
            }
        }
    } else if (entry.stage == AirStage::Fragment) {
        refl.fs_fragcoord_compmask = v->fragcoord_compmask;
        refl.fs_face_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_FRONT_FACE);
        refl.fs_sample_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_SAMPLE_ID);
        refl.fs_sample_mask_in_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_SAMPLE_MASK_IN);
        refl.fs_coord_xy_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_FRAG_COORD);
        refl.fs_coord_zw_regid = VALIDREG(refl.fs_coord_xy_regid) ? (refl.fs_coord_xy_regid + 2u) : kInvalidReg;
        const uint32_t shading_rate_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_FRAG_SHADING_RATE);
        for (unsigned i = 0; i < 7u; ++i) {
            refl.fs_ij_regid[i] = ir3_find_sysval_regid(v, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);
        }
        // Exact A7XX SP_PS_CNTL_1.SYSVAL_REGS_COUNT formula (tu_shader.cc:2395-2414):
        uint32_t sysval_regs = 0;
        for (unsigned i = 0; i < 7u; ++i) {
            if (VALIDREG(refl.fs_ij_regid[i])) {
                sysval_regs += (i == static_cast<unsigned>(IJ_PERSP_CENTER_RHW)) ? 1u : 2u;
            }
        }
        for (uint32_t sv : {refl.fs_face_regid, refl.fs_sample_id_regid,
                            refl.fs_sample_mask_in_regid, shading_rate_regid}) {
            if (VALIDREG(sv)) sysval_regs += 1u;
        }
        for (uint32_t sv : {refl.fs_coord_xy_regid, refl.fs_coord_zw_regid}) {
            if (VALIDREG(sv)) sysval_regs += 2u;
        }
        refl.fs_sysval_regs_count = sysval_regs;

        refl.fs_depth_regid = ir3_find_output_regid(v, FRAG_RESULT_DEPTH);
        refl.fs_smask_out_regid = ir3_find_output_regid(v, FRAG_RESULT_SAMPLE_MASK);
        refl.fs_stencilref_regid = ir3_find_output_regid(v, FRAG_RESULT_STENCIL);
        if (VALIDREG(refl.fs_depth_regid)) refl.flags |= NM_AIR_REFL_WRITES_DEPTH;

        uint32_t fs_alias_comps = 0u;
        for (unsigned i = 0; i < 8u; ++i) {
            int oidx = ir3_find_output(v, static_cast<gl_varying_slot>(FRAG_RESULT_DATA0 + i));
            if (oidx >= 0) {
                const struct ir3_shader_output &fo = v->outputs[oidx];
                refl.fs_mrt_regid[i] = ir3_get_output_regid(&fo);
                if (VALIDREG(fo.regid) || fo.aliased_components) {
                    refl.fs_mrt_written_mask |= (1u << i);
                    if (fo.half) refl.fs_mrt_half_mask |= (1u << i);
                    fs_alias_comps += static_cast<uint32_t>(__builtin_popcount(fo.aliased_components & 0xFu));
                }
            }
        }
        {
            static const bool sLogAlias = []() {
                const char *e = std::getenv("NM_AIR_LOG_ALIAS_RT");
                return e && e[0] != '\0' && e[0] != '0';
            }();
            if (sLogAlias) {
                static std::atomic<uint64_t> g_fs_tot{0};
                static std::atomic<uint64_t> g_fs_hit{0};
                static std::atomic<uint64_t> g_fs_comps{0};
                const uint64_t t = g_fs_tot.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (fs_alias_comps > 0u) {
                    g_fs_hit.fetch_add(1u, std::memory_order_relaxed);
                    g_fs_comps.fetch_add(fs_alias_comps, std::memory_order_relaxed);
                }
                if (t == 1u || t == 25u || (t % 100u) == 0u) {
                    std::fprintf(stderr,
                                 "[NM-AIR] AliasRT: fs_aliased=%llu/%llu total_comps=%llu\n",
                                 static_cast<unsigned long long>(g_fs_hit.load(std::memory_order_relaxed)),
                                 static_cast<unsigned long long>(t),
                                 static_cast<unsigned long long>(g_fs_comps.load(std::memory_order_relaxed)));
                }
            }
        }

        // Exact VPC varying LM transfer mask (tu_shader.cc:2487-2505)
        for (int i = ir3_next_varying(v, -1); i < static_cast<int>(v->inputs_count);
             i = ir3_next_varying(v, i)) {
            if (v->inputs[i].inloc >= v->total_in) continue;
            const unsigned loc = v->inputs[i].inloc;
            const unsigned ncomp = static_cast<unsigned>(util_last_bit(v->inputs[i].compmask));
            for (unsigned j = 0; j < ncomp; ++j) {
                const unsigned comploc = loc + j;
                if (comploc < 128u) refl.fs_varmask[comploc / 32u] |= (1u << (comploc % 32u));
            }
        }
        refl.fs_primid_loc = ir3_find_input_loc(v, VARYING_SLOT_PRIMITIVE_ID);
        refl.fs_viewid_loc = ir3_find_input_loc(v, VARYING_SLOT_VIEW_INDEX);

        // FS initial texture prefetch state (SP_PS_INITIAL_TEX_LOAD_{CNTL,CMD} + INDEX_CMD)
        refl.num_sampler_prefetch = std::min<uint32_t>(v->num_sampler_prefetch, NM_AIR_MAX_SAMPLER_PREFETCH);
        refl.prefetch_bary_type = static_cast<uint32_t>(v->prefetch_bary_type);
        refl.prefetch_end_of_quad = v->prefetch_end_of_quad ? 1u : 0u;
        for (uint32_t i = 0; i < refl.num_sampler_prefetch; ++i) {
            const struct ir3_sampler_prefetch &sp = v->sampler_prefetch[i];
            NmAirSamplerPrefetch &dst = refl.sampler_prefetch[i];
            dst.src = sp.src;
            dst.bindless = sp.bindless ? 1u : 0u;
            dst.samp_id = sp.samp_id;
            dst.tex_id = sp.tex_id;
            dst.samp_bindless_id = sp.samp_bindless_id;
            dst.tex_bindless_id = sp.tex_bindless_id;
            dst.dst = sp.dst;
            dst.wrmask = sp.wrmask;
            dst.half_precision = sp.half_precision;
            dst.tex_opc = (sp.tex_opc == OPC_SAM) ? 0u : static_cast<uint8_t>(sp.tex_opc);
        }

        // Hard compile-time safety invariant (B1-P0.1 / #353 & v8 / #403): verify no FS varying slot
        // collided with a barycentric/sysval slot in v->inputs[], no active flat varying was allocated
        // to a 16-bit half register (flat.b cannot downconvert 32-bit VPC values), and any active
        // non-flat barycentric varying has a valid IJ sysval regid programmed!
        bool has_nonflat_bary = false;
        for (unsigned i = 0; i < v->inputs_count; ++i) {
            if (v->inputs[i].sysval && v->inputs[i].bary) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: FS input slot collided between sysval and barycentric varying";
                return res;
            }
            if (v->inputs[i].bary && v->inputs[i].flat && v->inputs[i].half &&
                v->inputs[i].compmask && v->inputs[i].inloc < v->total_in) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: FS flat varying allocated to 16-bit half register (flat.b requires 32-bit load)";
                return res;
            }
            if (v->inputs[i].bary && !v->inputs[i].flat && v->inputs[i].compmask &&
                v->inputs[i].inloc < v->total_in) {
                has_nonflat_bary = true;
            }
        }
        if (has_nonflat_bary) {
            bool any_ij = false;
            for (unsigned i = 0; i < 7u; ++i) {
                if (VALIDREG(refl.fs_ij_regid[i])) {
                    any_ij = true;
                    break;
                }
            }
            if (!any_ij || refl.fs_sysval_regs_count == 0u) {
                ir3_shader_destroy(shader);
                res.status = NM_AIR_ERR_IR3_COMPILE_FAILED;
                res.error_detail = "internal compiler error: FS uses non-flat barycentric varying without valid IJ sysval";
                return res;
            }
        }
    }

    // Export IR3 hardware input/output registers merged with our AIR metadata.
    res.meta.inputs.clear();
    for (unsigned i = 0; i < v->inputs_count; ++i) {
        NmAirIoSlot slot{};
        slot.slot = v->inputs[i].slot;
        slot.regid = v->inputs[i].regid;
        slot.inloc = v->inputs[i].inloc;
        slot.compmask = v->inputs[i].compmask;
        slot.half = v->inputs[i].half ? 1u : 0u;
        slot.sysval = v->inputs[i].sysval ? 1u : 0u;
        slot.bary = v->inputs[i].bary ? 1u : 0u;
        slot.flat = v->inputs[i].flat ? 1u : 0u;
        slot.interp_mode = v->inputs[i].flat ? 1u : 0u;
        if (auto iit = res.meta.input_interp_by_slot.find(slot.slot); iit != res.meta.input_interp_by_slot.end()) {
            slot.interp_mode = iit->second;
        }
        if (auto nit = res.meta.input_name_by_slot.find(slot.slot); nit != res.meta.input_name_by_slot.end()) {
            format_io_tag(nit->second, slot.name);
        }
        if (!slot.sysval) {
            if (entry.stage == AirStage::Vertex && slot.slot >= VERT_ATTRIB_GENERIC0)
                slot.location = slot.slot - VERT_ATTRIB_GENERIC0;
            else if (entry.stage == AirStage::Fragment && slot.slot >= VARYING_SLOT_VAR0)
                slot.location = slot.slot - VARYING_SLOT_VAR0;
        }
        res.meta.inputs.push_back(slot);
    }

    res.meta.outputs.clear();
    for (unsigned i = 0; i < v->outputs_count; ++i) {
        NmAirIoSlot slot{};
        slot.slot = v->outputs[i].slot;
        slot.regid = v->outputs[i].regid;
        slot.half = v->outputs[i].half ? 1u : 0u;
        slot.aliased_components = v->outputs[i].aliased_components;
        if (auto mit = res.meta.output_compmask_by_slot.find(slot.slot);
            mit != res.meta.output_compmask_by_slot.end() && mit->second != 0) {
            slot.compmask = mit->second;
        } else if (slot.slot == VARYING_SLOT_PSIZ || slot.slot == VARYING_SLOT_LAYER ||
                   slot.slot == VARYING_SLOT_VIEWPORT || slot.slot == FRAG_RESULT_DEPTH ||
                   slot.slot == FRAG_RESULT_SAMPLE_MASK || slot.slot == FRAG_RESULT_STENCIL) {
            slot.compmask = 0x1u;
        } else {
            slot.compmask = 0xFu;
        }
        if (auto nit = res.meta.output_name_by_slot.find(slot.slot); nit != res.meta.output_name_by_slot.end()) {
            format_io_tag(nit->second, slot.name);
        }
        if (entry.stage == AirStage::Fragment && slot.slot >= FRAG_RESULT_DATA0)
            slot.location = slot.slot - FRAG_RESULT_DATA0;
        else if (entry.stage == AirStage::Vertex && slot.slot >= VARYING_SLOT_VAR0)
            slot.location = slot.slot - VARYING_SLOT_VAR0;
        res.meta.outputs.push_back(slot);
    }

    if (cs) {
        for (unsigned i = 0; i < cs->ubo_state.num_enabled; ++i) {
            const struct ir3_ubo_range &r = cs->ubo_state.range[i];
            NmAirUboRange ur{};
            ur.binding = r.ubo.block;
            ur.desc_set = r.ubo.bindless_base;
            ur.bindless = r.ubo.bindless ? 1u : 0u;
            ur.start_bytes = r.start;
            ur.end_bytes = r.end;
            ur.dst_offset_bytes = r.offset;
            res.ubo_ranges.push_back(ur);
        }
        refl.imm_const_offset_vec4 = cs->allocs.max_const_offset_vec4;
    }

    // Exact Turnip tu_xs_get_immediates_packet_size_dwords() formula (tu_shader.cc:1836-1850):
    // On A740 (a7xx_gen2, load_shader_consts_via_preamble=false), immediates are uploaded via CP_LOAD_STATE6_*.
    if (cs && v->imm_state.values && v->imm_state.count > 0 &&
        !compiler->info->props.load_shader_consts_via_preamble) {
        const uint32_t base = cs->allocs.max_const_offset_vec4;
        const int32_t raw_vec4s = static_cast<int32_t>((v->imm_state.count + 3u) / 4u);
        const int32_t clamped_vec4s = std::max<int32_t>(
            std::min<int32_t>(raw_vec4s + static_cast<int32_t>(base), static_cast<int32_t>(v->constlen)) -
                static_cast<int32_t>(base),
            0);
        const uint32_t imm_dwords = static_cast<uint32_t>(clamped_vec4s) * 4u;
        if (imm_dwords > 0) {
            res.imm_words.assign(imm_dwords, 0u);
            const uint32_t copy_n = std::min<uint32_t>(imm_dwords, v->imm_state.count);
            std::memcpy(res.imm_words.data(), v->imm_state.values, copy_n * sizeof(uint32_t));
        }
    }

    ir3_shader_destroy(shader);
    res.status = NM_AIR_OK;
    return res;
#endif
}

} // namespace nm::air
