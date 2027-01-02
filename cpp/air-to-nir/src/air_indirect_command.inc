// SPDX-License-Identifier: BSD-2-Clause-Patent
// Encoding of indirect commands: patches a command's record, see native_metal/icb_layout.h.

    nir_def *icb_load(nir_def *addr, uint32_t comps) {
        struct _nir_load_global_indices idx{};
        idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
        idx.align_mul = 16u;
        return _nir_build_load_global(&b_, comps, 32, addr, idx);
    }

    void icb_store(nir_def *rec, nir_def *dword, std::initializer_list<nir_def *> v) {
        nir_def *lanes[4];
        uint32_t n = 0;
        for (nir_def *d : v) lanes[n++] = as_u32(d);
        struct _nir_store_global_indices idx{};
        idx.write_mask = (1u << n) - 1u;
        idx.align_mul = 4u;
        _nir_build_store_global(&b_, nir_vec(&b_, lanes, n),
                                nir_iadd(&b_, rec, nir_u2u64(&b_, nir_ishl_imm(&b_, dword, 2))), idx);
    }
    void icb_store(nir_def *rec, uint32_t dword, std::initializer_list<nir_def *> v) {
        icb_store(rec, nir_imm_int(&b_, static_cast<int>(dword)), v);
    }

    nir_def *command_ptr_va(const PointerRef &p) {
        nir_def *va = materialize_buffer_va(p);
        return va ? va : effective_global_va(p);
    }

    bool lower_indirect_command(const std::string &name, const std::vector<AirVal> &args) {
        auto unsupported = [&] {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported AIR/LLVM intrinsic: " + name);
        };
        if (args.size() < 2u || !args[0].is_ptr || !args[1].ssa) return unsupported();
        nir_def *hdr_va = effective_global_va(args[0].ptr);
        nir_def *h0 = icb_load(hdr_va, 4), *h1 = icb_load(nir_iadd_imm(&b_, hdr_va, 16), 4);
        nir_def *stride = nir_channel(&b_, h0, 2);
        nir_def *rec = nir_iadd(&b_, nir_pack_64_2x32(&b_, nir_trim_vector(&b_, h0, 2)),
                                nir_u2u64(&b_, nir_imul(&b_, as_u32(args[1].ssa), stride)));
        auto imm = [&](uint32_t v) { return nir_imm_int(&b_, static_cast<int>(v)); };
        auto lo = [&](nir_def *va) { return nir_unpack_64_2x32_split_x(&b_, va); };
        auto hi = [&](nir_def *va) { return nir_unpack_64_2x32_split_y(&b_, va); };
        auto skip_all = [&] { // CP_NOP over the rest of the record
            nir_def *n = nir_iadd_imm(&b_, nir_ushr_imm(&b_, stride, 2), -1);
            nir_def *odd = nir_inot(&b_, nir_bit_count(&b_, n));
            return nir_ior(&b_, nir_ior_imm(&b_, n, 0x70100000u),
                           nir_ishl_imm(&b_, nir_iand_imm(&b_, odd, 1), 15));
        };
        auto set_table = [&](nir_def *table, nir_def *count, nir_def *index, nir_def *va) {
            nir_push_if(&b_, nir_ult(&b_, index, count));
            icb_store(rec, nir_iadd(&b_, table, nir_ishl_imm(&b_, index, 1)), {lo(va), hi(va)});
        };
        auto set_descriptor = [&](nir_def *index, nir_def *va, bool fragment) {
            nir_def *h = icb_load(nir_iadd_imm(&b_, hdr_va, 32), 4);
            nir_def *desc = nir_iadd(&b_, nir_pack_64_2x32_split(&b_, nir_channel(&b_, h, 2), nir_channel(&b_, h, 3)),
                                     nir_u2u64(&b_, nir_imul(&b_, as_u32(args[1].ssa), nir_channel(&b_, h, 1))));
            icb_store(desc, nir_iadd_imm(&b_, nir_ishl_imm(&b_, index, 5), 16u * NM_ICB_BUFFER_SLOT(0u, fragment) + 2u),
                      {nir_ior_imm(&b_, nir_ishl_imm(&b_, nir_iand_imm(&b_, lo(va), 62), 15), NM_ICB_D2),
                       imm(0u), nir_iand_imm(&b_, lo(va), ~63u), hi(va)});
        };

        if (name == "air.reset_render_command" || name == "air.reset_compute_command") {
            icb_store(rec, 0u, {skip_all()});
            return true;
        }
        if (name == "air.set_pipeline_state_render_command" && args.size() >= 3u && args[2].is_ptr) {
            // The handle is the address of the pipeline's draw state with its length above bit 48.
            nir_def *p = effective_global_va(args[2].ptr);
            icb_store(rec, NM_ICB_R_PSO,
                      {nir_ior_imm(&b_, nir_ushr_imm(&b_, hi(p), 16), NM_ICB_PSO_GROUP),
                       lo(p), nir_iand_imm(&b_, hi(p), 0xFFFF)});
            return true;
        }
        if (starts_with(name, "air.set_vertex_buffer_render_command") && args.size() >= 4u && args[2].is_ptr) {
            nir_def *va = command_ptr_va(args[2].ptr), *index = as_u32(args.back().ssa);
            nir_push_if(&b_, nir_ult(&b_, index, nir_channel(&b_, h1, 3)));
            icb_store(rec, nir_iadd_imm(&b_, nir_iadd(&b_, nir_channel(&b_, h0, 3), nir_ishl_imm(&b_, index, 2)), 1),
                      {lo(va), hi(va)});
            nir_pop_if(&b_, nullptr);
            set_table(nir_channel(&b_, h1, 1), nir_channel(&b_, h1, 3), index, va);
            set_descriptor(index, va, false);
            nir_pop_if(&b_, nullptr);
            return true;
        }
        if (starts_with(name, "air.set_fragment_buffer_render_command") && args.size() >= 4u && args[2].is_ptr) {
            nir_def *va = command_ptr_va(args[2].ptr);
            set_table(nir_channel(&b_, h1, 2), nir_channel(&b_, icb_load(nir_iadd_imm(&b_, hdr_va, 32), 4), 0),
                      as_u32(args.back().ssa), va);
            set_descriptor(as_u32(args.back().ssa), va, true);
            nir_pop_if(&b_, nullptr);
            return true;
        }
        if (name == "air.set_barrier_compute_command" || name == "air.clear_barrier_compute_command") {
            icb_store(rec, NM_ICB_C_BARRIER, {imm(name[4] == 's' ? NM_ICB_WFI : NM_ICB_NOP(0u))});
            return true;
        }
        if (name == "air.set_pipeline_state_compute_command" && args.size() >= 3u && args[2].is_ptr) {
            nir_def *p = effective_global_va(args[2].ptr);
            for (uint32_t i = 0; i < NM_ICB_C_PSO_WORDS; i += 4u) {
                nir_def *v = icb_load(nir_iadd_imm(&b_, p, i * 4u), 4);
                icb_store(rec, NM_ICB_C_PSO + i, {nir_channel(&b_, v, 0), nir_channel(&b_, v, 1),
                                                  nir_channel(&b_, v, 2), nir_channel(&b_, v, 3)});
            }
            return true;
        }
        if (starts_with(name, "air.set_kernel_buffer_compute_command") && args.size() >= 4u && args[2].is_ptr) {
            nir_def *va = command_ptr_va(args[2].ptr);
            set_table(nir_channel(&b_, h1, 1), nir_channel(&b_, h1, 3), as_u32(args.back().ssa), va);
            nir_pop_if(&b_, nullptr);
            return true;
        }
        const bool threads = name == "air.concurrent_dispatch_threads_compute_command";
        if ((threads || name == "air.concurrent_dispatch_threadgroups_compute_command") && args.size() >= 4u) {
            nir_def *grid = args[2].ssa, *local = args[3].ssa;
            nir_def *groups[3], *size[3], *l[3], *empty = nir_imm_false(&b_);
            for (uint32_t i = 0; i < 3u; ++i) {
                l[i] = as_u32(nir_channel(&b_, local, i));
                groups[i] = size[i] = as_u32(nir_channel(&b_, grid, i));
                empty = nir_ior(&b_, empty, nir_ieq_imm(&b_, groups[i], 0));
                if (threads) groups[i] = nir_udiv(&b_, nir_iadd_imm(&b_, nir_iadd(&b_, size[i], l[i]), -1), l[i]);
                else size[i] = nir_imul(&b_, groups[i], l[i]);
            }
            nir_def *zero = imm(0), *at = icb_load(nir_iadd_imm(&b_, hdr_va, offsetof(NmIcbHeader, compute_off)), 1);
            auto put = [&](uint32_t dword, std::initializer_list<nir_def *> v) {
                icb_store(rec, nir_iadd_imm(&b_, at, dword), v);
            };
            put(NM_ICB_C_PARAMS, {groups[0], groups[1], groups[2], imm(3)});
            put(NM_ICB_C_PARAMS + 4u, {threads ? size[0] : zero, threads ? size[1] : zero, threads ? size[2] : zero, imm(64)});
            put(NM_ICB_C_PARAMS + 8u, {l[0], l[1], l[2], imm(6)});
            nir_def *dims = imm(3);
            for (uint32_t i = 0; i < 3u; ++i) {
                dims = nir_ior(&b_, dims, nir_ishl_imm(&b_, nir_iadd_imm(&b_, l[i], -1), 2u + 10u * i));
            }
            put(NM_ICB_C_NDRANGE, {dims, size[0], zero, size[1]});
            put(NM_ICB_C_NDRANGE + 4u, {zero, size[2], zero});
            put(NM_ICB_C_GROUPS, {groups[0], groups[1], groups[2]});
            icb_store(rec, 0u, {nir_bcsel(&b_, empty, skip_all(), imm(NM_ICB_NOP(0u)))});
            return true;
        }
        const bool indexed = starts_with(name, "air.draw_indexed_primitives_render_command");
        if (indexed || name == "air.draw_primitives_render_command") {
            if (args.size() < (indexed ? 8u : 7u)) return unsupported();
            auto u = [&](size_t i) { return as_u32(args[i].ssa); };
            nir_def *prim = u(2), *count, *instances, *base_vertex, *base_instance;
            nir_def *hw_prim = nir_iand_imm(&b_, nir_ushr(&b_, imm(NM_ICB_PRIM_TYPES), nir_ishl_imm(&b_, prim, 2)), 15);
            nir_def *draw = nir_channel(&b_, h1, 0);
            if (indexed) {
                if (!args[4].is_ptr) return unsupported();
                const bool wide = name.size() > 3u && name.compare(name.size() - 3u, 3u, "i32") == 0;
                nir_def *ib = command_ptr_va(args[4].ptr);
                count = u(3), instances = u(5), base_vertex = u(6), base_instance = u(7);
                icb_store(rec, draw, {imm(NM_ICB_DRAW_HDR7), nir_ior_imm(&b_, hw_prim, wide ? 0x900 : 0x500),
                                      instances, count});
                icb_store(rec, nir_iadd_imm(&b_, draw, 4), {imm(0), lo(ib), hi(ib), count});
                icb_store(rec, NM_ICB_R_RESTART_INDEX, {imm(wide ? 0xFFFFFFFFu : 0xFFFFu)});
            } else {
                base_vertex = u(3), count = u(4), instances = u(5), base_instance = u(6);
                icb_store(rec, draw, {imm(NM_ICB_DRAW_HDR3), nir_ior_imm(&b_, hw_prim, 0x180), instances, count});
                icb_store(rec, nir_iadd_imm(&b_, draw, 4), {imm(NM_ICB_NOP(3u))});
            }
            icb_store(rec, NM_ICB_R_PC_CNTL, {imm(indexed ? 1u : 0u)});
            icb_store(rec, NM_ICB_R_INDEX_OFFSET, {base_vertex});
            icb_store(rec, NM_ICB_R_INSTANCE_OFFSET, {base_instance});
            icb_store(rec, NM_ICB_R_VS_PARAMS, {imm(0), base_vertex, base_instance, imm(0)});
            nir_def *empty = nir_ior(&b_, nir_ieq_imm(&b_, count, 0), nir_ieq_imm(&b_, instances, 0));
            icb_store(rec, 0u, {nir_bcsel(&b_, empty, skip_all(), imm(NM_ICB_NOP(0u)))});
            return true;
        }
        return unsupported();
    }
