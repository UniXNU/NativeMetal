// SPDX-License-Identifier: BSD-2-Clause-Patent
// Post-tessellation vertex functions run as the domain shader. That stage has no vertex fetch, so attributes
// are read from the bound buffers here; patch 0 of its input is {patch index, instance index}, see
// compile_tess_stage().

    nir_def *tess_param(uint32_t field, uint32_t comps) {
        uses_buffer_va_table_ = true;
        meta_.uses_bindless = true;
        struct _nir_load_ubo_indices idx{};
        idx.align_mul = 16u;
        idx.align_offset = field & 15u;
        idx.range = NM_AIR_TESS_PARAMS_OFFSET + sizeof(NmAirTessParams);
        return _nir_build_load_ubo(&b_, comps, 32, make_bindless_handle(stage_desc_set(), 31u),
                                   nir_imm_int(&b_, static_cast<int>(field)), idx);
    }

    nir_def *tess_patch_input(uint32_t comp) {
        struct _nir_load_input_indices idx{};
        idx.range = 1;
        idx.dest_type = nir_type_uint32;
        idx.io_semantics.location = VARYING_SLOT_PATCH0;
        idx.io_semantics.num_slots = 1;
        return nir_channel(&b_, _nir_build_load_input(&b_, 2, 32, nir_imm_int(&b_, 0), idx), comp);
    }

    nir_def *tess_load(nir_def *va, uint32_t comps, uint32_t bits) {
        struct _nir_load_global_indices idx{};
        idx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
        idx.align_mul = bits / 8u;
        return _nir_build_load_global(&b_, comps, bits, va, idx);
    }

    // The attribute as the vertex fetch would return it: four 32-bit components.
    nir_def *tess_fetch(uint32_t fmt, nir_def *va, bool as_float) {
        enum { kFloat, kUint, kSint, kUnorm, kSnorm } kind = kFloat;
        uint32_t n = 1, bits = 32;
        nir_def *c[4] = {};
        auto ints = [&](uint32_t first, uint32_t w, bool sign) {
            n = (fmt - first) / 2u + 1u;
            bits = w;
            kind = ((fmt - first) & 1u) ? (sign ? kSnorm : kUnorm) : (sign ? kSint : kUint);
        };
        if (fmt == NM_VTX_FMT_UINT1010102_NORM || fmt == NM_VTX_FMT_INT1010102_NORM) {
            const bool sign = fmt == NM_VTX_FMT_INT1010102_NORM;
            nir_def *w = tess_load(va, 1, 32);
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t width = i < 3u ? 10u : 2u;
                nir_def *pos = nir_imm_int(&b_, static_cast<int>(i * 10u)), *cnt = nir_imm_int(&b_, static_cast<int>(width));
                const float scale = 1.0f / static_cast<float>((1u << (sign ? width - 1u : width)) - 1u);
                c[i] = sign ? nir_fmax(&b_, nir_fmul_imm(&b_, nir_i2f32(&b_, nir_ibitfield_extract(&b_, w, pos, cnt)), scale),
                                       nir_imm_float(&b_, -1.0f))
                            : nir_fmul_imm(&b_, nir_u2f32(&b_, nir_ubitfield_extract(&b_, w, pos, cnt)), scale);
            }
            return nir_vec(&b_, c, 4);
        }
        if (fmt == NM_VTX_FMT_RG11B10_FLOAT) {
            // 5 exponent and 6/6/5 mantissa bits: a half float without sign and with a shorter mantissa.
            nir_def *w = tess_load(va, 1, 32);
            c[0] = nir_ishl_imm(&b_, nir_iand_imm(&b_, w, 0x7FF), 4);
            c[1] = nir_ishl_imm(&b_, nir_iand_imm(&b_, nir_ushr_imm(&b_, w, 11), 0x7FF), 4);
            c[2] = nir_ishl_imm(&b_, nir_ushr_imm(&b_, w, 22), 5);
            for (uint32_t i = 0; i < 3u; ++i) c[i] = nir_f2f32(&b_, nir_u2u16(&b_, c[i]));
            c[3] = nir_imm_float(&b_, 1.0f);
            return nir_vec(&b_, c, 4);
        }
        if (fmt == NM_VTX_FMT_UCHAR4_NORM || fmt == NM_VTX_FMT_UCHAR4_NORM_BGRA) n = 4, bits = 8, kind = kUnorm;
        else if (fmt <= NM_VTX_FMT_FLOAT4) n = fmt;
        else if (fmt == NM_VTX_FMT_HALF || fmt == NM_VTX_FMT_HALF2 || fmt == NM_VTX_FMT_HALF3 || fmt == NM_VTX_FMT_HALF4)
            n = fmt == NM_VTX_FMT_HALF ? 1u : (fmt == NM_VTX_FMT_HALF2 ? 2u : (fmt == NM_VTX_FMT_HALF3 ? 3u : 4u)), bits = 16;
        else if (fmt >= NM_VTX_FMT_INT && fmt <= NM_VTX_FMT_INT4) n = fmt - NM_VTX_FMT_INT + 1u, kind = kSint;
        else if (fmt == NM_VTX_FMT_UINT || fmt == NM_VTX_FMT_UINT2 || fmt == NM_VTX_FMT_UINT3 || fmt == NM_VTX_FMT_UINT4)
            n = fmt == NM_VTX_FMT_UINT ? 1u : (fmt == NM_VTX_FMT_UINT2 ? 2u : (fmt == NM_VTX_FMT_UINT3 ? 3u : 4u)), kind = kUint;
        else if (fmt <= NM_VTX_FMT_UCHAR4) ints(NM_VTX_FMT_UCHAR, 8, false);
        else if (fmt <= NM_VTX_FMT_CHAR4_NORM) ints(NM_VTX_FMT_CHAR, 8, true);
        else if (fmt <= NM_VTX_FMT_USHORT4_NORM) ints(NM_VTX_FMT_USHORT, 16, false);
        else ints(NM_VTX_FMT_SHORT, 16, true);

        nir_def *v = tess_load(va, n, bits);
        for (uint32_t i = 0; i < 4u; ++i) {
            if (i >= n) {
                c[i] = (i < 3u) ? nir_imm_int(&b_, 0)
                                : ((kind == kUint || kind == kSint) ? nir_imm_int(&b_, 1) : nir_imm_float(&b_, 1.0f));
                continue;
            }
            nir_def *x = nir_channel(&b_, v, i);
            const float scale = 1.0f / static_cast<float>((1u << (kind == kSnorm ? bits - 1u : bits % 32u)) - 1u);
            switch (kind) {
                case kFloat: c[i] = bits == 32u ? x : nir_f2f32(&b_, x); break;
                case kUint:  c[i] = nir_u2u32(&b_, x); break;
                case kSint:  c[i] = nir_i2i32(&b_, x); break;
                case kUnorm: c[i] = nir_fmul_imm(&b_, nir_u2f32(&b_, x), scale); break;
                case kSnorm:
                    c[i] = nir_fmax(&b_, nir_fmul_imm(&b_, nir_i2f32(&b_, x), scale), nir_imm_float(&b_, -1.0f));
                    break;
            }
        }
        if (fmt == NM_VTX_FMT_UCHAR4_NORM_BGRA) std::swap(c[0], c[2]);
        nir_def *res = nir_vec(&b_, c, 4);
        // Metal converts 8 and 16-bit integers for a floating point attribute.
        if (as_float && kind == kUint) return nir_u2f32(&b_, res);
        if (as_float && kind == kSint) return nir_i2f32(&b_, res);
        return res;
    }

    nir_def *stage_in_region(bool size) {
        stage_in_region_ = true;
        return tess_param(NM_AIR_STAGE_IN_REGION_OFFSET + (size ? 16u : 0u), 3);
    }

    // The element of a kernel's attribute: MTLStepFunctionThreadPositionInGrid{X,Y,XIndexed,YIndexed} are 5 to 8.
    nir_def *stage_in_element(const NmAirTessAttr &a) {
        const uint32_t axis = (a.step - 5u) & 1u;
        nir_def *element = nir_channel(&b_, thread_pos_in_grid(), axis);
        if (a.rate > 1u) element = nir_udiv_imm(&b_, element, a.rate);
        if (a.step >= 7u) {
            const uint32_t bits = opts_.tess->control_point_index == 1u ? 16u : 32u;
            element = nir_u2u32(&b_, tess_load(
                nir_iadd(&b_, nir_pack_64_2x32(&b_, tess_param(opts_.tess->index_buffer * 8u, 2)),
                         nir_u2u64(&b_, nir_imul_imm(&b_, element, bits / 8u))), 1, bits));
            stage_in_buffer(opts_.tess->index_buffer);
        }
        return nir_iadd(&b_, element, nir_channel(&b_, stage_in_region(false), axis));
    }

    // The encoder only passes the addresses of buffers it finds in the reflection.
    void stage_in_buffer(uint32_t slot) {
        for (const NmAirBinding &b : meta_.bindings) {
            if (b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.metal_index == slot) return;
        }
        NmAirBinding b{};
        b.kind = NM_AIR_BIND_BUFFER_DEVICE;
        b.access = NM_AIR_ACCESS_READ;
        b.metal_index = slot;
        b.desc_set = stage_desc_set();
        b.desc_slot = slot;
        b.address_space = 1u;
        std::snprintf(b.name, sizeof(b.name), "__nm_stage_in%u", slot);
        meta_.bindings.push_back(b);
    }

    // Attribute `arg` of a kernel, of the patch, or of its control point `point`, as a value of type `tid`.
    bool tess_attribute(const AirArgMeta &arg, uint32_t tid, nir_def *point, AirVal &out) {
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        if (!get_vec_info(tid, nc, bs, fp) || nc > 4u || arg.location_index >= 31u) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported patch attribute: " + arg.arg_name);
        }
        out.type_id = tid;
        // A kernel is first compiled without its pipeline, only for the reflection.
        const NmAirTessAttr a = opts_.tess ? opts_.tess->attrs[arg.location_index] : NmAirTessAttr{};
        if (a.format == NM_VTX_FMT_NONE) {
            out.ssa = nir_imm_zero(&b_, nc, bs);
            return true;
        }
        nir_def *element = nullptr;
        switch (a.step) {
            case 2: // PerInstance
                if (a.rate != 0u) element = nir_udiv_imm(&b_, tess_patch_input(1), a.rate);
                break;
            case 3: // PerPatch
                element = tess_patch_input(0);
                break;
            case 1: // PerVertex
            case 4: // PerPatchControlPoint
                if (!point) break;
                element = nir_iadd(&b_, nir_imul_imm(&b_, tess_patch_input(0), entry_.patch_control_points), point);
                if (opts_.tess->control_point_index != 0u) {
                    const uint32_t bits = opts_.tess->control_point_index == 1u ? 16u : 32u;
                    nir_def *list = nir_pack_64_2x32(&b_, tess_param(
                        NM_AIR_TESS_PARAMS_OFFSET + offsetof(NmAirTessParams, control_point_index), 2));
                    element = nir_u2u32(&b_, tess_load(
                        nir_iadd(&b_, list, nir_u2u64(&b_, nir_imul_imm(&b_, element, bits / 8u))), 1, bits));
                }
                break;
            case 5: case 6: case 7: case 8:
                element = stage_in_element(a);
                break;
            default:
                break;
        }
        if (entry_.stage == AirStage::Compute) stage_in_buffer(a.buffer);
        nir_def *off = nir_imm_int(&b_, static_cast<int>(a.offset));
        if (element) {
            off = nir_iadd(&b_, off, entry_.stage == AirStage::Compute ? nir_imul_imm(&b_, element, a.stride)
                : nir_imul(&b_, element, tess_param(
                    NM_AIR_TESS_PARAMS_OFFSET + offsetof(NmAirTessParams, vertex_strides) + a.buffer * 4u, 1)));
        }
        nir_def *va = nir_iadd(&b_, nir_pack_64_2x32(&b_, tess_param(a.buffer * 8u, 2)), nir_u2u64(&b_, off));
        nir_def *v = nir_trim_vector(&b_, tess_fetch(a.format, va, fp), nc);
        if (bs == 1u) v = nir_ine_imm(&b_, v, 0);
        else if (bs < 32u) v = fp ? nir_f2fN(&b_, v, bs) : nir_u2uN(&b_, v, bs);
        out.ssa = v;
        return true;
    }

    // A call of the declaration whose body Metal derives from the vertex descriptor.
    const AirArgMeta *tess_control_point_arg(const std::string &callee) const {
        for (const auto &arg : entry_.inputs) {
            if (arg.kind == AirArgKind::PatchControlPoints && arg.control_point_fn == callee) return &arg;
        }
        return nullptr;
    }

    bool tess_control_point(const AirArgMeta &arg, uint32_t tid, const std::vector<AirVal> &args, AirVal &out) {
        if (args.empty() || !args[0].ssa || tid >= cur_mod_->types.size()) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported control point fetch");
        }
        const std::vector<uint32_t> fields = cur_mod_->types[tid].fields;
        out.is_agg = true;
        out.type_id = tid;
        out.agg.resize(fields.size());
        for (size_t i = 0; i < fields.size(); ++i) {
            if (i >= arg.control_point_fields.size()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported control point layout");
            }
            if (!tess_attribute(arg.control_point_fields[i], fields[i], as_u32(args[0].ssa), out.agg[i])) return false;
        }
        return true;
    }
