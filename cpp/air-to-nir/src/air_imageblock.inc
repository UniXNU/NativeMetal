// SPDX-License-Identifier: BSD-2-Clause-Patent
// Explicit single-sample compute imageblocks share the workgroup's local
// memory. Dispatch constants give them a disjoint range after static and
// dynamically-sized threadgroup allocations.
nir_def *imageblock_parameter(unsigned field) {
    nir_def *table=make_bindless_handle(stage_desc_set(),31);
    struct _nir_load_ubo_indices idx{};
    idx.align_mul=4;
    idx.range=400;
    return _nir_build_load_ubo(&b_,1,32,table,nir_imm_int(&b_,384+4*field),idx);
}

bool lower_imageblock_call(const std::string &name, const AirInst &inst,
                           const std::vector<AirVal> &args, AirVal &out) {
    if (!imageblock_stride_) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                                          "imageblock operation without explicit compute layout");
    auto zero = [&](unsigned i) {
        uint64_t value;
        return i<args.size() && eval_const_u64(args[i].ssa,value) && value==0;
    };
    auto vec2 = [&](unsigned i) {
        return i<args.size() && args[i].ssa && args[i].ssa->num_components==2;
    };
    if (name=="air.get_imageblock_width" || name=="air.get_imageblock_height") {
        out.ssa=nir_u2uN(&b_,imageblock_parameter(name=="air.get_imageblock_height"),
                         nir_bit_size_for_scalar(cur_mod_->types[inst.type_id]));
        return true;
    }
    if (name=="air.imageblock_data") {
        if (args.size()!=3 || !vec2(0) || !zero(1) || !zero(2))
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported imageblock sample or slice");
        nir_def *xy=nir_u2u32(&b_,args[0].ssa);
        nir_def *cx=nir_channel(&b_,xy,0);
        nir_def *cy=nir_channel(&b_,xy,1);
        nir_def *w=imageblock_parameter(0);
        nir_def *h=imageblock_parameter(1);
        // Apple Silicon tilebuffer imageblock hardware silently discards writes to
        // out-of-bounds coordinates (cx >= w || cy >= h) rather than clamping onto the
        // border pixel (required by 1-pixel halo kernels such as dotFix). Keep x/y
        // clamped for safe in-bounds shared addressing and attach oob to null_tex_cond.
        nir_def *oob=nir_ior(&b_,nir_uge(&b_,cx,w),nir_uge(&b_,cy,h));
        nir_def *x=nir_umin(&b_,cx,nir_iadd_imm(&b_,w,-1));
        nir_def *y=nir_umin(&b_,cy,nir_iadd_imm(&b_,h,-1));
        out.is_ptr=true;
        out.ptr.kind=PtrKind::ThreadgroupBuffer;
        out.ptr.address_space=4;
        out.ptr.dyn_shared_base=imageblock_parameter(2);
        out.ptr.byte_offset=nir_imul_imm(&b_,nir_iadd(&b_,x,nir_imul(&b_,y,w)),imageblock_stride_);
        out.ptr.null_tex_cond=oob;
        return true;
    }
    // The slice copy is issued by the invoking shader lane, after the
    // shader's own workgroup barrier. Do not insert a subgroup barrier in
    // divergent control flow and do not assume one lane per output pixel.
    const bool is_2d_array = starts_with(name, "air.write_imageblock_slice_to_texture_2d_array.");
    const bool is_2d = starts_with(name, "air.write_imageblock_slice_to_texture_2d.");
    const size_t expected_args = is_2d_array ? 10u : 9u;
    if ((!is_2d && !is_2d_array) || args.size() != expected_args ||
        !args[0].is_ptr || !args[1].is_ptr) {
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported imageblock operation " + name);
    }

    // Handle null / predicated-off / dynamic-selected texture or imageblock pointers.
    if (args[0].ptr.kind == PtrKind::PredicatedOff ||
        (args[0].ptr.kind == PtrKind::Texture && args[0].ptr.is_null_tex)) {
        return true;
    }
    if (args[0].ptr.null_tex_cond) {
        bool const_null = false;
        if (eval_const_bool(args[0].ptr.null_tex_cond, const_null)) {
            if (const_null) return true;
            std::vector<AirVal> next_args = args;
            next_args[0].ptr.null_tex_cond = nullptr;
            next_args[0].ptr.is_null_tex = false;
            return lower_imageblock_call(name, inst, next_args, out);
        }
        std::vector<AirVal> next_args = args;
        next_args[0].ptr.null_tex_cond = nullptr;
        next_args[0].ptr.is_null_tex = false;
        ++dynamic_cf_depth_;
        nir_if *nif = nir_push_if(&b_, nir_inot(&b_, args[0].ptr.null_tex_cond));
        const bool ok = lower_imageblock_call(name, inst, next_args, out);
        nir_pop_if(&b_, nif);
        --dynamic_cf_depth_;
        return ok;
    }
    auto is_valid_ib_arg = [](size_t idx, const PointerRef &p) -> bool {
        if (idx == 0u) {
            if (p.kind == PtrKind::Invalid || p.kind == PtrKind::PredicatedOff) return false;
            if (p.kind == PtrKind::Texture && p.is_null_tex) return false;
            return true;
        }
        return p.kind == PtrKind::ThreadgroupBuffer || p.kind == PtrKind::Selected;
    };
    auto dispatch_selected = [&](size_t idx, bool &handled) -> bool {
        handled = false;
        const PointerRef &sp = args[idx].ptr;
        if (sp.kind != PtrKind::Selected || !sp.sel_true || !sp.sel_false) return true;
        handled = true;
        bool bv = false;
        if (sp.sel_cond && eval_const_bool(sp.sel_cond, bv)) {
            std::vector<AirVal> next_args = args;
            next_args[idx].ptr = bv ? *sp.sel_true : *sp.sel_false;
            return lower_imageblock_call(name, inst, next_args, out);
        }
        const bool t_valid = is_valid_ib_arg(idx, *sp.sel_true);
        const bool f_valid = is_valid_ib_arg(idx, *sp.sel_false);
        if (t_valid && !f_valid) {
            std::vector<AirVal> next_args = args;
            next_args[idx].ptr = *sp.sel_true;
            return lower_imageblock_call(name, inst, next_args, out);
        }
        if (!t_valid && f_valid) {
            std::vector<AirVal> next_args = args;
            next_args[idx].ptr = *sp.sel_false;
            return lower_imageblock_call(name, inst, next_args, out);
        }
        if (!sp.sel_cond) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported imageblock operation " + name);
        }
        std::vector<AirVal> t_args = args;
        std::vector<AirVal> f_args = args;
        t_args[idx].ptr = *sp.sel_true;
        f_args[idx].ptr = *sp.sel_false;
        ++dynamic_cf_depth_;
        nir_if *nif = nir_push_if(&b_, sp.sel_cond);
        bool ok = lower_imageblock_call(name, inst, t_args, out);
        nir_push_else(&b_, nif);
        if (ok) ok = lower_imageblock_call(name, inst, f_args, out);
        nir_pop_if(&b_, nif);
        --dynamic_cf_depth_;
        return ok;
    };
    {
        bool handled = false;
        if (!dispatch_selected(0u, handled)) return false;
        if (handled) return true;
        if (!dispatch_selected(1u, handled)) return false;
        if (handled) return true;
    }

    const PointerRef &tex_ptr = args[0].ptr;
    const bool valid_tex_kind = (tex_ptr.kind == PtrKind::Texture || tex_ptr.kind == PtrKind::GlobalAddr);
    const bool dim_ok = (tex_ptr.kind == PtrKind::GlobalAddr || tex_ptr.is_promoted_tp_argbuf)
                            ? true
                            : (tex_ptr.tex_dim == 2u && tex_ptr.tex_array == is_2d_array);
    const unsigned lod_idx = is_2d_array ? 7u : 6u;
    const unsigned implicit_idx = is_2d_array ? 8u : 7u;
    if (!valid_tex_kind || !dim_ok ||
        args[1].ptr.kind != PtrKind::ThreadgroupBuffer || args[1].ptr.address_space != 4 ||
        !vec2(3) || !vec2(5) || !args[lod_idx].ssa ||
        (is_2d_array && !args[6].ssa) || !zero(implicit_idx)) {
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported imageblock operation " + name);
    }

    // Parse final data type token after the last '.' (e.g. f16, v2f16, v4f16, f32, v2f32, v4f32,
    // i8/v2i8/v4i8, i16/v2i16/v4i16, i32/v2i32/v4i32, and optional s/u prefixes).
    const size_t last_dot = name.rfind('.');
    const std::string dt = (last_dot != std::string::npos) ? name.substr(last_dot + 1) : std::string();
    unsigned count = 1u;
    size_t pos = 0u;
    if (dt.size() >= 3u && dt[0] == 'v' && dt[1] >= '2' && dt[1] <= '4') {
        count = static_cast<unsigned>(dt[1] - '0');
        pos = 2u;
    }
    const std::string scalar = (pos < dt.size()) ? dt.substr(pos) : std::string();
    bool is_fp = false;
    bool is_signed = tex_ptr.tex_signed;
    unsigned elem_bytes = 0u;
    if (scalar == "f16") {
        is_fp = true;
        elem_bytes = 2u;
    } else if (scalar == "f32") {
        is_fp = true;
        elem_bytes = 4u;
    } else if (scalar == "i8" || scalar == "s8" || scalar == "u8") {
        is_fp = false;
        elem_bytes = 1u;
        if (scalar[0] == 's') is_signed = true;
        else if (scalar[0] == 'u') is_signed = false;
    } else if (scalar == "i16" || scalar == "s16" || scalar == "u16") {
        is_fp = false;
        elem_bytes = 2u;
        if (scalar[0] == 's') is_signed = true;
        else if (scalar[0] == 'u') is_signed = false;
    } else if (scalar == "i32" || scalar == "s32" || scalar == "u32") {
        is_fp = false;
        elem_bytes = 4u;
        if (scalar[0] == 's') is_signed = true;
        else if (scalar[0] == 'u') is_signed = false;
    }

    uint64_t region_const = 0;
    const bool region_is_const = args[2].ssa && eval_const_u64(args[2].ssa, region_const);
    const bool needs_size_vec = (!region_is_const || region_const != 0);
    if (!elem_bytes || count * elem_bytes > imageblock_stride_ ||
        !args[2].ssa || (needs_size_vec && !vec2(4))) {
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid imageblock copy type or extent");
    }

    nir_def *w = imageblock_parameter(0);
    nir_def *h = imageblock_parameter(1);
    nir_def *dims = nir_vec2(&b_, w, h);
    nir_def *origin = nir_umin(&b_, nir_u2u32(&b_, args[3].ssa), dims);
    nir_def *extent = nir_isub(&b_, dims, origin);
    if (!region_is_const) {
        nir_def *clamped = nir_umin(&b_, extent, nir_u2u32(&b_, args[4].ssa));
        nir_def *has_reg = (args[2].ssa->bit_size == 1u) ? args[2].ssa : nir_ine_imm(&b_, args[2].ssa, 0);
        extent = nir_bcsel(&b_, has_reg, clamped, extent);
    } else if (region_const != 0) {
        extent = nir_umin(&b_, extent, nir_u2u32(&b_, args[4].ssa));
    }
    nir_def *dst = nir_u2u32(&b_, args[5].ssa);
    nir_def *slice32 = is_2d_array ? nir_u2u32(&b_, args[6].ssa) : nullptr;
    nir_def *lod = nir_u2u32(&b_, args[lod_idx].ssa);
    const auto &ptr = args[1].ptr;
    nir_def *base = threadgroup_offset(ptr, ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0));
    nir_def *texture = make_tex_mip_write_bindless_handle(tex_ptr, lod);
    if (!texture) return false;
    meta_.has_imageblock_write = true;
    auto begin_axis = [&](unsigned axis) {
        auto *var = create_temp_var(glsl_uint_type(), "imageblock_index");
        nir_store_var(&b_, var, nir_imm_int(&b_, 0), 1);
        auto *loop = nir_push_loop(&b_);
        auto *i = nir_load_var(&b_, var);
        auto *test = nir_push_if(&b_, nir_uge(&b_, i, nir_channel(&b_, extent, axis)));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, test);
        nir_store_var(&b_, var, nir_iadd_imm(&b_, i, 1), 1);
        return std::make_pair(loop, i);
    };
    const auto y = begin_axis(1);
    const auto x = begin_axis(0);
    nir_def *delta = nir_vec2(&b_, x.second, y.second);
    nir_def *src = nir_iadd(&b_, origin, delta);
    nir_def *index = nir_iadd(&b_, nir_channel(&b_, src, 0), nir_imul(&b_, nir_channel(&b_, src, 1), w));
    nir_def *address = nir_iadd(&b_, base, nir_imul_imm(&b_, index, imageblock_stride_));
    struct _nir_load_shared_indices load{};
    load.align_mul = elem_bytes;
    nir_def *v = _nir_build_load_shared(&b_, count, elem_bytes * 8u, address, load);
    nir_def *color = nullptr;
    nir_alu_type src_type = nir_type_float32;
    if (is_fp) {
        color = resize_vec(elem_bytes == 4u ? v : nir_f2f32(&b_, v), 4);
        src_type = nir_type_float32;
    } else if (elem_bytes == 1u) {
        nir_def *w32 = is_signed ? nir_i2i32(&b_, v) : nir_u2u32(&b_, v);
        color = resize_vec(w32, 4);
        src_type = is_signed ? nir_type_int32 : nir_type_uint32;
    } else if (elem_bytes == 2u) {
        color = resize_vec(v, 4);
        src_type = is_signed ? nir_type_int16 : nir_type_uint16;
    } else {
        color = resize_vec(v, 4);
        src_type = is_signed ? nir_type_int32 : nir_type_uint32;
    }
    nir_def *dst_xy = nir_iadd(&b_, dst, delta);
    nir_def *coord = is_2d_array
                         ? nir_vec4(&b_, nir_channel(&b_, dst_xy, 0), nir_channel(&b_, dst_xy, 1),
                                    slice32, nir_imm_int(&b_, 0))
                         : resize_vec(dst_xy, 4);
    struct _nir_bindless_image_store_indices write{};
    write.image_dim = GLSL_SAMPLER_DIM_2D;
    write.image_array = is_2d_array;
    write.format = PIPE_FORMAT_NONE;
    write.src_type = src_type;
    _nir_build_bindless_image_store(&b_, texture, coord, nir_imm_int(&b_, 0), color, nir_imm_int(&b_, 0), write);
    nir_pop_loop(&b_, x.first);
    nir_pop_loop(&b_, y.first);
    return true;
}
