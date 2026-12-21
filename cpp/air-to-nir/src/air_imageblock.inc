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
        nir_def *w=imageblock_parameter(0);
        nir_def *h=imageblock_parameter(1);
        nir_def *x=nir_umin(&b_,nir_channel(&b_,xy,0),nir_iadd_imm(&b_,w,-1));
        nir_def *y=nir_umin(&b_,nir_channel(&b_,xy,1),nir_iadd_imm(&b_,h,-1));
        out.is_ptr=true;
        out.ptr.kind=PtrKind::ThreadgroupBuffer;
        out.ptr.address_space=4;
        out.ptr.dyn_shared_base=imageblock_parameter(2);
        out.ptr.byte_offset=nir_imul_imm(&b_,nir_iadd(&b_,x,nir_imul(&b_,y,w)),imageblock_stride_);
        return true;
    }
    // The slice copy is issued by the invoking shader lane, after the
    // shader's own workgroup barrier. Do not insert a subgroup barrier in
    // divergent control flow and do not assume one lane per output pixel.
    if (!starts_with(name,"air.write_imageblock_slice_to_texture_2d.") ||
        args.size()!=9 || !args[0].is_ptr || args[0].ptr.kind!=PtrKind::Texture ||
        args[0].ptr.tex_dim!=2 || args[0].ptr.tex_array ||
        !args[1].is_ptr || args[1].ptr.kind!=PtrKind::ThreadgroupBuffer ||
        args[1].ptr.address_space!=4 || !vec2(3) || !vec2(5) || !args[6].ssa ||
        !zero(7))
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported imageblock operation "+name);
    const bool is_f32 = contains(name, ".v4f32") || contains(name, ".v2f32") || contains(name, ".f32");
    const unsigned count = (contains(name, ".v4f16") || contains(name, ".v4f32")) ? 4u :
                           (contains(name, ".v2f16") || contains(name, ".v2f32")) ? 2u :
                           (contains(name, ".f16")   || contains(name, ".f32"))   ? 1u : 0u;
    const unsigned elem_bytes = is_f32 ? 4u : 2u;
    uint64_t region=0;
    if (!count || count*elem_bytes>imageblock_stride_ || !eval_const_u64(args[2].ssa,region) ||
        (region && !vec2(4)))
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"invalid imageblock copy type or extent");
    nir_def *w=imageblock_parameter(0);
    nir_def *h=imageblock_parameter(1);
    nir_def *dims=nir_vec2(&b_,w,h);
    nir_def *origin=nir_umin(&b_,nir_u2u32(&b_,args[3].ssa),dims);
    nir_def *extent=nir_isub(&b_,dims,origin);
    if (region) extent=nir_umin(&b_,extent,nir_u2u32(&b_,args[4].ssa));
    nir_def *dst=nir_u2u32(&b_,args[5].ssa);
    nir_def *lod=nir_u2u32(&b_,args[6].ssa);
    const auto &ptr=args[1].ptr;
    nir_def *base=threadgroup_offset(ptr,ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_,0));
    nir_def *texture=make_tex_mip_write_bindless_handle(args[0].ptr,lod);
    if (!texture) return false;
    meta_.has_imageblock_write = true;
    auto begin_axis = [&](unsigned axis) {
        auto *var=create_temp_var(glsl_uint_type(),"imageblock_index");
        nir_store_var(&b_,var,nir_imm_int(&b_,0),1);
        auto *loop=nir_push_loop(&b_);
        auto *i=nir_load_var(&b_,var);
        auto *test=nir_push_if(&b_,nir_uge(&b_,i,nir_channel(&b_,extent,axis)));
        nir_jump(&b_,nir_jump_break);
        nir_pop_if(&b_,test);
        nir_store_var(&b_,var,nir_iadd_imm(&b_,i,1),1);
        return std::make_pair(loop,i);
    };
    const auto y=begin_axis(1);
    const auto x=begin_axis(0);
    nir_def *delta=nir_vec2(&b_,x.second,y.second);
    nir_def *src=nir_iadd(&b_,origin,delta);
    nir_def *index=nir_iadd(&b_,nir_channel(&b_,src,0),nir_imul(&b_,nir_channel(&b_,src,1),w));
    nir_def *address=nir_iadd(&b_,base,nir_imul_imm(&b_,index,imageblock_stride_));
    struct _nir_load_shared_indices load{};
    load.align_mul=elem_bytes;
    nir_def *v=_nir_build_load_shared(&b_,count,elem_bytes*8u,address,load);
    nir_def *color=resize_vec(is_f32 ? v : nir_f2f32(&b_,v),4);
    nir_def *coord=resize_vec(nir_iadd(&b_,dst,delta),4);
    struct _nir_bindless_image_store_indices write{};
    write.image_dim=GLSL_SAMPLER_DIM_2D;
    write.format=PIPE_FORMAT_NONE;
    write.src_type=nir_type_float32;
    _nir_build_bindless_image_store(&b_,texture,coord,nir_imm_int(&b_,0),color,nir_imm_int(&b_,0),write);
    nir_pop_loop(&b_,x.first);
    nir_pop_loop(&b_,y.first);
    return true;
}
