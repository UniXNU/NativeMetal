// SPDX-License-Identifier: MIT
// Phase 3 Layer 8A E2E example:
//   - Real Desktop formats (RG16Uint, RG16Float UBWC4, R16Float, A8Unorm, Depth16Unorm)
//   - VS/FS isolated bindless sets (SP_GFX_BINDLESS_BASE[0] & [1])
//   - Dynamic depth bias + depth clip clamp (GRAS_SU_POLY_OFFSET_* + GRAS_CL_CNTL)
//   - Depth-only render pass & depth-only PSO (#237.2 zero phantom MRT0)
//   - Hardware A2D Buffer <-> UBWC4 Texture + Linear M2M Buffer -> Texture copies

use std::env;
use std::fs;

use metal_plan::{
    compute_tiled63_layout, compute_ubwc4_layout, CacheOwnershipTracker, CommandPlan,
    MemoryLimits, RenderPassAttachment, RenderPassDescriptor, RenderPipelineMrtExt,
    RenderPipelineMrtState, RenderPipelineState, ResourceRegistry,
};
use native_metal_schema::{
    batch_flags, depth_bias_flags, visibility_flags, BackendKind, BlendFactor, BlendOp,
    CoherencyMode, CullMode, ImageLayout, LoadAction, NmGpuAddress, NmResourceDescriptor,
    NmResourceToken, NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, ResourceKind,
    StoreAction, ADRENO740_VA_START,
};

fn make_buf(id: u64, va: u64, size: u64) -> NmResourceDescriptor {
    NmResourceDescriptor {
        token: NmResourceToken {
            id,
            generation: 1,
            kind: ResourceKind::Buffer as u16,
            flags: 0,
        },
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: 7,
            size_bytes: size,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::OwnedCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 3,
            capability_flags: 0,
        },
        layout: ImageLayout::Linear as u16,
        pixel_format: PixelFormat::None as u16,
        width: size.min(u32::MAX as u64) as u32,
        height: 1,
        stride_bytes: size.min(u32::MAX as u64) as u32,
    }
}

fn make_tex(
    id: u64,
    va: u64,
    size: u64,
    w: u32,
    h: u32,
    stride: u32,
    fmt: PixelFormat,
    layout: ImageLayout,
) -> NmResourceDescriptor {
    NmResourceDescriptor {
        token: NmResourceToken {
            id,
            generation: 1,
            kind: ResourceKind::Texture2D as u16,
            flags: 0,
        },
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: 7,
            size_bytes: size,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::OwnedCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 3,
            capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND
                | visibility_flags::UBWC_APPROVED_BY_BACKEND,
        },
        layout: layout as u16,
        pixel_format: fmt as u16,
        width: w,
        height: h,
        stride_bytes: stride,
    }
}

fn main() {
    let out_path = env::args().nth(1).expect("usage: emit_layer8a_batch <out.batch>");
    let mut reg = ResourceRegistry::new(7, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    let ubwc_rg16f = compute_ubwc4_layout(128, 128, PixelFormat::Rg16Float as u16, 1, 1, 1).unwrap();
    let d16_tiled = compute_tiled63_layout(128, 128, PixelFormat::Depth16Unorm as u16, 1, 1).unwrap();

    let vs = reg.register_resource(make_buf(1, ADRENO740_VA_START + 0x10_0000, 4096), None, None).unwrap();
    let fs = reg.register_resource(make_buf(2, ADRENO740_VA_START + 0x11_0000, 4096), None, None).unwrap();
    let bl_vs = reg.register_resource(make_buf(3, ADRENO740_VA_START + 0x12_0000, 16384), None, None).unwrap();
    let bl_fs = reg.register_resource(make_buf(4, ADRENO740_VA_START + 0x13_0000, 16384), None, None).unwrap();
    let rt_rg16u = reg.register_resource(
        make_tex(5, ADRENO740_VA_START + 0x20_0000, 128 * 512, 128, 128, 512, PixelFormat::Rg16Uint, ImageLayout::Linear),
        None,
        None,
    ).unwrap();
    let rt_rg16f = reg.register_resource(
        make_tex(6, ADRENO740_VA_START + 0x30_0000, ubwc_rg16f.total_bo_bytes, 128, 128, ubwc_rg16f.pixel_pitch, PixelFormat::Rg16Float, ImageLayout::Ubwc4),
        None,
        None,
    ).unwrap();
    let rt_r16f = reg.register_resource(
        make_tex(7, ADRENO740_VA_START + 0x40_0000, 128 * 256, 128, 128, 256, PixelFormat::R16Float, ImageLayout::Linear),
        None,
        None,
    ).unwrap();
    let rt_a8 = reg.register_resource(
        make_tex(8, ADRENO740_VA_START + 0x50_0000, 128 * 128, 128, 128, 128, PixelFormat::A8Unorm, ImageLayout::Linear),
        None,
        None,
    ).unwrap();
    let ds_d16 = reg.register_resource(
        make_tex(9, ADRENO740_VA_START + 0x60_0000, d16_tiled.total_bo_bytes, 128, 128, d16_tiled.pixel_pitch, PixelFormat::Depth16Unorm, ImageLayout::Tiled6_3),
        None,
        None,
    ).unwrap();
    let staging = reg.register_resource(make_buf(10, ADRENO740_VA_START + 0x70_0000, 65536), None, None).unwrap();

    let flags_all = batch_flags::ALLOW_GMEM_BINNING | batch_flags::ALLOW_UBWC;
    let mut plan = CommandPlan::new(8801, BackendKind::XnuAdreno, 0, flags_all);
    // NM0: plan for the chip in NM_PLAN_CHIP_ID (hex), e.g. 0x44050a31 (A840); default A740.
    if let Some(c) = std::env::var("NM_PLAN_CHIP_ID").ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    {
        plan.set_chip_id(c);
    }

    // 1. Upload buffer -> UBWC4 RG16Float texture
    plan.blit_copy_buffer_to_texture(staging, 0, 256, rt_rg16f, 0, 128, 128, ubwc_rg16f.pixel_pitch, 16, 16, 64, 32).unwrap();

    // 2. Pass 1: GMEM 4-MRT Liquid Glass + D16 + VS/FS Bindless(0,1) + DepthBias/Clamp
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![
                RenderPassAttachment {
                    texture: rt_rg16u,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [42, 7, 0, 0],
                    resolve_texture: None,
                },
                RenderPassAttachment {
                    texture: rt_rg16f,
                    load_action: LoadAction::Load,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                    resolve_texture: None,
                },
                RenderPassAttachment {
                    texture: rt_r16f,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0.5f32.to_bits(), 0, 0, 0],
                    resolve_texture: None,
                },
                RenderPassAttachment {
                    texture: rt_a8,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0, 0, 0, 1.0f32.to_bits()],
                    resolve_texture: None,
                },
            ],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: ds_d16,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [1.0f32.to_bits(), 0, 0, 0],
                resolve_texture: None,
            }),
            render_width: 128,
            render_height: 128,
            sample_count: 1,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        true,
    )
    .unwrap();

    let base_pso = RenderPipelineState {
        vs_shader: vs,
        vs_offset: 0,
        vs_constlen_vec4s: 0,
        vs_instrlen: 4,
        vs_full_regs: 4,
        vs_half_regs: 0,
        vs_branchstack: 2,
        vs_flags: 0,
        fs_shader: fs,
        fs_offset: 0,
        fs_constlen_vec4s: 0,
        fs_instrlen: 4,
        fs_full_regs: 6,
        fs_half_regs: 0,
        fs_branchstack: 2,
        fs_flags: 0,
        vpc_stride: 4,
        pos_loc: 0,
        psize_loc: 255,
        num_nonpos_var: 0,
        vs_out_count: 1,
        vfd_vertex_regid: 0xFC,
        vfd_instance_regid: 0xFC,
        ps_ij_persp_pixel_regid: 0xFC,
        vs_out_reg: [0; 4],
        vs_vpc_dst: [0; 4],
        cull_mode: CullMode::Back,
        front_facing_cw: false,
        sample_count: 1,
        color_write_mask: 0xF,
        blend_enable: false,
        src_rgb_factor: BlendFactor::One,
        dst_rgb_factor: BlendFactor::Zero,
        rgb_blend_op: BlendOp::Add,
        src_alpha_factor: BlendFactor::One,
        dst_alpha_factor: BlendFactor::Zero,
        alpha_blend_op: BlendOp::Add,
        mrt0_format: PixelFormat::Rg16Uint as u16,
        ps_output_regid: 0,
        ps_sysval_regs: 0,
    };
    let mrt_spec = |fmt: PixelFormat, reg: u8| RenderPipelineMrtState {
        pixel_format: fmt as u16,
        color_write_mask: 0xF,
        ps_output_regid: reg,
        ..RenderPipelineMrtState::default()
    };
    let mut mrt_ext = RenderPipelineMrtExt {
        mrt_count: 4,
        ..RenderPipelineMrtExt::default()
    };
    mrt_ext.mrts[0] = mrt_spec(PixelFormat::Rg16Uint, 0);
    mrt_ext.mrts[1] = mrt_spec(PixelFormat::Rg16Float, 4);
    mrt_ext.mrts[2] = mrt_spec(PixelFormat::R16Float, 8);
    mrt_ext.mrts[3] = mrt_spec(PixelFormat::A8Unorm, 12);
    plan.bind_render_pipeline_mrt(base_pso, Some(mrt_ext))
        .unwrap();
    plan.set_graphics_bindless(0, bl_vs).unwrap();
    plan.set_graphics_bindless(1, bl_fs).unwrap();
    plan.set_depth_bias(
        2.0,
        1.5,
        0.01,
        true,
        depth_bias_flags::POLY_OFFSET_EN | depth_bias_flags::APPLY_CLIP_MODE,
    )
    .unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.end_render_pass().unwrap();

    // 3. Pass 2: Depth-Only Sysmem D16 pass with mrt_count=0 PSO (#237.2!)
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: ds_d16,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [1.0f32.to_bits(), 0, 0, 0],
                resolve_texture: None,
            }),
            render_width: 128,
            render_height: 128,
            sample_count: 1,
            render_mode: RenderMode::Sysmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        true,
    )
    .unwrap();
    let mut depth_pso = base_pso;
    depth_pso.mrt0_format = PixelFormat::None as u16;
    depth_pso.ps_output_regid = 0xFC;
    plan.bind_render_pipeline_mrt(
        depth_pso,
        Some(RenderPipelineMrtExt {
            mrt_count: 0,
            ..RenderPipelineMrtExt::default()
        }),
    )
    .unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.end_render_pass().unwrap();

    // 4. Readback UBWC4 RG16Float texture -> buffer
    plan.blit_copy_texture_to_buffer(rt_rg16f, 0, 128, 128, ubwc_rg16f.pixel_pitch, 16, 16, 64, 32, staging, 0, 256).unwrap();

    let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
    assert_eq!(frozen.telemetry.gmem_pass_count, 1);
    assert_eq!(frozen.telemetry.sysmem_pass_count, 1);
    assert_eq!(frozen.telemetry.ubwc_pass_count, 1);
    fs::write(&out_path, &frozen.batch_bytes).unwrap();
}
