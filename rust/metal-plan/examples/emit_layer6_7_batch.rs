//! Phase 3 Layer 6 + Layer 7 E2E generator:
//! Emits a CommandBatch combining:
//!   1. Indirect Compute (`CP_EXEC_CS_INDIRECT` + `SS6_INDIRECT` num_workgroups)
//!   2. Hardware A2D Bilinear Mipmap Generation (`generateMipmapsForTexture:`, 128x128 4 mips)
//!   3. `MTLEvent` / `MTLSharedEvent` 64-bit GPU signal (`CP_MEM_WRITE`) + same-submit wait (`CP_WAIT_REG_MEM`)
//!   4. Multi-MRT 4x GMEM Render Pass (BGRA8 + RGBA8_sRGB + RGBA16F + RG8 + TILE6_3 Depth32F)
//!      with `MTLFence` sync + Indirect Draw (`INDIRECT_OP_NORMAL`) + Indirect Indexed Draw (`INDIRECT_OP_INDEXED`).
//! Consumed directly by C++ `pm4-a740` (ASan/UBSan) and verified with real Mesa `cffdump`.

use std::env;
use std::fs;

use metal_plan::{
    compute_linear_mip_layout, compute_tiled63_layout, CacheOwnershipTracker, CommandPlan,
    MemoryLimits, RenderPassAttachment, RenderPassDescriptor, RenderPipelineMrtExt,
    RenderPipelineMrtState, RenderPipelineState, ResourceRegistry, ScissorRect, ViewportRect,
};
use native_metal_schema::{
    batch_flags, visibility_flags, BackendKind, BlendFactor, BlendOp, CoherencyMode, CullMode,
    ImageLayout, IndexType, LoadAction, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, ResourceKind, StoreAction,
    ADRENO740_VA_START,
};

fn main() {
    let out_path = env::args()
        .nth(1)
        .expect("usage: emit_layer6_7_batch <output.batch>");

    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    let mk_buf = |id: u64, kind: ResourceKind, va: u64, size: u64| NmResourceDescriptor {
        token: NmResourceToken {
            id,
            generation: 1,
            kind: kind as u16,
            flags: 0,
        },
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: as_gen,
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
        width: size as u32,
        height: 1,
        stride_bytes: size as u32,
    };

    let mk_tex = |id: u64,
                  va: u64,
                  size: u64,
                  w: u32,
                  h: u32,
                  stride: u32,
                  fmt: PixelFormat,
                  layout: ImageLayout,
                  cap: u32| {
        NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: as_gen,
                size_bytes: size,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: 3,
                capability_flags: cap,
            },
            layout: layout as u16,
            pixel_format: fmt as u16,
            width: w,
            height: h,
            stride_bytes: stride,
        }
    };

    let ind_buf = reg
        .register_resource(mk_buf(801, ResourceKind::Buffer, ADRENO740_VA_START + 0x6000_0000, 4096), None, None)
        .unwrap();
    let idx_buf = reg
        .register_resource(mk_buf(802, ResourceKind::Buffer, ADRENO740_VA_START + 0x6001_0000, 4096), None, None)
        .unwrap();
    let ev_buf = reg
        .register_resource(mk_buf(803, ResourceKind::Buffer, ADRENO740_VA_START + 0x6002_0000, 4096), None, None)
        .unwrap();
    let cs = reg
        .register_resource(mk_buf(804, ResourceKind::ShaderBinary, ADRENO740_VA_START + 0x6003_0000, 4096), None, None)
        .unwrap();
    let vs = reg
        .register_resource(mk_buf(805, ResourceKind::ShaderBinary, ADRENO740_VA_START + 0x6004_0000, 4096), None, None)
        .unwrap();
    let fs = reg
        .register_resource(mk_buf(806, ResourceKind::ShaderBinary, ADRENO740_VA_START + 0x6005_0000, 4096), None, None)
        .unwrap();

    let mip = compute_linear_mip_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 4, 1).unwrap();
    let mip_tex = reg
        .register_resource(
            mk_tex(
                807,
                ADRENO740_VA_START + 0x6010_0000,
                mip.total_bo_bytes,
                128,
                128,
                mip.level_pitch[0],
                PixelFormat::Bgra8Unorm,
                ImageLayout::Linear,
                0,
            ),
            None,
            None,
        )
        .unwrap();

    let mrt0 = reg
        .register_resource(
            mk_tex(810, ADRENO740_VA_START + 0x6100_0000, 2048 * 512, 512, 512, 2048, PixelFormat::Bgra8Unorm, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
            None,
            None,
        )
        .unwrap();
    let mrt1 = reg
        .register_resource(
            mk_tex(811, ADRENO740_VA_START + 0x6120_0000, 2048 * 512, 512, 512, 2048, PixelFormat::Rgba8UnormSrgb, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
            None,
            None,
        )
        .unwrap();
    let mrt2 = reg
        .register_resource(
            mk_tex(812, ADRENO740_VA_START + 0x6140_0000, 4096 * 512, 512, 512, 4096, PixelFormat::Rgba16Float, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
            None,
            None,
        )
        .unwrap();
    let mrt3 = reg
        .register_resource(
            mk_tex(813, ADRENO740_VA_START + 0x6180_0000, 1024 * 512, 512, 512, 1024, PixelFormat::Rg8Unorm, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
            None,
            None,
        )
        .unwrap();
    let depth_t = compute_tiled63_layout(512, 512, PixelFormat::Depth32Float as u16, 1, 1).unwrap();
    let depth = reg
        .register_resource(
            mk_tex(814, ADRENO740_VA_START + 0x61A0_0000, depth_t.total_bo_bytes, 512, 512, depth_t.pixel_pitch, PixelFormat::Depth32Float, ImageLayout::Tiled6_3, visibility_flags::GMEM_APPROVED_BY_BACKEND),
            None,
            None,
        )
        .unwrap();

    let mut plan = CommandPlan::new(
        801,
        BackendKind::XnuAdreno,
        0,
        batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC,
    );
    // NM0: plan for the chip in NM_PLAN_CHIP_ID (hex), e.g. 0x44050a31 (A840); default A740.
    if let Some(c) = std::env::var("NM_PLAN_CHIP_ID").ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    {
        plan.set_chip_id(c);
    }

    // 1. Indirect Compute (writes indirect args first -> auto barrier!)
    plan.blit_fill_buffer(ind_buf, 0, 256, 1);
    plan.bind_compute_pipeline(cs, 0, 4, 8, 2, 1);
    plan.dispatch_compute_indirect(ind_buf, 0, [8, 8, 1], 0x10, None, vec![], vec![])
        .unwrap();

    // 2. Hardware A2D Bilinear Mipmap Generation
    plan.blit_generate_mipmaps(mip_tex, 4, 1).unwrap();

    // 3. MTLEvent / MTLSharedEvent GPU signal + same-submit wait
    plan.signal_event(Some(ev_buf), 0, 42).unwrap();
    plan.wait_event(Some(ev_buf), 0, 42, true).unwrap();

    // 4. Multi-MRT 4x GMEM Render Pass + MTLFence + Indirect Draws
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![
                RenderPassAttachment { texture: mrt0, resolve_texture: None, load_action: LoadAction::Clear, store_action: StoreAction::Store, clear_value: [0, 0, 0, 0x3F80_0000] },
                RenderPassAttachment { texture: mrt1, resolve_texture: None, load_action: LoadAction::Clear, store_action: StoreAction::Store, clear_value: [0x3F00_0000, 0, 0, 0x3F80_0000] },
                RenderPassAttachment { texture: mrt2, resolve_texture: None, load_action: LoadAction::Clear, store_action: StoreAction::Store, clear_value: [0, 0x3F80_0000, 0, 0x3F80_0000] },
                RenderPassAttachment { texture: mrt3, resolve_texture: None, load_action: LoadAction::Clear, store_action: StoreAction::Store, clear_value: [0x3F80_0000, 0x3F80_0000, 0, 0] },
            ],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: depth,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::DontCare,
                clear_value: [0x3F80_0000, 0, 0, 0],
            }),
            render_width: 512,
            render_height: 512,
            sample_count: 1,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        true,
    )
    .unwrap();

    let pso = RenderPipelineState {
        vs_shader: vs,
        vs_offset: 0,
        vs_constlen_vec4s: 4,
        vs_instrlen: 2,
        vs_full_regs: 4,
        vs_half_regs: 0,
        vs_branchstack: 0,
        vs_flags: 0,
        fs_shader: fs,
        fs_offset: 0,
        fs_constlen_vec4s: 4,
        fs_instrlen: 2,
        fs_full_regs: 8,
        fs_half_regs: 4,
        fs_branchstack: 0,
        fs_flags: 0,
        vpc_stride: 4,
        pos_loc: 0,
        psize_loc: 255,
        num_nonpos_var: 0,
        vs_out_count: 1,
        vfd_vertex_regid: 0,
        vfd_instance_regid: 0xFC,
        ps_ij_persp_pixel_regid: 0xFC,
        vs_out_reg: [0x0000_0F00, 0, 0, 0],
        vs_vpc_dst: [0x0000_0004, 0, 0, 0],
        cull_mode: CullMode::None,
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
        mrt0_format: PixelFormat::Bgra8Unorm as u16,
        ps_output_regid: 0,
        ps_sysval_regs: 0,
    };
    let mut mrt_ext = RenderPipelineMrtExt {
        mrt_count: 4,
        ..RenderPipelineMrtExt::default()
    };
    mrt_ext.mrts[0] = RenderPipelineMrtState { pixel_format: PixelFormat::Bgra8Unorm as u16, color_write_mask: 0xF, ps_output_regid: 0, ..RenderPipelineMrtState::default() };
    mrt_ext.mrts[1] = RenderPipelineMrtState { pixel_format: PixelFormat::Rgba8UnormSrgb as u16, color_write_mask: 0xF, blend_enable: true, src_rgb_factor: BlendFactor::SrcAlpha, dst_rgb_factor: BlendFactor::OneMinusSrcAlpha, ps_output_regid: 4, ..RenderPipelineMrtState::default() };
    mrt_ext.mrts[2] = RenderPipelineMrtState { pixel_format: PixelFormat::Rgba16Float as u16, color_write_mask: 0xF, ps_output_regid: 8, ps_output_half: true, ..RenderPipelineMrtState::default() };
    mrt_ext.mrts[3] = RenderPipelineMrtState { pixel_format: PixelFormat::Rg8Unorm as u16, color_write_mask: 0x3, ps_output_regid: 12, ..RenderPipelineMrtState::default() };

    plan.bind_render_pipeline_mrt(pso, Some(mrt_ext)).unwrap();
    plan.set_viewport_and_scissor(
        ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 512.0, height: 512.0, znear: 0.0, zfar: 1.0 },
        ScissorRect { x: 0, y: 0, width: 512, height: 512 },
        0,
    )
    .unwrap();
    plan.fence_sync(true);
    plan.fence_sync(false);
    plan.draw_primitives_indirect(PrimitiveType::TriangleList, ind_buf, 64, 1, 16)
        .unwrap();
    plan.draw_indexed_primitives_indirect(
        PrimitiveType::TriangleList,
        idx_buf,
        0,
        IndexType::UInt16,
        ind_buf,
        128,
        1,
        20,
    )
    .unwrap();
    plan.end_render_pass().unwrap();

    let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).unwrap();
    println!(
        "PASS: metal-plan serialized Layer 6+7 Indirect+MipGen+Events+MRT4 CommandBatch ({} bytes) -> {}",
        frozen.batch_bytes.len(),
        out_path
    );
}
