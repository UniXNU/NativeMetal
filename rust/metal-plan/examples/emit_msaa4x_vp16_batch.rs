//! Phase 3 Layer 4 + Layer 5 E2E generator:
//! Emits a CommandBatch combining:
//!   1. GMEM 4x MSAA BGRA8 + 4x Depth32F + 16 Viewports/16 Scissors -> 1x UBWC 4.0 hardware resolve
//!   2. Hardware A2D UBWC_4 -> LINEAR decompress into a CAMetalLayer/IOSurface drawable + PresentDrawable
//!   3. EDR RGBA16F 4x MSAA -> auto-routed Sysmem A2D MSAA resolve -> 1x Linear EDR drawable + PresentDrawable
//! Consumed directly by C++ `pm4-a740` (ASan/UBSan) and verified with real Mesa `cffdump`.

use std::env;
use std::fs;

use metal_plan::{
    compute_ubwc4_layout, CacheOwnershipTracker, CommandPlan, MemoryLimits, RenderPassAttachment,
    RenderPassDescriptor, RenderPipelineState, ResourceRegistry, ScissorRect, ViewportRect,
};
use native_metal_schema::{
    batch_flags, visibility_flags, BackendKind, BlendFactor, BlendOp, CoherencyMode, CullMode,
    ImageLayout, LoadAction, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, ResourceKind, StoreAction,
    ADRENO740_VA_START,
};

fn main() {
    let out_path = env::args()
        .nth(1)
        .expect("usage: emit_msaa4x_vp16_batch <output.batch>");

    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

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

    let mk_shader = |id: u64, va: u64| NmResourceDescriptor {
        token: NmResourceToken {
            id,
            generation: 1,
            kind: ResourceKind::ShaderBinary as u16,
            flags: 0,
        },
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: as_gen,
            size_bytes: 4096,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::OwnedCoherent as u32,
            cpu_access_mask: 0,
            gpu_access_mask: 1,
            capability_flags: 0,
        },
        layout: ImageLayout::Linear as u16,
        pixel_format: PixelFormat::None as u16,
        width: 4096,
        height: 1,
        stride_bytes: 4096,
    };

    let ubwc_512 = compute_ubwc4_layout(512, 512, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();

    // 4x MSAA BGRA8 color (512x512 * 16B = 8192 B/row) & 4x Depth32F (transient in GMEM)
    let msaa_c = reg
        .register_resource(
            mk_tex(
                701,
                ADRENO740_VA_START + 0x4000_0000,
                8192 * 512,
                512,
                512,
                8192,
                PixelFormat::Bgra8Unorm,
                ImageLayout::Linear,
                visibility_flags::GMEM_APPROVED_BY_BACKEND,
            ),
            None,
            None,
        )
        .unwrap();
    let msaa_d = reg
        .register_resource(
            mk_tex(
                702,
                ADRENO740_VA_START + 0x4080_0000,
                8192 * 512,
                512,
                512,
                8192,
                PixelFormat::Depth32Float,
                ImageLayout::Tiled6_3,
                visibility_flags::GMEM_APPROVED_BY_BACKEND,
            ),
            None,
            None,
        )
        .unwrap();
    // 1x UBWC 4.0 resolve target (512x512 BGRA8)
    let res_ubwc = reg
        .register_resource(
            mk_tex(
                703,
                ADRENO740_VA_START + 0x4100_0000,
                ubwc_512.total_bo_bytes,
                512,
                512,
                ubwc_512.pixel_pitch,
                PixelFormat::Bgra8Unorm,
                ImageLayout::Ubwc4,
                visibility_flags::GMEM_APPROVED_BY_BACKEND
                    | visibility_flags::UBWC_APPROVED_BY_BACKEND,
            ),
            None,
            None,
        )
        .unwrap();
    // 1x Linear IOSurface/CAMetalLayer drawable (512x512 BGRA8)
    let drawable_lin = reg
        .register_resource(
            mk_tex(
                704,
                ADRENO740_VA_START + 0x4140_0000,
                2048 * 512,
                512,
                512,
                2048,
                PixelFormat::Bgra8Unorm,
                ImageLayout::Linear,
                visibility_flags::GMEM_APPROVED_BY_BACKEND
                    | visibility_flags::SCANOUT_COMPATIBLE,
            ),
            None,
            None,
        )
        .unwrap();
    // EDR RGBA16F 4x MSAA (128x128 * 32B = 4096 B/row) + 1x Linear EDR resolve target (1024 B/row)
    let edr_msaa = reg
        .register_resource(
            mk_tex(
                705,
                ADRENO740_VA_START + 0x4180_0000,
                4096 * 128,
                128,
                128,
                4096,
                PixelFormat::Rgba16Float,
                ImageLayout::Linear,
                visibility_flags::GMEM_APPROVED_BY_BACKEND,
            ),
            None,
            None,
        )
        .unwrap();
    let edr_lin = reg
        .register_resource(
            mk_tex(
                706,
                ADRENO740_VA_START + 0x41A0_0000,
                1024 * 128,
                128,
                128,
                1024,
                PixelFormat::Rgba16Float,
                ImageLayout::Linear,
                visibility_flags::GMEM_APPROVED_BY_BACKEND
                    | visibility_flags::SCANOUT_COMPATIBLE,
            ),
            None,
            None,
        )
        .unwrap();
    let vs = reg
        .register_resource(mk_shader(707, ADRENO740_VA_START + 0x41C0_0000), None, None)
        .unwrap();
    let fs = reg
        .register_resource(mk_shader(708, ADRENO740_VA_START + 0x41C1_0000), None, None)
        .unwrap();

    let pso_bgra = RenderPipelineState {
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
        fs_full_regs: 4,
        fs_half_regs: 2,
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
        sample_count: 4,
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

    let mut plan = CommandPlan::new(
        701,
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

    // 1. GMEM 4x MSAA + 4x Depth32F -> 1x UBWC 4.0 resolve + 16 Viewports / 16 Scissors!
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: msaa_c,
                resolve_texture: Some(res_ubwc),
                load_action: LoadAction::Clear,
                store_action: StoreAction::MultisampleResolve,
                clear_value: [0, 0, 0, 0x3F80_0000],
            }],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: msaa_d,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::DontCare,
                clear_value: [0x3F80_0000, 0, 0, 0],
            }),
            render_width: 512,
            render_height: 512,
            sample_count: 4,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        true,
    )
    .unwrap();
    plan.bind_render_pipeline(pso_bgra).unwrap();
    let vp16: Vec<(ViewportRect, ScissorRect, u32)> = (0..16u32)
        .map(|i| {
            (
                ViewportRect {
                    origin_x: ((i % 4) * 128) as f32,
                    origin_y: ((i / 4) * 128) as f32,
                    width: 128.0,
                    height: 128.0,
                    znear: 0.0,
                    zfar: 1.0,
                },
                ScissorRect {
                    x: (i % 4) * 128,
                    y: (i / 4) * 128,
                    width: 128,
                    height: 128,
                },
                i,
            )
        })
        .collect();
    plan.set_viewports_and_scissors(vp16).unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.end_render_pass().unwrap();

    // 2. Layer 4: A2D UBWC_4 -> Linear IOSurface decompress + PresentDrawable!
    plan.blit_copy_texture(res_ubwc, drawable_lin, 512, 512);
    plan.present_drawable(drawable_lin);

    // 3. Layer 5 EDR: RGBA16F 4x MSAA -> Sysmem A2D MSAA resolve -> PresentDrawable!
    let mut pso_edr = pso_bgra;
    pso_edr.mrt0_format = PixelFormat::Rgba16Float as u16;
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: edr_msaa,
                resolve_texture: Some(edr_lin),
                load_action: LoadAction::Clear,
                store_action: StoreAction::MultisampleResolve,
                clear_value: [0, 0, 0, 0x3F80_0000],
            }],
            depth_stencil_attachment: None,
            render_width: 128,
            render_height: 128,
            sample_count: 4,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        true,
    )
    .unwrap();
    plan.bind_render_pipeline(pso_edr).unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.end_render_pass().unwrap();
    plan.present_drawable(edr_lin);

    let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).unwrap();
    println!(
        "PASS: metal-plan serialized Layer 4+5 MSAA4x+Resolve+16VP+Present CommandBatch ({} bytes) -> {}",
        frozen.batch_bytes.len(),
        out_path
    );
}
