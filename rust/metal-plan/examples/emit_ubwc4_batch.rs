//! Emits a complete Phase 3 Layer 3 UBWC 4.0 `CommandBatch` binary exercising:
//!   1. A2D `LINEAR -> UBWC_4` hardware compress transition
//!   2. Combined **GMEM + UBWC 4.0** multi-tile render pass (`1024x768` BGRA8 + Depth32F UBWC)
//!   3. A2D `UBWC_4 -> LINEAR` hardware decompress transition (for scanout/readback)
//! for Rust (`metal-plan`) -> C++ (`pm4-a740` ASan/UBSan) -> Mesa `cffdump` E2E verification.

use std::env;
use std::fs;

use metal_plan::{
    compute_ubwc4_layout, CacheOwnershipTracker, CommandPlan, DepthStencilState, MemoryLimits,
    RenderPassAttachment, RenderPassDescriptor, RenderPipelineState, ResourceRegistry, ScissorRect,
    VertexAttributeSpec, VertexBufferBindingSpec, ViewportRect,
};
use native_metal_schema::{
    batch_flags, visibility_flags, BackendKind, BlendFactor, BlendOp, CoherencyMode, CompareFunc,
    CullMode, ImageLayout, LoadAction, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, ResourceKind, StoreAction,
    VertexFormat, ADRENO740_VA_START,
};

fn main() {
    let out_path = env::args()
        .nth(1)
        .expect("usage: emit_ubwc4_batch <out.batch>");
    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    let ubwc_c = compute_ubwc4_layout(1024, 768, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
    let ubwc_d =
        compute_ubwc4_layout(1024, 768, PixelFormat::Depth32Float as u16, 1, 1, 1).unwrap();

    let mk_res = |id: u64,
                  va: u64,
                  sz: u64,
                  kind: ResourceKind,
                  fmt: PixelFormat,
                  w: u32,
                  h: u32,
                  stride: u32,
                  layout: ImageLayout,
                  caps: u32| NmResourceDescriptor {
        token: NmResourceToken {
            id,
            generation: 1,
            kind: kind as u16,
            flags: 0,
        },
        gpu_addr: NmGpuAddress {
            va,
            address_space_generation: as_gen,
            size_bytes: sz,
            align_bytes: 4096,
            flags: 0,
        },
        visibility: NmVisibilityContract {
            coherency_mode: CoherencyMode::OwnedCoherent as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 3,
            capability_flags: caps,
        },
        layout: layout as u16,
        pixel_format: fmt as u16,
        width: w,
        height: h,
        stride_bytes: stride,
    };

    let lin_tex = reg
        .register_resource(
            mk_res(
                1,
                ADRENO740_VA_START + 0x0500_0000,
                4096 * 768,
                ResourceKind::Texture2D,
                PixelFormat::Bgra8Unorm,
                1024,
                768,
                4096,
                ImageLayout::Linear,
                visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::SCANOUT_COMPATIBLE,
            ),
            None,
            None,
        )
        .unwrap();
    let ubwc_color = reg
        .register_resource(
            mk_res(
                2,
                ADRENO740_VA_START + 0x0540_0000,
                ubwc_c.total_bo_bytes,
                ResourceKind::Texture2D,
                PixelFormat::Bgra8Unorm,
                1024,
                768,
                ubwc_c.pixel_pitch,
                ImageLayout::Ubwc4,
                visibility_flags::GMEM_APPROVED_BY_BACKEND
                    | visibility_flags::UBWC_APPROVED_BY_BACKEND,
            ),
            None,
            None,
        )
        .unwrap();
    let ubwc_depth = reg
        .register_resource(
            mk_res(
                3,
                ADRENO740_VA_START + 0x0580_0000,
                ubwc_d.total_bo_bytes,
                ResourceKind::Texture2D,
                PixelFormat::Depth32Float,
                1024,
                768,
                ubwc_d.pixel_pitch,
                ImageLayout::Ubwc4,
                visibility_flags::GMEM_APPROVED_BY_BACKEND
                    | visibility_flags::UBWC_APPROVED_BY_BACKEND,
            ),
            None,
            None,
        )
        .unwrap();
    let vs = reg
        .register_resource(
            mk_res(
                4,
                ADRENO740_VA_START + 0x05C0_0000,
                4096,
                ResourceKind::ShaderBinary,
                PixelFormat::None,
                4096,
                1,
                4096,
                ImageLayout::Linear,
                0,
            ),
            None,
            None,
        )
        .unwrap();
    let fs = reg
        .register_resource(
            mk_res(
                5,
                ADRENO740_VA_START + 0x05C0_4000,
                4096,
                ResourceKind::ShaderBinary,
                PixelFormat::None,
                4096,
                1,
                4096,
                ImageLayout::Linear,
                0,
            ),
            None,
            None,
        )
        .unwrap();
    let vb = reg
        .register_resource(
            mk_res(
                6,
                ADRENO740_VA_START + 0x05C1_0000,
                4096,
                ResourceKind::Buffer,
                PixelFormat::None,
                4096,
                1,
                4096,
                ImageLayout::Linear,
                0,
            ),
            None,
            None,
        )
        .unwrap();

    let mut plan = CommandPlan::new(
        303,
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

    // 1. Hardware A2D compress transition: LINEAR -> UBWC_4
    plan.blit_copy_texture(lin_tex, ubwc_color, 1024, 768);

    // 2. Combined GMEM + UBWC 4.0 multi-tile render pass (LOAD color UBWC + CLEAR depth UBWC -> STORE both!)
    let pso = RenderPipelineState {
        vs_shader: vs,
        vs_offset: 0,
        vs_constlen_vec4s: 4,
        vs_instrlen: 6,
        vs_full_regs: 4,
        vs_half_regs: 2,
        vs_branchstack: 1,
        vs_flags: 0,
        fs_shader: fs,
        fs_offset: 0,
        fs_constlen_vec4s: 2,
        fs_instrlen: 6,
        fs_full_regs: 4,
        fs_half_regs: 2,
        fs_branchstack: 1,
        fs_flags: 0,
        vpc_stride: 8,
        pos_loc: 0,
        psize_loc: 255,
        num_nonpos_var: 4,
        vs_out_count: 2,
        vfd_vertex_regid: 0,
        vfd_instance_regid: 0xFC,
        ps_ij_persp_pixel_regid: 0,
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

    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: ubwc_color,
                resolve_texture: None,
                load_action: LoadAction::Load,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
            }],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: ubwc_depth,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0x3F80_0000, 0, 0, 0],
            }),
            render_width: 1024,
            render_height: 768,
            sample_count: 1,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        },
        true,
    )
    .unwrap();
    plan.bind_render_pipeline(pso).unwrap();
    plan.set_viewport_and_scissor(
        ViewportRect {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 1024.0,
            height: 768.0,
            znear: 0.0,
            zfar: 1.0,
        },
        ScissorRect {
            x: 0,
            y: 0,
            width: 1024,
            height: 768,
        },
        0,
    )
    .unwrap();
    plan.set_vertex_buffers(
        vec![VertexBufferBindingSpec {
            buffer: vb,
            offset: 0,
            stride: 16,
            per_instance: false,
        }],
        vec![VertexAttributeSpec {
            buffer_index: 0,
            offset: 0,
            format: VertexFormat::Float4,
            dst_regid: 0,
        }],
    )
    .unwrap();
    plan.set_depth_stencil_state(DepthStencilState {
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_func: CompareFunc::Less,
        ..DepthStencilState::default()
    })
    .unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
        .unwrap();
    plan.end_render_pass().unwrap();

    // 3. Hardware A2D decompress transition: UBWC_4 -> LINEAR (for scanout/readback)
    plan.blit_copy_texture(ubwc_color, lin_tex, 1024, 768);

    let frozen = plan.freeze_to_batch(&reg, &mut cache, as_gen).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).unwrap();
    println!(
        "PASS: metal-plan serialized Layer 3 UBWC 4.0 + GMEM CommandBatch ({} bytes) -> {}",
        frozen.batch_bytes.len(),
        out_path
    );
}
