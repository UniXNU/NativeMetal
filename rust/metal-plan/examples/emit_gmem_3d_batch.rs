//! Emits a complete Phase 3 Layer 2 GMEM Binning & Resolve `CommandBatch` binary
//! (`1024x768` multi-tile BGRA8 + transient Depth32F + second LOAD->STORE pass)
//! for Rust (`metal-plan`) -> C++ (`pm4-a740` ASan/UBSan) -> Mesa `cffdump` E2E verification.

use std::env;
use std::fs;

use metal_plan::{
    CacheOwnershipTracker, CommandPlan, DepthStencilState, MemoryLimits, RenderPassAttachment,
    RenderPassDescriptor, RenderPipelineState, ResourceRegistry, ScissorRect, VertexAttributeSpec,
    VertexBufferBindingSpec, ViewportRect,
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
        .expect("usage: emit_gmem_3d_batch <out.batch>");
    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    let mk_buf = |id: u64, va: u64, sz: u64, kind: ResourceKind, gmem_ok: bool| NmResourceDescriptor {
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
            capability_flags: if gmem_ok {
                visibility_flags::GMEM_APPROVED_BY_BACKEND
            } else {
                0
            },
        },
        layout: ImageLayout::Linear as u16,
        pixel_format: PixelFormat::None as u16,
        width: sz as u32,
        height: 1,
        stride_bytes: sz as u32,
    };

    let color = reg
        .register_resource(
            NmResourceDescriptor {
                pixel_format: PixelFormat::Bgra8Unorm as u16,
                width: 1024,
                height: 768,
                stride_bytes: 4096,
                ..mk_buf(1, ADRENO740_VA_START + 0x0300_0000, 4096 * 768, ResourceKind::Texture2D, true)
            },
            None,
            None,
        )
        .unwrap();
    let depth = reg
        .register_resource(
            NmResourceDescriptor {
                layout: ImageLayout::Tiled6_3 as u16,
                pixel_format: PixelFormat::Depth32Float as u16,
                width: 1024,
                height: 768,
                stride_bytes: 4096,
                ..mk_buf(2, ADRENO740_VA_START + 0x0340_0000, 4096 * 768, ResourceKind::Texture2D, true)
            },
            None,
            None,
        )
        .unwrap();
    let vs = reg
        .register_resource(mk_buf(3, ADRENO740_VA_START + 0x0380_0000, 4096, ResourceKind::ShaderBinary, false), None, None)
        .unwrap();
    let fs = reg
        .register_resource(mk_buf(4, ADRENO740_VA_START + 0x0380_4000, 4096, ResourceKind::ShaderBinary, false), None, None)
        .unwrap();
    let vb = reg
        .register_resource(mk_buf(5, ADRENO740_VA_START + 0x0390_0000, 4096, ResourceKind::Buffer, false), None, None)
        .unwrap();

    let mut plan = CommandPlan::new(
        302,
        BackendKind::XnuAdreno,
        0,
        batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
    );
    // NM0: plan for the chip in NM_PLAN_CHIP_ID (hex), e.g. 0x44050a31 (A840); default A740.
    if let Some(c) = std::env::var("NM_PLAN_CHIP_ID").ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    {
        plan.set_chip_id(c);
    }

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

    // Pass 1: 1024x768 BGRA8 (CLEAR -> STORE) + transient Depth32F (CLEAR -> DONT_CARE) -> 3 GMEM tiles!
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: color,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0x3E4C_CCCD, 0x3ECC_CCCD, 0x3F4C_CCCD, 0x3F80_0000],
            }],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: depth,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::DontCare,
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
    plan.bind_render_pipeline(pso.clone()).unwrap();
    plan.set_viewport_and_scissor(
        ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 1024.0, height: 768.0, znear: 0.0, zfar: 1.0 },
        ScissorRect { x: 0, y: 0, width: 1024, height: 768 },
        0,
    )
    .unwrap();
    plan.set_vertex_buffers(
        vec![VertexBufferBindingSpec { buffer: vb, offset: 0, stride: 16, per_instance: false }],
        vec![VertexAttributeSpec { buffer_index: 0, offset: 0, format: VertexFormat::Float4, dst_regid: 0 }],
    )
    .unwrap();
    plan.set_depth_stencil_state(DepthStencilState {
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_func: CompareFunc::Less,
        ..DepthStencilState::default()
    })
    .unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.end_render_pass().unwrap();

    // Pass 2: 1024x768 BGRA8 (LOAD -> STORE) -> 2 GMEM tiles (verifying BLIT_EVENT_LOAD)!
    plan.begin_render_pass_with_desc(
        RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: color,
                resolve_texture: None,
                load_action: LoadAction::Load,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
            }],
            depth_stencil_attachment: None,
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
        ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 1024.0, height: 768.0, znear: 0.0, zfar: 1.0 },
        ScissorRect { x: 0, y: 0, width: 1024, height: 768 },
        0,
    )
    .unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.end_render_pass().unwrap();

    let frozen = plan.freeze_to_batch(&reg, &mut cache, as_gen).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).unwrap();
    println!(
        "PASS: metal-plan serialized Layer 2 GMEM 3D CommandBatch ({} bytes) -> {}",
        frozen.batch_bytes.len(),
        out_path
    );
}
