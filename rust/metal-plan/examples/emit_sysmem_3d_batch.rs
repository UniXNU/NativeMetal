//! Emits a complete ABI v1.1 Phase 3 Layer 1 Sysmem 3D `CommandBatch` binary
//! for Rust (`metal-plan`) -> C++ (`pm4-a740` ASan/UBSan) -> Mesa `cffdump` E2E verification.

use std::env;
use std::fs;

use metal_plan::{
    CacheOwnershipTracker, CommandPlan, DepthStencilState, MemoryLimits, RenderPassAttachment,
    RenderPassDescriptor, RenderPipelineState, ResourceRegistry, ScissorRect, VertexAttributeSpec,
    VertexBufferBindingSpec, ViewportRect,
};
use native_metal_schema::{
    BackendKind, BlendFactor, BlendOp, CoherencyMode, CompareFunc, CullMode, ImageLayout,
    IndexType, LoadAction, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract, PixelFormat, PrimitiveType, RenderMode, ResourceKind, StoreAction,
    VertexFormat, ADRENO740_VA_START,
};

fn main() {
    let out_path = env::args()
        .nth(1)
        .expect("usage: emit_sysmem_3d_batch <out.batch>");
    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    let mk_buf = |id: u64, va: u64, sz: u64, kind: ResourceKind| NmResourceDescriptor {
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
            capability_flags: 0,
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
                width: 512,
                height: 512,
                stride_bytes: 2048,
                ..mk_buf(1, ADRENO740_VA_START + 0x0200_0000, 512 * 512 * 4, ResourceKind::Texture2D)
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
                width: 512,
                height: 512,
                stride_bytes: 2048,
                ..mk_buf(2, ADRENO740_VA_START + 0x0220_0000, 512 * 512 * 4, ResourceKind::Texture2D)
            },
            None,
            None,
        )
        .unwrap();
    let vs = reg
        .register_resource(mk_buf(3, ADRENO740_VA_START + 0x0240_0000, 4096, ResourceKind::ShaderBinary), None, None)
        .unwrap();
    let fs = reg
        .register_resource(mk_buf(4, ADRENO740_VA_START + 0x0240_4000, 4096, ResourceKind::ShaderBinary), None, None)
        .unwrap();
    let vb = reg
        .register_resource(mk_buf(5, ADRENO740_VA_START + 0x0250_0000, 4096, ResourceKind::Buffer), None, None)
        .unwrap();
    let ib = reg
        .register_resource(mk_buf(6, ADRENO740_VA_START + 0x0250_4000, 4096, ResourceKind::Buffer), None, None)
        .unwrap();
    let bl = reg
        .register_resource(mk_buf(7, ADRENO740_VA_START + 0x0260_0000, 65536, ResourceKind::DescriptorPool), None, None)
        .unwrap();

    let mut plan = CommandPlan::new(301, BackendKind::XnuAdreno, 0, 1);
    // NM0: plan for the chip in NM_PLAN_CHIP_ID (hex), e.g. 0x44050a31 (A840); default A740.
    if let Some(c) = std::env::var("NM_PLAN_CHIP_ID").ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    {
        plan.set_chip_id(c);
    }
    let _pid = plan.begin_render_pass_with_desc(RenderPassDescriptor {
        color_attachments: vec![RenderPassAttachment {
            texture: color,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: [0x3E80_0000, 0x3F00_0000, 0x3F40_0000, 0x3F80_0000],
        }],
        depth_stencil_attachment: Some(RenderPassAttachment {
            texture: depth,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: [0x3F80_0000, 0, 0, 0],
        }),
        render_width: 512,
        render_height: 512,
        sample_count: 1,
        render_mode: RenderMode::Sysmem,
        stencil_clear_value: 0,
        stencil_flags: 0,
    }, true).unwrap();
    plan.bind_render_pipeline(RenderPipelineState {
        vs_shader: vs,
        vs_offset: 0,
        vs_constlen_vec4s: 4,
        vs_instrlen: 8,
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
        cull_mode: CullMode::Back,
        front_facing_cw: false,
        sample_count: 1,
        color_write_mask: 0xF,
        blend_enable: true,
        src_rgb_factor: BlendFactor::SrcAlpha,
        dst_rgb_factor: BlendFactor::OneMinusSrcAlpha,
        rgb_blend_op: BlendOp::Add,
        src_alpha_factor: BlendFactor::One,
        dst_alpha_factor: BlendFactor::OneMinusSrcAlpha,
        alpha_blend_op: BlendOp::Add,
        mrt0_format: PixelFormat::Bgra8Unorm as u16,
        ps_output_regid: 0,
        ps_sysval_regs: 0,
    }).unwrap();
    plan.set_viewport_and_scissor(
        ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 512.0, height: 512.0, znear: 0.0, zfar: 1.0 },
        ScissorRect { x: 0, y: 0, width: 512, height: 512 },
        0,
    ).unwrap();
    plan.set_vertex_buffers(
        vec![VertexBufferBindingSpec { buffer: vb, offset: 0, stride: 28, per_instance: false }],
        vec![
            VertexAttributeSpec { buffer_index: 0, offset: 0, format: VertexFormat::Float3, dst_regid: 0 },
            VertexAttributeSpec { buffer_index: 0, offset: 12, format: VertexFormat::Float4, dst_regid: 4 },
        ],
    ).unwrap();
    plan.set_depth_stencil_state(DepthStencilState {
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_func: CompareFunc::Less,
        ..DepthStencilState::default()
    }).unwrap();
    plan.set_blend_color([0.25, 0.5, 0.75, 1.0]).unwrap();
    plan.set_graphics_constants(0, 0, vec![0u8; 64]).unwrap();
    plan.set_graphics_constants(4, 0, vec![0u8; 16]).unwrap();
    plan.set_graphics_bindless(0, bl).unwrap();
    plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
    plan.draw_indexed_primitives(PrimitiveType::TriangleList, ib, 0, IndexType::UInt16, 6, 1, 0, 0).unwrap();
    plan.end_render_pass().unwrap();

    let frozen = plan.freeze_to_batch(&reg, &mut cache, as_gen).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).unwrap();
    println!(
        "PASS: metal-plan serialized Sysmem 3D CommandBatch ({} bytes) -> {}",
        frozen.batch_bytes.len(),
        out_path
    );
}
