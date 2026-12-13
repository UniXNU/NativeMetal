//! Generates a real binary `CommandBatch` using `metal-plan` for end-to-end
//! Rust -> C++ (`pm4-a740`) -> `cffdump` cross-language verification.

use std::env;
use std::fs;

use metal_plan::{
    CacheOwnershipTracker, CommandPlan, MemoryLimits, ResourceRegistry, ACCESS_READ, ACCESS_WRITE,
};
use native_metal_schema::{
    batch_flags, stage_mask, BackendKind, CoherencyMode, FenceOpKind, ImageLayout,
    NmFenceDependency, NmFenceToken, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    PixelFormat, ResourceKind, ADRENO740_VA_START,
};

fn make_desc(
    id: u64,
    kind: ResourceKind,
    va: u64,
    size: u64,
    as_gen: u64,
    fmt: PixelFormat,
    w: u32,
    h: u32,
    stride: u32,
) -> NmResourceDescriptor {
    NmResourceDescriptor {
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
        visibility: ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false),
        layout: ImageLayout::Linear as u16,
        pixel_format: fmt as u16,
        width: w,
        height: h,
        stride_bytes: stride,
    }
}

fn main() {
    let out_path = env::args()
        .nth(1)
        .expect("usage: emit_sample_batch <out_batch.bin>");

    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();

    let shader = reg
        .register_resource(
            make_desc(1, ResourceKind::ShaderBinary, ADRENO740_VA_START + 0x10_0000, 4096, as_gen, PixelFormat::None, 4096, 1, 4096),
            None,
            None,
        )
        .unwrap();
    let bindless = reg
        .register_resource(
            make_desc(2, ResourceKind::DescriptorPool, ADRENO740_VA_START + 0x20_0000, 65536, as_gen, PixelFormat::None, 65536, 1, 65536),
            None,
            None,
        )
        .unwrap();
    let heap = reg
        .register_resource(
            make_desc(3, ResourceKind::Heap, ADRENO740_VA_START + 0x30_0000, 65536, as_gen, PixelFormat::None, 65536, 1, 65536),
            None,
            None,
        )
        .unwrap();
    let buf_a = reg
        .create_heap_subresource(
            heap,
            NmResourceToken { id: 4, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
            0,
            4096,
            4096,
            ImageLayout::Linear,
            PixelFormat::None as u16,
            4096,
            1,
            4096,
        )
        .unwrap();
    let buf_b_alias = reg
        .create_heap_subresource(
            heap,
            NmResourceToken { id: 5, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
            0,
            4096,
            4096,
            ImageLayout::Linear,
            PixelFormat::None as u16,
            4096,
            1,
            4096,
        )
        .unwrap();
    let dst_buf = reg
        .register_resource(
            make_desc(6, ResourceKind::Buffer, ADRENO740_VA_START + 0x40_0000, 4096, as_gen, PixelFormat::None, 4096, 1, 4096),
            None,
            None,
        )
        .unwrap();
    let tex_src = reg
        .register_resource(
            make_desc(7, ResourceKind::Texture2D, ADRENO740_VA_START + 0x50_0000, 262144, as_gen, PixelFormat::Bgra8Unorm, 256, 256, 1024),
            None,
            None,
        )
        .unwrap();
    let tex_dst = reg
        .register_resource(
            make_desc(8, ResourceKind::Texture2D, ADRENO740_VA_START + 0x60_0000, 262144, as_gen, PixelFormat::Bgra8Unorm, 256, 256, 1024),
            None,
            None,
        )
        .unwrap();
    let ts_buf = reg
        .register_resource(
            make_desc(9, ResourceKind::Buffer, ADRENO740_VA_START + 0x70_0000, 4096, as_gen, PixelFormat::None, 4096, 1, 4096),
            None,
            None,
        )
        .unwrap();

    let mut plan = CommandPlan::new(42, BackendKind::LinuxMsm, 0x1, batch_flags::RELEASE_NO_SAMPLING);
    // NM0: plan for the chip in NM_PLAN_CHIP_ID (hex), e.g. 0x44050a31 (A840); default A740.
    if let Some(c) = std::env::var("NM_PLAN_CHIP_ID").ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    {
        plan.set_chip_id(c);
    }
    plan.bind_compute_pipeline(shader, 0x80, 4, 8, 2, 1);
    plan.dispatch_compute(
        [8, 8, 1],
        [16, 16, 1],
        Some(bindless),
        vec![(buf_a, ACCESS_READ | ACCESS_WRITE)],
        vec![0, 0, 0x80, 0x3f, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
    );
    // Aliased heap fill on buf_b_alias triggers automatic WAW barrier in metal-plan!
    plan.blit_fill_buffer(buf_b_alias, 0, 64, 0x1357_9BDF);
    plan.blit_copy_buffer(buf_b_alias, 0, dst_buf, 0, 32);
    plan.blit_clear_texture(tex_src, [0x00FF_00FF, 0, 0, 0]);
    plan.blit_copy_texture(tex_src, tex_dst, 256, 256);
    plan.write_timestamp(ts_buf, 0);
    plan.add_fence_dependency(NmFenceDependency {
        token: NmFenceToken::new(BackendKind::LinuxMsm as u32, 1, as_gen, 99),
        op_kind: FenceOpKind::Signal as u32,
        stage_mask: stage_mask::ALL_COMMANDS,
    });

    let frozen = plan.freeze_to_batch(&reg, &mut cache, as_gen).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).expect("write batch.bin");
    println!(
        "PASS: metal-plan serialized CommandBatch ({} bytes, {} cmds incl. auto-barriers) -> {}",
        frozen.batch_bytes.len(),
        frozen.command_count,
        out_path
    );
}
