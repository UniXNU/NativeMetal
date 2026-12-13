//! NMPREP P2: a batch that makes the emitter use every CP packet a gen8 SQE must execute beyond
//! register writes: CP_MEMCPY (buffer copy >= 64 B, non-overlapping), CP_MEM_TO_MEM (short copy),
//! CP_BLIT (A2D buffer fill + texture clear / copy), CP_REG_TO_MEM of CP_ALWAYS_ON_COUNTER
//! (timestamp) and the CP_EVENT_WRITE7 cache events around them. Input for the CP-protect checker
//! (P3) and the M4 tablet kit; plan for another chip with NM_PLAN_CHIP_ID (hex), e.g. 0x44050a31.

use std::env;
use std::fs;

use metal_plan::{CacheOwnershipTracker, CommandPlan, MemoryLimits, ResourceRegistry};
use native_metal_schema::{
    batch_flags, BackendKind, CoherencyMode, ImageLayout, NmGpuAddress, NmResourceDescriptor,
    NmResourceToken, PixelFormat, ResourceKind, ADRENO740_VA_START,
};

fn make_desc(id: u64, kind: ResourceKind, va: u64, size: u64, as_gen: u64, fmt: PixelFormat, w: u32, h: u32, stride: u32) -> NmResourceDescriptor {
    NmResourceDescriptor {
        token: NmResourceToken { id, generation: 1, kind: kind as u16, flags: 0 },
        gpu_addr: NmGpuAddress { va, address_space_generation: as_gen, size_bytes: size, align_bytes: 4096, flags: 0 },
        visibility: ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false),
        layout: ImageLayout::Linear as u16,
        pixel_format: fmt as u16,
        width: w,
        height: h,
        stride_bytes: stride,
    }
}

fn main() {
    let out_path = env::args().nth(1).expect("usage: emit_cp_packets_batch <out_batch.bin>");
    let as_gen = 7u64;
    let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
    let mut cache = CacheOwnershipTracker::default();
    let mut buf = |id: u64, off: u64, size: u64| {
        reg.register_resource(
            make_desc(id, ResourceKind::Buffer, ADRENO740_VA_START + off, size, as_gen, PixelFormat::None, size as u32, 1, size as u32),
            None,
            None,
        )
        .unwrap()
    };
    let src = buf(1, 0x10_0000, 65536);
    let dst = buf(2, 0x20_0000, 65536);
    let small = buf(3, 0x30_0000, 4096);
    let ts = buf(4, 0x40_0000, 4096);
    let tex_a = reg
        .register_resource(
            make_desc(5, ResourceKind::Texture2D, ADRENO740_VA_START + 0x50_0000, 262144, as_gen, PixelFormat::Bgra8Unorm, 256, 256, 1024),
            None,
            None,
        )
        .unwrap();
    let tex_b = reg
        .register_resource(
            make_desc(6, ResourceKind::Texture2D, ADRENO740_VA_START + 0x60_0000, 262144, as_gen, PixelFormat::Bgra8Unorm, 256, 256, 1024),
            None,
            None,
        )
        .unwrap();

    let mut plan = CommandPlan::new(43, BackendKind::XnuAdreno, 0x1, batch_flags::RELEASE_NO_SAMPLING);
    if let Some(c) = env::var("NM_PLAN_CHIP_ID").ok().and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok()) {
        plan.set_chip_id(c);
    }
    plan.write_timestamp(ts, 0);
    plan.blit_fill_buffer(src, 0, 65536, 0xA5A5_5A5A); // A2D fill (CP_BLIT)
    plan.blit_copy_buffer(src, 0, dst, 0, 65536); // CP_MEMCPY (16384 dwords)
    plan.blit_copy_buffer(src, 256, small, 0, 32); // CP_MEM_TO_MEM (8 dwords)
    plan.blit_clear_texture(tex_a, [0x00FF_00FF, 0, 0, 0]); // CP_BLIT clear
    plan.blit_copy_texture(tex_a, tex_b, 256, 256); // CP_BLIT copy
    plan.write_timestamp(ts, 8); // CP_REG_TO_MEM(CP_ALWAYS_ON_COUNTER)

    let frozen = plan.freeze_to_batch(&reg, &mut cache, as_gen).unwrap();
    fs::write(&out_path, &frozen.batch_bytes).expect("write batch.bin");
    println!("PASS: emit_cp_packets_batch ({} bytes, {} cmds) -> {}", frozen.batch_bytes.len(), frozen.command_count, out_path);
}
