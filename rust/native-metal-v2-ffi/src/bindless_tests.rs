// SPDX-License-Identifier: BSD-2-Clause-Patent
use super::*;
use native_metal_schema::{batch_flags, command_flags, stage_mask, CommandOpcode};

#[test]
fn bindless_compute_image_barriers() {
    let mut dev = core::ptr::null_mut();
    assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
    let alloc = |kind: ResourceKind, bytes, fmt, layout: ImageLayout, pitch| {
        let mut r = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc_with_layout(
            dev, kind as u16, bytes, 4096, fmt, layout as u16, 128, 128, pitch, 0, &mut r,
        ), NM_V2_OK);
        r
    };
    let buffer = |kind| alloc(kind, 65536, 0, ImageLayout::Linear, 512);
    let shader = buffer(ResourceKind::ShaderBinary);
    let pool = buffer(ResourceKind::DescriptorPool);
    let args = buffer(ResourceKind::Buffer);
    let backing = buffer(ResourceKind::Buffer);
    let fmt = PixelFormat::Bgra8Unorm as u16;
    let linear = alloc(ResourceKind::Texture2D, 65536, fmt, ImageLayout::Linear, 512);
    let mut alias = NmV2ResourceInfo::default();
    assert_eq!(nm_v2_resource_create_view(
        dev, backing.token_id, backing.token_generation, backing.token_kind, backing.token_flags,
        ResourceKind::TextureView as u16, 0, 65536, fmt, 128, 128, 512, &mut alias,
    ), NM_V2_OK);
    let u = metal_plan::compute_ubwc4_layout(128, 128, fmt, 1, 1, 1).unwrap();
    let ubwc = alloc(ResourceKind::Texture2D, u.total_bo_bytes, fmt, ImageLayout::Ubwc4, u.pixel_pitch);

    // A heap buffer carries alias barrier hints even when its descriptor is an SSBO.
    let heap = buffer(ResourceKind::Heap);
    let mut ssbo = NmV2ResourceInfo::default();
    assert_eq!(nm_v2_resource_alloc_in_heap(
        dev, heap.token_id, heap.token_generation, heap.token_kind, heap.token_flags,
        ResourceKind::Buffer as u16, 0, 4096, 4096, 0, ImageLayout::Linear as u16,
        4096, 1, 4096, &mut ssbo,
    ), NM_V2_OK);

    // Match the ObjC encoder: the table owns the only reference, bound_count = 0.
    let dispatch = |batch, tex: NmV2ResourceInfo, write: u8, indirect: bool| {
        let mut b: NmV2ComputeBundle = unsafe { core::mem::zeroed() };
        b.flags = NM_V2_COMPUTE_BUNDLE_BINDLESS | if indirect {
            NM_V2_COMPUTE_BUNDLE_DISPATCH_INDIRECT
        } else {
            NM_V2_COMPUTE_BUNDLE_DISPATCH
        };
        b.bl_pool_id = pool.token_id;
        b.bl_pool_gen = pool.token_generation;
        b.bl_pool_kind = pool.token_kind;
        b.bl_pool_flags = pool.token_flags;
        b.bl_offset = if write != 0 { 64 } else { 128 };
        b.bl_slice_bytes = 64;
        b.bl_ref_count = 1;
        b.bl_ref_ids = &tex.token_id;
        b.bl_ref_gens = &tex.token_generation;
        b.bl_ref_kinds = &tex.token_kind;
        b.bl_ref_flags = &tex.token_flags;
        b.bl_ref_writes = &write;
        b.ind_id = args.token_id;
        b.ind_gen = args.token_generation;
        b.ind_kind = args.token_kind;
        b.ind_flags = args.token_flags;
        b.ind_num_wg_constid = 0xfc;
        (b.gx, b.gy, b.gz) = (1, 1, 1);
        (b.lx, b.ly, b.lz) = (8, 8, 1);
        assert_eq!(unsafe { nm_v2_batch_commit_compute_bundle(batch, &b) }, NM_V2_OK);
    };

    let image = command_flags::CS_WRITES_IMAGE;
    let compressed = command_flags::CS_WRITES_UBWC;
    let pm4 = std::env::var_os("NM_PM4_BINDLESS_TEST");
    let mut replays = 0;
    let mut check = |tex, expected, indirect, skip: bool, fence: bool| {
        let mut batch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        let plan = unsafe { &(*batch).plan };
        let flags = XNU_BATCH_FLAGS | if skip { batch_flags::SKIP_RELOC_TABLES } else { 0 };
        plan.lock().unwrap().reset_for_reuse(1, BackendKind::XnuAdreno, 0, flags);
        assert_eq!(nm_v2_batch_bind_compute_pipeline(
            batch, shader.token_id, shader.token_generation, shader.token_kind,
            shader.token_flags, 0, 8, 4, 0, 0,
        ), NM_V2_OK);
        dispatch(batch, tex, 1, indirect);
        if fence {
            for signal in [1, 0] {
                assert_eq!(nm_v2_batch_fence_sync_scoped(
                    batch, signal, stage_mask::COMPUTE, stage_mask::COMPUTE, 1 | 2 | 128,
                ), NM_V2_OK);
            }
        }
        dispatch(batch, tex, 0, false);
        let g = unsafe { &*dev }.inner.lock().unwrap();
        let prepared = plan.lock().unwrap().prepare_inprocess_in_place(
            &g.registry, &mut CacheOwnershipTracker::default(), g.backend.address_space_generation(),
        ).unwrap();
        drop(g);
        nm_v2_batch_destroy(batch);
        let cmds = prepared.commands();
        let bind = cmds.iter().position(|c| c.opcode == CommandOpcode::SetComputeBindless as u16).unwrap();
        let producer = &cmds[bind + 1]; // No duplicate self-WAW barrier.
        let op = if indirect { CommandOpcode::DispatchComputeIndirect } else { CommandOpcode::DispatchCompute };
        assert_eq!(producer.opcode, op as u16);

        assert_eq!(producer.flags & (image | compressed), expected);
        let consumer = cmds.last().unwrap();
        assert_eq!(consumer.opcode, CommandOpcode::DispatchCompute as u16);
        assert_eq!(consumer.flags & (image | compressed), 0);
        let sync = &cmds[bind + 2..cmds.len() - 2];
        assert_eq!(sync.iter().filter(|c| c.opcode == CommandOpcode::Barrier as u16).count(), 1);
        if fence {
            assert_eq!(sync[0].opcode, CommandOpcode::SignalFence as u16);
            assert_eq!(sync[1].opcode, CommandOpcode::WaitFence as u16);
        }
        assert_eq!(prepared.relocs().is_empty(), skip);
        let writes: Vec<_> = prepared.relocs().iter().filter(|r| r.access_flags & ACCESS_WRITE != 0)
            .map(|r| r.command_index as usize).collect();
        assert_eq!(writes, if skip { vec![] } else { vec![bind] });

        // The strict C++ test run consumes the actual serialized FFI batch.
        if let Some(binary) = &pm4 && expected != 0 {
            use std::io::Write;
            use std::process::{Command, Stdio};
            let bytes = prepared.serialize_inprocess().unwrap().batch_bytes;
            let mut child = Command::new(binary).arg("--bindless-batch")
                .stdin(Stdio::piped()).spawn().unwrap();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            assert!(child.wait().unwrap().success(), "indirect={indirect} skip={skip} fence={fence}");
            replays += 1;
        }
    };
    for indirect in [false, true] {
        for skip in [false, true] {
            for (tex, expected) in [(linear, image), (alias, image), (ubwc, image | compressed)] {
                check(tex, expected, indirect, skip, false);
                check(tex, expected, indirect, skip, true);
            }
            check(backing, 0, indirect, skip, false);
            check(ssbo, 0, indirect, skip, false);
        }
    }
    if pm4.is_some() {
        assert_eq!(replays, 24);
        println!("PASS {replays} strict PM4 bindless batches and {replays} flag-cleared controls");
    }
    unsafe { nm_v2_device_destroy(dev) };
}
