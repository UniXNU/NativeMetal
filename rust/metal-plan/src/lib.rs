//! Pure platform-agnostic Metal execution planner for Adreno 740 (`chip_id = 0x43050a01`).
//!
//! Enforces Contract 1: depends ONLY on `native-metal-schema` — zero Linux, XNU, Mesa,
//! Vulkan, `m2v`, ObjC, or C++ dependencies.
//!
//! Implements all 9 core execution/lifecycle contracts:
//! 1. Buffer / Texture / View / Heap allocation, aliasing & lifecycle (`resource`)
//! 2. Bindless descriptor allocation, update & completion-gated recycling (`BindlessDescriptorPool`)
//! 3. `useResource` / `useHeap` residency & parent keep-alive (`ResourceLeaseSet`)
//! 4. Completion-driven retirement — never free/reuse before GPU completion (`BatchLifecycleManager`)
//! 5. Queue ordering, Event/Fence/Barrier & backend-governed Cache Ownership (`sync`)
//! 6. Linear / UBWC / GMEM layout policy & 10-dimension PipelineCacheKey (`layout`)
//! 7. External IOSurface / DMA-BUF import & explicit visibility contract (`resource`, `sync`)
//! 8. Bounded resource pools, in-flight caps & device-reset reclamation (`MemoryLimits`, `MemoryAccounting`)
//! 9. WindowServer cross-process lifecycle & `GopFramebuffer` 3048x2032@120Hz scanout (`layout`)

pub mod batch_builder;
pub mod layout;
pub mod resource;
pub mod sync;

pub use batch_builder::*;
pub use layout::*;
pub use resource::*;
pub use sync::*;

use native_metal_schema::{
    BackendKind, EmitStatus, NmFenceToken, NmGpuAddress, NmResourceDescriptor, NmResourceToken,
    NmVisibilityContract,
};

/// Contract 1: Platform-isolated backend primitive trait implemented separately by
/// `backend-linux-msm` and `backend-xnu-adreno`.
pub trait GpuBackendPrimitives {
    type Error;

    fn backend_kind(&self) -> BackendKind;
    fn address_space_generation(&self) -> u64;

    /// 1. Allocate, import, or map a resource and return its backend-approved descriptor.
    fn allocate_or_import(
        &mut self,
        request: &ResourceAllocRequest,
    ) -> Result<NmResourceDescriptor, Self::Error>;

    /// 2. Make CPU writes visible to the GPU per the resource's visibility contract.
    fn make_gpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error>;

    /// 3. Make GPU writes visible to the CPU per the resource's visibility contract.
    fn make_cpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error>;

    /// 4. Submit an encoded command batch / segmented IB bundle and return its typed FenceToken.
    fn submit(
        &mut self,
        batch_bytes: &[u8],
        wait_fences: &[NmFenceToken],
    ) -> Result<NmFenceToken, Self::Error>;

    /// 5. Synchronously wait on a typed FenceToken (sync point only; never sole reclamation mechanism).
    fn wait(&mut self, fence: NmFenceToken, timeout_ns: u64) -> Result<bool, Self::Error>;

    /// 6. Poll GPU completion and retire resources whose completion fence has been reached.
    fn retire(&mut self, completed_fence: NmFenceToken) -> Result<Vec<NmResourceToken>, Self::Error>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceAllocRequest {
    pub kind: u16,
    pub size_bytes: u64,
    pub align_bytes: u32,
    pub layout: u16,
    pub pixel_format: u16,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub visibility: NmVisibilityContract,
    pub external_handle: Option<u64>,
}

/// Validates that a GPU address belongs to the current address-space generation and non-zero VA range.
pub fn validate_gpu_address(
    addr: &NmGpuAddress,
    current_as_generation: u64,
) -> Result<(), EmitStatus> {
    if addr.va == 0 || addr.size_bytes == 0 {
        return Err(EmitStatus::InvalidArgument);
    }
    if addr.address_space_generation != current_as_generation {
        return Err(EmitStatus::AddressSpaceGenMismatch);
    }
    if addr.va.checked_add(addr.size_bytes).is_none() {
        return Err(EmitStatus::BoundsOverflow);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_metal_schema::{
        batch_flags, validate_command_batch, visibility_flags, CoherencyMode, ImageLayout,
        PixelFormat, ResourceKind, ADRENO740_CHIP_ID, ADRENO740_VA_START, GOP_SCANOUT_HEIGHT,
        GOP_SCANOUT_STRIDE_BYTES, GOP_SCANOUT_TOTAL_BYTES, GOP_SCANOUT_WIDTH,
    };

    fn make_buffer_desc(id: u64, va: u64, size: u64, as_gen: u64, coh: CoherencyMode) -> NmResourceDescriptor {
        NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Buffer as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: as_gen,
                size_bytes: size,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: ResourceRegistry::default_visibility_for(coh, coh == CoherencyMode::HostImportExplicitMaint),
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: size as u32,
            height: 1,
            stride_bytes: size as u32,
        }
    }

    #[test]
    fn rule1_4_8_deferred_destruction_and_1000x_zero_leak_loop() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut mgr = BatchLifecycleManager::new(16);
        let mut cache = CacheOwnershipTracker::default();

        for i in 1..=1000u64 {
            let va = ADRENO740_VA_START + i * 4096;
            let desc = make_buffer_desc(i, va, 4096, 1, CoherencyMode::OwnedCoherent);
            let tok = reg.register_resource(desc, None, None).unwrap();

            let mut plan = CommandPlan::new(i, BackendKind::LinuxMsm, 0, batch_flags::RELEASE_NO_SAMPLING);
            plan.blit_fill_buffer(tok, 0, 4096, 0x1122_3344);
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(validate_command_batch(&frozen.batch_bytes, 1).unwrap().batch_id, i);

            let fence = NmFenceToken::new(BackendKind::LinuxMsm as u32, 1, 1, i);
            mgr.track_submitted(&mut reg, &frozen, fence).unwrap();

            // Request destroy while still in-flight -> MUST defer (Rule 4)!
            assert_eq!(reg.request_destroy(tok).unwrap(), false);
            assert_eq!(reg.accounting().inflight_bytes, 4096);
            assert_eq!(reg.accounting().active_resource_count, 1);

            // GPU completes -> lease drops and resource physically retired!
            let freed = mgr.on_gpu_completion(&mut reg, fence);
            assert_eq!(freed, vec![tok]);
            assert_eq!(reg.accounting().inflight_bytes, 0);
            assert_eq!(reg.accounting().resident_bytes, 0);
            assert_eq!(reg.accounting().active_resource_count, 0);
        }
        assert_eq!(reg.accounting().retired_count, 1000);
        assert_eq!(mgr.inflight_count(), 0);
    }

    #[test]
    fn rule2_bindless_descriptor_not_reused_before_fence_completion() {
        let mut pool = BindlessDescriptorPool::new(1);
        let s0 = pool.allocate().unwrap();
        assert_eq!(s0, 0);
        assert_eq!(pool.allocate(), Err(ResourceError::DescriptorPoolExhausted));

        let f10 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 1, 1, 10);
        pool.release_after_fence(s0, f10).unwrap();

        // Fence 9 has NOT reached 10 -> slot must remain unavailable!
        let f9 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 1, 1, 9);
        assert_eq!(pool.retire(f9), 0);
        assert_eq!(pool.allocate(), Err(ResourceError::DescriptorPoolExhausted));

        // Fence 10 completes -> slot safely recycled!
        assert_eq!(pool.retire(f10), 1);
        assert_eq!(pool.allocate().unwrap(), 0);
    }

    #[test]
    fn rule1_3_5_heap_aliasing_inserts_barrier_and_retains_parent_heap() {
        let mut reg = ResourceRegistry::new(2, MemoryLimits::default());
        let mut mgr = BatchLifecycleManager::new(8);
        let mut cache = CacheOwnershipTracker::default();

        let heap_desc = NmResourceDescriptor {
            token: NmResourceToken {
                id: 100,
                generation: 1,
                kind: ResourceKind::Heap as u16,
                flags: 0,
            },
            ..make_buffer_desc(100, ADRENO740_VA_START, 65536, 2, CoherencyMode::OwnedCoherent)
        };
        let heap = reg.register_resource(heap_desc, None, None).unwrap();

        let a = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 101, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                0,
                8192,
                4096,
                ImageLayout::Linear,
                PixelFormat::None as u16,
                8192,
                1,
                8192,
            )
            .unwrap();
        // Overlapping range [4096..12288) aliases `a`!
        let b = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 102, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                4096,
                8192,
                4096,
                ImageLayout::Linear,
                PixelFormat::None as u16,
                8192,
                1,
                8192,
            )
            .unwrap();
        assert!(reg.resources_alias(a, b));

        let mut plan = CommandPlan::new(1, BackendKind::XnuAdreno, 0, 0);
        plan.blit_fill_buffer(a, 0, 4096, 0xAAAA);
        plan.blit_fill_buffer(b, 0, 4096, 0xBBBB);
        let frozen = plan.freeze_to_batch(&reg, &mut cache, 2).unwrap();
        // 2 blits + 1 automatically inserted alias WAW barrier = 3 commands!
        assert_eq!(frozen.command_count, 3);

        let f1 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 0, 2, 1);
        mgr.track_submitted(&mut reg, &frozen, f1).unwrap();
        // Attempting to destroy parent heap while child is leased must defer!
        assert_eq!(reg.request_destroy(heap).unwrap(), false);
        let freed = mgr.on_gpu_completion(&mut reg, f1);
        assert!(freed.contains(&heap));
    }

    #[test]
    fn rule5_7_cache_ownership_obeys_visibility_contract_without_guessing() {
        let owned = make_buffer_desc(1, ADRENO740_VA_START, 4096, 1, CoherencyMode::OwnedCoherent);
        let import = make_buffer_desc(
            2,
            ADRENO740_VA_START + 4096,
            4096,
            1,
            CoherencyMode::HostImportExplicitMaint,
        );
        let mut tracker = CacheOwnershipTracker::default();
        tracker.mark_cpu_written(owned.token);
        tracker.mark_cpu_written(import.token);

        // Owned coherent requires NO explicit CPU clean; HostImport DOES!
        assert_eq!(tracker.prepare_for_gpu(&owned, ACCESS_READ | ACCESS_WRITE), CacheAction::None);
        assert_eq!(
            tracker.prepare_for_gpu(&import, ACCESS_READ | ACCESS_WRITE),
            CacheAction::MakeGpuVisible(import.token)
        );
        // After GPU write: Owned coherent needs NO invalidate; HostImport DOES!
        assert_eq!(tracker.prepare_for_cpu_read(&owned), CacheAction::None);
        assert_eq!(
            tracker.prepare_for_cpu_read(&import),
            CacheAction::MakeCpuVisible(import.token)
        );
    }

    #[test]
    fn rule4_8_device_reset_bumps_generation_and_zeroes_inflight() {
        let mut reg = ResourceRegistry::new(5, MemoryLimits::default());
        let mut mgr = BatchLifecycleManager::new(4);
        let mut cache = CacheOwnershipTracker::default();

        let desc = make_buffer_desc(10, ADRENO740_VA_START, 8192, 5, CoherencyMode::OwnedCoherent);
        let tok = reg.register_resource(desc, None, None).unwrap();

        let mut plan = CommandPlan::new(9, BackendKind::LinuxMsm, 0, 0);
        plan.blit_fill_buffer(tok, 0, 8192, 0);
        let frozen = plan.freeze_to_batch(&reg, &mut cache, 5).unwrap();
        let fence = NmFenceToken::new(BackendKind::LinuxMsm as u32, 1, 5, 1);
        mgr.track_submitted(&mut reg, &frozen, fence).unwrap();
        assert_eq!(reg.request_destroy(tok).unwrap(), false);

        // GPU hang/reset -> bump generation to 6
        let freed = mgr.on_device_reset(&mut reg, 6);
        assert_eq!(freed, vec![tok]);
        assert_eq!(mgr.inflight_count(), 0);
        assert_eq!(mgr.discarded_on_reset_count(), 1);
        assert_eq!(reg.accounting().inflight_bytes, 0);
        assert_eq!(reg.address_space_generation(), 6);

        // Registering a stale generation=5 resource must now fail!
        let stale = make_buffer_desc(11, ADRENO740_VA_START, 4096, 5, CoherencyMode::OwnedCoherent);
        assert_eq!(
            reg.register_resource(stale, None, None),
            Err(ResourceError::StaleGeneration { expected: 6, got: 5 })
        );
    }

    #[test]
    fn rule6_9_gmem_ubwc_backend_gate_scanout_and_pipeline_key() {
        let mut tex = make_buffer_desc(20, ADRENO740_VA_START, u64::from(GOP_SCANOUT_TOTAL_BYTES), 1, CoherencyMode::OwnedCoherent);
        tex.pixel_format = PixelFormat::Bgra8Unorm as u16;
        tex.width = GOP_SCANOUT_WIDTH;
        tex.height = GOP_SCANOUT_HEIGHT;
        tex.stride_bytes = GOP_SCANOUT_STRIDE_BYTES;

        // Without backend approval -> MUST stay Sysmem and non-UBWC!
        assert!(matches!(
            decide_render_mode(&[&tex], 1, true),
            RenderModeDecision::Sysmem { .. }
        ));
        assert!(!ubwc_eligible(&tex, true));
        assert!(validate_gop_scanout_target(&tex).is_err());

        // With backend approval flags -> eligible!
        tex.visibility.capability_flags |=
            visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::UBWC_APPROVED_BY_BACKEND | visibility_flags::SCANOUT_COMPATIBLE;
        assert!(matches!(
            decide_render_mode(&[&tex], 1, true),
            RenderModeDecision::Gmem { .. }
        ));
        assert!(ubwc_eligible(&tex, true));
        assert!(validate_gop_scanout_target(&tex).is_ok());

        // PipelineCacheKey rejects missing linked functions (Contract 7)
        let mut key = PipelineCacheKeyInput {
            chip_id: ADRENO740_CHIP_ID,
            compiler_rev: "mesa-85fda3b36405".into(),
            shader_abi: 1,
            shader_content_hash: [1u8; 32],
            function_constants_hash: [2u8; 32],
            attachment_formats: vec![PixelFormat::Bgra8Unorm as u16],
            sample_count: 1,
            linked_function_hashes: vec![],
            missing_linked_functions: vec!["external_helper_fn".into()],
            resource_layout_hash: [3u8; 32],
            specialization_hash: [4u8; 32],
            driver_feature_bits: 0x1,
        };
        assert_eq!(
            key.compute_digest(),
            Err(PipelineKeyError::MissingLinkedFunction("external_helper_fn".into()))
        );
        key.missing_linked_functions.clear();
        let d1 = key.compute_digest().unwrap();
        key.driver_feature_bits = 0x2;
        let d2 = key.compute_digest().unwrap();
        assert_ne!(d1, d2);
    }
}
