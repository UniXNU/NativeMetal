// SPDX-License-Identifier: BSD-2-Clause-Patent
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
pub mod render_pass;
pub mod resource;
pub mod sync;

pub use batch_builder::*;
pub use layout::*;
pub use render_pass::*;
pub use resource::*;
pub use sync::*;

/// Fast non-cryptographic FxHash for trusted internal integer keys (`token.id`, `(u64, u32)`, etc.).
#[derive(Debug, Default, Clone)]
pub struct FxHasher {
    hash: u64,
}

impl core::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.hash;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub type FxBuildHasher = core::hash::BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
pub type FxHashSet<K> = std::collections::HashSet<K, FxBuildHasher>;

/// Monotonic, never-cleared 128 Ki-bit (16 KiB) 2-hash atomic Bloom filter for lock-free
/// negative-membership fast paths (zero false negatives; false positives fall through to the exact
/// mutex-protected check). Guards `fetch_or` with a relaxed load so repeated inserts of the same
/// token never execute atomic RMWs or dirty the shared cache line.
pub struct AtomicBloom128K {
    words: Box<[core::sync::atomic::AtomicU64; 2048]>,
}

impl Default for AtomicBloom128K {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for AtomicBloom128K {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("AtomicBloom128K(131072 bits)")
    }
}

impl AtomicBloom128K {
    pub fn new() -> Self {
        let mut v = Vec::with_capacity(2048);
        for _ in 0..2048 {
            v.push(core::sync::atomic::AtomicU64::new(0));
        }
        let words: Box<[core::sync::atomic::AtomicU64; 2048]> = v
            .into_boxed_slice()
            .try_into()
            .expect("AtomicBloom128K fixed 2048 words");
        Self { words }
    }

    #[inline(always)]
    fn bit_indices(key: u64) -> (usize, usize) {
        let h1 = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h2 = (key ^ (h1 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let b1 = ((h1 ^ (h1 >> 33)) >> 47) as usize;
        let b2 = ((h2 ^ (h2 >> 31)) >> 47) as usize;
        (b1, b2)
    }

    #[inline(always)]
    pub fn insert(&self, key: u64) {
        use core::sync::atomic::Ordering;
        let (b1, b2) = Self::bit_indices(key);
        let w1 = &self.words[b1 >> 6];
        let m1 = 1u64 << (b1 & 63);
        if (w1.load(Ordering::Relaxed) & m1) == 0 {
            w1.fetch_or(m1, Ordering::Release);
        }
        let w2 = &self.words[b2 >> 6];
        let m2 = 1u64 << (b2 & 63);
        if (w2.load(Ordering::Relaxed) & m2) == 0 {
            w2.fetch_or(m2, Ordering::Release);
        }
    }

    #[inline(always)]
    pub fn may_contain(&self, key: u64) -> bool {
        use core::sync::atomic::Ordering;
        let (b1, b2) = Self::bit_indices(key);
        let m1 = 1u64 << (b1 & 63);
        if (self.words[b1 >> 6].load(Ordering::Acquire) & m1) == 0 {
            return false;
        }
        let m2 = 1u64 << (b2 & 63);
        (self.words[b2 >> 6].load(Ordering::Acquire) & m2) != 0
    }
}

/// 512-bit (1 cache line) 2-hash Bloom helpers. Hash constants/shifts MUST stay in sync with
/// `nm_v2_bloom512_may_contain` in `NativeAdrenoMetalV2.mm`.
#[inline(always)]
pub fn bloom512_insert(bloom: &mut [u64; 8], key: u64) {
    let h1 = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let h2 = (key ^ (h1 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let b1 = ((h1 ^ (h1 >> 33)) >> 55) as usize;
    let b2 = ((h2 ^ (h2 >> 31)) >> 55) as usize;
    bloom[b1 >> 6] |= 1u64 << (b1 & 63);
    bloom[b2 >> 6] |= 1u64 << (b2 & 63);
}

#[inline(always)]
pub fn bloom512_may_contain(bloom: &[u64; 8], key: u64) -> bool {
    let h1 = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let h2 = (key ^ (h1 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let b1 = ((h1 ^ (h1 >> 33)) >> 55) as usize;
    let b2 = ((h2 ^ (h2 >> 31)) >> 55) as usize;
    (bloom[b1 >> 6] & (1u64 << (b1 & 63))) != 0 && (bloom[b2 >> 6] & (1u64 << (b2 & 63))) != 0
}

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
    fn a740_has_no_8bpp_single_plane_ubwc() {
        // Mesa 85fda3b: the A740 (a7xx_base + a7xx_gen2) leaves has_8bpp_ubwc = false, so Turnip and
        // freedreno never UBWC-compress 8-bpp single-plane formats on it. On hardware, UBWC
        // A8/R8 textures sampled back as all zeros while RG8 / 16-bit UBWC formats were correct.
        for fmt in [
            PixelFormat::A8Unorm,
            PixelFormat::R8Unorm,
            PixelFormat::R8Uint,
            PixelFormat::R8Sint,
        ] {
            assert!(compute_ubwc4_layout(256, 256, fmt as u16, 1, 1, 1).is_none(), "{fmt:?}");
            let mut tex = make_buffer_desc(30, ADRENO740_VA_START, 65536, 1, CoherencyMode::OwnedCoherent);
            tex.pixel_format = fmt as u16;
            tex.width = 256;
            tex.height = 256;
            tex.stride_bytes = 256;
            tex.visibility.capability_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
            assert!(!ubwc_eligible(&tex, true), "{fmt:?}");
        }
        // 16-bpp two-channel 8-bit RG8 keeps UBWC (verified correct on hardware).
        assert!(compute_ubwc4_layout(256, 256, PixelFormat::Rg8Unorm as u16, 1, 1, 1).is_some());
    }

    #[test]
    fn packed16_pixel_formats_are_2bpp_linear_or_tiled_without_ubwc() {
        for fmt in [
            PixelFormat::B5G6R5Unorm,
            PixelFormat::A1Bgr5Unorm,
            PixelFormat::Abgr4Unorm,
            PixelFormat::Bgr5A1Unorm,
        ] {
            let code = fmt as u16;
            assert_eq!(bytes_per_pixel(code), 2, "{fmt:?}");
            assert_eq!(bytes_per_pixel_gmem(code), 2, "{fmt:?}");
            let row = required_linear_bytes_per_row_msaa(code, 64, 1);
            assert!(row >= 128 && row % 64 == 0, "{fmt:?}: {row}");
            let tiled = compute_tiled63_layout(128, 128, code, 1, 1)
                .unwrap_or_else(|| panic!("no TILE6_3 layout for {fmt:?}"));
            assert!(tiled.total_bo_bytes >= 128 * 128 * 2, "{fmt:?}");
            assert!(compute_ubwc4_layout(128, 128, code, 1, 1, 1).is_none(), "{fmt:?}");
        }
    }

    #[test]
    fn rule6_9_gmem_ubwc_backend_gate_scanout_and_pipeline_key() {
        let mut tex = make_buffer_desc(
            20,
            ADRENO740_VA_START,
            12224u64 * u64::from(GOP_SCANOUT_HEIGHT),
            1,
            CoherencyMode::OwnedCoherent,
        );
        tex.pixel_format = PixelFormat::Bgra8Unorm as u16;
        tex.width = GOP_SCANOUT_WIDTH;
        tex.height = GOP_SCANOUT_HEIGHT;
        tex.stride_bytes = 12224; // 64B-aligned stride for 3048px BGRA8 (>= GOP_SCANOUT_STRIDE_BYTES=12192)

        // Without backend approval -> MUST stay Sysmem and non-UBWC!
        assert!(matches!(
            decide_render_mode(&[&tex], 1, true),
            RenderModeDecision::Sysmem { .. }
        ));
        assert!(!ubwc_eligible(&tex, true));
        assert!(validate_gop_scanout_target(&tex).is_err());

        // With backend approval flags -> eligible (64B-aligned 12224 stride)!
        tex.visibility.capability_flags |=
            visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::UBWC_APPROVED_BY_BACKEND | visibility_flags::SCANOUT_COMPATIBLE;
        assert!(matches!(
            decide_render_mode(&[&tex], 1, true),
            RenderModeDecision::Gmem { .. }
        ));
        assert!(ubwc_eligible(&tex, true));
        assert!(validate_gop_scanout_target(&tex).is_ok());

        // Tight non-64B-aligned GOP stride (12192 = 3048*4) stays valid for scanout check
        // but MUST be rejected for GMEM fast resolve!
        let mut tight_gop = tex;
        tight_gop.stride_bytes = GOP_SCANOUT_STRIDE_BYTES;
        tight_gop.gpu_addr.size_bytes = u64::from(GOP_SCANOUT_TOTAL_BYTES);
        assert!(validate_gop_scanout_target(&tight_gop).is_ok());
        assert!(matches!(
            decide_render_mode(&[&tight_gop], 1, true),
            RenderModeDecision::Sysmem { .. }
        ));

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

        // Slice length mixing: different attachment_formats lengths must never collide
        let mut key_a = key.clone();
        key_a.attachment_formats = vec![PixelFormat::Bgra8Unorm as u16];
        let mut key_b = key.clone();
        key_b.attachment_formats = vec![];
        assert_ne!(key_a.compute_digest().unwrap(), key_b.compute_digest().unwrap());
    }

    #[test]
    fn regression_164_multi_queue_out_of_order_retirement_and_duplicate_token() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut mgr = BatchLifecycleManager::new(16);
        let mut cache = CacheOwnershipTracker::default();

        let desc = make_buffer_desc(500, ADRENO740_VA_START, 4096, 1, CoherencyMode::OwnedCoherent);
        let tok = reg.register_resource(desc, None, None).unwrap();
        // Duplicate token.id must be rejected!
        assert_eq!(reg.register_resource(desc, None, None), Err(ResourceError::DuplicateToken(tok)));

        // Submit batch 1 on Queue 1 (domain_id=1), then batch 2 on Queue 2 (domain_id=2)
        let mut p1 = CommandPlan::new(1, BackendKind::XnuAdreno, 0, 0);
        p1.blit_fill_buffer(tok, 0, 4096, 1);
        let b1 = p1.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let f_q1 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 1, 1, 1);
        mgr.track_submitted(&mut reg, &b1, f_q1).unwrap();

        let mut p2 = CommandPlan::new(2, BackendKind::XnuAdreno, 0, 0);
        p2.blit_fill_buffer(tok, 0, 4096, 2);
        let b2 = p2.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let f_q2 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 2, 1, 5);
        mgr.track_submitted(&mut reg, &b2, f_q2).unwrap();

        // Request destroy while both queues hold leases
        assert_eq!(reg.request_destroy(tok).unwrap(), false);

        // Queue 2 (submitted SECOND) completes FIRST!
        let freed_first = mgr.on_gpu_completion(&mut reg, f_q2);
        assert!(freed_first.is_empty(), "must still stay live while Q1 holds lease");
        assert_eq!(reg.accounting().active_resource_count, 1);

        // Queue 1 (submitted FIRST) completes SECOND -> must retire immediately, NO zombie leak!
        let freed_second = mgr.on_gpu_completion(&mut reg, f_q1);
        assert_eq!(freed_second, vec![tok]);
        assert_eq!(reg.accounting().active_resource_count, 0);
        assert_eq!(reg.accounting().resident_bytes, 0);
    }

    #[test]
    fn regression_164_view_texture_heap_ancestor_chain_and_dispatch_relocs() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut mgr = BatchLifecycleManager::new(16);
        let mut cache = CacheOwnershipTracker::default();

        let heap_desc = NmResourceDescriptor {
            token: NmResourceToken { id: 700, generation: 1, kind: ResourceKind::Heap as u16, flags: 0 },
            ..make_buffer_desc(700, ADRENO740_VA_START, 65536, 1, CoherencyMode::OwnedCoherent)
        };
        let heap = reg.register_resource(heap_desc, None, None).unwrap();

        let tex = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 701, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 },
                0,
                16384,
                4096,
                ImageLayout::Linear,
                PixelFormat::Bgra8Unorm as u16,
                64,
                64,
                256,
            )
            .unwrap();

        // View whose parent is `tex` (3-level chain: view -> tex -> heap)
        let mut view_desc = reg.get_live(tex).unwrap().descriptor;
        view_desc.token = NmResourceToken { id: 702, generation: 1, kind: ResourceKind::TextureView as u16, flags: 0 };
        let view = reg.register_resource(view_desc, Some(tex), None).unwrap();

        // Another overlapping heap subresource `tex2`
        let tex2 = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 703, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 },
                4096,
                16384,
                4096,
                ImageLayout::Linear,
                PixelFormat::Bgra8Unorm as u16,
                64,
                64,
                256,
            )
            .unwrap();

        // Ancestor/descendant & transitive heap overlap aliasing must ALL be detected!
        assert!(reg.resources_alias(view, tex));
        assert!(reg.resources_alias(view, heap));
        assert!(reg.resources_alias(view, tex2));

        // DispatchCompute using `view` must:
        // 1) Emit reloc for `view` (bound_resources reloc fix #164.3)
        // 2) Retain leases on view -> tex -> heap (full ancestor chain fix #164.5)
        let shader = reg
            .register_resource(
                make_buffer_desc(704, ADRENO740_VA_START + 0x100000, 4096, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let mut plan = CommandPlan::new(10, BackendKind::LinuxMsm, 0, 0);
        plan.bind_compute_pipeline(shader, 0, 4, 8, 2, 1);
        plan.dispatch_compute([1, 1, 1], [64, 1, 1], None, vec![(view, ACCESS_WRITE)], vec![]);
        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let hdr = native_metal_schema::validate_command_batch(&frozen.batch_bytes, 1).unwrap();
        assert!(hdr.reloc_count >= 2, "expected relocs for shader + DispatchCompute bound_resources");
        // Verify `view`'s VA appears in reloc table with ACCESS_WRITE!
        let view_va = reg.get_live(view).unwrap().descriptor.gpu_addr.va;
        let reloc_base = hdr.relocs_offset as usize;
        let mut found_view_reloc = false;
        for i in 0..hdr.reloc_count as usize {
            let off = reloc_base + i * core::mem::size_of::<native_metal_schema::NmRelocEntry>();
            let expected_va = u64::from_le_bytes(frozen.batch_bytes[off + 16..off + 24].try_into().unwrap());
            let access = u32::from_le_bytes(frozen.batch_bytes[off + 24..off + 28].try_into().unwrap());
            if expected_va == view_va && (access & ACCESS_WRITE) != 0 {
                found_view_reloc = true;
            }
        }
        assert!(found_view_reloc, "DispatchCompute bound_resources must appear in relocs[]");

        let f1 = NmFenceToken::new(BackendKind::LinuxMsm as u32, 1, 1, 1);
        mgr.track_submitted(&mut reg, &frozen, f1).unwrap();
        // Destroying grandparent `heap` while `view` is leased must defer!
        assert_eq!(reg.request_destroy(heap).unwrap(), false);
        assert_eq!(reg.request_destroy(tex).unwrap(), false);
        let freed = mgr.on_gpu_completion(&mut reg, f1);
        assert!(freed.contains(&heap));
        assert!(freed.contains(&tex));
    }

    #[test]
    fn phase3_sysmem_3d_render_pass_plan_relocs_and_validation() {
        use native_metal_schema::{
            BlendFactor, BlendOp, CompareFunc, CullMode, IndexType, LoadAction, PrimitiveType,
            RenderMode, StoreAction, VertexFormat,
        };
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        let color_desc = NmResourceDescriptor {
            token: NmResourceToken { id: 800, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 },
            gpu_addr: NmGpuAddress {
                va: ADRENO740_VA_START + 0x0100_0000,
                address_space_generation: 1,
                size_bytes: 512 * 512 * 4,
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
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 512,
            height: 512,
            stride_bytes: 2048,
        };
        let depth_desc = NmResourceDescriptor {
            token: NmResourceToken { id: 801, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 },
            gpu_addr: NmGpuAddress {
                va: ADRENO740_VA_START + 0x0120_0000,
                address_space_generation: 1,
                size_bytes: 512 * 512 * 4,
                align_bytes: 4096,
                flags: 0,
            },
            layout: ImageLayout::Tiled6_3 as u16,
            pixel_format: PixelFormat::Depth32Float as u16,
            ..color_desc
        };
        let color = reg.register_resource(color_desc, None, None).unwrap();
        let depth = reg.register_resource(depth_desc, None, None).unwrap();
        let vs = reg
            .register_resource(make_buffer_desc(802, ADRENO740_VA_START + 0x0140_0000, 4096, 1, CoherencyMode::OwnedCoherent), None, None)
            .unwrap();
        let fs = reg
            .register_resource(make_buffer_desc(803, ADRENO740_VA_START + 0x0140_4000, 4096, 1, CoherencyMode::OwnedCoherent), None, None)
            .unwrap();
        let vb = reg
            .register_resource(make_buffer_desc(804, ADRENO740_VA_START + 0x0150_0000, 4096, 1, CoherencyMode::OwnedCoherent), None, None)
            .unwrap();
        let ib = reg
            .register_resource(make_buffer_desc(805, ADRENO740_VA_START + 0x0150_4000, 4096, 1, CoherencyMode::OwnedCoherent), None, None)
            .unwrap();

        let mut plan = CommandPlan::new(99, BackendKind::XnuAdreno, 0, 1);
        let rp = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: color,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0x3F00_0000, 0, 0, 0x3F80_0000],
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
        };
        let pso = RenderPipelineState {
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
        };
        // Write vertex buffer before pass so auto-barrier insertion fires cleanly
        plan.blit_fill_buffer(vb, 0, 256, 0x3F80_0000);
        let _pid = plan.begin_render_pass_with_desc(rp, true).unwrap();
        plan.bind_render_pipeline(pso).unwrap();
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
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan.draw_indexed_primitives(PrimitiveType::TriangleList, ib, 0, IndexType::UInt16, 6, 1, 0, 0).unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let hdr = native_metal_schema::validate_command_batch(&frozen.batch_bytes, 1).unwrap();
        assert!(hdr.command_count >= 12);
        assert!(hdr.resource_count == 6);
        assert!(hdr.reloc_count >= 6);
        let has_lease = |tok: NmResourceToken| frozen.leases.iter().any(|(t, _)| t == tok);
        assert!(has_lease(color));
        assert!(has_lease(depth));
        assert!(has_lease(vs));
        assert!(has_lease(fs));
        assert!(has_lease(vb));
        assert!(has_lease(ib));
    }

    #[test]
    fn regression_203_bindless_refs_leases_hazards_cache_and_cs_imm_words() {
        use crate::render_pass::{RenderPassAttachment, RenderPassDescriptor};
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let pool = reg
            .register_resource(
                make_buffer_desc(100, ADRENO740_VA_START + 0x0900_0000, 16384, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let iosurf_tex = reg
            .register_resource(
                make_buffer_desc(101, ADRENO740_VA_START + 0x0910_0000, 65536, 1, CoherencyMode::HostImportExplicitMaint),
                None,
                None,
            )
            .unwrap();
        let rw_tex = reg
            .register_resource(
                make_buffer_desc(102, ADRENO740_VA_START + 0x0920_0000, 65536, 1, CoherencyMode::HostImportExplicitMaint),
                None,
                None,
            )
            .unwrap();
        let frag_ubo = reg
            .register_resource(
                make_buffer_desc(103, ADRENO740_VA_START + 0x0930_0000, 4096, 1, CoherencyMode::HostImportExplicitMaint),
                None,
                None,
            )
            .unwrap();
        let rt = reg
            .register_resource(
                make_buffer_desc(104, ADRENO740_VA_START + 0x0940_0000, 65536, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let cs = reg
            .register_resource(
                make_buffer_desc(105, ADRENO740_VA_START + 0x0950_0000, 4096, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();

        // Mark IOSurface texture & fragment UBO CPU-written so CacheOwnershipTracker MUST emit MakeGpuVisible.
        cache.mark_cpu_written(iosurf_tex);
        cache.mark_cpu_written(frag_ubo);

        let mut plan = CommandPlan::new(203, BackendKind::XnuAdreno, 0, 1);
        plan.bind_compute_pipeline(cs, 0, 4, 8, 2, 2);
        // #203.2: stage=5 (SB6_CS_SHADER) immediate constants outside render pass
        plan.set_graphics_constants(5, 4, vec![0xAAu8; 32]).unwrap();
        // #203.4: compute bindless references RW storage texture & IOSurface texture
        plan.set_compute_bindless_with_refs(
            0,
            pool,
            vec![(iosurf_tex, ACCESS_READ), (rw_tex, ACCESS_READ | ACCESS_WRITE)],
        )
        .unwrap();
        plan.dispatch_compute([1, 1, 1], [8, 8, 1], None, vec![], vec![]);

        // Render pass reading rw_tex & frag_ubo via graphics bindless MUST trigger auto-barrier after CS write!
        let rp = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: rt,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
            }],
            depth_stencil_attachment: None,
            render_width: 64,
            render_height: 64,
            sample_count: 1,
            render_mode: RenderMode::Sysmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        let _pid = plan.begin_render_pass_with_desc(rp, true).unwrap();
        plan.set_graphics_bindless_with_refs(
            0,
            pool,
            vec![(rw_tex, ACCESS_READ), (frag_ubo, ACCESS_READ)],
        )
        .unwrap();
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let hdr = native_metal_schema::validate_command_batch(&frozen.batch_bytes, 1).unwrap();
        // All 6 resources (pool, iosurf_tex, rw_tex, frag_ubo, rt, cs) leased & in batch relocs
        assert_eq!(hdr.resource_count, 6);
        assert!(hdr.reloc_count >= 7);
        for tok in [pool, iosurf_tex, rw_tex, frag_ubo, rt, cs] {
            assert!(frozen.leases.iter().any(|(t, _)| t == tok));
        }
        // Cache maintenance emitted MakeGpuVisible for both CPU-written IOSurface & frag_ubo
        assert!(frozen.required_cache_actions.iter().any(|a| matches!(a, CacheAction::MakeGpuVisible(t) if *t == iosurf_tex)));
        assert!(frozen.required_cache_actions.iter().any(|a| matches!(a, CacheAction::MakeGpuVisible(t) if *t == frag_ubo)));
        // rw_tex written by CS bindless requires MakeCpuVisible on CPU readback
        let rw_desc = reg.get_live(rw_tex).unwrap().descriptor;
        assert!(matches!(cache.prepare_for_cpu_read(&rw_desc), CacheAction::MakeCpuVisible(t) if t == rw_tex));
    }

    #[test]
    fn msaa_clear_in_sysmem_refusal_names_its_reason() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let mut d = make_buffer_desc(501, ADRENO740_VA_START + 0x0A00_0000, 4 * 256 * 4 * 256, 1, CoherencyMode::OwnedCoherent);
        d.token.kind = ResourceKind::Texture2D as u16;
        d.width = 256;
        d.height = 256;
        d.stride_bytes = 256 * 4 * 4;
        d.pixel_format = PixelFormat::Bgra8Unorm as u16;
        let rt = reg.register_resource(d, None, None).unwrap();
        let mut p = CommandPlan::new(501, BackendKind::XnuAdreno, 0, batch_flags::RELEASE_NO_SAMPLING);
        p.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: None,
                render_width: 256,
                render_height: 256,
                sample_count: 4,
                render_mode: RenderMode::Sysmem,
                stencil_clear_value: 0,
                stencil_flags: 0,
            },
            true,
        )
        .unwrap();
        p.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p.end_render_pass().unwrap();
        let _ = take_last_reject_detail();
        assert!(matches!(
            p.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));
        let detail = take_last_reject_detail().expect("refusal detail recorded");
        assert!(detail.contains("4x MSAA attachment cleared in a sysmem pass"), "{detail}");
        assert!(detail.contains("sysmem requested by the encoder"), "{detail}");
        assert!(take_last_reject_detail().is_none());
    }

    #[test]
    fn phase3_layer2_gmem_selection_feedback_and_unpadded_fallback() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        let mk_tex = |id: u64, va: u64, w: u32, h: u32, stride: u32, sz: u64, fmt: PixelFormat, approved: bool| {
            let mut d = make_buffer_desc(id, va, sz, 1, CoherencyMode::OwnedCoherent);
            d.token.kind = ResourceKind::Texture2D as u16;
            d.width = w;
            d.height = h;
            d.stride_bytes = stride;
            d.pixel_format = fmt as u16;
            if approved {
                d.visibility.capability_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
            }
            d
        };

        let rt_ok = reg
            .register_resource(
                mk_tex(301, ADRENO740_VA_START + 0x0A00_0000, 1024, 768, 4096, 4096 * 768, PixelFormat::Bgra8Unorm, true),
                None,
                None,
            )
            .unwrap();
        let depth_ok = reg
            .register_resource(
                mk_tex(302, ADRENO740_VA_START + 0x0A40_0000, 1024, 768, 4096, 4096 * 768, PixelFormat::Depth32Float, true),
                None,
                None,
            )
            .unwrap();
        // Tight unpadded 3048x2030 external IOSurface (64B-aligned stride=12224, height not 4-row-padded
        // for 16x4 GMEM resolve: 12224*2030 < 12224*2032): GMEM only with the exact-rect CP_BLIT
        // store, i.e. when the pass does not load it.
        let rt_tight = reg
            .register_resource(
                mk_tex(303, ADRENO740_VA_START + 0x0B00_0000, 3048, 2030, 3056 * 4, 3056 * 4 * 2030, PixelFormat::Bgra8Unorm, true),
                None,
                None,
            )
            .unwrap();
        // Padded 3048x2032 Metal texture (stride = 3056*4 = 12224) -> GMEM safe!
        let rt_padded = reg
            .register_resource(
                mk_tex(304, ADRENO740_VA_START + 0x0D00_0000, 3048, 2032, 3056 * 4, 3056 * 4 * 2032, PixelFormat::Bgra8Unorm, true),
                None,
                None,
            )
            .unwrap();
        let pool = reg
            .register_resource(
                make_buffer_desc(305, ADRENO740_VA_START + 0x0F00_0000, 16384, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let other_tex = reg
            .register_resource(
                mk_tex(306, ADRENO740_VA_START + 0x0F10_0000, 256, 256, 1024, 256 * 1024, PixelFormat::Bgra8Unorm, true),
                None,
                None,
            )
            .unwrap();

        let extract_render_mode = |batch_bytes: &[u8]| -> u32 {
            let hdr = validate_command_batch(batch_bytes, 1).unwrap();
            let cmds_off = hdr.commands_offset as usize;
            let cmd0 = unsafe {
                core::ptr::read_unaligned(batch_bytes[cmds_off..].as_ptr().cast::<native_metal_schema::NmCommandRecord>())
            };
            assert_eq!(cmd0.opcode, native_metal_schema::CommandOpcode::BeginPass as u16);
            let pl_off = hdr.payload_offset as usize + cmd0.payload_offset as usize;
            let pl = unsafe {
                core::ptr::read_unaligned(batch_bytes[pl_off..].as_ptr().cast::<native_metal_schema::NmRenderPassBeginPayload>())
            };
            pl.render_mode
        };
        // BeginPass inline_args[2] bit 0 = the pass reads its own attachments (raster-ordered feedback).
        let extract_feedback_arg = |batch_bytes: &[u8]| -> u64 {
            let hdr = validate_command_batch(batch_bytes, 1).unwrap();
            let cmd0 = unsafe {
                core::ptr::read_unaligned(
                    batch_bytes[hdr.commands_offset as usize..].as_ptr().cast::<native_metal_schema::NmCommandRecord>(),
                )
            };
            assert_eq!(cmd0.opcode, native_metal_schema::CommandOpcode::BeginPass as u16);
            cmd0.inline_args[2]
        };

        let flags_gmem = batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING;

        // 1. Normal 1024x768 BGRA8 + transient Depth32F sampling a DIFFERENT texture -> GMEM!
        let mut p1 = CommandPlan::new(401, BackendKind::XnuAdreno, 0, flags_gmem);
        p1.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_ok,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: Some(RenderPassAttachment {
                    texture: depth_ok,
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
        p1.set_graphics_bindless_with_refs(0, pool, vec![(other_tex, ACCESS_READ)]).unwrap();
        p1.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p1.end_render_pass().unwrap();
        let f1 = p1.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert_eq!(extract_render_mode(&f1.batch_bytes), RenderMode::Gmem as u32);
        assert_eq!(extract_feedback_arg(&f1.batch_bytes), 0);

        // 2. Real self-feedback loop (shader binds active color attachment rt_ok for read) -> SYSMEM!
        let mut p2 = CommandPlan::new(402, BackendKind::XnuAdreno, 0, flags_gmem);
        p2.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_ok,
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
        p2.set_graphics_bindless_with_refs(0, pool, vec![(rt_ok, ACCESS_READ)]).unwrap();
        p2.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p2.end_render_pass().unwrap();
        let f2 = p2.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert_eq!(extract_render_mode(&f2.batch_bytes), RenderMode::Sysmem as u32);
        assert_eq!(extract_feedback_arg(&f2.batch_bytes), 1);

        // 3. Tight unpadded 3048x2030 IOSurface (64B-aligned stride=12224, unpadded height):
        //    Clear+Store stays in GMEM (exact-rect CP_BLIT store); Load+Store falls back to SYSMEM
        //    because BLIT_EVENT_LOAD reads whole 16x4 blocks past the allocation.
        for (id, load_action, expected) in [
            (403u64, LoadAction::Clear, RenderMode::Gmem),
            (4031u64, LoadAction::Load, RenderMode::Sysmem),
        ] {
            let mut p3 = CommandPlan::new(id, BackendKind::XnuAdreno, 0, flags_gmem);
            p3.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: rt_tight,
                        resolve_texture: None,
                        load_action,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
                    render_width: 3048,
                    render_height: 2030,
                    sample_count: 1,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            )
            .unwrap();
            p3.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            p3.end_render_pass().unwrap();
            let f3 = p3.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(extract_render_mode(&f3.batch_bytes), expected as u32);
            assert_eq!(extract_feedback_arg(&f3.batch_bytes), 0);
        }

        // 4. Padded 3048x2032 Metal texture (stride=12224 = 3056*4) -> GMEM!
        let mut p4 = CommandPlan::new(404, BackendKind::XnuAdreno, 0, flags_gmem);
        p4.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_padded,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: None,
                render_width: 3048,
                render_height: 2032,
                sample_count: 1,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0,
            stencil_flags: 0,
            },
            true,
        )
        .unwrap();
        p4.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p4.end_render_pass().unwrap();
        let f4 = p4.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert_eq!(extract_render_mode(&f4.batch_bytes), RenderMode::Gmem as u32);

        // 5. #214: Aliased backing VA self-feedback (distinct token IDs sharing same backing VA)
        //    -> safely auto-downgrades to SYSMEM!
        let rt_alias = reg
            .register_resource(
                mk_tex(307, ADRENO740_VA_START + 0x0A00_0000, 1024, 768, 4096, 4096 * 768, PixelFormat::Bgra8Unorm, true),
                None,
                None,
            )
            .unwrap();
        let mut p5 = CommandPlan::new(405, BackendKind::XnuAdreno, 0, flags_gmem);
        p5.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_ok,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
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
        p5.set_graphics_bindless_with_refs(0, pool, vec![(rt_alias, ACCESS_READ)])
            .unwrap();
        p5.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .unwrap();
        p5.end_render_pass().unwrap();
        let f5 = p5.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert_eq!(extract_render_mode(&f5.batch_bytes), RenderMode::Sysmem as u32);

        // 6. #214.3: Depth32FloatStencil8 transient GMEM passes (with 1bpp stencil 192w tile align),
        //    while DDR stencil STORE is rejected honestly with UnsupportedFeature!
        let d32s8 = reg
            .register_resource(
                mk_tex(308, ADRENO740_VA_START + 0x1000_0000, 1024, 768, 8192, 8192 * 768, PixelFormat::Depth32FloatStencil8, true),
                None,
                None,
            )
            .unwrap();
        let mut p6 = CommandPlan::new(406, BackendKind::XnuAdreno, 0, flags_gmem);
        p6.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_ok,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: Some(RenderPassAttachment {
                    texture: d32s8,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::DontCare,
                    clear_value: [0x3F80_0000, 0, 0, 0],
                }),
                render_width: 1024,
                render_height: 768,
                sample_count: 1,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0x5A,
                stencil_flags: native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS
                    | ((LoadAction::Clear as u32)
                        << native_metal_schema::attachment_flags::STENCIL_LOAD_SHIFT)
                    | ((StoreAction::DontCare as u32)
                        << native_metal_schema::attachment_flags::STENCIL_STORE_SHIFT),
            },
            true,
        )
        .unwrap();
        p6.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .unwrap();
        p6.end_render_pass().unwrap();
        let f6 = p6.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert_eq!(extract_render_mode(&f6.batch_bytes), RenderMode::Gmem as u32);

        let mut p7 = CommandPlan::new(407, BackendKind::XnuAdreno, 0, flags_gmem);
        p7.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_ok,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: Some(RenderPassAttachment {
                    texture: d32s8,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::DontCare,
                    clear_value: [0x3F80_0000, 0, 0, 0],
                }),
                render_width: 1024,
                render_height: 768,
                sample_count: 1,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0x5A,
                stencil_flags: native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS
                    | ((LoadAction::Clear as u32)
                        << native_metal_schema::attachment_flags::STENCIL_LOAD_SHIFT)
                    | ((StoreAction::Store as u32)
                        << native_metal_schema::attachment_flags::STENCIL_STORE_SHIFT),
            },
            true,
        )
        .unwrap();
        p7.end_render_pass().unwrap();
        assert!(matches!(
            p7.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));
    }

    #[test]
    fn phase3_layer3_ubwc4_layout_gmem_and_transitions() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};
        // 1. Bit-exact Golden A (128x128 BGRA8), Golden B (3048x256 BGRA8), and Mesa fd6_layout_test (16384x129)
        let ga = compute_ubwc4_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        assert_eq!(ga.pixel_pitch, 512);
        assert_eq!(ga.pixel_offset, 0x1000);
        assert_eq!(ga.flag_pitch, 64);
        assert_eq!(ga.flag_layer_size, 4096);
        assert_eq!(ga.flag_pitch_reg_val, 0x0000_4001);
        assert_eq!(ga.total_bo_bytes, 0x1_1000);

        let gb = compute_ubwc4_layout(3048, 256, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        assert_eq!(gb.pixel_pitch, 12288);
        assert_eq!(gb.pixel_offset, 0x3000);
        assert_eq!(gb.flag_pitch, 192);
        assert_eq!(gb.flag_layer_size, 12288);
        assert_eq!(gb.flag_pitch_reg_val, 0x0000_c003);

        let gm = compute_ubwc4_layout(16384, 129, PixelFormat::Rgba8Unorm as u16, 1, 1, 1).unwrap();
        assert_eq!(gm.pixel_pitch, 65536);
        assert_eq!(gm.pixel_offset, 49152);

        // Ineligible widths/MSAA+mips/D32S8+mips return None; 1x multi-mip BGRA8 and single-mip D32S8 are supported.
        assert!(compute_ubwc4_layout(15, 64, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).is_none());
        let u256_m1 = compute_ubwc4_layout(256, 256, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let u256_m4 = compute_ubwc4_layout(256, 256, PixelFormat::Bgra8Unorm as u16, 1, 4, 1).unwrap();
        assert!(u256_m4.total_bo_bytes > u256_m1.total_bo_bytes);
        assert!(compute_ubwc4_layout(256, 256, PixelFormat::Bgra8Unorm as u16, 2, 4, 1).is_none());
        assert!(compute_ubwc4_layout(256, 256, PixelFormat::Depth32FloatStencil8 as u16, 1, 1, 1).is_some());
        assert!(compute_ubwc4_layout(256, 256, PixelFormat::Depth32FloatStencil8 as u16, 1, 2, 1).is_none());

        // 2. GMEM + UBWC 4.0 combined pass + LINEAR <-> UBWC_4 transitions + strict Contract-7 negatives
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let u1024 = compute_ubwc4_layout(1024, 768, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();

        let mk_res = |id: u64, va: u64, sz: u64, stride: u32, layout: ImageLayout, caps: u32| NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: 1,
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
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 1024,
            height: 768,
            stride_bytes: stride,
        };

        let lin = reg
            .register_resource(
                mk_res(
                    501,
                    ADRENO740_VA_START + 0x2000_0000,
                    4096 * 768,
                    4096,
                    ImageLayout::Linear,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::SCANOUT_COMPATIBLE,
                ),
                None,
                None,
            )
            .unwrap();
        let ubwc_ok = reg
            .register_resource(
                mk_res(
                    502,
                    ADRENO740_VA_START + 0x2040_0000,
                    u1024.total_bo_bytes,
                    u1024.pixel_pitch,
                    ImageLayout::Ubwc4,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND
                        | visibility_flags::UBWC_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();
        let ubwc_ext = reg
            .register_resource(
                mk_res(
                    503,
                    ADRENO740_VA_START + 0x2080_0000,
                    u1024.total_bo_bytes,
                    u1024.pixel_pitch,
                    ImageLayout::Ubwc4,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND
                        | visibility_flags::UBWC_APPROVED_BY_BACKEND
                        | visibility_flags::EXTERNAL_SHARED,
                ),
                None,
                None,
            )
            .unwrap();

        let flags_all = batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC;

        // Positive: LINEAR -> UBWC_4 -> GMEM+UBWC_4 pass -> UBWC_4 -> LINEAR
        let mut p = CommandPlan::new(501, BackendKind::XnuAdreno, 0, flags_all);
        p.blit_copy_texture(lin, ubwc_ok, 1024, 768);
        p.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: ubwc_ok,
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
        p.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p.end_render_pass().unwrap();
        p.blit_copy_texture(ubwc_ok, lin, 1024, 768);
        let frozen = p.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert!(!frozen.batch_bytes.is_empty());

        // Negative 1: UBWC without batch_flags::ALLOW_UBWC rejected
        let mut p_noflag = CommandPlan::new(
            502,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );
        p_noflag.blit_copy_texture(lin, ubwc_ok, 1024, 768);
        assert!(matches!(
            p_noflag.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));

        // Negative 2: External shared UBWC rejected
        let mut p_ext = CommandPlan::new(503, BackendKind::XnuAdreno, 0, flags_all);
        p_ext.blit_clear_texture(ubwc_ext, [0; 4]);
        assert!(matches!(
            p_ext.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));

        // Negative 3: Partial sub-rect UBWC copy rejected honestly
        let mut p_sub = CommandPlan::new(504, BackendKind::XnuAdreno, 0, flags_all);
        p_sub.blit_copy_texture(ubwc_ok, lin, 512, 512);
        assert!(matches!(
            p_sub.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));

        // Negative 4: Direct PresentScanout on UBWC rejected (must decompress to linear first)
        let mut p_scan = CommandPlan::new(505, BackendKind::XnuAdreno, 0, flags_all);
        p_scan.present_scanout(ubwc_ok);
        assert!(p_scan.freeze_to_batch(&reg, &mut cache, 1).is_err());
    }

    #[test]
    fn unpadded_1x_linear_render_target_stays_in_gmem_without_load() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};

        // Linear IOSurface-style render targets: not GMEM-approved by the backend (its approval
        // covers the 16x4 store padding) and not padded to it. Without a load they are stored with
        // an exact-rect CP_BLIT, which only needs the render rect.
        let mk_surface = |id: u64, va: u64, w: u32, h: u32, stride: u32, size: u64| NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: 1,
                size_bytes: size,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                    | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU,
            },
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: w,
            height: h,
            stride_bytes: stride,
        };
        let canvas = mk_surface(710, ADRENO740_VA_START + 0x4300_0000, 300, 150, 1216, 1216 * 150);
        let odd_h = mk_surface(711, ADRENO740_VA_START + 0x4400_0000, 1200, 801, 4800, 4800 * 801);
        let short = mk_surface(712, ADRENO740_VA_START + 0x4500_0000, 300, 150, 1216, 1216 * 149);
        let bad_stride = mk_surface(713, ADRENO740_VA_START + 0x4600_0000, 300, 150, 1200, 1200 * 150);

        let decide = |desc: &NmResourceDescriptor, needs_load: bool, is_color: bool, samples: u32, feedback: bool| {
            decide_render_mode_for_pass_mrt_checked(
                &[GmemAttachmentCheck {
                    desc,
                    needs_load,
                    needs_store: true,
                    is_color,
                    skip_stencil_plane: false,
                    stencil_plane_only: false,
                    explicit_ubwc: None,
                }],
                &[],
                desc.width,
                desc.height,
                samples,
                true,
                feedback,
            )
        };
        assert!(matches!(decide(&canvas, false, true, 1, false), RenderModeDecision::Gmem { .. }));
        assert!(matches!(decide(&odd_h, false, true, 1, false), RenderModeDecision::Gmem { .. }));
        // Loaded, MSAA, non-colour, self-feedback, short backing or unaligned stride: SYSMEM.
        for (desc, needs_load, is_color, samples, feedback) in [
            (&canvas, true, true, 1, false),
            (&canvas, false, true, 4, false),
            (&canvas, false, false, 1, false),
            (&canvas, false, true, 1, true),
            (&short, false, true, 1, false),
            (&bad_stride, false, true, 1, false),
        ] {
            assert!(
                matches!(decide(desc, needs_load, is_color, samples, feedback), RenderModeDecision::Sysmem { .. }),
                "{:?}",
                (desc.token.id, needs_load, is_color, samples, feedback)
            );
        }
        // The (desc, needs_io) entry point keeps its behaviour.
        assert!(matches!(
            decide_render_mode_for_pass_mrt(&[(&canvas, true)], &[], 300, 150, 1, true, false),
            RenderModeDecision::Sysmem { reason: "attachment_not_gmem_approved_by_backend" }
        ));

        // End to end: Clear+Store followed by Load+Store on the odd-height target fuse into one
        // GMEM pass (the fused pass only clears), instead of two SYSMEM passes.
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let tok = reg.register_resource(odd_h, None, None).unwrap();
        let flags_gmem = batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING;
        let mut plan = CommandPlan::new(715, BackendKind::XnuAdreno, 0, flags_gmem);
        for load_action in [LoadAction::Clear, LoadAction::Load] {
            plan.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: tok,
                        resolve_texture: None,
                        load_action,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
                    render_width: 1200,
                    render_height: 801,
                    sample_count: 1,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            )
            .unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
        }
        let t = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap().telemetry;
        assert_eq!((t.gmem_pass_count, t.sysmem_pass_count, t.gmem_fused_pass_count), (1, 0, 1));
    }

    #[test]
    fn msaa_resolve_into_unpadded_linear_target_stays_in_gmem() {
        // WebGL's default 300x150 canvas: the IOSurface is 1216-byte rows, 150 rows, 4 KiB-rounded (184320 bytes),
        // not padded to the 16x4 fast-store grid and so not GMEM-approved by the backend. store_cp_blit writes the
        // exact rectangle, so the pass stays in GMEM (in SYSMEM its MSAA clear would be refused).
        let mk = |id: u64, va: u64, size: u64, stride: u32, approved: bool| NmResourceDescriptor {
            token: NmResourceToken { id, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 },
            gpu_addr: NmGpuAddress { va, address_space_generation: 1, size_bytes: size, align_bytes: 4096, flags: 0 },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: 3,
                capability_flags: if approved { visibility_flags::GMEM_APPROVED_BY_BACKEND } else { 0 },
            },
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 300,
            height: 150,
            stride_bytes: stride,
        };
        let msaa = mk(701, ADRENO740_VA_START + 0x4000_0000, 4864 * 152, 4864, true);
        let canvas = mk(702, ADRENO740_VA_START + 0x4100_0000, 184_320, 1216, false);
        let short = mk(703, ADRENO740_VA_START + 0x4200_0000, 1216 * 149, 1216, false);
        let decide = |res: &NmResourceDescriptor| {
            decide_render_mode_for_pass_mrt(&[(&msaa, false)], &[res], 300, 150, 4, true, false)
        };
        assert!(matches!(decide(&canvas), RenderModeDecision::Gmem { .. }), "{:?}", decide(&canvas));
        assert!(
            matches!(decide(&short), RenderModeDecision::Sysmem { reason: "resolve_target_unsafe_for_gmem" }),
            "{:?}",
            decide(&short)
        );
    }

    #[test]
    fn single_draw_load_store_pass_renders_in_sysmem() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};

        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let flags_gmem = batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC;

        let ubwc_c =
            compute_ubwc4_layout(1024, 768, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let mk_desc = |id: u64,
                       va: u64,
                       size: u64,
                       layout: ImageLayout,
                       fmt: PixelFormat,
                       stride: u32,
                       caps: u32| NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: 1,
                size_bytes: size,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: 3,
                capability_flags: caps,
            },
            layout: layout as u16,
            pixel_format: fmt as u16,
            width: 1024,
            height: 768,
            stride_bytes: stride,
        };
        let color_caps =
            visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::UBWC_APPROVED_BY_BACKEND;
        let rt0 = reg
            .register_resource(
                mk_desc(
                    730,
                    ADRENO740_VA_START + 0x4800_0000,
                    ubwc_c.total_bo_bytes,
                    ImageLayout::Ubwc4,
                    PixelFormat::Bgra8Unorm,
                    ubwc_c.pixel_pitch,
                    color_caps,
                ),
                None,
                None,
            )
            .unwrap();
        let rt1 = reg
            .register_resource(
                mk_desc(
                    731,
                    ADRENO740_VA_START + 0x4900_0000,
                    ubwc_c.total_bo_bytes,
                    ImageLayout::Ubwc4,
                    PixelFormat::Bgra8Unorm,
                    ubwc_c.pixel_pitch,
                    color_caps,
                ),
                None,
                None,
            )
            .unwrap();
        let ds_t63 =
            compute_tiled63_layout(1024, 768, PixelFormat::Depth32Float as u16, 1, 1).unwrap();
        let ds_ok = reg
            .register_resource(
                mk_desc(
                    732,
                    ADRENO740_VA_START + 0x4A00_0000,
                    ds_t63.total_bo_bytes,
                    ImageLayout::Tiled6_3,
                    PixelFormat::Depth32Float,
                    ds_t63.pixel_pitch,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();
        // Memoryless depth (no backing): only GMEM can render it.
        let ds_memless = reg
            .register_resource(
                mk_desc(
                    733,
                    0,
                    0,
                    ImageLayout::Tiled6_3,
                    PixelFormat::Depth32Float,
                    0,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();

        let mk_att = |texture, load_action, store_action| RenderPassAttachment {
            texture,
            resolve_texture: None,
            load_action,
            store_action,
            clear_value: [0; 4],
        };
        let pass_desc = |colors: Vec<RenderPassAttachment>, ds: Option<RenderPassAttachment>| {
            RenderPassDescriptor {
                color_attachments: colors,
                depth_stencil_attachment: ds,
                render_width: 1024,
                render_height: 768,
                sample_count: 1,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0,
                stencil_flags: 0,
            }
        };
        let run = |id: u64,
                   colors: Vec<RenderPassAttachment>,
                   ds: Option<RenderPassAttachment>,
                   draws: u32,
                   cache: &mut CacheOwnershipTracker| {
            let mut p = CommandPlan::new(id, BackendKind::XnuAdreno, 0, flags_gmem);
            p.begin_render_pass_with_desc(pass_desc(colors, ds), true).unwrap();
            for _ in 0..draws {
                p.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            }
            p.end_render_pass().unwrap();
            let t = p.freeze_to_batch(&reg, cache, 1).unwrap().telemetry;
            (t.gmem_pass_count, t.sysmem_pass_count)
        };

        // One draw that loads and stores its only colour attachment: GMEM would copy the whole
        // render area in and out of GMEM for a single draw, so it renders in SYSMEM.
        let load_store = || vec![mk_att(rt0, LoadAction::Load, StoreAction::Store)];
        assert_eq!(run(740, load_store(), None, 1, &mut cache), (0, 1));
        // A depth attachment that is neither loaded nor stored does not change that.
        assert_eq!(
            run(
                741,
                load_store(),
                Some(mk_att(ds_ok, LoadAction::DontCare, StoreAction::DontCare)),
                1,
                &mut cache
            ),
            (0, 1)
        );

        // Passes that do not load the attachment keep GMEM: no load to save, and the GMEM
        // store writes the (UBWC) attachment in one resolve per tile.
        for (id, load) in [(742u64, LoadAction::DontCare), (743, LoadAction::Clear)] {
            assert_eq!(
                run(id, vec![mk_att(rt0, load, StoreAction::Store)], None, 1, &mut cache),
                (1, 0)
            );
        }
        // More than one draw, more than one colour attachment, or a depth attachment that
        // is used: GMEM.
        assert_eq!(run(744, load_store(), None, 2, &mut cache), (1, 0));
        assert_eq!(
            run(
                745,
                vec![
                    mk_att(rt0, LoadAction::Load, StoreAction::Store),
                    mk_att(rt1, LoadAction::Load, StoreAction::Store),
                ],
                None,
                1,
                &mut cache
            ),
            (1, 0)
        );
        assert_eq!(
            run(
                746,
                load_store(),
                Some(mk_att(ds_ok, LoadAction::Clear, StoreAction::DontCare)),
                1,
                &mut cache
            ),
            (1, 0)
        );
        assert_eq!(
            run(
                747,
                load_store(),
                Some(mk_att(ds_memless, LoadAction::DontCare, StoreAction::DontCare)),
                1,
                &mut cache
            ),
            (1, 0)
        );

        // The draw count is taken after pass fusion: two consecutive single-draw Load+Store
        // passes on the same attachment fuse into one two-draw GMEM pass.
        let mut p_fuse = CommandPlan::new(748, BackendKind::XnuAdreno, 0, flags_gmem);
        for _ in 0..2 {
            p_fuse.begin_render_pass_with_desc(pass_desc(load_store(), None), true).unwrap();
            p_fuse.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            p_fuse.end_render_pass().unwrap();
        }
        let tf = p_fuse.freeze_to_batch(&reg, &mut cache, 1).unwrap().telemetry;
        assert_eq!(
            (tf.gmem_pass_count, tf.sysmem_pass_count, tf.gmem_fused_pass_count),
            (1, 0, 1)
        );
    }

    #[test]
    fn pr71_multitile_linear_ui_sysmem_and_etc2_astc_layouts() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};

        // 1. Multi-tile Linear Load+Store 1..16-draw UI passes (e.g. WindowServer 2048x1024 composite)
        //    route directly to SYSMEM on A740, while 17 draws or UBWC 2 draws keep GMEM.
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let flags_gmem = batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC;
        let lin_w = 2048u32;
        let lin_h = 1024u32;
        let lin_stride = lin_w * 4;
        let lin_rt = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 760,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x4B00_0000,
                        address_space_generation: 1,
                        size_bytes: u64::from(lin_stride) * u64::from(lin_h),
                        align_bytes: 4096,
                        flags: 0,
                    },
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 3,
                        gpu_access_mask: 3,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                    layout: ImageLayout::Linear as u16,
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    width: lin_w,
                    height: lin_h,
                    stride_bytes: lin_stride,
                },
                None,
                None,
            )
            .unwrap();

        let run_lin = |id: u64, draws: u32, cache: &mut CacheOwnershipTracker| {
            let mut p = CommandPlan::new(id, BackendKind::XnuAdreno, 0, flags_gmem);
            p.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: lin_rt,
                        resolve_texture: None,
                        load_action: LoadAction::Load,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
                    render_width: lin_w,
                    render_height: lin_h,
                    sample_count: 1,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            )
            .unwrap();
            for _ in 0..draws {
                p.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            }
            p.end_render_pass().unwrap();
            let t = p.freeze_to_batch(&reg, cache, 1).unwrap().telemetry;
            (t.gmem_pass_count, t.sysmem_pass_count)
        };
        assert_eq!(run_lin(761, 1, &mut cache), (0, 1));
        assert_eq!(run_lin(762, 8, &mut cache), (0, 1));
        assert_eq!(run_lin(763, 16, &mut cache), (0, 1));
        assert_eq!(run_lin(764, 17, &mut cache), (1, 0));

        // 2. ETC2/EAC & ASTC block dimensions and TILED_6_3 layout calculations.
        assert_eq!(format_block_info(PixelFormat::Etc2Rgb8 as u16), (4, 4, 8));
        assert_eq!(format_block_info(PixelFormat::EacRgba8Srgb as u16), (4, 4, 16));
        assert_eq!(format_block_info(PixelFormat::Astc5x4Ldr as u16), (5, 4, 16));
        assert_eq!(format_block_info(PixelFormat::Astc8x6Srgb as u16), (8, 6, 16));
        assert_eq!(format_block_info(PixelFormat::Astc12x12Hdr as u16), (12, 12, 16));
        assert!(compute_tiled63_layout(64, 64, PixelFormat::Etc2Rgb8 as u16, 1, 1).is_some());
        assert!(compute_tiled63_layout(64, 64, PixelFormat::Astc6x5Ldr as u16, 1, 1).is_some());
        assert!(compute_tiled63_layout(64, 64, PixelFormat::Astc12x12Hdr as u16, 1, 1).is_some());
    }

    #[test]
    fn phase3_layer4_and_layer5_msaa4x_resolve_vp16_present_edr() {
        use native_metal_schema::{LoadAction, PrimitiveType, RenderMode, StoreAction};

        let mut reg = ResourceRegistry::new(7, MemoryLimits::default());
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
                    address_space_generation: 7,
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

        let ubwc_res = compute_ubwc4_layout(512, 512, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let msaa_c = reg
            .register_resource(
                mk_tex(
                    601,
                    ADRENO740_VA_START + 0x3000_0000,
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
        let res_ubwc = reg
            .register_resource(
                mk_tex(
                    602,
                    ADRENO740_VA_START + 0x3080_0000,
                    ubwc_res.total_bo_bytes,
                    512,
                    512,
                    ubwc_res.pixel_pitch,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Ubwc4,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND
                        | visibility_flags::UBWC_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();
        let drawable_lin = reg
            .register_resource(
                mk_tex(
                    603,
                    ADRENO740_VA_START + 0x3100_0000,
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
        let edr_msaa = reg
            .register_resource(
                mk_tex(
                    604,
                    ADRENO740_VA_START + 0x3140_0000,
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
                    605,
                    ADRENO740_VA_START + 0x3160_0000,
                    1024 * 128,
                    128,
                    128,
                    1024,
                    PixelFormat::Rgba16Float,
                    ImageLayout::Linear,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();

        assert!(blit_can_resolve(PixelFormat::Bgra8Unorm as u16));
        assert!(!blit_can_resolve(PixelFormat::Rgba16Float as u16));
        assert_eq!(
            required_linear_bytes_per_row_msaa(PixelFormat::Rgba16Float as u16, 128, 1),
            1024
        );
        assert_eq!(
            required_linear_bytes_per_row_msaa(PixelFormat::Rgba16Float as u16, 128, 4),
            4096
        );

        let flags_all = batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC;

        // Positive: Pass 1 (GMEM 4x MSAA -> UBWC4 resolve + 16 viewports)
        //         + A2D UBWC4 -> Linear decompress + Layer 4 PresentDrawable!
        //         + Pass 2 (EDR RGBA16F 4x MSAA auto-routes to Sysmem A2D resolve!)
        let mut p = CommandPlan::new(601, BackendKind::XnuAdreno, 0, flags_all);
        p.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: msaa_c,
                    resolve_texture: Some(res_ubwc),
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::MultisampleResolve,
                    clear_value: [0, 0, 0, 0x3F80_0000],
                }],
                depth_stencil_attachment: None,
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
        p.set_viewports_and_scissors(vp16).unwrap();
        p.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p.end_render_pass().unwrap();

        // Layer 4: UBWC4 -> Linear IOSurface decompress + PresentDrawable
        p.blit_copy_texture(res_ubwc, drawable_lin, 512, 512);
        p.present_drawable(drawable_lin);

        // Pass 2: EDR RGBA16F 4x MSAA stays in GMEM via Mesa store_cp_blit (#228.1: zero A2D MSAA clear!)
        p.begin_render_pass_with_desc(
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
        p.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        p.end_render_pass().unwrap();
        p.present_drawable(edr_lin);

        let frozen = p.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert!(!frozen.batch_bytes.is_empty());

        // Sysmem 4x MSAA with LoadAction::Clear:
        // - GMEM-tileable MSAA attachments now legally execute via an empty-body GMEM Clear+Store pre-pass.
        // - Non-GMEM-approved MSAA attachments cannot run that pre-pass and are still rejected honestly!
        let mut p_gmem_prepass_msaa_clr = CommandPlan::new(604, BackendKind::XnuAdreno, 0, flags_all);
        p_gmem_prepass_msaa_clr
            .begin_render_pass_with_desc(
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
                    render_mode: RenderMode::Sysmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            )
            .unwrap();
        p_gmem_prepass_msaa_clr.end_render_pass().unwrap();
        assert!(p_gmem_prepass_msaa_clr.freeze_to_batch(&reg, &mut cache, 1).is_ok());

        let unapproved_msaa = reg
            .register_resource(
                mk_tex(
                    607,
                    ADRENO740_VA_START + 0x3190_0000,
                    4096 * 128,
                    128,
                    128,
                    4096,
                    PixelFormat::Rgba16Float,
                    ImageLayout::Linear,
                    0,
                ),
                None,
                None,
            )
            .unwrap();
        let mut p_bad_msaa_clr = CommandPlan::new(608, BackendKind::XnuAdreno, 0, flags_all);
        p_bad_msaa_clr
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: unapproved_msaa,
                        resolve_texture: Some(edr_lin),
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::MultisampleResolve,
                        clear_value: [0, 0, 0, 0x3F80_0000],
                    }],
                    depth_stencil_attachment: None,
                    render_width: 128,
                    render_height: 128,
                    sample_count: 4,
                    render_mode: RenderMode::Sysmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            )
            .unwrap();
        p_bad_msaa_clr.end_render_pass().unwrap();
        assert!(p_bad_msaa_clr.freeze_to_batch(&reg, &mut cache, 1).is_err());

        // Negative (#228.2): Active Linear Depth32Float in Sysmem rejected honestly!
        let bad_lin_depth = reg
            .register_resource(
                mk_tex(
                    606,
                    ADRENO740_VA_START + 0x3180_0000,
                    2048 * 512,
                    512,
                    512,
                    2048,
                    PixelFormat::Depth32Float,
                    ImageLayout::Linear,
                    visibility_flags::GMEM_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();
        let mut p_bad_ds = CommandPlan::new(605, BackendKind::XnuAdreno, 0, flags_all);
        p_bad_ds
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: drawable_lin,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: Some(RenderPassAttachment {
                        texture: bad_lin_depth,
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
                },
                true,
            )
            .unwrap();
        p_bad_ds.end_render_pass().unwrap();
        assert!(p_bad_ds.freeze_to_batch(&reg, &mut cache, 1).is_err());

        // Negative: PresentDrawable directly on UBWC4 texture rejected!
        let mut p_bad_pres = CommandPlan::new(602, BackendKind::XnuAdreno, 0, flags_all);
        p_bad_pres.present_drawable(res_ubwc);
        assert!(p_bad_pres.freeze_to_batch(&reg, &mut cache, 1).is_err());

        // Negative: MultisampleResolve without resolve_texture rejected!
        let mut p_bad_res = CommandPlan::new(603, BackendKind::XnuAdreno, 0, flags_all);
        p_bad_res
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_c,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::MultisampleResolve,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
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
        p_bad_res.end_render_pass().unwrap();
        assert!(p_bad_res.freeze_to_batch(&reg, &mut cache, 1).is_err());
    }

    #[test]
    fn phase3_layer6_and_layer7_indirect_mipgen_events_mrt4() {
        use native_metal_schema::{
            BlendFactor, BlendOp, CullMode, IndexType, LoadAction, PrimitiveType, RenderMode,
            StoreAction,
        };

        // 1. Linear mip layout calculation (128x128 BGRA8, 4 mips, 2 array layers)
        let mip = compute_linear_mip_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 4, 2)
            .expect("128x128 4-mip 2-layer layout");
        assert_eq!(mip.level_pitch[0], 512);
        assert_eq!(mip.level_pitch[1], 256);
        assert_eq!(mip.level_pitch[2], 128);
        assert_eq!(mip.level_pitch[3], 64);
        assert_eq!(mip.level_offset[0], 0);
        assert_eq!(mip.level_offset[1], 512 * 128);
        assert_eq!(mip.layer_size_bytes % 4096, 0);
        assert_eq!(mip.total_bo_bytes, u64::from(mip.layer_size_bytes) * 2);

        let mut reg = ResourceRegistry::new(7, MemoryLimits::default());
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
                    address_space_generation: 7,
                    size_bytes: size,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::OwnedCoherent as u32,
                    cpu_access_mask: 3,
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
            .register_resource(
                make_buffer_desc(900, ADRENO740_VA_START + 0x5000_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let idx_buf = reg
            .register_resource(
                make_buffer_desc(901, ADRENO740_VA_START + 0x5001_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let ev_buf = reg
            .register_resource(
                make_buffer_desc(902, ADRENO740_VA_START + 0x5002_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let cs = reg
            .register_resource(
                make_buffer_desc(903, ADRENO740_VA_START + 0x5003_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let vs = reg
            .register_resource(
                make_buffer_desc(904, ADRENO740_VA_START + 0x5004_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let fs = reg
            .register_resource(
                make_buffer_desc(905, ADRENO740_VA_START + 0x5005_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let mip_tex = reg
            .register_resource(
                mk_tex(
                    906,
                    ADRENO740_VA_START + 0x5010_0000,
                    mip.total_bo_bytes,
                    128,
                    128,
                    512,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    0,
                ),
                None,
                None,
            )
            .unwrap();
        let ubwc_l = compute_ubwc4_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let ubwc_tex = reg
            .register_resource(
                mk_tex(
                    907,
                    ADRENO740_VA_START + 0x5020_0000,
                    ubwc_l.total_bo_bytes,
                    128,
                    128,
                    ubwc_l.pixel_pitch,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Ubwc4,
                    visibility_flags::UBWC_APPROVED_BY_BACKEND | visibility_flags::GMEM_APPROVED_BY_BACKEND,
                ),
                None,
                None,
            )
            .unwrap();

        // 4 MRT attachments (BGRA8, RGBA8_sRGB, RGBA16F, RG8) + TILE6_3 Depth32F
        let mrt0 = reg
            .register_resource(
                mk_tex(910, ADRENO740_VA_START + 0x5100_0000, 2048 * 512, 512, 512, 2048, PixelFormat::Bgra8Unorm, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
                None,
                None,
            )
            .unwrap();
        let mrt1 = reg
            .register_resource(
                mk_tex(911, ADRENO740_VA_START + 0x5120_0000, 2048 * 512, 512, 512, 2048, PixelFormat::Rgba8UnormSrgb, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
                None,
                None,
            )
            .unwrap();
        let mrt2 = reg
            .register_resource(
                mk_tex(912, ADRENO740_VA_START + 0x5140_0000, 4096 * 512, 512, 512, 4096, PixelFormat::Rgba16Float, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
                None,
                None,
            )
            .unwrap();
        let mrt3 = reg
            .register_resource(
                mk_tex(913, ADRENO740_VA_START + 0x5180_0000, 1024 * 512, 512, 512, 1024, PixelFormat::Rg8Unorm, ImageLayout::Linear, visibility_flags::GMEM_APPROVED_BY_BACKEND),
                None,
                None,
            )
            .unwrap();
        let depth_t = compute_tiled63_layout(512, 512, PixelFormat::Depth32Float as u16, 1, 1).unwrap();
        let depth = reg
            .register_resource(
                mk_tex(914, ADRENO740_VA_START + 0x51A0_0000, depth_t.total_bo_bytes, 512, 512, depth_t.pixel_pitch, PixelFormat::Depth32Float, ImageLayout::Tiled6_3, visibility_flags::GMEM_APPROVED_BY_BACKEND),
                None,
                None,
            )
            .unwrap();

        let flags_all = batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC;

        let mut plan = CommandPlan::new(901, BackendKind::XnuAdreno, 0, flags_all);
        // Write indirect buffer first so HazardTracker inserts auto-barrier before indirect CS read!
        plan.blit_fill_buffer(ind_buf, 0, 256, 1);
        plan.bind_compute_pipeline(cs, 0, 4, 8, 2, 1);
        plan.dispatch_compute_indirect(ind_buf, 0, [8, 8, 1], 0x10, None, vec![], vec![])
            .unwrap();
        plan.blit_generate_mipmaps(mip_tex, 4, 2).unwrap();
        plan.signal_event(Some(ev_buf), 0, 7).unwrap();
        plan.wait_event(Some(ev_buf), 0, 7, true).unwrap();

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
        let hdr = validate_command_batch(&frozen.batch_bytes, 7).unwrap();
        assert!(hdr.command_count >= 12);
        assert!(frozen.leases.iter().any(|(t, _)| t == ind_buf));
        assert!(frozen.leases.iter().any(|(t, _)| t == ev_buf));
        assert!(frozen.leases.iter().any(|(t, _)| t == mrt3));

        // Negative 1: Block-compressed mipmap generation is rejected honestly under Contract 7
        // (1x UBWC4 mipmap generation is supported via hardware A2D; keep `ubwc_tex` referenced above).
        let _ = ubwc_tex;
        let bc7_tex = reg
            .register_resource(
                mk_tex(
                    998,
                    ADRENO740_VA_START + 0x5040_0000,
                    512 * 32,
                    128,
                    128,
                    512,
                    PixelFormat::Bc7RgbaUnorm,
                    ImageLayout::Linear,
                    0,
                ),
                None,
                None,
            )
            .unwrap();
        let mut p_bc7_mip = CommandPlan::new(902, BackendKind::XnuAdreno, 0, flags_all);
        p_bc7_mip.blit_generate_mipmaps(bc7_tex, 4, 1).unwrap();
        assert!(matches!(
            p_bc7_mip.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));

        // Negative 2: Misaligned indirect offsets rejected immediately!
        let mut p_bad_ind = CommandPlan::new(903, BackendKind::XnuAdreno, 0, flags_all);
        assert!(p_bad_ind
            .dispatch_compute_indirect(ind_buf, 2, [8, 8, 1], 0xFC, None, vec![], vec![])
            .is_err());

        // Negative 3: OOB indirect offset rejected at freeze!
        let mut p_oob = CommandPlan::new(904, BackendKind::XnuAdreno, 0, flags_all);
        p_oob
            .dispatch_compute_indirect(ind_buf, 4092, [8, 8, 1], 0xFC, None, vec![], vec![])
            .unwrap();
        assert!(p_oob.freeze_to_batch(&reg, &mut cache, 1).is_err());

        // Negative 4: Heap mark_aliasable & is_aliasable lifecycle!
        let heap_desc = NmResourceDescriptor {
            token: NmResourceToken { id: 920, generation: 1, kind: ResourceKind::Heap as u16, flags: 0 },
            ..make_buffer_desc(920, ADRENO740_VA_START + 0x5200_0000, 65536, 7, CoherencyMode::OwnedCoherent)
        };
        let heap = reg.register_resource(heap_desc, None, None).unwrap();
        let sub_a = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 921, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                0,
                4096,
                4096,
                ImageLayout::Linear,
                0,
                4096,
                1,
                4096,
            )
            .unwrap();
        assert!(!reg.is_aliasable(sub_a).unwrap());
        assert!(reg.mark_aliasable(sub_a).unwrap());
        assert!(reg.is_aliasable(sub_a).unwrap());
        // Standalone buffer mark_aliasable is Metal-compliant no-op returning false.
        assert!(!reg.mark_aliasable(ind_buf).unwrap());
    }

    #[test]
    fn phase3_layer8a_desktop_formats_depth_bias_buf_tex_telemetry_and_237_fixes() {
        use native_metal_schema::{
            BlendFactor, BlendOp, CullMode, LoadAction, PrimitiveType, RenderMode, StoreAction,
        };
        let mut reg = ResourceRegistry::new(7, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let flags_all = batch_flags::ALLOW_GMEM_BINNING | batch_flags::ALLOW_UBWC;

        // 1. Real desktop formats (A8Unorm, R16Float, RG16Uint, RG16Float, Depth16Unorm) + UBWC4
        let ubwc_rg16f = compute_ubwc4_layout(128, 128, PixelFormat::Rg16Float as u16, 1, 1, 1).unwrap();
        let d16_tiled = compute_tiled63_layout(128, 128, PixelFormat::Depth16Unorm as u16, 1, 1).unwrap();
        assert_eq!(bytes_per_pixel(PixelFormat::A8Unorm as u16), 1);
        assert_eq!(bytes_per_pixel(PixelFormat::R16Float as u16), 2);
        assert_eq!(bytes_per_pixel(PixelFormat::Rg16Uint as u16), 4);
        assert_eq!(bytes_per_pixel(PixelFormat::Rg16Float as u16), 4);
        assert_eq!(bytes_per_pixel(PixelFormat::Depth16Unorm as u16), 2);
        assert_eq!(bytes_per_pixel(PixelFormat::Rgba32Float as u16), 16);
        assert!(blit_can_resolve(PixelFormat::A8Unorm as u16));
        assert!(!blit_can_resolve(PixelFormat::Rg16Uint as u16));
        assert!(!blit_can_resolve(PixelFormat::Rg16Float as u16));

        let make_tex = |id: u64, va: u64, sz: u64, fmt: PixelFormat, lay: ImageLayout, stride: u32| {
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
                    size_bytes: sz,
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
                layout: lay as u16,
                pixel_format: fmt as u16,
                width: 128,
                height: 128,
                stride_bytes: stride,
            }
        };

        let vs = reg
            .register_resource(
                make_buffer_desc(1001, ADRENO740_VA_START + 0x6000_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let fs = reg
            .register_resource(
                make_buffer_desc(1002, ADRENO740_VA_START + 0x6001_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let bl_vs = reg
            .register_resource(
                make_buffer_desc(1003, ADRENO740_VA_START + 0x6002_0000, 16384, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let bl_fs = reg
            .register_resource(
                make_buffer_desc(1004, ADRENO740_VA_START + 0x6003_0000, 16384, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let rt_rg16u = reg
            .register_resource(
                make_tex(1005, ADRENO740_VA_START + 0x6010_0000, 128 * 512, PixelFormat::Rg16Uint, ImageLayout::Linear, 512),
                None,
                None,
            )
            .unwrap();
        let rt_rg16f = reg
            .register_resource(
                make_tex(1006, ADRENO740_VA_START + 0x6020_0000, ubwc_rg16f.total_bo_bytes, PixelFormat::Rg16Float, ImageLayout::Ubwc4, ubwc_rg16f.pixel_pitch),
                None,
                None,
            )
            .unwrap();
        let rt_a8 = reg
            .register_resource(
                make_tex(1007, ADRENO740_VA_START + 0x6030_0000, 128 * 128, PixelFormat::A8Unorm, ImageLayout::Linear, 128),
                None,
                None,
            )
            .unwrap();
        let ds_d16 = reg
            .register_resource(
                make_tex(1008, ADRENO740_VA_START + 0x6040_0000, d16_tiled.total_bo_bytes, PixelFormat::Depth16Unorm, ImageLayout::Tiled6_3, d16_tiled.pixel_pitch),
                None,
                None,
            )
            .unwrap();
        let staging = reg
            .register_resource(
                make_buffer_desc(1009, ADRENO740_VA_START + 0x6050_0000, 65536, 7, CoherencyMode::HostImportExplicitMaint),
                None,
                None,
            )
            .unwrap();
        cache.mark_cpu_written(staging);

        let mut plan = CommandPlan::new(1000, BackendKind::XnuAdreno, 0, flags_all);
        plan.blit_copy_buffer_to_texture(staging, 0, 256, rt_rg16f, 0, 128, 128, ubwc_rg16f.pixel_pitch, 0, 0, 64, 32)
            .unwrap();
        plan.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![
                    RenderPassAttachment {
                        texture: rt_rg16u,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [1, 2, 0, 0],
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
        let pso = RenderPipelineState {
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
            fs_full_regs: 4,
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
        plan.bind_render_pipeline(pso).unwrap();
        plan.set_graphics_bindless(0, bl_vs).unwrap();
        plan.set_graphics_bindless(1, bl_fs).unwrap();
        plan.set_depth_bias(
            2.0,
            1.5,
            0.01,
            true,
            native_metal_schema::depth_bias_flags::POLY_OFFSET_EN
                | native_metal_schema::depth_bias_flags::APPLY_CLIP_MODE,
        )
        .unwrap();
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan.end_render_pass().unwrap();
        plan.blit_copy_texture_to_buffer(rt_rg16f, 0, 128, 128, ubwc_rg16f.pixel_pitch, 0, 0, 64, 32, staging, 0, 256)
            .unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert!(validate_command_batch(&frozen.batch_bytes, 7).is_ok());
        assert_eq!(frozen.telemetry.gmem_pass_count, 1);
        assert_eq!(frozen.telemetry.sysmem_pass_count, 0);
        assert_eq!(frozen.telemetry.ubwc_pass_count, 1);
        assert_eq!(frozen.telemetry.cache_clean_calls, 1);
        assert_eq!(frozen.telemetry.cache_clean_bytes, 65536);

        // #237.1 regression: 16B SS6_INDIRECT bound check when num_workgroups_constid != 0xFC
        let ind_4k = reg
            .register_resource(
                make_buffer_desc(1010, ADRENO740_VA_START + 0x6060_0000, 4096, 7, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let mut p_237_1 = CommandPlan::new(1001, BackendKind::XnuAdreno, 0, flags_all);
        p_237_1.dispatch_compute_indirect(ind_4k, 4084, [8, 1, 1], 16, None, vec![], vec![]).unwrap();
        assert!(matches!(
            p_237_1.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::BoundsOverflow))
        ));

        // #237.4 regression: 64-bit event_val > u32::MAX with gpu_poll=true rejected honestly!
        let mut p_237_4 = CommandPlan::new(1002, BackendKind::XnuAdreno, 0, flags_all);
        p_237_4.wait_event(Some(ind_4k), 0, 1u64 << 32, true).unwrap();
        assert!(matches!(
            p_237_4.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
        ));
    }

    #[test]
    fn phase5a_legal_gmem_pass_fusion_and_strict_hazard_negatives() {
        use native_metal_schema::{
            BlendFactor, BlendOp, CommandOpcode, CompareFunc, CullMode, LoadAction,
            NmCommandBatchHeader, NmCommandRecord, PrimitiveType, RenderMode, StoreAction,
        };
        let mut reg = ResourceRegistry::new(11, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let flags_all = batch_flags::RELEASE_NO_SAMPLING
            | batch_flags::ALLOW_GMEM_BINNING
            | batch_flags::ALLOW_UBWC;

        let vs = reg
            .register_resource(
                make_buffer_desc(2001, ADRENO740_VA_START + 0x7000_0000, 4096, 11, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let fs = reg
            .register_resource(
                make_buffer_desc(2002, ADRENO740_VA_START + 0x7001_0000, 4096, 11, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let bl_pool = reg
            .register_resource(
                make_buffer_desc(2003, ADRENO740_VA_START + 0x7002_0000, 65536, 11, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let uav_buf = reg
            .register_resource(
                make_buffer_desc(2004, ADRENO740_VA_START + 0x7004_0000, 65536, 11, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let ev_buf = reg
            .register_resource(
                make_buffer_desc(2005, ADRENO740_VA_START + 0x7006_0000, 4096, 11, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();

        let make_gmem_tex = |id: u64, va: u64, w: u32, h: u32, fmt: PixelFormat, layout: ImageLayout, stride: u32, sz: u64| {
            NmResourceDescriptor {
                token: NmResourceToken {
                    id,
                    generation: 1,
                    kind: ResourceKind::Texture2D as u16,
                    flags: 0,
                },
                gpu_addr: NmGpuAddress {
                    va,
                    address_space_generation: 11,
                    size_bytes: sz,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::OwnedCoherent as u32,
                    cpu_access_mask: 0,
                    gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                    capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND
                        | visibility_flags::UBWC_APPROVED_BY_BACKEND,
                },
                layout: layout as u16,
                pixel_format: fmt as u16,
                width: w,
                height: h,
                stride_bytes: stride,
            }
        };

        let rt_ubwc = compute_ubwc4_layout(1024, 768, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let ds_t63 = compute_tiled63_layout(1024, 768, PixelFormat::Depth32Float as u16, 1, 1).unwrap();
        let rt = reg
            .register_resource(
                make_gmem_tex(2010, ADRENO740_VA_START + 0x7100_0000, 1024, 768, PixelFormat::Bgra8Unorm, ImageLayout::Ubwc4, rt_ubwc.pixel_pitch, rt_ubwc.total_bo_bytes),
                None,
                None,
            )
            .unwrap();
        let rt_copy = reg
            .register_resource(
                make_gmem_tex(2011, ADRENO740_VA_START + 0x7200_0000, 1024, 768, PixelFormat::Bgra8Unorm, ImageLayout::Ubwc4, rt_ubwc.pixel_pitch, rt_ubwc.total_bo_bytes),
                None,
                None,
            )
            .unwrap();
        let ds = reg
            .register_resource(
                make_gmem_tex(2012, ADRENO740_VA_START + 0x7300_0000, 1024, 768, PixelFormat::Depth32Float, ImageLayout::Tiled6_3, ds_t63.pixel_pitch, ds_t63.total_bo_bytes),
                None,
                None,
            )
            .unwrap();
        // MSAA 4x target + 1x resolve target
        let msaa_rt = reg
            .register_resource(
                make_gmem_tex(2013, ADRENO740_VA_START + 0x7400_0000, 256, 256, PixelFormat::Bgra8Unorm, ImageLayout::Linear, 256 * 4 * 4, 256 * 256 * 4 * 4),
                None,
                None,
            )
            .unwrap();
        let resolve_1x = reg
            .register_resource(
                make_gmem_tex(2014, ADRENO740_VA_START + 0x7500_0000, 256, 256, PixelFormat::Bgra8Unorm, ImageLayout::Linear, 256 * 4, 256 * 256 * 4),
                None,
                None,
            )
            .unwrap();

        let pso = RenderPipelineState {
            vs_shader: vs,
            vs_offset: 0,
            vs_constlen_vec4s: 8,
            vs_instrlen: 4,
            vs_full_regs: 4,
            vs_half_regs: 0,
            vs_branchstack: 2,
            vs_flags: 0,
            fs_shader: fs,
            fs_offset: 0,
            fs_constlen_vec4s: 4,
            fs_instrlen: 4,
            fs_full_regs: 4,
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
            mrt0_format: PixelFormat::Bgra8Unorm as u16,
            ps_output_regid: 0,
            ps_sysval_regs: 0,
        };

        let make_rp = |load: LoadAction, store: StoreAction, w: u32, h: u32| RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: rt,
                load_action: load,
                store_action: store,
                clear_value: [0, 0, 0, 1.0f32.to_bits()],
                resolve_texture: None,
            }],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: ds,
                load_action: load,
                store_action: store,
                clear_value: [1.0f32.to_bits(), 0, 0, 0],
                resolve_texture: None,
            }),
            render_width: w,
            render_height: h,
            sample_count: 1,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };

        let count_opcodes = |batch: &[u8], op: CommandOpcode| -> usize {
            let hdr: NmCommandBatchHeader = unsafe {
                core::ptr::read_unaligned(batch.as_ptr() as *const NmCommandBatchHeader)
            };
            let cmds_ptr = unsafe { batch.as_ptr().add(hdr.commands_offset as usize) as *const NmCommandRecord };
            let mut n = 0usize;
            for i in 0..(hdr.command_count as usize) {
                let rec = unsafe { core::ptr::read_unaligned(cmds_ptr.add(i)) };
                if rec.opcode == op as u16 {
                    n += 1;
                }
            }
            n
        };

        // 1. Positive: 3-pass WindowServer chain P1(Clear,Store) -> P2(Load,Store) -> P3(Load,Store)
        //    fuses into ONE GMEM pass with 2 fusions and inserts Metal default seam resets!
        {
            let mut plan = CommandPlan::new(2000, BackendKind::XnuAdreno, 0, flags_all);
            for (idx, load) in [LoadAction::Clear, LoadAction::Load, LoadAction::Load].into_iter().enumerate() {
                plan.begin_render_pass_with_desc(make_rp(load, StoreAction::Store, 1024, 768), true).unwrap();
                plan.bind_render_pipeline(pso).unwrap();
                if idx == 0 {
                    // Dirty non-default dynamic state in P1; fusion seam MUST reset before P2!
                    plan.set_depth_stencil_state(DepthStencilState {
                        depth_test_enable: true,
                        depth_write_enable: true,
                        depth_compare_func: CompareFunc::Less,
                        ..DepthStencilState::default()
                    }).unwrap();
                    plan.set_blend_color([0.25, 0.5, 0.75, 1.0]).unwrap();
                }
                plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan.end_render_pass().unwrap();
            }
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert!(validate_command_batch(&frozen.batch_bytes, 11).is_ok());
            assert_eq!(frozen.telemetry.gmem_pass_count, 1);
            assert_eq!(frozen.telemetry.sysmem_pass_count, 0);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 2);
            assert_eq!(count_opcodes(&frozen.batch_bytes, CommandOpcode::BeginPass), 1);
            assert_eq!(count_opcodes(&frozen.batch_bytes, CommandOpcode::EndPass), 1);
            assert_eq!(count_opcodes(&frozen.batch_bytes, CommandOpcode::DrawPrimitives), 3);
            // 2 fusion seams => 2 seam SetDepthBias + 2 seam SetFsPrefetch + >= 2 seam SetDepthStencilState!
            assert_eq!(count_opcodes(&frozen.batch_bytes, CommandOpcode::SetDepthBias), 2);
            assert_eq!(count_opcodes(&frozen.batch_bytes, CommandOpcode::SetFsPrefetch), 2);
            assert!(count_opcodes(&frozen.batch_bytes, CommandOpcode::SetDepthStencilState) >= 3);
        }

        // 2. Positive: MSAA 4x P1(Clear,Store) -> P2(Load,MultisampleResolve) fuses & preserves resolve!
        {
            let mut pso4 = pso;
            pso4.sample_count = 4;
            let mut plan = CommandPlan::new(2001, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_rt,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                        resolve_texture: None,
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 4,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            ).unwrap();
            plan.bind_render_pipeline(pso4).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            plan.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_rt,
                        load_action: LoadAction::Load,
                        store_action: StoreAction::MultisampleResolve,
                        clear_value: [0; 4],
                        resolve_texture: Some(resolve_1x),
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 4,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            ).unwrap();
            plan.bind_render_pipeline(pso4).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert!(validate_command_batch(&frozen.batch_bytes, 11).is_ok());
            assert_eq!(frozen.telemetry.gmem_pass_count, 1);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 1);
        }

        // 3. Negative 1: Intervening BlitCopyTexture read on target MUST NOT fuse!
        {
            let mut plan = CommandPlan::new(2002, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            plan.blit_copy_texture(rt, rt_copy, 1024, 768);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
        }

        // 4. Negative 2: Intervening cross-queue SignalEvent MUST NOT fuse!
        {
            let mut plan = CommandPlan::new(2003, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            plan.signal_event(Some(ev_buf), 0, 1).unwrap();
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
        }

        // 5. Negative 3: P2 reads P1's color target as bindless texture (self-feedback) MUST NOT fuse!
        {
            let mut plan = CommandPlan::new(2004, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.set_graphics_bindless_with_refs(1, bl_pool, vec![(rt, ACCESS_READ)]).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
            assert_eq!(frozen.telemetry.gmem_pass_count, 1);
            assert_eq!(frozen.telemetry.sysmem_pass_count, 1);
        }

        // 6. Negative 4: P2 LoadAction::Clear MUST NOT fuse (never drop a clear)!
        {
            let mut plan = CommandPlan::new(2005, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
        }

        // 7. Negative 5: P1 OR P2 shader UAV write (ACCESS_WRITE) MUST NOT fuse (RAW/WAW & WAR safety),
        //    AND multi-tile GMEM passes with UAV writes MUST auto-downgrade to Sysmem while single-tile
        //    GMEM passes with UAV writes stay GMEM without fusing!
        for uav_in_p2 in [false, true] {
            // 7a. Multi-tile (1024x768, 3 tiles): UAV-writing pass downgrades to Sysmem (no multi-tile replay!).
            let mut plan = CommandPlan::new(2006 + u64::from(uav_in_p2), BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            if !uav_in_p2 {
                plan.set_graphics_bindless_with_refs(1, bl_pool, vec![(uav_buf, ACCESS_WRITE)]).unwrap();
            } else {
                plan.set_graphics_bindless_with_refs(1, bl_pool, vec![(uav_buf, ACCESS_READ)]).unwrap();
            }
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            if uav_in_p2 {
                plan.set_graphics_bindless_with_refs(1, bl_pool, vec![(uav_buf, ACCESS_WRITE)]).unwrap();
            }
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 1);
            assert_eq!(frozen.telemetry.sysmem_pass_count, 1);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);

            // 7b. Single-tile (256x256, 1 tile): stays GMEM (safe on 1 tile), still refuses fusion!
            let mut plan_st = CommandPlan::new(2026 + u64::from(uav_in_p2), BackendKind::XnuAdreno, 0, flags_all);
            plan_st.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 256, 256), true).unwrap();
            plan_st.bind_render_pipeline(pso).unwrap();
            if !uav_in_p2 {
                plan_st.set_graphics_bindless_with_refs(1, bl_pool, vec![(uav_buf, ACCESS_WRITE)]).unwrap();
            } else {
                plan_st.set_graphics_bindless_with_refs(1, bl_pool, vec![(uav_buf, ACCESS_READ)]).unwrap();
            }
            plan_st.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan_st.end_render_pass().unwrap();

            plan_st.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 256, 256), true).unwrap();
            plan_st.bind_render_pipeline(pso).unwrap();
            if uav_in_p2 {
                plan_st.set_graphics_bindless_with_refs(1, bl_pool, vec![(uav_buf, ACCESS_WRITE)]).unwrap();
            }
            plan_st.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan_st.end_render_pass().unwrap();

            let frozen_st = plan_st.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen_st.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen_st.telemetry.sysmem_pass_count, 0);
            assert_eq!(frozen_st.telemetry.gmem_fused_pass_count, 0);
        }

        // 8. Negative 6: P1 reads P2's MSAA resolve target (cross-tile WAR) MUST NOT fuse!
        {
            let mut pso4 = pso;
            pso4.sample_count = 4;
            let mut plan = CommandPlan::new(2008, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_rt,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                        resolve_texture: None,
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 4,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            ).unwrap();
            plan.bind_render_pipeline(pso4).unwrap();
            plan.set_graphics_bindless_with_refs(1, bl_pool, vec![(resolve_1x, ACCESS_READ)]).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            plan.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_rt,
                        load_action: LoadAction::Load,
                        store_action: StoreAction::MultisampleResolve,
                        clear_value: [0; 4],
                        resolve_texture: Some(resolve_1x),
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 4,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            ).unwrap();
            plan.bind_render_pipeline(pso4).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
        }

        // 9. Negative 7: Mismatched render dimensions MUST NOT fuse!
        {
            let mut plan = CommandPlan::new(2009, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 512, 512), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
        }

        // 10. #250.1 regression: High-tile sheng 3048x2032 MSAA 4x RGBA16F + Depth32F MUST decline
        //     fusion when tile-multiplied IB dwords would exceed max_ib_dwords (16384 default),
        //     keeping BOTH passes cleanly in GMEM instead of overflowing emitter IB capacity!
        {
            let msaa3k_w = 3048u32;
            let msaa3k_h = 2032u32;
            let ds3k_t63 = compute_tiled63_layout(msaa3k_w, msaa3k_h, PixelFormat::Depth32Float as u16, 4, 1).unwrap();
            let rt3k_t63 = compute_tiled63_layout(msaa3k_w, msaa3k_h, PixelFormat::Rgba16Float as u16, 4, 1).unwrap();
            let rt3k = reg
                .register_resource(
                    make_gmem_tex(2020, ADRENO740_VA_START + 0x8000_0000, msaa3k_w, msaa3k_h, PixelFormat::Rgba16Float, ImageLayout::Tiled6_3, rt3k_t63.pixel_pitch, rt3k_t63.total_bo_bytes),
                    None,
                    None,
                )
                .unwrap();
            let ds3k = reg
                .register_resource(
                    make_gmem_tex(2021, ADRENO740_VA_START + 0x9000_0000, msaa3k_w, msaa3k_h, PixelFormat::Depth32Float, ImageLayout::Tiled6_3, ds3k_t63.pixel_pitch, ds3k_t63.total_bo_bytes),
                    None,
                    None,
                )
                .unwrap();
            let mut pso4 = pso;
            pso4.sample_count = 4;
            pso4.mrt0_format = PixelFormat::Rgba16Float as u16;
            let make_3k_rp = |load: LoadAction| RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt3k,
                    load_action: load,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                    resolve_texture: None,
                }],
                depth_stencil_attachment: Some(RenderPassAttachment {
                    texture: ds3k,
                    load_action: load,
                    store_action: StoreAction::Store,
                    clear_value: [1.0f32.to_bits(), 0, 0, 0],
                    resolve_texture: None,
                }),
                render_width: msaa3k_w,
                render_height: msaa3k_h,
                sample_count: 4,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0,
                stencil_flags: 0,
            };
            let mut plan = CommandPlan::new(2010, BackendKind::XnuAdreno, 0, flags_all);
            for load in [LoadAction::Clear, LoadAction::Load] {
                plan.begin_render_pass_with_desc(make_3k_rp(load), true).unwrap();
                plan.bind_render_pipeline(pso4).unwrap();
                plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan.end_render_pass().unwrap();
            }
            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.sysmem_pass_count, 0);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);

            // Also verify explicit tight set_ib_limits declines fusion on 1024x768!
            let mut plan_tight = CommandPlan::new(2011, BackendKind::XnuAdreno, 0, flags_all);
            plan_tight.set_ib_limits(1500, 256, 1024);
            for load in [LoadAction::Clear, LoadAction::Load] {
                plan_tight.begin_render_pass_with_desc(make_rp(load, StoreAction::Store, 1024, 768), true).unwrap();
                plan_tight.bind_render_pipeline(pso).unwrap();
                plan_tight.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan_tight.end_render_pass().unwrap();
            }
            let frozen_tight = plan_tight.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen_tight.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen_tight.telemetry.gmem_fused_pass_count, 0);
        }

        // 11. #250.2 regression: per-pass useResource:/useHeap: declarations catch UAV writes (P1/P2),
        //     argument-buffer attachment self-feedback reads, and MSAA resolve-buffer WAR hazards!
        {
            // 11a: use_resource(uav_buf, ACCESS_READ | ACCESS_WRITE) in P1 OR P2 blocks fusion,
            //      and downgrades multi-tile GMEM (1024x768) to Sysmem while keeping single-tile (256x256) in GMEM!
            for write_in_p2 in [false, true] {
                let mut plan = CommandPlan::new(2012 + u64::from(write_in_p2), BackendKind::XnuAdreno, 0, flags_all);
                plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
                if !write_in_p2 {
                    plan.use_resource(uav_buf, ACCESS_READ | ACCESS_WRITE);
                } else {
                    plan.use_resource(uav_buf, ACCESS_READ);
                }
                plan.bind_render_pipeline(pso).unwrap();
                plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan.end_render_pass().unwrap();

                plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
                if write_in_p2 {
                    plan.use_resource(uav_buf, ACCESS_READ | ACCESS_WRITE);
                }
                plan.bind_render_pipeline(pso).unwrap();
                plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan.end_render_pass().unwrap();

                let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
                assert_eq!(frozen.telemetry.gmem_pass_count, 1);
                assert_eq!(frozen.telemetry.sysmem_pass_count, 1);
                assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);

                let mut plan_st = CommandPlan::new(2032 + u64::from(write_in_p2), BackendKind::XnuAdreno, 0, flags_all);
                plan_st.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 256, 256), true).unwrap();
                if !write_in_p2 {
                    plan_st.use_resource(uav_buf, ACCESS_READ | ACCESS_WRITE);
                } else {
                    plan_st.use_resource(uav_buf, ACCESS_READ);
                }
                plan_st.bind_render_pipeline(pso).unwrap();
                plan_st.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan_st.end_render_pass().unwrap();

                plan_st.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 256, 256), true).unwrap();
                if write_in_p2 {
                    plan_st.use_resource(uav_buf, ACCESS_READ | ACCESS_WRITE);
                }
                plan_st.bind_render_pipeline(pso).unwrap();
                plan_st.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
                plan_st.end_render_pass().unwrap();

                let frozen_st = plan_st.freeze_to_batch(&reg, &mut cache, 1).unwrap();
                assert_eq!(frozen_st.telemetry.gmem_pass_count, 2);
                assert_eq!(frozen_st.telemetry.sysmem_pass_count, 0);
                assert_eq!(frozen_st.telemetry.gmem_fused_pass_count, 0);
            }

            // 11b: P2 use_resource(rt, ACCESS_READ) catches argument-buffer self-feedback!
            let mut plan_fb = CommandPlan::new(2014, BackendKind::XnuAdreno, 0, flags_all);
            plan_fb.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan_fb.bind_render_pipeline(pso).unwrap();
            plan_fb.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan_fb.end_render_pass().unwrap();
            plan_fb.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
            plan_fb.use_resource(rt, ACCESS_READ);
            plan_fb.bind_render_pipeline(pso).unwrap();
            plan_fb.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan_fb.end_render_pass().unwrap();
            let frozen_fb = plan_fb.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen_fb.telemetry.gmem_fused_pass_count, 0);
            assert_eq!(frozen_fb.telemetry.gmem_pass_count, 1);
            assert_eq!(frozen_fb.telemetry.sysmem_pass_count, 1);

            // 11c: P1 use_resource(resolve_1x, ACCESS_READ) + P2 resolve -> resolve_1x blocks fusion (WAR)!
            let mut pso4 = pso;
            pso4.sample_count = 4;
            let mut plan_rwar = CommandPlan::new(2015, BackendKind::XnuAdreno, 0, flags_all);
            plan_rwar.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_rt,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                        resolve_texture: None,
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 4,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            ).unwrap();
            plan_rwar.use_resource(resolve_1x, ACCESS_READ);
            plan_rwar.bind_render_pipeline(pso4).unwrap();
            plan_rwar.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan_rwar.end_render_pass().unwrap();
            plan_rwar.begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: msaa_rt,
                        load_action: LoadAction::Load,
                        store_action: StoreAction::MultisampleResolve,
                        clear_value: [0; 4],
                        resolve_texture: Some(resolve_1x),
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 4,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                true,
            ).unwrap();
            plan_rwar.bind_render_pipeline(pso4).unwrap();
            plan_rwar.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan_rwar.end_render_pass().unwrap();
            let frozen_rwar = plan_rwar.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen_rwar.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen_rwar.telemetry.gmem_fused_pass_count, 0);
        }

        // 12. #250.3A regression: Multi-viewport P1 (SetViewportsScissors count > 1) MUST NOT fuse into P2!
        {
            let mut plan = CommandPlan::new(2016, BackendKind::XnuAdreno, 0, flags_all);
            plan.begin_render_pass_with_desc(make_rp(LoadAction::Clear, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            let vp0 = ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 512.0, height: 768.0, znear: 0.0, zfar: 1.0 };
            let vp1 = ViewportRect { origin_x: 512.0, origin_y: 0.0, width: 512.0, height: 768.0, znear: 0.0, zfar: 1.0 };
            let sc0 = ScissorRect { x: 0, y: 0, width: 512, height: 768 };
            let sc1 = ScissorRect { x: 512, y: 0, width: 512, height: 768 };
            plan.set_viewports_and_scissors(vec![(vp0, sc0, 0), (vp1, sc1, 1)]).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            plan.begin_render_pass_with_desc(make_rp(LoadAction::Load, StoreAction::Store, 1024, 768), true).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();

            let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
            assert_eq!(frozen.telemetry.gmem_pass_count, 2);
            assert_eq!(frozen.telemetry.gmem_fused_pass_count, 0);
        }
    }

    #[test]
    fn audit_v6_pass_c1_regressions() {
        use crate::resource::ResourceLeaseSet;
        use native_metal_schema::{LoadAction, RenderMode, StoreAction};
        let as_gen = 77u64;
        let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        // 1. C1-P0.1: Undersized Sysmem linear color attachment BO MUST fail with BoundsOverflow!
        let small_rt = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9001,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x10000,
                        address_space_generation: as_gen,
                        size_bytes: 4096, // way smaller than 256*256*4!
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
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: 1024,
                },
                None,
                None,
            )
            .unwrap();
        let mut bad_plan = CommandPlan::new(9001, BackendKind::XnuAdreno, 0, 0);
        bad_plan
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: small_rt,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 1,
                    render_mode: RenderMode::Sysmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                false,
            )
            .unwrap();
        bad_plan.end_render_pass().unwrap();
        assert!(matches!(
            bad_plan.freeze_to_batch(&reg, &mut cache, 1),
            Err(PlanError::Emit(EmitStatus::BoundsOverflow))
        ));

        // 2. C1-P0.3: ResourceLeaseSet keys by (id, generation) so same-id generation reuse cannot alias!
        let mut leases = ResourceLeaseSet::default();
        let tok_g1 = NmResourceToken {
            id: 42,
            generation: 1,
            kind: ResourceKind::Buffer as u16,
            flags: 0,
        };
        let tok_g2 = NmResourceToken {
            id: 42,
            generation: 2,
            kind: ResourceKind::Buffer as u16,
            flags: 0,
        };
        leases.add(tok_g1, ACCESS_READ);
        leases.add(tok_g2, ACCESS_WRITE);
        assert_eq!(leases.len(), 2);

        // 3. C1-P0.4: explicit_barrier emits NM_CMD_BARRIER with flush/invalidate flags cleanly!
        let ok_rt = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9002,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x200000,
                        address_space_generation: as_gen,
                        size_bytes: 256 * 256 * 4,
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
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: 1024,
                },
                None,
                None,
            )
            .unwrap();
        let mut bplan = CommandPlan::new(9002, BackendKind::XnuAdreno, 0, 0);
        bplan
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: ok_rt,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 1,
                    render_mode: RenderMode::Sysmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                false,
            )
            .unwrap();
        bplan.explicit_barrier(true, true);
        bplan.end_render_pass().unwrap();
        let frozen_b = bplan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert!(validate_command_batch(&frozen_b.batch_bytes, as_gen).is_ok());
    }

    #[test]
    fn stage_b_run8_stencil8_and_persistent_d32s8_plan_and_gmem_fusion() {
        use native_metal_schema::{attachment_flags, LoadAction, RenderMode, StoreAction};
        let as_gen = 808u64;
        let mut reg = ResourceRegistry::new(as_gen, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        // 1. Standalone TILE6_3 Stencil8 (253) layout + GMEM LOAD/STORE + SYSMEM CLEAR/STORE.
        let s8_layout = crate::layout::compute_tiled63_layout(256, 256, PixelFormat::Stencil8 as u16, 1, 1)
            .expect("TILE6_3 Stencil8 layout must succeed");
        assert_eq!(s8_layout.cpp, 1);
        assert!(s8_layout.total_bo_bytes >= 256 * 256);

        let rt = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9801,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x1000000,
                        address_space_generation: as_gen,
                        size_bytes: 256 * 256 * 4,
                        align_bytes: 4096,
                        flags: 0,
                    },
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 3,
                        gpu_access_mask: 3,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                    layout: ImageLayout::Linear as u16,
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: 1024,
                },
                None,
                None,
            )
            .unwrap();
        let s8_tex = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9802,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x1200000,
                        address_space_generation: as_gen,
                        size_bytes: s8_layout.total_bo_bytes,
                        align_bytes: 4096,
                        flags: 0,
                    },
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 3,
                        gpu_access_mask: 3,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                    layout: ImageLayout::Tiled6_3 as u16,
                    pixel_format: PixelFormat::Stencil8 as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: s8_layout.pixel_pitch,
                },
                None,
                None,
            )
            .unwrap();

        let s_clear_store = attachment_flags::HAS_STENCIL_ACTIONS
            | ((LoadAction::Clear as u32) << attachment_flags::STENCIL_LOAD_SHIFT)
            | ((StoreAction::Store as u32) << attachment_flags::STENCIL_STORE_SHIFT);
        let s_load_store = attachment_flags::HAS_STENCIL_ACTIONS
            | ((LoadAction::Load as u32) << attachment_flags::STENCIL_LOAD_SHIFT)
            | ((StoreAction::Store as u32) << attachment_flags::STENCIL_STORE_SHIFT);

        // GMEM stencil-only + color pass fusion (CLEAR+STORE -> LOAD+STORE)!
        let mut plan = CommandPlan::new(9801, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
        plan.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: Some(RenderPassAttachment {
                    texture: s8_tex,
                    resolve_texture: None,
                    load_action: LoadAction::DontCare,
                    store_action: StoreAction::DontCare,
                    clear_value: [0; 4],
                }),
                render_width: 256,
                render_height: 256,
                sample_count: 1,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0,
                stencil_flags: s_clear_store,
            },
            false,
        )
        .unwrap();
        plan.end_render_pass().unwrap();
        plan.begin_render_pass_with_desc(
            RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt,
                    resolve_texture: None,
                    load_action: LoadAction::Load,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: Some(RenderPassAttachment {
                    texture: s8_tex,
                    resolve_texture: None,
                    load_action: LoadAction::DontCare,
                    store_action: StoreAction::DontCare,
                    clear_value: [0; 4],
                }),
                render_width: 256,
                render_height: 256,
                sample_count: 1,
                render_mode: RenderMode::Gmem,
                stencil_clear_value: 0,
                stencil_flags: s_load_store,
            },
            false,
        )
        .unwrap();
        plan.end_render_pass().unwrap();
        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert!(validate_command_batch(&frozen.batch_bytes, as_gen).is_ok());
        assert_eq!(frozen.telemetry.gmem_pass_count, 1);
        assert_eq!(frozen.telemetry.gmem_fused_pass_count, 1);

        // 2. Persistent 2-plane TILE6_3 Depth32FloatStencil8 (260) in BOTH GMEM and SYSMEM!
        let d32s8_layout = crate::layout::compute_tiled63_layout(
            256,
            256,
            PixelFormat::Depth32FloatStencil8 as u16,
            1,
            1,
        )
        .expect("TILE6_3 D32S8 layout must succeed");
        let d32_only =
            crate::layout::compute_tiled63_layout(256, 256, PixelFormat::Depth32Float as u16, 1, 1)
                .unwrap();
        assert!(d32s8_layout.total_bo_bytes > d32_only.total_bo_bytes);

        let d32s8_tex = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9803,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x1400000,
                        address_space_generation: as_gen,
                        size_bytes: d32s8_layout.total_bo_bytes,
                        align_bytes: 4096,
                        flags: 0,
                    },
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 3,
                        gpu_access_mask: 3,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                    layout: ImageLayout::Tiled6_3 as u16,
                    pixel_format: PixelFormat::Depth32FloatStencil8 as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: d32s8_layout.pixel_pitch,
                },
                None,
                None,
            )
            .unwrap();
        for mode in [RenderMode::Gmem, RenderMode::Sysmem] {
            let mut dplan = CommandPlan::new(
                9802,
                BackendKind::XnuAdreno,
                0,
                if mode == RenderMode::Gmem { batch_flags::ALLOW_GMEM_BINNING } else { 0 },
            );
            dplan
                .begin_render_pass_with_desc(
                    RenderPassDescriptor {
                        color_attachments: vec![RenderPassAttachment {
                            texture: rt,
                            resolve_texture: None,
                            load_action: LoadAction::Clear,
                            store_action: StoreAction::Store,
                            clear_value: [0; 4],
                        }],
                        depth_stencil_attachment: Some(RenderPassAttachment {
                            texture: d32s8_tex,
                            resolve_texture: None,
                            load_action: LoadAction::Load,
                            store_action: StoreAction::Store,
                            clear_value: [0x3F80_0000, 0, 0, 0],
                        }),
                        render_width: 256,
                        render_height: 256,
                        sample_count: 1,
                        render_mode: mode,
                        stencil_clear_value: 0x5A,
                        stencil_flags: s_load_store,
                    },
                    false,
                )
                .unwrap();
            dplan.end_render_pass().unwrap();
            let f = dplan.freeze_to_batch(&reg, &mut cache, 2).unwrap();
            assert!(validate_command_batch(&f.batch_bytes, as_gen).is_ok());
        }

        // Stage B Run #9: mid-pass explicit_barrier inside a GMEM pass forces SYSMEM downgrade
        // so CCU flushes to DDR before TPL1 reads (memoryBarrierWithScope: / textureBarrier / FB-fetch).
        let mut bar_plan = CommandPlan::new(
            9803,
            BackendKind::XnuAdreno,
            0,
            batch_flags::ALLOW_GMEM_BINNING,
        );
        bar_plan
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: rt,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: None,
                    render_width: 256,
                    render_height: 256,
                    sample_count: 1,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                false,
            )
            .unwrap();
        bar_plan.explicit_barrier(true, true);
        bar_plan.end_render_pass().unwrap();
        let frozen_bar = bar_plan.freeze_to_batch(&reg, &mut cache, 3).unwrap();
        assert!(validate_command_batch(&frozen_bar.batch_bytes, as_gen).is_ok());
        assert_eq!(
            frozen_bar.telemetry.gmem_pass_count, 0,
            "mid-pass explicit_barrier must downgrade GMEM pass to SYSMEM"
        );

        // Stage B Run #9 #412: mid-pass explicit_barrier with a Linear transient depth attachment
        // MUST stay GMEM (Sysmem rejects Linear depth with NM_EMIT_ERR_UNSUPPORTED_FEATURE)!
        let lin_depth = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9804,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x1600000,
                        address_space_generation: as_gen,
                        size_bytes: 256 * 256 * 4,
                        align_bytes: 4096,
                        flags: 0,
                    },
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 3,
                        gpu_access_mask: 3,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                    layout: ImageLayout::Linear as u16,
                    pixel_format: PixelFormat::Depth32Float as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: 1024,
                },
                None,
                None,
            )
            .unwrap();
        let mut bar_lin_depth = CommandPlan::new(
            9804,
            BackendKind::XnuAdreno,
            0,
            batch_flags::ALLOW_GMEM_BINNING,
        );
        bar_lin_depth
            .begin_render_pass_with_desc(
                RenderPassDescriptor {
                    color_attachments: vec![RenderPassAttachment {
                        texture: rt,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::Store,
                        clear_value: [0; 4],
                    }],
                    depth_stencil_attachment: Some(RenderPassAttachment {
                        texture: lin_depth,
                        resolve_texture: None,
                        load_action: LoadAction::Clear,
                        store_action: StoreAction::DontCare,
                        clear_value: [0x3F80_0000, 0, 0, 0],
                    }),
                    render_width: 256,
                    render_height: 256,
                    sample_count: 1,
                    render_mode: RenderMode::Gmem,
                    stencil_clear_value: 0,
                    stencil_flags: 0,
                },
                false,
            )
            .unwrap();
        bar_lin_depth.explicit_barrier(true, true);
        bar_lin_depth.end_render_pass().unwrap();
        let frozen_lin_depth = bar_lin_depth.freeze_to_batch(&reg, &mut cache, 4).unwrap();
        assert!(validate_command_batch(&frozen_lin_depth.batch_bytes, as_gen).is_ok());
        assert_eq!(
            frozen_lin_depth.telemetry.gmem_pass_count, 1,
            "mid-pass barrier with Linear depth must stay GMEM instead of downgrading to illegal Sysmem"
        );

        // Phase 5 120 Hz (`import ro`): reject any GPU ACCESS_WRITE lease targeting a
        // GPU-read-only resource (gpu_access_mask == ACCESS_READ) BEFORE PM4 emission, while
        // permitting GPU ACCESS_READ leases cleanly!
        let ro_tex = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9805,
                        generation: 1,
                        kind: ResourceKind::ExternalIoSurface as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x1800000,
                        address_space_generation: as_gen,
                        size_bytes: 256 * 256 * 4,
                        align_bytes: 4096,
                        flags: 0,
                    },
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 3,
                        gpu_access_mask: ACCESS_READ,
                        capability_flags: visibility_flags::EXTERNAL_SHARED,
                    },
                    layout: ImageLayout::Linear as u16,
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: 1024,
                },
                None,
                None,
            )
            .unwrap();
        let mut bad_ro_write = CommandPlan::new(9805, BackendKind::XnuAdreno, 0, 0);
        bad_ro_write.blit_copy_texture(rt, ro_tex, 256, 256);
        assert!(
            bad_ro_write.freeze_to_batch(&reg, &mut cache, 5).is_err(),
            "GPU write to a read-only resource must be rejected before PM4 emission"
        );
        let mut ok_ro_read = CommandPlan::new(9806, BackendKind::XnuAdreno, 0, 0);
        ok_ro_read.blit_copy_texture(ro_tex, rt, 256, 256);
        let frozen_ro_read = ok_ro_read.freeze_to_batch(&reg, &mut cache, 6).unwrap();
        assert!(validate_command_batch(&frozen_ro_read.batch_bytes, as_gen).is_ok());
    }

    #[test]
    fn phase5_arena_bindless_offset_and_vbo_clamp() {
        use native_metal_schema::{
            CommandOpcode, LoadAction, NmCommandRecord, NmRelocEntry, NmVertexInputPayload,
            VertexFormat,
        };

        let mut reg = ResourceRegistry::new(77, MemoryLimits::default());
        let as_gen = reg.address_space_generation();
        let mut cache = CacheOwnershipTracker::default();

        let rt = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9901,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x2000000,
                        address_space_generation: as_gen,
                        size_bytes: 256 * 256 * 4,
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
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    width: 256,
                    height: 256,
                    stride_bytes: 1024,
                },
                None,
                None,
            )
            .unwrap();
        let desc_arena = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9902,
                        generation: 1,
                        kind: ResourceKind::DescriptorPool as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x2200000,
                        address_space_generation: as_gen,
                        size_bytes: 1024 * 1024,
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
                    width: 1024 * 1024,
                    height: 1,
                    stride_bytes: 1024 * 1024,
                },
                None,
                None,
            )
            .unwrap();
        let data_arena = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 9903,
                        generation: 1,
                        kind: ResourceKind::Buffer as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x2400000,
                        address_space_generation: as_gen,
                        size_bytes: 256 * 1024,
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
                    width: 256 * 1024,
                    height: 1,
                    stride_bytes: 256 * 1024,
                },
                None,
                None,
            )
            .unwrap();

        // 1. Valid non-zero 4K desc arena offsets (graphics + compute) & clamped VBO slice!
        let mut plan = CommandPlan::new(9910, BackendKind::XnuAdreno, 0, 0);
        plan.set_compute_bindless_at(0, desc_arena, 81920, 81920, vec![(data_arena, ACCESS_READ)])
            .unwrap();
        let rp = RenderPassDescriptor::sysmem_single_color(rt, 256, 256, LoadAction::Clear, [0; 4]);
        plan.begin_render_pass_with_desc(rp, true).unwrap();
        plan.set_vertex_buffers_with_sizes(
            vec![VertexBufferBindingSpec {
                buffer: data_arena,
                offset: 64,
                stride: 16,
                per_instance: false,
            }],
            vec![128],
            vec![VertexAttributeSpec {
                buffer_index: 0,
                offset: 0,
                format: VertexFormat::Float4,
                dst_regid: 0,
            }],
        )
        .unwrap();
        plan.set_graphics_bindless_at(0, desc_arena, 16384, 16384, vec![(data_arena, ACCESS_READ)])
            .unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let hdr = validate_command_batch(&frozen.batch_bytes, as_gen).unwrap();
        let bytes = &frozen.batch_bytes;
        let cmds: &[NmCommandRecord] = unsafe {
            core::slice::from_raw_parts(
                bytes.as_ptr().add(hdr.commands_offset as usize).cast(),
                hdr.command_count as usize,
            )
        };
        let relocs: &[NmRelocEntry] = unsafe {
            core::slice::from_raw_parts(
                bytes.as_ptr().add(hdr.relocs_offset as usize).cast(),
                hdr.reloc_count as usize,
            )
        };
        let payload = &bytes[hdr.payload_offset as usize..(hdr.payload_offset + hdr.payload_bytes) as usize];
        let desc_va = ADRENO740_VA_START + 0x2200000;
        let data_va = ADRENO740_VA_START + 0x2400000;

        let mut saw_cs_bl = false;
        let mut saw_gfx_bl = false;
        let mut saw_vbo = false;
        for (ci, cmd) in cmds.iter().enumerate() {
            if cmd.opcode == CommandOpcode::SetComputeBindless as u16 {
                assert_eq!(cmd.inline_args[1], desc_va + 81920);
                assert!(relocs.iter().any(|r| {
                    r.command_index == ci as u32
                        && r.offset_in_resource == 81920
                        && r.expected_va == desc_va + 81920
                }));
                saw_cs_bl = true;
            } else if cmd.opcode == CommandOpcode::SetGraphicsBindless as u16 {
                assert_eq!(cmd.inline_args[1], desc_va + 16384);
                assert!(relocs.iter().any(|r| {
                    r.command_index == ci as u32
                        && r.offset_in_resource == 16384
                        && r.expected_va == desc_va + 16384
                }));
                saw_gfx_bl = true;
            } else if cmd.opcode == CommandOpcode::SetVertexBuffers as u16 {
                let start = cmd.payload_offset as usize;
                let end = start + cmd.payload_bytes as usize;
                let mut pl = NmVertexInputPayload::default();
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        payload[start..end].as_ptr(),
                        (&mut pl as *mut NmVertexInputPayload).cast::<u8>(),
                        core::mem::size_of::<NmVertexInputPayload>(),
                    );
                }
                assert_eq!(pl.bindings[0].va, data_va + 64);
                assert_eq!(pl.bindings[0].size_bytes, 128);
                saw_vbo = true;
            }
        }
        assert!(saw_cs_bl && saw_gfx_bl && saw_vbo);

        // 2. Accept 64B-aligned bindless slice (Adreno 740 hardware granularity), reject 32B.
        let mut ok_64 = CommandPlan::new(9910, BackendKind::XnuAdreno, 0, 0);
        assert!(ok_64
            .set_compute_bindless_at(0, desc_arena, 64, 256, vec![])
            .is_ok());
        assert!(ok_64.freeze_to_batch(&reg, &mut cache, 2).is_ok());

        let mut bad_align = CommandPlan::new(9911, BackendKind::XnuAdreno, 0, 0);
        assert!(bad_align
            .set_compute_bindless_at(0, desc_arena, 32, 256, vec![])
            .is_err());

        // 3. Reject tiny (<16 KiB) or out-of-bounds bindless slice.
        let mut tiny_slice = CommandPlan::new(99120, BackendKind::XnuAdreno, 0, 0);
        assert!(tiny_slice
            .set_compute_bindless_at(0, desc_arena, 1024 * 1024 - 4096, 1, vec![])
            .is_err());

        let mut bad_slice = CommandPlan::new(9912, BackendKind::XnuAdreno, 0, 0);
        bad_slice
            .set_compute_bindless_at(0, desc_arena, 1024 * 1024 - 4096, 16384, vec![])
            .unwrap();
        assert!(bad_slice.freeze_to_batch(&reg, &mut cache, 2).is_err());

        // 4. Reject explicit zero-length or out-of-bounds VBO size.
        let mut zero_vbo = CommandPlan::new(99130, BackendKind::XnuAdreno, 0, 0);
        let rp_zero = RenderPassDescriptor::sysmem_single_color(rt, 256, 256, LoadAction::Clear, [0; 4]);
        zero_vbo.begin_render_pass_with_desc(rp_zero, true).unwrap();
        zero_vbo
            .set_vertex_buffers_with_sizes(
                vec![VertexBufferBindingSpec {
                    buffer: data_arena,
                    offset: 64,
                    stride: 16,
                    per_instance: false,
                }],
                vec![0],
                vec![VertexAttributeSpec {
                    buffer_index: 0,
                    offset: 0,
                    format: VertexFormat::Float4,
                    dst_regid: 0,
                }],
            )
            .unwrap();
        zero_vbo.end_render_pass().unwrap();
        assert!(zero_vbo.freeze_to_batch(&reg, &mut cache, 3).is_err());

        let mut bad_vbo = CommandPlan::new(9913, BackendKind::XnuAdreno, 0, 0);
        let rp2 = RenderPassDescriptor::sysmem_single_color(rt, 256, 256, LoadAction::Clear, [0; 4]);
        bad_vbo.begin_render_pass_with_desc(rp2, true).unwrap();
        bad_vbo
            .set_vertex_buffers_with_sizes(
                vec![VertexBufferBindingSpec {
                    buffer: data_arena,
                    offset: 64,
                    stride: 16,
                    per_instance: false,
                }],
                vec![256 * 1024],
                vec![VertexAttributeSpec {
                    buffer_index: 0,
                    offset: 0,
                    format: VertexFormat::Float4,
                    dst_regid: 0,
                }],
            )
            .unwrap();
        bad_vbo.end_render_pass().unwrap();
        assert!(bad_vbo.freeze_to_batch(&reg, &mut cache, 4).is_err());
    }

    #[test]
    fn phase5_o1_hazard_tracker_oracle_equivalence_and_10k_stress() {
        use std::time::Instant;

        // Reference brute-force oracle matching the original linear-scan HazardTracker semantics.
        struct OracleHazardTracker {
            history: Vec<(NmResourceToken, u32, u32)>,
        }
        impl OracleHazardTracker {
            fn new() -> Self {
                Self { history: Vec::new() }
            }
            fn clear(&mut self) {
                self.history.clear();
            }
            fn record_access(
                &mut self,
                reg: &ResourceRegistry,
                token: NmResourceToken,
                stage_mask: u32,
                access_mask: u32,
            ) -> Option<BarrierRequirement> {
                let mut src_stages = 0u32;
                let mut flush_gpu_writes = false;
                let mut invalidate_gpu_reads = false;
                let cur_writes = (access_mask & ACCESS_WRITE) != 0;
                let cur_reads = (access_mask & (ACCESS_READ | ACCESS_EXEC)) != 0;
                for &(prev_tok, prev_stg, prev_acc) in &self.history {
                    if !reg.resources_alias(prev_tok, token) {
                        continue;
                    }
                    let prev_writes = (prev_acc & ACCESS_WRITE) != 0;
                    let prev_reads = (prev_acc & (ACCESS_READ | ACCESS_EXEC)) != 0;
                    if (prev_writes && (cur_reads || cur_writes)) || (prev_reads && cur_writes) {
                        src_stages |= prev_stg;
                        if prev_writes {
                            flush_gpu_writes = true;
                        }
                        if cur_reads || (prev_writes && cur_writes) {
                            invalidate_gpu_reads = true;
                        }
                    }
                }
                let barrier = if src_stages != 0 {
                    // Only retire prior accesses that were actually synchronized by this barrier
                    // (pure reads on cur_reads-only RAW barriers remain unsynchronized!).
                    self.history.retain_mut(|&mut (pt, _, ref mut pa)| {
                        if !reg.resources_alias(pt, token) {
                            return true;
                        }
                        if cur_writes {
                            false
                        } else {
                            *pa &= !ACCESS_WRITE;
                            (*pa & (ACCESS_READ | ACCESS_EXEC)) != 0
                        }
                    });
                    Some(BarrierRequirement {
                        src_stages,
                        dst_stages: stage_mask,
                        flush_gpu_writes,
                        invalidate_gpu_reads,
                    })
                } else {
                    None
                };
                self.history.push((token, stage_mask, access_mask));
                barrier
            }
        }

        let mut reg = ResourceRegistry::new(88, MemoryLimits::default());
        // 1. Standalone texture + 3-level view-of-view chain + sibling view.
        let standalone = reg
            .register_resource(
                make_buffer_desc(100, ADRENO740_VA_START + 0x1000_0000, 65536, 88, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let view1 = reg
            .register_resource(
                make_buffer_desc(101, ADRENO740_VA_START + 0x1000_0000, 32768, 88, CoherencyMode::OwnedCoherent),
                Some(standalone),
                None,
            )
            .unwrap();
        let view2 = reg
            .register_resource(
                make_buffer_desc(102, ADRENO740_VA_START + 0x1000_0000, 16384, 88, CoherencyMode::OwnedCoherent),
                Some(view1),
                None,
            )
            .unwrap();
        let sibling_view = reg
            .register_resource(
                make_buffer_desc(103, ADRENO740_VA_START + 0x1000_4000, 16384, 88, CoherencyMode::OwnedCoherent),
                Some(standalone),
                None,
            )
            .unwrap();
        let unrelated = reg
            .register_resource(
                make_buffer_desc(104, ADRENO740_VA_START + 0x1010_0000, 65536, 88, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();

        // 2. Heap + overlapping/partial/disjoint sub-resources + view of heap sub-resource.
        let mut heap_desc = make_buffer_desc(
            200,
            ADRENO740_VA_START + 0x2000_0000,
            256 * 1024,
            88,
            CoherencyMode::OwnedCoherent,
        );
        heap_desc.token.kind = ResourceKind::Heap as u16;
        let heap = reg.register_resource(heap_desc, None, None).unwrap();

        let h_a = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 201, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                0,
                8192,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();
        let h_overlap = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 202, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                4096,
                8192,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();
        let h_disjoint = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 203, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                16384,
                8192,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();
        let h_view = reg
            .register_resource(
                make_buffer_desc(204, ADRENO740_VA_START + 0x2000_0000, 4096, 88, CoherencyMode::OwnedCoherent),
                Some(h_a),
                None,
            )
            .unwrap();

        // Verify alias matrix.
        assert!(reg.resources_alias(standalone, view2));
        assert!(reg.resources_alias(view2, sibling_view));
        assert!(!reg.resources_alias(view2, unrelated));
        assert!(reg.resources_alias(heap, h_view));
        assert!(reg.resources_alias(h_view, h_overlap));
        assert!(!reg.resources_alias(h_view, h_disjoint));
        assert!(reg.resources_alias(heap, h_disjoint));

        // 2b. Edge-case regressions: unranged heap view, foreign heap, nested sub-allocation,
        // zero-size sibling ranges at same offset, and >16-deep view ancestor lease retention.
        let unranged_heap_view = reg
            .register_resource(
                make_buffer_desc(205, ADRENO740_VA_START + 0x2000_0000, 4096, 88, CoherencyMode::OwnedCoherent),
                Some(heap),
                None,
            )
            .unwrap();
        let nested_sub = reg
            .create_heap_subresource(
                h_a,
                NmResourceToken { id: 206, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                0,
                4096,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();
        let z1 = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 207, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                4096,
                0,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();
        let z2 = reg
            .create_heap_subresource(
                heap,
                NmResourceToken { id: 208, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                4096,
                0,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();
        let mut heap2_desc = make_buffer_desc(
            209,
            ADRENO740_VA_START + 0x2100_0000,
            65536,
            88,
            CoherencyMode::OwnedCoherent,
        );
        heap2_desc.token.kind = ResourceKind::Heap as u16;
        let heap2 = reg.register_resource(heap2_desc, None, None).unwrap();
        let foreign_sub = reg
            .create_heap_subresource(
                heap2,
                NmResourceToken { id: 210, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                0,
                4096,
                4096,
                ImageLayout::Linear,
                0,
                0,
                0,
                0,
            )
            .unwrap();

        assert!(!reg.resources_alias(unranged_heap_view, h_a));
        assert!(!reg.resources_alias(unranged_heap_view, foreign_sub));
        assert!(reg.resources_alias(unranged_heap_view, heap));
        assert!(reg.resources_alias(h_a, nested_sub));
        assert!(!reg.resources_alias(z1, z2));
        assert!(reg.resources_alias(h_a, z1));

        // Exact hazard sequences for unranged heap view, nested sub-alloc, and zero-size siblings:
        {
            let mut tr = HazardTracker::default();
            assert!(tr.record_access(&reg, h_a, 1, ACCESS_WRITE).is_none());
            assert!(tr.record_access(&reg, unranged_heap_view, 2, ACCESS_READ).is_none());
            assert_eq!(tr.record_access(&reg, h_a, 4, ACCESS_READ).unwrap().src_stages, 1);

            tr.clear();
            assert!(tr.record_access(&reg, h_a, 1, ACCESS_WRITE).is_none());
            assert_eq!(tr.record_access(&reg, nested_sub, 2, ACCESS_READ).unwrap().src_stages, 1);

            tr.clear();
            assert!(tr.record_access(&reg, z1, 1, ACCESS_READ).is_none());
            assert!(tr.record_access(&reg, z2, 2, ACCESS_READ).is_none());
            assert_eq!(tr.record_access(&reg, z1, 4, ACCESS_WRITE).unwrap().src_stages, 1);
            assert_eq!(tr.record_access(&reg, h_a, 8, ACCESS_WRITE).unwrap().src_stages, 6);

            // Partial-overlap RAW barrier must NOT clear unsynchronized prior reads:
            // R[0,8192)@1 -> W[8192,16384)@2 -> R[4096,12288)@4 -> W[0,4096)@8 => WAR(1)!
            let h_mid_r = reg
                .create_heap_subresource(
                    heap,
                    NmResourceToken { id: 211, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                    8192,
                    8192,
                    4096,
                    ImageLayout::Linear,
                    0,
                    0,
                    0,
                    0,
                )
                .unwrap();
            let h_first = reg
                .create_heap_subresource(
                    heap,
                    NmResourceToken { id: 212, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                    0,
                    4096,
                    4096,
                    ImageLayout::Linear,
                    0,
                    0,
                    0,
                    0,
                )
                .unwrap();
            tr.clear();
            assert!(tr.record_access(&reg, h_a, 1, ACCESS_READ).is_none());
            assert!(tr.record_access(&reg, h_mid_r, 2, ACCESS_WRITE).is_none());
            assert_eq!(tr.record_access(&reg, h_overlap, 4, ACCESS_READ).unwrap().src_stages, 2);
            assert_eq!(tr.record_access(&reg, h_first, 8, ACCESS_WRITE).unwrap().src_stages, 1);

            // Offset view -> nested sub-allocation normalizes to true heap offset [4096, 8192):
            let offset_view = reg
                .register_resource(
                    make_buffer_desc(213, ADRENO740_VA_START + 0x2000_1000, 4096, 88, CoherencyMode::OwnedCoherent),
                    Some(h_a),
                    None,
                )
                .unwrap();
            let nested_from_offset_view = reg
                .create_heap_subresource(
                    offset_view,
                    NmResourceToken { id: 214, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                    0,
                    4096,
                    4096,
                    ImageLayout::Linear,
                    0,
                    0,
                    0,
                    0,
                )
                .unwrap();
            assert!(reg.resources_alias(h_overlap, nested_from_offset_view));
            tr.clear();
            assert!(tr.record_access(&reg, h_overlap, 1, ACCESS_WRITE).is_none());
            assert_eq!(
                tr.record_access(&reg, nested_from_offset_view, 2, ACCESS_READ)
                    .unwrap()
                    .src_stages,
                1
            );

            // Zero-length child on non-empty parent boundary (offset 0 of [0, 8192)):
            let z_boundary = reg
                .create_heap_subresource(
                    h_a,
                    NmResourceToken { id: 215, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
                    0,
                    0,
                    4096,
                    ImageLayout::Linear,
                    0,
                    0,
                    0,
                    0,
                )
                .unwrap();
            assert!(reg.resources_alias(h_a, z_boundary));
            tr.clear();
            assert!(tr.record_access(&reg, h_a, 1, ACCESS_WRITE).is_none());
            assert_eq!(tr.record_access(&reg, z_boundary, 2, ACCESS_READ).unwrap().src_stages, 1);
        }

        // 2-node token-reuse cycle terminates cleanly in prepare_leases & resources_alias!
        {
            let mut cyc_reg = ResourceRegistry::new(99, MemoryLimits::default());
            let d_a = make_buffer_desc(500, ADRENO740_VA_START + 0x4000_0000, 4096, 99, CoherencyMode::OwnedCoherent);
            let a = cyc_reg.register_resource(d_a, None, None).unwrap();
            let b = cyc_reg
                .register_resource(
                    make_buffer_desc(501, ADRENO740_VA_START + 0x4000_0000, 4096, 99, CoherencyMode::OwnedCoherent),
                    Some(a),
                    None,
                )
                .unwrap();
            assert_eq!(cyc_reg.request_destroy(a).unwrap(), true);
            let a2 = cyc_reg.register_resource(d_a, Some(b), None).unwrap();
            let mut leases = ResourceLeaseSet::default();
            leases.add(b, ACCESS_READ);
            let expanded = cyc_reg.prepare_leases(&leases).unwrap();
            assert!(expanded.iter().any(|(t, _)| t == a2));
            assert!(expanded.iter().any(|(t, _)| t == b));
            assert!(cyc_reg.resources_alias(a2, b));
        }

        // >16-deep view chain retains root backing resource in prepare_leases!
        {
            let mut cur_parent = standalone;
            for depth in 0..18u64 {
                cur_parent = reg
                    .register_resource(
                        make_buffer_desc(
                            300 + depth,
                            ADRENO740_VA_START + 0x1000_0000,
                            4096,
                            88,
                            CoherencyMode::OwnedCoherent,
                        ),
                        Some(cur_parent),
                        None,
                    )
                    .unwrap();
            }
            let mut leases = ResourceLeaseSet::default();
            leases.add(cur_parent, ACCESS_READ);
            let expanded = reg.prepare_leases(&leases).unwrap();
            assert!(expanded.iter().any(|(t, _)| t == standalone));
        }

        // Deterministic differential test against OracleHazardTracker across 600 mixed ops.
        let tokens = [
            standalone,
            view1,
            view2,
            sibling_view,
            unrelated,
            heap,
            h_a,
            h_overlap,
            h_disjoint,
            h_view,
            unranged_heap_view,
            nested_sub,
            z1,
            z2,
            foreign_sub,
        ];
        let stages = [0x01u32, 0x02, 0x04, 0x08, 0x03];
        let accesses = [
            ACCESS_READ,
            ACCESS_WRITE,
            ACCESS_READ | ACCESS_WRITE,
            ACCESS_EXEC,
        ];
        let mut fast = HazardTracker::default();
        let mut oracle = OracleHazardTracker::new();
        let mut seed = 0x5eed_cafe_1234_5678u64;
        for step in 0..600u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if step % 150 == 149 {
                fast.clear();
                oracle.clear();
                continue;
            }
            let tok = tokens[((seed >> 32) as usize) % tokens.len()];
            let stg = stages[((seed >> 24) as usize) % stages.len()];
            let acc = accesses[((seed >> 16) as usize) % accesses.len()];
            let got = fast.record_access(&reg, tok, stg, acc);
            let exp = oracle.record_access(&reg, tok, stg, acc);
            assert_eq!(got, exp, "mismatch at step {step} tok={} stg={stg} acc={acc}", tok.id);
        }

        // 3. 10,000-access / 500-resource stress & latency test (WindowServer desktop frame scale).
        let mut stress_tokens = Vec::with_capacity(500);
        for i in 0..500u64 {
            let tok = reg
                .register_resource(
                    make_buffer_desc(
                        10_000 + i,
                        ADRENO740_VA_START + 0x3000_0000 + i * 4096,
                        4096,
                        88,
                        CoherencyMode::OwnedCoherent,
                    ),
                    None,
                    None,
                )
                .unwrap();
            stress_tokens.push(tok);
        }
        fast.clear();
        let t0 = Instant::now();
        let mut barriers = 0usize;
        // 10,000 accesses across 500 resources + view-of-view + overlapping heap sub-ranges.
        for i in 0..10_000usize {
            let (tok, acc) = if i % 50 == 0 {
                (h_a, ACCESS_WRITE)
            } else if i % 50 == 1 {
                (h_view, ACCESS_READ)
            } else if i % 50 == 2 {
                (h_overlap, ACCESS_WRITE)
            } else if i % 50 == 3 {
                (h_disjoint, ACCESS_READ)
            } else if i % 25 == 4 {
                (view2, ACCESS_WRITE)
            } else if i % 25 == 5 {
                (sibling_view, ACCESS_READ)
            } else {
                // High-frequency repeated reads across 500 resources (the exact O(N^2) killer!).
                (stress_tokens[i % stress_tokens.len()], ACCESS_READ)
            };
            if fast.record_access(&reg, tok, 0x04, acc).is_some() {
                barriers += 1;
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Every 50 steps: h_a(W)->h_view(R)->h_overlap(W) plus wrap-around h_overlap(W)->h_a(W) = 3/cycle (2 on cycle 0)
        // Plus view2(W)->sibling_view(R) + wrap-around sibling_view(R)->view2(W) (200 cycles -> 399 barriers).
        assert!(barriers > 900, "expected exact RAW/WAR/WAW barriers on aliased heap/views, got {barriers}");
        assert!(
            elapsed_ms < 250.0,
            "10,000-access O(1) HazardTracker stress took {elapsed_ms:.2}ms (expected O(1) fast path!)"
        );
    }

    #[test]
    fn non_uniform_dispatch_compute_encodes_last_local_size() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let shader = reg
            .register_resource(
                make_buffer_desc(
                    950,
                    ADRENO740_VA_START + 0x0500_0000,
                    4096,
                    1,
                    CoherencyMode::OwnedCoherent,
                ),
                None,
                None,
            )
            .unwrap();

        let mut plan = CommandPlan::new(95, BackendKind::XnuAdreno, 0, 0);
        plan.bind_compute_pipeline(shader, 0, 4, 8, 2, 1);
        plan.dispatch_compute_unaligned_slice([4, 2, 1], [16, 8, 1], [12, 7, 1], None, &[], &[]);
        plan.dispatch_compute([4, 2, 1], [16, 8, 1], None, vec![], vec![]);

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let hdr = validate_command_batch(&frozen.batch_bytes, 1).unwrap();
        let cmd_sz = core::mem::size_of::<native_metal_schema::NmCommandRecord>();
        let mut dispatches = Vec::new();
        for i in 0..hdr.command_count as usize {
            let off = hdr.commands_offset as usize + i * cmd_sz;
            let rec: native_metal_schema::NmCommandRecord = unsafe {
                core::ptr::read_unaligned(
                    frozen.batch_bytes[off..off + cmd_sz].as_ptr()
                        as *const native_metal_schema::NmCommandRecord,
                )
            };
            if rec.opcode == native_metal_schema::CommandOpcode::DispatchCompute as u16 {
                dispatches.push(rec);
            }
        }
        assert_eq!(dispatches.len(), 2);

        // Non-uniform dispatch encodes last_local_size (12, 7, 1) in upper bits of inline_args[1] and [3].
        assert_eq!(dispatches[0].inline_args[0], 4u64 | (2u64 << 32));
        assert_eq!(
            dispatches[0].inline_args[1],
            1u64 | (12u64 << 32) | (7u64 << 48)
        );
        assert_eq!(dispatches[0].inline_args[2], 16u64 | (8u64 << 32));
        assert_eq!(dispatches[0].inline_args[3], 1u64 | (1u64 << 32));

        // Uniform dispatch keeps upper 32 bits of inline_args[1] and inline_args[3] strictly zero.
        assert_eq!(dispatches[1].inline_args[0], 4u64 | (2u64 << 32));
        assert_eq!(dispatches[1].inline_args[1], 1u64);
        assert_eq!(dispatches[1].inline_args[2], 16u64 | (8u64 << 32));
        assert_eq!(dispatches[1].inline_args[3], 1u64);
    }

    #[test]
    fn bc1_to_bc7_block_layouts_and_blit_validation() {
        let all_bc: &[(PixelFormat, u32)] = &[
            (PixelFormat::Bc1Rgba, 8),
            (PixelFormat::Bc1RgbaSrgb, 8),
            (PixelFormat::Bc2Rgba, 16),
            (PixelFormat::Bc2RgbaSrgb, 16),
            (PixelFormat::Bc3Rgba, 16),
            (PixelFormat::Bc3RgbaSrgb, 16),
            (PixelFormat::Bc4RUnorm, 8),
            (PixelFormat::Bc4RSnorm, 8),
            (PixelFormat::Bc5RgUnorm, 16),
            (PixelFormat::Bc5RgSnorm, 16),
            (PixelFormat::Bc6hRgbFloat, 16),
            (PixelFormat::Bc6hRgbUfloat, 16),
            (PixelFormat::Bc7RgbaUnorm, 16),
            (PixelFormat::Bc7RgbaUnormSrgb, 16),
        ];

        for &(fmt, bpb) in all_bc {
            let code = fmt as u16;
            assert!(is_compressed_format(code), "{fmt:?}");
            assert_eq!(format_block_info(code), (4, 4, bpb), "{fmt:?}");
            assert_eq!(bytes_per_pixel(code), 0, "{fmt:?}");
            assert_eq!(bytes_per_pixel_gmem(code), 0, "{fmt:?}");
            assert_eq!(required_linear_row_alignment(code), 64, "{fmt:?}");
            assert_eq!(required_linear_bytes_per_row_msaa(code, 1, 1), 64, "{fmt:?}");
            assert_eq!(required_linear_bytes_per_row_msaa(code, 4080, 2), 0, "{fmt:?}");
            assert_eq!(required_linear_bytes_per_row_msaa(code, 4080, 4), 0, "{fmt:?}");
            assert!(compute_ubwc4_layout(256, 256, code, 1, 1, 1).is_none(), "{fmt:?}");

            // Exact 4080x240 Photos.app BC texture dimensions (1020x60 4x4 blocks).
            let exp_pitch = if bpb == 8 { 8192 } else { 16320 };
            assert_eq!(required_linear_bytes_per_row_msaa(code, 4080, 1), exp_pitch, "{fmt:?}");
            assert_eq!(format_tight_row_bytes(code, 4080), 1020 * u64::from(bpb));
            assert_eq!(format_block_rows(code, 240), 60);

            // Linear mipmap layout matches Mesa fd6_layout.c (fdl_pitch + block rows).
            let mip = compute_linear_mip_layout(4080, 240, code, 4, 2).unwrap();
            assert_eq!(mip.cpp, bpb);
            assert_eq!(mip.level_pitch[0], exp_pitch);
            assert_eq!(mip.level_size[0], exp_pitch * 60);
            assert_eq!(mip.level_pitch[1], ((exp_pitch >> 1) + 63) & !63);
            assert_eq!(mip.level_size[1], mip.level_pitch[1] * 30);
            assert_eq!(mip.level_size[2], mip.level_pitch[2] * 15);
            // Last mip: h=30 -> ceil(30/4)=8 block rows -> aligned up to 4 = 8.
            assert_eq!(mip.level_size[3], mip.level_pitch[3] * 8);
            assert_eq!(mip.total_bo_bytes, u64::from(mip.layer_size_bytes) * 2);

            // Non-UBWC TILE6_3 macrotiled layout (samples==1 only; 512B/1024B pitch align, 16 block rows).
            let t63 = compute_tiled63_layout(4080, 240, code, 1, 1).unwrap();
            let exp_t63_align = if bpb == 8 { 512 } else { 1024 };
            let exp_t63_pitch = ((1020 * bpb + exp_t63_align - 1) / exp_t63_align) * exp_t63_align;
            assert_eq!(t63.cpp, bpb);
            assert_eq!(t63.pitch_align_bytes, exp_t63_align);
            assert_eq!(t63.pixel_pitch, exp_t63_pitch);
            assert_eq!(t63.pixel_height_aligned, 64); // align_up(60, 16) block rows
            assert_eq!(t63.total_bo_bytes, ((64u64 * u64::from(exp_t63_pitch) + 4095) & !4095));
            assert!(compute_tiled63_layout(4080, 240, code, 4, 1).is_none());
        }

        // NPOT mip pitch parity with hardware fdl_pitch (`w0=65` BC1 -> p0=192, lvl1 hw=128).
        let npot = compute_linear_mip_layout(65, 9, PixelFormat::Bc1Rgba as u16, 4, 1).unwrap();
        assert_eq!(npot.level_pitch[0], 192);
        assert_eq!(npot.level_size[0], 192 * 3); // ceil(9/4)=3 block rows
        assert_eq!(npot.level_pitch[1], 128);
        assert_eq!(npot.level_size[1], 128 * 1); // h=4 -> 1 block row
        assert_eq!(npot.level_pitch[2], 64);
        assert_eq!(npot.level_size[2], 64 * 1); // h=2 -> 1 block row
        assert_eq!(npot.level_pitch[3], 64);
        assert_eq!(npot.level_size[3], 64 * 4); // last mip h=1 -> ceil(1/4)=1 aligned to 4

        // Blit B2T / T2B block validation, edge-mip 2x2 copy, render-pass & gen-mips rejection.
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let bc7_size = 16320u64 * 60;
        let bc7_desc = NmResourceDescriptor {
            token: NmResourceToken { id: 9200, generation: 1, kind: ResourceKind::Texture2D as u16, flags: 0 },
            gpu_addr: NmGpuAddress {
                va: ADRENO740_VA_START + 0x0500_0000,
                address_space_generation: 1,
                size_bytes: bc7_size,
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
            pixel_format: PixelFormat::Bc7RgbaUnorm as u16,
            width: 4080,
            height: 240,
            stride_bytes: 16320,
        };
        assert!(!ubwc_eligible(&bc7_desc, true));
        let bc7_tok = reg.register_resource(bc7_desc, None, None).unwrap();
        let staging_tok = reg
            .register_resource(
                make_buffer_desc(9201, ADRENO740_VA_START + 0x0600_0000, bc7_size, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();

        // Valid full 4080x240 B2T + T2B + valid edge 2x2 sub-mip copy.
        let mut plan = CommandPlan::new(9200, BackendKind::XnuAdreno, 0, 0);
        plan.blit_copy_buffer_to_texture(staging_tok, 0, 16320, bc7_tok, 0, 4080, 240, 16320, 0, 0, 4080, 240)
            .unwrap();
        plan.blit_copy_texture_to_buffer(bc7_tok, 0, 4080, 240, 16320, 0, 0, 4080, 240, staging_tok, 0, 16320)
            .unwrap();
        plan.blit_copy_buffer_to_texture(staging_tok, 0, 64, bc7_tok, 0, 2, 2, 64, 0, 0, 2, 2)
            .unwrap();
        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert!(frozen.command_count >= 3);

        // Misaligned origin (2, 0) on 4x4 BC7 must be rejected with InvalidArgument.
        let mut bad_orig = CommandPlan::new(9201, BackendKind::XnuAdreno, 0, 0);
        bad_orig
            .blit_copy_buffer_to_texture(staging_tok, 0, 64, bc7_tok, 0, 4080, 240, 16320, 2, 0, 4, 4)
            .unwrap();
        assert_eq!(
            bad_orig.freeze_to_batch(&reg, &mut cache, 1).unwrap_err(),
            PlanError::Emit(EmitStatus::InvalidArgument)
        );

        // A size that is not whole blocks covers the blocks it touches, as Apple's driver does: Photos'
        // aspect-fit sprite 240x150 at (480, 0) is 60x38 blocks (960 B rows), 121x61 at (960, 0) is 31x16.
        let mut sprite = CommandPlan::new(9204, BackendKind::XnuAdreno, 0, 0);
        sprite
            .blit_copy_buffer_to_texture(staging_tok, 0, 960, bc7_tok, 0, 4080, 240, 16320, 480, 0, 240, 150)
            .unwrap();
        sprite
            .blit_copy_texture_to_buffer(bc7_tok, 0, 4080, 240, 16320, 480, 0, 240, 150, staging_tok, 0, 960)
            .unwrap();
        sprite
            .blit_copy_buffer_to_texture(staging_tok, 0, 496, bc7_tok, 0, 4080, 240, 16320, 960, 0, 121, 61)
            .unwrap();
        assert!(sprite.freeze_to_batch(&reg, &mut cache, 1).is_ok());
        // Rows one block short of what the sprite covers (59 x 16 B < 960 B) are still rejected.
        let mut short_row = CommandPlan::new(9205, BackendKind::XnuAdreno, 0, 0);
        short_row
            .blit_copy_buffer_to_texture(staging_tok, 0, 944, bc7_tok, 0, 4080, 240, 16320, 480, 0, 240, 150)
            .unwrap();
        assert_eq!(
            short_row.freeze_to_batch(&reg, &mut cache, 1).unwrap_err(),
            PlanError::Emit(EmitStatus::InvalidArgument)
        );

        // Undersized buffer stride (4080 < 16320) must be rejected with InvalidArgument.
        let mut bad_bpr = CommandPlan::new(9202, BackendKind::XnuAdreno, 0, 0);
        bad_bpr
            .blit_copy_buffer_to_texture(staging_tok, 0, 4080, bc7_tok, 0, 4080, 240, 16320, 0, 0, 4080, 240)
            .unwrap();
        assert_eq!(
            bad_bpr.freeze_to_batch(&reg, &mut cache, 1).unwrap_err(),
            PlanError::Emit(EmitStatus::InvalidArgument)
        );

        // Compressed render-pass color attachment & mipmap generation must be rejected cleanly.
        let mut bad_rp = CommandPlan::new(9203, BackendKind::XnuAdreno, 0, 0);
        let rp = RenderPassDescriptor::sysmem_single_color(
            bc7_tok,
            4080,
            240,
            native_metal_schema::LoadAction::Clear,
            [0; 4],
        );
        bad_rp.begin_render_pass_with_desc(rp, true).unwrap();
        bad_rp.end_render_pass().unwrap();
        assert_eq!(
            bad_rp.freeze_to_batch(&reg, &mut cache, 1).unwrap_err(),
            PlanError::Emit(EmitStatus::UnsupportedFeature)
        );

        let mut bad_mip = CommandPlan::new(9204, BackendKind::XnuAdreno, 0, 0);
        bad_mip.blit_generate_mipmaps(bc7_tok, 4, 1).unwrap();
        assert_eq!(
            bad_mip.freeze_to_batch(&reg, &mut cache, 1).unwrap_err(),
            PlanError::Emit(EmitStatus::UnsupportedFeature)
        );
    }

    #[test]
    fn r5_chrome_blit_to_msaa4x_clear_hoists_barrier_and_tracks_depth_passes() {
        use crate::render_pass::{RenderPassAttachment, RenderPassDescriptor};
        use native_metal_schema::{
            CommandOpcode, LoadAction, NmCommandBatchHeader, NmCommandRecord, PrimitiveType,
            StoreAction,
        };
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let stage_buf = reg
            .register_resource(
                make_buffer_desc(5001, ADRENO740_VA_START + 0x200_0000, 65536, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let vb = reg
            .register_resource(
                make_buffer_desc(5002, ADRENO740_VA_START + 0x210_0000, 65536, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let ubo = reg
            .register_resource(
                make_buffer_desc(5003, ADRENO740_VA_START + 0x220_0000, 4096, 1, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let msaa_color = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 5004,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x230_0000,
                        size_bytes: 1024 * 64,
                        align_bytes: 4096,
                        address_space_generation: 1,
                        flags: 0,
                    },
                    pixel_format: PixelFormat::Bgra8Unorm as u16,
                    layout: ImageLayout::Linear as u16,
                    width: 64,
                    height: 64,
                    stride_bytes: 1024,
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 0,
                        gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                },
                None,
                None,
            )
            .unwrap();
        let d32s8_layout = crate::layout::compute_tiled63_layout(64, 64, PixelFormat::Depth32FloatStencil8 as u16, 4, 1).unwrap();
        let msaa_ds = reg
            .register_resource(
                NmResourceDescriptor {
                    token: NmResourceToken {
                        id: 5005,
                        generation: 1,
                        kind: ResourceKind::Texture2D as u16,
                        flags: 0,
                    },
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x240_0000,
                        size_bytes: d32s8_layout.total_bo_bytes,
                        align_bytes: 4096,
                        address_space_generation: 1,
                        flags: 0,
                    },
                    pixel_format: PixelFormat::Depth32FloatStencil8 as u16,
                    layout: ImageLayout::Tiled6_3 as u16,
                    width: 64,
                    height: 64,
                    stride_bytes: d32s8_layout.pixel_pitch,
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: 0,
                        gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                        capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
                    },
                },
                None,
                None,
            )
            .unwrap();

        // 1. Blit uploads VB + UBO, then 4x MSAA CLEAR+STORE pass reads VB + UBO:
        //    hazard barrier MUST be hoisted BEFORE BeginPass (zero mid-pass Barrier inside GMEM pass!).
        let mut plan = CommandPlan::new(9301, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
        plan.blit_copy_buffer(stage_buf, 0, vb, 0, 1024);
        plan.blit_copy_buffer(stage_buf, 1024, ubo, 0, 256);
        let rp = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: msaa_color,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0, 0, 0, 0x3F80_0000],
            }],
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: msaa_ds,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::DontCare,
                clear_value: [0x3F80_0000, 0, 0, 0],
            }),
            render_width: 64,
            render_height: 64,
            sample_count: 4,
            render_mode: native_metal_schema::RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        plan.begin_render_pass_with_desc(rp, true).unwrap();
        plan.set_vertex_buffers(
            vec![VertexBufferBindingSpec { buffer: vb, offset: 0, stride: 16, per_instance: false }],
            vec![VertexAttributeSpec { buffer_index: 0, offset: 0, format: native_metal_schema::VertexFormat::Float4, dst_regid: 0 }],
        ).unwrap();
        plan.set_shader_ubo(0, 0, ubo, 0, 256).unwrap();
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        assert_eq!(frozen.telemetry.gmem_pass_count, 1);
        assert_eq!(frozen.telemetry.sysmem_pass_count, 0);
        assert_eq!(frozen.telemetry.depth_pass_count, 1);
        let hdr = unsafe { &*(frozen.batch_bytes.as_ptr().cast::<NmCommandBatchHeader>()) };
        let cmds = unsafe {
            core::slice::from_raw_parts(
                frozen.batch_bytes.as_ptr().add(hdr.commands_offset as usize).cast::<NmCommandRecord>(),
                hdr.command_count as usize,
            )
        };
        let mut in_pass = false;
        let mut saw_pre_barrier = false;
        let mut saw_mid_barrier = false;
        for c in cmds {
            if c.opcode == CommandOpcode::BeginPass as u16 {
                in_pass = true;
            } else if c.opcode == CommandOpcode::EndPass as u16 {
                in_pass = false;
            } else if c.opcode == CommandOpcode::Barrier as u16 {
                if in_pass {
                    saw_mid_barrier = true;
                } else {
                    saw_pre_barrier = true;
                }
            }
        }
        assert!(saw_pre_barrier, "expected hoisted pre-pass Barrier before BeginPass");
        assert!(!saw_mid_barrier, "must NOT emit bogus mid-pass Barrier inside GMEM pass for pre-pass Blit");

        // 2. Color-only 2D pass reports depth_pass_count == 0 (saves LRZ BO allocation).
        let mut plan2 = CommandPlan::new(9302, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
        let rp2 = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: msaa_color,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0, 0, 0, 0x3F80_0000],
            }],
            depth_stencil_attachment: None,
            render_width: 64,
            render_height: 64,
            sample_count: 1,
            render_mode: native_metal_schema::RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        plan2.begin_render_pass_with_desc(rp2.clone(), true).unwrap();
        plan2.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan2.end_render_pass().unwrap();
        let frozen2 = plan2.freeze_to_batch(&reg, &mut cache, 2).unwrap();
        assert_eq!(frozen2.telemetry.depth_pass_count, 0);

        // 3. Multi-stage dst union (same UBO read in both VS & FS), pass_use_resources coalescing,
        //    overlapping heap sub-ranges (blit writes wide [0..512], VS reads [0..256], FS reads
        //    [256..512]), intra-pass UAV RAW barrier preservation, and self-feedback attachment.
        let heap_tok = NmResourceToken {
            id: 5010,
            generation: 1,
            kind: ResourceKind::Heap as u16,
            flags: 0,
        };
        reg.register_resource(
            NmResourceDescriptor {
                token: heap_tok,
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + 0x250_0000,
                    size_bytes: 4096,
                    align_bytes: 4096,
                    address_space_generation: 1,
                    flags: 0,
                },
                pixel_format: PixelFormat::None as u16,
                layout: ImageLayout::Linear as u16,
                width: 4096,
                height: 1,
                stride_bytes: 4096,
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::OwnedCoherent as u32,
                    cpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                    gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                    capability_flags: 0,
                },
            },
            None,
            None,
        )
        .unwrap();
        let make_heap_buf = |reg: &mut ResourceRegistry, id: u64, off: u64, sz: u64| {
            let tok = NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Buffer as u16,
                flags: 0,
            };
            reg.register_resource(
                NmResourceDescriptor {
                    token: tok,
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + 0x250_0000 + off,
                        size_bytes: sz,
                        align_bytes: 64,
                        address_space_generation: 1,
                        flags: 0,
                    },
                    pixel_format: PixelFormat::None as u16,
                    layout: ImageLayout::Linear as u16,
                    width: sz as u32,
                    height: 1,
                    stride_bytes: sz as u32,
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                        gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                        capability_flags: 0,
                    },
                },
                Some(heap_tok),
                Some(crate::resource::HeapSubRange {
                    heap_token: heap_tok,
                    offset: off,
                    size: sz,
                }),
            )
            .unwrap();
            tok
        };
        let wide_buf = make_heap_buf(&mut reg, 5011, 0, 512);
        let lo_buf = make_heap_buf(&mut reg, 5012, 0, 256);
        let hi_buf = make_heap_buf(&mut reg, 5013, 256, 256);
        let make_buf = |reg: &mut ResourceRegistry, id: u64, va_off: u64| {
            let tok = NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Buffer as u16,
                flags: 0,
            };
            reg.register_resource(
                NmResourceDescriptor {
                    token: tok,
                    gpu_addr: NmGpuAddress {
                        va: ADRENO740_VA_START + va_off,
                        size_bytes: 4096,
                        align_bytes: 4096,
                        address_space_generation: 1,
                        flags: 0,
                    },
                    pixel_format: PixelFormat::None as u16,
                    layout: ImageLayout::Linear as u16,
                    width: 4096,
                    height: 1,
                    stride_bytes: 4096,
                    visibility: NmVisibilityContract {
                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                        cpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                        gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                        capability_flags: 0,
                    },
                },
                None,
                None,
            )
            .unwrap();
            tok
        };
        let bl_pool = make_buf(&mut reg, 5014, 0x260_0000);
        let uav_buf = make_buf(&mut reg, 5015, 0x261_0000);
        let use_res_buf = make_buf(&mut reg, 5016, 0x262_0000);

        // 3a. Same UBO bound in VS + FS + overlapping heap aliases + pass_use_resources ->
        //     ONE single pre-pass barrier whose dst_stages includes BOTH VERTEX and FRAGMENT,
        //     and ZERO mid-pass barriers!
        let mut plan3 = CommandPlan::new(9303, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
        plan3.blit_copy_buffer(stage_buf, 0, ubo, 0, 256);
        plan3.blit_copy_buffer(stage_buf, 0, wide_buf, 0, 512);
        plan3.blit_copy_buffer(stage_buf, 0, use_res_buf, 0, 256);
        plan3.begin_render_pass_with_desc(rp2.clone(), true).unwrap();
        plan3.use_resource(use_res_buf, ACCESS_READ);
        plan3.set_shader_ubo(0, 0, ubo, 0, 256).unwrap();
        plan3.set_shader_ubo(4, 0, ubo, 0, 256).unwrap();
        plan3.set_shader_ubo(0, 1, lo_buf, 0, 256).unwrap();
        plan3.set_shader_ubo(4, 1, hi_buf, 0, 256).unwrap();
        plan3.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan3.end_render_pass().unwrap();
        let frozen3 = plan3.freeze_to_batch(&reg, &mut cache, 3).unwrap();
        let hdr3 = unsafe { &*(frozen3.batch_bytes.as_ptr().cast::<NmCommandBatchHeader>()) };
        let cmds3 = unsafe {
            core::slice::from_raw_parts(
                frozen3.batch_bytes.as_ptr().add(hdr3.commands_offset as usize).cast::<NmCommandRecord>(),
                hdr3.command_count as usize,
            )
        };
        let mut in_p = false;
        let mut pre_bars = Vec::new();
        let mut mid_bars = 0usize;
        for c in cmds3 {
            if c.opcode == CommandOpcode::BeginPass as u16 {
                in_p = true;
            } else if c.opcode == CommandOpcode::EndPass as u16 {
                in_p = false;
            } else if c.opcode == CommandOpcode::Barrier as u16 {
                if in_p {
                    mid_bars += 1;
                } else {
                    pre_bars.push(c.inline_args[1] as u32);
                }
            }
        }
        assert_eq!(pre_bars.len(), 1, "all pre-pass hazards (incl. pass_use_resources & heap aliases) must coalesce into 1 barrier");
        assert_ne!(pre_bars[0] & native_metal_schema::stage_mask::VERTEX, 0, "hoisted dst_stages must include VERTEX");
        assert_ne!(pre_bars[0] & native_metal_schema::stage_mask::FRAGMENT, 0, "hoisted dst_stages must include FRAGMENT");
        assert_eq!(mid_bars, 0, "no bogus mid-pass barriers for hoisted resources");

        // 3b. Genuine intra-pass UAV RAW/WAR MUST still emit mid-pass barriers.
        let mut plan4 = CommandPlan::new(9304, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
        plan4.begin_render_pass_with_desc(rp2.clone(), true).unwrap();
        plan4.set_graphics_bindless_with_refs(0, bl_pool, vec![(uav_buf, ACCESS_WRITE)]).unwrap();
        plan4.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan4.set_graphics_bindless_with_refs(0, bl_pool, vec![(uav_buf, ACCESS_READ)]).unwrap();
        plan4.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan4.set_graphics_bindless_with_refs(0, bl_pool, vec![(uav_buf, ACCESS_WRITE)]).unwrap();
        plan4.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan4.end_render_pass().unwrap();
        let frozen4 = plan4.freeze_to_batch(&reg, &mut cache, 4).unwrap();
        let hdr4 = unsafe { &*(frozen4.batch_bytes.as_ptr().cast::<NmCommandBatchHeader>()) };
        let cmds4 = unsafe {
            core::slice::from_raw_parts(
                frozen4.batch_bytes.as_ptr().add(hdr4.commands_offset as usize).cast::<NmCommandRecord>(),
                hdr4.command_count as usize,
            )
        };
        let mut in_p4 = false;
        let mut mid_uav_bars = 0usize;
        for c in cmds4 {
            if c.opcode == CommandOpcode::BeginPass as u16 {
                in_p4 = true;
            } else if c.opcode == CommandOpcode::EndPass as u16 {
                in_p4 = false;
            } else if c.opcode == CommandOpcode::Barrier as u16 && in_p4 {
                mid_uav_bars += 1;
            }
        }
        assert!(mid_uav_bars >= 2, "intra-pass UAV RAW + WAR must still emit mid-pass barriers (got {})", mid_uav_bars);

        // 3c. Self-feedback attachment: Pass 1 writes msaa_color; Pass 2 uses msaa_color as BOTH
        //     color attachment AND sampled bindless texture -> pre-pass barrier MUST keep COLOR_OUTPUT
        //     dst stage, AND intra-pass feedback barrier MUST still fire inside Pass 2!
        let mut plan5 = CommandPlan::new(9305, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
        plan5.begin_render_pass_with_desc(rp2.clone(), true).unwrap();
        plan5.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan5.end_render_pass().unwrap();
        plan5.begin_render_pass_with_desc(rp2, true).unwrap();
        plan5.set_graphics_bindless_with_refs(0, bl_pool, vec![(msaa_color, ACCESS_READ)]).unwrap();
        plan5.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan5.end_render_pass().unwrap();
        let frozen5 = plan5.freeze_to_batch(&reg, &mut cache, 5).unwrap();
        let hdr5 = unsafe { &*(frozen5.batch_bytes.as_ptr().cast::<NmCommandBatchHeader>()) };
        let cmds5 = unsafe {
            core::slice::from_raw_parts(
                frozen5.batch_bytes.as_ptr().add(hdr5.commands_offset as usize).cast::<NmCommandRecord>(),
                hdr5.command_count as usize,
            )
        };
        let mut pass_num = 0usize;
        let mut in_p5 = false;
        let mut pre_p2_color_dst = false;
        let mut mid_p2_feedback = false;
        for c in cmds5 {
            if c.opcode == CommandOpcode::BeginPass as u16 {
                pass_num += 1;
                in_p5 = true;
            } else if c.opcode == CommandOpcode::EndPass as u16 {
                in_p5 = false;
            } else if c.opcode == CommandOpcode::Barrier as u16 {
                if !in_p5 && pass_num == 1 && ((c.inline_args[1] as u32) & native_metal_schema::stage_mask::COLOR_OUTPUT) != 0 {
                    pre_p2_color_dst = true;
                } else if in_p5 && pass_num == 2 {
                    mid_p2_feedback = true;
                }
            }
        }
        assert!(pre_p2_color_dst, "Pass 2 pre-pass barrier must keep COLOR_OUTPUT dst for self-feedback attachment");
        assert!(mid_p2_feedback, "Pass 2 self-feedback bindless read of color attachment must still emit intra-pass barrier");
    }

    #[test]
    fn test_r16_heap_range_read_after_read_war_and_raw() {
        use native_metal_schema::stage_mask;
        let mut hreg = ResourceRegistry::new(1, MemoryLimits::default());
        let heap_desc = NmResourceDescriptor {
            token: NmResourceToken { id: 500, generation: 1, kind: ResourceKind::Buffer as u16, flags: 0 },
            gpu_addr: NmGpuAddress { va: 0x9000_0000, size_bytes: 65536, align_bytes: 4096, address_space_generation: 1, flags: 0 },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                capability_flags: 0,
                gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                cpu_access_mask: ACCESS_READ | ACCESS_WRITE,
            },
            pixel_format: 0,
            layout: ImageLayout::Linear as u16,
            width: 65536,
            height: 1,
            stride_bytes: 65536,
        };
        let heap_tok = hreg.register_resource(heap_desc, None, None).unwrap();
        let mut d_a = heap_desc;
        d_a.token.id = 501;
        d_a.gpu_addr.size_bytes = 4096;
        let sub_a = hreg
            .register_resource(d_a, Some(heap_tok), Some(HeapSubRange { heap_token: heap_tok, offset: 0, size: 4096 }))
            .unwrap();
        let mut d_b = heap_desc;
        d_b.token.id = 502;
        d_b.gpu_addr.va = 0x9000_1000;
        d_b.gpu_addr.size_bytes = 4096;
        let sub_b = hreg
            .register_resource(d_b, Some(heap_tok), Some(HeapSubRange { heap_token: heap_tok, offset: 4096, size: 4096 }))
            .unwrap();
        let mut ht = HazardTracker::default();
        assert!(ht.record_access(&hreg, sub_a, stage_mask::VERTEX, ACCESS_READ).is_none());
        assert!(ht.record_access(&hreg, sub_b, stage_mask::VERTEX, ACCESS_READ).is_none());
        assert!(ht.peek_prior_access(&hreg, sub_a, stage_mask::FRAGMENT, ACCESS_READ).is_none());
        // Write to sub_a after read -> WAR hazard MUST fire!
        assert!(ht.record_access(&hreg, sub_a, stage_mask::COMPUTE, ACCESS_WRITE).is_some());
        // Read on sub_a after write -> RAW hazard MUST fire!
        assert!(ht.record_access(&hreg, sub_a, stage_mask::VERTEX, ACCESS_READ).is_some());
        // Non-overlapping sub_b read after sub_a write -> no hazard
        assert!(ht.record_access(&hreg, sub_b, stage_mask::VERTEX, ACCESS_READ).is_none());
        // Both sub_a & sub_b written -> sync sub_a -> read sub_b MUST still fire RAW!
        assert!(ht.record_access(&hreg, sub_b, stage_mask::COMPUTE, ACCESS_WRITE).is_some());
        assert!(ht.record_access(&hreg, sub_a, stage_mask::COMPUTE, ACCESS_WRITE).is_some());
        assert!(ht.sync_prior_access(&hreg, sub_a, stage_mask::VERTEX, ACCESS_READ).is_some());
        assert!(ht.record_access(&hreg, sub_b, stage_mask::VERTEX, ACCESS_READ).is_some());
        // Clear & reuse pool -> clean RAR again!
        ht.clear();
        assert!(ht.record_access(&hreg, sub_a, stage_mask::VERTEX, ACCESS_READ).is_none());
        assert!(ht.record_access(&hreg, sub_b, stage_mask::VERTEX, ACCESS_READ).is_none());
    }

    #[test]
    fn r3_written_ranges_and_ro_cache_preserve_raw_war_waw() {
        let mut reg = ResourceRegistry::new(91, MemoryLimits::default());
        let mut heap_desc = make_buffer_desc(
            5000,
            ADRENO740_VA_START + 0x3000_0000,
            256 * 1024,
            91,
            CoherencyMode::OwnedCoherent,
        );
        heap_desc.token.kind = ResourceKind::Heap as u16;
        let heap = reg.register_resource(heap_desc, None, None).unwrap();
        let s0 = reg
            .register_resource(
                make_buffer_desc(5001, ADRENO740_VA_START + 0x3000_0000, 4096, 91, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 0, size: 4096 }),
            )
            .unwrap();
        let s1 = reg
            .register_resource(
                make_buffer_desc(5002, ADRENO740_VA_START + 0x3000_1000, 4096, 91, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 4096, size: 4096 }),
            )
            .unwrap();

        let mut ht = HazardTracker::default();
        // 1. sync_prior_access on empty tracker must not allocate HeapHazardState
        assert!(ht.sync_prior_access(&reg, s0, 0x1, ACCESS_READ).is_none());
        assert_eq!(ht.debug_heap_state_count(), 0);

        // 2. Repeated identical RO accesses hit ro_cache and stay hazard-free
        assert!(ht.record_access(&reg, s0, 0x2, ACCESS_READ).is_none());
        assert!(ht.record_access(&reg, s0, 0x2, ACCESS_READ).is_none());
        assert!(ht.peek_prior_access(&reg, s0, 0x2, ACCESS_READ).is_none());

        // 3. Write to s0 must still detect WAR (first read was recorded before caching!)
        let war = ht.record_access(&reg, s0, 0x4, ACCESS_WRITE).expect("WAR expected");
        assert_eq!(war.src_stages, 0x2);
        assert_eq!(ht.debug_total_written_ranges(), 1);

        // 4. Disjoint read s1 has no hazard; overlapping read s0 detects RAW and clears written_ranges
        assert!(ht.record_access(&reg, s1, 0x2, ACCESS_READ).is_none());
        let raw = ht.record_access(&reg, s0, 0x8, ACCESS_READ).expect("RAW expected");
        assert_eq!(raw.src_stages, 0x4);
        assert!(raw.flush_gpu_writes);
        assert_eq!(ht.debug_total_written_ranges(), 0);

        // 5. clear() recycles HeapHazardState cleanly
        ht.clear();
        assert_eq!(ht.debug_heap_pool_len(), 1);
    }

    #[test]
    fn r4_heap_bbox_btree_split_ro_cache_and_lease_set_fastpath() {
        let mut reg = ResourceRegistry::new(92, MemoryLimits::default());
        let mut heap_desc = make_buffer_desc(
            6000,
            ADRENO740_VA_START + 0x4000_0000,
            4 * 1024 * 1024,
            92,
            CoherencyMode::OwnedCoherent,
        );
        heap_desc.token.kind = ResourceKind::Heap as u16;
        let heap = reg.register_resource(heap_desc, None, None).unwrap();
        let standalone = reg
            .register_resource(
                make_buffer_desc(6999, ADRENO740_VA_START + 0x5000_0000, 4096, 92, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();

        let mut slices = Vec::new();
        for i in 0u64..128 {
            let tok = reg
                .register_resource(
                    make_buffer_desc(
                        6001 + i,
                        ADRENO740_VA_START + 0x4000_0000 + i * 4096,
                        4096,
                        92,
                        CoherencyMode::OwnedCoherent,
                    ),
                    Some(heap),
                    Some(HeapSubRange { heap_token: heap, offset: i * 4096, size: 4096 }),
                )
                .unwrap();
            slices.push(tok);
        }
        // Large spanning slice covering slices[10..14] to verify max_len range narrowing never misses wide ranges.
        let wide = reg
            .register_resource(
                make_buffer_desc(
                    6500,
                    ADRENO740_VA_START + 0x4000_0000 + 10 * 4096,
                    16384,
                    92,
                    CoherencyMode::OwnedCoherent,
                ),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 10 * 4096, size: 16384 }),
            )
            .unwrap();

        let mut ht = HazardTracker::default();
        // Record standalone RO texture/UBO read first.
        assert!(ht.record_access(&reg, standalone, 0x2, ACCESS_READ).is_none());

        // 128 monotonic disjoint writes hit O(1) bbox fast-path -> zero spurious hazards.
        for &tok in &slices {
            assert!(ht.record_access(&reg, tok, 0x4, ACCESS_WRITE).is_none());
        }
        assert_eq!(ht.debug_total_written_ranges(), 128);

        // Standalone RO cache survives all 128 heap writes, and subsequent standalone write still triggers WAR!
        assert!(ht.record_access(&reg, standalone, 0x2, ACCESS_READ).is_none());
        let swar = ht.record_access(&reg, standalone, 0x8, ACCESS_WRITE).expect("standalone WAR expected");
        assert_eq!(swar.src_stages, 0x2);

        // Read middle slice -> detects RAW on only that slice, leaves remaining 127 written slices intact.
        let mid_raw = ht.record_access(&reg, slices[64], 0x2, ACCESS_READ).expect("slice 64 RAW expected");
        assert_eq!(mid_raw.src_stages, 0x4);
        assert_eq!(ht.debug_total_written_ranges(), 127);

        // Wide write overlaps slices[10..14] (WAW), clears them, then reading slice 13 MUST hit RAW from wide!
        let wide_waw = ht.record_access(&reg, wide, 0x10, ACCESS_WRITE).expect("wide WAW expected");
        assert_eq!(wide_waw.src_stages, 0x4);
        let wide_raw = ht.record_access(&reg, slices[13], 0x2, ACCESS_READ).expect("slice 13 RAW from wide expected");
        assert_eq!(wide_raw.src_stages, 0x10);

        // ResourceLeaseSet::add single-lookup idempotent fast-path preserves exact rollback semantics.
        let mut ls = ResourceLeaseSet::default();
        ls.add(standalone, ACCESS_READ);
        ls.begin_tx();
        ls.add(standalone, ACCESS_READ); // idempotent no-op
        ls.add(standalone, ACCESS_WRITE); // upgrades READ -> READ|WRITE
        ls.add(slices[0], ACCESS_READ);
        ls.rollback_tx();
        let after: Vec<_> = ls.iter().collect();
        assert_eq!(after, vec![(standalone, ACCESS_READ)]);
        // Verify MRU was invalidated by rollback_tx: re-adding slices[0] must re-insert it!
        ls.add(slices[0], ACCESS_READ);
        assert_eq!(ls.iter().count(), 2);
        // Verify out-of-order insert + partial RAW clear + pool reuse across clear()
        ht.clear();
        assert_eq!(ht.debug_heap_pool_len(), 1);
        assert!(ht.record_access(&reg, slices[50], 0x4, ACCESS_WRITE).is_none());
        assert!(ht.record_access(&reg, slices[10], 0x4, ACCESS_WRITE).is_none());
        assert!(ht.record_access(&reg, slices[30], 0x4, ACCESS_WRITE).is_none());
        let r30 = ht.record_access(&reg, slices[30], 0x2, ACCESS_READ).expect("slice 30 RAW");
        assert_eq!(r30.src_stages, 0x4);
        assert_eq!(ht.debug_total_written_ranges(), 2);
        assert!(ht.record_access(&reg, slices[10], 0x2, ACCESS_READ).is_some());
        assert!(ht.record_access(&reg, slices[50], 0x2, ACCESS_READ).is_some());
        assert_eq!(ht.debug_total_written_ranges(), 0);
    }

    #[test]
    fn r5_domain_cache_rejects_same_address_registry_replacement_and_reregistration() {
        let mut ht = HazardTracker::default();

        // 1) In-place replacement of ResourceRegistry at the exact same stack address
        // with the exact same address_space_generation and token ID/generation.
        let mut reg = ResourceRegistry::new(77, MemoryLimits::default());
        let addr_before = &reg as *const ResourceRegistry as usize;
        let tok_a = reg
            .register_resource(
                make_buffer_desc(9001, ADRENO740_VA_START + 0x5000_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        // Prime domain_cache with WholeRoot(tok_a).
        assert!(ht.record_access(&reg, tok_a, 0x4, ACCESS_WRITE).is_none());

        // Replace `reg` in place at the exact same memory address with the same as_gen=77,
        // where token 9001 is now a heap sub-allocation aliasing a heap written via another slice.
        reg = ResourceRegistry::new(77, MemoryLimits::default());
        assert_eq!(&reg as *const ResourceRegistry as usize, addr_before);
        let heap = reg
            .register_resource(
                make_buffer_desc(9000, ADRENO740_VA_START + 0x6000_0000, 65536, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let alias_writer = reg
            .register_resource(
                make_buffer_desc(9002, ADRENO740_VA_START + 0x6000_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 0, size: 4096 }),
            )
            .unwrap();
        let tok_a_rebound = reg
            .register_resource(
                make_buffer_desc(9001, ADRENO740_VA_START + 0x6000_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 0, size: 4096 }),
            )
            .unwrap();
        assert_eq!(tok_a_rebound, tok_a);

        ht.clear();
        assert!(ht.record_access(&reg, alias_writer, 0x4, ACCESS_WRITE).is_none());
        // If domain_cache wrongly returned stale WholeRoot(9001) from the old registry at the same
        // pointer, this read would miss the heap RAW hazard against alias_writer!
        let raw = ht
            .record_access(&reg, tok_a_rebound, 0x2, ACCESS_READ)
            .expect("must detect heap RAW after same-address registry replacement");
        assert_eq!(raw.src_stages, 0x4);

        // 2) Same-registry destroy + same-token re-registration with a different heap offset
        // must also invalidate domain_cache via domain_epoch.
        assert!(reg.request_destroy(tok_a_rebound).unwrap());
        let tok_a_moved = reg
            .register_resource(
                make_buffer_desc(9001, ADRENO740_VA_START + 0x6000_1000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 4096, size: 4096 }),
            )
            .unwrap();
        assert_eq!(tok_a_moved, tok_a);
        let alias_writer_2 = reg
            .register_resource(
                make_buffer_desc(9003, ADRENO740_VA_START + 0x6000_1000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 4096, size: 4096 }),
            )
            .unwrap();
        ht.clear();
        assert!(ht.record_access(&reg, alias_writer_2, 0x8, ACCESS_WRITE).is_none());
        let raw2 = ht
            .record_access(&reg, tok_a_moved, 0x2, ACCESS_READ)
            .expect("must detect heap RAW after same-registry token removal + re-registration");
        assert_eq!(raw2.src_stages, 0x8);

        // 3) No `ht.clear()`: read standalone token (caches in ro_cache under whole_gen/dom=0),
        // destroy & re-register same token as a heap sub-allocation, write overlapping heap slice
        // (bumps heap_gen only), then read token again -> MUST NOT hit stale ro_cache!
        ht.clear();
        let tok_ro = reg
            .register_resource(
                make_buffer_desc(9100, ADRENO740_VA_START + 0x7000_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        assert!(ht.record_access(&reg, tok_ro, 0x2, ACCESS_READ).is_none());
        assert!(reg.request_destroy(tok_ro).unwrap());
        let tok_ro_rebound = reg
            .register_resource(
                make_buffer_desc(9100, ADRENO740_VA_START + 0x6000_2000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 8192, size: 4096 }),
            )
            .unwrap();
        assert_eq!(tok_ro_rebound, tok_ro);
        let heap_writer_3 = reg
            .register_resource(
                make_buffer_desc(9101, ADRENO740_VA_START + 0x6000_2000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 8192, size: 4096 }),
            )
            .unwrap();
        // No ht.clear() here! Only heap_gen bumps on this write; ro_cache must still invalidate.
        assert!(ht.record_access(&reg, heap_writer_3, 0x10, ACCESS_WRITE).is_none());
        let raw3 = ht
            .record_access(&reg, tok_ro_rebound, 0x2, ACCESS_READ)
            .expect("must not hit stale ro_cache after destroy+reregister without ht.clear()");
        assert_eq!(raw3.src_stages, 0x10);

        // 4) Same-address ResourceRegistry replacement WITHOUT ht.clear() also invalidates ro_cache.
        let tok_ro2 = reg
            .register_resource(
                make_buffer_desc(9200, ADRENO740_VA_START + 0x7100_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        assert!(ht.record_access(&reg, tok_ro2, 0x2, ACCESS_READ).is_none());
        reg = ResourceRegistry::new(77, MemoryLimits::default());
        assert_eq!(&reg as *const ResourceRegistry as usize, addr_before);
        let heap2 = reg
            .register_resource(
                make_buffer_desc(9201, ADRENO740_VA_START + 0x6100_0000, 65536, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let tok_ro2_rebound = reg
            .register_resource(
                make_buffer_desc(9200, ADRENO740_VA_START + 0x6100_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap2),
                Some(HeapSubRange { heap_token: heap2, offset: 0, size: 4096 }),
            )
            .unwrap();
        let heap2_writer = reg
            .register_resource(
                make_buffer_desc(9202, ADRENO740_VA_START + 0x6100_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                Some(heap2),
                Some(HeapSubRange { heap_token: heap2, offset: 0, size: 4096 }),
            )
            .unwrap();
        assert!(ht.record_access(&reg, heap2_writer, 0x20, ACCESS_WRITE).is_none());
        let raw4 = ht
            .record_access(&reg, tok_ro2_rebound, 0x2, ACCESS_READ)
            .expect("must not hit stale ro_cache after same-address registry replacement without ht.clear()");
        assert_eq!(raw4.src_stages, 0x20);
    }

    #[test]
    fn r6_prepare_scratch_reuse_and_heap_alias_domain_equivalence() {
        use crate::batch_builder::{PrepareScratch, PreparedVecs};
        use crate::render_pass::{RenderPassAttachment, RenderPassDescriptor};
        use native_metal_schema::{LoadAction, NmFenceDependency, PrimitiveType, StoreAction};

        let mut reg = ResourceRegistry::new(77, MemoryLimits::default());
        let mk_tex = |id: u64, va: u64| NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 77,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                size_bytes: 65536,
                align_bytes: 4096,
                address_space_generation: 77,
                flags: 0,
            },
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            layout: ImageLayout::Linear as u16,
            width: 64,
            height: 64,
            stride_bytes: 256,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: ACCESS_READ | ACCESS_WRITE,
                capability_flags: visibility_flags::GMEM_APPROVED_BY_BACKEND,
            },
        };
        let mut heap_desc = make_buffer_desc(
            9500,
            ADRENO740_VA_START + 0x7200_0000,
            262144,
            77,
            CoherencyMode::OwnedCoherent,
        );
        heap_desc.token.kind = ResourceKind::Heap as u16;
        let heap = reg.register_resource(heap_desc, None, None).unwrap();
        let rt_a = reg
            .register_resource(
                mk_tex(9501, ADRENO740_VA_START + 0x7200_0000),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 0, size: 65536 }),
            )
            .unwrap();
        let rt_a_alias = reg
            .register_resource(
                mk_tex(9502, ADRENO740_VA_START + 0x7200_0000),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 0, size: 65536 }),
            )
            .unwrap();
        let rt_b = reg
            .register_resource(
                mk_tex(9503, ADRENO740_VA_START + 0x7201_0000),
                Some(heap),
                Some(HeapSubRange { heap_token: heap, offset: 65536, size: 65536 }),
            )
            .unwrap();
        let vbo = reg
            .register_resource(
                make_buffer_desc(9504, ADRENO740_VA_START + 0x7300_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();
        let ubo = reg
            .register_resource(
                make_buffer_desc(9505, ADRENO740_VA_START + 0x7301_0000, 4096, 77, CoherencyMode::OwnedCoherent),
                None,
                None,
            )
            .unwrap();

        // 1) domains_alias agrees with resources_alias on every pair (same, heap-alias, disjoint heap, unrelated).
        let toks = [heap, rt_a, rt_a_alias, rt_b, vbo, ubo];
        for &a in &toks {
            let da = reg.alias_domain(a);
            for &b in &toks {
                let db = reg.alias_domain(b);
                assert_eq!(
                    reg.domains_alias(a, da, b, db),
                    reg.resources_alias(a, b),
                    "domains_alias mismatch for {:?} vs {:?}",
                    a,
                    b
                );
            }
        }
        assert!(reg.domains_alias(rt_a, reg.alias_domain(rt_a), rt_a_alias, reg.alias_domain(rt_a_alias)));
        assert!(!reg.domains_alias(rt_a, reg.alias_domain(rt_a), rt_b, reg.alias_domain(rt_b)));

        // 2) Reusing PrepareScratch + PreparedVecs across two distinct batches (with fences + passes + draws)
        //    must produce bit-for-bit identical serialized bytes to a fresh scratch/vecs with zero stale leaks.
        let build_plan = |batch_id: u64, target: NmResourceToken, sampled: NmResourceToken, with_fence: bool| {
            let mut plan = CommandPlan::new(batch_id, BackendKind::XnuAdreno, 0, batch_flags::ALLOW_GMEM_BINNING);
            if with_fence {
                plan.add_fence_dependency(NmFenceDependency {
                    token: native_metal_schema::NmFenceToken {
                        backend_kind: BackendKind::XnuAdreno as u32,
                        ctx_id: 2,
                        generation: 77,
                        value: 42,
                    },
                    op_kind: native_metal_schema::FenceOpKind::Wait as u32,
                    stage_mask: native_metal_schema::stage_mask::FRAGMENT,
                });
            }
            plan.blit_copy_buffer(ubo, 0, vbo, 0, 256);
            let rp = RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: target,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0, 0, 0, 0x3F80_0000],
                }],
                depth_stencil_attachment: None,
                render_width: 64,
                render_height: 64,
                sample_count: 1,
                render_mode: native_metal_schema::RenderMode::Gmem,
                stencil_clear_value: 0,
                stencil_flags: 0,
            };
            plan.begin_render_pass_with_desc(rp, true).unwrap();
            plan.set_vertex_buffers(
                vec![VertexBufferBindingSpec {
                    buffer: vbo,
                    offset: 0,
                    stride: 16,
                    per_instance: false,
                }],
                vec![VertexAttributeSpec {
                    buffer_index: 0,
                    offset: 0,
                    format: native_metal_schema::VertexFormat::Float4,
                    dst_regid: 0,
                }],
            )
            .unwrap();
            plan.set_shader_ubo(0, 0, ubo, 0, 256).unwrap();
            plan.set_graphics_bindless_with_refs(0, ubo, vec![(sampled, ACCESS_READ)]).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            plan
        };

        let mut scratch = PrepareScratch::default();
        let mut vecs = PreparedVecs::default();
        let mut cache_reuse = CacheOwnershipTracker::default();

        // Batch 1: with wait fence + rt_a
        let mut p1 = build_plan(100, rt_a, rt_b, true);
        let prep1 = p1
            .prepare_inprocess_in_place_with_scratch(&reg, &mut cache_reuse, 77, &mut scratch, vecs)
            .unwrap();
        let (frozen1, vecs_back) = prep1.serialize_inprocess_into(Vec::new()).unwrap();
        assert_eq!(frozen1.batch_id, 100);
        vecs = vecs_back;

        // Batch 2 (reusing scratch + vecs): NO wait fence, rt_b target + rt_a_alias sampled
        let mut p2_reuse = build_plan(101, rt_b, rt_a_alias, false);
        let prep2_reuse = p2_reuse
            .prepare_inprocess_in_place_with_scratch(&reg, &mut cache_reuse, 77, &mut scratch, vecs)
            .unwrap();
        let (frozen2_reuse, vecs_back2) = prep2_reuse.serialize_inprocess_into(Vec::new()).unwrap();
        assert!(vecs_back2.fits_pool_budget());

        // Reference Batch 2 with completely fresh scratch + vecs
        let mut cache_fresh = CacheOwnershipTracker::default();
        let mut p1_ref = build_plan(100, rt_a, rt_b, true);
        let _ = p1_ref
            .prepare_inprocess_in_place_with_scratch(
                &reg,
                &mut cache_fresh,
                77,
                &mut PrepareScratch::default(),
                PreparedVecs::default(),
            )
            .unwrap()
            .serialize_inprocess_into(Vec::new())
            .unwrap();
        let mut p2_fresh = build_plan(101, rt_b, rt_a_alias, false);
        let (frozen2_fresh, _) = p2_fresh
            .prepare_inprocess_in_place_with_scratch(
                &reg,
                &mut cache_fresh,
                77,
                &mut PrepareScratch::default(),
                PreparedVecs::default(),
            )
            .unwrap()
            .serialize_inprocess_into(Vec::new())
            .unwrap();

        assert_eq!(
            frozen2_reuse.batch_bytes, frozen2_fresh.batch_bytes,
            "reused PrepareScratch/PreparedVecs must serialize identically to fresh scratch/vecs"
        );
    }

    #[test]
    fn r7_ro_cache_stage_mask_and_16_slot_domain_cache_soundness() {
        use native_metal_schema::stage_mask;
        let mut reg = ResourceRegistry::new(88, MemoryLimits::default());
        let mut heap_desc = make_buffer_desc(
            9600,
            ADRENO740_VA_START + 0x7400_0000,
            256 * 1024,
            88,
            CoherencyMode::OwnedCoherent,
        );
        heap_desc.token.kind = ResourceKind::Heap as u16;
        let heap = reg.register_resource(heap_desc, None, None).unwrap();

        let mut subs = Vec::new();
        for i in 0..16u64 {
            let tok = reg
                .register_resource(
                    make_buffer_desc(
                        9601 + i,
                        ADRENO740_VA_START + 0x7400_0000 + i * 4096,
                        4096,
                        88,
                        CoherencyMode::OwnedCoherent,
                    ),
                    Some(heap),
                    Some(HeapSubRange { heap_token: heap, offset: i * 4096, size: 4096 }),
                )
                .unwrap();
            subs.push(tok);
        }

        let mut ht = HazardTracker::default();
        // Alternating VERTEX + FRAGMENT reads across all 16 sub-resources -> zero hazards,
        // populating both 64-slot (id, stage_mask) ro_cache and 16-slot domain_cache.
        for &tok in &subs {
            assert!(ht.record_access(&reg, tok, stage_mask::VERTEX, ACCESS_READ).is_none());
            assert!(ht.record_access(&reg, tok, stage_mask::FRAGMENT, ACCESS_READ).is_none());
            assert!(ht.record_access(&reg, tok, stage_mask::VERTEX, ACCESS_READ).is_none());
            assert!(ht.record_access(&reg, tok, stage_mask::FRAGMENT, ACCESS_READ).is_none());
        }
        // Single written range fast-path (len == 1): write sub[7], verify WAR fires, then RAW fires on BOTH stages,
        // while non-overlapping sub[8] has NO hazard!
        let war = ht
            .record_access(&reg, subs[7], stage_mask::COMPUTE, ACCESS_WRITE)
            .expect("WAR must fire after VS+FS reads");
        assert_ne!(war.src_stages & stage_mask::VERTEX, 0);
        assert_ne!(war.src_stages & stage_mask::FRAGMENT, 0);
        assert!(ht.record_access(&reg, subs[8], stage_mask::FRAGMENT, ACCESS_READ).is_none());
        let raw_vs = ht
            .record_access(&reg, subs[7], stage_mask::VERTEX, ACCESS_READ)
            .expect("RAW must fire on VERTEX read after COMPUTE write (ro_cache invalidated)");
        assert_eq!(raw_vs.src_stages, stage_mask::COMPUTE);
        // After VERTEX synced sub[7], subsequent FRAGMENT read has no remaining RAW.
        assert!(ht.record_access(&reg, subs[7], stage_mask::FRAGMENT, ACCESS_READ).is_none());
    }

    #[test]
    fn adreno830_profile_layout_scanout_and_contract7_gmem_gate() {
        use native_metal_schema::{
            ADRENO740_GMEM_USABLE_BYTES, ADRENO750_CHIP_ID, ADRENO750_GMEM_USABLE_BYTES,
            ADRENO830_CHIP_ID, ADRENO830_GMEM_USABLE_BYTES, ADRENO830_SCANOUT_HEIGHT,
            ADRENO830_SCANOUT_STRIDE_BYTES, ADRENO830_SCANOUT_TOTAL_BYTES,
            ADRENO830_SCANOUT_WIDTH,
        };
        assert_eq!(gmem_usable_bytes_for_chip(ADRENO740_CHIP_ID), ADRENO740_GMEM_USABLE_BYTES);
        assert_eq!(gmem_usable_bytes_for_chip(ADRENO750_CHIP_ID), ADRENO750_GMEM_USABLE_BYTES);
        assert_eq!(gmem_usable_bytes_for_chip(ADRENO830_CHIP_ID), ADRENO830_GMEM_USABLE_BYTES);

        // Contract 7: GMEM planning on A830 explicitly falls back to SYSMEM until Phase 4.
        let mut att = make_buffer_desc(
            9001,
            ADRENO740_VA_START,
            1024 * 1024 * 4,
            1,
            CoherencyMode::OwnedCoherent,
        );
        att.layout = ImageLayout::Linear as u16;
        att.pixel_format = PixelFormat::Bgra8Unorm as u16;
        att.width = 512;
        att.height = 512;
        att.stride_bytes = 512 * 4;
        att.visibility.capability_flags = visibility_flags::GMEM_APPROVED_BY_BACKEND;

        assert!(matches!(
            decide_render_mode_for_pass_mrt_for_chip(
                ADRENO740_CHIP_ID,
                &[(&att, true)],
                &[],
                512,
                512,
                1,
                true,
                false,
            ),
            RenderModeDecision::Gmem { .. }
        ));
        assert_eq!(
            decide_render_mode_for_pass_mrt_for_chip(
                ADRENO830_CHIP_ID,
                &[(&att, true)],
                &[],
                512,
                512,
                1,
                true,
                false,
            ),
            RenderModeDecision::Gmem {
                bin_width: 576,
                bin_height: 512,
                gmem_bytes_per_bin: 576 * 512 * 4,
            }
        );
        assert_eq!(
            decide_render_mode_for_pass_mrt_for_chip(
                0xDEAD_BEEF,
                &[(&att, true)],
                &[],
                512,
                512,
                1,
                true,
                false,
            ),
            RenderModeDecision::Sysmem {
                reason: "gmem_plan_not_implemented_for_chip",
            }
        );

        // Scanout constraints for A830 (OPD2413 Sm8750Dpu: 3392x2400 linear BGRA8, 64B aligned, no UBWC direct).
        let mut a830_fb = make_buffer_desc(
            9002,
            ADRENO740_VA_START,
            u64::from(ADRENO830_SCANOUT_TOTAL_BYTES),
            1,
            CoherencyMode::HostImportExplicitMaint,
        );
        a830_fb.layout = ImageLayout::ScanoutLinear as u16;
        a830_fb.pixel_format = PixelFormat::Bgra8Unorm as u16;
        a830_fb.width = ADRENO830_SCANOUT_WIDTH;
        a830_fb.height = ADRENO830_SCANOUT_HEIGHT;
        a830_fb.stride_bytes = ADRENO830_SCANOUT_STRIDE_BYTES;
        a830_fb.visibility.capability_flags = visibility_flags::SCANOUT_COMPATIBLE;
        assert!(validate_scanout_target_for_chip(ADRENO830_CHIP_ID, &a830_fb).is_ok());

        let mut a830_ubwc_fb = a830_fb;
        a830_ubwc_fb.layout = ImageLayout::Ubwc4 as u16;
        a830_ubwc_fb.visibility.capability_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
        assert!(validate_scanout_target_for_chip(ADRENO830_CHIP_ID, &a830_ubwc_fb).is_err());

        // PipelineCacheKey isolates A740 vs A750 vs A830 digests deterministically.
        let mut key = PipelineCacheKeyInput {
            chip_id: ADRENO740_CHIP_ID,
            compiler_rev: "mesa-85fda3b36405".into(),
            shader_abi: 1,
            shader_content_hash: [0x11; 32],
            function_constants_hash: [0x22; 32],
            attachment_formats: vec![PixelFormat::Bgra8Unorm as u16],
            sample_count: 1,
            linked_function_hashes: vec![],
            missing_linked_functions: vec![],
            resource_layout_hash: [0x33; 32],
            specialization_hash: [0x44; 32],
            driver_feature_bits: 0,
        };
        let d740 = key.compute_digest().unwrap();
        key.chip_id = ADRENO750_CHIP_ID;
        let d750 = key.compute_digest().unwrap();
        key.chip_id = ADRENO830_CHIP_ID;
        let d830 = key.compute_digest().unwrap();
        assert_ne!(d740, d750);
        assert_ne!(d740, d830);
        assert_ne!(d750, d830);
        key.chip_id = 0xDEAD_BEEF;
        assert_eq!(key.compute_digest(), Err(PipelineKeyError::WrongChipId(0xDEAD_BEEF)));
    }

    #[test]
    fn adreno830_12mib_gmem_tile_planner_and_phase4a_ubwc_gate() {
        use crate::layout::{
            compute_tiled63_layout, plan_gmem_tiles_for_profile, ubwc_eligible_for_chip,
            GmemAttachmentCheck, ADRENO830_GMEM_COLOR_CCU_OFFSET, ADRENO830_GMEM_DEPTH_CCU_OFFSET,
            ADRENO830_GMEM_VPC_ATTR_OFFSET, ADRENO830_GMEM_VPC_BV_POS_OFFSET,
            ADRENO830_GMEM_VPC_POS_OFFSET, ADRENO830_NUM_CCU, ADRENO830_NUM_SLICES,
            ADRENO830_TILE_ALIGN_H, ADRENO830_TILE_ALIGN_W, ADRENO830_TILE_MAX_H,
            ADRENO830_TILE_MAX_W,
        };
        use native_metal_schema::{
            ADRENO740_PROFILE, ADRENO830_CHIP_ID, ADRENO830_GMEM_BYTES,
            ADRENO830_GMEM_USABLE_BYTES, ADRENO830_PROFILE,
        };

        // 1. Exact 12 MiB GMEM carveout budget from Mesa 6faf5977 fd6_gmem_cache.h.
        assert_eq!(ADRENO830_PROFILE.num_slices, ADRENO830_NUM_SLICES);
        assert_eq!(ADRENO830_PROFILE.num_ccu, ADRENO830_NUM_CCU);
        assert_eq!(ADRENO830_PROFILE.tile_align_w, ADRENO830_TILE_ALIGN_W);
        assert_eq!(ADRENO830_PROFILE.tile_align_h, ADRENO830_TILE_ALIGN_H);
        assert_eq!(ADRENO830_PROFILE.tile_max_w, ADRENO830_TILE_MAX_W);
        assert_eq!(ADRENO830_PROFILE.tile_max_h, ADRENO830_TILE_MAX_H);
        assert_eq!(ADRENO830_GMEM_DEPTH_CCU_OFFSET, ADRENO830_GMEM_USABLE_BYTES);
        assert_eq!(ADRENO830_GMEM_COLOR_CCU_OFFSET - ADRENO830_GMEM_DEPTH_CCU_OFFSET, 6 * 256 * 1024);
        assert_eq!(ADRENO830_GMEM_VPC_POS_OFFSET - ADRENO830_GMEM_COLOR_CCU_OFFSET, 6 * 16 * 1024);
        assert_eq!(ADRENO830_GMEM_VPC_ATTR_OFFSET - ADRENO830_GMEM_VPC_POS_OFFSET, 6 * 24 * 1024);
        assert_eq!(ADRENO830_GMEM_VPC_BV_POS_OFFSET - ADRENO830_GMEM_VPC_ATTR_OFFSET, 6 * 48 * 1024);
        assert_eq!(ADRENO830_GMEM_BYTES - ADRENO830_GMEM_VPC_BV_POS_OFFSET, 6 * 32 * 1024);

        // 2. 1920x1080 RGBA8 1x fits in a SINGLE tile on A830 12 MiB (whereas A740 3 MiB splits into 4 tiles).
        let mut c_1080 = make_buffer_desc(
            9101,
            ADRENO740_VA_START,
            1920 * 1088 * 4,
            1,
            CoherencyMode::OwnedCoherent,
        );
        c_1080.layout = ImageLayout::Linear as u16;
        c_1080.pixel_format = PixelFormat::Rgba8Unorm as u16;
        c_1080.width = 1920;
        c_1080.height = 1080;
        c_1080.stride_bytes = 1920 * 4;
        c_1080.visibility.capability_flags = visibility_flags::GMEM_APPROVED_BY_BACKEND;

        let chk_1080 = [GmemAttachmentCheck {
            desc: &c_1080,
            needs_load: false,
            needs_store: true,
            is_color: true,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc: None,
        }];
        let p830_1080 = plan_gmem_tiles_for_profile(
            &ADRENO830_PROFILE,
            &chk_1080,
            &[],
            1920,
            1080,
            1,
            true,
            false,
            false,
        )
        .expect("1080p must fit in A830 12 MiB GMEM");
        let p740_1080 = plan_gmem_tiles_for_profile(
            &ADRENO740_PROFILE,
            &chk_1080,
            &[],
            1920,
            1080,
            1,
            true,
            false,
            false,
        )
        .expect("1080p must fit in A740 3 MiB GMEM");
        assert_eq!(p830_1080.total_tiles, 1);
        assert_eq!(p830_1080.bin_width, 1920);
        assert_eq!(p830_1080.bin_height, 1088);
        assert!(p830_1080.gmem_bytes_used <= ADRENO830_GMEM_USABLE_BYTES);
        assert!(p740_1080.total_tiles >= 3);

        // 3. Native OPD2413 3392x2400 RGBA8 + D32F (TILE6_3) splits cleanly into <= 9 tiles on A830.
        let mut c_panel = make_buffer_desc(
            9102,
            ADRENO740_VA_START,
            3392 * 2400 * 4,
            1,
            CoherencyMode::OwnedCoherent,
        );
        c_panel.layout = ImageLayout::Linear as u16;
        c_panel.pixel_format = PixelFormat::Bgra8Unorm as u16;
        c_panel.width = 3392;
        c_panel.height = 2400;
        c_panel.stride_bytes = 3392 * 4;
        c_panel.visibility.capability_flags = visibility_flags::GMEM_APPROVED_BY_BACKEND;

        let ds_t63 = compute_tiled63_layout(3392, 2400, PixelFormat::Depth32Float as u16, 1, 1)
            .expect("D32F TILE6_3 layout");
        let mut ds_panel = make_buffer_desc(
            9103,
            ADRENO740_VA_START + 0x0400_0000,
            ds_t63.total_bo_bytes,
            1,
            CoherencyMode::OwnedCoherent,
        );
        ds_panel.layout = ImageLayout::Tiled6_3 as u16;
        ds_panel.pixel_format = PixelFormat::Depth32Float as u16;
        ds_panel.width = 3392;
        ds_panel.height = 2400;
        ds_panel.stride_bytes = ds_t63.pixel_pitch;
        ds_panel.visibility.capability_flags = visibility_flags::GMEM_APPROVED_BY_BACKEND;

        let chk_panel = [
            GmemAttachmentCheck {
                desc: &c_panel,
                needs_load: false,
                needs_store: true,
                is_color: true,
                skip_stencil_plane: false,
                stencil_plane_only: false,
                explicit_ubwc: None,
            },
            GmemAttachmentCheck {
                desc: &ds_panel,
                needs_load: false,
                needs_store: true,
                is_color: false,
                skip_stencil_plane: false,
                stencil_plane_only: false,
                explicit_ubwc: None,
            },
        ];
        let p830_panel = plan_gmem_tiles_for_profile(
            &ADRENO830_PROFILE,
            &chk_panel,
            &[],
            3392,
            2400,
            1,
            true,
            false,
            false,
        )
        .expect("3392x2400 RGBA8+D32F must fit in A830 12 MiB GMEM");
        assert_eq!(p830_panel.bin_width % ADRENO830_TILE_ALIGN_W, 0);
        assert_eq!(p830_panel.bin_height % ADRENO830_TILE_ALIGN_H, 0);
        assert!(p830_panel.total_tiles >= 4 && p830_panel.total_tiles <= 9);
        assert_eq!(p830_panel.alloc_offsets.len(), 2);
        assert_eq!(p830_panel.alloc_offsets[0], 0);
        assert!(p830_panel.alloc_offsets[1] > 0);
        assert!(p830_panel.gmem_bytes_used <= ADRENO830_GMEM_USABLE_BYTES);

        // 4. 1bpp Stencil8 doubles tile_align_w from 96 -> 192 (Mesa tu_pass.cc:824).
        let s8_t63 = compute_tiled63_layout(512, 512, PixelFormat::Stencil8 as u16, 1, 1).unwrap();
        let mut s8 = make_buffer_desc(
            9104,
            ADRENO740_VA_START + 0x0800_0000,
            s8_t63.total_bo_bytes,
            1,
            CoherencyMode::OwnedCoherent,
        );
        s8.layout = ImageLayout::Tiled6_3 as u16;
        s8.pixel_format = PixelFormat::Stencil8 as u16;
        s8.width = 512;
        s8.height = 512;
        s8.stride_bytes = s8_t63.pixel_pitch;
        s8.visibility.capability_flags = visibility_flags::GMEM_APPROVED_BY_BACKEND;
        let chk_s8 = [GmemAttachmentCheck {
            desc: &s8,
            needs_load: true,
            needs_store: true,
            is_color: false,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc: None,
        }];
        let p830_s8 = plan_gmem_tiles_for_profile(
            &ADRENO830_PROFILE,
            &chk_s8,
            &[],
            512,
            512,
            1,
            true,
            false,
            false,
        )
        .expect("S8 must plan on A830");
        assert_eq!(p830_s8.bin_width % 192, 0);
        assert_eq!(p830_s8.bin_height % 32, 0);

        // 5. Phase 4B Contract 7: live ADRENO830_PROFILE enables GMEM_PLAN + UBWC_DIRECT;
        //    valid UBWC 5.0 surfaces plan cleanly while a locked profile without UBWC_DIRECT fails closed.
        let l_1080_ubwc =
            crate::layout::compute_ubwc5_layout(1920, 1080, PixelFormat::Rgba8Unorm as u16, 1, 1, 1)
                .expect("1080p UBWC 5.0 layout");
        let mut c_ubwc = make_buffer_desc(
            9105,
            ADRENO740_VA_START,
            l_1080_ubwc.total_bo_bytes,
            1,
            CoherencyMode::OwnedCoherent,
        );
        c_ubwc.layout = ImageLayout::Ubwc4 as u16;
        c_ubwc.pixel_format = PixelFormat::Rgba8Unorm as u16;
        c_ubwc.width = 1920;
        c_ubwc.height = 1080;
        c_ubwc.stride_bytes = l_1080_ubwc.pixel_pitch;
        c_ubwc.visibility.capability_flags =
            visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::UBWC_APPROVED_BY_BACKEND;
        assert!(ubwc_eligible_for_chip(ADRENO830_CHIP_ID, &c_ubwc, true));
        let chk_ubwc = [GmemAttachmentCheck {
            desc: &c_ubwc,
            needs_load: false,
            needs_store: true,
            is_color: true,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc: None,
        }];
        let p830_ubwc = plan_gmem_tiles_for_profile(
            &ADRENO830_PROFILE,
            &chk_ubwc,
            &[],
            1920,
            1080,
            1,
            true,
            false,
            true,
        )
        .expect("live ADRENO830_PROFILE must plan GMEM + UBWC 5.0");
        assert_eq!(p830_ubwc.total_tiles, 1);

        let mut locked_a830 = ADRENO830_PROFILE;
        locked_a830.support_flags &= !native_metal_schema::gpu_support_flags::UBWC_DIRECT;
        assert_eq!(
            plan_gmem_tiles_for_profile(
                &locked_a830,
                &chk_ubwc,
                &[],
                1920,
                1080,
                1,
                true,
                false,
                false,
            ),
            Err("ubwc_not_implemented_for_chip")
        );
    }

    #[test]
    fn adreno830_ubwc5_layout_calculator_and_profile_gate() {
        use crate::layout::{
            compute_ubwc4_layout, compute_ubwc5_layout, compute_ubwc5_mip_layout,
            plan_gmem_tiles_for_profile, ubwc5_eligible, ubwc_eligible_for_chip,
            ubwc_eligible_for_profile, validate_explicit_ubwc5_surface, validate_ubwc5_surface,
            GmemAttachmentCheck, Ubwc5Config, ADRENO830_UBWC_HIGHEST_BANK_BIT,
            ADRENO830_UBWC_MACROTILE_MODE, ADRENO830_UBWC_MIN_ACCESS_LENGTH,
            ADRENO830_UBWC_SWIZZLE, ADRENO830_UBWC_UNCOMPRESSED_BYTE, ADRENO830_UBWC_VERSION,
        };
        use crate::resource::ExplicitUbwcMeta;
        use native_metal_schema::{gpu_support_flags, ADRENO830_CHIP_ID, ADRENO830_PROFILE};

        // 1. Locked Sm8750Gpu / Mesa 6faf5977 UBWC 5.0 hardware parameters.
        let cfg = Ubwc5Config::adreno830();
        assert_eq!(cfg.ubwc_version, ADRENO830_UBWC_VERSION);
        assert_eq!(cfg.highest_bank_bit, ADRENO830_UBWC_HIGHEST_BANK_BIT);
        assert_eq!(cfg.ubwc_swizzle, ADRENO830_UBWC_SWIZZLE);
        assert_eq!(cfg.macrotile_mode, ADRENO830_UBWC_MACROTILE_MODE);
        assert_eq!(cfg.min_access_length, ADRENO830_UBWC_MIN_ACCESS_LENGTH);
        assert_eq!(ADRENO830_PROFILE.ubwc_version, 5);
        assert_eq!(ADRENO830_PROFILE.highest_bank_bit, 16);
        assert_eq!(ADRENO830_PROFILE.ubwc_swizzle, 6);
        assert_eq!(ADRENO830_PROFILE.macrotile_mode, 1);
        assert_eq!(ADRENO830_PROFILE.min_access_length, 32);
        assert_eq!(ADRENO830_UBWC_UNCOMPRESSED_BYTE, 0x1F);

        // 2. Exact Mesa 6faf5977 fd6_layout.c geometry for standard 1x/2x/4x formats.
        let l_1080 =
            compute_ubwc5_layout(1920, 1080, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let l4_1080 =
            compute_ubwc4_layout(1920, 1080, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        assert_eq!(l_1080.block_width, 16);
        assert_eq!(l_1080.block_height, 4);
        assert_eq!(l_1080.pixel_pitch, l4_1080.pixel_pitch);
        assert_eq!(l_1080.pixel_height_aligned, l4_1080.pixel_height_aligned);
        assert_eq!(l_1080.pixel_offset, l4_1080.pixel_offset);
        assert_eq!(l_1080.flag_pitch, l4_1080.flag_pitch);
        assert_eq!(l_1080.flag_layer_size, l4_1080.flag_layer_size);
        assert_eq!(l_1080.total_bo_bytes, l4_1080.total_bo_bytes);
        assert_eq!(l_1080.tpl_flag_pitch_reg_val, l_1080.flag_pitch >> 6);
        assert_eq!(l_1080.tpl_flag_pitch_reg_val & !0xFFu32, 0);

        // 3. OPD2413 native 3392x2400 BGRA8 & RGBA16F layouts.
        let l_panel =
            compute_ubwc5_layout(3392, 2400, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        assert_eq!(l_panel.pixel_pitch, 13568);
        assert_eq!(l_panel.pixel_height_aligned, 2400);
        assert_eq!(l_panel.flag_pitch, 256); // align(ceil(3392/16)=212, 64)
        assert_eq!(l_panel.flag_height_aligned, 608); // align(ceil(2400/4)=600, 16)
        assert_eq!(l_panel.flag_layer_size, 155_648); // align(256*608, 4096)
        assert_eq!(l_panel.flag_logw, 8);
        assert_eq!(l_panel.flag_logh, 10);

        let l_hdr =
            compute_ubwc5_layout(1024, 768, PixelFormat::Rgba16Float as u16, 4, 1, 1).unwrap();
        assert_eq!(l_hdr.cpp, 32);
        assert_eq!((l_hdr.block_width, l_hdr.block_height), (4, 2));
        assert_eq!(l_hdr.pitchalign_rel, 5);
        assert_eq!(l_hdr.pixel_pitch, 32768);

        // 4. RG8 1x uses 16x8 block / height_align=32 / pitchalign_rel=1; MSAA 2x/4x switches to 8x4 / 4x4.
        let l_rg8 =
            compute_ubwc5_layout(256, 100, PixelFormat::Rg8Unorm as u16, 1, 1, 1).unwrap();
        assert_eq!((l_rg8.block_width, l_rg8.block_height), (16, 8));
        assert_eq!(l_rg8.pitchalign_rel, 1);
        assert_eq!(l_rg8.pixel_height_aligned, 128);
        let l_rg8_ms4 =
            compute_ubwc5_layout(256, 100, PixelFormat::Rg8Unorm as u16, 4, 1, 1).unwrap();
        assert_eq!((l_rg8_ms4.block_width, l_rg8_ms4.block_height), (4, 4));
        assert_eq!(l_rg8_ms4.cpp, 8);

        // 5. UBWC 5.0 supports SNORM & RGB565 (`ubwc_unorm_snorm_int_compatible=true`, `rgb565=1`).
        for fmt in [
            PixelFormat::R16Snorm,
            PixelFormat::Rg8Snorm,
            PixelFormat::Rg16Snorm,
            PixelFormat::Rgba8Snorm,
            PixelFormat::Rgba16Snorm,
            PixelFormat::B5G6R5Unorm,
            PixelFormat::A1Bgr5Unorm,
            PixelFormat::Abgr4Unorm,
            PixelFormat::Bgr5A1Unorm,
        ] {
            assert!(
                compute_ubwc5_layout(256, 128, fmt as u16, 1, 1, 1).is_some(),
                "expected UBWC 5.0 support for {fmt:?}"
            );
        }

        // 6. Strict hardware rejections: 8bpp 1-plane, RGB9E5, Stencil8, compressed, width < 16, cpp > 32.
        for bad in [
            PixelFormat::A8Unorm,
            PixelFormat::R8Unorm,
            PixelFormat::R8UnormSrgb,
            PixelFormat::R8Snorm,
            PixelFormat::R8Uint,
            PixelFormat::R8Sint,
            PixelFormat::Rgb9E5Float,
            PixelFormat::Stencil8,
            PixelFormat::Bc1Rgba,
            PixelFormat::Bc7RgbaUnorm,
            PixelFormat::Astc4x4Ldr,
            PixelFormat::Gbgr422,
        ] {
            assert!(
                compute_ubwc5_layout(256, 256, bad as u16, 1, 1, 1).is_none(),
                "expected UBWC 5.0 rejection for {bad:?}"
            );
        }
        assert!(compute_ubwc5_layout(8, 256, PixelFormat::Rgba8Unorm as u16, 1, 1, 1).is_none());
        assert!(compute_ubwc5_layout(256, 256, PixelFormat::Rgba32Float as u16, 4, 1, 1).is_none());
        assert!(compute_ubwc5_layout(256, 256, PixelFormat::Rgba32Float as u16, 2, 1, 1).is_some());

        // 7. Multi-mip TILE_ALL UBWC 5.0 & D32F_S8 dual-plane UBWC 5.0.
        let mip =
            compute_ubwc5_mip_layout(300, 200, PixelFormat::Rgba8Unorm as u16, 1, 5, 2).unwrap();
        assert_eq!(mip.mip_levels, 5);
        assert_eq!(mip.layers, 2);
        assert_eq!(mip.base.flag_height_aligned, 64); // mip_levels > 1 -> align(..., 64)
        for lvl in 0..5 {
            assert_eq!(mip.pixel_level_offset[lvl] % 4096, 0);
            assert_eq!(mip.flag_level_offset[lvl] % 4096, 0);
            assert_eq!(mip.flag_level_pitch[lvl] % 64, 0);
        }
        let d32s8 = compute_ubwc5_layout(
            512,
            512,
            PixelFormat::Depth32FloatStencil8 as u16,
            1,
            1,
            1,
        )
        .unwrap();
        let d32 = compute_ubwc5_layout(512, 512, PixelFormat::Depth32Float as u16, 1, 1, 1).unwrap();
        assert!(d32s8.total_bo_bytes > d32.total_bo_bytes);

        // 8. Explicit per-mip validation works even for mip width < 16 under TILE_ALL.
        let mut mip4_desc = make_buffer_desc(
            9201,
            ADRENO740_VA_START + mip.base.pixel_offset + u64::from(mip.pixel_level_offset[4]),
            u64::from(mip.pixel_level_size[4]),
            1,
            CoherencyMode::OwnedCoherent,
        );
        mip4_desc.layout = ImageLayout::Ubwc4 as u16;
        mip4_desc.pixel_format = PixelFormat::Rgba8Unorm as u16;
        mip4_desc.width = 300 >> 4;
        mip4_desc.height = 200 >> 4;
        mip4_desc.stride_bytes = mip.pixel_level_pitch[4];
        let meta = ExplicitUbwcMeta {
            pixel_va: mip4_desc.gpu_addr.va,
            flag_va: ADRENO740_VA_START + u64::from(mip.flag_level_offset[4]),
            flag_pitch: mip.flag_level_pitch[4],
            flag_layer_size: mip.base.flag_layer_size,
        };
        assert!(validate_explicit_ubwc5_surface(&mip4_desc, 1, meta).is_some());

        // 9. Contract 7 (Phase 4): live ADRENO830_PROFILE enables GMEM_PLAN + UBWC_DIRECT;
        //    both live eligibility and GMEM + UBWC 5.0 planning succeed, while a synthetic locked
        //    profile with UBWC_DIRECT cleared still fails closed.
        let mut c_ubwc = make_buffer_desc(
            9202,
            ADRENO740_VA_START,
            l_1080.total_bo_bytes,
            1,
            CoherencyMode::OwnedCoherent,
        );
        c_ubwc.layout = ImageLayout::Ubwc4 as u16;
        c_ubwc.pixel_format = PixelFormat::Bgra8Unorm as u16;
        c_ubwc.width = 1920;
        c_ubwc.height = 1080;
        c_ubwc.stride_bytes = l_1080.pixel_pitch;
        c_ubwc.visibility.capability_flags =
            visibility_flags::GMEM_APPROVED_BY_BACKEND | visibility_flags::UBWC_APPROVED_BY_BACKEND;

        assert!(validate_ubwc5_surface(&c_ubwc, 1).is_some());
        assert!(ubwc5_eligible(&c_ubwc, true));
        assert!(ubwc_eligible_for_chip(ADRENO830_CHIP_ID, &c_ubwc, true));
        assert!(ubwc_eligible_for_profile(&ADRENO830_PROFILE, &c_ubwc, true, true));

        let chk = [GmemAttachmentCheck {
            desc: &c_ubwc,
            needs_load: false,
            needs_store: true,
            is_color: true,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc: None,
        }];
        let plan = plan_gmem_tiles_for_profile(
            &ADRENO830_PROFILE,
            &chk,
            &[],
            1920,
            1080,
            1,
            true,
            false,
            true,
        )
        .expect("live ADRENO830_PROFILE must plan GMEM + UBWC 5.0");
        assert_eq!(plan.total_tiles, 1);
        assert_eq!((plan.bin_width, plan.bin_height), (1920, 1088));

        let mut locked_a830 = ADRENO830_PROFILE;
        locked_a830.support_flags &= !(gpu_support_flags::GMEM_PLAN | gpu_support_flags::UBWC_DIRECT);
        assert!(!ubwc_eligible_for_profile(&locked_a830, &c_ubwc, true, true));
        assert!(plan_gmem_tiles_for_profile(
            &locked_a830,
            &chk,
            &[],
            1920,
            1080,
            1,
            true,
            false,
            true,
        )
        .is_err());
    }
}
