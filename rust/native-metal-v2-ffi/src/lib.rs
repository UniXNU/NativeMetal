// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Coarse-grained C FFI staticlib (`libnative_metal_v2_ffi.a`) for `NativeAdrenoMetalV2.bundle`.
//!
//! Enforces Contract 4:
//! - Coarse-grained calls ONLY (device, resource alloc/import/free, batch submit/wait, priority, status).
//! - EVERY `extern "C"` entry point wraps its body in `std::panic::catch_unwind` (never unwinds across C/ObjC).
//! - ZERO `metal2vulkan`, Vulkan, or Turnip runtime references.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
use backend_xnu_adreno::IbSubmitSegment;
use backend_xnu_adreno::{Ib2Patch, ScopedImportAccess, XnuAdrenoBackend};
use metal_plan::{
    compute_linear_mip_layout, compute_tiled63_mip_layout, AtomicBloom128K, BatchLifecycleManager,
    CacheAction, CacheOwnershipTracker,
    CommandPlan, ComputePipelineReflectionPayload, DepthStencilState, GpuBackendPrimitives,
    MemoryLimits, PipelineCacheKeyInput, RenderPassAttachment,
    RenderPipelineMrtExt, RenderPipelineMrtState, RenderPipelineState, ResourceAllocRequest,
    ResourceRegistry, ScissorRect, VertexAttributeSpec, VertexBufferBindingSpec, ViewportRect,
    ACCESS_READ, ACCESS_WRITE,
};
use native_metal_schema::{
    BackendKind, BlendFactor, BlendOp, CoherencyMode, CompareFunc, CullMode, ImageLayout,
    IndexType, LoadAction, NmFenceToken, NmFsPrefetchCmd, NmFsPrefetchPayload, NmGpuAddress,
    NmIbSegmentDesc, NmRenderPipelineExt2Payload, NmRenderPipelineLinkageExtPayload,
    NmResourceDescriptor, NmResourceToken, NmVisibilityContract, PixelFormat, PrimitiveType,
    RenderMode, ResourceKind, StoreAction, VertexFormat, VisibilityResultMode,
    VisibilityResultType, DEFAULT_CHIP_ID, ADRENO740_GMEM_BYTES,
};

const MAX_BINDLESS_REFS: u32 = 4096;
const MAX_CACHE_ATTACHMENT_FORMATS: u32 = 64;
const MAX_CACHE_LINKED_HASHES: u32 = 4096;

/// Desktop macOS IB emission limits matching Adreno 740/750 CP_INDIRECT_BUFFER (20-bit dword count)
/// and XNU NativeAdrenoUserClient (SubmitMaxIbBytes = 0xfffff * 4 = ~4 MiB per IB segment).
const DESKTOP_MAX_DWORDS_PER_IB: u32 = 1_000_000; // ~3.8 MiB per IB segment (fits 20-bit CP_INDIRECT_BUFFER)
const DESKTOP_MAX_BO_REFS_PER_IB: u32 = 65_536;
const DESKTOP_MAX_RELOCS_PER_IB: u32 = 1_048_576;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
const DESKTOP_MAX_SEGMENTS: u32 = 128;

/// Desktop macOS resident memory quota for `ResourceRegistry` (tracks driver-owned wired GPU BOs
/// only, excluding host-imported memory). Scales dynamically with unified RAM on macOS
/// (`48%` at <= 10 GiB visible RAM, `55%` above 10 GiB, clamped to `[4 GiB, 8 GiB]`), with an
/// optional `NATIVE_METAL_MAX_RESIDENT_MIB` override.
const DESKTOP_MIN_RESIDENT_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB
#[allow(dead_code)]
const DESKTOP_MAX_RESIDENT_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB

fn desktop_resident_quota_bytes() -> u64 {
    if let Ok(val) = std::env::var("NATIVE_METAL_MAX_RESIDENT_MIB") {
        if let Ok(mib) = val.trim().parse::<u64>() {
            if mib >= 512 {
                return mib.saturating_mul(1024 * 1024);
            }
        }
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const core::ffi::c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *mut c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut memsize: u64 = 0;
        let mut len = core::mem::size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut memsize as *mut u64).cast::<c_void>(),
                &mut len,
                core::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && memsize > 0 {
            let pct = if memsize <= 10 * 1024 * 1024 * 1024 { 48 } else { 55 };
            let scaled = (memsize / 100).saturating_mul(pct);
            return scaled.clamp(DESKTOP_MIN_RESIDENT_BYTES, DESKTOP_MAX_RESIDENT_BYTES);
        }
    }
    DESKTOP_MIN_RESIDENT_BYTES
}
const DESKTOP_MAX_INFLIGHT_BATCHES: usize = 256;
const DESKTOP_MAX_RECLAIMABLE_POOL_BYTES: u64 = 256 * 1024 * 1024;
/// Default byte budget for BOs deferred in pending_fence_bo_frees before pressure-driven reclamation.
const PENDING_FENCE_BO_FREE_MAX_BYTES: u64 = 64 * 1024 * 1024;
const DESKTOP_MAX_BINDLESS_DESCRIPTORS: u32 = 131_072;

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
type ActiveTransport = backend_xnu_adreno::transport::iokit::IoKitAdrenoTransport;
#[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
type ActiveTransport = backend_xnu_adreno::transport::MockXnuTransport;

// Direct C ABI symbols provided by `libpm4_a740.a` and `libcompiler_shim.a` when linked into
// `NativeAdrenoMetal.bundle` on macOS (`bl _nm_pm4_a740_emit_batch` — zero indirect PAC hazards).
#[allow(dead_code)]
const NM_PM4_EMIT_FLAG_GMEM_IB2: u32 = 1 << 0;
#[allow(dead_code)]
const NM_PM4_EMIT_FLAG_NO_RELOC_TABLES: u32 = 1 << 1;

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
const NM_PM4_LRZ_MAX_SLOTS: usize = 12;

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NmPm4LrzSlot {
    depth_va: u64,
    lrz_buf_va: u64,
    last_use_seq: u64,
    width: u32,
    height: u32,
    pixel_format: u32,
    clear_depth_bits: u32,
    valid: u8,
    prev_dir: u8,
    disable_write_for_rp: u8,
    color_written_with_z_test: u8,
    reserved: u32,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NmPm4LrzTracker {
    seq: u64,
    slot_bytes: u32,
    flags: u32,
    slots: [NmPm4LrzSlot; NM_PM4_LRZ_MAX_SLOTS],
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
#[repr(C)]
struct NmPm4EmitConfig {
    max_dwords_per_ib: u32,
    max_bo_refs_per_ib: u32,
    max_relocs_per_ib: u32,
    max_segments: u32,
    chip_id: u32,
    flags: u32,
    lrz_scratch_va: u64,
    lrz_scratch_bytes: u32,
    reserved_lrz: u32,
    lrz_tracker: *mut NmPm4LrzTracker,
    vsc_bo_va: u64,
    vsc_bo_bytes: u32,
    reserved_vsc: u32,
    event_va: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NmPm4OqConfig {
    scratch_va: u64,
    scratch_bytes: u32,
    reserved: u32,
    scratch_token: NmResourceToken,
}

#[inline]
fn build_nm_pm4_oq_config(oq_scratch: Option<(NmResourceToken, u64, u32)>) -> Option<NmPm4OqConfig> {
    let (scratch_token, scratch_va, scratch_bytes) = oq_scratch?;
    if scratch_va == 0 || scratch_bytes < 32 {
        return None;
    }
    Some(NmPm4OqConfig {
        scratch_va,
        scratch_bytes,
        reserved: 0,
        scratch_token,
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct NmPm4Ib2Patch {
    segment_index: u32,
    ib1_word_offset: u32,
    ib2_word_offset: u32,
    ib2_word_count: u32,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
#[repr(C)]
struct NmPm4SegmentedResult {
    words: *mut u32,
    word_count: u32,
    _pad0: u32,
    segments: *mut native_metal_schema::NmIbSegmentDesc,
    segment_count: u32,
    _pad1: u32,
    bo_refs: *mut NmResourceToken,
    bo_ref_count: u32,
    _pad2: u32,
    relocs: *mut native_metal_schema::NmRelocEntry,
    reloc_count: u32,
    _pad3: u32,
    fences: *mut native_metal_schema::NmFenceDependency,
    fence_count: u32,
    _pad4: u32,
    ib2_words: *mut u32,
    ib2_word_count: u32,
    _pad5: u32,
    ib2_patches: *mut NmPm4Ib2Patch,
    ib2_patch_count: u32,
    _pad6: u32,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
const NM_PM4_VIEW_FLAG_TRUSTED_INPROCESS: u32 = 1 << 0;

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
#[repr(C)]
struct NmCommandBatchView {
    feature_bits: u64,
    address_space_generation: u64,
    batch_id: u64,
    backend_kind: u32,
    flags: u32,
    view_flags: u32,
    command_count: u32,
    resource_count: u32,
    reloc_count: u32,
    fence_count: u32,
    payload_bytes: u32,
    commands: *const native_metal_schema::NmCommandRecord,
    resources: *const NmResourceDescriptor,
    relocs: *const native_metal_schema::NmRelocEntry,
    fences: *const native_metal_schema::NmFenceDependency,
    payload: *const u8,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
#[repr(C)]
struct NmPm4DirectRingTarget {
    ring_cpu_ptr: *mut u8,
    ring_gpu_iova: u64,
    ring_capacity_bytes: u32,
    out_used_bytes: u32,
    out_ib1_bytes: u32,
    out_seg_flags: u32,
    out_direct_used: u32,
    out_saw_fb_candidate: u32,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
unsafe extern "C" {
    fn nm_pm4_a740_emit_batch_inprocess_borrowed(
        batch_bytes: *const u8,
        batch_len: usize,
        expected_as_generation: u64,
        config: *const NmPm4EmitConfig,
        out_result: *mut NmPm4SegmentedResult,
    ) -> i32;
    fn nm_pm4_a740_emit_batch_inprocess_borrowed_with_oq(
        batch_bytes: *const u8,
        batch_len: usize,
        expected_as_generation: u64,
        config: *const NmPm4EmitConfig,
        oq_config: *const NmPm4OqConfig,
        out_result: *mut NmPm4SegmentedResult,
    ) -> i32;
    fn nm_pm4_a740_emit_batch_view_inprocess_borrowed_with_oq(
        view: *const NmCommandBatchView,
        expected_as_generation: u64,
        config: *const NmPm4EmitConfig,
        oq_config: *const NmPm4OqConfig,
        direct_ring: *mut NmPm4DirectRingTarget,
        out_result: *mut NmPm4SegmentedResult,
    ) -> i32;
    fn nm_pm4_a740_release_borrowed();
    fn nm_pm4_a740_take_last_failure(
        site_out: *mut core::ffi::c_char,
        site_cap: usize,
        cmd_index_out: *mut u32,
        opcode_out: *mut u32,
    ) -> i32;
    fn nm_pm4_a740_last_error_detail() -> *const core::ffi::c_char;
    fn nm_pm4_a740_compile_pso_draw_state(
        pl: *const native_metal_schema::NmRenderPipelinePayload,
        mrt_ext: *const native_metal_schema::NmRenderPipelineMrtExtPayload,
        link_ext: *const native_metal_schema::NmRenderPipelineLinkageExtPayload,
        ext2: *const native_metal_schema::NmRenderPipelineExt2Payload,
        out_words: *mut u32,
        out_capacity_words: u32,
        out_word_count: *mut u32,
    ) -> i32;
    fn nm_pm4_a740_compile_icb_pipeline(
        pl: *const native_metal_schema::NmRenderPipelinePayload,
        mrt_ext: *const native_metal_schema::NmRenderPipelineMrtExtPayload,
        link_ext: *const native_metal_schema::NmRenderPipelineLinkageExtPayload,
        ext2: *const native_metal_schema::NmRenderPipelineExt2Payload,
        extra: *mut core::ffi::c_void,
        out_words: *mut u32,
        out_capacity_words: u32,
        out_word_count: *mut u32,
    ) -> i32;
    fn nm_pm4_a740_compile_pso_draw_state_binning(
        pl: *const native_metal_schema::NmRenderPipelinePayload,
        mrt_ext: *const native_metal_schema::NmRenderPipelineMrtExtPayload,
        link_ext: *const native_metal_schema::NmRenderPipelineLinkageExtPayload,
        ext2: *const native_metal_schema::NmRenderPipelineExt2Payload,
        out_words: *mut u32,
        out_capacity_words: u32,
        out_word_count: *mut u32,
    ) -> i32;
    fn nm_pm4_a740_profile_arm(ts_bo_va: u64, max_slots: u32);
    fn nm_pm4_a740_profile_take(
        out_entries: *mut NmPm4PassProfileEntry,
        max_entries: u32,
        out_total_slots: *mut u32,
        out_batch_start_slot: *mut u32,
        out_batch_end_slot: *mut u32,
    ) -> u32;
    fn nm_pm4_a740_linear_fb_adapt_arm(
        promote_sigs: *const u64,
        promote_count: u32,
        cooldown_sigs: *const u64,
        cooldown_count: u32,
        probe_ts_va: u64,
        max_slots: u32,
    );
    fn nm_pm4_a740_linear_fb_adapt_take(
        out_probes: *mut NmPm4LinearFbProbeEntry,
        max_probes: u32,
        out_saw_candidate: *mut u32,
    ) -> u32;
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NmPm4LinearFbProbeEntry {
    sig: u64,
    start_slot: u32,
    end_slot: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct LinearFbAdaptSlot {
    sig: u64,
    promote_gmem: bool,
    gmem_ttl: u16,
    cooldown: u16,
}

#[derive(Default)]
struct LinearFbAdaptTracker {
    seen_candidate: bool,
    probe_bo: Option<(u64, NmResourceToken, u64, usize)>,
    pending: Option<(u64, Vec<NmPm4LinearFbProbeEntry>)>,
    slots: [LinearFbAdaptSlot; 16],
}

impl LinearFbAdaptTracker {
    fn upsert(&mut self, sig: u64, promote_gmem: bool, gmem_ttl: u16, cooldown: u16) {
        if sig == 0 {
            return;
        }
        if let Some(s) = self.slots.iter_mut().find(|s| s.sig == sig) {
            s.promote_gmem = promote_gmem;
            s.gmem_ttl = gmem_ttl;
            s.cooldown = cooldown;
            return;
        }
        if let Some(s) = self.slots.iter_mut().find(|s| s.sig == 0) {
            *s = LinearFbAdaptSlot { sig, promote_gmem, gmem_ttl, cooldown };
            return;
        }
        if let Some(s) = self.slots.iter_mut().find(|s| !s.promote_gmem) {
            *s = LinearFbAdaptSlot { sig, promote_gmem, gmem_ttl, cooldown };
            return;
        }
        self.slots[0] = LinearFbAdaptSlot { sig, promote_gmem, gmem_ttl, cooldown };
    }

    fn tick_and_collect(&mut self) -> ([u64; 16], u32, [u64; 16], u32) {
        let mut prom = [0u64; 16];
        let mut prom_n = 0u32;
        let mut cool = [0u64; 16];
        let mut cool_n = 0u32;
        for s in &mut self.slots {
            if s.sig == 0 {
                continue;
            }
            if s.promote_gmem {
                if s.gmem_ttl > 0 {
                    s.gmem_ttl -= 1;
                    prom[prom_n as usize] = s.sig;
                    prom_n += 1;
                } else {
                    // TTL expired: let 1 SYSMEM frame re-probe to detect window shrink/close.
                    s.promote_gmem = false;
                    s.cooldown = 0;
                }
            } else if s.cooldown > 0 {
                s.cooldown -= 1;
                cool[cool_n as usize] = s.sig;
                cool_n += 1;
            }
        }
        (prom, prom_n, cool, cool_n)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NmPm4PassProfileEntry {
    kind: u32,
    width: u32,
    height: u32,
    draws: u16,
    mrt: u16,
    tiles: u16,
    flags: u16,
    c0_fmt: u16,
    ds_fmt: u16,
    ts_start_slot: u32,
    ts_end_slot: u32,
    barriers_before: u32,
    fs_stats: u32,
}

pub const NM_V2_OK: i32 = 0;
pub const NM_V2_ERR_INVALID_ARG: i32 = -1;
pub const NM_V2_ERR_BACKEND: i32 = -2;
pub const NM_V2_ERR_PLAN: i32 = -3;
pub const NM_V2_ERR_EMIT: i32 = -4;
pub const NM_V2_ERR_UNSUPPORTED: i32 = -5;
pub const NM_V2_ERR_FAULT: i32 = -6;
pub const NM_V2_ERR_TIMEOUT: i32 = -10;
pub const NM_V2_ERR_NO_RESOURCES: i32 = -11;
pub const NM_V2_ERR_DISPLAY_CANCELLED: i32 = -12;
pub const NM_V2_ERR_PANIC: i32 = -99;

const K_IORETURN_TIMEOUT: i32 = -536_870_186;
const K_IORETURN_NO_RESOURCES: i32 = 0xe000_02beu32 as i32; // -536_870_210
const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32; // -536_870_206
const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;  // -536_870_201

#[cold]
#[inline(never)]
fn record_submit_error(
    g: &mut DeviceInner,
    err: &backend_xnu_adreno::XnuAdrenoError,
) -> i32 {
    if g.backend.is_scanout_display_cancel_error(err) {
        g.last_error = format!("submit_ibs display cancelled (pre-submit): {:?}", err);
        NM_V2_ERR_DISPLAY_CANCELLED
    } else {
        g.last_error = format!("submit_ibs failed: {:?}", err);
        NM_V2_ERR_BACKEND
    }
}

fn map_ubwc_metadata_err(err: &backend_xnu_adreno::XnuAdrenoError) -> i32 {
    match err {
        backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. }
            if *status == K_IORETURN_NO_RESOURCES => NM_V2_ERR_NO_RESOURCES,
        backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. }
            if *status == K_IORETURN_UNSUPPORTED => NM_V2_ERR_UNSUPPORTED,
        backend_xnu_adreno::XnuAdrenoError::UnsupportedMethod(_) => NM_V2_ERR_UNSUPPORTED,
        backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. }
            if *status == K_IORETURN_BAD_ARGUMENT => NM_V2_ERR_INVALID_ARG,
        backend_xnu_adreno::XnuAdrenoError::InvalidArgument(_) => NM_V2_ERR_INVALID_ARG,
        _ => NM_V2_ERR_BACKEND,
    }
}
static NEXT_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2DeviceInfo {
    pub chip_id: u32,
    pub gmem_bytes: u32,
    pub gpu_core_count: u32,
    pub owned_coherent: u32,
    pub va_start: u64,
    pub va_size: u64,
    pub max_bo_bytes: u64,
    pub address_space_generation: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2ResourceInfo {
    pub token_id: u64,
    pub token_generation: u32,
    pub token_kind: u16,
    pub token_flags: u16,
    pub gpu_va: u64,
    pub size_bytes: u64,
    pub cpu_ptr: *mut c_void,
    pub coherency_mode: u32,
    pub stride_bytes: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2MemoryStats {
    pub allocated_bytes: u64,
    pub resident_bytes: u64,
    pub inflight_bytes: u64,
    pub reclaimable_bytes: u64,
    pub retired_count: u64,
    pub active_resources: u32,
    pub inflight_batches: u32,
}

/// `NmV2ImportSeed::reserved` flag marking a verified `StorageModeManaged`-only NoCopy root BO
/// (every view on the root uses `MTLStorageModeManaged`, so CPU writes strictly flow through
/// `didModifyRange:` -> `nm_v2_resource_mark_cpu_written`).
pub const NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY: u32 = 1;

/// Commit-time `IOSurfaceGetSeed()` / Managed NoCopy snapshot for upstream `UniXNU/Adreno740`
/// Method 19 `P0-B1` (`NativeAdrenoAbiSubmitManifest` `cpu_tag` `impw` cache-clean skip) and
/// R15-1 userspace Managed NoCopy `make_gpu_visible` dcache-clean skip.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2ImportSeed {
    pub token_id: u64,
    pub seed: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2TelemetrySnapshot {
    pub gmem_pass_count: u64,
    pub sysmem_pass_count: u64,
    pub ubwc_alloc_count: u64,
    pub linear_alloc_count: u64,
    pub tiled_alloc_count: u64,
    pub ubwc_pass_count: u64,
    pub cache_clean_calls: u64,
    pub cache_clean_bytes: u64,
    pub cache_invalidate_calls: u64,
    pub cache_invalidate_bytes: u64,
    pub submit_count: u64,
    pub completed_count: u64,
    pub last_submit_ns: u64,
    pub last_complete_ns: u64,
    pub allocated_bytes: u64,
    pub resident_bytes: u64,
    pub inflight_bytes: u64,
    pub gmem_fused_pass_count: u64,
    pub active_resources: u32,
    pub inflight_batches: u32,
}

#[derive(Debug, Default, Clone, Copy)]
struct DeviceTelemetry {
    gmem_pass_count: u64,
    gmem_fused_pass_count: u64,
    sysmem_pass_count: u64,
    ubwc_alloc_count: u64,
    linear_alloc_count: u64,
    tiled_alloc_count: u64,
    ubwc_pass_count: u64,
    cache_clean_calls: u64,
    cache_clean_bytes: u64,
    cache_invalidate_calls: u64,
    cache_invalidate_bytes: u64,
    submit_count: u64,
    completed_count: u64,
    last_submit_ns: u64,
    last_complete_ns: u64,
}

/// Status codes returned via `out_status` of `nm_v2_resource_destroy_ex`.
pub const NM_V2_DESTROY_FREED: u32 = 0;
pub const NM_V2_DESTROY_PENDING: u32 = 1;
pub const NM_V2_DESTROY_FAILED: u32 = 2;

const VIEW_TOKEN_TAG: u64 = 1u64 << 62;

type ExRootKey = (u64, u32, u16, u16);

fn ex_root_key(tok: NmResourceToken) -> ExRootKey {
    (tok.id, tok.generation, tok.kind, tok.flags)
}

struct DeviceInner {
    backend: XnuAdrenoBackend<ActiveTransport>,
    registry: ResourceRegistry,
    lifecycle: BatchLifecycleManager,
    cache: CacheOwnershipTracker,
    last_submitted_fence: u64,
    last_completed_fence: u64,
    #[cfg(feature = "host-mock")]
    force_wait_timeout: bool,
    start_time: std::time::Instant,
    telemetry: DeviceTelemetry,
    /// Maps aliased view token id -> owning root BO token (for cache maintenance & non-BO retire).
    view_to_root: metal_plan::FxHashMap<u64, NmResourceToken>,
    /// Subset of `view_to_root` whose owning root BO is an imported/host BO (empty for GPU-private
    /// textures/heaps, letting Phase 3 skip 300-500 coherent read-only view probes per submit).
    imported_view_ids: metal_plan::FxHashSet<u64>,
    /// Tracks explicit MSAA sample count for tiled resources (default 1 when absent).
    tiled_sample_counts: metal_plan::FxHashMap<u64, u32>,
    /// Exact submitted fence tokens keyed by fence value so address-space generation bumps never
    /// strand older-generation leases or `pending_ex_roots` receipts on subsequent waits.
    submitted_fences: BTreeMap<u64, NmFenceToken>,
    /// Root BO tokens whose `free_bo()` returned an error and must be retried until freed.
    pending_bo_free_retries: Vec<NmResourceToken>,
    /// Owned root BOs destroyed with zero explicit leases while GPU fences were still in flight;
    /// kept mapped in SMMU until `retire_fence` completes so Tier-2 bindless shaders referencing
    /// them via `gpuAddress`/`gpuResourceID` can never hit a use-after-unmap translation fault.
    pending_fence_bo_frees: BTreeMap<u64, Vec<(NmResourceToken, u64)>>,
    /// Total bytes currently held across all entries in pending_fence_bo_frees.
    pending_fence_bo_free_bytes: u64,
    /// Byte budget on pending_fence_bo_frees before pressure-driven fence wait/reclamation triggers.
    pending_fence_bo_free_budget_bytes: u64,
    /// Per-root-BO last_submitted_fence snapshot at registration time (zero submits since creation => immediate free).
    root_created_fence: metal_plan::FxHashMap<u64, u64>,
    /// Per-root-BO highest submitted fence value that leased this root BO or any of its views.
    root_last_use_fence: metal_plan::FxHashMap<u64, u64>,
    /// Per-address_space_generation count of unlocked tunnel submits executing outside DeviceInner lock.
    inflight_unlocked_submits: BTreeMap<u32, u32>,
    /// Per-address_space_generation root BOs destroyed while an unlocked tunnel submit was in flight;
    /// promoted into pending_fence_bo_frees once that generation's submit commits or fails.
    pending_submit_bo_frees: BTreeMap<u32, Vec<(NmResourceToken, u64)>>,
    /// Root BO tokens whose unlocked tunnel free has been prepared (prepare_free_bo) and not yet
    /// completed by finish_free_bo; prevents concurrent destroy_ex polls from losing PENDING status.
    inflight_unlocked_bo_frees: BTreeSet<ExRootKey>,
    /// Root BOs that returned `NM_V2_DESTROY_PENDING` or `FAILED` from `nm_v2_resource_destroy_ex`.
    pending_ex_roots: BTreeSet<ExRootKey>,
    /// Root BOs from `pending_ex_roots` whose kernel `BO_FREE` subsequently succeeded on retire/retry.
    retired_freed_ex_roots: BTreeSet<ExRootKey>,
    /// Active pending `"UBWP"` transactions keyed by `(anchor_root_id, ubwc_gen)` ->
    /// `(anchor_root_tok, comp_root_tok)` so deferred destruction of either endpoint prevents
    /// `commit_ubwc_companion` from promoting a destroyed companion to `Ready`.
    pending_ubwc_companions: BTreeMap<(u64, u64), (NmResourceToken, NmResourceToken)>,
    /// Per-root-BO monotonic in-process CPU write generation for `P0-B1` `cpu_tag` construction
    /// and R15-1 Managed NoCopy Phase 3 `make_gpu_visible` tracking.
    root_cpu_write_gen: metal_plan::FxHashMap<u64, u32>,
    /// R15-1: Last `root_cpu_write_gen` successfully cleaned via `backend.make_gpu_visible(root)`.
    /// Updated strictly in Phase 3 AFTER `make_gpu_visible` returns `Ok(())`.
    root_cleaned_cpu_gen: metal_plan::FxHashMap<u64, u32>,
    /// R16-1: Pending dirty byte range on a root BO for range-scoped Managed NoCopy `dc cvac`
    /// (`None` = full BO dirty; `Some((start, end))` = union of `didModifyRange:` intervals).
    root_dirty_byte_range: metal_plan::FxHashMap<u64, DirtyByteRange>,
    /// R15-1: Reusable Phase 3 set of verified Managed NoCopy root IDs for O(1) lookup.
    managed_roots_phase3: metal_plan::FxHashSet<u64>,
    /// Lazily allocated persistent 2 MiB zeroed scratch BO for Sysmem Hardware LRZ:
    /// `(as_generation, token, gpu_va, size_bytes)`.
    lrz_scratch_bo: Option<(u64, NmResourceToken, u64, u32)>,
    /// A6xx cache events write a sequence number nobody reads: (address space, address).
    event_bo: Option<(u64, u64)>,
    lrz_last_used: Option<std::time::Instant>,
    /// Active commits that captured `lrz_scratch_bo` VA in Phase 1 before Phase 3 fence push.
    lrz_commit_pins: u32,
    pending_lrz_bo_frees: Vec<NmResourceToken>,
    /// Lazily allocated persistent 82 MiB double-buffered BO for Adreno 740/750 Hardware VSC
    /// Binning (BV + BR): `(as_generation, token, gpu_va, size_bytes)`.
    vsc_bo: Option<(u64, NmResourceToken, u64, u32)>,
    vsc_last_used: Option<std::time::Instant>,
    /// Active commits that captured `vsc_bo` VA in Phase 1 before Phase 3 fence push.
    vsc_commit_pins: u32,
    pending_vsc_bo_frees: Vec<NmResourceToken>,
    /// Lazily allocated 16 KiB BO for NATIVE_METAL_PROFILE_PASSES=1 hardware CP timestamps:
    /// `(as_generation, token, gpu_va, cpu_ptr_usize)`.
    profile_ts_bo: Option<(u64, NmResourceToken, u64, usize, u64)>,
    /// Non-blocking hardware-timestamp-guided GMEM promoter for large LINEAR FB-fetch passes.
    linear_fb_adapt: LinearFbAdaptTracker,
    /// Freed BO `(va, size_bytes)` ranges pending cross-pass LRZ slot invalidation in Phase 2.
    pending_lrz_invalidations: Vec<(u64, u64)>,
    /// Bounded diagnostic detail string for the most recent failed FFI call on this device.
    last_error: String,
    /// Shared leaf-locked batch/buffer pools (never held across `inner`, avoiding `d.inner` contention
    /// on `nm_v2_batch_create` and pool check-ins).
    pools: std::sync::Arc<Mutex<BatchPools>>,
    /// Shared highest retired fence atomic (same `Arc` as `NmV2Device::retired_fence`) updated on
    /// every `retire_completed_fences_up_to_collecting` so `nm_v2_wait_fence` hits its 0-lock fast path.
    retired_fence: Arc<AtomicU64>,
    /// Monotonic device-wide Bloom filter of every `token.id` ever given an `ACCESS_WRITE` lease.
    batch_write_filter: Arc<AtomicBloom128K>,
    /// Monotonic device-wide Bloom filter of every imported root BO and view `token.id`.
    #[allow(dead_code)]
    imported_token_filter: Arc<AtomicBloom128K>,
    /// Leaf mirror of `view_to_root` (`view_id -> root_id`) for `nm_v2_batch_has_write_to` and
    /// `nm_v2_resource_is_gpu_dirty`. Lock order: `inner -> batch.plan -> view_root_mirror`.
    view_root_mirror: Arc<RwLock<metal_plan::FxHashMap<u64, u64>>>,
    /// Leaf mirror of live heap BO metadata for lock-free-to-`inner` `nm_v2_resource_alloc_in_heap`.
    /// Lock order: `inner -> heap_meta_mirror` (leaf).
    heap_meta_mirror: Arc<RwLock<metal_plan::FxHashMap<u64, HeapMetaSnapshot>>>,
    /// R14-1A: Reusable scratch state for Phase 1 `prepare_inprocess_in_place_with_scratch`.
    prepare_scratch: metal_plan::PrepareScratch,
    /// R15-3 / R16-4: Reusable Phase 3 submit scratch buffers (eliminates per-commit Vec/HashMap allocs).
    clean_roots_scratch: Vec<(NmResourceToken, bool)>, // (root, managed NoCopy)
    scoped_imports_scratch: Vec<ScopedImportAccess>,
    scoped_idx_scratch: metal_plan::FxHashMap<u64, usize>,
    lease_ancestors_scratch: Vec<(NmResourceToken, u32)>,
    /// Host-mock test inspection buffer holding the most recently committed frozen CommandBatch.
    #[cfg(any(test, feature = "host-mock"))]
    last_frozen_batch_bytes: Vec<u8>,
    #[cfg(any(test, feature = "host-mock"))]
    last_frozen_as_gen: u64,
}

/// Leaf-locked pools for `CommandPlan`, wire `Vec<u8>`, `PreparedVecs`, and recycled `ResourceLeaseSet`s.
/// Lock-ordering rule: `pools` is strictly a leaf lock (never held while acquiring `DeviceInner`).
#[derive(Default)]
struct BatchPools {
    plan_pool: Vec<CommandPlan>,
    wire_buf_pool: Vec<Vec<u8>>,
    prepared_vecs_pool: Vec<metal_plan::PreparedVecs>,
    prepare_scratch_pool: Vec<Box<metal_plan::PrepareScratch>>,
    lease_set_pool: Vec<metal_plan::ResourceLeaseSet>,
    batch_write_filter: Option<Arc<AtomicBloom128K>>,
    imported_token_filter: Option<Arc<AtomicBloom128K>>,
}

/// Plans kept by `BatchPools::plan_pool` (one per command buffer that can be encoding at once).
const MAX_POOLED_PLANS: usize = 16;
const MAX_POOLED_WIRE_BUFS: usize = 4;
const MAX_POOLED_WIRE_BUF_CAP: usize = 8 * 1024 * 1024;
/// High-water bound for deferred destroys before a synchronous drain.
const PENDING_DESTROYS_HIGH_WATER: usize = 256;
/// Maximum distinct CPU-written tokens before a nonblocking drain or full invalidation.
const PENDING_CPU_WRITES_HIGH_WATER: usize = 256;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
const XNU_BATCH_FLAGS: u32 = native_metal_schema::batch_flags::RELEASE_NO_SAMPLING
    | native_metal_schema::batch_flags::ALLOW_GMEM_BINNING
    | native_metal_schema::batch_flags::ALLOW_UBWC
    | native_metal_schema::batch_flags::SKIP_RELOC_TABLES;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock"))))]
const XNU_BATCH_FLAGS: u32 = native_metal_schema::batch_flags::RELEASE_NO_SAMPLING
    | native_metal_schema::batch_flags::ALLOW_GMEM_BINNING
    | native_metal_schema::batch_flags::ALLOW_UBWC;

impl BatchPools {
    /// A plan for a new command buffer: a pooled one when available, else a fresh one.
    fn checkout_plan(&mut self, batch_id: u64, chip_id: u32) -> CommandPlan {
        let mut plan = match self.plan_pool.pop() {
            Some(mut p) => {
                p.reset_for_reuse(batch_id, BackendKind::XnuAdreno, 0, XNU_BATCH_FLAGS);
                p
            }
            None => CommandPlan::new(batch_id, BackendKind::XnuAdreno, 0, XNU_BATCH_FLAGS),
        };
        // #250.1 + Stage B Run #7: Match exact downstream NmPm4EmitConfig IB limits so planner
        // GMEM fusion and high-draw WindowServer passes (41+ draws) never hit 256-BO / 1024-reloc caps.
        plan.set_ib_limits(
            DESKTOP_MAX_DWORDS_PER_IB,
            DESKTOP_MAX_BO_REFS_PER_IB,
            DESKTOP_MAX_RELOCS_PER_IB,
        );
        if let Some(leases) = self.lease_set_pool.pop() {
            plan.set_explicit_leases(leases);
        } else {
            plan.reserve_explicit_leases(512, 64);
        }
        if self.batch_write_filter.is_some() {
            plan.set_global_write_filter(self.batch_write_filter.clone());
        }
        if self.imported_token_filter.is_some() {
            plan.set_global_import_filter(self.imported_token_filter.clone());
        }
        plan.set_chip_id(chip_id);
        plan
    }

    /// Returns a frozen (or abandoned) plan to the pool.
    fn checkin_plan(&mut self, mut plan: CommandPlan) {
        if self.plan_pool.len() < MAX_POOLED_PLANS {
            plan.reset_for_reuse(0, BackendKind::XnuAdreno, 0, XNU_BATCH_FLAGS);
            self.plan_pool.push(plan);
        }
    }

    fn checkout_wire_buf(&mut self) -> Vec<u8> {
        self.wire_buf_pool.pop().unwrap_or_default()
    }

    fn checkin_wire_buf(&mut self, mut buf: Vec<u8>) {
        if self.wire_buf_pool.len() < MAX_POOLED_WIRE_BUFS
            && buf.capacity() > 0
            && buf.capacity() <= MAX_POOLED_WIRE_BUF_CAP
        {
            buf.clear();
            self.wire_buf_pool.push(buf);
        }
    }

    fn checkout_prepared_vecs(&mut self) -> metal_plan::PreparedVecs {
        self.prepared_vecs_pool.pop().unwrap_or_default()
    }

    fn checkin_prepared_vecs(&mut self, mut vecs: metal_plan::PreparedVecs) {
        if self.prepared_vecs_pool.len() < MAX_POOLED_WIRE_BUFS && vecs.fits_pool_budget() {
            vecs.clear_for_pool();
            self.prepared_vecs_pool.push(vecs);
        }
    }

    fn checkout_prepare_scratch(&mut self) -> Box<metal_plan::PrepareScratch> {
        self.prepare_scratch_pool.pop().unwrap_or_default()
    }

    #[allow(dead_code)]
    fn checkin_prepare_scratch(&mut self, mut scratch: Box<metal_plan::PrepareScratch>) {
        if self.prepare_scratch_pool.len() < MAX_POOLED_WIRE_BUFS {
            if !scratch.managed_root_ids.is_empty() {
                scratch.managed_root_ids.clear();
            }
            self.prepare_scratch_pool.push(scratch);
        }
    }
}

impl DeviceInner {
    fn checkout_plan(&mut self, batch_id: u64) -> CommandPlan {
        let chip_id = self.backend.device_info().chip_id;
        if let Ok(mut p) = self.pools.lock() {
            p.checkout_plan(batch_id, chip_id)
        } else {
            let mut plan = CommandPlan::new(batch_id, BackendKind::XnuAdreno, 0, XNU_BATCH_FLAGS);
            plan.set_ib_limits(
                DESKTOP_MAX_DWORDS_PER_IB,
                DESKTOP_MAX_BO_REFS_PER_IB,
                DESKTOP_MAX_RELOCS_PER_IB,
            );
            plan.reserve_explicit_leases(512, 64);
            plan.set_global_write_filter(Some(Arc::clone(&self.batch_write_filter)));
            plan.set_global_import_filter(Some(Arc::clone(&self.imported_token_filter)));
            plan.set_chip_id(chip_id);
            plan
        }
    }

    fn checkout_prepared_vecs(&mut self) -> metal_plan::PreparedVecs {
        if let Ok(mut p) = self.pools.lock() {
            p.checkout_prepared_vecs()
        } else {
            metal_plan::PreparedVecs::default()
        }
    }
}

impl DeviceInner {
    fn note_lrz_bo_freed(&mut self, tok: NmResourceToken) {
        if self.lrz_scratch_bo.is_some() {
            if let Some(desc) = self.backend.bo_descriptor(tok) {
                if desc.gpu_addr.va != 0 && desc.gpu_addr.size_bytes > 0 {
                    self.pending_lrz_invalidations
                        .push((desc.gpu_addr.va, desc.gpu_addr.size_bytes));
                }
            }
        }
    }
}

#[allow(dead_code)]
fn parse_vsc_bo_bytes(env_val: Option<&str>) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const DEFAULT_MB: u64 = 8;
    const MAX_MB: u64 = 64;
    let mb = env_val
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v >= DEFAULT_MB)
        .map(|v| (v.min(MAX_MB) / 8) * 8)
        .unwrap_or(DEFAULT_MB);
    mb * MIB
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        // Checked shutdown already handled all BOs before closing the transport.
        if self.backend.shutdown_started() {
            return;
        }
        if let Some((_, tok, _, _)) = self.lrz_scratch_bo.take() {
            let _ = self.backend.free_bo(tok);
        }
        if let Some((_, tok, _, _)) = self.vsc_bo.take() {
            let _ = self.backend.free_bo(tok);
        }
        for tok in core::mem::take(&mut self.pending_vsc_bo_frees) {
            let _ = self.backend.free_bo(tok);
        }
        if let Some((_, tok, _, _, _)) = self.profile_ts_bo.take() {
            let _ = self.backend.free_bo(tok);
        }
        if let Some((_, tok, _, _)) = self.linear_fb_adapt.probe_bo.take() {
            let _ = self.backend.free_bo(tok);
        }
    }
}

#[derive(Clone, Copy)]
enum RootBoCheck {
    WholeRootAnchor,
    Companion { min_bytes: u64 },
}

impl DeviceInner {
    fn finish_cpu_clean(&mut self, root_id: u64, cpu_gen: u32, managed: bool) {
        // A drain may have merged a newer range while cache maintenance ran unlocked.
        // Leave both the range and the invalidated clean generation intact in that case.
        if self.root_cpu_write_gen.get(&root_id).copied().unwrap_or(0) == cpu_gen {
            self.root_dirty_byte_range.remove(&root_id);
            if managed {
                self.root_cleaned_cpu_gen.insert(root_id, cpu_gen);
            }
        }
    }

    #[inline]
    fn root_bo_token(&self, tok: NmResourceToken) -> NmResourceToken {
        if (tok.id & VIEW_TOKEN_TAG) == 0 {
            return tok;
        }
        self.view_to_root.get(&tok.id).copied().unwrap_or(tok)
    }

    /// Strict resource-to-root resolution: validates the full incoming `NmResourceToken`
    /// (`id`, `generation`, `kind`, `flags`, live state, and optionally current
    /// `address_space_generation`) against `registry.get_live` for BOTH direct root tokens and
    /// tagged view tokens, verifies the resolved root itself is live, and enforces zero-offset /
    /// range coverage for views before substituting the root token (since kernel metadata calls
    /// accept only the root BO handle with no subview offset or length).
    #[inline]
    fn resolve_validated_root_bo_token(
        &self,
        tok: NmResourceToken,
        check: RootBoCheck,
        require_current_as_gen: bool,
    ) -> Result<NmResourceToken, i32> {
        let cur_as_gen = self.backend.address_space_generation();
        let res_desc = self
            .registry
            .get_live(tok)
            .map_err(|_| NM_V2_ERR_INVALID_ARG)?
            .descriptor;
        if require_current_as_gen && res_desc.gpu_addr.address_space_generation != cur_as_gen {
            return Err(NM_V2_ERR_FAULT);
        }
        if (tok.id & VIEW_TOKEN_TAG) == 0 {
            return Ok(tok);
        }
        let root = self
            .view_to_root
            .get(&tok.id)
            .copied()
            .ok_or(NM_V2_ERR_INVALID_ARG)?;
        let root_desc = self
            .registry
            .get_live(root)
            .map_err(|_| NM_V2_ERR_INVALID_ARG)?
            .descriptor;
        if require_current_as_gen && root_desc.gpu_addr.address_space_generation != cur_as_gen {
            return Err(NM_V2_ERR_FAULT);
        }
        if res_desc.gpu_addr.va != root_desc.gpu_addr.va {
            return Err(NM_V2_ERR_INVALID_ARG);
        }
        match check {
            RootBoCheck::WholeRootAnchor => {
                if res_desc.gpu_addr.size_bytes != root_desc.gpu_addr.size_bytes {
                    return Err(NM_V2_ERR_INVALID_ARG);
                }
            }
            RootBoCheck::Companion { min_bytes } => {
                if res_desc.gpu_addr.size_bytes < min_bytes {
                    return Err(NM_V2_ERR_INVALID_ARG);
                }
            }
        }
        Ok(root)
    }

    fn invalidate_pending_ubwc_for_root(&mut self, root_tok: NmResourceToken) {
        if self.pending_ubwc_companions.is_empty() {
            return;
        }
        let matches: Vec<((u64, u64), NmResourceToken, u64)> = self
            .pending_ubwc_companions
            .iter()
            .filter_map(|(&k, &(anchor_tok, comp_tok))| {
                if anchor_tok == root_tok || comp_tok == root_tok {
                    Some((k, anchor_tok, k.1))
                } else {
                    None
                }
            })
            .collect();
        for (key, anchor_tok, ubwc_gen) in matches {
            let remove = if !self.backend.ubwc_companion_invalidate_allowed() {
                true
            } else {
                match self.backend.invalidate_ubwc_companion(anchor_tok, ubwc_gen) {
                    Ok(()) => true,
                    Err(backend_xnu_adreno::XnuAdrenoError::InvalidBoHandle) => true,
                    Err(backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. })
                        if status == (0xe000_02f0u32 as i32) =>
                    {
                        true
                    }
                    Err(_) => false,
                }
            };
            if remove {
                self.pending_ubwc_companions.remove(&key);
            }
        }
    }

    fn clear_pending_ubwc_for_freed_root(&mut self, root_tok: NmResourceToken) {
        if !self.pending_ubwc_companions.is_empty() {
            self.pending_ubwc_companions
                .retain(|_, &mut (anchor_tok, comp_tok)| {
                    anchor_tok != root_tok && comp_tok != root_tok
                });
        }
    }

    fn is_view_token(&self, id: u64) -> bool {
        (id & VIEW_TOKEN_TAG) != 0 || self.view_to_root.contains_key(&id)
    }

    fn queue_failed_bo_free(&mut self, tok: NmResourceToken) {
        if !self.pending_bo_free_retries.contains(&tok) {
            self.pending_bo_free_retries.push(tok);
        }
    }

    fn retry_pending_bo_frees(&mut self) {
        if self.pending_bo_free_retries.is_empty() {
            return;
        }
        let retries = core::mem::take(&mut self.pending_bo_free_retries);
        for tok in retries {
            let freed_va = if self.lrz_scratch_bo.is_some() {
                self.backend
                    .bo_descriptor(tok)
                    .map(|d| (d.gpu_addr.va, d.gpu_addr.size_bytes))
            } else {
                None
            };
            if self.backend.free_bo(tok).is_ok() {
                self.clear_pending_ubwc_for_freed_root(tok);
                if let Some((va, sz)) = freed_va {
                    if va != 0 && sz > 0 {
                        self.pending_lrz_invalidations.push((va, sz));
                    }
                }
                self.cleanup_freed_root_metadata(tok, true);
            } else {
                self.pending_bo_free_retries.push(tok);
            }
        }
    }

    fn queue_lrz_bo_free(&mut self, tok: NmResourceToken) {
        if !self.pending_lrz_bo_frees.contains(&tok) {
            self.pending_lrz_bo_frees.push(tok);
        }
    }

    fn drain_pending_lrz_bo_frees(&mut self) {
        if self.pending_lrz_bo_frees.is_empty()
            || self.lrz_commit_pins > 0
            || !self.submitted_fences.is_empty()
        {
            return;
        }
        let pending = core::mem::take(&mut self.pending_lrz_bo_frees);
        for tok in pending {
            if self.backend.free_bo(tok).is_err() {
                self.pending_lrz_bo_frees.push(tok);
            }
        }
    }

    fn queue_vsc_bo_free(&mut self, tok: NmResourceToken) {
        if !self.pending_vsc_bo_frees.contains(&tok) {
            self.pending_vsc_bo_frees.push(tok);
        }
    }

    fn drain_pending_vsc_bo_frees(&mut self) {
        if self.pending_vsc_bo_frees.is_empty()
            || self.vsc_commit_pins > 0
            || !self.submitted_fences.is_empty()
        {
            return;
        }
        let pending = core::mem::take(&mut self.pending_vsc_bo_frees);
        for tok in pending {
            if self.backend.free_bo(tok).is_err() {
                self.pending_vsc_bo_frees.push(tok);
            }
        }
    }

    fn finish_retired_tokens_collecting(
        &mut self,
        retired_tokens: Vec<NmResourceToken>,
        mut unlocked_frees: Option<&mut Vec<(backend_xnu_adreno::PreparedBoFree, bool)>>,
    ) {
        if unlocked_frees.is_none() {
            self.retry_pending_bo_frees();
            self.drain_pending_lrz_bo_frees();
            self.drain_pending_vsc_bo_frees();
        } else {
            if let Some(ref mut out) = unlocked_frees {
                let retries = core::mem::take(&mut self.pending_bo_free_retries);
                for tok in retries {
                    self.note_lrz_bo_freed(tok);
                    if let Ok(prep) = self.backend.prepare_free_bo(tok) {
                        self.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                        out.push((prep, true));
                    } else if self.backend.bo_descriptor(tok).is_some() {
                        self.pending_bo_free_retries.push(tok);
                    }
                }
                if !self.pending_lrz_bo_frees.is_empty()
                    && self.lrz_commit_pins == 0
                    && self.submitted_fences.is_empty()
                {
                    let lrz_pending = core::mem::take(&mut self.pending_lrz_bo_frees);
                    for tok in lrz_pending {
                        if let Ok(prep) = self.backend.prepare_free_bo(tok) {
                            out.push((prep, false));
                        } else {
                            self.pending_lrz_bo_frees.push(tok);
                        }
                    }
                }
                if !self.pending_vsc_bo_frees.is_empty()
                    && self.vsc_commit_pins == 0
                    && self.submitted_fences.is_empty()
                {
                    let vsc_pending = core::mem::take(&mut self.pending_vsc_bo_frees);
                    for tok in vsc_pending {
                        if let Ok(prep) = self.backend.prepare_free_bo(tok) {
                            out.push((prep, false));
                        } else {
                            self.pending_vsc_bo_frees.push(tok);
                        }
                    }
                }
            }
        }
        for tok in retired_tokens {
            if self.is_view_token(tok.id) {
                if self.view_to_root.remove(&tok.id).is_some() {
                    if let Ok(mut m) = self.view_root_mirror.write() {
                        m.remove(&tok.id);
                    }
                }
                self.imported_view_ids.remove(&tok.id);
                self.tiled_sample_counts.remove(&tok.id);
                self.cache.remove(tok);
                let key = ex_root_key(tok);
                if self.pending_ex_roots.remove(&key) {
                    self.retired_freed_ex_roots.insert(key);
                }
            } else {
                let cur_gen = self.registry.address_space_generation() as u32;
                let is_live_gen = tok.generation == cur_gen;
                let bo_size = self.capture_root_bo_size(tok);
                let retire_fence = self.resolve_root_retire_fence(tok);
                if is_live_gen && self.has_inflight_unlocked_submit_for_gen(cur_gen) {
                    self.push_pending_submit_bo_free(cur_gen, tok, bo_size);
                } else if retire_fence > self.last_completed_fence {
                    self.push_pending_fence_bo_free(retire_fence, tok, bo_size);
                } else if let Some(ref mut out) = unlocked_frees {
                    self.note_lrz_bo_freed(tok);
                    if let Ok(prep) = self.backend.prepare_free_bo(tok) {
                        self.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                        out.push((prep, true));
                    } else {
                        self.queue_failed_bo_free(tok);
                    }
                } else {
                    let freed_va = if self.lrz_scratch_bo.is_some() {
                        self.backend
                            .bo_descriptor(tok)
                            .map(|d| (d.gpu_addr.va, d.gpu_addr.size_bytes))
                    } else {
                        None
                    };
                    if self.backend.free_bo(tok).is_ok() {
                        if let Some((va, sz)) = freed_va {
                            if va != 0 && sz > 0 {
                                self.pending_lrz_invalidations.push((va, sz));
                            }
                        }
                        self.cleanup_freed_root_metadata(tok, true);
                    } else {
                        self.queue_failed_bo_free(tok);
                    }
                }
            }
        }
    }

    fn finish_retired_tokens(&mut self, retired_tokens: Vec<NmResourceToken>) {
        self.finish_retired_tokens_collecting(retired_tokens, None);
    }

    fn poll_status_page_retire_collecting(
        &mut self,
        unlocked_frees: Option<&mut Vec<(backend_xnu_adreno::PreparedBoFree, bool)>>,
    ) {
        if self.submitted_fences.is_empty() || !self.backend.status_page_active() {
            return;
        }
        let mut max_retired: Option<(u64, NmFenceToken)> = None;
        for (&val, &ftok) in &self.submitted_fences {
            if self.backend.status_page_fence_retired(ftok) {
                max_retired = Some((val, ftok));
            } else {
                break;
            }
        }
        if let Some((val, ftok)) = max_retired {
            self.retire_completed_fences_up_to_collecting(val, ftok, unlocked_frees);
            self.last_completed_fence = self.last_completed_fence.max(val);
        }
    }

    /// 0-trap proactive retirement of GPU-completed fences via the RO shared status page so
    /// deferred view/slab slices and root BOs retire immediately without kernel wait traps.
    fn poll_status_page_retire(&mut self) {
        self.poll_status_page_retire_collecting(None);
    }

    fn retire_completed_fences_up_to_collecting(
        &mut self,
        fence_value: u64,
        fallback_fence: NmFenceToken,
        mut unlocked_frees: Option<&mut Vec<(backend_xnu_adreno::PreparedBoFree, bool)>>,
    ) {
        let mut max_per_gen: BTreeMap<(u32, u32, u64), NmFenceToken> = BTreeMap::new();
        let keys_to_drain: Vec<u64> = self
            .submitted_fences
            .range(..=fence_value)
            .map(|(&k, _)| k)
            .collect();
        for k in keys_to_drain {
            if let Some(f) = self.submitted_fences.remove(&k) {
                let gk = (f.backend_kind, f.ctx_id, f.generation);
                max_per_gen
                    .entry(gk)
                    .and_modify(|cur| {
                        if f.value > cur.value {
                            *cur = f;
                        }
                    })
                    .or_insert(f);
            }
        }
        if max_per_gen.is_empty() {
            max_per_gen.insert(
                (
                    fallback_fence.backend_kind,
                    fallback_fence.ctx_id,
                    fallback_fence.generation,
                ),
                fallback_fence,
            );
        }
        let mut all_retired = Vec::new();
        let mut recycled_leases = Vec::new();
        for (_, f) in max_per_gen {
            let _ = self.backend.retire(f);
            let mut retired = self.lifecycle.on_gpu_completion_recycling(
                &mut self.registry,
                f,
                &mut recycled_leases,
                MAX_POOLED_PLANS,
            );
            all_retired.append(&mut retired);
        }
        if !recycled_leases.is_empty() {
            if let Ok(mut p) = self.pools.lock() {
                for l in recycled_leases {
                    if p.lease_set_pool.len() < MAX_POOLED_PLANS {
                        p.lease_set_pool.push(l);
                    }
                }
            }
        }
        self.last_completed_fence = self.last_completed_fence.max(fence_value);
        self.retired_fence
            .fetch_max(self.last_completed_fence, Ordering::Release);
        self.finish_retired_tokens_collecting(all_retired, unlocked_frees.as_deref_mut());
        self.drain_retired_fence_bo_frees_collecting(false, unlocked_frees);
    }

    fn retire_completed_fences_up_to(&mut self, fence_value: u64, fallback_fence: NmFenceToken) {
        self.retire_completed_fences_up_to_collecting(fence_value, fallback_fence, None);
    }

    /// Compute per-resource retire fence for a root BO being destroyed with zero active leases.
    /// - Stale-generation roots (from an older address_space_generation) can never be accessed by
    ///   active-generation GPU work -> returns 0 (immediate free).
    /// - Live-generation roots created after last_submitted_fence with no explicit GPU use -> returns 0.
    /// - Live-generation roots that existed while a GPU submit occurred -> returns
    ///   max(root_last_use_fence, last_submitted_fence) so both explicit leases and unleased Tier-2
    ///   bindless gpuAddress/gpuResourceID readers remain safely mapped until completion.
    fn resolve_root_retire_fence(&self, tok: NmResourceToken) -> u64 {
        if tok.generation != self.registry.address_space_generation() as u32 {
            return 0;
        }
        let last_use = self.root_last_use_fence.get(&tok.id).copied().unwrap_or(0);
        let created_fence = self.root_created_fence.get(&tok.id).copied().unwrap_or(0);
        if self.last_submitted_fence > created_fence {
            last_use.max(self.last_submitted_fence)
        } else {
            last_use
        }
    }

    fn capture_root_bo_size(&self, tok: NmResourceToken) -> u64 {
        self.registry
            .get_live(tok)
            .ok()
            .map(|m| m.descriptor.gpu_addr.size_bytes)
            .or_else(|| self.backend.bo_descriptor(tok).map(|d| d.gpu_addr.size_bytes))
            .unwrap_or(0)
    }

    fn push_pending_fence_bo_free(&mut self, retire_fence: u64, tok: NmResourceToken, size_bytes: u64) {
        self.pending_fence_bo_frees
            .entry(retire_fence)
            .or_default()
            .push((tok, size_bytes));
        self.pending_fence_bo_free_bytes = self
            .pending_fence_bo_free_bytes
            .saturating_add(size_bytes);
    }

    fn has_inflight_unlocked_submit_for_gen(&self, as_gen: u32) -> bool {
        self.inflight_unlocked_submits.get(&as_gen).copied().unwrap_or(0) > 0
    }

    fn begin_unlocked_submit(&mut self) -> u32 {
        let as_gen = self.registry.address_space_generation() as u32;
        *self.inflight_unlocked_submits.entry(as_gen).or_insert(0) += 1;
        as_gen
    }

    fn end_unlocked_submit(&mut self, as_gen: u32) -> bool {
        if let Some(cnt) = self.inflight_unlocked_submits.get_mut(&as_gen) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.inflight_unlocked_submits.remove(&as_gen);
                return true;
            }
            return false;
        }
        true
    }

    fn push_pending_submit_bo_free(&mut self, as_gen: u32, tok: NmResourceToken, size_bytes: u64) {
        self.pending_submit_bo_frees
            .entry(as_gen)
            .or_default()
            .push((tok, size_bytes));
        self.pending_fence_bo_free_bytes = self
            .pending_fence_bo_free_bytes
            .saturating_add(size_bytes);
    }

    /// Promotes BOs destroyed during an unlocked tunnel submit window for as_gen into
    /// pending_fence_bo_frees keyed by the committed fence (or last_submitted_fence on submit error,
    /// or 0 if as_gen is already stale after a generation reset).
    fn flush_pending_submit_bo_frees_for_gen(&mut self, as_gen: u32, committed_fence: Option<u64>) {
        let Some(pending) = self.pending_submit_bo_frees.remove(&as_gen) else {
            return;
        };
        if pending.is_empty() {
            return;
        }
        let cur_gen = self.registry.address_space_generation() as u32;
        let target_fence = if as_gen != cur_gen {
            0
        } else {
            committed_fence.unwrap_or(self.last_submitted_fence)
        };
        let bucket = self.pending_fence_bo_frees.entry(target_fence).or_default();
        bucket.extend(pending);
        // Intentionally do not drain under DeviceInner. Callers reclaim outside the lock via
        // reclaim_deferred_bo_free_budget so free_bo never blocks the submit critical section.
    }

    /// Moves any pending-submit BO frees belonging to stale generations (< current gen) into
    /// pending_fence_bo_frees[0] so reset drain frees them without touching any newer generation.
    fn flush_stale_pending_submit_bo_frees(&mut self) {
        let cur_gen = self.registry.address_space_generation() as u32;
        let stale_gens: Vec<u32> = self
            .pending_submit_bo_frees
            .keys()
            .copied()
            .filter(|&g| g < cur_gen)
            .collect();
        for g in stale_gens {
            if let Some(pending) = self.pending_submit_bo_frees.remove(&g) {
                self.pending_fence_bo_frees
                    .entry(0)
                    .or_default()
                    .extend(pending);
            }
        }
    }

    /// When pending_fence_bo_free_bytes exceeds pending_fence_bo_free_budget_bytes, returns
    /// the lowest submitted retire_fence whose completion brings deferred bytes back within budget.
    fn budget_reclaim_target_fence(&self) -> Option<u64> {
        if self.pending_fence_bo_free_bytes <= self.pending_fence_bo_free_budget_bytes {
            return None;
        }
        let mut reclaimable = 0u64;
        let mut target = None;
        for (&fence, entries) in &self.pending_fence_bo_frees {
            let bucket_bytes: u64 = entries.iter().map(|(_, sz)| *sz).sum();
            reclaimable = reclaimable.saturating_add(bucket_bytes);
            if self.submitted_fences.contains_key(&fence) {
                target = Some(fence);
            }
            if self.pending_fence_bo_free_bytes.saturating_sub(reclaimable)
                <= self.pending_fence_bo_free_budget_bytes
            {
                break;
            }
        }
        target
    }

    fn drain_retired_fence_bo_frees_collecting(
        &mut self,
        force_all: bool,
        mut unlocked_frees: Option<&mut Vec<(backend_xnu_adreno::PreparedBoFree, bool)>>,
    ) {
        while let Some(&retire_fence) = self.pending_fence_bo_frees.keys().next() {
            if !force_all && retire_fence > self.last_completed_fence {
                break;
            }
            if let Some(entries) = self.pending_fence_bo_frees.remove(&retire_fence) {
                for (tok, size_bytes) in entries {
                    self.pending_fence_bo_free_bytes = self
                        .pending_fence_bo_free_bytes
                        .saturating_sub(size_bytes);
                    self.note_lrz_bo_freed(tok);
                    if let Some(ref mut out) = unlocked_frees {
                        if let Ok(prep) = self.backend.prepare_free_bo(tok) {
                            self.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                            out.push((prep, true));
                        } else {
                            self.queue_failed_bo_free(tok);
                        }
                    } else if self.backend.free_bo(tok).is_ok() {
                        self.cleanup_freed_root_metadata(tok, true);
                    } else {
                        self.queue_failed_bo_free(tok);
                    }
                }
            }
        }
    }

    fn drain_retired_fence_bo_frees(&mut self, force_all: bool) {
        self.drain_retired_fence_bo_frees_collecting(force_all, None);
    }

    fn is_root_deferred_for_fence_or_submit(&self, tok: NmResourceToken) -> bool {
        self.inflight_unlocked_bo_frees.contains(&ex_root_key(tok))
            || self
                .pending_fence_bo_frees
                .values()
                .any(|entries| entries.iter().any(|(t, _)| *t == tok))
            || self
                .pending_submit_bo_frees
                .values()
                .any(|entries| entries.iter().any(|(t, _)| *t == tok))
    }

    fn cleanup_freed_root_metadata(&mut self, tok: NmResourceToken, mark_ex_receipt: bool) {
        self.clear_pending_ubwc_for_freed_root(tok);
        self.tiled_sample_counts.remove(&tok.id);
        self.root_cpu_write_gen.remove(&tok.id);
        self.root_cleaned_cpu_gen.remove(&tok.id);
        self.root_dirty_byte_range.remove(&tok.id);
        self.root_created_fence.remove(&tok.id);
        self.root_last_use_fence.remove(&tok.id);
        self.cache.remove(tok);
        if mark_ex_receipt {
            let key = ex_root_key(tok);
            if self.pending_ex_roots.remove(&key) {
                self.retired_freed_ex_roots.insert(key);
            }
        }
    }

    fn sync_registry_generation(&mut self) {
        let bg = self.backend.address_space_generation();
        if bg > self.registry.address_space_generation() {
            if let Ok(mut hm) = self.heap_meta_mirror.write() {
                hm.clear();
            }
            self.retired_fence.store(0, Ordering::Release);
            let retired = self.lifecycle.on_device_reset(&mut self.registry, bg);
            self.finish_retired_tokens(retired);
            self.flush_stale_pending_submit_bo_frees();
            self.drain_retired_fence_bo_frees(true);
            self.root_created_fence.clear();
            self.root_last_use_fence.clear();
        }
    }
}

/// Cached immutable metadata of a live heap BO so `nm_v2_resource_alloc_in_heap` never blocks on
/// `d.inner.lock()` while `rt-submit` is running Phase 1 / Phase 3. Invalidated immediately on
/// heap destroy or device reset.
#[derive(Clone, Copy)]
struct HeapMetaSnapshot {
    heap_tok: NmResourceToken,
    root_tok: NmResourceToken,
    heap_va: u64,
    root_va: u64,
    size_bytes: u64,
    cpu_ptr: usize,
    cpu_size: usize,
    coherency_mode: u32,
    capability_flags: u32,
    is_imported: bool,
}

/// Ordered FIFO heap sub-resource mutations deferred onto a dedicated leaf lock whenever
/// `d.inner` is contended by `rt-submit`, drained atomically before commit / destroy / view ops.
enum PendingHeapOp {
    AllocSubresource {
        heap_tok: NmResourceToken,
        sub_tok: NmResourceToken,
        byte_offset: u64,
        size_bytes: u64,
        eff_align: u32,
        img_layout: ImageLayout,
        pixel_format: u16,
        width: u32,
        height: u32,
        stride_bytes: u32,
    },
    MakeAliasable(NmResourceToken),
    SetUbwcExplicit {
        token_id: u64,
        meta: Option<metal_plan::resource::ExplicitUbwcMeta>,
    },
    SetSampleCount {
        token_id: u64,
        sample_count: u32,
    },
}

/// Zero-syscall inline atomic lock for short/uncontended critical sections (`NmV2CommandBatch::plan`,
/// `pending_heap_ops`). Avoids ~1,200 `pthread_mutex_lock/unlock` dyld calls/frame on `ws_main_thread`.
struct FastMutex<T> {
    locked: std::sync::atomic::AtomicBool,
    data: std::cell::UnsafeCell<T>,
}
unsafe impl<T: Send> Send for FastMutex<T> {}
unsafe impl<T: Send> Sync for FastMutex<T> {}

struct FastMutexGuard<'a, T> {
    lock: &'a FastMutex<T>,
}
impl<T> std::ops::Deref for FastMutexGuard<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        unsafe { &*self.lock.data.get() }
    }
}
impl<T> std::ops::DerefMut for FastMutexGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.lock.data.get() }
    }
}
impl<T> Drop for FastMutexGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}
impl<T> FastMutex<T> {
    #[inline(always)]
    const fn new(val: T) -> Self {
        Self {
            locked: std::sync::atomic::AtomicBool::new(false),
            data: std::cell::UnsafeCell::new(val),
        }
    }
    #[inline(always)]
    fn lock(&self) -> Result<FastMutexGuard<'_, T>, ()> {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(FastMutexGuard { lock: self });
        }
        self.lock_slow()
    }
    #[cold]
    #[inline(never)]
    fn lock_slow(&self) -> Result<FastMutexGuard<'_, T>, ()> {
        let mut spins = 0u32;
        loop {
            while self.locked.load(Ordering::Relaxed) {
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(FastMutexGuard { lock: self });
            }
        }
    }
}

pub struct NmV2CachedRenderPipeline {
    inner: Arc<metal_plan::PrebuiltRenderPipeline>,
}

/// Half-open byte interval, relative to the token on enqueue and to the root on drain.
/// `None` covers the whole BO and subsumes all narrower writes.
type DirtyByteRange = Option<(u64, u64)>;

struct PendingClean {
    root_id: u64,
    cpu_gen: u32,
    managed: bool,
    ptr: usize,
    len: usize,
}

#[derive(Default)]
struct PendingNotifications {
    writes: metal_plan::FxHashMap<NmResourceToken, DirtyByteRange>,
    overflow_all_dirty: bool,
    // Keep queued tokens visible to writers until request_destroy has invalidated them.
    destroys: Vec<NmResourceToken>,
}

fn merge_dirty_range<K: Eq + std::hash::Hash>(
    ranges: &mut metal_plan::FxHashMap<K, DirtyByteRange>,
    key: K,
    incoming: DirtyByteRange,
) {
    ranges
        .entry(key)
        .and_modify(|range| {
            *range = match (*range, incoming) {
                (Some((s, e)), Some((start, end))) => Some((s.min(start), e.max(end))),
                _ => None,
            };
        })
        .or_insert(incoming);
}

pub struct NmV2Device {
    device_id: u64,
    chip_id: u32,
    next_batch_id: AtomicU64,
    /// Monotonic view/subresource token sequence shared by locked & deferred heap sub-alloc paths.
    next_view_seq: AtomicU64,
    /// Highest fence value submitted to the kernel ring (0-lock read for `nm_v2_device_fence_state`).
    submitted_fence: AtomicU64,
    /// Highest fence value already retired in `DeviceInner` (0-lock fast-path return for `nm_v2_wait_fence`).
    retired_fence: Arc<AtomicU64>,
    /// Relaxed mirror of `DeviceInner::telemetry.submit_count` for unlocked profiler trigger checks.
    submit_seq_atomic: AtomicU64,
    /// Monotonic Bloom filters for 0-lock negative checks on `is_[self_]gpu_dirty` and UBO staging.
    gpu_dirty_filter: Arc<AtomicBloom128K>,
    view_alias_filter: Arc<AtomicBloom128K>,
    batch_write_filter: Arc<AtomicBloom128K>,
    imported_token_filter: Arc<AtomicBloom128K>,
    /// Leaf mirror of `view_to_root` (`view_id -> root_id`); lock order `inner -> batch.plan -> view_root_mirror`.
    view_root_mirror: Arc<RwLock<metal_plan::FxHashMap<u64, u64>>>,
    /// Leaf mirror of live heap BO metadata for non-blocking `nm_v2_resource_alloc_in_heap`.
    heap_meta_mirror: Arc<RwLock<metal_plan::FxHashMap<u64, HeapMetaSnapshot>>>,
    /// Exact leaf mirror of currently-`GpuDirty` `token.id`s (never nested with `view_root_mirror`).
    gpu_dirty_mirror: Arc<RwLock<metal_plan::FxHashSet<u64>>>,
    /// Serializes kernel ring submit ioctls across queues WITHOUT holding `inner` across the
    /// blocking IOKit submit trap (lock order: `submit_ioctl_lock -> inner -> pools`).
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    submit_ioctl_lock: Mutex<()>,
    /// Immutable kernel wait-fence handle `(connect, selector)` for unlocked `WAIT_FENCE` syscalls.
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    wait_fence_handle: Option<(u32, u32)>,
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    queue_id: u32,
    status_page_ptr: Option<usize>,
    /// A single leaf lock orders write coalescing against deferred destruction. Never
    /// acquire inner while holding it, even for a high-water drain.
    pending: FastMutex<PendingNotifications>,
    has_pending_cpu_writes: std::sync::atomic::AtomicBool,
    has_pending_destroys: std::sync::atomic::AtomicBool,
    /// Leaf lock (always acquired AFTER `inner` if nested, never before) for non-blocking
    /// `nm_v2_resource_alloc_in_heap` / `make_aliasable` / `set_ubwc_explicit` / `set_sample_count`
    /// when `inner` is contended by `rt-submit` (eliminates `ws_main_thread` `__psynch_mutexwait`).
    has_pending_heap_ops: std::sync::atomic::AtomicBool,
    pending_heap_ops: FastMutex<Vec<PendingHeapOp>>,
    /// Leaf lock for batch/buffer pools (`nm_v2_batch_create` & pool check-ins never touch `inner`).
    pools: std::sync::Arc<Mutex<BatchPools>>,
    /// Cross-pass persistent Hardware LRZ slot tracker (acquired ONLY unlocked in Phase 2).
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    lrz_tracker: Mutex<NmPm4LrzTracker>,
    inner: Mutex<DeviceInner>,
}

impl NmV2Device {
    #[cfg(any(test, all(any(target_os = "macos", target_os = "ios"), not(feature = "host-mock"))))]
    fn peek_status_page(&self) -> Option<(u32, u32, u32, u32)> {
        // SAFETY: Device destruction requires exclusive access and clears the
        // cached address before the backend can unmap it, even on failure.
        unsafe { XnuAdrenoBackend::<ActiveTransport>::peek_status_page_retired(self.status_page_ptr?) }
    }

    fn checkout_plan(&self, batch_id: u64) -> CommandPlan {
        // Pop under `self.pools` in O(1), then initialize/attach leases outside the lock so
        // `nm_v2_batch_create` on worker threads never contends with `checkin_plan`'s reset/free.
        let (pooled_plan, pooled_leases) = if let Ok(mut p) = self.pools.lock() {
            (p.plan_pool.pop(), p.lease_set_pool.pop())
        } else {
            (None, None)
        };
        let mut plan = match pooled_plan {
            Some(mut p) => {
                // Already reset by `checkin_plan` before insertion; only stamp the new batch_id.
                p.set_batch_id_only(batch_id);
                p
            }
            None => {
                let mut p = CommandPlan::new(batch_id, BackendKind::XnuAdreno, 0, XNU_BATCH_FLAGS);
                p.set_ib_limits(
                    DESKTOP_MAX_DWORDS_PER_IB,
                    DESKTOP_MAX_BO_REFS_PER_IB,
                    DESKTOP_MAX_RELOCS_PER_IB,
                );
                p.set_global_write_filter(Some(Arc::clone(&self.batch_write_filter)));
                p.set_global_import_filter(Some(Arc::clone(&self.imported_token_filter)));
                p.set_chip_id(self.chip_id);
                p
            }
        };
        if let Some(leases) = pooled_leases {
            plan.set_explicit_leases(leases);
        } else {
            plan.reserve_explicit_leases(512, 64);
        }
        plan.set_chip_id(self.chip_id);
        plan
    }

    fn checkin_plan(&self, mut plan: CommandPlan) {
        // Reset (and if full, drop/free) strictly outside `self.pools.lock()`.
        plan.reset_for_reuse(0, BackendKind::XnuAdreno, 0, XNU_BATCH_FLAGS);
        plan.set_ib_limits(
            DESKTOP_MAX_DWORDS_PER_IB,
            DESKTOP_MAX_BO_REFS_PER_IB,
            DESKTOP_MAX_RELOCS_PER_IB,
        );
        plan.set_global_write_filter(Some(Arc::clone(&self.batch_write_filter)));
        plan.set_global_import_filter(Some(Arc::clone(&self.imported_token_filter)));
        let overflow = if let Ok(mut p) = self.pools.lock() {
            if p.plan_pool.len() < MAX_POOLED_PLANS {
                p.plan_pool.push(plan);
                None
            } else {
                Some(plan)
            }
        } else {
            Some(plan)
        };
        drop(overflow);
    }

    fn checkout_wire_buf(&self) -> Vec<u8> {
        if let Ok(mut p) = self.pools.lock() {
            p.checkout_wire_buf()
        } else {
            Vec::new()
        }
    }

    fn checkin_wire_buf(&self, buf: Vec<u8>) {
        if let Ok(mut p) = self.pools.lock() {
            p.checkin_wire_buf(buf);
        }
    }

    fn checkout_prepared_vecs(&self) -> metal_plan::PreparedVecs {
        if let Ok(mut p) = self.pools.lock() {
            p.checkout_prepared_vecs()
        } else {
            metal_plan::PreparedVecs::default()
        }
    }

    fn checkin_prepared_vecs(&self, mut vecs: metal_plan::PreparedVecs) {
        if !vecs.fits_pool_budget() {
            return;
        }
        vecs.clear_for_pool();
        let overflow = if let Ok(mut p) = self.pools.lock() {
            if p.prepared_vecs_pool.len() < MAX_POOLED_WIRE_BUFS {
                p.prepared_vecs_pool.push(vecs);
                None
            } else {
                Some(vecs)
            }
        } else {
            Some(vecs)
        };
        drop(overflow);
    }

    fn checkout_prepare_scratch(&self) -> Box<metal_plan::PrepareScratch> {
        if let Ok(mut p) = self.pools.lock() {
            p.checkout_prepare_scratch()
        } else {
            Box::default()
        }
    }

    fn checkin_prepare_scratch(&self, mut scratch: Box<metal_plan::PrepareScratch>) {
        if !scratch.managed_root_ids.is_empty() {
            scratch.managed_root_ids.clear();
        }
        let overflow = if let Ok(mut p) = self.pools.lock() {
            if p.prepare_scratch_pool.len() < MAX_POOLED_WIRE_BUFS {
                p.prepare_scratch_pool.push(scratch);
                None
            } else {
                Some(scratch)
            }
        } else {
            Some(scratch)
        };
        drop(overflow);
    }

    #[inline]
    fn has_unlocked_free_tunnel(&self) -> bool {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        {
            self.wait_fence_handle.is_some()
        }
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        {
            false
        }
    }

    #[inline]
    fn run_unlocked_bo_frees(
        &self,
        preps: Vec<(backend_xnu_adreno::PreparedBoFree, bool)>,
    ) -> bool {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        if !preps.is_empty() {
            return finish_unlocked_bo_frees(self, preps);
        }
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let _ = preps;
        false
    }

    fn drain_pending_heap_ops(&self, g: &mut DeviceInner) {
        if !self.has_pending_heap_ops.load(Ordering::Acquire) {
            return;
        }
        let ops = {
            let Ok(mut pq) = self.pending_heap_ops.lock() else {
                return;
            };
            self.has_pending_heap_ops.store(false, Ordering::Release);
            if pq.is_empty() {
                return;
            }
            core::mem::take(&mut *pq)
        };
        for op in ops {
            match op {
                PendingHeapOp::AllocSubresource {
                    heap_tok,
                    sub_tok,
                    byte_offset,
                    size_bytes,
                    eff_align,
                    img_layout,
                    pixel_format,
                    width,
                    height,
                    stride_bytes,
                } => {
                    let Ok(heap_desc) = g.registry.get_live(heap_tok).map(|r| r.descriptor) else {
                        continue;
                    };
                    let Some(sub_va) = heap_desc.gpu_addr.va.checked_add(byte_offset) else {
                        continue;
                    };
                    let root_tok = g.root_bo_token(heap_tok);
                    if g.registry
                        .create_heap_subresource(
                            heap_tok,
                            sub_tok,
                            byte_offset,
                            size_bytes,
                            eff_align,
                            img_layout,
                            pixel_format,
                            width,
                            height,
                            stride_bytes,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    // Always keep `needs_ubwc_flag_init = true` on MTLHeap UBWC_4 sub-allocations
                    // so UBWC flag-plane init executes strictly on the GPU timeline. With async
                    // submit queues (WindowServer _rtSubmitExecutor), a prior CB using an aliased
                    // heap range may still be queued before prepare(), making CPU `heap_root_idle`
                    // flag writes race ahead of that CB. Full-surface Clear RTs still take the
                    // zero-command `full_surface_clear_covers` fast path in metal-plan.
                    let _ = sub_va;
                    g.view_to_root.insert(sub_tok.id, root_tok);
                    if g.backend.is_imported_id(root_tok.id) {
                        let needs_maint = g
                            .registry
                            .get_live(root_tok)
                            .ok()
                            .map_or(true, |m| {
                                (m.descriptor.visibility.capability_flags
                                    & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
                                    != 0
                                    || m.descriptor.visibility.coherency_mode
                                        == native_metal_schema::CoherencyMode::HostImportExplicitMaint as u32
                            });
                        if needs_maint {
                            g.imported_view_ids.insert(sub_tok.id);
                        }
                    }
                }
                PendingHeapOp::MakeAliasable(tok) => {
                    let _ = g.registry.mark_aliasable(tok);
                }
                PendingHeapOp::SetUbwcExplicit { token_id, meta } => {
                    let _ = g.registry.set_explicit_ubwc(token_id, meta);
                }
                PendingHeapOp::SetSampleCount {
                    token_id,
                    sample_count,
                } => {
                    if sample_count > 1 {
                        g.tiled_sample_counts.insert(token_id, sample_count);
                    } else {
                        g.tiled_sample_counts.remove(&token_id);
                    }
                }
            }
        }
    }

    fn drain_pending_destroys(
        &self,
        g: &mut DeviceInner,
        defer_bo_frees: bool,
        mut out_unlocked: Option<&mut Vec<(backend_xnu_adreno::PreparedBoFree, bool)>>,
    ) {
        self.drain_pending_heap_ops(g);
        if !self.has_pending_destroys.load(Ordering::Acquire) {
            return;
        }
        let toks = {
            let Ok(pending) = self.pending.lock() else {
                return;
            };
            pending.destroys.clone()
        };
        // Apply earlier writes while views still map to their roots, as in resource_destroy_impl.
        self.drain_pending_cpu_writes(g);
        let mut removed_mirror_views: Vec<u64> = Vec::new();
        for &tok in &toks {
            let token_id = tok.id;
            let key = ex_root_key(tok);
            let is_view = g.is_view_token(token_id);
            if g.pending_bo_free_retries.iter().any(|t| *t == tok) {
                continue;
            }
            if !is_view {
                if let Ok(mut hm) = g.heap_meta_mirror.write() {
                    hm.remove(&token_id);
                }
            }
            let bo_size = if is_view { 0 } else { g.capture_root_bo_size(tok) };
            if let Ok(true) = g.registry.request_destroy(tok) {
                if is_view {
                    if g.pending_ex_roots.remove(&key) {
                        g.retired_freed_ex_roots.insert(key);
                    }
                    if g.view_to_root.remove(&token_id).is_some() {
                        removed_mirror_views.push(token_id);
                    }
                    g.imported_view_ids.remove(&token_id);
                    g.tiled_sample_counts.remove(&token_id);
                    g.cache.remove(tok);
                } else {
                    g.invalidate_pending_ubwc_for_root(tok);
                    let cur_gen = g.registry.address_space_generation() as u32;
                    let is_live_gen = tok.generation == cur_gen;
                    let retire_fence = g.resolve_root_retire_fence(tok);
                    if is_live_gen && g.has_inflight_unlocked_submit_for_gen(cur_gen) {
                        g.push_pending_submit_bo_free(cur_gen, tok, bo_size);
                    } else if retire_fence > g.last_completed_fence || defer_bo_frees {
                        g.push_pending_fence_bo_free(retire_fence, tok, bo_size);
                        if !defer_bo_frees
                            && g.pending_fence_bo_free_bytes > g.pending_fence_bo_free_budget_bytes
                        {
                            g.poll_status_page_retire_collecting(out_unlocked.as_deref_mut());
                            g.drain_retired_fence_bo_frees_collecting(false, out_unlocked.as_deref_mut());
                        }
                    } else if let Some(ref mut list) = out_unlocked {
                        g.note_lrz_bo_freed(tok);
                        if let Ok(prep) = g.backend.prepare_free_bo(tok) {
                            g.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                            list.push((prep, true));
                        } else {
                            g.queue_failed_bo_free(tok);
                        }
                    } else {
                        g.note_lrz_bo_freed(tok);
                        if g.backend.free_bo(tok).is_ok() {
                            g.cleanup_freed_root_metadata(tok, true);
                        } else {
                            g.queue_failed_bo_free(tok);
                        }
                    }
                }
            }
        }
        // Only the inner holder drains. Producers may have appended more destroys.
        if let Ok(mut pending) = self.pending.lock() {
            pending.destroys.drain(..toks.len());
            self.has_pending_destroys
                .store(!pending.destroys.is_empty(), Ordering::Release);
        }
        if !removed_mirror_views.is_empty() {
            if let Ok(mut m) = g.view_root_mirror.write() {
                for id in removed_mirror_views {
                    m.remove(&id);
                }
            }
        }
    }

    fn enqueue_cpu_writes(
        &self,
        tokens: impl IntoIterator<Item = NmResourceToken>,
        range: DirtyByteRange,
    ) -> i32 {
        let mut tokens = tokens.into_iter().peekable();
        let mut contended = false;
        loop {
            let Ok(mut pending) = self.pending.lock() else {
                return NM_V2_ERR_FAULT;
            };
            if pending.overflow_all_dirty {
                return NM_V2_OK;
            }
            while let Some(&tok) = tokens.peek() {
                // Earlier writes must still drain through the view, but a later one must
                // neither widen their range nor trigger overflow on a full queue.
                if pending.destroys.contains(&tok) {
                    tokens.next();
                    continue;
                }
                if pending.writes.len() >= PENDING_CPU_WRITES_HIGH_WATER
                    && !pending.writes.contains_key(&tok)
                {
                    if contended {
                        // The flag covers this entire batch and every write until the next
                        // locked drain. No allocation proportional to the batch size.
                        pending.overflow_all_dirty = true;
                        pending.writes.clear();
                        self.has_pending_cpu_writes.store(true, Ordering::Release);
                        return NM_V2_OK;
                    }
                    break;
                }
                merge_dirty_range(&mut pending.writes, tok, range);
                contended = false;
                tokens.next();
            }
            if !pending.writes.is_empty() {
                self.has_pending_cpu_writes.store(true, Ordering::Release);
            }
            drop(pending);
            if tokens.peek().is_none() {
                return NM_V2_OK;
            }
            // didModifyRange: may hold its own leaf lock. Never wait for inner.
            // Recheck the queue and the unconsumed token after dropping the leaf.
            match self.inner.try_lock() {
                Ok(mut g) => self.drain_pending_cpu_writes(&mut g),
                Err(std::sync::TryLockError::WouldBlock) => contended = true,
                Err(std::sync::TryLockError::Poisoned(_)) => return NM_V2_ERR_FAULT,
            }
        }
    }

    fn drain_pending_cpu_writes(&self, g: &mut DeviceInner) {
        if !self.has_pending_cpu_writes.load(Ordering::Acquire) {
            self.drain_pending_heap_ops(g);
            return;
        }
        let (toks, overflow_all_dirty) = {
            let Ok(mut pending) = self.pending.lock() else {
                return;
            };
            self.has_pending_cpu_writes.store(false, Ordering::Relaxed);
            (
                core::mem::take(&mut pending.writes),
                core::mem::take(&mut pending.overflow_all_dirty),
            )
        };
        // Take the writes first so we see every heap registration that preceded them.
        self.drain_pending_heap_ops(g);
        let mut dirty_root = |id, range| {
            let entry = g.root_cpu_write_gen.entry(id).or_insert(0);
            *entry = entry.wrapping_add(1);
            g.root_cleaned_cpu_gen.remove(&id);
            merge_dirty_range(&mut g.root_dirty_byte_range, id, range);
        };
        if overflow_all_dirty {
            // Cover every live BO once, including roots of deferred heap allocations.
            // Views need a possible clean too, but never their own root metadata.
            // Overflow lost the write set, so no GPU ownership can be revoked.
            for tok in g.registry.live_tokens() {
                if tok.id & VIEW_TOKEN_TAG == 0 {
                    dirty_root(tok.id, None);
                } else if !g.view_to_root.get(&tok.id)
                    .is_some_and(|&root| g.registry.get_live(root).is_ok())
                {
                    continue;
                }
                g.cache.mark_possible_cpu_write(tok);
            }
            return;
        }
        for (tok, range_opt) in toks {
            // A write can race destroy. Validate both tokens before touching ID-keyed state.
            let Ok(resource) = g.registry.get_live(tok) else {
                continue;
            };
            let root = if tok.id & VIEW_TOKEN_TAG == 0 {
                resource
            } else {
                let Some(&root_tok) = g.view_to_root.get(&tok.id) else {
                    continue;
                };
                let Ok(root) = g.registry.get_live(root_tok) else {
                    continue;
                };
                root
            };
            let root_tok = root.descriptor.token;
            g.cache.mark_cpu_written(tok);
            if root_tok != tok {
                g.cache.mark_cpu_written(root_tok);
            }
            // R16-1: Merge root-relative dirty byte interval (`None` = full BO dirty).
            let incoming = range_opt.and_then(|(start, end)| {
                let addr = resource.descriptor.gpu_addr;
                let root_addr = root.descriptor.gpu_addr;
                if end > addr.size_bytes {
                    return None;
                }
                let base = addr.va.checked_sub(root_addr.va)?;
                let start = base.checked_add(start)?;
                let end = base.checked_add(end)?;
                (end <= root_addr.size_bytes).then_some((start, end))
            });
            dirty_root(root_tok.id, incoming);
        }
    }
}

pub struct NmV2CommandBatch {
    owner_device_id: u64,
    plan: FastMutex<CommandPlan>,
}

fn guard_ffi<F>(f: F) -> i32
where
    F: FnOnce() -> i32,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => NM_V2_ERR_PANIC,
    }
}

fn token_from_raw(id: u64, generation: u32, kind: u16, flags: u16) -> NmResourceToken {
    NmResourceToken {
        id,
        generation,
        kind,
        flags,
    }
}

fn device_create_with_backend(backend: XnuAdrenoBackend<ActiveTransport>) -> *mut NmV2Device {
    let limits = MemoryLimits {
        max_resident_bytes: desktop_resident_quota_bytes(),
        max_inflight_batches: DESKTOP_MAX_INFLIGHT_BATCHES,
        max_reclaimable_pool_bytes: DESKTOP_MAX_RECLAIMABLE_POOL_BYTES,
        max_bindless_descriptors: DESKTOP_MAX_BINDLESS_DESCRIPTORS,
    };
    let device_id = NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed);
    let chip_id = backend.device_info().chip_id;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    let wait_fence_handle = backend.transport().wait_fence_handle();
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    let queue_id = backend.queue_id() as u32;
    let status_page_ptr = backend.status_page_raw_ptr();
    let registry = ResourceRegistry::new(backend.address_space_generation(), limits);
    let gpu_dirty_filter = Arc::new(AtomicBloom128K::new());
    let gpu_dirty_mirror = Arc::new(RwLock::new(metal_plan::FxHashSet::default()));
    let view_alias_filter = Arc::new(AtomicBloom128K::new());
    let batch_write_filter = Arc::new(AtomicBloom128K::new());
    let imported_token_filter = Arc::new(AtomicBloom128K::new());
    let view_root_mirror = Arc::new(RwLock::new(metal_plan::FxHashMap::default()));
    let heap_meta_mirror = Arc::new(RwLock::new(metal_plan::FxHashMap::default()));
    let pools = std::sync::Arc::new(Mutex::new(BatchPools {
        batch_write_filter: Some(Arc::clone(&batch_write_filter)),
        imported_token_filter: Some(Arc::clone(&imported_token_filter)),
        ..BatchPools::default()
    }));
    let retired_fence = Arc::new(AtomicU64::new(0));
    let dev = Box::new(NmV2Device {
        device_id,
        chip_id,
        next_batch_id: AtomicU64::new(1),
        next_view_seq: AtomicU64::new(1),
        submitted_fence: AtomicU64::new(0),
        retired_fence: Arc::clone(&retired_fence),
        submit_seq_atomic: AtomicU64::new(0),
        gpu_dirty_filter: Arc::clone(&gpu_dirty_filter),
        view_alias_filter: Arc::clone(&view_alias_filter),
        batch_write_filter: Arc::clone(&batch_write_filter),
        imported_token_filter: Arc::clone(&imported_token_filter),
        view_root_mirror: Arc::clone(&view_root_mirror),
        heap_meta_mirror: Arc::clone(&heap_meta_mirror),
        gpu_dirty_mirror: Arc::clone(&gpu_dirty_mirror),
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        submit_ioctl_lock: Mutex::new(()),
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        wait_fence_handle,
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        queue_id,
        status_page_ptr,
        has_pending_cpu_writes: std::sync::atomic::AtomicBool::new(false),
        pending: FastMutex::new(PendingNotifications {
            destroys: Vec::with_capacity(64),
            ..Default::default()
        }),
        has_pending_destroys: std::sync::atomic::AtomicBool::new(false),
        has_pending_heap_ops: std::sync::atomic::AtomicBool::new(false),
        pending_heap_ops: FastMutex::new(Vec::with_capacity(128)),
        pools: std::sync::Arc::clone(&pools),
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        lrz_tracker: Mutex::new(NmPm4LrzTracker::default()),
        inner: Mutex::new(DeviceInner {
            backend,
            registry,
            lifecycle: BatchLifecycleManager::new(DESKTOP_MAX_INFLIGHT_BATCHES),
            cache: CacheOwnershipTracker::with_gpu_dirty_tracking(
                gpu_dirty_filter,
                gpu_dirty_mirror,
            ),
            last_submitted_fence: 0,
            last_completed_fence: 0,
            #[cfg(feature = "host-mock")]
            force_wait_timeout: false,
            start_time: std::time::Instant::now(),
            telemetry: DeviceTelemetry::default(),
            view_to_root: metal_plan::FxHashMap::default(),
            imported_view_ids: metal_plan::FxHashSet::default(),
            tiled_sample_counts: metal_plan::FxHashMap::default(),
            submitted_fences: BTreeMap::new(),
            pending_bo_free_retries: Vec::new(),
            pending_fence_bo_frees: BTreeMap::new(),
            pending_fence_bo_free_bytes: 0,
            pending_fence_bo_free_budget_bytes: PENDING_FENCE_BO_FREE_MAX_BYTES,
            root_created_fence: metal_plan::FxHashMap::default(),
            root_last_use_fence: metal_plan::FxHashMap::default(),
            inflight_unlocked_submits: BTreeMap::new(),
            pending_submit_bo_frees: BTreeMap::new(),
            inflight_unlocked_bo_frees: BTreeSet::new(),
            pending_ex_roots: BTreeSet::new(),
            retired_freed_ex_roots: BTreeSet::new(),
            pending_ubwc_companions: BTreeMap::new(),
            root_cpu_write_gen: metal_plan::FxHashMap::default(),
            root_cleaned_cpu_gen: metal_plan::FxHashMap::default(),
            root_dirty_byte_range: metal_plan::FxHashMap::default(),
            managed_roots_phase3: metal_plan::FxHashSet::default(),
            lrz_scratch_bo: None,
            event_bo: None,
            lrz_last_used: None,
            lrz_commit_pins: 0,
            pending_lrz_bo_frees: Vec::new(),
            vsc_bo: None,
            vsc_last_used: None,
            vsc_commit_pins: 0,
            pending_vsc_bo_frees: Vec::new(),
            profile_ts_bo: None,
            linear_fb_adapt: LinearFbAdaptTracker::default(),
            pending_lrz_invalidations: Vec::new(),
            last_error: String::new(),
            pools,
            retired_fence,
            batch_write_filter,
            imported_token_filter,
            view_root_mirror,
            heap_meta_mirror,
            prepare_scratch: metal_plan::PrepareScratch::default(),
            clean_roots_scratch: Vec::with_capacity(32),
            scoped_imports_scratch: Vec::with_capacity(64),
            scoped_idx_scratch: metal_plan::FxHashMap::default(),
            lease_ancestors_scratch: Vec::with_capacity(128),
            #[cfg(any(test, feature = "host-mock"))]
            last_frozen_batch_bytes: Vec::new(),
            #[cfg(any(test, feature = "host-mock"))]
            last_frozen_as_gen: 0,
        }),
    });
    Box::into_raw(dev)
}

/// Create a NativeAdrenoMetalV2 device bound to XNU `AGXAccelerator` `io_service_t`.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_create(
    accelerator_port: u32,
    out_dev: *mut *mut NmV2Device,
) -> i32 {
    guard_ffi(|| {
        if out_dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_dev = core::ptr::null_mut();
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let transport = match backend_xnu_adreno::transport::iokit::IoKitAdrenoTransport::open(
            accelerator_port,
        ) {
            Ok(t) => t,
            Err(_) => return NM_V2_ERR_BACKEND,
        };
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let transport = {
            let _ = accelerator_port;
            #[cfg(feature = "host-mock")]
            {
                let mut tr = backend_xnu_adreno::transport::MockXnuTransport::default();
                tr.enforce_import_alias_class = true;
                tr
            }
            #[cfg(not(feature = "host-mock"))]
            {
                backend_xnu_adreno::transport::MockXnuTransport::default()
            }
        };

        let backend = match XnuAdrenoBackend::new(transport, 1) {
            Ok(b) => b,
            Err(_) => return NM_V2_ERR_BACKEND,
        };
        unsafe {
            *out_dev = device_create_with_backend(backend);
        }
        NM_V2_OK
    })
}

/// Success consumes the device. Failure preserves the transport's close status.
///
/// # Safety
/// A non-null `dev` must be a live device returned by `nm_v2_device_create`.
/// The caller must have exclusive ownership, with no concurrent operations or
/// readers (including unlocked status-page reads). Invalidate all aliases before
/// calling. After failure keep the device isolated for a checked close retry only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_device_destroy_checked(dev: *mut NmV2Device) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        {
            // Exclusive ownership also excludes all unlocked status-page readers.
            let d = unsafe { &mut *dev };
            d.status_page_ptr = None;
            #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
            {
                d.wait_fence_handle = None;
                d.queue_id = 0;
            }
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_BACKEND;
            };
            if !g.backend.shutdown_started() {
                d.drain_pending_destroys(&mut g, false, None);
            }
            if let Err(status) = g.backend.close_connection() {
                return status;
            }
        }
        unsafe { drop(Box::from_raw(dev)) };
        NM_V2_OK
    })
}

/// # Safety
/// As for [`nm_v2_device_destroy_checked`], the caller must exclusively own
/// the live device or pass null. No concurrent readers or subsequent uses are allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_device_destroy(dev: *mut NmV2Device) {
    let _ = unsafe { nm_v2_device_destroy_checked(dev) };
}

/// Copies the most recent FFI diagnostic detail string for `dev` into `buf` (NUL-terminated).
/// Returns the number of bytes copied excluding NUL (0 if empty or invalid args).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_copy_last_error(
    dev: *mut NmV2Device,
    buf: *mut core::ffi::c_char,
    buf_len: u32,
) -> u32 {
    if dev.is_null() || buf.is_null() || buf_len == 0 {
        return 0;
    }
    match catch_unwind(AssertUnwindSafe(|| {
        let d = unsafe { &*dev };
        let Ok(g) = d.inner.lock() else {
            unsafe {
                *buf = 0;
            }
            return 0u32;
        };
        let bytes = g.last_error.as_bytes();
        let max_copy = (buf_len as usize).saturating_sub(1);
        let n = bytes.len().min(max_copy);
        unsafe {
            if n > 0 {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
            }
            *buf.add(n) = 0;
        }
        n as u32
    })) {
        Ok(n) => n,
        Err(_) => 0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_get_info(
    dev: *mut NmV2Device,
    out_info: *mut NmV2DeviceInfo,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_info.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let di = g.backend.device_info();
        let params = g.backend.params();
        unsafe {
            *out_info = NmV2DeviceInfo {
                chip_id: if di.chip_id != 0 { di.chip_id } else { DEFAULT_CHIP_ID },
                gmem_bytes: if di.gmem_bytes != 0 { di.gmem_bytes } else { ADRENO740_GMEM_BYTES },
                gpu_core_count: 8,
                owned_coherent: u32::from(g.backend.owned_is_coherent()),
                va_start: di.va_start,
                va_size: di.va_size,
                max_bo_bytes: params.max_bo_bytes,
                address_space_generation: g.backend.address_space_generation(),
            };
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_memory_stats(
    dev: *mut NmV2Device,
    out_stats: *mut NmV2MemoryStats,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_stats.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let mut unlocked_frees = Vec::new();
        {
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            d.drain_pending_destroys(
                &mut g,
                false,
                if d.has_unlocked_free_tunnel() {
                    Some(&mut unlocked_frees)
                } else {
                    None
                },
            );
            let acc = g.registry.accounting();
            unsafe {
                *out_stats = NmV2MemoryStats {
                    allocated_bytes: acc.allocated_bytes,
                    resident_bytes: acc.resident_bytes,
                    inflight_bytes: acc.inflight_bytes,
                    reclaimable_bytes: acc.reclaimable_bytes,
                    retired_count: acc.retired_count,
                    active_resources: acc.active_resource_count as u32,
                    inflight_batches: g.lifecycle.inflight_count() as u32,
                };
            }
        }
        let _ = d.run_unlocked_bo_frees(unlocked_frees);
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_get_telemetry(
    dev: *mut NmV2Device,
    out_snap: *mut NmV2TelemetrySnapshot,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_snap.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let mut unlocked_frees = Vec::new();
        {
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            d.drain_pending_destroys(
                &mut g,
                false,
                if d.has_unlocked_free_tunnel() {
                    Some(&mut unlocked_frees)
                } else {
                    None
                },
            );
            let acc = g.registry.accounting();
            let t = g.telemetry;
            unsafe {
                *out_snap = NmV2TelemetrySnapshot {
                    gmem_pass_count: t.gmem_pass_count,
                    sysmem_pass_count: t.sysmem_pass_count,
                    ubwc_alloc_count: t.ubwc_alloc_count,
                    linear_alloc_count: t.linear_alloc_count,
                    tiled_alloc_count: t.tiled_alloc_count,
                    ubwc_pass_count: t.ubwc_pass_count,
                    cache_clean_calls: t.cache_clean_calls,
                    cache_clean_bytes: t.cache_clean_bytes,
                    cache_invalidate_calls: t.cache_invalidate_calls,
                    cache_invalidate_bytes: t.cache_invalidate_bytes,
                    submit_count: t.submit_count,
                    completed_count: t.completed_count,
                    last_submit_ns: t.last_submit_ns,
                    last_complete_ns: t.last_complete_ns,
                    allocated_bytes: acc.allocated_bytes,
                    resident_bytes: acc.resident_bytes,
                    inflight_bytes: acc.inflight_bytes,
                    gmem_fused_pass_count: t.gmem_fused_pass_count,
                    active_resources: acc.active_resource_count as u32,
                    inflight_batches: g.lifecycle.inflight_count() as u32,
                };
            }
        }
        let _ = d.run_unlocked_bo_frees(unlocked_frees);
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_reset_telemetry(dev: *mut NmV2Device) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        g.telemetry = DeviceTelemetry::default();
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_wait_idle(dev: *mut NmV2Device, timeout_ns: u64) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let target_fence = {
            let d = unsafe { &*dev };
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            g.poll_status_page_retire();
            g.retry_pending_bo_frees();
            g.drain_retired_fence_bo_frees(false);
            if g.lifecycle.inflight_count() == 0 && g.last_completed_fence >= g.last_submitted_fence
            {
                0
            } else {
                g.last_submitted_fence
            }
        };
        if target_fence == 0 {
            return NM_V2_OK;
        }
        nm_v2_wait_fence(dev, target_fence, timeout_ns)
    })
}

/// Capture the last use of a whole owned allocation under the same lock
/// order as submit. Views are covered by the ancestor leases. An aliasable
/// heap, external memory or untracked owner needs the conservative prefix.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_wait_idle(
    dev: *mut NmV2Device, id: u64, generation: u32, kind: u16, flags: u16, timeout_ns: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() { return NM_V2_ERR_INVALID_ARG; }
        let d = unsafe { &*dev };
        let target = {
            #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
            let Ok(_fifo) = d.submit_ioctl_lock.lock() else { return NM_V2_ERR_FAULT; };
            let Ok(mut g) = d.inner.lock() else { return NM_V2_ERR_FAULT; };
            g.poll_status_page_retire();
            let tok = token_from_raw(id, generation, kind, flags);
            let root = g.registry.get_live(tok).ok()
                .and_then(|r| g.registry.get_live(r.root_token).ok());
            match root {
                Some(r) if !r.root_is_heap && !g.backend.is_imported_id(r.descriptor.token.id) => {
                    let mut newest = 0;
                    let mut domains = 0;
                    r.last_use_fences.for_each_fence(|f| {
                        newest = newest.max(f.value);
                        domains += 1;
                    });
                    if domains > 1 {
                        g.last_submitted_fence
                    } else if r.active_leases != 0 && newest == 0 {
                        g.lifecycle
                            .newest_inflight_fence_for(r.descriptor.token.id)
                            .unwrap_or(g.last_submitted_fence)
                    } else {
                        newest
                    }
                }
                _ => g.last_submitted_fence,
            }
        };
        nm_v2_wait_fence(dev, target, timeout_ns)
    })
}

/// Enumerate the small subset of imported roots used by a sealed batch.
/// An overflow, stale lease or poisoned mutex returns the all-roots sentinel.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_import_roots(
    dev: *mut NmV2Device, batch: *const NmV2CommandBatch, ids: *mut u64, capacity: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if dev.is_null() || batch.is_null() || ids.is_null() || capacity == 0 || capacity > 1024 {
            return u32::MAX;
        }
        let d = unsafe { &*dev };
        let b = unsafe { &*batch };
        // 0-`d.inner`-lock fast path (v410): skip acquiring `d.inner` and scanning leases on the
        // ~93% of non-present batches that never touched an imported root BO or view. Drop `b.plan`
        // before locking `d.inner` on a hit to strictly preserve `d.inner -> b.plan` lock ordering.
        {
            let Ok(p) = b.plan.lock() else { return u32::MAX; };
            if !p.may_have_imported() {
                return 0;
            }
        }
        let Ok(g) = d.inner.lock() else { return u32::MAX; };
        if !g.backend.has_imported_bos() { return 0; }
        let Ok(p) = b.plan.lock() else { return u32::MAX; };
        let has_imp_views = !g.imported_view_ids.is_empty();
        let mut n = 0usize;
        for tok in p.lease_tokens() {
            if (tok.id & VIEW_TOKEN_TAG) != 0 && (!has_imp_views || !g.imported_view_ids.contains(&tok.id)) {
                continue;
            }
            let r = g.root_bo_token(tok);
            if !g.backend.is_imported_id(r.id) { continue; }
            if n == capacity as usize { return u32::MAX; }
            unsafe { ids.add(n).write(r.id); }
            n += 1;
        }
        n as u32
    })).unwrap_or(u32::MAX)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_set_priority(
    dev: *mut NmV2Device,
    foreground: u32,
    background: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match g.backend.set_priority(foreground, background) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_BACKEND,
        }
    })
}

/// Immediately purges cached/retired IB BOs, idle non-WS PM4 ring, and idle LRZ BO in the backend
/// pool (e.g. on macOS memory pressure or `-[unloadShaderCaches]`).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_purge_pools(dev: *mut NmV2Device) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        d.drain_pending_destroys(&mut g, false, None);
        g.poll_status_page_retire();
        g.backend.purge_ib_pool();
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        {
            let _ = g.backend.sweep_idle_pools(std::time::Duration::ZERO);
        }
        g.backend.retry_quarantined_raw_bos();
        g.retry_pending_bo_frees();
        g.drain_pending_lrz_bo_frees();
        g.drain_pending_vsc_bo_frees();
        g.drain_retired_fence_bo_frees(false);
        if g.submitted_fences.is_empty() && g.lrz_commit_pins == 0 {
            if let Some((_, tok, _, _)) = g.lrz_scratch_bo.take() {
                if g.backend.free_bo(tok).is_err() {
                    g.queue_failed_bo_free(tok);
                }
                g.lrz_last_used = None;
            }
        }
        if g.submitted_fences.is_empty() && g.vsc_commit_pins == 0 {
            if let Some((_, tok, _, _)) = g.vsc_bo.take() {
                if g.backend.free_bo(tok).is_err() {
                    g.queue_vsc_bo_free(tok);
                }
                g.vsc_last_used = None;
            }
        }
        if let Ok(mut p) = g.pools.lock() {
            p.plan_pool = Vec::new();
            p.wire_buf_pool = Vec::new();
            p.prepared_vecs_pool = Vec::new();
            p.prepare_scratch_pool = Vec::new();
            p.lease_set_pool = Vec::new();
        }
        NM_V2_OK
    })
}

/// Idle pool sweep called by the ObjC++ maintenance timer (non-blocking when `max_idle_ms > 0`,
/// blocking immediate purge when `max_idle_ms == 0`). Writes milliseconds until the next required
/// retry into `out_next_retry_ms` (0 if all idle pools are empty).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_sweep_idle_pools(
    dev: *mut NmV2Device,
    max_idle_ms: u64,
    out_next_retry_ms: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if !out_next_retry_ms.is_null() {
            unsafe { *out_next_retry_ms = 0 };
        }
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let mut unlocked_frees = Vec::new();
        let mut next_ms: Option<u64> = None;
        {
            let mut g = if max_idle_ms == 0 {
                match d.inner.lock() {
                    Ok(guard) => guard,
                    Err(_) => return NM_V2_ERR_FAULT,
                }
            } else {
                match d.inner.try_lock() {
                    Ok(guard) => guard,
                    Err(std::sync::TryLockError::WouldBlock) => {
                        if !out_next_retry_ms.is_null() {
                            unsafe { *out_next_retry_ms = 500 };
                        }
                        return NM_V2_OK;
                    }
                    Err(std::sync::TryLockError::Poisoned(_)) => return NM_V2_ERR_FAULT,
                }
            };
            d.drain_pending_destroys(
                &mut g,
                false,
                if d.has_unlocked_free_tunnel() {
                    Some(&mut unlocked_frees)
                } else {
                    None
                },
            );
            g.poll_status_page_retire();
            g.drain_retired_fence_bo_frees(false);
            let ttl = if max_idle_ms == 0 {
                std::time::Duration::ZERO
            } else {
                std::time::Duration::from_millis(max_idle_ms.max(500))
            };
            let mut fold_ms = |ms: u64| {
                let clamped = ms.max(100);
                next_ms = Some(match next_ms {
                    Some(cur) => cur.min(clamped),
                    None => clamped,
                });
            };
            // Retry tracked pending BO frees (publishing retirement receipts) and untracked
            // quarantined raw BOs BEFORE computing next_idle_sweep_retry_ms so any recovered
            // quarantine never returns a stale 500ms wakeup or loses a destroy_ex receipt.
            g.retry_pending_bo_frees();
            g.backend.retry_quarantined_raw_bos();
            #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
            {
                let _ = g.backend.sweep_idle_pools(ttl);
                if let Some(ms) = g.backend.next_idle_sweep_retry_ms(ttl) {
                    fold_ms(ms);
                }
            }
            #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
            let _ = ttl;
            g.drain_pending_lrz_bo_frees();
            g.drain_pending_vsc_bo_frees();
            if !g.pending_bo_free_retries.is_empty()
                || !g.pending_lrz_bo_frees.is_empty()
                || !g.pending_vsc_bo_frees.is_empty()
                || g.backend.has_quarantined_raw_bos()
            {
                fold_ms(500);
            }
            if g.lrz_scratch_bo.is_some() {
                if g.submitted_fences.is_empty() && g.lrz_commit_pins == 0 {
                    let lrz_ttl = if max_idle_ms == 0 {
                        std::time::Duration::ZERO
                    } else {
                        std::time::Duration::from_millis(max_idle_ms.max(3000))
                    };
                    let elapsed = g
                        .lrz_last_used
                        .map(|t| t.elapsed())
                        .unwrap_or(lrz_ttl);
                    if elapsed >= lrz_ttl {
                        if let Some((_, tok, _, _)) = g.lrz_scratch_bo.take() {
                            if g.backend.free_bo(tok).is_err() {
                                g.queue_lrz_bo_free(tok);
                                fold_ms(500);
                            }
                            g.lrz_last_used = None;
                        }
                    } else {
                        fold_ms(lrz_ttl.saturating_sub(elapsed).as_millis() as u64);
                    }
                } else {
                    fold_ms(500);
                }
            }
            if g.vsc_bo.is_some() {
                if g.submitted_fences.is_empty() && g.vsc_commit_pins == 0 {
                    let vsc_ttl = if max_idle_ms == 0 {
                        std::time::Duration::ZERO
                    } else {
                        std::time::Duration::from_millis(max_idle_ms.max(3000))
                    };
                    let elapsed = g
                        .vsc_last_used
                        .map(|t| t.elapsed())
                        .unwrap_or(vsc_ttl);
                    if elapsed >= vsc_ttl {
                        if let Some((_, tok, _, _)) = g.vsc_bo.take() {
                            if g.backend.free_bo(tok).is_err() {
                                g.queue_vsc_bo_free(tok);
                                fold_ms(500);
                            }
                            g.vsc_last_used = None;
                        }
                    } else {
                        fold_ms(vsc_ttl.saturating_sub(elapsed).as_millis() as u64);
                    }
                } else {
                    fold_ms(500);
                }
            }
        }
        if d.run_unlocked_bo_frees(unlocked_frees) {
            next_ms = Some(next_ms.map_or(500, |cur| cur.min(500)));
        }
        if !out_next_retry_ms.is_null() {
            unsafe { *out_next_retry_ms = next_ms.unwrap_or(0) };
        }
        NM_V2_OK
    })
}

/// Returns 1 if any temporary/rollback raw BO free failed and awaits maintenance sweep retry.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_has_quarantined_raw_bos(dev: *mut NmV2Device) -> i32 {
    if dev.is_null() {
        return 0;
    }
    let d = unsafe { &*dev };
    let Ok(g) = d.inner.lock() else {
        return 0;
    };
    i32::from(g.backend.has_quarantined_raw_bos())
}

/// Returns the latest submitted and completed GPU fence values after a 0-trap status-page poll.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_fence_state(
    dev: *mut NmV2Device,
    out_submitted: *mut u64,
    out_completed: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        // On macOS Tunnel mode, serve fence state completely lock-free from atomics + RO status
        // page (zero `d.inner.lock()` contention with submit / alloc / completion threads!).
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        if d.wait_fence_handle.is_some() {
            let sub = d.submitted_fence.load(Ordering::Acquire);
            let mut comp = d.retired_fence.load(Ordering::Acquire);
            if let Some((flags, sp_sub, global_retired, _)) = d.peek_status_page() {
                if (flags & backend_xnu_adreno::abi::status_page::FLAG_POISONED) == 0
                    && sub <= u32::MAX as u64
                    && (sp_sub.wrapping_sub(global_retired) as i32) >= 0
                {
                    comp = comp.max(u64::from(global_retired).min(sub));
                }
            }
            if !out_submitted.is_null() {
                unsafe {
                    *out_submitted = sub;
                }
            }
            if !out_completed.is_null() {
                unsafe {
                    *out_completed = comp;
                }
            }
            return NM_V2_OK;
        }
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        g.poll_status_page_retire();
        g.drain_retired_fence_bo_frees(false);
        if !out_submitted.is_null() {
            unsafe {
                *out_submitted = g.last_submitted_fence;
            }
        }
        if !out_completed.is_null() {
            unsafe {
                *out_completed = g.last_completed_fence;
            }
        }
        NM_V2_OK
    })
}

/// Lock-free read of the kernel RO shared status page `flags` word (`status_page::FLAG_*`),
/// returning `0` when the status page is unavailable.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_status_flags(dev: *mut NmV2Device) -> u32 {
    if dev.is_null() {
        return 0;
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    {
        let d = unsafe { &*dev };
        if let Some((flags, _, _, _)) = d.peek_status_page() {
            return flags;
        }
    }
    0
}

/// Queries `Adreno740` kernel `NativeAdrenoParamsMemoryPressure`; if set, purges backend IB BO
/// caches immediately and sets `*out_under_pressure = 1` so ObjC++ can trim its pools too.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_trim_on_pressure(
    dev: *mut NmV2Device,
    out_under_pressure: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if !out_under_pressure.is_null() {
            unsafe {
                *out_under_pressure = 0;
            }
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match g.backend.has_memory_pressure() {
            Ok(pressure) => {
                if pressure {
                    g.retry_pending_bo_frees();
                    if !out_under_pressure.is_null() {
                        unsafe {
                            *out_under_pressure = 1;
                        }
                    }
                }
                NM_V2_OK
            }
            Err(_) => NM_V2_ERR_BACKEND,
        }
    })
}

/// Queries DPU UBWC 4.0 scanout mode (0=unset/off, 1=apps, 2=all) via `NativeAdreno` IOKit
/// `QUERY` (`params_flags` bits 10..11), avoiding `sysctl-read` sandbox denials on iOS.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_dpu_ubwc_scanout_mode(dev: *mut NmV2Device) -> i32 {
    if dev.is_null() {
        return 0;
    }
    let d = unsafe { &*dev };
    let Ok(mut g) = d.inner.lock() else {
        return 0;
    };
    match g.backend.query_dpu_ubwc_scanout_mode() {
        Ok(mode) if mode <= 2 => mode as i32,
        _ => 0,
    }
}

fn resource_alloc_impl(
    dev: *mut NmV2Device,
    kind: u16,
    size_bytes: u64,
    align_bytes: u32,
    pixel_format: u16,
    layout: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    host_import_addr: u64,
    gpu_access_mask: u32,
    out_gpu_access_mask: *mut u32,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    if dev.is_null() || out_res.is_null() || size_bytes == 0 {
        return NM_V2_ERR_INVALID_ARG;
    }
    unsafe {
        *out_res = NmV2ResourceInfo::default();
    }
    if layout != ImageLayout::Linear as u16
        && layout != ImageLayout::Tiled6_3 as u16
        && layout != ImageLayout::Ubwc4 as u16
    {
        return NM_V2_ERR_INVALID_ARG;
    }
    if layout == ImageLayout::Ubwc4 as u16 && host_import_addr != 0 {
        let is_bgra8_ios = kind == ResourceKind::ExternalIoSurface as u16
            && (pixel_format == PixelFormat::Bgra8Unorm as u16
                || pixel_format == PixelFormat::Bgra8UnormSrgb as u16);
        if !is_bgra8_ios {
            return NM_V2_ERR_UNSUPPORTED;
        }
    }
    if metal_plan::is_compressed_format(pixel_format) {
        if layout == ImageLayout::Ubwc4 as u16 {
            return NM_V2_ERR_UNSUPPORTED;
        }
        if width > 0 && height > 0 {
            let min_row = metal_plan::format_tight_row_bytes(pixel_format, width);
            let block_rows = u64::from(metal_plan::format_block_rows(pixel_format, height));
            if stride_bytes == 0 || (stride_bytes & 63) != 0 || u64::from(stride_bytes) < min_row {
                return NM_V2_ERR_INVALID_ARG;
            }
            let Some(min_tight) = block_rows
                .saturating_sub(1)
                .checked_mul(u64::from(stride_bytes))
                .and_then(|v| v.checked_add(min_row))
            else {
                return NM_V2_ERR_INVALID_ARG;
            };
            if size_bytes < min_tight {
                return NM_V2_ERR_INVALID_ARG;
            }
        }
    }
    let want_gpu_private = (gpu_access_mask & 0x10) != 0 && host_import_addr == 0;
    let want_no_cpu_map = (gpu_access_mask & 0x20) != 0 && host_import_addr == 0;
    let req_gpu_access = if (gpu_access_mask & 3) == 0 {
        3
    } else {
        (gpu_access_mask & 3) | 1
    };
    let req = ResourceAllocRequest {
        kind: if kind == 0 { ResourceKind::Buffer as u16 } else { kind },
        size_bytes,
        align_bytes: align_bytes.max(4096),
        layout,
        pixel_format,
        width,
        height,
        stride_bytes,
        visibility: NmVisibilityContract {
            coherency_mode: if host_import_addr != 0 {
                CoherencyMode::HostImportExplicitMaint as u32
            } else {
                CoherencyMode::OwnedCoherent as u32
            },
            cpu_access_mask: if want_gpu_private { 0 } else { 3 },
            gpu_access_mask: req_gpu_access,
            capability_flags: if want_no_cpu_map {
                native_metal_schema::visibility_flags::NO_CPU_MAP
            } else {
                0
            },
        },
        external_handle: if host_import_addr != 0 {
            Some(host_import_addr)
        } else {
            None
        },
    };
    const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
    let d = unsafe { &*dev };
    // Reclaim over-budget pending_fence_bo_frees (including queued destroys) before allocating.
    {
        let mut alloc_bg_frees: Vec<(backend_xnu_adreno::PreparedBoFree, bool)> = Vec::new();
        let needs_reclaim = {
            let Ok(mut g0) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            d.drain_pending_destroys(
                &mut g0,
                false,
                if d.has_unlocked_free_tunnel() { Some(&mut alloc_bg_frees) } else { None },
            );
            g0.pending_fence_bo_free_bytes > 0
        };
        let _ = d.run_unlocked_bo_frees(alloc_bg_frees);
        if needs_reclaim {
            reclaim_deferred_bo_free_budget(dev);
        }
    }
    let (mut g, desc) = {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let unlocked_tunnel = {
            static DISABLE_UNLOCKED_ALLOC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let disabled = *DISABLE_UNLOCKED_ALLOC.get_or_init(|| {
                matches!(
                    std::env::var("NATIVE_METAL_DISABLE_UNLOCKED_ALLOC").as_deref(),
                    Ok(v) if !v.is_empty() && v != "0"
                )
            });
            if !disabled {
                d.wait_fence_handle
            } else {
                None
            }
        };
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let unlocked_tunnel: Option<(u32, u32)> = None;

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let unlocked_res = if let Some((connect, selector)) = unlocked_tunnel {
            if host_import_addr == 0 {
                let prep_res = {
                    let Ok(mut g0) = d.inner.lock() else {
                        return NM_V2_ERR_FAULT;
                    };
                    g0.last_error.clear();
                    match g0.backend.prepare_owned_alloc(&req) {
                        Ok(p) => Ok(p),
                        Err(backend_xnu_adreno::XnuAdrenoError::VaSpaceExhausted) => {
                            let mut uf = Vec::new();
                            if d.has_unlocked_free_tunnel() {
                                d.drain_pending_destroys(&mut g0, false, Some(&mut uf));
                                g0.poll_status_page_retire_collecting(Some(&mut uf));
                                g0.drain_retired_fence_bo_frees_collecting(false, Some(&mut uf));
                            } else {
                                d.drain_pending_destroys(&mut g0, false, None);
                                g0.poll_status_page_retire();
                                g0.drain_retired_fence_bo_frees(false);
                                g0.retry_pending_bo_frees();
                            }
                            g0.backend.purge_ib_pool();
                            g0.backend.retry_quarantined_raw_bos();
                            drop(g0);
                            let _ = d.run_unlocked_bo_frees(uf);
                            reclaim_deferred_bo_free_budget(dev);
                            g0 = match d.inner.lock() {
                                Ok(guard) => guard,
                                Err(_) => return NM_V2_ERR_FAULT,
                            };
                            g0.backend.prepare_owned_alloc(&req)
                        }
                        Err(e) => Err(e),
                    }
                };
                match prep_res {
                    Ok(prep) => {
                        // SAFETY: this device owns the live tunnel and the matching preparation.
                        let outcome = unsafe {
                            backend_xnu_adreno::execute_prepared_owned_alloc_tunnel_raw(connect, selector, &prep)
                        };
                        let Ok(mut g1) = d.inner.lock() else {
                            return NM_V2_ERR_FAULT;
                        };
                        match g1.backend.finish_prepared_owned_alloc(prep, outcome) {
                            Ok(desc) => Some(Ok((g1, desc))),
                            Err(e) => Some(Err((g1, e))),
                        }
                    }
                    Err(e) => {
                        let Ok(g1) = d.inner.lock() else {
                            return NM_V2_ERR_FAULT;
                        };
                        Some(Err((g1, e)))
                    }
                }
            } else {
                // v436: Execute host/IOSurface `BO_IMPORT` + `BO_MAP` strictly OUTSIDE `d.inner.lock()`
                // so WindowServer IOSurface imports never stall `rt-submit` or `nm_v2_resource_alloc_in_heap`.
                let prep_res = {
                    let Ok(mut g0) = d.inner.lock() else {
                        return NM_V2_ERR_FAULT;
                    };
                    g0.last_error.clear();
                    match g0.backend.prepare_host_import(&req) {
                        Ok(p) => Ok(p),
                        Err(backend_xnu_adreno::XnuAdrenoError::VaSpaceExhausted) => {
                            let mut uf = Vec::new();
                            if d.has_unlocked_free_tunnel() {
                                d.drain_pending_destroys(&mut g0, false, Some(&mut uf));
                                g0.poll_status_page_retire_collecting(Some(&mut uf));
                                g0.drain_retired_fence_bo_frees_collecting(false, Some(&mut uf));
                            } else {
                                d.drain_pending_destroys(&mut g0, false, None);
                                g0.poll_status_page_retire();
                                g0.drain_retired_fence_bo_frees(false);
                                g0.retry_pending_bo_frees();
                            }
                            g0.backend.purge_ib_pool();
                            g0.backend.retry_quarantined_raw_bos();
                            drop(g0);
                            let _ = d.run_unlocked_bo_frees(uf);
                            reclaim_deferred_bo_free_budget(dev);
                            g0 = match d.inner.lock() {
                                Ok(guard) => guard,
                                Err(_) => return NM_V2_ERR_FAULT,
                            };
                            g0.backend.prepare_host_import(&req)
                        }
                        Err(e) => Err(e),
                    }
                };
                match prep_res {
                    Ok(prep) => {
                        // SAFETY: this device owns the live tunnel and the matching preparation.
                        let outcome = unsafe {
                            backend_xnu_adreno::execute_prepared_host_import_tunnel_raw(connect, selector, &prep)
                        };
                        let Ok(mut g1) = d.inner.lock() else {
                            return NM_V2_ERR_FAULT;
                        };
                        match g1.backend.finish_prepared_host_import(prep, outcome) {
                            Ok(desc) => Some(Ok((g1, desc))),
                            Err(e) => Some(Err((g1, e))),
                        }
                    }
                    Err(e) => {
                        let Ok(g1) = d.inner.lock() else {
                            return NM_V2_ERR_FAULT;
                        };
                        Some(Err((g1, e)))
                    }
                }
            }
        } else {
            None
        };
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let unlocked_res: Option<Result<(std::sync::MutexGuard<'_, DeviceInner>, NmResourceDescriptor), (std::sync::MutexGuard<'_, DeviceInner>, backend_xnu_adreno::XnuAdrenoError)>> = None;

        let (mut g, alloc_res) = if let Some(ures) = unlocked_res {
            match ures {
                Ok((g1, desc)) => (g1, Ok(desc)),
                Err((mut g1, e)) => {
                    if let Some(tok) = g1.backend.take_last_failed_rollback_token() {
                        g1.queue_failed_bo_free(tok);
                        g1.pending_ex_roots.insert(ex_root_key(tok));
                        unsafe {
                            *out_res = NmV2ResourceInfo {
                                token_id: tok.id,
                                token_generation: tok.generation,
                                token_kind: tok.kind,
                                token_flags: tok.flags,
                                ..NmV2ResourceInfo::default()
                            };
                        }
                        g1.last_error = format!(
                            "allocate_or_import failed and rollback BO_FREE failed (tok={}): {:?}",
                            tok.id, e
                        );
                        drop(g1);
                        reclaim_deferred_bo_free_budget(dev);
                        return NM_V2_ERR_BACKEND;
                    }
                    let is_retryable = matches!(
                        e,
                        backend_xnu_adreno::XnuAdrenoError::VaSpaceExhausted
                            | backend_xnu_adreno::XnuAdrenoError::IoKitError {
                                method: backend_xnu_adreno::abi::method::BO_ALLOC
                                    | backend_xnu_adreno::abi::method::BO_IMPORT
                                    | backend_xnu_adreno::abi::method::BO_CPU_MAP
                                    | backend_xnu_adreno::abi::method::BO_MAP,
                                ..
                            }
                    ) && !matches!(
                        e,
                        backend_xnu_adreno::XnuAdrenoError::IoKitError {
                            method: backend_xnu_adreno::abi::method::BO_MAP,
                            status: K_IORETURN_BAD_ARGUMENT,
                        }
                    );
                    let res = if is_retryable {
                        let mut uf = Vec::new();
                        if d.has_unlocked_free_tunnel() {
                            d.drain_pending_destroys(&mut g1, false, Some(&mut uf));
                            g1.poll_status_page_retire_collecting(Some(&mut uf));
                            g1.drain_retired_fence_bo_frees_collecting(false, Some(&mut uf));
                        } else {
                            d.drain_pending_destroys(&mut g1, false, None);
                            g1.poll_status_page_retire();
                            g1.drain_retired_fence_bo_frees(false);
                            g1.retry_pending_bo_frees();
                        }
                        g1.backend.purge_ib_pool();
                        g1.backend.retry_quarantined_raw_bos();
                        drop(g1);
                        let _ = d.run_unlocked_bo_frees(uf);
                        reclaim_deferred_bo_free_budget(dev);
                        g1 = match d.inner.lock() {
                            Ok(guard) => guard,
                            Err(_) => return NM_V2_ERR_FAULT,
                        };
                        g1.backend.allocate_or_import(&req)
                    } else {
                        Err(e)
                    };
                    (g1, res)
                }
            }
        } else {
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            g.last_error.clear();
            let res = match g.backend.allocate_or_import(&req) {
                Ok(desc) => Ok(desc),
                Err(e) => {
                    if let Some(tok) = g.backend.take_last_failed_rollback_token() {
                        g.queue_failed_bo_free(tok);
                        g.pending_ex_roots.insert(ex_root_key(tok));
                        unsafe {
                            *out_res = NmV2ResourceInfo {
                                token_id: tok.id,
                                token_generation: tok.generation,
                                token_kind: tok.kind,
                                token_flags: tok.flags,
                                ..NmV2ResourceInfo::default()
                            };
                        }
                        g.last_error = format!(
                            "allocate_or_import failed and rollback BO_FREE failed (tok={}): {:?}",
                            tok.id, e
                        );
                        drop(g);
                        reclaim_deferred_bo_free_budget(dev);
                        return NM_V2_ERR_BACKEND;
                    }
                    // 0-trap reclaim: drain deferred destroys, retire GPU-completed fences, free PendingDestroy
                    // BOs, purge IB pool, and retry quarantined frees before giving up or blocking.
                    let mut uf = Vec::new();
                    if d.has_unlocked_free_tunnel() {
                        d.drain_pending_destroys(&mut g, false, Some(&mut uf));
                        g.poll_status_page_retire_collecting(Some(&mut uf));
                        g.drain_retired_fence_bo_frees_collecting(false, Some(&mut uf));
                    } else {
                        d.drain_pending_destroys(&mut g, false, None);
                        g.poll_status_page_retire();
                        g.drain_retired_fence_bo_frees(false);
                        g.retry_pending_bo_frees();
                    }
                    g.backend.purge_ib_pool();
                    g.backend.retry_quarantined_raw_bos();
                    drop(g);
                    let _ = d.run_unlocked_bo_frees(uf);
                    reclaim_deferred_bo_free_budget(dev);
                    g = match d.inner.lock() {
                        Ok(guard) => guard,
                        Err(_) => return NM_V2_ERR_FAULT,
                    };
                    g.backend.allocate_or_import(&req)
                }
            };
            (g, res)
        };
        match alloc_res {
            Ok(desc) => (g, desc),
            Err(e) => {
                if let Some(tok) = g.backend.take_last_failed_rollback_token() {
                    g.queue_failed_bo_free(tok);
                    g.pending_ex_roots.insert(ex_root_key(tok));
                    unsafe {
                        *out_res = NmV2ResourceInfo {
                            token_id: tok.id,
                            token_generation: tok.generation,
                            token_kind: tok.kind,
                            token_flags: tok.flags,
                            ..NmV2ResourceInfo::default()
                        };
                    }
                    g.last_error = format!(
                        "allocate_or_import failed and rollback BO_FREE failed (tok={}): {:?}",
                        tok.id, e
                    );
                    drop(g);
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_BACKEND;
                }
                let is_import_alias_conflict = matches!(
                    e,
                    backend_xnu_adreno::XnuAdrenoError::IoKitError {
                        method: backend_xnu_adreno::abi::method::BO_MAP,
                        status: K_IORETURN_BAD_ARGUMENT,
                    }
                ) && host_import_addr != 0
                    && (req.visibility.gpu_access_mask & 2) != 0;
                let is_reclaimable_oom = matches!(
                    e,
                    backend_xnu_adreno::XnuAdrenoError::VaSpaceExhausted
                        | backend_xnu_adreno::XnuAdrenoError::IoKitError {
                            method: backend_xnu_adreno::abi::method::BO_ALLOC
                                | backend_xnu_adreno::abi::method::BO_CPU_MAP
                                | backend_xnu_adreno::abi::method::BO_MAP,
                            ..
                        }
                );
                let should_drain = (is_import_alias_conflict || is_reclaimable_oom)
                    && (g.registry.has_pending_destroy()
                        || g.lifecycle.inflight_count() > 0
                        || !g.pending_fence_bo_frees.is_empty())
                    && g.last_submitted_fence > 0;
                if !should_drain {
                    g.last_error = format!(
                        "allocate_or_import failed: {:?} (kind={} layout={} fmt={} {}x{} stride={} bytes={} ext={})",
                        e, req.kind, req.layout, req.pixel_format, req.width, req.height,
                        req.stride_bytes, req.size_bytes, host_import_addr != 0
                    );
                    drop(g);
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_BACKEND;
                }
                // Wait & retire the latest in-flight fence so PendingDestroy BOs and in-flight IBs
                // are unwired/unmapped before retrying allocation.
                let drain_fence = g.last_submitted_fence;
                drop(g);
                let wrc = nm_v2_wait_fence(dev, drain_fence, 2_000_000_000);
                if wrc == NM_V2_ERR_FAULT {
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_FAULT;
                }
                let Ok(mut g2) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                if wrc != NM_V2_OK {
                    g2.last_error = format!(
                        "deferred drain wait failed rc={} before alloc retry (fence={})",
                        wrc, drain_fence
                    );
                    drop(g2);
                    reclaim_deferred_bo_free_budget(dev);
                    return wrc;
                }
                let mut uf = Vec::new();
                if d.has_unlocked_free_tunnel() {
                    g2.poll_status_page_retire_collecting(Some(&mut uf));
                    g2.drain_retired_fence_bo_frees_collecting(false, Some(&mut uf));
                } else {
                    g2.poll_status_page_retire();
                    g2.drain_retired_fence_bo_frees(false);
                    g2.retry_pending_bo_frees();
                }
                g2.backend.purge_ib_pool();
                g2.backend.retry_quarantined_raw_bos();
                drop(g2);
                let _ = d.run_unlocked_bo_frees(uf);
                reclaim_deferred_bo_free_budget(dev);
                let Ok(mut g2) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                match g2.backend.allocate_or_import(&req) {
                    Ok(desc) => (g2, desc),
                    Err(e2) => {
                        if let Some(tok) = g2.backend.take_last_failed_rollback_token() {
                            g2.queue_failed_bo_free(tok);
                            g2.pending_ex_roots.insert(ex_root_key(tok));
                            unsafe {
                                *out_res = NmV2ResourceInfo {
                                    token_id: tok.id,
                                    token_generation: tok.generation,
                                    token_kind: tok.kind,
                                    token_flags: tok.flags,
                                    ..NmV2ResourceInfo::default()
                                };
                            }
                        }
                        g2.last_error = format!(
                            "allocate_or_import failed after deferred drain: {:?} (kind={} layout={} fmt={} {}x{} stride={} bytes={} ext={})",
                            e2, req.kind, req.layout, req.pixel_format, req.width, req.height,
                            req.stride_bytes, req.size_bytes, host_import_addr != 0
                        );
                        drop(g2);
                        reclaim_deferred_bo_free_budget(dev);
                        return NM_V2_ERR_BACKEND;
                    }
                }
            }
        }
    };
    g.sync_registry_generation();
    let reg_res = match g.registry.register_resource(desc, None, None) {
        Ok(tok) => Ok(tok),
        Err(metal_plan::ResourceError::QuotaExceeded(_)) => {
            let mut uf = Vec::new();
            if d.has_unlocked_free_tunnel() {
                d.drain_pending_destroys(&mut g, false, Some(&mut uf));
                g.poll_status_page_retire_collecting(Some(&mut uf));
                g.drain_retired_fence_bo_frees_collecting(false, Some(&mut uf));
            } else {
                d.drain_pending_destroys(&mut g, false, None);
                g.poll_status_page_retire();
                g.drain_retired_fence_bo_frees(false);
                g.retry_pending_bo_frees();
            }
            drop(g);
            let _ = d.run_unlocked_bo_frees(uf);
            reclaim_deferred_bo_free_budget(dev);
            g = match d.inner.lock() {
                Ok(guard) => guard,
                Err(_) => return NM_V2_ERR_FAULT,
            };
            g.registry.register_resource(desc, None, None)
        }
        Err(e) => Err(e),
    };
    if let Err(e) = reg_res {
        let acct = g.registry.accounting();
        g.last_error = format!(
            "register_resource failed: {:?} (resident={} add={} active={} ext_ios={})",
            e, acct.resident_bytes, desc.gpu_addr.size_bytes,
            acct.active_resource_count, acct.external_iosurface_count
        );
        if g.backend.free_bo(desc.token).is_err() {
            // P1 #2: Keep the mapped BO trackable & pollable via `nm_v2_resource_destroy_ex` so
            // callers retain IOSurface/host backing until kernel BO_FREE succeeds.
            g.queue_failed_bo_free(desc.token);
            g.pending_ex_roots.insert(ex_root_key(desc.token));
            unsafe {
                *out_res = NmV2ResourceInfo {
                    token_id: desc.token.id,
                    token_generation: desc.token.generation,
                    token_kind: desc.token.kind,
                    token_flags: desc.token.flags,
                    gpu_va: 0,
                    size_bytes: desc.gpu_addr.size_bytes,
                    cpu_ptr: core::ptr::null_mut(),
                    coherency_mode: desc.visibility.coherency_mode,
                    stride_bytes: desc.stride_bytes,
                };
            }
        }
        drop(g);
        reclaim_deferred_bo_free_budget(dev);
        return NM_V2_ERR_PLAN;
    }
    let created_fence = g.last_submitted_fence;
    g.root_created_fence.insert(desc.token.id, created_fence);
    if g.backend.is_imported_id(desc.token.id) {
        d.imported_token_filter.insert(desc.token.id);
    }
    if host_import_addr != 0 {
        // R15-1 / R16-1: Initial host-imported bytes (including verified Managed NoCopy roots) may
        // sit dirty in CPU dcache at import time; mark full-BO dirty (`None`) and leave
        // `root_cleaned_cpu_gen` absent (`None != Some(0)`) so the first GPU access always cleans
        // the entire imported BO once without perturbing initial `IOSurface` `cpu_tag` gen (`0`).
        g.root_cleaned_cpu_gen.remove(&desc.token.id);
        g.root_dirty_byte_range.insert(desc.token.id, None);
        g.cache.mark_cpu_written(desc.token);
    }
    if layout == ImageLayout::Ubwc4 as u16 {
        if want_no_cpu_map {
            // v437: Private NO_CPU_MAP UBWC 4.0 BO skipped BO_CPU_MAP/IOConnectMapMemory64;
            // lazily initialize UBWC flag plane (and color pixels if needed) on GPU timeline.
            g.registry.set_needs_ubwc_flag_init(desc.token.id, true);
        } else {
            // Backend initialized the 0xFF uncompressed UBWC flag plane via CPU view; mark dirty
            // so non-coherent backends clean it before first GPU access.
            g.cache.mark_cpu_written(desc.token);
        }
        g.telemetry.ubwc_alloc_count = g.telemetry.ubwc_alloc_count.saturating_add(1);
    } else if layout == ImageLayout::Tiled6_3 as u16 {
        g.telemetry.tiled_alloc_count = g.telemetry.tiled_alloc_count.saturating_add(1);
    } else if req.kind == ResourceKind::Texture2D as u16 || pixel_format != 0 {
        g.telemetry.linear_alloc_count = g.telemetry.linear_alloc_count.saturating_add(1);
    }
    let cpu_ptr = g
        .backend
        .bo_cpu_ptr(desc.token)
        .map(|(p, _)| p.cast::<c_void>())
        .unwrap_or(core::ptr::null_mut());
    if !out_gpu_access_mask.is_null() {
        unsafe {
            *out_gpu_access_mask = desc.visibility.gpu_access_mask;
        }
    }
    unsafe {
        *out_res = NmV2ResourceInfo {
            token_id: desc.token.id,
            token_generation: desc.token.generation,
            token_kind: desc.token.kind,
            token_flags: desc.token.flags,
            gpu_va: desc.gpu_addr.va,
            size_bytes: desc.gpu_addr.size_bytes,
            cpu_ptr,
            coherency_mode: desc.visibility.coherency_mode,
            stride_bytes: desc.stride_bytes,
        };
    }
    // Retry drains during allocation can introduce deferred frees after the initial budget check.
    let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
    drop(g);
    if needs_reclaim {
        reclaim_deferred_bo_free_budget(dev);
    }
    NM_V2_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_alloc(
    dev: *mut NmV2Device,
    kind: u16,
    size_bytes: u64,
    align_bytes: u32,
    pixel_format: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    host_import_addr: u64,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        resource_alloc_impl(
            dev,
            kind,
            size_bytes,
            align_bytes,
            pixel_format,
            ImageLayout::Linear as u16,
            width,
            height,
            stride_bytes,
            host_import_addr,
            3,
            core::ptr::null_mut(),
            out_res,
        )
    })
}

/// Phase 3 Layer 3: Allocate a GPU resource with explicit A740 image layout (`NM_LAYOUT_LINEAR`
/// or `NM_LAYOUT_UBWC_4`). UBWC 4.0 is strictly restricted to owned (non-external) surfaces.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_alloc_with_layout(
    dev: *mut NmV2Device,
    kind: u16,
    size_bytes: u64,
    align_bytes: u32,
    pixel_format: u16,
    layout: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    host_import_addr: u64,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        resource_alloc_impl(
            dev,
            kind,
            size_bytes,
            align_bytes,
            pixel_format,
            layout,
            width,
            height,
            stride_bytes,
            host_import_addr,
            3,
            core::ptr::null_mut(),
            out_res,
        )
    })
}

/// Phase 5 120 Hz (`import ro`): Allocate or import a GPU resource with explicit `gpu_access_mask`
/// (`1` = GPU read-only -> `BO_MAP(READ)` hardware I/O coherent `import ro`, `3` = read/write)
/// and optional `out_gpu_access_mask` reporting the effective mapped permissions (including any
/// `RO -> RW` same-process `aliasClass` fallback).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_alloc_ex(
    dev: *mut NmV2Device,
    kind: u16,
    size_bytes: u64,
    align_bytes: u32,
    pixel_format: u16,
    layout: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    host_import_addr: u64,
    gpu_access_mask: u32,
    out_gpu_access_mask: *mut u32,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        resource_alloc_impl(
            dev,
            kind,
            size_bytes,
            align_bytes,
            pixel_format,
            layout,
            width,
            height,
            stride_bytes,
            host_import_addr,
            gpu_access_mask,
            out_gpu_access_mask,
            out_res,
        )
    })
}

fn resource_create_view_impl(
    dev: *mut NmV2Device,
    parent_id: u64,
    parent_gen: u32,
    parent_kind: u16,
    parent_flags: u16,
    view_kind: u16,
    view_layout: u16,
    byte_offset: u64,
    view_size_bytes: u64,
    pixel_format: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    if dev.is_null() || out_res.is_null() || parent_id == 0 || view_size_bytes == 0 {
        return NM_V2_ERR_INVALID_ARG;
    }
    if view_layout != ImageLayout::Linear as u16
        && view_layout != ImageLayout::Tiled6_3 as u16
        && view_layout != ImageLayout::Ubwc4 as u16
    {
        return NM_V2_ERR_INVALID_ARG;
    }
    let d = unsafe { &*dev };
    let Ok(mut g) = d.inner.lock() else {
        return NM_V2_ERR_FAULT;
    };
    d.drain_pending_heap_ops(&mut g);
    g.last_error.clear();
    let parent_tok = token_from_raw(parent_id, parent_gen, parent_kind, parent_flags);
    let parent_desc = match g.registry.get_live(parent_tok) {
        Ok(r) => r.descriptor,
        Err(e) => {
            g.last_error = format!("view parent not live: {:?} (parent_id={})", e, parent_id);
            return NM_V2_ERR_PLAN;
        }
    };
    if parent_desc.gpu_addr.address_space_generation != g.backend.address_space_generation() {
        g.last_error = format!(
            "view parent stale address_space_generation={} current={}",
            parent_desc.gpu_addr.address_space_generation,
            g.backend.address_space_generation()
        );
        return NM_V2_ERR_FAULT;
    }
    // Contract 7: UBWC_4 parents only allow full-surface same-layout views (format/swizzle
    // reinterpret) or D32F/S8 plane views; TILE6_3 parents allow full-surface views, level-0
    // slice views, OR 4 KiB-aligned multi-mip/multi-slice sub-views matching A740 TILE6_3
    // macrotile pitch/height/size alignment (including BC/ASTC/ETC2 compressed views).
    // Linear or arbitrary unaligned sub-range views over tiled/UBWC backing are strictly rejected.
    if parent_desc.layout == ImageLayout::Ubwc4 as u16
        || parent_desc.layout == ImageLayout::Tiled6_3 as u16
    {
        let (parent_bw, parent_bh, parent_bpb) =
            metal_plan::format_block_info(parent_desc.pixel_format);
        let (view_bw, view_bh, view_bpb) = metal_plan::format_block_info(pixel_format);
        let fmt_compat = parent_bpb > 0
            && view_bpb == parent_bpb
            && view_bw == parent_bw
            && view_bh == parent_bh;
        let parent_samples = g
            .tiled_sample_counts
            .get(&parent_desc.token.id)
            .copied()
            .unwrap_or(1u32);
        let full_surface_ok = view_layout == parent_desc.layout
            && byte_offset == 0
            && view_size_bytes == parent_desc.gpu_addr.size_bytes
            && width == parent_desc.width
            && height == parent_desc.height
            && stride_bytes == parent_desc.stride_bytes
            && fmt_compat;
        let tiled63_subview_ok = parent_desc.layout == ImageLayout::Tiled6_3 as u16
            && view_layout == ImageLayout::Tiled6_3 as u16
            && fmt_compat
            && width > 0
            && height > 0
            && width <= parent_desc.width
            && height <= parent_desc.height
            && view_size_bytes > 0
            && (byte_offset & 4095) == 0
            && metal_plan::compute_tiled63_layout(
                parent_desc.width,
                parent_desc.height,
                parent_desc.pixel_format,
                parent_samples,
                1,
            )
            .zip(metal_plan::compute_tiled63_layout(
                width,
                height,
                pixel_format,
                parent_samples,
                1,
            ))
            .is_some_and(|(pt, vt)| {
                let ls = u64::from(pt.layer_size);
                let is_full_mip0 = width == parent_desc.width && height == parent_desc.height;
                let exact_slice_ok = ls > 0
                    && stride_bytes == pt.pixel_pitch
                    && (byte_offset % ls) == 0
                    && view_size_bytes >= ls
                    && (view_size_bytes % ls) == 0;
                // 1x TILE6_3 mip/sub-slice views may start on any 4 KiB mip offset when smaller
                // than mip 0, or at zero or past one full mip-0 layer for mipmapped array slices.
                // MSAA parents and padded/mismatched parent strides stay strictly on exact slices.
                let mip_subview_ok = parent_samples == 1
                    && (!is_full_mip0
                        || (ls > 0
                            && (byte_offset == 0 || byte_offset >= ls)
                            && view_size_bytes >= ls))
                    && pt.pitchalign_rel == vt.pitchalign_rel
                    && pt.height_align == vt.height_align
                    && stride_bytes >= vt.pixel_pitch
                    && (stride_bytes % vt.pitch_align_bytes) == 0
                    && view_size_bytes >= u64::from(vt.layer_size);
                pt.pixel_pitch == parent_desc.stride_bytes && (exact_slice_ok || mip_subview_ok)
            });
        let ubwc4_subview_ok = parent_desc.layout == ImageLayout::Ubwc4 as u16
            && view_layout == ImageLayout::Ubwc4 as u16
            && fmt_compat
            && width > 0
            && height > 0
            && width <= parent_desc.width
            && height <= parent_desc.height
            && view_size_bytes > 0
            && (byte_offset & 4095) == 0
            && (view_size_bytes & 4095) == 0
            && metal_plan::compute_tiled63_layout(
                parent_desc.width,
                parent_desc.height,
                parent_desc.pixel_format,
                parent_samples,
                1,
            )
            .zip(metal_plan::compute_tiled63_layout(
                width,
                height,
                pixel_format,
                parent_samples,
                1,
            ))
            .is_some_and(|(pt, vt)| {
                pt.pitchalign_rel == vt.pitchalign_rel
                    && pt.height_align == vt.height_align
                    && stride_bytes >= vt.pixel_pitch
                    && (stride_bytes % vt.pitch_align_bytes) == 0
                    && view_size_bytes >= u64::from(vt.layer_size)
            });
        let d32fs8_plane_ok = parent_desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16
            && width <= parent_desc.width
            && height <= parent_desc.height
            && (byte_offset & 4095) == 0
            && view_size_bytes > 0
            && ((parent_desc.layout == ImageLayout::Tiled6_3 as u16
                && view_layout == ImageLayout::Tiled6_3 as u16
                && (pixel_format == PixelFormat::Stencil8 as u16
                    || pixel_format == PixelFormat::Depth32Float as u16)
                && metal_plan::compute_tiled63_layout(
                    width,
                    height,
                    pixel_format,
                    parent_samples,
                    1,
                )
                .is_some_and(|p| {
                    stride_bytes >= p.pixel_pitch
                        && stride_bytes % p.pitch_align_bytes == 0
                        && view_size_bytes >= u64::from(p.layer_size)
                }))
                || (parent_desc.layout == ImageLayout::Ubwc4 as u16
                    && width == parent_desc.width
                    && height == parent_desc.height
                    && ((pixel_format == PixelFormat::Depth32Float as u16
                        && view_layout == ImageLayout::Ubwc4 as u16
                        && byte_offset == 0
                        && metal_plan::compute_ubwc4_layout(
                            width,
                            height,
                            PixelFormat::Depth32Float as u16,
                            parent_samples,
                            1,
                            1,
                        )
                        .is_some_and(|u| {
                            u.pixel_pitch == stride_bytes && view_size_bytes >= u.total_bo_bytes
                        }))
                        || (pixel_format == PixelFormat::Stencil8 as u16
                            && view_layout == ImageLayout::Tiled6_3 as u16
                            && metal_plan::compute_ubwc4_layout(
                                width,
                                height,
                                PixelFormat::Depth32Float as u16,
                                parent_samples,
                                1,
                                1,
                            )
                            .is_some_and(|u| {
                                byte_offset == u.pixel_offset + u64::from(u.pixel_layer_size)
                            })
                            && metal_plan::compute_tiled63_layout(
                                width,
                                height,
                                PixelFormat::Stencil8 as u16,
                                parent_samples,
                                1,
                            )
                            .is_some_and(|p| {
                                p.pixel_pitch == stride_bytes
                                    && view_size_bytes >= u64::from(p.layer_size)
                            })))));
        if !d32fs8_plane_ok && !full_surface_ok && !tiled63_subview_ok && !ubwc4_subview_ok {
            g.last_error = format!(
                "tiled/ubwc view mismatch parent_layout={} view_layout={} off={} sz={}/{} {}x{} vs {}x{} stride={}/{} bpb={}/{}",
                parent_desc.layout, view_layout, byte_offset, view_size_bytes, parent_desc.gpu_addr.size_bytes,
                width, height, parent_desc.width, parent_desc.height, stride_bytes, parent_desc.stride_bytes,
                view_bpb, parent_bpb
            );
            return NM_V2_ERR_UNSUPPORTED;
        }
    } else if view_layout != ImageLayout::Linear as u16 {
        g.last_error = format!("linear parent cannot create non-linear view layout={}", view_layout);
        return NM_V2_ERR_UNSUPPORTED;
    } else if metal_plan::is_compressed_format(pixel_format) && width > 0 && height > 0 {
        let min_row = metal_plan::format_tight_row_bytes(pixel_format, width);
        let block_rows = u64::from(metal_plan::format_block_rows(pixel_format, height));
        if stride_bytes == 0 || (stride_bytes & 63) != 0 || u64::from(stride_bytes) < min_row {
            g.last_error = format!(
                "compressed linear view invalid block stride={} min_row={} ({}x{} fmt={})",
                stride_bytes, min_row, width, height, pixel_format
            );
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(min_tight) = block_rows
            .saturating_sub(1)
            .checked_mul(u64::from(stride_bytes))
            .and_then(|v| v.checked_add(min_row))
        else {
            return NM_V2_ERR_INVALID_ARG;
        };
        if view_size_bytes < min_tight {
            g.last_error = format!(
                "compressed linear view undersized sz={} min_tight={} ({}x{} stride={} fmt={})",
                view_size_bytes, min_tight, width, height, stride_bytes, pixel_format
            );
            return NM_V2_ERR_INVALID_ARG;
        }
    }
    let Some(end_off) = byte_offset.checked_add(view_size_bytes) else {
        g.last_error = format!("view offset overflow off={} sz={}", byte_offset, view_size_bytes);
        return NM_V2_ERR_INVALID_ARG;
    };
    if end_off > parent_desc.gpu_addr.size_bytes {
        g.last_error = format!(
            "view out of bounds off={} sz={} parent_sz={}",
            byte_offset, view_size_bytes, parent_desc.gpu_addr.size_bytes
        );
        return NM_V2_ERR_INVALID_ARG;
    }
    let Some(view_va) = parent_desc.gpu_addr.va.checked_add(byte_offset) else {
        return NM_V2_ERR_INVALID_ARG;
    };
    let root_tok = g.root_bo_token(parent_tok);
    let Some(root_desc) = g.backend.bo_descriptor(root_tok) else {
        g.last_error = format!("view root BO unavailable (root_id={})", root_tok.id);
        return NM_V2_ERR_PLAN;
    };
    let root_va = root_desc.gpu_addr.va;
    let Some(total_off_u64) = view_va.checked_sub(root_va) else {
        g.last_error = format!("view VA below root VA (view_va={} root_va={})", view_va, root_va);
        return NM_V2_ERR_PLAN;
    };
    let root_cpu_ptr = g
        .backend
        .bo_cpu_ptr(root_tok)
        .map(|(p, sz)| {
            let total_off = total_off_u64 as usize;
            if (total_off as u64) == total_off_u64
                && total_off.saturating_add(view_size_bytes as usize) <= sz
            {
                unsafe { p.add(total_off).cast::<c_void>() }
            } else {
                core::ptr::null_mut()
            }
        })
        .unwrap_or(core::ptr::null_mut());

    let seq = d.next_view_seq.fetch_add(1, Ordering::Relaxed);
    // Preserve `ExternalIoSurface` kind on views descended from an IOSurface root (e.g.
    // `newTextureViewWithPixelFormat:` sRGB/swizzle views) so `metal-plan`'s cache sync
    // never misclassifies them as non-IOSurface `StorageModeShared` host buffers and
    // forces 100+ MiB redundant per-CB CPU `dc cvac` cleans.
    let view_tok = NmResourceToken {
        id: VIEW_TOKEN_TAG | seq,
        generation: parent_desc.token.generation,
        kind: if root_tok.kind == ResourceKind::ExternalIoSurface as u16 {
            ResourceKind::ExternalIoSurface as u16
        } else if view_kind == 0 {
            ResourceKind::Texture2D as u16
        } else {
            view_kind
        },
        flags: 0,
    };
    let view_align = 1u32 << view_va.trailing_zeros().min(12);
    let view_desc = NmResourceDescriptor {
        token: view_tok,
        gpu_addr: NmGpuAddress {
            va: view_va,
            address_space_generation: parent_desc.gpu_addr.address_space_generation,
            size_bytes: view_size_bytes,
            align_bytes: view_align,
            flags: 0,
        },
        visibility: parent_desc.visibility,
        layout: view_layout,
        pixel_format,
        width,
        height,
        stride_bytes,
    };
    // Sub-range mip/slice/buffer views (of UBWC parents: the range of their pixels) retain their exact `(offset, size)`
    // byte range in `ResourceRegistry` / `HazardTracker` so disjoint mip-chain/slice passes
    // (Hi-Z pyramid, Bloom, FSR2 mip downsamples) never trigger false whole-texture WFI barriers.
    let sub_range = if view_size_bytes > 0
        && view_size_bytes < parent_desc.gpu_addr.size_bytes
    {
        Some(metal_plan::HeapSubRange {
            heap_token: root_tok,
            offset: byte_offset,
            size: view_size_bytes,
        })
    } else {
        None
    };
    if g.registry
        .register_resource(view_desc, Some(parent_tok), sub_range)
        .is_err()
    {
        return NM_V2_ERR_PLAN;
    }
    g.view_to_root.insert(view_tok.id, root_tok);
    if let Ok(mut m) = d.view_root_mirror.write() {
        m.insert(view_tok.id, root_tok.id);
    }
    d.view_alias_filter.insert(view_tok.id);
    d.view_alias_filter.insert(root_tok.id);
    if g.backend.is_imported_id(root_tok.id) {
        let needs_maint = (parent_desc.visibility.capability_flags
            & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
            != 0
            || parent_desc.visibility.coherency_mode
                == native_metal_schema::CoherencyMode::HostImportExplicitMaint as u32;
        if needs_maint {
            g.imported_view_ids.insert(view_tok.id);
        }
        d.imported_token_filter.insert(view_tok.id);
    }
    if let Some(&parent_samples) = g.tiled_sample_counts.get(&parent_desc.token.id) {
        g.tiled_sample_counts.insert(view_tok.id, parent_samples);
    }
    unsafe {
        *out_res = NmV2ResourceInfo {
            token_id: view_tok.id,
            token_generation: view_tok.generation,
            token_kind: view_tok.kind,
            token_flags: view_tok.flags,
            gpu_va: view_desc.gpu_addr.va,
            size_bytes: view_desc.gpu_addr.size_bytes,
            cpu_ptr: root_cpu_ptr,
            coherency_mode: view_desc.visibility.coherency_mode,
            stride_bytes: view_desc.stride_bytes,
        };
    }
    NM_V2_OK
}

/// Creates a zero-copy aliased resource view (e.g. buffer-backed texture or multi-plane
/// IOSurface plane view) sharing the parent BO's GPU VA + CPU pointer + `metal-plan` leases (#179.4).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_create_view(
    dev: *mut NmV2Device,
    parent_id: u64,
    parent_gen: u32,
    parent_kind: u16,
    parent_flags: u16,
    view_kind: u16,
    byte_offset: u64,
    view_size_bytes: u64,
    pixel_format: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        resource_create_view_impl(
            dev,
            parent_id,
            parent_gen,
            parent_kind,
            parent_flags,
            view_kind,
            ImageLayout::Linear as u16,
            byte_offset,
            view_size_bytes,
            pixel_format,
            width,
            height,
            stride_bytes,
            out_res,
        )
    })
}

/// Phase 3 Layer 6: Creates a zero-copy texture view with explicit layout preservation
/// (enabling sRGB/swizzle views over UBWC_4 / TILE6_3 surfaces as well as Linear mip/slice views).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_resource_create_view_with_layout(
    dev: *mut NmV2Device,
    parent_id: u64,
    parent_gen: u32,
    parent_kind: u16,
    parent_flags: u16,
    view_kind: u16,
    view_layout: u16,
    byte_offset: u64,
    view_size_bytes: u64,
    pixel_format: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        resource_create_view_impl(
            dev,
            parent_id,
            parent_gen,
            parent_kind,
            parent_flags,
            view_kind,
            view_layout,
            byte_offset,
            view_size_bytes,
            pixel_format,
            width,
            height,
            stride_bytes,
            out_res,
        )
    })
}

/// Phase 3 Layer 6: Sub-allocates a Buffer or Texture inside an `MTLHeap` BO with full
/// `metal-plan` `HeapSubRange` overlap aliasing barrier tracking and parent heap keep-alive.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_resource_alloc_in_heap(
    dev: *mut NmV2Device,
    heap_id: u64,
    heap_gen: u32,
    heap_kind: u16,
    heap_flags: u16,
    res_kind: u16,
    byte_offset: u64,
    size_bytes: u64,
    align_bytes: u32,
    pixel_format: u16,
    layout: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    out_res: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_res.is_null() || heap_id == 0 || size_bytes == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let img_layout = if layout == ImageLayout::Linear as u16 {
            ImageLayout::Linear
        } else if layout == ImageLayout::Tiled6_3 as u16 {
            ImageLayout::Tiled6_3
        } else if layout == ImageLayout::Ubwc4 as u16 {
            // v134: Allow UBWC_4 sub-allocation inside owned MTLHeap (GPU-side DontCare->Clear
            // flag-plane hygiene in batch_builder guarantees aliased heap RTs never read stale flags).
            ImageLayout::Ubwc4
        } else {
            return NM_V2_ERR_UNSUPPORTED;
        };
        let eff_align = if img_layout == ImageLayout::Tiled6_3 || img_layout == ImageLayout::Ubwc4 {
            align_bytes.max(4096)
        } else {
            align_bytes.max(64)
        };
        if !eff_align.is_power_of_two() || (byte_offset % u64::from(eff_align)) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        if metal_plan::is_compressed_format(pixel_format) && width > 0 && height > 0 {
            let min_row = metal_plan::format_tight_row_bytes(pixel_format, width);
            let block_rows = u64::from(metal_plan::format_block_rows(pixel_format, height));
            if stride_bytes == 0 || (stride_bytes & 63) != 0 || u64::from(stride_bytes) < min_row {
                return NM_V2_ERR_INVALID_ARG;
            }
            let Some(min_tight) = block_rows
                .saturating_sub(1)
                .checked_mul(u64::from(stride_bytes))
                .and_then(|v| v.checked_add(min_row))
            else {
                return NM_V2_ERR_INVALID_ARG;
            };
            if size_bytes < min_tight {
                return NM_V2_ERR_INVALID_ARG;
            }
            if img_layout == ImageLayout::Tiled6_3 {
                let Some(t) = metal_plan::compute_tiled63_layout(width, height, pixel_format, 1, 1)
                else {
                    return NM_V2_ERR_UNSUPPORTED;
                };
                let Some(req_tiled_bytes) = u64::from(stride_bytes)
                    .checked_mul(u64::from(t.pixel_height_aligned))
                    .and_then(|v| v.checked_add(4095))
                    .map(|v| v & !4095u64)
                else {
                    return NM_V2_ERR_INVALID_ARG;
                };
                if stride_bytes < t.pixel_pitch
                    || (stride_bytes % t.pitch_align_bytes) != 0
                    || size_bytes < t.total_bo_bytes.max(req_tiled_bytes)
                {
                    return NM_V2_ERR_INVALID_ARG;
                }
            }
        }

        if img_layout == ImageLayout::Ubwc4 {
            let Some(ubwc) = metal_plan::compute_ubwc4_layout(
                width,
                height,
                pixel_format,
                1,
                1,
                1,
            ) else {
                return NM_V2_ERR_PLAN;
            };
            if ubwc.pixel_pitch != stride_bytes || size_bytes < ubwc.total_bo_bytes {
                return NM_V2_ERR_PLAN;
            }
        }
        let Some(end_off) = byte_offset.checked_add(size_bytes) else {
            return NM_V2_ERR_INVALID_ARG;
        };

        let d = unsafe { &*dev };
        let heap_tok = token_from_raw(heap_id, heap_gen, heap_kind, heap_flags);
        let eff_res_kind = if res_kind == 0 {
            ResourceKind::Buffer as u16
        } else {
            res_kind
        };

        // v439 fast path: when `d.inner` is contended by `rt-submit` and `heap_tok` is already
        // cached in `heap_meta_mirror`, materialize the deterministic subresource token/VA/CPU ptr
        // without blocking `ws_main_thread` and enqueue registration onto leaf `pending_heap_ops`.
        let mut g = match d.inner.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => {
                let cached = d
                    .heap_meta_mirror
                    .read()
                    .ok()
                    .and_then(|hm| hm.get(&heap_tok.id).copied());
                if let Some(meta) = cached {
                    if meta.heap_tok == heap_tok {
                        if end_off > meta.size_bytes {
                            return NM_V2_ERR_INVALID_ARG;
                        }
                        if img_layout == ImageLayout::Ubwc4
                            && (meta.capability_flags & native_metal_schema::visibility_flags::EXTERNAL_SHARED) != 0
                        {
                            return NM_V2_ERR_PLAN;
                        }
                        let Some(sub_va) = meta.heap_va.checked_add(byte_offset) else {
                            return NM_V2_ERR_INVALID_ARG;
                        };
                        let seq = d.next_view_seq.fetch_add(1, Ordering::Relaxed);
                        let sub_tok = NmResourceToken {
                            id: VIEW_TOKEN_TAG | seq,
                            generation: meta.heap_tok.generation,
                            kind: eff_res_kind,
                            flags: 0,
                        };
                        let total_off = sub_va.saturating_sub(meta.root_va);
                        let sub_cpu_ptr = if meta.cpu_ptr != 0 {
                            let off_usize = total_off as usize;
                            if off_usize.saturating_add(size_bytes as usize) <= meta.cpu_size {
                                unsafe { (meta.cpu_ptr as *mut u8).add(off_usize).cast::<c_void>() }
                            } else {
                                core::ptr::null_mut()
                            }
                        } else {
                            core::ptr::null_mut()
                        };
                        {
                            let Ok(mut pq) = d.pending_heap_ops.lock() else {
                                return NM_V2_ERR_FAULT;
                            };
                            pq.push(PendingHeapOp::AllocSubresource {
                                heap_tok,
                                sub_tok,
                                byte_offset,
                                size_bytes,
                                eff_align,
                                img_layout,
                                pixel_format,
                                width,
                                height,
                                stride_bytes,
                            });
                            d.has_pending_heap_ops.store(true, Ordering::Release);
                        }
                        if let Ok(mut m) = d.view_root_mirror.write() {
                            m.insert(sub_tok.id, meta.root_tok.id);
                        }
                        d.view_alias_filter.insert(sub_tok.id);
                        d.view_alias_filter.insert(meta.root_tok.id);
                        if meta.is_imported {
                            d.imported_token_filter.insert(sub_tok.id);
                        }
                        unsafe {
                            *out_res = NmV2ResourceInfo {
                                token_id: sub_tok.id,
                                token_generation: sub_tok.generation,
                                token_kind: sub_tok.kind,
                                token_flags: sub_tok.flags,
                                gpu_va: sub_va,
                                size_bytes,
                                cpu_ptr: sub_cpu_ptr,
                                coherency_mode: meta.coherency_mode,
                                stride_bytes,
                            };
                        }
                        return NM_V2_OK;
                    }
                }
                match d.inner.lock() {
                    Ok(guard) => guard,
                    Err(_) => return NM_V2_ERR_FAULT,
                }
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return NM_V2_ERR_FAULT,
        };
        d.drain_pending_heap_ops(&mut g);
        let heap_desc = match g.registry.get_live(heap_tok) {
            Ok(r) => r.descriptor,
            Err(_) => return NM_V2_ERR_PLAN,
        };
        let Some(sub_va) = heap_desc.gpu_addr.va.checked_add(byte_offset) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        if end_off > heap_desc.gpu_addr.size_bytes {
            return NM_V2_ERR_INVALID_ARG;
        }

        let seq = d.next_view_seq.fetch_add(1, Ordering::Relaxed);
        let sub_tok = NmResourceToken {
            id: VIEW_TOKEN_TAG | seq,
            generation: heap_desc.token.generation,
            kind: eff_res_kind,
            flags: 0,
        };
        let root_tok = g.root_bo_token(heap_tok);
        if g.registry
            .create_heap_subresource(
                heap_tok,
                sub_tok,
                byte_offset,
                size_bytes,
                eff_align,
                img_layout,
                pixel_format,
                width,
                height,
                stride_bytes,
            )
            .is_err()
        {
            return NM_V2_ERR_PLAN;
        }

        let root_va = if root_tok == heap_tok {
            heap_desc.gpu_addr.va
        } else {
            g.backend
                .bo_descriptor(root_tok)
                .map(|d| d.gpu_addr.va)
                .unwrap_or(sub_va)
        };
        let total_off = sub_va.saturating_sub(root_va);
        let root_cpu = g.backend.bo_cpu_ptr(root_tok);
        let root_is_imported = g.backend.is_imported_id(root_tok.id);
        // Populate `heap_meta_mirror` so subsequent contended sub-allocs on this heap never wait on `d.inner`.
        if let Ok(mut hm) = d.heap_meta_mirror.write() {
            hm.insert(
                heap_tok.id,
                HeapMetaSnapshot {
                    heap_tok,
                    root_tok,
                    heap_va: heap_desc.gpu_addr.va,
                    root_va,
                    size_bytes: heap_desc.gpu_addr.size_bytes,
                    cpu_ptr: root_cpu.map(|(p, _)| p as usize).unwrap_or(0),
                    cpu_size: root_cpu.map(|(_, sz)| sz).unwrap_or(0),
                    coherency_mode: heap_desc.visibility.coherency_mode,
                    capability_flags: heap_desc.visibility.capability_flags,
                    is_imported: root_is_imported,
                },
            );
        }
        // Always defer MTLHeap UBWC_4 flag-plane init to GPU timeline (`needs_ubwc_flag_init = true`)
        // so async submit executors (WindowServer `_rtSubmitExecutor`) never race CPU flag memsets
        // ahead of queued-but-unprepared CBs using an aliased heap range.
        let sub_cpu_ptr = root_cpu
            .map(|(p, sz)| {
                let off_usize = total_off as usize;
                if off_usize.saturating_add(size_bytes as usize) <= sz {
                    unsafe { p.add(off_usize).cast::<c_void>() }
                } else {
                    core::ptr::null_mut()
                }
            })
            .unwrap_or(core::ptr::null_mut());
        g.view_to_root.insert(sub_tok.id, root_tok);
        if let Ok(mut m) = d.view_root_mirror.write() {
            m.insert(sub_tok.id, root_tok.id);
        }
        d.view_alias_filter.insert(sub_tok.id);
        d.view_alias_filter.insert(root_tok.id);
        if root_is_imported {
            g.imported_view_ids.insert(sub_tok.id);
            d.imported_token_filter.insert(sub_tok.id);
        }

        unsafe {
            *out_res = NmV2ResourceInfo {
                token_id: sub_tok.id,
                token_generation: sub_tok.generation,
                token_kind: sub_tok.kind,
                token_flags: sub_tok.flags,
                gpu_va: sub_va,
                size_bytes,
                cpu_ptr: sub_cpu_ptr,
                coherency_mode: heap_desc.visibility.coherency_mode,
                stride_bytes,
            };
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_make_aliasable(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        match d.inner.try_lock() {
            Ok(mut g) => {
                d.drain_pending_heap_ops(&mut g);
                match g.registry.mark_aliasable(tok) {
                    Ok(_) => NM_V2_OK,
                    Err(_) => NM_V2_ERR_PLAN,
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let Ok(mut pq) = d.pending_heap_ops.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                pq.push(PendingHeapOp::MakeAliasable(tok));
                d.has_pending_heap_ops.store(true, Ordering::Release);
                NM_V2_OK
            }
            Err(std::sync::TryLockError::Poisoned(_)) => NM_V2_ERR_FAULT,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_is_aliasable(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
    out_aliasable: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_aliasable.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        d.drain_pending_heap_ops(&mut g);
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        match g.registry.is_aliasable(tok) {
            Ok(a) => {
                unsafe {
                    *out_aliasable = u32::from(a);
                }
                NM_V2_OK
            }
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_set_sample_count(
    dev: *mut NmV2Device,
    token_id: u64,
    sample_count: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 || !matches!(sample_count, 1 | 2 | 4) {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        match d.inner.try_lock() {
            Ok(mut g) => {
                d.drain_pending_heap_ops(&mut g);
                if sample_count > 1 {
                    g.tiled_sample_counts.insert(token_id, sample_count);
                } else {
                    g.tiled_sample_counts.remove(&token_id);
                }
                NM_V2_OK
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let Ok(mut pq) = d.pending_heap_ops.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                pq.push(PendingHeapOp::SetSampleCount {
                    token_id,
                    sample_count,
                });
                d.has_pending_heap_ops.store(true, Ordering::Release);
                NM_V2_OK
            }
            Err(std::sync::TryLockError::Poisoned(_)) => NM_V2_ERR_FAULT,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_set_ubwc_explicit(
    dev: *mut NmV2Device,
    token_id: u64,
    pixel_va: u64,
    flag_va: u64,
    flag_pitch: u32,
    flag_layer_size: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let meta = if pixel_va != 0 && flag_va != 0 {
            Some(metal_plan::resource::ExplicitUbwcMeta {
                pixel_va,
                flag_va,
                flag_pitch,
                flag_layer_size,
            })
        } else {
            None
        };
        match d.inner.try_lock() {
            Ok(mut g) => {
                d.drain_pending_heap_ops(&mut g);
                match g.registry.set_explicit_ubwc(token_id, meta) {
                    Ok(()) => NM_V2_OK,
                    Err(_) => NM_V2_ERR_PLAN,
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let Ok(mut pq) = d.pending_heap_ops.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                pq.push(PendingHeapOp::SetUbwcExplicit { token_id, meta });
                d.has_pending_heap_ops.store(true, Ordering::Release);
                NM_V2_OK
            }
            Err(std::sync::TryLockError::Poisoned(_)) => NM_V2_ERR_FAULT,
        }
    })
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
fn finish_unlocked_bo_frees(
    d: &NmV2Device,
    preps: Vec<(backend_xnu_adreno::PreparedBoFree, bool)>,
) -> bool {
    if preps.is_empty() {
        return false;
    }
    let mut results = Vec::with_capacity(preps.len());
    for (prep, mark_ex) in preps {
        // SAFETY: d owns this tunnel. Retirement detached each BO under d.inner.
        let outcome = unsafe {
            backend_xnu_adreno::execute_prepared_free_bo_tunnel_raw(prep)
        };
        results.push((outcome, mark_ex));
    }
    let mut any_failed = false;
    if let Ok(mut g) = d.inner.lock() {
        for (outcome, mark_ex) in results {
            let tok = outcome.token();
            g.inflight_unlocked_bo_frees.remove(&ex_root_key(tok));
            if g.backend.finish_free_bo(outcome).is_ok() {
                g.cleanup_freed_root_metadata(tok, mark_ex);
            } else {
                g.queue_failed_bo_free(tok);
                any_failed = true;
            }
        }
    }
    any_failed
}

/// Reclaims deferred fence BO frees outside DeviceInner lock until pending_fence_bo_free_bytes
/// is within pending_fence_bo_free_budget_bytes or no further reclaimable fence makes progress.
/// Re-evaluates after each wait so newly deferred bytes from active-lease retirement are also bounded.
fn reclaim_deferred_bo_free_budget(dev: *mut NmV2Device) {
    let d = unsafe { &*dev };
    let mut last_waited: Option<u64> = None;
    let mut last_bytes: Option<u64> = None;
    // Progress-bounded: keep reclaiming while a reclaimable fence exists and each wait either
    // advances the target fence or reduces deferred bytes. Exit only on budget satisfaction,
    // missing reclaimable fence, wait failure, or zero progress.
    loop {
        let mut unlocked_frees = Vec::new();
        let (target_fence, cur_bytes) = {
            let Ok(mut g) = d.inner.lock() else {
                return;
            };
            // Always drain already-retired buckets (incl. fence 0) via collecting when a tunnel
            // is available, so free_bo never runs under a long-held DeviceInner critical section.
            if d.has_unlocked_free_tunnel() {
                g.poll_status_page_retire_collecting(Some(&mut unlocked_frees));
                g.drain_retired_fence_bo_frees_collecting(false, Some(&mut unlocked_frees));
            } else {
                g.poll_status_page_retire();
                g.drain_retired_fence_bo_frees_collecting(false, None);
            }
            let cur_bytes = g.pending_fence_bo_free_bytes;
            if cur_bytes <= g.pending_fence_bo_free_budget_bytes {
                (None, cur_bytes)
            } else {
                (g.budget_reclaim_target_fence(), cur_bytes)
            }
        };
        if !unlocked_frees.is_empty() {
            let _ = d.run_unlocked_bo_frees(unlocked_frees);
        }
        // Under budget (after draining retired buckets): done.
        if target_fence.is_none() {
            return;
        }
        let Some(wf) = target_fence else {
            return;
        };
        if last_waited == Some(wf) && last_bytes == Some(cur_bytes) {
            return;
        }
        last_waited = Some(wf);
        last_bytes = Some(cur_bytes);
        if nm_v2_wait_fence(dev, wf, 2_000_000_000) != NM_V2_OK {
            return;
        }
    }
}

fn resource_destroy_impl(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
    track_ex_status: bool,
) -> (i32, u32) {
    if dev.is_null() || token_id == 0 {
        return (NM_V2_ERR_INVALID_ARG, NM_V2_DESTROY_FAILED);
    }
    let d = unsafe { &*dev };
    let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
    let mut g = if !track_ex_status {
        match d.inner.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => {
                if (token_id & VIEW_TOKEN_TAG) == 0 {
                    if let Ok(mut hm) = d.heap_meta_mirror.write() {
                        hm.remove(&token_id);
                    }
                }
                let need_drain = {
                    let Ok(mut pending) = d.pending.lock() else {
                        return (NM_V2_ERR_FAULT, NM_V2_DESTROY_FAILED);
                    };
                    pending.destroys.push(tok);
                    d.has_pending_destroys.store(true, Ordering::Release);
                    pending.destroys.len() >= PENDING_DESTROYS_HIGH_WATER
                };
                if need_drain {
                    let mut unlocked_frees = Vec::new();
                    let mut needs_reclaim = false;
                    if let Ok(mut g) = d.inner.lock() {
                        d.drain_pending_destroys(
                            &mut g,
                            false,
                            if d.has_unlocked_free_tunnel() {
                                Some(&mut unlocked_frees)
                            } else {
                                None
                            },
                        );
                        needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                    }
                    let _ = d.run_unlocked_bo_frees(unlocked_frees);
                    if needs_reclaim {
                        reclaim_deferred_bo_free_budget(dev);
                    }
                }
                return (NM_V2_OK, NM_V2_DESTROY_FREED);
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return (NM_V2_ERR_FAULT, NM_V2_DESTROY_FAILED);
            }
        }
    } else {
        match d.inner.lock() {
            Ok(guard) => guard,
            Err(_) => return (NM_V2_ERR_FAULT, NM_V2_DESTROY_FAILED),
        }
    };
    d.drain_pending_heap_ops(&mut g);
    d.drain_pending_cpu_writes(&mut g);
    let key = ex_root_key(tok);
    let is_view = g.is_view_token(token_id);
    if !is_view {
        if let Ok(mut hm) = g.heap_meta_mirror.write() {
            hm.remove(&token_id);
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    let tunnel_handle = d.wait_fence_handle;
    #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
    let tunnel_handle: Option<(u32, u32)> = None;

    let mut bg_unlocked_frees: Vec<(backend_xnu_adreno::PreparedBoFree, bool)> = Vec::new();
    d.drain_pending_destroys(
        &mut g,
        false,
        if tunnel_handle.is_some() { Some(&mut bg_unlocked_frees) } else { None },
    );
    // Proactively retire GPU-completed fences via 0-trap status page for root BO destroys and
    // explicit `nm_v2_resource_destroy_ex` status queries (plain view destroys own zero wired
    // kernel pages and skip the ring sweep to minimize `d.inner` hold time).
    if !is_view || track_ex_status {
        if tunnel_handle.is_some() {
            g.poll_status_page_retire_collecting(Some(&mut bg_unlocked_frees));
        } else {
            g.poll_status_page_retire();
        }
    }

    let mut target_prep: Option<(backend_xnu_adreno::PreparedBoFree, Option<usize>)> = None;
    let mut immediate_ret: Option<(i32, u32)> = None;
    let mut over_budget = false;

    // 0. If an unlocked tunnel free for this root BO is already in flight, preserve PENDING status
    //    without dispatching a duplicate retry or falling through to registry lookup.
    if !is_view && g.inflight_unlocked_bo_frees.contains(&key) {
        if track_ex_status {
            g.pending_ex_roots.insert(key);
            immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_PENDING));
        } else {
            immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
        }
    // 1. If a previous kernel BO_FREE failed for this exact token, retry `free_bo()` directly.
    } else if let Some(pos) = g.pending_bo_free_retries.iter().position(|t| *t == tok) {
        g.note_lrz_bo_freed(tok);
        if tunnel_handle.is_some() {
            if let Ok(prep) = g.backend.prepare_free_bo(tok) {
                g.pending_bo_free_retries.remove(pos);
                g.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                target_prep = Some((prep, Some(pos)));
            } else {
                if track_ex_status {
                    g.pending_ex_roots.insert(key);
                }
                immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
            }
        } else if g.backend.free_bo(tok).is_ok() {
            g.pending_bo_free_retries.remove(pos);
            g.cleanup_freed_root_metadata(tok, false);
            // Publish a one-shot FREED receipt for any concurrent destroy_ex pollers that
            // registered pending_ex_roots while this free was in flight / under lock.
            if g.pending_ex_roots.remove(&key) {
                g.retired_freed_ex_roots.insert(key);
            }
            immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
        } else {
            if track_ex_status {
                g.pending_ex_roots.insert(key);
            }
            immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
        }
    } else if track_ex_status && g.retired_freed_ex_roots.remove(&key) {
        // 2. Previously deferred/failed root BO already freed on retire/retry -> confirm once.
        immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
    } else {
        let bo_size = if is_view { 0 } else { g.capture_root_bo_size(tok) };
        match g.registry.request_destroy(tok) {
            Ok(true) => {
                if is_view {
                    if g.pending_ex_roots.remove(&key) {
                        g.retired_freed_ex_roots.insert(key);
                    }
                    if g.view_to_root.remove(&token_id).is_some() {
                        if let Ok(mut m) = g.view_root_mirror.write() {
                            m.remove(&token_id);
                        }
                    }
                    g.imported_view_ids.remove(&token_id);
                    g.tiled_sample_counts.remove(&token_id);
                    g.cache.remove(tok);
                    immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
                } else {
                    g.invalidate_pending_ubwc_for_root(tok);
                    let mut deferred_for_fence = false;
                    let cur_gen = g.registry.address_space_generation() as u32;
                    let is_live_gen = tok.generation == cur_gen;
                    let retire_fence = g.resolve_root_retire_fence(tok);
                    if is_live_gen && g.has_inflight_unlocked_submit_for_gen(cur_gen) {
                        g.push_pending_submit_bo_free(cur_gen, tok, bo_size);
                        deferred_for_fence = true;
                    } else if retire_fence > g.last_completed_fence {
                        g.push_pending_fence_bo_free(retire_fence, tok, bo_size);
                        deferred_for_fence = true;
                    }
                    if deferred_for_fence {
                        if track_ex_status {
                            g.pending_ex_roots.insert(key);
                            immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_PENDING));
                        } else {
                            immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
                        }
                    }
                    if !deferred_for_fence {
                        g.note_lrz_bo_freed(tok);
                        if tunnel_handle.is_some() {
                            if let Ok(prep) = g.backend.prepare_free_bo(tok) {
                                g.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                                target_prep = Some((prep, None));
                            } else {
                                g.queue_failed_bo_free(tok);
                                if track_ex_status {
                                    g.pending_ex_roots.insert(key);
                                }
                                immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
                            }
                        } else if g.backend.free_bo(tok).is_err() {
                            g.queue_failed_bo_free(tok);
                            if track_ex_status {
                                g.pending_ex_roots.insert(key);
                            }
                            immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
                        } else {
                            if g.pending_ex_roots.remove(&key) {
                                g.retired_freed_ex_roots.insert(key);
                            }
                            g.cleanup_freed_root_metadata(tok, false);
                            immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
                        }
                    }
                }
            }
            Ok(false) => {
                if track_ex_status {
                    g.pending_ex_roots.insert(key);
                }
                immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_PENDING));
            }
            Err(_) => {
                if !is_view && g.is_root_deferred_for_fence_or_submit(tok) {
                    if track_ex_status {
                        g.pending_ex_roots.insert(key);
                        immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_PENDING));
                    } else {
                        immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
                    }
                } else if !is_view && g.backend.bo_descriptor(tok).is_some() {
                    g.note_lrz_bo_freed(tok);
                    if tunnel_handle.is_some() {
                        if let Ok(prep) = g.backend.prepare_free_bo(tok) {
                            g.inflight_unlocked_bo_frees.insert(ex_root_key(tok));
                                target_prep = Some((prep, None));
                        } else {
                            g.queue_failed_bo_free(tok);
                            if track_ex_status {
                                g.pending_ex_roots.insert(key);
                            }
                            immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
                        }
                    } else if g.backend.free_bo(tok).is_ok() {
                        if g.pending_ex_roots.remove(&key) {
                            g.retired_freed_ex_roots.insert(key);
                        }
                        g.cleanup_freed_root_metadata(tok, false);
                        immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
                    } else {
                        g.queue_failed_bo_free(tok);
                        if track_ex_status {
                            g.pending_ex_roots.insert(key);
                        }
                        immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
                    }
                } else {
                    immediate_ret = Some((NM_V2_ERR_PLAN, NM_V2_DESTROY_FAILED));
                }
            }
        }
    }

    // Release `DeviceInner` BEFORE running any blocking kernel `BO_CPU_UNMAP`/`BO_FREE` ioctls!
    if g.pending_fence_bo_free_bytes > g.pending_fence_bo_free_budget_bytes {
        if tunnel_handle.is_some() {
            g.poll_status_page_retire_collecting(Some(&mut bg_unlocked_frees));
            g.drain_retired_fence_bo_frees_collecting(false, Some(&mut bg_unlocked_frees));
        } else {
            g.poll_status_page_retire();
            g.drain_retired_fence_bo_frees_collecting(false, None);
        }
    }
    let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
    let _ = over_budget;

    drop(g);

    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
    if tunnel_handle.is_some() {
        if !bg_unlocked_frees.is_empty() {
            let _ = finish_unlocked_bo_frees(d, bg_unlocked_frees);
        }
        if let Some((prep, retry_pos)) = target_prep {
            // SAFETY: the registry released the last use and d owns the matching tunnel.
            let outcome = unsafe {
                backend_xnu_adreno::execute_prepared_free_bo_tunnel_raw(prep)
            };
            let Ok(mut g2) = d.inner.lock() else {
                return (NM_V2_ERR_FAULT, NM_V2_DESTROY_FAILED);
            };
            g2.inflight_unlocked_bo_frees.remove(&ex_root_key(tok));
            if g2.backend.finish_free_bo(outcome).is_ok() {
                if let Some(_) = retry_pos {
                    if let Some(p) = g2.pending_bo_free_retries.iter().position(|t| *t == tok) {
                        g2.pending_bo_free_retries.remove(p);
                    }
                }
                // Preserve concurrent destroy_ex poller receipts: convert pending_ex_roots into a
                // one-shot FREED receipt even when this caller itself has track_ex_status and will
                // return FREED immediately (do not clear retired_freed_ex_roots).
                if g2.pending_ex_roots.remove(&key) {
                    g2.retired_freed_ex_roots.insert(key);
                }
                g2.clear_pending_ubwc_for_freed_root(tok);
                g2.cleanup_freed_root_metadata(tok, false);
                immediate_ret = Some((NM_V2_OK, NM_V2_DESTROY_FREED));
            } else {
                g2.queue_failed_bo_free(tok);
                if track_ex_status {
                    g2.pending_ex_roots.insert(key);
                }
                immediate_ret = Some((NM_V2_ERR_BACKEND, NM_V2_DESTROY_FAILED));
            }
        }
    }
    #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
    let _ = (bg_unlocked_frees, target_prep);

    if needs_reclaim {
        reclaim_deferred_bo_free_budget(dev);
    }
    immediate_ret.unwrap_or((NM_V2_ERR_PLAN, NM_V2_DESTROY_FAILED))
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_destroy(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
) -> i32 {
    guard_ffi(|| {
        let (rc, _) = resource_destroy_impl(
            dev,
            token_id,
            token_generation,
            token_kind,
            token_flags,
            false,
        );
        rc
    })
}

/// Phase 5 P0: Destroy a root BO resource (or poll/retry a deferred/failed root BO destroy) with
/// explicit physical retirement receipt via non-null `out_status`:
/// - `NM_V2_DESTROY_FREED (0)`: kernel `BO_FREE` confirmed succeeded (pages unwired & unmapped).
/// - `NM_V2_DESTROY_PENDING (1)`: deferred in `metal-plan` due to active GPU lease (BO still mapped).
/// - `NM_V2_DESTROY_FAILED (2)`: kernel `BO_FREE` failed or token invalid (BO still retained for retry).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_destroy_ex(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
    out_status: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if out_status.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_status = NM_V2_DESTROY_FAILED;
        }
        let (rc, status) = resource_destroy_impl(
            dev,
            token_id,
            token_generation,
            token_kind,
            token_flags,
            true,
        );
        unsafe {
            *out_status = status;
        }
        rc
    })
}

/// Query or pair a pinned IOSurface anchor without creating a GPU mapping.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_link_scanout_address(
    dev: *mut NmV2Device, address: u64, comp_id: u64, comp_gen: u32,
    comp_kind: u16, comp_flags: u16, pixel_offset: u32, pixel_pitch: u32,
    flag_pitch: u32, total_bytes: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || address == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        d.drain_pending_destroys(&mut g, true, None);
        let companion = if comp_id != 0 {
            match g.resolve_validated_root_bo_token(
                token_from_raw(comp_id, comp_gen, comp_kind, comp_flags),
                RootBoCheck::Companion {
                    min_bytes: u64::from(total_bytes),
                },
                true,
            ) {
                Ok(ctok) => Some(ctok),
                Err(rc) => {
                    g.last_error =
                        "link_scanout_address: invalid, undersized, offset, or stale companion token"
                            .to_string();
                    return rc;
                }
            }
        } else {
            None
        };
        match g.backend.link_scanout_address(
            address, companion, [pixel_offset, pixel_pitch, flag_pitch, total_bytes],
        ) {
            Ok(()) => NM_V2_OK,
            Err(e) => map_ubwc_metadata_err(&e),
        }
    })
}

/// Authoritative read-only companion query (`"UBWQ"`, 28 B). Verifies that `(address,
/// comp_*, layout)` matches a live `Ready` DPU companion registration without mutating BO state.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_query_ubwc_companion_address(
    dev: *mut NmV2Device,
    address: u64,
    comp_id: u64,
    comp_gen: u32,
    comp_kind: u16,
    comp_flags: u16,
    pixel_offset: u32,
    pixel_pitch: u32,
    flag_pitch: u32,
    total_bytes: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || address == 0 || comp_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        if !g.backend.ubwc_companion_state_supported() {
            return NM_V2_ERR_UNSUPPORTED;
        }
        d.drain_pending_destroys(&mut g, true, None);
        let comp_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(comp_id, comp_gen, comp_kind, comp_flags),
            RootBoCheck::Companion {
                min_bytes: u64::from(total_bytes),
            },
            true,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "query_ubwc_companion_address: invalid, undersized, offset, or stale companion token"
                        .to_string();
                return rc;
            }
        };
        match g.backend.query_ubwc_companion_address(
            address,
            comp_tok,
            [pixel_offset, pixel_pitch, flag_pitch, total_bytes],
        ) {
            Ok(()) => NM_V2_OK,
            Err(backend_xnu_adreno::XnuAdrenoError::UnsupportedMethod(_)) => NM_V2_ERR_UNSUPPORTED,
            Err(backend_xnu_adreno::XnuAdrenoError::IoKitError {
                method: backend_xnu_adreno::abi::method::SET_METADATA,
                status,
            }) if status == K_IORETURN_UNSUPPORTED => NM_V2_ERR_UNSUPPORTED,
            Err(backend_xnu_adreno::XnuAdrenoError::InvalidArgument(_)) => NM_V2_ERR_INVALID_ARG,
            Err(_) => NM_V2_ERR_BACKEND,
        }
    })
}

/// v348: Pair an imported swapchain IOSurface BO (`ios_*`) with a WC UBWC 4.0 companion BO
/// (`comp_*`) so SM8650 DPU scans out the companion UBWC 4.0 buffer directly.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_resource_pair_ubwc_companion(
    dev: *mut NmV2Device,
    ios_id: u64,
    ios_gen: u32,
    ios_kind: u16,
    ios_flags: u16,
    comp_id: u64,
    comp_gen: u32,
    comp_kind: u16,
    comp_flags: u16,
    pixel_offset: u32,
    pixel_pitch: u32,
    flag_pitch: u32,
    total_bytes: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || ios_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        d.drain_pending_destroys(&mut g, true, None);
        let ios_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(ios_id, ios_gen, ios_kind, ios_flags),
            RootBoCheck::WholeRootAnchor,
            true,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "pair_ubwc_companion: invalid, partial, or stale anchor token".to_string();
                return rc;
            }
        };
        if comp_id == 0 {
            return match g.backend.is_dpu_scanout_surface(ios_tok) {
                Ok(()) => NM_V2_OK,
                Err(_) => NM_V2_ERR_BACKEND,
            };
        }
        let comp_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(comp_id, comp_gen, comp_kind, comp_flags),
            RootBoCheck::Companion {
                min_bytes: u64::from(total_bytes),
            },
            true,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "pair_ubwc_companion: invalid, undersized, offset, or stale companion token"
                        .to_string();
                return rc;
            }
        };
        match g.backend.pair_ubwc_companion(
            ios_tok,
            comp_tok,
            pixel_offset,
            pixel_pitch,
            flag_pitch,
            total_bytes,
        ) {
            Ok(()) => NM_V2_OK,
            Err(e) => {
                let rc = map_ubwc_metadata_err(&e);
                g.last_error = format!("pair_ubwc_companion failed: {e:?}");
                rc
            }
        }
    })
}

/// Returns 1 when the connected kernel advertises `NativeAdrenoParamsUbwcCompanionState`
/// (bit 12 in `params.flags`), else 0.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_supports_ubwc_companion_state(dev: *mut NmV2Device) -> i32 {
    if dev.is_null() {
        return 0;
    }
    let d = unsafe { &*dev };
    let Ok(g) = d.inner.lock() else {
        return 0;
    };
    i32::from(g.backend.ubwc_companion_state_supported())
}

/// Pair an imported swapchain IOSurface BO (`ios_*`) with a WC UBWC 4.0 companion BO (`comp_*`)
/// in `Pending` state via `"UBWP"` (36 B). Invisible to DPU until committed with `"UBWR"`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_resource_pair_ubwc_companion_pending(
    dev: *mut NmV2Device,
    ios_id: u64,
    ios_gen: u32,
    ios_kind: u16,
    ios_flags: u16,
    comp_id: u64,
    comp_gen: u32,
    comp_kind: u16,
    comp_flags: u16,
    pixel_offset: u32,
    pixel_pitch: u32,
    flag_pitch: u32,
    total_bytes: u32,
    ubwc_gen: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || ios_id == 0 || comp_id == 0 || ubwc_gen == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        if !g.backend.ubwc_companion_state_supported() {
            return NM_V2_ERR_UNSUPPORTED;
        }
        d.drain_pending_destroys(&mut g, true, None);
        let ios_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(ios_id, ios_gen, ios_kind, ios_flags),
            RootBoCheck::WholeRootAnchor,
            true,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "pair_ubwc_companion_pending: invalid, partial, or stale anchor token"
                        .to_string();
                return rc;
            }
        };
        let comp_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(comp_id, comp_gen, comp_kind, comp_flags),
            RootBoCheck::Companion {
                min_bytes: u64::from(total_bytes),
            },
            true,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "pair_ubwc_companion_pending: invalid, undersized, offset, or stale companion token"
                        .to_string();
                return rc;
            }
        };
        match g.backend.pair_ubwc_companion_pending(
            ios_tok,
            comp_tok,
            pixel_offset,
            pixel_pitch,
            flag_pitch,
            total_bytes,
            ubwc_gen,
        ) {
            Ok(()) => {
                g.pending_ubwc_companions
                    .retain(|&(aid, old_gen), _| !(aid == ios_tok.id && old_gen <= ubwc_gen));
                g.pending_ubwc_companions
                    .insert((ios_tok.id, ubwc_gen), (ios_tok, comp_tok));
                NM_V2_OK
            }
            Err(e) => {
                let rc = match &e {
                    backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. }
                        if *status == K_IORETURN_NO_RESOURCES =>
                    {
                        NM_V2_ERR_NO_RESOURCES
                    }
                    _ => NM_V2_ERR_BACKEND,
                };
                g.last_error = format!("pair_ubwc_companion_pending failed: {e:?}");
                rc
            }
        }
    })
}

/// Commit a matching `(ios_*, ubwc_gen)` companion from `Pending` to `Ready` via `"UBWR"` (12 B).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_commit_ubwc_companion(
    dev: *mut NmV2Device,
    ios_id: u64,
    ios_gen: u32,
    ios_kind: u16,
    ios_flags: u16,
    ubwc_gen: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || ios_id == 0 || ubwc_gen == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        if !g.backend.ubwc_companion_state_supported() {
            return NM_V2_ERR_UNSUPPORTED;
        }
        d.drain_pending_destroys(&mut g, true, None);
        let ios_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(ios_id, ios_gen, ios_kind, ios_flags),
            RootBoCheck::WholeRootAnchor,
            true,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "commit_ubwc_companion: invalid, partial, or stale anchor token".to_string();
                return rc;
            }
        };
        if let Some((tracked_anchor, tracked_comp)) =
            g.pending_ubwc_companions.get(&(ios_tok.id, ubwc_gen)).copied()
        {
            let comp_live = tracked_anchor == ios_tok
                && g.registry.get_live(tracked_comp).is_ok()
                && g.backend.bo_descriptor(tracked_comp).is_some();
            if !comp_live {
                let clear_entry = match g.backend.invalidate_ubwc_companion(ios_tok, ubwc_gen) {
                    Ok(()) => true,
                    Err(backend_xnu_adreno::XnuAdrenoError::InvalidBoHandle) => true,
                    Err(backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. })
                        if status == (0xe000_02f0u32 as i32) =>
                    {
                        true
                    }
                    Err(_) => false,
                };
                if clear_entry {
                    g.pending_ubwc_companions.remove(&(ios_tok.id, ubwc_gen));
                }
                g.last_error =
                    "commit_ubwc_companion: companion root destroyed or stale before commit"
                        .to_string();
                return NM_V2_ERR_INVALID_ARG;
            }
        }
        match g.backend.commit_ubwc_companion(ios_tok, ubwc_gen) {
            Ok(()) => {
                g.pending_ubwc_companions.remove(&(ios_tok.id, ubwc_gen));
                NM_V2_OK
            }
            Err(e) => {
                g.last_error = format!("commit_ubwc_companion failed: {e:?}");
                NM_V2_ERR_BACKEND
            }
        }
    })
}

/// Invalidate a matching `(ios_*, ubwc_gen)` companion via `"UBWI"` (12 B).
/// Allowed whenever `UBWC_COMPANION_STATE` is currently or was previously advertised on `dev`
/// so shutdown cleanup of already-accepted transactions never gets blocked by readiness drop.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_invalidate_ubwc_companion(
    dev: *mut NmV2Device,
    ios_id: u64,
    ios_gen: u32,
    ios_kind: u16,
    ios_flags: u16,
    ubwc_gen: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || ios_id == 0 || ubwc_gen == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        if !g.backend.ubwc_companion_invalidate_allowed() {
            return NM_V2_ERR_UNSUPPORTED;
        }
        d.drain_pending_destroys(&mut g, true, None);
        let ios_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(ios_id, ios_gen, ios_kind, ios_flags),
            RootBoCheck::WholeRootAnchor,
            false,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "invalidate_ubwc_companion: invalid or partial anchor token".to_string();
                return rc;
            }
        };
        match g.backend.invalidate_ubwc_companion(ios_tok, ubwc_gen) {
            Ok(()) => {
                g.pending_ubwc_companions.remove(&(ios_tok.id, ubwc_gen));
                NM_V2_OK
            }
            Err(e) => {
                g.last_error = format!("invalidate_ubwc_companion failed: {e:?}");
                NM_V2_ERR_BACKEND
            }
        }
    })
}

/// Clear any kernel `gUbwcEntries[]` UBWC4 companion mapping for an imported anchor BO (`ios_*`)
/// by sending the 4-byte ASCII `"UBW0"` `SET_METADATA` payload on the anchor BO handle.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_unpair_ubwc_anchor(
    dev: *mut NmV2Device,
    ios_id: u64,
    ios_gen: u32,
    ios_kind: u16,
    ios_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || ios_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        d.drain_pending_destroys(&mut g, true, None);
        let ios_tok = match g.resolve_validated_root_bo_token(
            token_from_raw(ios_id, ios_gen, ios_kind, ios_flags),
            RootBoCheck::WholeRootAnchor,
            false,
        ) {
            Ok(t) => t,
            Err(rc) => {
                g.last_error =
                    "unpair_ubwc_anchor: invalid or partial anchor token".to_string();
                return rc;
            }
        };
        match g.backend.unpair_ubwc_anchor(ios_tok) {
            Ok(()) => {
                g.pending_ubwc_companions
                    .retain(|_, &mut (anchor_tok, _)| anchor_tok != ios_tok);
                NM_V2_OK
            }
            Err(e) => map_ubwc_metadata_err(&e),
        }
    })
}

/// Clear any kernel `gUbwcEntries[]` UBWC4 companion mapping for an anchor IOSurface address
/// when no Metal root BO exists yet (1-page unmapped `BO_IMPORT` -> `SET_METADATA("UBW0")` -> `BO_FREE`).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_unpair_ubwc_anchor_address(
    dev: *mut NmV2Device,
    address: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || address == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match g.backend.unpair_ubwc_anchor_address(address) {
            Ok(()) => NM_V2_OK,
            Err(e) => map_ubwc_metadata_err(&e),
        }
    })
}

/// 0-trap reuse gate for `nm04a` bounded `64K..2M` owned BO pool:
/// Polls the coherent status page to retire completed batches, then sets `*out_reusable = 1`
/// strictly iff `token` is a live non-view owned BO on the current `address_space_generation`
/// with `active_leases == 0` and no pending destroy/BO_FREE retry.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_try_retire_for_reuse(
    dev: *mut NmV2Device,
    token_id: u64,
    token_gen: u32,
    token_kind: u16,
    token_flags: u16,
    out_reusable: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_reusable.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_reusable = 0;
        }
        let d = unsafe { &*dev };
        let mut unlocked_frees = Vec::new();
        let reusable = {
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            d.drain_pending_destroys(
                &mut g,
                false,
                if d.has_unlocked_free_tunnel() {
                    Some(&mut unlocked_frees)
                } else {
                    None
                },
            );
            g.poll_status_page_retire();
            if g.is_view_token(token_id) {
                false
            } else {
                let tok = token_from_raw(token_id, token_gen, token_kind, token_flags);
                if g.pending_bo_free_retries.iter().any(|t| *t == tok) {
                    false
                } else {
                    let cur_gen = g.backend.address_space_generation();
                    match g.registry.get_live(tok) {
                        Ok(entry) => {
                            entry.descriptor.gpu_addr.address_space_generation == cur_gen
                                && entry.active_leases == 0
                                && entry.state == metal_plan::ResourceLifecycleState::Live
                        }
                        Err(_) => false,
                    }
                }
            }
        };
        let _ = d.run_unlocked_bo_frees(unlocked_frees);
        unsafe {
            *out_reusable = u32::from(reusable);
        }
        NM_V2_OK
    })
}

/// Re-describe an idle (`active_leases == 0`, `Live`) owned texture BO for size-bucketed pool
/// reuse without kernel `BO_ALLOC`/`BO_FREE` or SMMU TLB shootdowns. Updates registry metadata,
/// sample count, and queues cross-pass LRZ invalidation for the BO's GPU VA range.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_resource_redescribe_for_reuse(
    dev: *mut NmV2Device,
    token_id: u64,
    token_gen: u32,
    token_kind: u16,
    token_flags: u16,
    min_size_bytes: u64,
    layout: u16,
    pixel_format: u16,
    width: u32,
    height: u32,
    stride_bytes: u32,
    sample_count: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 || width == 0 || height == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let img_layout = if layout == ImageLayout::Linear as u16 {
            ImageLayout::Linear
        } else if layout == ImageLayout::Tiled6_3 as u16 {
            ImageLayout::Tiled6_3
        } else if layout == ImageLayout::Ubwc4 as u16 {
            ImageLayout::Ubwc4
        } else {
            return NM_V2_ERR_INVALID_ARG;
        };
        if sample_count != 1 && sample_count != 2 && sample_count != 4 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        if g.is_view_token(token_id) {
            return NM_V2_ERR_INVALID_ARG;
        }
        let tok = token_from_raw(token_id, token_gen, token_kind, token_flags);
        if g.pending_bo_free_retries.iter().any(|t| *t == tok) {
            return NM_V2_ERR_PLAN;
        }
        match g.registry.redescribe_live_for_reuse(
            tok,
            min_size_bytes,
            img_layout,
            pixel_format,
            width,
            height,
            stride_bytes,
        ) {
            Ok((va, size_bytes)) => {
                if sample_count > 1 {
                    g.tiled_sample_counts.insert(token_id, sample_count);
                } else {
                    g.tiled_sample_counts.remove(&token_id);
                }
                if va != 0 && size_bytes != 0 {
                    g.pending_lrz_invalidations.push((va, size_bytes));
                }
                NM_V2_OK
            }
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resources_try_retire_for_reuse_batch(
    dev: *mut NmV2Device,
    token_ids: *const u64,
    token_gens: *const u32,
    token_kinds: *const u16,
    token_flags: *const u16,
    count: u32,
    out_reusable: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if count == 0 {
            return NM_V2_OK;
        }
        if token_ids.is_null()
            || token_gens.is_null()
            || token_kinds.is_null()
            || token_flags.is_null()
            || out_reusable.is_null()
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let mut unlocked_frees = Vec::new();
        {
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            d.drain_pending_destroys(
                &mut g,
                false,
                if d.has_unlocked_free_tunnel() {
                    Some(&mut unlocked_frees)
                } else {
                    None
                },
            );
            g.poll_status_page_retire();
            let cur_gen = g.backend.address_space_generation();
            let n = count as usize;
            // Per-entry status: 0 = still busy (active leases), 1 = reusable, 2 = stale/dead (destroy now).
            for i in 0..n {
                let token_id = unsafe { *token_ids.add(i) };
                let token_gen = unsafe { *token_gens.add(i) };
                let token_kind = unsafe { *token_kinds.add(i) };
                let token_flag = unsafe { *token_flags.add(i) };
                let status: u32 = if token_id == 0 || g.is_view_token(token_id) {
                    2
                } else {
                    let tok = token_from_raw(token_id, token_gen, token_kind, token_flag);
                    if g.pending_bo_free_retries.iter().any(|t| *t == tok) {
                        2
                    } else {
                        match g.registry.get_live(tok) {
                            Ok(entry) => {
                                if entry.descriptor.gpu_addr.address_space_generation != cur_gen
                                    || entry.state != metal_plan::ResourceLifecycleState::Live
                                {
                                    2
                                } else if entry.active_leases == 0 {
                                    1
                                } else {
                                    0
                                }
                            }
                            Err(_) => 2,
                        }
                    }
                };
                unsafe {
                    *out_reusable.add(i) = status;
                }
            }
        }
        let _ = d.run_unlocked_bo_frees(unlocked_frees);
        NM_V2_OK
    })
}

/// Pre-compile immutable A740 PSO state (`CP_SET_DRAW_STATE` group 0) at PSO creation time
/// using the exact same Rust `build_render_pipeline_args` schema conversion as inline draws.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_compile_pso_draw_state(
    dev: *mut NmV2Device,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
    ext2: *const NmV2RenderPipelineExt2,
    out_dwords: *mut u32,
    max_dwords: u32,
    out_written_dwords: *mut u32,
) -> i32 {
    nm_v2_compile_icb_pipeline(
        dev, desc, mrt_ext, linkage_ext, ext2, core::ptr::null_mut(), out_dwords, max_dwords, out_written_dwords,
    )
}

/// The same for a pipeline bound from an indirect command: `icb_extra` (`NmIcbPipelineExtra`) adds what an
/// encoder would otherwise emit around it.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_compile_icb_pipeline(
    dev: *mut NmV2Device,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
    ext2: *const NmV2RenderPipelineExt2,
    icb_extra: *mut core::ffi::c_void,
    out_dwords: *mut u32,
    max_dwords: u32,
    out_written_dwords: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null()
            || desc.is_null()
            || out_dwords.is_null()
            || max_dwords == 0
            || out_written_dwords.is_null()
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_written_dwords = 0;
        }
        let (pso, ext, link, ext2_opt, _ext2_bos) = match build_render_pipeline_args(
            desc, mrt_ext, linkage_ext, ext2, 0, 0, 0, 0, 0, 0, 0, 0,
        ) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let d = unsafe { &*dev };
        let Ok(g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let cur_gen = g.backend.address_space_generation();
        let vs_desc = match g.registry.get_live(pso.vs_shader) {
            Ok(r) if r.descriptor.gpu_addr.address_space_generation == cur_gen => r.descriptor,
            _ => return NM_V2_ERR_PLAN,
        };
        let fs_desc = match g.registry.get_live(pso.fs_shader) {
            Ok(r) if r.descriptor.gpu_addr.address_space_generation == cur_gen => r.descriptor,
            _ => return NM_V2_ERR_PLAN,
        };
        let vs_va = vs_desc.gpu_addr.va;
        let fs_va = fs_desc.gpu_addr.va;
        let pso_pl = pso.to_payload(vs_va, fs_va);
        let mrt_pl = ext.map(|e| e.to_payload());
        drop(g);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        {
            let st = unsafe {
                if icb_extra.is_null() {
                    nm_pm4_a740_compile_pso_draw_state(
                        &pso_pl,
                        mrt_pl.as_ref().map_or(core::ptr::null(), |m| m as *const _),
                        link.as_ref().map_or(core::ptr::null(), |l| l as *const _),
                        ext2_opt.as_ref().map_or(core::ptr::null(), |e| e as *const _),
                        out_dwords,
                        max_dwords,
                        out_written_dwords,
                    )
                } else {
                    nm_pm4_a740_compile_icb_pipeline(
                        &pso_pl,
                        mrt_pl.as_ref().map_or(core::ptr::null(), |m| m as *const _),
                        link.as_ref().map_or(core::ptr::null(), |l| l as *const _),
                        ext2_opt.as_ref().map_or(core::ptr::null(), |e| e as *const _),
                        icb_extra,
                        out_dwords,
                        max_dwords,
                        out_written_dwords,
                    )
                }
            };
            if st == 0 {
                NM_V2_OK
            } else {
                NM_V2_ERR_EMIT
            }
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock"))))]
        {
            let _ = (&pso_pl, &mrt_pl, &link, &ext2_opt, icb_extra);
            // Non-macOS / `cargo test` deterministic mock (real C++ compiler is verified by
            // `pm4_a740_test` + macOS ObjC++ host test linking `libpm4_a740.a`).
            if max_dwords < 4 {
                return NM_V2_ERR_INVALID_ARG;
            }
            unsafe {
                *out_dwords.add(0) = 0x7010_0001;
                *out_dwords.add(1) = vs_va as u32;
                *out_dwords.add(2) = fs_va as u32;
                *out_dwords.add(3) = 0x0000_A740;
                *out_written_dwords = 4;
            }
            NM_V2_OK
        }
    })
}

/// Pre-compile immutable VS-only A740/A750 PSO state for HW-VSC BINNING_PASS (`CP_SET_DRAW_STATE` group 0).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_compile_pso_draw_state_binning(
    dev: *mut NmV2Device,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
    ext2: *const NmV2RenderPipelineExt2,
    out_dwords: *mut u32,
    max_dwords: u32,
    out_written_dwords: *mut u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null()
            || desc.is_null()
            || out_dwords.is_null()
            || max_dwords == 0
            || out_written_dwords.is_null()
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_written_dwords = 0;
        }
        let (pso, ext, link, ext2_opt, _ext2_bos) = match build_render_pipeline_args(
            desc, mrt_ext, linkage_ext, ext2, 0, 0, 0, 0, 0, 0, 0, 0,
        ) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let d = unsafe { &*dev };
        let Ok(g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let cur_gen = g.backend.address_space_generation();
        let vs_desc = match g.registry.get_live(pso.vs_shader) {
            Ok(r) if r.descriptor.gpu_addr.address_space_generation == cur_gen => r.descriptor,
            _ => return NM_V2_ERR_PLAN,
        };
        let fs_desc = match g.registry.get_live(pso.fs_shader) {
            Ok(r) if r.descriptor.gpu_addr.address_space_generation == cur_gen => r.descriptor,
            _ => return NM_V2_ERR_PLAN,
        };
        let vs_va = vs_desc.gpu_addr.va;
        let fs_va = fs_desc.gpu_addr.va;
        let pso_pl = pso.to_payload(vs_va, fs_va);
        let mrt_pl = ext.map(|e| e.to_payload());
        drop(g);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        {
            let st = unsafe {
                nm_pm4_a740_compile_pso_draw_state_binning(
                    &pso_pl,
                    mrt_pl.as_ref().map_or(core::ptr::null(), |m| m as *const _),
                    link.as_ref().map_or(core::ptr::null(), |l| l as *const _),
                    ext2_opt.as_ref().map_or(core::ptr::null(), |e| e as *const _),
                    out_dwords,
                    max_dwords,
                    out_written_dwords,
                )
            };
            if st == 0 {
                NM_V2_OK
            } else {
                NM_V2_ERR_EMIT
            }
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock"))))]
        {
            let _ = (&pso_pl, &mrt_pl, &link, &ext2_opt);
            if max_dwords < 4 {
                return NM_V2_ERR_INVALID_ARG;
            }
            unsafe {
                *out_dwords.add(0) = 0x7010_0001;
                *out_dwords.add(1) = vs_va as u32;
                *out_dwords.add(2) = 0;
                *out_dwords.add(3) = 0x0000_A740;
                *out_written_dwords = 4;
            }
            NM_V2_OK
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_reset_ubwc_flags(
    dev: *mut NmV2Device,
    token_id: u64,
    token_gen: u32,
    token_kind: u16,
    token_flags: u16,
    width: u32,
    height: u32,
    pixel_format: u16,
    sample_count: u32,
    stride_bytes: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 || width == 0 || height == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let tok = token_from_raw(token_id, token_gen, token_kind, token_flags);
        let root_tok = g.root_bo_token(tok);
        let has_cpu_view = g
            .backend
            .bo_cpu_ptr(root_tok)
            .is_some_and(|(p, _)| !p.is_null());
        if !has_cpu_view {
            // v437: Pooled NO_CPU_MAP Private UBWC 4.0 BO — defer flag reset & clear to GPU timeline.
            g.registry.set_needs_ubwc_flag_init(tok.id, true);
            return NM_V2_OK;
        }
        if let Err(e) = g.backend.reset_ubwc_flag_plane(
            root_tok,
            width,
            height,
            pixel_format,
            sample_count,
            stride_bytes,
        ) {
            g.last_error = format!("reset_ubwc_flag_plane(tok={}) failed: {:?}", root_tok.id, e);
            return NM_V2_ERR_BACKEND;
        }
        g.cache.mark_cpu_written(tok);
        if root_tok != tok {
            g.cache.mark_cpu_written(root_tok);
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_mark_cpu_written(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        d.enqueue_cpu_writes([tok], None)
    })
}

/// # Safety
/// `dev` must be a valid live `NmV2Device` pointer and `infos` must be valid for `count` reads
/// when `count > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_resources_mark_cpu_written_batch(
    dev: *mut NmV2Device,
    infos: *const NmV2ResourceInfo,
    count: usize,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if count == 0 {
            return NM_V2_OK;
        }
        if infos.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let slice = unsafe { std::slice::from_raw_parts(infos, count) };
        let tokens = slice.iter().filter(|info| info.token_id != 0).map(|info| {
            token_from_raw(info.token_id, info.token_generation, info.token_kind, info.token_flags)
        });
        d.enqueue_cpu_writes(tokens, None)
    })
}

/// # Safety
/// `dev` must be a valid live `NmV2Device` pointer created by `nm_v2_device_create` (or null,
/// in which case `NM_V2_ERR_INVALID_ARG` is returned).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_resource_mark_cpu_written_range(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
    byte_offset: u64,
    byte_len: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        if byte_len == 0 {
            return NM_V2_OK;
        }
        let d = unsafe { &*dev };
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        // An overflowing end conservatively dirties the whole BO, as does an OOB range at drain.
        let range = byte_offset
            .checked_add(byte_len)
            .map(|end| (byte_offset, end));
        d.enqueue_cpu_writes([tok], range)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_prepare_cpu_read(
    dev: *mut NmV2Device,
    token_id: u64,
    token_generation: u32,
    token_kind: u16,
    token_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        d.drain_pending_cpu_writes(&mut g);
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        let desc = match g.registry.get_live(tok) {
            Ok(r) => r.descriptor,
            Err(_) => return NM_V2_ERR_PLAN,
        };
        let root_tok = g.root_bo_token(tok);
        let tok_inv = g.cache.prepare_for_cpu_read(&desc) == CacheAction::MakeCpuVisible(tok);
        let root_inv = if root_tok != tok {
            let root_desc = g.registry.get_live(root_tok).ok().map(|m| m.descriptor);
            root_desc.is_some_and(|rd| {
                g.cache.prepare_for_cpu_read(&rd) == CacheAction::MakeCpuVisible(root_tok)
            })
        } else {
            false
        };
        if tok_inv || root_inv {
            if g.backend.make_cpu_visible(root_tok).is_err() {
                return NM_V2_ERR_BACKEND;
            }
            g.telemetry.cache_invalidate_calls =
                g.telemetry.cache_invalidate_calls.saturating_add(1);
            g.telemetry.cache_invalidate_bytes = g
                .telemetry
                .cache_invalidate_bytes
                .saturating_add(desc.gpu_addr.size_bytes);
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_create(
    dev: *mut NmV2Device,
    out_batch: *mut *mut NmV2CommandBatch,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_batch = core::ptr::null_mut();
        }
        let d = unsafe { &*dev };
        let bid = d.next_batch_id.fetch_add(1, Ordering::Relaxed);
        let plan = d.checkout_plan(bid);
        let batch = Box::new(NmV2CommandBatch {
            owner_device_id: d.device_id,
            plan: FastMutex::new(plan),
        });
        unsafe {
            *out_batch = Box::into_raw(batch);
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_destroy(batch: *mut NmV2CommandBatch) {
    let _ = guard_ffi(|| {
        if !batch.is_null() {
            unsafe {
                drop(Box::from_raw(batch));
            }
        }
        NM_V2_OK
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_op_count(batch: *const NmV2CommandBatch) -> u32 {
    if batch.is_null() {
        return 0;
    }
    let b = unsafe { &*batch };
    match b.plan.lock() {
        Ok(p) => p.op_count().min(u32::MAX as usize) as u32,
        Err(_) => 0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_merge_from(
    dst: *mut NmV2CommandBatch,
    src: *mut NmV2CommandBatch,
) -> i32 {
    guard_ffi(|| {
        if dst.is_null() || src.is_null() || core::ptr::eq(dst, src) {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d_batch = unsafe { &*dst };
        let s_batch = unsafe { &*src };
        if d_batch.owner_device_id != s_batch.owner_device_id {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Ok(mut dp) = d_batch.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let Ok(mut sp) = s_batch.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match dp.append_from(&mut sp) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_blit_fill_buffer(
    batch: *mut NmV2CommandBatch,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_offset: u64,
    size_bytes: u64,
    fill_dword: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || dst_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.blit_fill_buffer(
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            dst_offset,
            size_bytes,
            fill_dword,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_blit_copy_buffer(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    src_offset: u64,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_offset: u64,
    size_bytes: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.blit_copy_buffer(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            src_offset,
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            dst_offset,
            size_bytes,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_blit_copy_buffer_before_active_pass(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    src_offset: u64,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_offset: u64,
    size_bytes: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.blit_copy_buffer_before_active_pass(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            src_offset,
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            dst_offset,
            size_bytes,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_blit_copy_texture(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    width: u32,
    height: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.blit_copy_texture(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            width,
            height,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_blit_copy_texture_rotated(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    width: u32,
    height: u32,
    rot_mode: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 || rot_mode > 3 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.blit_copy_texture_rotated(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            width,
            height,
            rot_mode as u8,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_bind_compute_pipeline(
    batch: *mut NmV2CommandBatch,
    shader_id: u64,
    shader_gen: u32,
    shader_kind: u16,
    shader_flags: u16,
    shader_offset: u64,
    constlen_vec4s: u32,
    full_regs: u32,
    half_regs: u32,
    branchstack: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || shader_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.bind_compute_pipeline(
            token_from_raw(shader_id, shader_gen, shader_kind, shader_flags),
            shader_offset,
            constlen_vec4s,
            full_regs,
            half_regs,
            branchstack,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_dispatch_compute(
    batch: *mut NmV2CommandBatch,
    gx: u32,
    gy: u32,
    gz: u32,
    lx: u32,
    ly: u32,
    lz: u32,
    bound_token_ids: *const u64,
    bound_token_gens: *const u32,
    bound_token_kinds: *const u16,
    bound_offsets: *const u64,
    bound_slots: *const u32,
    bound_count: u32,
    push_consts: *const u8,
    push_const_bytes: u32,
) -> i32 {
    nm_v2_batch_dispatch_compute_ex(
        batch,
        gx,
        gy,
        gz,
        lx,
        ly,
        lz,
        bound_token_ids,
        bound_token_gens,
        bound_token_kinds,
        bound_offsets,
        bound_slots,
        std::ptr::null(),
        bound_count,
        push_consts,
        push_const_bytes,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_dispatch_compute_ex(
    batch: *mut NmV2CommandBatch,
    gx: u32,
    gy: u32,
    gz: u32,
    lx: u32,
    ly: u32,
    lz: u32,
    bound_token_ids: *const u64,
    bound_token_gens: *const u32,
    bound_token_kinds: *const u16,
    bound_offsets: *const u64,
    bound_slots: *const u32,
    bound_is_write: *const u8,
    bound_count: u32,
    push_consts: *const u8,
    push_const_bytes: u32,
) -> i32 {
    nm_v2_batch_dispatch_compute_unaligned_ex(
        batch,
        gx,
        gy,
        gz,
        lx,
        ly,
        lz,
        0,
        0,
        0,
        bound_token_ids,
        bound_token_gens,
        bound_token_kinds,
        bound_offsets,
        bound_slots,
        bound_is_write,
        bound_count,
        push_consts,
        push_const_bytes,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_dispatch_compute_unaligned_ex(
    batch: *mut NmV2CommandBatch,
    gx: u32,
    gy: u32,
    gz: u32,
    lx: u32,
    ly: u32,
    lz: u32,
    last_lx: u32,
    last_ly: u32,
    last_lz: u32,
    bound_token_ids: *const u64,
    bound_token_gens: *const u32,
    bound_token_kinds: *const u16,
    bound_offsets: *const u64,
    bound_slots: *const u32,
    bound_is_write: *const u8,
    bound_count: u32,
    push_consts: *const u8,
    push_const_bytes: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (last_lx != 0 && last_lx > lx)
            || (last_ly != 0 && last_ly > ly)
            || (last_lz != 0 && last_lz > lz)
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        // C2-P1: Reject non-zero counts paired with NULL pointers instead of silently dropping args.
        if bound_count > 0
            && (bound_token_ids.is_null()
                || bound_token_gens.is_null()
                || bound_token_kinds.is_null())
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        if push_const_bytes > 0 && push_consts.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let pc_slice: &[u8] = if push_const_bytes > 0 {
            unsafe { core::slice::from_raw_parts(push_consts, push_const_bytes as usize) }
        } else {
            &[]
        };
        let _ = bound_offsets;
        if bound_count <= 32 {
            let mut stack_ordered = [(0u32, token_from_raw(0, 0, 0, 0), 0u32); 32];
            let mut n_ord = 0usize;
            let mut sorted = true;
            let mut prev_slot = 0u32;
            for i in 0..bound_count as usize {
                let id = unsafe { *bound_token_ids.add(i) };
                if id == 0 {
                    continue;
                }
                let generation = unsafe { *bound_token_gens.add(i) };
                let kind = unsafe { *bound_token_kinds.add(i) };
                let slot = if !bound_slots.is_null() {
                    unsafe { *bound_slots.add(i) }
                } else {
                    i as u32
                };
                let access = if bound_is_write.is_null() || unsafe { *bound_is_write.add(i) } != 0 {
                    ACCESS_READ | ACCESS_WRITE
                } else {
                    ACCESS_READ
                };
                if n_ord > 0 && slot < prev_slot {
                    sorted = false;
                }
                prev_slot = slot;
                stack_ordered[n_ord] = (slot, token_from_raw(id, generation, kind, 0), access);
                n_ord += 1;
            }
            if !sorted {
                stack_ordered[..n_ord].sort_by_key(|&(slot, _, _)| slot);
            }
            let mut stack_bound = [(token_from_raw(0, 0, 0, 0), 0u32); 32];
            for i in 0..n_ord {
                stack_bound[i] = (stack_ordered[i].1, stack_ordered[i].2);
            }
            p.dispatch_compute_unaligned_slice(
                [gx, gy, gz],
                [lx, ly, lz],
                [last_lx, last_ly, last_lz],
                None,
                &stack_bound[..n_ord],
                pc_slice,
            );
        } else {
            let mut ordered: Vec<(u32, NmResourceToken, u32)> =
                Vec::with_capacity(bound_count as usize);
            for i in 0..bound_count as usize {
                let id = unsafe { *bound_token_ids.add(i) };
                if id == 0 {
                    continue;
                }
                let generation = unsafe { *bound_token_gens.add(i) };
                let kind = unsafe { *bound_token_kinds.add(i) };
                let slot = if !bound_slots.is_null() {
                    unsafe { *bound_slots.add(i) }
                } else {
                    i as u32
                };
                let access = if bound_is_write.is_null() || unsafe { *bound_is_write.add(i) } != 0 {
                    ACCESS_READ | ACCESS_WRITE
                } else {
                    ACCESS_READ
                };
                ordered.push((slot, token_from_raw(id, generation, kind, 0), access));
            }
            ordered.sort_by_key(|&(slot, _, _)| slot);
            let bound: Vec<(NmResourceToken, u32)> =
                ordered.iter().map(|&(_, tok, access)| (tok, access)).collect();
            p.dispatch_compute_unaligned_slice(
                [gx, gy, gz],
                [lx, ly, lz],
                [last_lx, last_ly, last_lz],
                None,
                &bound,
                pc_slice,
            );
        }
        NM_V2_OK
    })
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2RenderAttachmentDesc {
    pub token_id: u64,
    pub token_generation: u32,
    pub token_kind: u16,
    pub token_flags: u16,
    pub load_action: u32,
    pub store_action: u32,
    pub clear_value: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2RenderPassDesc {
    pub colors: [NmV2RenderAttachmentDesc; 8],
    pub depth_stencil: NmV2RenderAttachmentDesc,
    pub color_count: u32,
    pub has_depth_stencil: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub sample_count: u32,
    pub render_mode: u32,
    pub stencil_clear_value: u32,
    pub stencil_flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2RenderPipelineDesc {
    pub vs_token_id: u64,
    pub vs_token_generation: u32,
    pub vs_token_kind: u16,
    pub vs_token_flags: u16,
    pub vs_offset: u64,
    pub vs_constlen_vec4s: u32,
    pub vs_instrlen: u32,
    pub vs_full_regs: u32,
    pub vs_half_regs: u32,
    pub vs_branchstack: u32,
    pub vs_flags: u32,
    pub fs_token_id: u64,
    pub fs_token_generation: u32,
    pub fs_token_kind: u16,
    pub fs_token_flags: u16,
    pub fs_offset: u64,
    pub fs_constlen_vec4s: u32,
    pub fs_instrlen: u32,
    pub fs_full_regs: u32,
    pub fs_half_regs: u32,
    pub fs_branchstack: u32,
    pub fs_flags: u32,
    pub vpc_stride: u32,
    pub pos_loc: u32,
    pub psize_loc: u32,
    pub num_nonpos_var: u32,
    pub vs_out_count: u32,
    pub vfd_vertex_regid: u32,
    pub vfd_instance_regid: u32,
    pub ps_ij_persp_pixel_regid: u32,
    pub vs_out_reg: [u32; 4],
    pub vs_vpc_dst: [u32; 4],
    pub cull_mode: u32,
    pub front_facing_cw: u32,
    pub sample_count: u32,
    pub color_write_mask: u32,
    pub blend_enable: u32,
    pub src_rgb_factor: u32,
    pub dst_rgb_factor: u32,
    pub rgb_blend_op: u32,
    pub src_alpha_factor: u32,
    pub dst_alpha_factor: u32,
    pub alpha_blend_op: u32,
    pub mrt0_format: u32,
    pub ps_output_regid: u32,
    pub ps_sysval_regs: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2VertexBindingDesc {
    pub token_id: u64,
    pub token_generation: u32,
    pub token_kind: u16,
    pub token_flags: u16,
    pub offset: u64,
    pub stride: u32,
    pub per_instance: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2VertexAttrDesc {
    pub buffer_index: u32,
    pub offset: u32,
    pub vertex_format: u32,
    pub dst_regid: u32,
}

fn map_load_action(v: u32) -> LoadAction {
    match v {
        1 => LoadAction::Load,
        2 => LoadAction::Clear,
        _ => LoadAction::DontCare,
    }
}

fn map_store_action_strict(v: u32) -> Option<StoreAction> {
    match v {
        0 => Some(StoreAction::DontCare),
        1 => Some(StoreAction::Store),
        2 => Some(StoreAction::MultisampleResolve),
        3 => Some(StoreAction::StoreAndMultisampleResolve),
        _ => None,
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2ViewportScissorEntry {
    pub origin_x: f32,
    pub origin_y: f32,
    pub width: f32,
    pub height: f32,
    pub znear: f32,
    pub zfar: f32,
    pub scissor_x: u32,
    pub scissor_y: u32,
    pub scissor_w: u32,
    pub scissor_h: u32,
    pub viewport_index: u32,
    pub flags: u32,
}

fn map_cull_mode(v: u32) -> CullMode {
    match v {
        1 => CullMode::Front,
        2 => CullMode::Back,
        _ => CullMode::None,
    }
}

fn map_compare_func(v: u32) -> CompareFunc {
    match v {
        0 => CompareFunc::Never,
        1 => CompareFunc::Less,
        2 => CompareFunc::Equal,
        3 => CompareFunc::LessEqual,
        4 => CompareFunc::Greater,
        5 => CompareFunc::NotEqual,
        6 => CompareFunc::GreaterEqual,
        _ => CompareFunc::Always,
    }
}

fn map_blend_factor(v: u32) -> BlendFactor {
    match v {
        0 => BlendFactor::Zero,
        1 => BlendFactor::One,
        2 => BlendFactor::SrcColor,
        3 => BlendFactor::OneMinusSrcColor,
        4 => BlendFactor::SrcAlpha,
        5 => BlendFactor::OneMinusSrcAlpha,
        6 => BlendFactor::DstColor,
        7 => BlendFactor::OneMinusDstColor,
        8 => BlendFactor::DstAlpha,
        9 => BlendFactor::OneMinusDstAlpha,
        10 => BlendFactor::SrcAlphaSaturated,
        11 => BlendFactor::BlendColor,
        12 => BlendFactor::OneMinusBlendColor,
        13 => BlendFactor::BlendAlpha,
        14 => BlendFactor::OneMinusBlendAlpha,
        15 => BlendFactor::Src1Color,
        16 => BlendFactor::OneMinusSrc1Color,
        17 => BlendFactor::Src1Alpha,
        18 => BlendFactor::OneMinusSrc1Alpha,
        _ => BlendFactor::One,
    }
}

fn map_blend_op(v: u32) -> BlendOp {
    match v {
        1 => BlendOp::Subtract,
        2 => BlendOp::ReverseSubtract,
        3 => BlendOp::Min,
        4 => BlendOp::Max,
        _ => BlendOp::Add,
    }
}

fn map_prim_type(v: u32) -> Option<PrimitiveType> {
    match v {
        0 => Some(PrimitiveType::PointList),
        1 => Some(PrimitiveType::LineList),
        2 => Some(PrimitiveType::LineStrip),
        3 => Some(PrimitiveType::TriangleList),
        4 => Some(PrimitiveType::TriangleStrip),
        5 => Some(PrimitiveType::LineLoop),
        6 => Some(PrimitiveType::TriangleFan),
        7 => Some(PrimitiveType::PatchTriangle),
        8 => Some(PrimitiveType::PatchQuad),
        _ => None,
    }
}

fn map_vertex_format(v: u32) -> Option<VertexFormat> {
    match v {
        1 => Some(VertexFormat::Float),
        2 => Some(VertexFormat::Float2),
        3 => Some(VertexFormat::Float3),
        4 => Some(VertexFormat::Float4),
        5 => Some(VertexFormat::UChar4Norm),
        6 => Some(VertexFormat::Half2),
        7 => Some(VertexFormat::Half4),
        8 => Some(VertexFormat::UInt),
        9 => Some(VertexFormat::UInt4),
        10 => Some(VertexFormat::UChar),
        11 => Some(VertexFormat::UCharNorm),
        12 => Some(VertexFormat::UChar2),
        13 => Some(VertexFormat::UChar2Norm),
        14 => Some(VertexFormat::UChar3),
        15 => Some(VertexFormat::UChar3Norm),
        16 => Some(VertexFormat::UChar4),
        17 => Some(VertexFormat::Char),
        18 => Some(VertexFormat::CharNorm),
        19 => Some(VertexFormat::Char2),
        20 => Some(VertexFormat::Char2Norm),
        21 => Some(VertexFormat::Char3),
        22 => Some(VertexFormat::Char3Norm),
        23 => Some(VertexFormat::Char4),
        24 => Some(VertexFormat::Char4Norm),
        25 => Some(VertexFormat::UShort),
        26 => Some(VertexFormat::UShortNorm),
        27 => Some(VertexFormat::UShort2),
        28 => Some(VertexFormat::UShort2Norm),
        29 => Some(VertexFormat::UShort3),
        30 => Some(VertexFormat::UShort3Norm),
        31 => Some(VertexFormat::UShort4),
        32 => Some(VertexFormat::UShort4Norm),
        33 => Some(VertexFormat::Short),
        34 => Some(VertexFormat::ShortNorm),
        35 => Some(VertexFormat::Short2),
        36 => Some(VertexFormat::Short2Norm),
        37 => Some(VertexFormat::Short3),
        38 => Some(VertexFormat::Short3Norm),
        39 => Some(VertexFormat::Short4),
        40 => Some(VertexFormat::Short4Norm),
        41 => Some(VertexFormat::Half),
        42 => Some(VertexFormat::Half3),
        43 => Some(VertexFormat::Int),
        44 => Some(VertexFormat::Int2),
        45 => Some(VertexFormat::Int3),
        46 => Some(VertexFormat::Int4),
        47 => Some(VertexFormat::UInt2),
        48 => Some(VertexFormat::UInt3),
        49 => Some(VertexFormat::UChar4NormBgra),
        50 => Some(VertexFormat::UInt1010102Norm),
        51 => Some(VertexFormat::Int1010102Norm),
        54 => Some(VertexFormat::Rg11b10Float),
        _ => None,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_begin_render_pass(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPassDesc,
) -> i32 {
    nm_v2_batch_begin_render_pass_mrt(batch, desc, core::ptr::null(), 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_begin_render_pass_ex(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPassDesc,
    resolve_color0: *const NmV2RenderAttachmentDesc,
) -> i32 {
    if resolve_color0.is_null() {
        nm_v2_batch_begin_render_pass_mrt(batch, desc, core::ptr::null(), 0)
    } else {
        let mut arr = [NmV2RenderAttachmentDesc::default(); 8];
        arr[0] = unsafe { *resolve_color0 };
        let mask = if arr[0].token_id != 0 { 1u32 } else { 0u32 };
        nm_v2_batch_begin_render_pass_mrt(batch, desc, arr.as_ptr(), mask)
    }
}

/// Phase 3 Layer 7: Multi-MRT (`0..=8`, including sparse unused slots and per-MRT MSAA resolve targets).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_begin_render_pass_mrt(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPassDesc,
    resolves_8: *const NmV2RenderAttachmentDesc,
    resolve_mask: u32,
) -> i32 {
    nm_v2_batch_begin_render_pass_mrt_ex(batch, desc, resolves_8, resolve_mask, 0)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NmV2VisibilityPassDesc {
    pub buffer_id: u64,
    pub buffer_gen: u32,
    pub buffer_kind: u16,
    pub buffer_flags: u16,
    pub visibility_result_type: u32,
    pub reserved: u32,
    pub scratch_id: u64,
    pub scratch_gen: u32,
    pub scratch_kind: u16,
    pub scratch_flags: u16,
    pub scratch_va: u64,
    pub scratch_bytes: u32,
    pub scratch_reserved: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_begin_render_pass_mrt_ex(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPassDesc,
    resolves_8: *const NmV2RenderAttachmentDesc,
    resolve_mask: u32,
    render_array_length: u32,
) -> i32 {
    nm_v2_batch_begin_render_pass_mrt_with_visibility(
        batch,
        desc,
        resolves_8,
        resolve_mask,
        render_array_length,
        core::ptr::null(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_begin_render_pass_mrt_with_visibility(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPassDesc,
    resolves_8: *const NmV2RenderAttachmentDesc,
    resolve_mask: u32,
    render_array_length: u32,
    visibility: *const NmV2VisibilityPassDesc,
) -> i32 {
    nm_v2_batch_begin_render_pass_mrt_full(
        batch,
        desc,
        resolves_8,
        resolve_mask,
        core::ptr::null(),
        render_array_length,
        visibility,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_begin_render_pass_mrt_full(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPassDesc,
    resolves_8: *const NmV2RenderAttachmentDesc,
    resolve_mask: u32,
    separate_stencil: *const NmV2RenderAttachmentDesc,
    render_array_length: u32,
    visibility: *const NmV2VisibilityPassDesc,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || desc.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let vis_spec = if !visibility.is_null() {
            let v = unsafe { &*visibility };
            if v.buffer_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            let vis_type = match v.visibility_result_type {
                0 => VisibilityResultType::Reset,
                1 => VisibilityResultType::Accumulate,
                _ => return NM_V2_ERR_INVALID_ARG,
            };
            if v.scratch_va == 0
                || (v.scratch_va & 31) != 0
                || v.scratch_bytes < 32
                || (v.scratch_bytes & 31) != 0
            {
                return NM_V2_ERR_INVALID_ARG;
            }
            Some((
                token_from_raw(v.buffer_id, v.buffer_gen, v.buffer_kind, v.buffer_flags),
                vis_type,
                token_from_raw(v.scratch_id, v.scratch_gen, v.scratch_kind, v.scratch_flags),
                v.scratch_va,
                v.scratch_bytes,
            ))
        } else {
            None
        };
        let d = unsafe { &*desc };
        let render_mode = match d.render_mode {
            x if x == RenderMode::Sysmem as u32 => RenderMode::Sysmem,
            x if x == RenderMode::Gmem as u32 => RenderMode::Gmem,
            _ => return NM_V2_ERR_UNSUPPORTED,
        };
        if d.color_count > 8 || d.render_width == 0 || d.render_height == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let samples = d.sample_count.max(1);
        if !matches!(samples, 1 | 2 | 4) {
            return NM_V2_ERR_UNSUPPORTED;
        }
        let empty = RenderPassAttachment {
            texture: token_from_raw(0, 0, 0, 0),
            resolve_texture: None,
            load_action: LoadAction::DontCare,
            store_action: StoreAction::DontCare,
            clear_value: [0; 4],
        };
        let mut colors = [empty; 8];
        let mut active_colors = 0u32;
        for i in 0..d.color_count as usize {
            let a = d.colors[i];
            if a.token_id == 0 {
                // Sparse unused MRT slot (valid in Multi-MRT when another slot or depth is active).
                if d.color_count == 1 {
                    return NM_V2_ERR_INVALID_ARG;
                }
                continue;
            }
            active_colors += 1;
            let Some(store_action) = map_store_action_strict(a.store_action) else {
                return NM_V2_ERR_UNSUPPORTED;
            };
            let wants_resolve = matches!(
                store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            );
            let res_tex = if wants_resolve {
                if samples <= 1 || resolves_8.is_null() || (resolve_mask & (1u32 << i)) == 0 {
                    return NM_V2_ERR_UNSUPPORTED;
                }
                let r = unsafe { *resolves_8.add(i) };
                if r.token_id == 0 {
                    return NM_V2_ERR_UNSUPPORTED;
                }
                Some(token_from_raw(
                    r.token_id,
                    r.token_generation,
                    r.token_kind,
                    r.token_flags,
                ))
            } else {
                None
            };
            colors[i] = RenderPassAttachment {
                texture: token_from_raw(a.token_id, a.token_generation, a.token_kind, a.token_flags),
                resolve_texture: res_tex,
                load_action: map_load_action(a.load_action),
                store_action,
                clear_value: a.clear_value,
            };
        }
        if active_colors == 0 && d.has_depth_stencil == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let depth_stencil_attachment = if d.has_depth_stencil != 0 {
            let ds = d.depth_stencil;
            if ds.token_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            let Some(store_action) = map_store_action_strict(ds.store_action) else {
                return NM_V2_ERR_UNSUPPORTED;
            };
            if matches!(
                store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            ) {
                return NM_V2_ERR_UNSUPPORTED;
            }
            Some(RenderPassAttachment {
                texture: token_from_raw(ds.token_id, ds.token_generation, ds.token_kind, ds.token_flags),
                resolve_texture: None,
                load_action: map_load_action(ds.load_action),
                store_action,
                clear_value: ds.clear_value,
            })
        } else {
            None
        };
        let separate_stencil_attachment = if !separate_stencil.is_null() {
            if depth_stencil_attachment.is_none() {
                return NM_V2_ERR_INVALID_ARG;
            }
            let st = unsafe { *separate_stencil };
            if st.token_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            let Some(store_action) = map_store_action_strict(st.store_action) else {
                return NM_V2_ERR_UNSUPPORTED;
            };
            if matches!(
                store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            ) {
                return NM_V2_ERR_UNSUPPORTED;
            }
            Some(RenderPassAttachment {
                texture: token_from_raw(st.token_id, st.token_generation, st.token_kind, st.token_flags),
                resolve_texture: None,
                load_action: map_load_action(st.load_action),
                store_action,
                clear_value: st.clear_value,
            })
        } else {
            None
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        if let Some((vis_tok, vis_type, scratch_tok, scratch_va, scratch_bytes)) = vis_spec {
            if let Some((_, prev_va, prev_bytes)) = p.oq_scratch() {
                if prev_va != scratch_va || prev_bytes != scratch_bytes {
                    return NM_V2_ERR_INVALID_ARG;
                }
            }
            match p.begin_render_pass_from_parts_full(
                &colors[..d.color_count as usize],
                depth_stencil_attachment,
                separate_stencil_attachment,
                d.render_width,
                d.render_height,
                samples,
                render_mode,
                d.stencil_clear_value,
                d.stencil_flags,
                true,
                render_array_length,
                Some((vis_tok, vis_type)),
            ) {
                Ok(_) => match p.set_oq_scratch(scratch_tok, scratch_va, scratch_bytes) {
                    Ok(()) => NM_V2_OK,
                    Err(_) => NM_V2_ERR_INVALID_ARG,
                },
                Err(metal_plan::PlanError::Emit(
                    native_metal_schema::EmitStatus::UnsupportedFeature,
                )) => NM_V2_ERR_UNSUPPORTED,
                Err(metal_plan::PlanError::Emit(
                    native_metal_schema::EmitStatus::InvalidArgument,
                )) => NM_V2_ERR_INVALID_ARG,
                Err(_) => NM_V2_ERR_PLAN,
            }
        } else {
            match p.begin_render_pass_from_parts_full(
                &colors[..d.color_count as usize],
                depth_stencil_attachment,
                separate_stencil_attachment,
                d.render_width,
                d.render_height,
                samples,
                render_mode,
                d.stencil_clear_value,
                d.stencil_flags,
                true,
                render_array_length,
                None,
            ) {
                Ok(_) => NM_V2_OK,
                Err(metal_plan::PlanError::Emit(
                    native_metal_schema::EmitStatus::UnsupportedFeature,
                )) => NM_V2_ERR_UNSUPPORTED,
                Err(metal_plan::PlanError::Emit(
                    native_metal_schema::EmitStatus::InvalidArgument,
                )) => NM_V2_ERR_INVALID_ARG,
                Err(_) => NM_V2_ERR_PLAN,
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_visibility_result(
    batch: *mut NmV2CommandBatch,
    mode: u32,
    offset: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let mapped_mode = match mode {
            0 => VisibilityResultMode::Disabled,
            1 => VisibilityResultMode::Boolean,
            2 => VisibilityResultMode::Counting,
            _ => return NM_V2_ERR_INVALID_ARG,
        };
        if mapped_mode != VisibilityResultMode::Disabled && (offset & 7) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_visibility_result(mapped_mode, offset) {
            Ok(()) => NM_V2_OK,
            Err(metal_plan::PlanError::Emit(
                native_metal_schema::EmitStatus::UnsupportedFeature,
            )) => NM_V2_ERR_UNSUPPORTED,
            Err(metal_plan::PlanError::Emit(
                native_metal_schema::EmitStatus::InvalidArgument,
            )) => NM_V2_ERR_INVALID_ARG,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_end_render_pass(batch: *mut NmV2CommandBatch) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.end_render_pass() {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_color_store_action(
    batch: *mut NmV2CommandBatch,
    color_index: u32,
    store_action: u32,
    resolve_desc: *const NmV2RenderAttachmentDesc,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || color_index >= 8 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(sa) = map_store_action_strict(store_action) else {
            return NM_V2_ERR_UNSUPPORTED;
        };
        let resolve_tok = if !resolve_desc.is_null() {
            let r = unsafe { &*resolve_desc };
            if r.token_id != 0 {
                Some(token_from_raw(
                    r.token_id,
                    r.token_generation,
                    r.token_kind,
                    r.token_flags,
                ))
            } else {
                None
            }
        } else {
            None
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_color_store_action(color_index as usize, sa, resolve_tok) {
            Ok(()) => NM_V2_OK,
            Err(metal_plan::PlanError::Emit(native_metal_schema::EmitStatus::UnsupportedFeature)) => NM_V2_ERR_UNSUPPORTED,
            Err(metal_plan::PlanError::Emit(native_metal_schema::EmitStatus::InvalidArgument)) => NM_V2_ERR_INVALID_ARG,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_depth_store_action(
    batch: *mut NmV2CommandBatch,
    store_action: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(sa) = map_store_action_strict(store_action) else {
            return NM_V2_ERR_UNSUPPORTED;
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_depth_store_action(sa) {
            Ok(()) => NM_V2_OK,
            Err(metal_plan::PlanError::Emit(native_metal_schema::EmitStatus::UnsupportedFeature)) => NM_V2_ERR_UNSUPPORTED,
            Err(metal_plan::PlanError::Emit(native_metal_schema::EmitStatus::InvalidArgument)) => NM_V2_ERR_INVALID_ARG,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_stencil_store_action(
    batch: *mut NmV2CommandBatch,
    store_action: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(sa) = map_store_action_strict(store_action) else {
            return NM_V2_ERR_UNSUPPORTED;
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_stencil_store_action(sa) {
            Ok(()) => NM_V2_OK,
            Err(metal_plan::PlanError::Emit(native_metal_schema::EmitStatus::UnsupportedFeature)) => NM_V2_ERR_UNSUPPORTED,
            Err(metal_plan::PlanError::Emit(native_metal_schema::EmitStatus::InvalidArgument)) => NM_V2_ERR_INVALID_ARG,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_bind_render_pipeline(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPipelineDesc,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || desc.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*desc };
        if d.vs_token_id == 0 || d.fs_token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let pso = RenderPipelineState {
            vs_shader: token_from_raw(d.vs_token_id, d.vs_token_generation, d.vs_token_kind, d.vs_token_flags),
            vs_offset: d.vs_offset,
            vs_constlen_vec4s: d.vs_constlen_vec4s,
            vs_instrlen: d.vs_instrlen.max(1),
            vs_full_regs: d.vs_full_regs,
            vs_half_regs: d.vs_half_regs,
            vs_branchstack: d.vs_branchstack,
            vs_flags: d.vs_flags,
            fs_shader: token_from_raw(d.fs_token_id, d.fs_token_generation, d.fs_token_kind, d.fs_token_flags),
            fs_offset: d.fs_offset,
            fs_constlen_vec4s: d.fs_constlen_vec4s,
            fs_instrlen: d.fs_instrlen.max(1),
            fs_full_regs: d.fs_full_regs,
            fs_half_regs: d.fs_half_regs,
            fs_branchstack: d.fs_branchstack,
            fs_flags: d.fs_flags,
            vpc_stride: d.vpc_stride.max(4),
            pos_loc: d.pos_loc,
            psize_loc: d.psize_loc,
            num_nonpos_var: d.num_nonpos_var,
            vs_out_count: d.vs_out_count.max(1),
            vfd_vertex_regid: d.vfd_vertex_regid,
            vfd_instance_regid: d.vfd_instance_regid,
            ps_ij_persp_pixel_regid: d.ps_ij_persp_pixel_regid,
            vs_out_reg: d.vs_out_reg,
            vs_vpc_dst: d.vs_vpc_dst,
            cull_mode: map_cull_mode(d.cull_mode),
            front_facing_cw: d.front_facing_cw != 0,
            sample_count: d.sample_count.max(1),
            color_write_mask: d.color_write_mask & 0xF,
            blend_enable: d.blend_enable != 0,
            src_rgb_factor: map_blend_factor(d.src_rgb_factor),
            dst_rgb_factor: map_blend_factor(d.dst_rgb_factor),
            rgb_blend_op: map_blend_op(d.rgb_blend_op),
            src_alpha_factor: map_blend_factor(d.src_alpha_factor),
            dst_alpha_factor: map_blend_factor(d.dst_alpha_factor),
            alpha_blend_op: map_blend_op(d.alpha_blend_op),
            mrt0_format: d.mrt0_format as u16,
            ps_output_regid: d.ps_output_regid,
            ps_sysval_regs: d.ps_sysval_regs,
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.bind_render_pipeline(pso) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_viewport_scissor(
    batch: *mut NmV2CommandBatch,
    origin_x: f32,
    origin_y: f32,
    width: f32,
    height: f32,
    znear: f32,
    zfar: f32,
    scissor_x: u32,
    scissor_y: u32,
    scissor_w: u32,
    scissor_h: u32,
    viewport_index: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let vp = ViewportRect {
            origin_x,
            origin_y,
            width,
            height,
            znear,
            zfar,
        };
        let sc = ScissorRect {
            x: scissor_x,
            y: scissor_y,
            width: scissor_w,
            height: scissor_h,
        };
        match p.set_viewport_and_scissor(vp, sc, viewport_index) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_viewports_scissors(
    batch: *mut NmV2CommandBatch,
    entries: *const NmV2ViewportScissorEntry,
    count: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || entries.is_null() || count == 0 || count > 16 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let slice = unsafe { core::slice::from_raw_parts(entries, count as usize) };
        let mut mapped = Vec::with_capacity(slice.len());
        for e in slice {
            if e.viewport_index >= 16 {
                return NM_V2_ERR_INVALID_ARG;
            }
            mapped.push((
                ViewportRect {
                    origin_x: e.origin_x,
                    origin_y: e.origin_y,
                    width: e.width,
                    height: e.height,
                    znear: e.znear,
                    zfar: e.zfar,
                },
                ScissorRect {
                    x: e.scissor_x,
                    y: e.scissor_y,
                    width: e.scissor_w,
                    height: e.scissor_h,
                },
                e.viewport_index,
                e.flags,
            ));
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_viewports_and_scissors_with_flags(mapped) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_present_drawable(
    batch: *mut NmV2CommandBatch,
    target_id: u64,
    target_gen: u32,
    target_kind: u16,
    target_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || target_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.present_drawable(token_from_raw(target_id, target_gen, target_kind, target_flags));
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_vertex_buffers(
    batch: *mut NmV2CommandBatch,
    bindings: *const NmV2VertexBindingDesc,
    binding_count: u32,
    attrs: *const NmV2VertexAttrDesc,
    attr_count: u32,
) -> i32 {
    nm_v2_batch_set_vertex_buffers_ex(
        batch,
        bindings,
        std::ptr::null(),
        binding_count,
        attrs,
        attr_count,
    )
}

/// Vertex bindings and attributes copied from the FFI arrays into fixed-size storage (at most
/// 16 bindings and 31 attributes), so recording them needs no heap list.
struct VertexInput {
    bindings: [VertexBufferBindingSpec; 16],
    sizes: [u64; 16],
    attrs: [VertexAttributeSpec; 31],
    binding_count: usize,
    has_sizes: bool,
    attr_count: usize,
}

impl VertexInput {
    fn from_raw(
        bindings: *const NmV2VertexBindingDesc,
        binding_sizes: *const u64,
        binding_count: u32,
        attrs: *const NmV2VertexAttrDesc,
        attr_count: u32,
    ) -> Result<Self, i32> {
        if binding_count > 16
            || attr_count > 31
            || (binding_count > 0 && bindings.is_null())
            || (attr_count > 0 && attrs.is_null())
        {
            return Err(NM_V2_ERR_INVALID_ARG);
        }
        let mut vi = Self {
            bindings: [VertexBufferBindingSpec {
                buffer: token_from_raw(0, 0, 0, 0),
                offset: 0,
                stride: 0,
                per_instance: 0,
            }; 16],
            sizes: [0; 16],
            attrs: [VertexAttributeSpec {
                buffer_index: 0,
                offset: 0,
                format: VertexFormat::Float4,
                dst_regid: 0,
            }; 31],
            binding_count: binding_count as usize,
            has_sizes: !binding_sizes.is_null(),
            attr_count: attr_count as usize,
        };
        for i in 0..vi.binding_count {
            let v = unsafe { *bindings.add(i) };
            if v.token_id == 0 {
                return Err(NM_V2_ERR_INVALID_ARG);
            }
            vi.bindings[i] = VertexBufferBindingSpec {
                buffer: token_from_raw(v.token_id, v.token_generation, v.token_kind, v.token_flags),
                offset: v.offset,
                stride: v.stride,
                per_instance: v.per_instance,
            };
            if vi.has_sizes {
                vi.sizes[i] = unsafe { *binding_sizes.add(i) };
            }
        }
        for i in 0..vi.attr_count {
            let a = unsafe { *attrs.add(i) };
            let Some(fmt) = map_vertex_format(a.vertex_format) else {
                return Err(NM_V2_ERR_UNSUPPORTED);
            };
            vi.attrs[i] = VertexAttributeSpec {
                buffer_index: a.buffer_index,
                offset: a.offset,
                format: fmt,
                dst_regid: a.dst_regid,
            };
        }
        Ok(vi)
    }

    fn bindings(&self) -> &[VertexBufferBindingSpec] {
        &self.bindings[..self.binding_count]
    }

    /// Empty when the caller passed no sizes.
    fn sizes(&self) -> &[u64] {
        if self.has_sizes {
            &self.sizes[..self.binding_count]
        } else {
            &[]
        }
    }

    fn attrs(&self) -> &[VertexAttributeSpec] {
        &self.attrs[..self.attr_count]
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_vertex_buffers_ex(
    batch: *mut NmV2CommandBatch,
    bindings: *const NmV2VertexBindingDesc,
    binding_sizes: *const u64,
    binding_count: u32,
    attrs: *const NmV2VertexAttrDesc,
    attr_count: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || binding_count > 16 || attr_count > 31 {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (binding_count > 0 && bindings.is_null()) || (attr_count > 0 && attrs.is_null()) {
            return NM_V2_ERR_INVALID_ARG;
        }
        let vi = match VertexInput::from_raw(bindings, binding_sizes, binding_count, attrs, attr_count) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_vertex_buffers_slice(vi.bindings(), vi.sizes(), vi.attrs()) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_bind_compute_pipeline_ex(
    batch: *mut NmV2CommandBatch,
    shader_id: u64,
    shader_gen: u32,
    shader_kind: u16,
    shader_flags: u16,
    shader_offset: u64,
    constlen_vec4s: u32,
    full_regs: u32,
    half_regs: u32,
    branchstack: u32,
    instrlen: u32,
    shared_size_bytes: u32,
    threadsize_mode: u32,
    reflect_flags: u32,
    local_id_regid: u32,
    wgid_constid: u32,
    wgsize_constid: u32,
    wgoffset_constid: u32,
) -> i32 {
    nm_v2_batch_bind_compute_pipeline_ex2(
        batch,
        shader_id,
        shader_gen,
        shader_kind,
        shader_flags,
        shader_offset,
        constlen_vec4s,
        full_regs,
        half_regs,
        branchstack,
        instrlen,
        shared_size_bytes,
        threadsize_mode,
        reflect_flags,
        local_id_regid,
        wgid_constid,
        wgsize_constid,
        wgoffset_constid,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_bind_compute_pipeline_ex2(
    batch: *mut NmV2CommandBatch,
    shader_id: u64,
    shader_gen: u32,
    shader_kind: u16,
    shader_flags: u16,
    shader_offset: u64,
    constlen_vec4s: u32,
    full_regs: u32,
    half_regs: u32,
    branchstack: u32,
    instrlen: u32,
    shared_size_bytes: u32,
    threadsize_mode: u32,
    reflect_flags: u32,
    local_id_regid: u32,
    wgid_constid: u32,
    wgsize_constid: u32,
    wgoffset_constid: u32,
    pvt_id: u64,
    pvt_gen: u32,
    pvt_kind: u16,
    pvt_flags: u16,
    pvtmem_size_per_item: u32,
    pvtmem_total_size: u32,
    pvtmem_stack_offset: u32,
    pvtmem_per_wave: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || shader_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let has_pvt = pvt_id != 0 || pvtmem_size_per_item != 0 || pvtmem_total_size != 0;
        if has_pvt && (pvt_id == 0 || pvtmem_size_per_item == 0 || pvtmem_total_size == 0) {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let mut rflags = reflect_flags;
        if pvtmem_per_wave != 0 {
            rflags |= 1u32 << 7; // NM_CS_REFLECT_PVT_PER_WAVE
        }
        let refl = ComputePipelineReflectionPayload {
            instrlen: instrlen.max(1),
            shared_size_bytes,
            threadsize_mode,
            flags: rflags,
            local_id_regid,
            wgid_constid,
            wgsize_constid,
            wgoffset_constid,
            pvtmem_va: 0, // Populated from `pvtmem_bo` descriptor VA during batch freeze.
            pvtmem_size_per_item,
            pvtmem_hw_stack_size: 0,
            pvtmem_total_size,
            pvtmem_stack_offset: if has_pvt && pvtmem_stack_offset == 0 {
                pvtmem_total_size
            } else {
                pvtmem_stack_offset
            },
            ..ComputePipelineReflectionPayload::default()
        };
        let pvt_bo = if pvt_id != 0 {
            Some(token_from_raw(pvt_id, pvt_gen, pvt_kind, pvt_flags))
        } else {
            None
        };
        p.bind_compute_pipeline_with_reflection_pvtmem(
            token_from_raw(shader_id, shader_gen, shader_kind, shader_flags),
            shader_offset,
            constlen_vec4s,
            full_regs,
            half_regs,
            branchstack,
            Some(refl),
            pvt_bo,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_compute_bindless(
    batch: *mut NmV2CommandBatch,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
) -> i32 {
    nm_v2_batch_set_compute_bindless_ex(
        batch,
        slot,
        pool_id,
        pool_gen,
        pool_kind,
        pool_flags,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        0,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_set_compute_bindless_ex(
    batch: *mut NmV2CommandBatch,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
    ref_ids: *const u64,
    ref_gens: *const u32,
    ref_kinds: *const u16,
    ref_flags: *const u16,
    ref_is_write: *const u8,
    ref_count: u32,
) -> i32 {
    batch_set_bindless_impl(
        batch,
        false,
        slot,
        pool_id,
        pool_gen,
        pool_kind,
        pool_flags,
        None,
        ref_ids,
        ref_gens,
        ref_kinds,
        ref_flags,
        ref_is_write,
        ref_count,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_set_compute_bindless_at(
    batch: *mut NmV2CommandBatch,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
    pool_offset: u64,
    pool_slice_bytes: u64,
    ref_ids: *const u64,
    ref_gens: *const u32,
    ref_kinds: *const u16,
    ref_flags: *const u16,
    ref_is_write: *const u8,
    ref_count: u32,
) -> i32 {
    batch_set_bindless_impl(
        batch,
        false,
        slot,
        pool_id,
        pool_gen,
        pool_kind,
        pool_flags,
        Some((pool_offset, pool_slice_bytes)),
        ref_ids,
        ref_gens,
        ref_kinds,
        ref_flags,
        ref_is_write,
        ref_count,
    )
}

#[allow(clippy::too_many_arguments)]
fn batch_set_bindless_impl(
    batch: *mut NmV2CommandBatch,
    is_graphics: bool,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
    explicit_slice: Option<(u64, u64)>,
    ref_ids: *const u64,
    ref_gens: *const u32,
    ref_kinds: *const u16,
    ref_flags: *const u16,
    ref_is_write: *const u8,
    ref_count: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || pool_id == 0 || ref_count > MAX_BINDLESS_REFS {
            return NM_V2_ERR_INVALID_ARG;
        }
        let refs = match BindlessRefs::from_raw(ref_ids, ref_gens, ref_kinds, ref_flags, ref_is_write, ref_count) {
            Ok(r) => r,
            Err(rc) => return rc,
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let pool_tok = token_from_raw(pool_id, pool_gen, pool_kind, pool_flags);
        let res = match (is_graphics, explicit_slice) {
            (true, Some((off, sz))) => {
                p.set_graphics_bindless_at_iter(slot, pool_tok, off, sz, refs.iter())
            }
            (true, None) => p.set_graphics_bindless_with_refs_iter(slot, pool_tok, refs.iter()),
            (false, Some((off, sz))) => {
                p.set_compute_bindless_at_iter(slot, pool_tok, off, sz, refs.iter())
            }
            (false, None) => p.set_compute_bindless_with_refs_iter(slot, pool_tok, refs.iter()),
        };
        match res {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_depth_stencil(
    batch: *mut NmV2CommandBatch,
    depth_test_enable: u32,
    depth_write_enable: u32,
    depth_compare_func: u32,
    stencil_enable: u32,
    stencil_read_mask: u8,
    stencil_write_mask: u8,
    stencil_ref: u8,
) -> i32 {
    nm_v2_batch_set_depth_stencil_ex(
        batch,
        depth_test_enable,
        depth_write_enable,
        depth_compare_func,
        stencil_enable,
        0,
        0,
        stencil_read_mask,
        stencil_read_mask,
        stencil_write_mask,
        stencil_write_mask,
        stencil_ref,
        stencil_ref,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_depth_stencil_ex(
    batch: *mut NmV2CommandBatch,
    depth_test_enable: u32,
    depth_write_enable: u32,
    depth_compare_func: u32,
    stencil_enable: u32,
    stencil_front_word: u32,
    stencil_back_word: u32,
    front_read_mask: u8,
    back_read_mask: u8,
    front_write_mask: u8,
    back_write_mask: u8,
    front_ref: u8,
    back_ref: u8,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let ds = DepthStencilState {
            depth_test_enable: depth_test_enable != 0,
            depth_write_enable: depth_write_enable != 0,
            depth_compare_func: map_compare_func(depth_compare_func),
            stencil_enable: stencil_enable != 0,
            stencil_front_word,
            stencil_back_word,
            stencil_read_mask: front_read_mask,
            stencil_back_read_mask: back_read_mask,
            stencil_write_mask: front_write_mask,
            stencil_back_write_mask: back_write_mask,
            stencil_ref: front_ref,
            stencil_back_ref: back_ref,
        };
        match p.set_depth_stencil_state(ds) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_set_graphics_bindless_pair(
    batch: *mut NmV2CommandBatch,
    slot0: u32,
    pool0_id: u64,
    pool0_gen: u32,
    pool0_kind: u16,
    pool0_flags: u16,
    slot1: u32,
    pool1_id: u64,
    pool1_gen: u32,
    pool1_kind: u16,
    pool1_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || pool0_id == 0 || pool1_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let tok0 = token_from_raw(pool0_id, pool0_gen, pool0_kind, pool0_flags);
        let tok1 = token_from_raw(pool1_id, pool1_gen, pool1_kind, pool1_flags);
        if p.set_graphics_bindless_with_refs_iter(slot0, tok0, core::iter::empty()).is_err() {
            return NM_V2_ERR_PLAN;
        }
        match p.set_graphics_bindless_with_refs_iter(slot1, tok1, core::iter::empty()) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_graphics_bindless(
    batch: *mut NmV2CommandBatch,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
) -> i32 {
    nm_v2_batch_set_graphics_bindless_ex(
        batch,
        slot,
        pool_id,
        pool_gen,
        pool_kind,
        pool_flags,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        0,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_set_graphics_bindless_ex(
    batch: *mut NmV2CommandBatch,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
    ref_ids: *const u64,
    ref_gens: *const u32,
    ref_kinds: *const u16,
    ref_flags: *const u16,
    ref_is_write: *const u8,
    ref_count: u32,
) -> i32 {
    batch_set_bindless_impl(
        batch,
        true,
        slot,
        pool_id,
        pool_gen,
        pool_kind,
        pool_flags,
        None,
        ref_ids,
        ref_gens,
        ref_kinds,
        ref_flags,
        ref_is_write,
        ref_count,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_set_graphics_bindless_at(
    batch: *mut NmV2CommandBatch,
    slot: u32,
    pool_id: u64,
    pool_gen: u32,
    pool_kind: u16,
    pool_flags: u16,
    pool_offset: u64,
    pool_slice_bytes: u64,
    ref_ids: *const u64,
    ref_gens: *const u32,
    ref_kinds: *const u16,
    ref_flags: *const u16,
    ref_is_write: *const u8,
    ref_count: u32,
) -> i32 {
    batch_set_bindless_impl(
        batch,
        true,
        slot,
        pool_id,
        pool_gen,
        pool_kind,
        pool_flags,
        Some((pool_offset, pool_slice_bytes)),
        ref_ids,
        ref_gens,
        ref_kinds,
        ref_flags,
        ref_is_write,
        ref_count,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_is_gpu_dirty(
    dev: *mut NmV2Device,
    token_id: u64,
    token_gen: u32,
    token_kind: u16,
    token_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return 0;
        }
        let d = unsafe { &*dev };
        let tok_maybe_dirty = d.gpu_dirty_filter.may_contain(token_id);
        let root_id_opt = if !d.view_alias_filter.may_contain(token_id) {
            Some(token_id)
        } else {
            d.view_root_mirror
                .read()
                .ok()
                .map(|m| m.get(&token_id).copied().unwrap_or(token_id))
        };
        if let Some(root_id) = root_id_opt {
            let root_maybe_dirty = root_id != token_id && d.gpu_dirty_filter.may_contain(root_id);
            if !tok_maybe_dirty && !root_maybe_dirty {
                return 0;
            }
            if let Ok(dm) = d.gpu_dirty_mirror.read() {
                let tok_dirty = tok_maybe_dirty && dm.contains(&token_id);
                let root_dirty = root_maybe_dirty && dm.contains(&root_id);
                if !tok_dirty && !root_dirty {
                    return 0;
                }
            }
        }
        let Ok(mut g) = d.inner.lock() else {
            return 0;
        };
        d.drain_pending_cpu_writes(&mut g);
        let tok = token_from_raw(token_id, token_gen, token_kind, token_flags);
        let root = g.root_bo_token(tok);
        if g.cache.owner(tok) == metal_plan::CacheOwner::GpuDirty
            || g.cache.owner(root) == metal_plan::CacheOwner::GpuDirty
        {
            1
        } else {
            0
        }
    })
}

/// Checks whether THIS exact resource token (NOT an unrelated sibling sharing a smallSlab or
/// MTLHeap root BO) is currently marked `GpuDirty`.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_resource_is_self_gpu_dirty(
    dev: *mut NmV2Device,
    token_id: u64,
    token_gen: u32,
    token_kind: u16,
    token_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || token_id == 0 {
            return 0;
        }
        let d = unsafe { &*dev };
        if !d.gpu_dirty_filter.may_contain(token_id) {
            return 0;
        }
        if let Ok(dm) = d.gpu_dirty_mirror.read() {
            if !dm.contains(&token_id) {
                return 0;
            }
        }
        let Ok(mut g) = d.inner.lock() else {
            return 0;
        };
        d.drain_pending_cpu_writes(&mut g);
        let tok = token_from_raw(token_id, token_gen, token_kind, token_flags);
        if g.cache.owner(tok) == metal_plan::CacheOwner::GpuDirty {
            1
        } else {
            0
        }
    })
}

/// Prepend a GPU `BlitCopyBuffer` (`CP_MEMCPY`) at the very start of `batch` (before command 0).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_prepend_copy_buffer(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    src_offset: u64,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_offset: u64,
    size_bytes: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 || size_bytes == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.prepend_blit_copy_buffer(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            src_offset,
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            dst_offset,
            size_bytes,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_has_write_to(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    token_id: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || batch.is_null() || token_id == 0 {
            return 0;
        }
        let d = unsafe { &*dev };
        let is_maybe_alias = d.view_alias_filter.may_contain(token_id);
        if !is_maybe_alias && !d.batch_write_filter.may_contain(token_id) {
            return 0;
        }
        let b = unsafe { &*batch };
        let Ok(p) = b.plan.lock() else {
            return 0;
        };
        if !p.has_any_write() {
            return 0;
        }
        if p.write_bloom_may_contain(token_id) && p.has_write_matching(|tok| tok.id == token_id) {
            return 1;
        }
        if !is_maybe_alias {
            return 0;
        }
        let Ok(m) = d.view_root_mirror.read() else {
            return 1;
        };
        let target_root_id = m.get(&token_id).copied().unwrap_or(token_id);
        if target_root_id != token_id
            && p.write_bloom_may_contain(target_root_id)
            && p.has_write_matching(|tok| tok.id == target_root_id)
        {
            return 1;
        }
        if p.has_write_matching(|tok| {
            if !d.view_alias_filter.may_contain(tok.id) {
                return false;
            }
            m.get(&tok.id).copied().unwrap_or(tok.id) == target_root_id
        }) {
            1
        } else {
            0
        }
    })
}

/// Returns 1 when `token_id` is neither aliased (view/heap/slab) nor ever recorded as a GPU write
/// or `GpuDirty` on `dev` (0-lock monotonic Bloom fast path for unaligned UBO staging).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_token_never_gpu_written(dev: *mut NmV2Device, token_id: u64) -> i32 {
    if dev.is_null() || token_id == 0 {
        return 0;
    }
    let d = unsafe { &*dev };
    if !d.view_alias_filter.may_contain(token_id)
        && !d.batch_write_filter.may_contain(token_id)
        && !d.gpu_dirty_filter.may_contain(token_id)
    {
        1
    } else {
        0
    }
}

/// Same as `nm_v2_token_never_gpu_written`, ignoring `view_alias_filter` across `token_ids`.
/// ONLY sound for provably disjoint `_smallSlab` slices plus the complete set of their own child
/// texture view tokens (backing slab BO is never directly GPU-written and reuse is fence-gated).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_tokens_never_gpu_written_exact(
    dev: *mut NmV2Device,
    token_ids: *const u64,
    count: u32,
) -> i32 {
    if dev.is_null() || token_ids.is_null() || count == 0 || count > 16 {
        return 0;
    }
    let d = unsafe { &*dev };
    let toks = unsafe { core::slice::from_raw_parts(token_ids, count as usize) };
    for &id in toks {
        if id == 0 || d.batch_write_filter.may_contain(id) || d.gpu_dirty_filter.may_contain(id) {
            return 0;
        }
    }
    1
}

/// Exact-token-set variant of `nm_v2_batch_has_write_to` (does not expand unrelated sibling views
/// via `view_root_mirror`). ONLY sound for provably disjoint `_smallSlab` slices plus all of their
/// own child/descendant texture view tokens.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_has_write_to_any_exact(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    token_ids: *const u64,
    count: u32,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || batch.is_null() || token_ids.is_null() || count == 0 || count > 16 {
            return 0;
        }
        let d = unsafe { &*dev };
        let toks = unsafe { core::slice::from_raw_parts(token_ids, count as usize) };
        if !toks.iter().any(|&id| id != 0 && d.batch_write_filter.may_contain(id)) {
            return 0;
        }
        let b = unsafe { &*batch };
        let Ok(p) = b.plan.lock() else {
            return 0;
        };
        if !p.has_any_write() {
            return 0;
        }
        if !toks.iter().any(|&id| id != 0 && p.write_bloom_may_contain(id)) {
            return 0;
        }
        if p.has_write_matching(|tok| toks.contains(&tok.id)) {
            1
        } else {
            0
        }
    })
}

/// Snapshots a 512-bit Bloom of all written `token.id`s and their owning root BO `token.id`s in
/// `batch` (using `batch.plan` + `view_root_mirror`, never `d.inner`). Returns 0 when empty, 1
/// when at least one write exists (or on conservative lock fallback, filling `out_bloom8` with ~0).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_snapshot_write_root_bloom(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    out_bloom8: *mut u64,
) -> i32 {
    if out_bloom8.is_null() {
        return 1;
    }
    let out = unsafe { core::slice::from_raw_parts_mut(out_bloom8, 8) };
    if dev.is_null() || batch.is_null() {
        out.fill(u64::MAX);
        return 1;
    }
    guard_ffi(|| {
        let d = unsafe { &*dev };
        let b = unsafe { &*batch };
        let Ok(p) = b.plan.lock() else {
            out.fill(u64::MAX);
            return 1;
        };
        if !p.has_any_write() {
            out.fill(0);
            return 0;
        }
        let Ok(m) = d.view_root_mirror.read() else {
            out.fill(u64::MAX);
            return 1;
        };
        let mut bloom = [0u64; 8];
        let mut any = false;
        let _ = p.has_write_matching(|tok| {
            any = true;
            metal_plan::bloom512_insert(&mut bloom, tok.id);
            if d.view_alias_filter.may_contain(tok.id) {
                if let Some(&root_id) = m.get(&tok.id) {
                    if root_id != tok.id {
                        metal_plan::bloom512_insert(&mut bloom, root_id);
                    }
                }
            }
            false
        });
        out.copy_from_slice(&bloom);
        if any { 1 } else { 0 }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_patch_shader_ubos(
    batch: *mut NmV2CommandBatch,
    patches: *const NmV2ShaderUboPatch,
    patch_count: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || (patch_count > 0 && patches.is_null()) {
            return NM_V2_ERR_INVALID_ARG;
        }
        if patch_count == 0 {
            return NM_V2_OK;
        }
        let raw = unsafe { core::slice::from_raw_parts(patches, patch_count as usize) };
        let mut parsed: Vec<(u32, NmResourceToken, u64, u64)> = Vec::with_capacity(raw.len());
        for p in raw {
            let tok = if p.buf_id != 0 && p.size_bytes > 0 {
                token_from_raw(p.buf_id, p.buf_gen, p.buf_kind, p.buf_flags)
            } else {
                NmResourceToken {
                    id: 0,
                    generation: 0,
                    kind: 0,
                    flags: 0,
                }
            };
            parsed.push((p.patch_id, tok, p.offset, p.size_bytes));
        }
        let b = unsafe { &*batch };
        let Ok(mut plan) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let _ = plan.patch_shader_ubos(&parsed);
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_shader_ubo(
    batch: *mut NmV2CommandBatch,
    stage: u32,
    ubo_idx: u32,
    buf_id: u64,
    buf_gen: u32,
    buf_kind: u16,
    buf_flags: u16,
    offset: u64,
    size_bytes: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || buf_id == 0 || size_bytes == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_shader_ubo(
            stage,
            ubo_idx,
            token_from_raw(buf_id, buf_gen, buf_kind, buf_flags),
            offset,
            size_bytes,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2FsPrefetchCmdDesc {
    pub samp_bindless_id: u16,
    pub tex_bindless_id: u16,
    pub src: u8,
    pub samp_id: u8,
    pub tex_id: u8,
    pub dst: u8,
    pub wrmask: u8,
    pub half_precision: u8,
    pub bindless: u8,
    pub cmd: u8,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2FsPrefetchDesc {
    pub count: u32,
    pub ij_write_disable: u32,
    pub end_of_quad: u32,
    pub reserved: u32,
    pub cmds: [NmV2FsPrefetchCmdDesc; 4],
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_fs_prefetch(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2FsPrefetchDesc,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || desc.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*desc };
        if d.count > 4 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let mut pl = NmFsPrefetchPayload {
            count: d.count,
            ij_write_disable: d.ij_write_disable,
            end_of_quad: d.end_of_quad,
            reserved: 0,
            cmds: [NmFsPrefetchCmd::default(); 4],
        };
        for i in 0..d.count as usize {
            let c = d.cmds[i];
            pl.cmds[i] = NmFsPrefetchCmd {
                samp_bindless_id: c.samp_bindless_id,
                tex_bindless_id: c.tex_bindless_id,
                src: c.src,
                samp_id: c.samp_id,
                tex_id: c.tex_id,
                dst: c.dst,
                wrmask: c.wrmask,
                half_precision: c.half_precision,
                bindless: c.bindless,
                cmd: c.cmd,
                reserved: 0,
            };
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_fs_prefetch(pl) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_pipeline_cache_key_digest(
    compiler_rev: *const core::ffi::c_char,
    shader_abi: u32,
    shader_hash: *const u8,
    fc_hash: *const u8,
    attachment_formats: *const u16,
    attachment_format_count: u32,
    sample_count: u32,
    resource_layout_hash: *const u8,
    specialization_hash: *const u8,
    driver_feature_bits: u64,
    missing_linked_function_count: u32,
    out_digest: *mut u8,
) -> i32 {
    nm_v2_pipeline_cache_key_digest_ex(
        compiler_rev,
        shader_abi,
        shader_hash,
        fc_hash,
        attachment_formats,
        attachment_format_count,
        sample_count,
        core::ptr::null(),
        0,
        resource_layout_hash,
        specialization_hash,
        driver_feature_bits,
        missing_linked_function_count,
        out_digest,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_pipeline_cache_key_digest_ex(
    compiler_rev: *const core::ffi::c_char,
    shader_abi: u32,
    shader_hash: *const u8,
    fc_hash: *const u8,
    attachment_formats: *const u16,
    attachment_format_count: u32,
    sample_count: u32,
    linked_hashes_32: *const u8,
    linked_hash_count: u32,
    resource_layout_hash: *const u8,
    specialization_hash: *const u8,
    driver_feature_bits: u64,
    missing_linked_function_count: u32,
    out_digest: *mut u8,
) -> i32 {
    guard_ffi(|| {
        if compiler_rev.is_null()
            || shader_hash.is_null()
            || fc_hash.is_null()
            || resource_layout_hash.is_null()
            || specialization_hash.is_null()
            || out_digest.is_null()
            || (attachment_format_count > 0 && attachment_formats.is_null())
            || (linked_hash_count > 0 && linked_hashes_32.is_null())
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Ok(rev_str) = unsafe { core::ffi::CStr::from_ptr(compiler_rev) }.to_str() else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let mut sh = [0u8; 32];
        let mut fc = [0u8; 32];
        let mut rl = [0u8; 32];
        let mut sp = [0u8; 32];
        unsafe {
            core::ptr::copy_nonoverlapping(shader_hash, sh.as_mut_ptr(), 32);
            core::ptr::copy_nonoverlapping(fc_hash, fc.as_mut_ptr(), 32);
            core::ptr::copy_nonoverlapping(resource_layout_hash, rl.as_mut_ptr(), 32);
            core::ptr::copy_nonoverlapping(specialization_hash, sp.as_mut_ptr(), 32);
        }
        if attachment_format_count > MAX_CACHE_ATTACHMENT_FORMATS
            || linked_hash_count > MAX_CACHE_LINKED_HASHES
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        let fmts = if attachment_format_count > 0 {
            unsafe {
                core::slice::from_raw_parts(attachment_formats, attachment_format_count as usize)
                    .to_vec()
            }
        } else {
            Vec::new()
        };
        let mut linked_hashes = Vec::with_capacity(linked_hash_count as usize);
        if linked_hash_count > 0 {
            for i in 0..(linked_hash_count as usize) {
                let mut h = [0u8; 32];
                unsafe {
                    core::ptr::copy_nonoverlapping(linked_hashes_32.add(i * 32), h.as_mut_ptr(), 32);
                }
                linked_hashes.push(h);
            }
        }
        let missing = if missing_linked_function_count > 0 {
            vec!["unresolved_linked_function".to_string()]
        } else {
            Vec::new()
        };
        let key = PipelineCacheKeyInput {
            chip_id: DEFAULT_CHIP_ID,
            compiler_rev: rev_str.to_string(),
            shader_abi,
            shader_content_hash: sh,
            function_constants_hash: fc,
            attachment_formats: fmts,
            sample_count: sample_count.max(1),
            linked_function_hashes: linked_hashes,
            missing_linked_functions: missing,
            resource_layout_hash: rl,
            specialization_hash: sp,
            driver_feature_bits,
        };
        match key.compute_digest() {
            Ok(d) => {
                unsafe {
                    core::ptr::copy_nonoverlapping(d.0.as_ptr(), out_digest, 16);
                }
                NM_V2_OK
            }
            Err(_) => NM_V2_ERR_UNSUPPORTED,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_blend_color(
    batch: *mut NmV2CommandBatch,
    r: f32,
    g: f32,
    b_col: f32,
    a: f32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_blend_color([r, g, b_col, a]) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_graphics_constants(
    batch: *mut NmV2CommandBatch,
    stage: u32,
    dst_off_vec4s: u32,
    data: *const u8,
    byte_len: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || (byte_len > 0 && data.is_null()) {
            return NM_V2_ERR_INVALID_ARG;
        }
        let bytes: &[u8] = if byte_len > 0 {
            unsafe { core::slice::from_raw_parts(data, byte_len as usize) }
        } else {
            &[]
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_graphics_constants_slice(stage, dst_off_vec4s, bytes) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_graphics_constants_indirect(
    batch: *mut NmV2CommandBatch,
    stage: u32,
    dst_off_vec4s: u32,
    buf_id: u64,
    buf_gen: u32,
    buf_kind: u16,
    buf_flags: u16,
    offset: u64,
    num_vec4s: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || buf_id == 0 || num_vec4s == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let tok = token_from_raw(buf_id, buf_gen, buf_kind, buf_flags);
        match p.set_graphics_constants_indirect(stage, dst_off_vec4s, tok, offset, num_vec4s) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_draw_primitives(
    batch: *mut NmV2CommandBatch,
    prim_type: u32,
    vertex_start: u32,
    vertex_count: u32,
    instance_count: u32,
    base_instance: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(pt) = map_prim_type(prim_type) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.draw_primitives(pt, vertex_start, vertex_count, instance_count, base_instance) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_draw_indexed_primitives_ex(
    batch: *mut NmV2CommandBatch,
    prim_type: u32,
    idx_id: u64,
    idx_gen: u32,
    idx_kind: u16,
    idx_flags: u16,
    idx_offset: u64,
    index_type: u32,
    index_count: u32,
    instance_count: u32,
    vertex_offset: i32,
    base_instance: u32,
    prim_restart_flags: u32,
    prim_restart_index: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || idx_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(pt) = map_prim_type(prim_type) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let it = match index_type {
            0 => IndexType::UInt16,
            1 => IndexType::UInt32,
            _ => return NM_V2_ERR_INVALID_ARG,
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.draw_indexed_primitives_ex(
            pt,
            token_from_raw(idx_id, idx_gen, idx_kind, idx_flags),
            idx_offset,
            it,
            index_count,
            instance_count,
            vertex_offset,
            base_instance,
            prim_restart_flags,
            prim_restart_index,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_draw_indexed_primitives(
    batch: *mut NmV2CommandBatch,
    prim_type: u32,
    idx_id: u64,
    idx_gen: u32,
    idx_kind: u16,
    idx_flags: u16,
    idx_offset: u64,
    index_type: u32,
    index_count: u32,
    instance_count: u32,
    vertex_offset: i32,
    base_instance: u32,
) -> i32 {
    nm_v2_batch_draw_indexed_primitives_ex(
        batch,
        prim_type,
        idx_id,
        idx_gen,
        idx_kind,
        idx_flags,
        idx_offset,
        index_type,
        index_count,
        instance_count,
        vertex_offset,
        base_instance,
        0,
        0,
    )
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2LinearMipLayout {
    pub width0: u32,
    pub height0: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub cpp: u32,
    pub pitchalign_shift: u32,
    pub level_offset: [u32; 15],
    pub level_pitch: [u32; 15],
    pub level_size: [u32; 15],
    pub layer_size_bytes: u32,
    pub total_bo_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2RenderPipelineMrtState {
    pub pixel_format: u16,
    pub color_write_mask: u8,
    pub blend_enable: u8,
    pub src_rgb_factor: u8,
    pub dst_rgb_factor: u8,
    pub rgb_blend_op: u8,
    pub src_alpha_factor: u8,
    pub dst_alpha_factor: u8,
    pub alpha_blend_op: u8,
    pub ps_output_regid: u8,
    pub ps_output_half: u8,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2RenderPipelineMrtExt {
    pub mrt_count: u32,
    pub fs_depth_regid: u32,
    pub fs_smask_regid: u32,
    pub flags: u32,
    pub mrts: [NmV2RenderPipelineMrtState; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NmV2RenderPipelineLinkageExt {
    pub flags: u32,
    pub sp_out_reg_count: u32,
    pub sp_vpc_dst_count: u32,
    pub layer_loc: u32,
    pub viewport_loc: u32,
    pub primid_loc: u32,
    pub viewid_loc: u32,
    pub fs_fragcoord_compmask: u32,
    pub fs_face_regid: u32,
    pub fs_sample_id_regid: u32,
    pub fs_sample_mask_in_regid: u32,
    pub fs_coord_xy_regid: u32,
    pub fs_coord_zw_regid: u32,
    pub fs_stencilref_regid: u32,
    pub fs_ij_regid: [u32; 7],
    pub reserved: u32,
    pub vs_out_reg: [u32; 16],
    pub vs_vpc_dst: [u32; 8],
    pub vpc_interp_mode: [u32; 8],
    pub vpc_ps_repl_mode: [u32; 8],
    pub varmask: [u32; 4],
}

const _: () = assert!(
    core::mem::size_of::<NmV2RenderPipelineLinkageExt>()
        == core::mem::size_of::<NmRenderPipelineLinkageExtPayload>()
);

impl NmV2RenderPipelineLinkageExt {
    fn to_schema(self) -> NmRenderPipelineLinkageExtPayload {
        NmRenderPipelineLinkageExtPayload {
            flags: self.flags,
            sp_out_reg_count: self.sp_out_reg_count,
            sp_vpc_dst_count: self.sp_vpc_dst_count,
            layer_loc: self.layer_loc,
            viewport_loc: self.viewport_loc,
            primid_loc: self.primid_loc,
            viewid_loc: self.viewid_loc,
            fs_fragcoord_compmask: self.fs_fragcoord_compmask,
            fs_face_regid: self.fs_face_regid,
            fs_sample_id_regid: self.fs_sample_id_regid,
            fs_sample_mask_in_regid: self.fs_sample_mask_in_regid,
            fs_coord_xy_regid: self.fs_coord_xy_regid,
            fs_coord_zw_regid: self.fs_coord_zw_regid,
            fs_stencilref_regid: self.fs_stencilref_regid,
            fs_ij_regid: self.fs_ij_regid,
            reserved: self.reserved,
            vs_out_reg: self.vs_out_reg,
            vs_vpc_dst: self.vs_vpc_dst,
            vpc_interp_mode: self.vpc_interp_mode,
            vpc_ps_repl_mode: self.vpc_ps_repl_mode,
            varmask: self.varmask,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_compute_linear_mip_layout(
    width0: u32,
    height0: u32,
    pixel_format: u16,
    mip_levels: u32,
    array_layers: u32,
    out_layout: *mut NmV2LinearMipLayout,
) -> i32 {
    guard_ffi(|| {
        if out_layout.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(ml) =
            compute_linear_mip_layout(width0, height0, pixel_format, mip_levels, array_layers)
        else {
            return NM_V2_ERR_UNSUPPORTED;
        };
        unsafe {
            *out_layout = NmV2LinearMipLayout {
                width0: ml.width0,
                height0: ml.height0,
                mip_levels: ml.mip_levels,
                array_layers: ml.array_layers,
                cpp: ml.cpp,
                pitchalign_shift: ml.pitchalign_shift,
                level_offset: ml.level_offset,
                level_pitch: ml.level_pitch,
                level_size: ml.level_size,
                layer_size_bytes: ml.layer_size_bytes,
                total_bo_bytes: ml.total_bo_bytes,
            };
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_compute_tiled63_mip_layout(
    width0: u32,
    height0: u32,
    pixel_format: u16,
    mip_levels: u32,
    array_layers: u32,
    out_layout: *mut NmV2LinearMipLayout,
) -> i32 {
    guard_ffi(|| {
        if out_layout.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(ml) =
            compute_tiled63_mip_layout(width0, height0, pixel_format, mip_levels, array_layers)
        else {
            return NM_V2_ERR_UNSUPPORTED;
        };
        unsafe {
            *out_layout = NmV2LinearMipLayout {
                width0: ml.width0,
                height0: ml.height0,
                mip_levels: ml.mip_levels,
                array_layers: ml.array_layers,
                cpp: ml.cpp,
                pitchalign_shift: ml.pitchalign_shift,
                level_offset: ml.level_offset,
                level_pitch: ml.level_pitch,
                level_size: ml.level_size,
                layer_size_bytes: ml.layer_size_bytes,
                total_bo_bytes: ml.total_bo_bytes,
            };
        }
        NM_V2_OK
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NmV2UseResourceItem {
    pub token_id: u64,
    pub token_gen: u32,
    pub token_kind: u16,
    pub token_flags: u16,
    pub usage_flags: u32,
    pub reserved: u32,
}

#[inline]
fn decode_use_resource_mask(is_write: u32) -> u32 {
    let mut mask = if (is_write & 1) != 0 {
        ACCESS_READ | ACCESS_WRITE
    } else {
        ACCESS_READ
    };
    if (is_write & 0x100) != 0 {
        mask |= metal_plan::USE_RESOURCE_STAGE_VERTEX;
    }
    if (is_write & 0x200) != 0 {
        mask |= metal_plan::USE_RESOURCE_STAGE_FRAGMENT;
    }
    if (is_write & 0x400) != 0 {
        mask |= metal_plan::USE_RESOURCE_STAGE_COMPUTE;
    }
    if (is_write & 0x800) != 0 {
        mask |= metal_plan::USE_RESOURCE_LEASE_ONLY;
    }
    if (is_write & 0x1000) != 0 {
        mask |= metal_plan::USE_RESOURCE_STAGE_INDIRECT;
    }
    mask
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_use_resource(
    batch: *mut NmV2CommandBatch,
    res_id: u64,
    res_gen: u32,
    res_kind: u16,
    res_flags: u16,
    is_write: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || res_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let mask = decode_use_resource_mask(is_write);
        p.use_resource(token_from_raw(res_id, res_gen, res_kind, res_flags), mask);
        NM_V2_OK
    })
}

/// P1: Record N `useResource`/`useHeap` declarations in a single FFI call and a single `b.plan` lock.
///
/// # Safety
/// `batch` must be valid, and when `count > 0`, `items` must be valid for `count` contiguous reads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_batch_use_resources_batch(
    batch: *mut NmV2CommandBatch,
    items: *const NmV2UseResourceItem,
    count: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if count == 0 {
            return NM_V2_OK;
        }
        if items.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let slice = unsafe { core::slice::from_raw_parts(items, count as usize) };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        for it in slice {
            if it.token_id != 0 {
                let mask = decode_use_resource_mask(it.usage_flags);
                p.use_resource(
                    token_from_raw(it.token_id, it.token_gen, it.token_kind, it.token_flags),
                    mask,
                );
            }
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_compute_concurrent(
    batch: *mut NmV2CommandBatch,
    concurrent: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.set_compute_concurrent(concurrent != 0);
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_dispatch_compute_indirect(
    batch: *mut NmV2CommandBatch,
    ind_id: u64,
    ind_gen: u32,
    ind_kind: u16,
    ind_flags: u16,
    ind_offset: u64,
    lx: u32,
    ly: u32,
    lz: u32,
    num_wg_constid: u32,
    bound_token_ids: *const u64,
    bound_token_gens: *const u32,
    bound_token_kinds: *const u16,
    bound_offsets: *const u64,
    bound_slots: *const u32,
    bound_count: u32,
    push_consts: *const u8,
    push_const_bytes: u32,
) -> i32 {
    nm_v2_batch_dispatch_compute_indirect_ex(
        batch,
        ind_id,
        ind_gen,
        ind_kind,
        ind_flags,
        ind_offset,
        lx,
        ly,
        lz,
        num_wg_constid,
        bound_token_ids,
        bound_token_gens,
        bound_token_kinds,
        bound_offsets,
        bound_slots,
        bound_count,
        push_consts,
        push_const_bytes,
        0,
        0,
        0,
        0,
        0,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_dispatch_compute_indirect_ex(
    batch: *mut NmV2CommandBatch,
    ind_id: u64,
    ind_gen: u32,
    ind_kind: u16,
    ind_flags: u16,
    ind_offset: u64,
    lx: u32,
    ly: u32,
    lz: u32,
    num_wg_constid: u32,
    bound_token_ids: *const u64,
    bound_token_gens: *const u32,
    bound_token_kinds: *const u16,
    bound_offsets: *const u64,
    bound_slots: *const u32,
    bound_count: u32,
    push_consts: *const u8,
    push_const_bytes: u32,
    scratch_id: u64,
    scratch_gen: u32,
    scratch_kind: u16,
    scratch_flags: u16,
    scratch_offset: u64,
) -> i32 {
    nm_v2_batch_dispatch_compute_indirect_ex2(
        batch,
        ind_id,
        ind_gen,
        ind_kind,
        ind_flags,
        ind_offset,
        lx,
        ly,
        lz,
        num_wg_constid,
        bound_token_ids,
        bound_token_gens,
        bound_token_kinds,
        bound_offsets,
        bound_slots,
        std::ptr::null(),
        bound_count,
        push_consts,
        push_const_bytes,
        scratch_id,
        scratch_gen,
        scratch_kind,
        scratch_flags,
        scratch_offset,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_dispatch_compute_indirect_ex2(
    batch: *mut NmV2CommandBatch,
    ind_id: u64,
    ind_gen: u32,
    ind_kind: u16,
    ind_flags: u16,
    ind_offset: u64,
    lx: u32,
    ly: u32,
    lz: u32,
    num_wg_constid: u32,
    bound_token_ids: *const u64,
    bound_token_gens: *const u32,
    bound_token_kinds: *const u16,
    bound_offsets: *const u64,
    bound_slots: *const u32,
    bound_is_write: *const u8,
    bound_count: u32,
    push_consts: *const u8,
    push_const_bytes: u32,
    scratch_id: u64,
    scratch_gen: u32,
    scratch_kind: u16,
    scratch_flags: u16,
    scratch_offset: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || ind_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        // C2-P1: Reject non-zero counts paired with NULL pointers.
        if bound_count > 0
            && (bound_token_ids.is_null()
                || bound_token_gens.is_null()
                || bound_token_kinds.is_null())
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        if push_const_bytes > 0 && push_consts.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let mut ordered: Vec<(u32, NmResourceToken, u64, u32)> =
            Vec::with_capacity(bound_count as usize);
        let mut sorted = true;
        let mut prev_slot = 0u32;
        if bound_count > 0 {
            for i in 0..bound_count as usize {
                let id = unsafe { *bound_token_ids.add(i) };
                if id == 0 {
                    continue;
                }
                let generation = unsafe { *bound_token_gens.add(i) };
                let kind = unsafe { *bound_token_kinds.add(i) };
                let offset = if !bound_offsets.is_null() {
                    unsafe { *bound_offsets.add(i) }
                } else {
                    0
                };
                let slot = if !bound_slots.is_null() {
                    unsafe { *bound_slots.add(i) }
                } else {
                    i as u32
                };
                let access = if bound_is_write.is_null() || unsafe { *bound_is_write.add(i) } != 0 {
                    ACCESS_READ | ACCESS_WRITE
                } else {
                    ACCESS_READ
                };
                if !ordered.is_empty() && slot < prev_slot {
                    sorted = false;
                }
                prev_slot = slot;
                ordered.push((slot, token_from_raw(id, generation, kind, 0), offset, access));
            }
        }
        if !sorted {
            ordered.sort_by_key(|&(slot, _, _, _)| slot);
        }
        let bound: Vec<(NmResourceToken, u32)> = ordered
            .iter()
            .map(|&(_, tok, _, access)| (tok, access))
            .collect();
        let pc = if push_const_bytes > 0 {
            unsafe { core::slice::from_raw_parts(push_consts, push_const_bytes as usize).to_vec() }
        } else {
            Vec::new()
        };
        let scratch = if scratch_id != 0 {
            Some((
                token_from_raw(scratch_id, scratch_gen, scratch_kind, scratch_flags),
                scratch_offset,
            ))
        } else {
            None
        };
        match p.dispatch_compute_indirect_with_scratch(
            token_from_raw(ind_id, ind_gen, ind_kind, ind_flags),
            ind_offset,
            [lx, ly, lz],
            num_wg_constid,
            None,
            bound,
            pc,
            scratch,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_draw_primitives_indirect(
    batch: *mut NmV2CommandBatch,
    prim_type: u32,
    ind_id: u64,
    ind_gen: u32,
    ind_kind: u16,
    ind_flags: u16,
    ind_offset: u64,
    draw_count: u32,
    stride: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || ind_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(pt) = map_prim_type(prim_type) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.draw_primitives_indirect(
            pt,
            token_from_raw(ind_id, ind_gen, ind_kind, ind_flags),
            ind_offset,
            draw_count,
            stride,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_draw_indexed_primitives_indirect_ex(
    batch: *mut NmV2CommandBatch,
    prim_type: u32,
    idx_id: u64,
    idx_gen: u32,
    idx_kind: u16,
    idx_flags: u16,
    idx_offset: u64,
    index_type: u32,
    ind_id: u64,
    ind_gen: u32,
    ind_kind: u16,
    ind_flags: u16,
    ind_offset: u64,
    draw_count: u32,
    stride: u32,
    prim_restart_flags: u32,
    prim_restart_index: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || idx_id == 0 || ind_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(pt) = map_prim_type(prim_type) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let it = match index_type {
            0 => IndexType::UInt16,
            1 => IndexType::UInt32,
            _ => return NM_V2_ERR_INVALID_ARG,
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.draw_indexed_primitives_indirect_ex(
            pt,
            token_from_raw(idx_id, idx_gen, idx_kind, idx_flags),
            idx_offset,
            it,
            token_from_raw(ind_id, ind_gen, ind_kind, ind_flags),
            ind_offset,
            draw_count,
            stride,
            prim_restart_flags,
            prim_restart_index,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_draw_indexed_primitives_indirect(
    batch: *mut NmV2CommandBatch,
    prim_type: u32,
    idx_id: u64,
    idx_gen: u32,
    idx_kind: u16,
    idx_flags: u16,
    idx_offset: u64,
    index_type: u32,
    ind_id: u64,
    ind_gen: u32,
    ind_kind: u16,
    ind_flags: u16,
    ind_offset: u64,
    draw_count: u32,
    stride: u32,
) -> i32 {
    nm_v2_batch_draw_indexed_primitives_indirect_ex(
        batch,
        prim_type,
        idx_id,
        idx_gen,
        idx_kind,
        idx_flags,
        idx_offset,
        index_type,
        ind_id,
        ind_gen,
        ind_kind,
        ind_flags,
        ind_offset,
        draw_count,
        stride,
        0,
        0,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_blit_generate_mipmaps(
    batch: *mut NmV2CommandBatch,
    tex_id: u64,
    tex_gen: u32,
    tex_kind: u16,
    tex_flags: u16,
    mip_levels: u32,
    array_layers: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || tex_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.blit_generate_mipmaps(
            token_from_raw(tex_id, tex_gen, tex_kind, tex_flags),
            mip_levels,
            array_layers,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_signal_event(
    batch: *mut NmV2CommandBatch,
    ev_id: u64,
    ev_gen: u32,
    ev_kind: u16,
    ev_flags: u16,
    ev_offset: u64,
    value: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let ev_tok = if ev_id != 0 {
            Some(token_from_raw(ev_id, ev_gen, ev_kind, ev_flags))
        } else {
            None
        };
        match p.signal_event(ev_tok, ev_offset, value) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

/// Record a 64-bit GPU `CP_ALWAYS_ON_COUNTER` (19.2 MHz) sample into `dst` at `dst_offset`
/// (8-byte aligned) at this point of the batch. Used for opt-in real GPU command-buffer times.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_write_timestamp(
    batch: *mut NmV2CommandBatch,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_offset: u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || dst_id == 0 || (dst_offset & 7) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.write_timestamp(token_from_raw(dst_id, dst_gen, dst_kind, dst_flags), dst_offset);
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_wait_event(
    batch: *mut NmV2CommandBatch,
    ev_id: u64,
    ev_gen: u32,
    ev_kind: u16,
    ev_flags: u16,
    ev_offset: u64,
    value: u64,
    gpu_poll: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let ev_tok = if ev_id != 0 {
            Some(token_from_raw(ev_id, ev_gen, ev_kind, ev_flags))
        } else {
            None
        };
        match p.wait_event(ev_tok, ev_offset, value, gpu_poll != 0) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_fence_sync(
    batch: *mut NmV2CommandBatch,
    is_signal: u32,
) -> i32 {
    nm_v2_batch_fence_sync_scoped(batch, is_signal, 0, 0, 0)
}

/// Scoped `MTLFence` sync using the unified `resource_hints` bitmask
/// (bit 4 = `cs_scope_hint == 2`, bit 5 = `pure_tex_no_cche`, bit 6 = `INDIRECT_READ`,
/// bit 7 = `is_explicit_untracked`).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_fence_sync_scoped(
    batch: *mut NmV2CommandBatch,
    is_signal: u32,
    src_stages: u32,
    dst_stages: u32,
    res_hints: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.fence_sync_scoped(is_signal != 0, src_stages, dst_stages, res_hints);
        NM_V2_OK
    })
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct NmV2RenderPipelineExt2 {
    pub vs_pvtmem_va: u64,
    pub fs_pvtmem_va: u64,
    pub vs_pvtmem_size_per_item: u32,
    pub vs_pvtmem_total_size: u32,
    pub fs_pvtmem_size_per_item: u32,
    pub fs_pvtmem_total_size: u32,
    pub vs_driver_param_offset_vec4: u32,
    pub vs_driver_param_dwords: u32,
    pub clip_mask: u32,
    pub clip_dist_03_loc: u32,
    pub clip_dist_47_loc: u32,
    pub ext2_flags: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

const _: () = assert!(
    core::mem::size_of::<NmV2RenderPipelineExt2>()
        == core::mem::size_of::<NmRenderPipelineExt2Payload>()
);

impl NmV2RenderPipelineExt2 {
    fn to_schema(self) -> NmRenderPipelineExt2Payload {
        NmRenderPipelineExt2Payload {
            vs_pvtmem_va: self.vs_pvtmem_va,
            fs_pvtmem_va: self.fs_pvtmem_va,
            vs_pvtmem_size_per_item: self.vs_pvtmem_size_per_item,
            vs_pvtmem_total_size: self.vs_pvtmem_total_size,
            fs_pvtmem_size_per_item: self.fs_pvtmem_size_per_item,
            fs_pvtmem_total_size: self.fs_pvtmem_total_size,
            vs_driver_param_offset_vec4: self.vs_driver_param_offset_vec4,
            vs_driver_param_dwords: self.vs_driver_param_dwords,
            clip_mask: self.clip_mask,
            clip_dist_03_loc: self.clip_dist_03_loc,
            clip_dist_47_loc: self.clip_dist_47_loc,
            ext2_flags: self.ext2_flags,
            reserved0: self.reserved0,
            reserved1: self.reserved1,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_barrier(
    batch: *mut NmV2CommandBatch,
    flush_cache: u32,
    invalidate_cache: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let fb_fetch_only = flush_cache == 2;
        let cs_scope_hint: u8 = if flush_cache == 3 {
            1
        } else if flush_cache == 4 {
            2
        } else {
            0
        };
        p.explicit_barrier_scoped_hint(flush_cache != 0, invalidate_cache != 0, fb_fetch_only, cs_scope_hint);
        NM_V2_OK
    })
}

/// Scoped explicit barrier using the unified `resource_hints` bitmask
/// (bit 4 = `cs_scope_hint == 2`, bit 5 = `pure_tex_no_cche`, bit 6 = `INDIRECT_READ`,
/// bit 7 = `is_explicit_untracked`).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_barrier_scoped(
    batch: *mut NmV2CommandBatch,
    flush_cache: u32,
    invalidate_cache: u32,
    src_stages: u32,
    dst_stages: u32,
    res_hints: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        p.explicit_barrier_stages(
            flush_cache != 0,
            invalidate_cache != 0,
            src_stages,
            dst_stages,
            res_hints,
        );
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_bind_render_pipeline_mrt(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
) -> i32 {
    nm_v2_batch_bind_render_pipeline_full(batch, desc, mrt_ext, core::ptr::null())
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_bind_render_pipeline_full(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
) -> i32 {
    nm_v2_batch_bind_render_pipeline_full_ext2(
        batch,
        desc,
        mrt_ext,
        linkage_ext,
        core::ptr::null(),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
}

fn build_render_pipeline_args(
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
    ext2: *const NmV2RenderPipelineExt2,
    vs_pvt_id: u64,
    vs_pvt_gen: u32,
    vs_pvt_kind: u16,
    vs_pvt_flags: u16,
    fs_pvt_id: u64,
    fs_pvt_gen: u32,
    fs_pvt_kind: u16,
    fs_pvt_flags: u16,
) -> Result<
    (
        RenderPipelineState,
        Option<RenderPipelineMrtExt>,
        Option<NmRenderPipelineLinkageExtPayload>,
        Option<NmRenderPipelineExt2Payload>,
        PvtBos,
    ),
    i32,
> {
    if desc.is_null() {
        return Err(NM_V2_ERR_INVALID_ARG);
    }
    let d = unsafe { &*desc };
    if d.vs_token_id == 0 || d.fs_token_id == 0 {
        return Err(NM_V2_ERR_INVALID_ARG);
    }
    let pso = RenderPipelineState {
        vs_shader: token_from_raw(d.vs_token_id, d.vs_token_generation, d.vs_token_kind, d.vs_token_flags),
        vs_offset: d.vs_offset,
        vs_constlen_vec4s: d.vs_constlen_vec4s,
        vs_instrlen: d.vs_instrlen.max(1),
        vs_full_regs: d.vs_full_regs,
        vs_half_regs: d.vs_half_regs,
        vs_branchstack: d.vs_branchstack,
        vs_flags: d.vs_flags,
        fs_shader: token_from_raw(d.fs_token_id, d.fs_token_generation, d.fs_token_kind, d.fs_token_flags),
        fs_offset: d.fs_offset,
        fs_constlen_vec4s: d.fs_constlen_vec4s,
        fs_instrlen: d.fs_instrlen.max(1),
        fs_full_regs: d.fs_full_regs,
        fs_half_regs: d.fs_half_regs,
        fs_branchstack: d.fs_branchstack,
        fs_flags: d.fs_flags,
        vpc_stride: d.vpc_stride.max(4),
        pos_loc: d.pos_loc,
        psize_loc: d.psize_loc,
        num_nonpos_var: d.num_nonpos_var,
        vs_out_count: d.vs_out_count.max(1),
        vfd_vertex_regid: d.vfd_vertex_regid,
        vfd_instance_regid: d.vfd_instance_regid,
        ps_ij_persp_pixel_regid: d.ps_ij_persp_pixel_regid,
        vs_out_reg: d.vs_out_reg,
        vs_vpc_dst: d.vs_vpc_dst,
        cull_mode: map_cull_mode(d.cull_mode),
        front_facing_cw: d.front_facing_cw != 0,
        sample_count: d.sample_count.max(1),
        color_write_mask: d.color_write_mask & 0xF,
        blend_enable: d.blend_enable != 0,
        src_rgb_factor: map_blend_factor(d.src_rgb_factor),
        dst_rgb_factor: map_blend_factor(d.dst_rgb_factor),
        rgb_blend_op: map_blend_op(d.rgb_blend_op),
        src_alpha_factor: map_blend_factor(d.src_alpha_factor),
        dst_alpha_factor: map_blend_factor(d.dst_alpha_factor),
        alpha_blend_op: map_blend_op(d.alpha_blend_op),
        mrt0_format: d.mrt0_format as u16,
        ps_output_regid: d.ps_output_regid,
        ps_sysval_regs: d.ps_sysval_regs,
    };
    let ext = if !mrt_ext.is_null() {
        let e = unsafe { &*mrt_ext };
        if e.mrt_count > 8 {
            return Err(NM_V2_ERR_INVALID_ARG);
        }
        let mut mrts = [RenderPipelineMrtState::default(); 8];
        for (i, m) in e.mrts.iter().enumerate() {
            mrts[i] = RenderPipelineMrtState {
                pixel_format: m.pixel_format,
                color_write_mask: m.color_write_mask & 0xF,
                blend_enable: m.blend_enable != 0,
                src_rgb_factor: map_blend_factor(u32::from(m.src_rgb_factor)),
                dst_rgb_factor: map_blend_factor(u32::from(m.dst_rgb_factor)),
                rgb_blend_op: map_blend_op(u32::from(m.rgb_blend_op)),
                src_alpha_factor: map_blend_factor(u32::from(m.src_alpha_factor)),
                dst_alpha_factor: map_blend_factor(u32::from(m.dst_alpha_factor)),
                alpha_blend_op: map_blend_op(u32::from(m.alpha_blend_op)),
                ps_output_regid: m.ps_output_regid,
                ps_output_half: m.ps_output_half != 0,
            };
        }
        Some(RenderPipelineMrtExt {
            mrt_count: e.mrt_count,
            fs_depth_regid: e.fs_depth_regid,
            fs_smask_regid: e.fs_smask_regid,
            flags: e.flags,
            mrts,
        })
    } else {
        None
    };
    let link = if !linkage_ext.is_null() {
        let l = unsafe { *linkage_ext };
        if l.sp_out_reg_count > 16 || l.sp_vpc_dst_count > 8 || l.fs_fragcoord_compmask > 0xF {
            return Err(NM_V2_ERR_INVALID_ARG);
        }
        Some(l.to_schema())
    } else {
        None
    };
    let ext2_opt = if !ext2.is_null() {
        let e2 = unsafe { *ext2 };
        Some(e2.to_schema())
    } else {
        None
    };
    let mut ext2_bos = PvtBos::default();
    if vs_pvt_id != 0 {
        ext2_bos.push(token_from_raw(vs_pvt_id, vs_pvt_gen, vs_pvt_kind, vs_pvt_flags));
    }
    if fs_pvt_id != 0 && (fs_pvt_id != vs_pvt_id || fs_pvt_gen != vs_pvt_gen) {
        ext2_bos.push(token_from_raw(fs_pvt_id, fs_pvt_gen, fs_pvt_kind, fs_pvt_flags));
    }
    Ok((pso, ext, link, ext2_opt, ext2_bos))
}

/// The (at most four) VS/FS private-memory & binning BOs of a render pipeline bind, without a heap list.
#[derive(Clone, Copy)]
struct PvtBos {
    toks: [NmResourceToken; 4],
    len: usize,
}

impl Default for PvtBos {
    fn default() -> Self {
        let none = token_from_raw(0, 0, 0, 0);
        Self { toks: [none; 4], len: 0 }
    }
}

impl PvtBos {
    fn push(&mut self, tok: NmResourceToken) {
        if self.len < self.toks.len() {
            self.toks[self.len] = tok;
            self.len += 1;
        }
    }

    fn as_slice(&self) -> &[NmResourceToken] {
        &self.toks[..self.len]
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_bind_render_pipeline_full_ext2(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
    ext2: *const NmV2RenderPipelineExt2,
    vs_pvt_id: u64,
    vs_pvt_gen: u32,
    vs_pvt_kind: u16,
    vs_pvt_flags: u16,
    fs_pvt_id: u64,
    fs_pvt_gen: u32,
    fs_pvt_kind: u16,
    fs_pvt_flags: u16,
    fill_mode: u32,
) -> i32 {
    nm_v2_batch_bind_render_pipeline_full_ext2_sds(
        batch,
        desc,
        mrt_ext,
        linkage_ext,
        ext2,
        vs_pvt_id,
        vs_pvt_gen,
        vs_pvt_kind,
        vs_pvt_flags,
        fs_pvt_id,
        fs_pvt_gen,
        fs_pvt_kind,
        fs_pvt_flags,
        fill_mode,
        0,
        0,
        0,
        0,
        0,
        0,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_bind_render_pipeline_full_ext2_sds(
    batch: *mut NmV2CommandBatch,
    desc: *const NmV2RenderPipelineDesc,
    mrt_ext: *const NmV2RenderPipelineMrtExt,
    linkage_ext: *const NmV2RenderPipelineLinkageExt,
    ext2: *const NmV2RenderPipelineExt2,
    vs_pvt_id: u64,
    vs_pvt_gen: u32,
    vs_pvt_kind: u16,
    vs_pvt_flags: u16,
    fs_pvt_id: u64,
    fs_pvt_gen: u32,
    fs_pvt_kind: u16,
    fs_pvt_flags: u16,
    fill_mode: u32,
    sds_va: u64,
    sds_dwords: u32,
    sds_bo_id: u64,
    sds_bo_gen: u32,
    sds_bo_kind: u16,
    sds_bo_flags: u16,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let (pso, ext, link, ext2_opt, ext2_bos) = match build_render_pipeline_args(
            desc,
            mrt_ext,
            linkage_ext,
            ext2,
            vs_pvt_id,
            vs_pvt_gen,
            vs_pvt_kind,
            vs_pvt_flags,
            fs_pvt_id,
            fs_pvt_gen,
            fs_pvt_kind,
            fs_pvt_flags,
        ) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let sds_bo = if sds_bo_id != 0 {
            Some(token_from_raw(sds_bo_id, sds_bo_gen, sds_bo_kind, sds_bo_flags))
        } else {
            None
        };
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.bind_render_pipeline_sds_slice(
            pso,
            ext,
            link,
            ext2_opt,
            ext2_bos.as_slice(),
            fill_mode,
            sds_va,
            sds_dwords,
            sds_bo,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

pub const NM_V2_DRAW_BUNDLE_BIND_PIPELINE: u32 = 1 << 0;
pub const NM_V2_DRAW_BUNDLE_FS_PREFETCH: u32 = 1 << 1;
pub const NM_V2_DRAW_BUNDLE_VIEWPORTS: u32 = 1 << 2;
pub const NM_V2_DRAW_BUNDLE_BLEND_COLOR: u32 = 1 << 3;
pub const NM_V2_DRAW_BUNDLE_DEPTH_BIAS: u32 = 1 << 4;
pub const NM_V2_DRAW_BUNDLE_DEPTH_STENCIL: u32 = 1 << 5;
pub const NM_V2_DRAW_BUNDLE_BINDLESS_0: u32 = 1 << 6;
pub const NM_V2_DRAW_BUNDLE_BINDLESS_1: u32 = 1 << 7;
pub const NM_V2_DRAW_BUNDLE_VS_UBO: u32 = 1 << 8;
pub const NM_V2_DRAW_BUNDLE_FS_UBO: u32 = 1 << 9;
pub const NM_V2_DRAW_BUNDLE_VS_CONSTS: u32 = 1 << 10;
pub const NM_V2_DRAW_BUNDLE_FS_CONSTS: u32 = 1 << 11;
pub const NM_V2_DRAW_BUNDLE_VERTEX_BUFFERS: u32 = 1 << 12;
pub const NM_V2_DRAW_BUNDLE_FB_FETCH_BARRIER: u32 = 1 << 13;
pub const NM_V2_DRAW_BUNDLE_DRAW_DIRECT: u32 = 1 << 14;
pub const NM_V2_DRAW_BUNDLE_DRAW_INDEXED: u32 = 1 << 15;
pub const NM_V2_DRAW_BUNDLE_VS_CONSTS_INDIRECT: u32 = 1 << 16;
pub const NM_V2_DRAW_BUNDLE_FS_CONSTS_INDIRECT: u32 = 1 << 17;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NmV2ShaderUboBinding {
    pub stage: u32,
    pub ubo_idx: u32,
    pub buf_id: u64,
    pub buf_gen: u32,
    pub buf_kind: u16,
    pub buf_flags: u16,
    pub offset: u64,
    pub size_bytes: u64,
    pub patch_id: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NmV2ShaderUboPatch {
    pub patch_id: u32,
    pub buf_gen: u32,
    pub buf_id: u64,
    pub buf_kind: u16,
    pub buf_flags: u16,
    pub _pad: u32,
    pub offset: u64,
    pub size_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NmV2BindlessBundleSlot {
    pub slot: u32,
    pub ref_count: u32,
    pub pool_id: u64,
    pub pool_gen: u32,
    pub pool_kind: u16,
    pub pool_flags: u16,
    pub pool_offset: u64,
    pub pool_slice_bytes: u64,
    pub ref_ids: *const u64,
    pub ref_gens: *const u32,
    pub ref_kinds: *const u16,
    pub ref_flags: *const u16,
    pub ref_is_write: *const u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NmV2DrawBundle {
    pub flags: u32,
    pub fill_mode: u32,
    // Pipeline + optional SDS
    pub pipe_desc: *const NmV2RenderPipelineDesc,
    pub mrt_ext: *const NmV2RenderPipelineMrtExt,
    pub linkage_ext: *const NmV2RenderPipelineLinkageExt,
    pub ext2: *const NmV2RenderPipelineExt2,
    pub vs_pvt_id: u64,
    pub vs_pvt_gen: u32,
    pub vs_pvt_kind: u16,
    pub vs_pvt_flags: u16,
    pub fs_pvt_id: u64,
    pub fs_pvt_gen: u32,
    pub fs_pvt_kind: u16,
    pub fs_pvt_flags: u16,
    pub sds_va: u64,
    pub sds_dwords: u32,
    pub bin_sds_dwords: u32,
    pub sds_bo_id: u64,
    pub sds_bo_gen: u32,
    pub sds_bo_kind: u16,
    pub sds_bo_flags: u16,
    // FS prefetch
    pub fs_prefetch: *const NmV2FsPrefetchDesc,
    // Viewports & scissors (1..16)
    pub viewports: *const NmV2ViewportScissorEntry,
    pub viewport_count: u32,
    // Depth bias
    pub depth_clip_clamp: u32,
    pub depth_bias: f32,
    pub depth_slope_scale: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_flags: u32,
    // Blend color
    pub blend_color: [f32; 4],
    // Depth-stencil
    pub depth_test_enable: u32,
    pub depth_write_enable: u32,
    pub depth_compare_func: u32,
    pub stencil_enable: u32,
    pub stencil_front_word: u32,
    pub stencil_back_word: u32,
    pub stencil_front_read_mask: u8,
    pub stencil_back_read_mask: u8,
    pub stencil_front_write_mask: u8,
    pub stencil_back_write_mask: u8,
    pub stencil_front_ref: u8,
    pub stencil_back_ref: u8,
    pub _pad_ds: [u8; 2],
    // Graphics bindless slots (up to 2: set 0 + set 1)
    pub bindless: [NmV2BindlessBundleSlot; 2],
    // Embedded VS / FS constant UBOs
    pub vs_ubo_idx: u32,
    pub fs_ubo_idx: u32,
    pub vs_ubo_id: u64,
    pub vs_ubo_gen: u32,
    pub vs_ubo_kind: u16,
    pub vs_ubo_flags: u16,
    pub vs_ubo_offset: u64,
    pub vs_ubo_size: u64,
    pub fs_ubo_id: u64,
    pub fs_ubo_gen: u32,
    pub fs_ubo_kind: u16,
    pub fs_ubo_flags: u16,
    pub fs_ubo_offset: u64,
    pub fs_ubo_size: u64,
    // Immediate VS / FS constants
    pub vs_consts_dst_off_vec4s: u32,
    pub vs_consts_byte_len: u32,
    pub vs_consts_data: *const u8,
    pub fs_consts_dst_off_vec4s: u32,
    pub fs_consts_byte_len: u32,
    pub fs_consts_data: *const u8,
    // Vertex buffers
    pub vertex_bindings: *const NmV2VertexBindingDesc,
    pub vertex_binding_sizes: *const u64,
    pub vertex_attrs: *const NmV2VertexAttrDesc,
    pub vertex_binding_count: u32,
    pub vertex_attr_count: u32,
    // Optional direct or indexed draw
    pub draw_prim_type: u32,
    pub draw_vertex_start: u32,
    pub draw_count: u32,
    pub draw_instance_count: u32,
    pub draw_base_instance: u32,
    pub draw_vertex_offset: i32,
    pub draw_index_type: u32,
    pub draw_idx_id: u64,
    pub draw_idx_gen: u32,
    pub draw_idx_kind: u16,
    pub draw_idx_flags: u16,
    pub draw_idx_offset: u64,
    pub draw_prim_restart_flags: u32,
    pub draw_prim_restart_index: u32,
    // Indirect VS / FS immediate constants (SS6_INDIRECT)
    pub vs_consts_bo_id: u64,
    pub vs_consts_bo_gen: u32,
    pub vs_consts_bo_kind: u16,
    pub vs_consts_bo_flags: u16,
    pub vs_consts_bo_offset: u64,
    pub vs_consts_num_vec4s: u32,
    pub _pad_vs_consts_ind: u32,
    pub fs_consts_bo_id: u64,
    pub fs_consts_bo_gen: u32,
    pub fs_consts_bo_kind: u16,
    pub fs_consts_bo_flags: u16,
    pub fs_consts_bo_offset: u64,
    pub fs_consts_num_vec4s: u32,
    pub _pad_fs_consts_ind: u32,
    // Optional position-only VSC binning VS override
    pub binning_sds_va: u64,
    pub binning_sds_dwords: u32,
    pub binning_vs_dp_offset: u32,
    pub binning_vs_dp_dwords: u32,
    pub binning_vfd_attr_count: u32,
    pub binning_vfd_dst_regid: *const u16,
    pub binning_vs_id: u64,
    pub binning_vs_gen: u32,
    pub binning_vs_kind: u16,
    pub binning_vs_flags: u16,
    pub binning_sds_bo_id: u64,
    pub binning_sds_bo_gen: u32,
    pub binning_sds_bo_kind: u16,
    pub binning_sds_bo_flags: u16,
    pub extra_ubos: *const NmV2ShaderUboBinding,
    pub extra_ubo_count: u32,
    pub _pad_extra_ubos: u32,
    // v448: Optional pre-built immutable Rust PSO handle (eliminates per-draw build_render_pipeline_args + 720B memmove)
    pub cached_pso: *const NmV2CachedRenderPipeline,
    pub cached_cull_mode: u32,
    pub cached_front_facing_cw: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_cached_render_pipeline_create(
    template_bnd: *const NmV2DrawBundle,
) -> *mut NmV2CachedRenderPipeline {
    if template_bnd.is_null() {
        return core::ptr::null_mut();
    }
    let bnd = unsafe { &*template_bnd };
    let Ok((pso, mrt_ext, linkage_ext, ext2, mut ext2_bos)) = build_render_pipeline_args(
        bnd.pipe_desc,
        bnd.mrt_ext,
        bnd.linkage_ext,
        bnd.ext2,
        bnd.vs_pvt_id,
        bnd.vs_pvt_gen,
        bnd.vs_pvt_kind,
        bnd.vs_pvt_flags,
        bnd.fs_pvt_id,
        bnd.fs_pvt_gen,
        bnd.fs_pvt_kind,
        bnd.fs_pvt_flags,
    ) else {
        return core::ptr::null_mut();
    };
    if (bnd.sds_va != 0 || bnd.sds_dwords != 0)
        && (bnd.sds_va == 0
            || (bnd.sds_va & 0xF) != 0
            || bnd.sds_dwords == 0
            || bnd.sds_dwords > 0xFFFF)
    {
        return core::ptr::null_mut();
    }
    if bnd.bin_sds_dwords > 0xFFFF || (bnd.bin_sds_dwords != 0 && bnd.sds_va == 0) {
        return core::ptr::null_mut();
    }
    let sds_bo = if bnd.sds_bo_id != 0 {
        Some(token_from_raw(
            bnd.sds_bo_id,
            bnd.sds_bo_gen,
            bnd.sds_bo_kind,
            bnd.sds_bo_flags,
        ))
    } else {
        None
    };
    let binning_ext = if bnd.binning_sds_va != 0 && bnd.binning_sds_dwords > 0 {
        if bnd.binning_vs_id != 0 {
            ext2_bos.push(token_from_raw(
                bnd.binning_vs_id,
                bnd.binning_vs_gen,
                bnd.binning_vs_kind,
                bnd.binning_vs_flags,
            ));
        }
        if bnd.binning_sds_bo_id != 0 && bnd.binning_sds_bo_id != bnd.sds_bo_id {
            ext2_bos.push(token_from_raw(
                bnd.binning_sds_bo_id,
                bnd.binning_sds_bo_gen,
                bnd.binning_sds_bo_kind,
                bnd.binning_sds_bo_flags,
            ));
        }
        let mut vfd_dst = [0x00FCu16; 16];
        let cnt = (bnd.binning_vfd_attr_count as usize).min(16);
        if cnt > 0 && !bnd.binning_vfd_dst_regid.is_null() {
            let s = unsafe { core::slice::from_raw_parts(bnd.binning_vfd_dst_regid, cnt) };
            vfd_dst[..cnt].copy_from_slice(s);
        }
        Some(native_metal_schema::NmRenderPipelineBinningExtPayload {
            binning_sds_va: bnd.binning_sds_va,
            binning_sds_dwords: bnd.binning_sds_dwords,
            binning_vs_dp_offset: bnd.binning_vs_dp_offset,
            binning_vs_dp_dwords: bnd.binning_vs_dp_dwords,
            binning_vfd_attr_count: cnt as u32,
            binning_vfd_dst_regid: vfd_dst,
        })
    } else {
        None
    };
    let prebuilt = Arc::new(metal_plan::PrebuiltRenderPipeline {
        pso,
        mrt_ext,
        linkage_ext,
        ext2,
        binning_ext,
        ext2_bos: ext2_bos.as_slice().to_vec(),
        sds_va: bnd.sds_va,
        sds_dwords: bnd.sds_dwords,
        bin_sds_dwords: bnd.bin_sds_dwords,
        sds_bo,
    });
    Box::into_raw(Box::new(NmV2CachedRenderPipeline { inner: prebuilt }))
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_cached_render_pipeline_destroy(pso: *mut NmV2CachedRenderPipeline) {
    if !pso.is_null() {
        unsafe {
            drop(Box::from_raw(pso));
        }
    }
}

/// Bindless table references passed across the FFI as parallel arrays (validated, borrowed for
/// the duration of the call).
#[derive(Clone, Copy)]
struct BindlessRefs<'a> {
    ids: &'a [u64],
    gens: &'a [u32],
    kinds: &'a [u16],
    flags: &'a [u16],
    writes: Option<&'a [u8]>,
}

impl<'a> BindlessRefs<'a> {
    /// Validates the arrays (`count <= MAX_BINDLESS_REFS`, non-null when `count > 0`).
    fn from_raw(
        ids: *const u64,
        gens: *const u32,
        kinds: *const u16,
        flags: *const u16,
        is_write: *const u8,
        count: u32,
    ) -> Result<Self, i32> {
        if count > MAX_BINDLESS_REFS {
            return Err(NM_V2_ERR_INVALID_ARG);
        }
        if count == 0 {
            return Ok(Self { ids: &[], gens: &[], kinds: &[], flags: &[], writes: None });
        }
        if ids.is_null() || gens.is_null() || kinds.is_null() || flags.is_null() {
            return Err(NM_V2_ERR_INVALID_ARG);
        }
        let n = count as usize;
        Ok(unsafe {
            Self {
                ids: std::slice::from_raw_parts(ids, n),
                gens: std::slice::from_raw_parts(gens, n),
                kinds: std::slice::from_raw_parts(kinds, n),
                flags: std::slice::from_raw_parts(flags, n),
                writes: if is_write.is_null() {
                    None
                } else {
                    Some(std::slice::from_raw_parts(is_write, n))
                },
            }
        })
    }

    /// The referenced resources with their access masks, skipping null (id 0) entries.
    fn iter(self) -> impl Iterator<Item = (NmResourceToken, u32)> + 'a {
        (0..self.ids.len()).filter(move |&i| self.ids[i] != 0).map(move |i| {
            let access = if self.writes.is_some_and(|w| w[i] != 0) {
                ACCESS_READ | ACCESS_WRITE
            } else {
                ACCESS_READ
            };
            (
                token_from_raw(self.ids[i], self.gens[i], self.kinds[i], self.flags[i]),
                access,
            )
        })
    }
}

fn parse_bindless_slot(
    slot: &NmV2BindlessBundleSlot,
) -> Result<(u32, NmResourceToken, u64, u64, BindlessRefs<'_>), i32> {
    if slot.pool_id == 0 {
        return Err(NM_V2_ERR_INVALID_ARG);
    }
    let refs = BindlessRefs::from_raw(
        slot.ref_ids,
        slot.ref_gens,
        slot.ref_kinds,
        slot.ref_flags,
        slot.ref_is_write,
        slot.ref_count,
    )?;
    Ok((
        slot.slot,
        token_from_raw(slot.pool_id, slot.pool_gen, slot.pool_kind, slot.pool_flags),
        slot.pool_offset,
        slot.pool_slice_bytes,
        refs,
    ))
}

/// Collapses all per-draw state updates + draw call into a single FFI boundary & `CommandPlan`
/// lock acquisition (`nm04a` Pillar 4), producing a byte-identical `CommandBatch` to unbundled calls.
pub const NM_V2_COMPUTE_BUNDLE_BINDLESS: u32 = 1 << 0;
pub const NM_V2_COMPUTE_BUNDLE_CONSTS_UBO: u32 = 1 << 1;
pub const NM_V2_COMPUTE_BUNDLE_IMM_CONSTS: u32 = 1 << 2;
pub const NM_V2_COMPUTE_BUNDLE_DP_CONSTS: u32 = 1 << 3;
pub const NM_V2_COMPUTE_BUNDLE_DISPATCH: u32 = 1 << 4;
pub const NM_V2_COMPUTE_BUNDLE_DISPATCH_INDIRECT: u32 = 1 << 5;
pub const NM_V2_COMPUTE_BUNDLE_TIER2: u32 = 1 << 6;

#[repr(C)]
pub struct NmV2ComputeBundle {
    pub flags: u32,
    pub bl_slot: u32,
    pub bl_pool_id: u64,
    pub bl_pool_gen: u32,
    pub bl_pool_kind: u16,
    pub bl_pool_flags: u16,
    pub bl_offset: u64,
    pub bl_slice_bytes: u64,
    pub bl_ref_ids: *const u64,
    pub bl_ref_gens: *const u32,
    pub bl_ref_kinds: *const u16,
    pub bl_ref_flags: *const u16,
    pub bl_ref_writes: *const u8,
    pub bl_ref_count: u32,
    pub ubo_idx: u32,
    pub ubo_id: u64,
    pub ubo_gen: u32,
    pub ubo_kind: u16,
    pub ubo_flags: u16,
    pub ubo_offset: u64,
    pub ubo_size: u64,
    pub imm_dst_off_vec4s: u32,
    pub imm_byte_len: u32,
    pub imm_data: *const u8,
    pub dp_dst_off_vec4s: u32,
    pub dp_byte_len: u32,
    pub dp_data: *const u8,
    pub gx: u32,
    pub gy: u32,
    pub gz: u32,
    pub lx: u32,
    pub ly: u32,
    pub lz: u32,
    pub last_lx: u32,
    pub last_ly: u32,
    pub last_lz: u32,
    pub bound_ids: *const u64,
    pub bound_gens: *const u32,
    pub bound_kinds: *const u16,
    pub bound_offsets: *const u64,
    pub bound_slots: *const u32,
    pub bound_is_write: *const u8,
    pub bound_count: u32,
    pub push_const_bytes: u32,
    pub push_consts: *const u8,
    pub ind_id: u64,
    pub ind_gen: u32,
    pub ind_kind: u16,
    pub ind_flags: u16,
    pub ind_offset: u64,
    pub ind_num_wg_constid: u32,
    pub _pad_ind: u32,
    pub scratch_id: u64,
    pub scratch_gen: u32,
    pub scratch_kind: u16,
    pub scratch_flags: u16,
    pub scratch_offset: u64,
    pub tier2_tex_id: u64,
    pub tier2_tex_gen: u32,
    pub tier2_tex_kind: u16,
    pub tier2_tex_flags: u16,
    pub tier2_smp_id: u64,
    pub tier2_smp_gen: u32,
    pub tier2_smp_kind: u16,
    pub tier2_smp_flags: u16,
}

/// R15-2: Commit a compute dispatch and its preceding bindless/UBO/constants ops in a single FFI
/// call and a single `b.plan` lock acquisition (mirroring `nm_v2_batch_commit_draw_bundle`).
///
/// # Safety
/// `batch` and `bundle` must be valid non-null pointers, and every pointer/count pair enabled by
/// `bundle.flags` must point to valid readable memory for its declared length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_batch_commit_compute_bundle(
    batch: *mut NmV2CommandBatch,
    bundle: *const NmV2ComputeBundle,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || bundle.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let bnd = unsafe { &*bundle };
        let f = bnd.flags;
        if f == 0 {
            return NM_V2_OK;
        }
        // Pre-validate all pointer/length pairs BEFORE acquiring `b.plan` lock.
        if (f & NM_V2_COMPUTE_BUNDLE_BINDLESS) != 0 {
            if bnd.bl_pool_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            if bnd.bl_ref_count > 0
                && (bnd.bl_ref_ids.is_null()
                    || bnd.bl_ref_gens.is_null()
                    || bnd.bl_ref_kinds.is_null()
                    || bnd.bl_ref_flags.is_null()
                    || bnd.bl_ref_writes.is_null())
            {
                return NM_V2_ERR_INVALID_ARG;
            }
        }
        if (f & NM_V2_COMPUTE_BUNDLE_CONSTS_UBO) != 0 && (bnd.ubo_id == 0 || bnd.ubo_size == 0) {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_COMPUTE_BUNDLE_IMM_CONSTS) != 0 && (bnd.imm_byte_len == 0 || bnd.imm_data.is_null()) {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_COMPUTE_BUNDLE_DP_CONSTS) != 0 && (bnd.dp_byte_len == 0 || bnd.dp_data.is_null()) {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_COMPUTE_BUNDLE_DISPATCH) != 0 && (f & NM_V2_COMPUTE_BUNDLE_DISPATCH_INDIRECT) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_COMPUTE_BUNDLE_DISPATCH) != 0 {
            if (bnd.last_lx != 0 && bnd.last_lx > bnd.lx)
                || (bnd.last_ly != 0 && bnd.last_ly > bnd.ly)
                || (bnd.last_lz != 0 && bnd.last_lz > bnd.lz)
            {
                return NM_V2_ERR_INVALID_ARG;
            }
            if bnd.bound_count > 0
                && (bnd.bound_ids.is_null()
                    || bnd.bound_gens.is_null()
                    || bnd.bound_kinds.is_null())
            {
                return NM_V2_ERR_INVALID_ARG;
            }
            if bnd.push_const_bytes > 0 && bnd.push_consts.is_null() {
                return NM_V2_ERR_INVALID_ARG;
            }
        }
        if (f & NM_V2_COMPUTE_BUNDLE_DISPATCH_INDIRECT) != 0 {
            if bnd.ind_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            if bnd.bound_count > 0
                && (bnd.bound_ids.is_null()
                    || bnd.bound_gens.is_null()
                    || bnd.bound_kinds.is_null())
            {
                return NM_V2_ERR_INVALID_ARG;
            }
            if bnd.push_const_bytes > 0 && bnd.push_consts.is_null() {
                return NM_V2_ERR_INVALID_ARG;
            }
        }

        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let res: Result<(), metal_plan::PlanError> = p.run_transactional(|p| {
            if (f & NM_V2_COMPUTE_BUNDLE_BINDLESS) != 0 {
                let pool_tok = token_from_raw(
                    bnd.bl_pool_id,
                    bnd.bl_pool_gen,
                    bnd.bl_pool_kind,
                    bnd.bl_pool_flags,
                );
                let n = bnd.bl_ref_count as usize;
                let ids = if n > 0 { unsafe { core::slice::from_raw_parts(bnd.bl_ref_ids, n) } } else { &[] };
                let gens = if n > 0 { unsafe { core::slice::from_raw_parts(bnd.bl_ref_gens, n) } } else { &[] };
                let kinds = if n > 0 { unsafe { core::slice::from_raw_parts(bnd.bl_ref_kinds, n) } } else { &[] };
                let flags = if n > 0 { unsafe { core::slice::from_raw_parts(bnd.bl_ref_flags, n) } } else { &[] };
                let writes = if n > 0 { unsafe { core::slice::from_raw_parts(bnd.bl_ref_writes, n) } } else { &[] };
                let iter = (0..n).map(|i| {
                    let acc = if writes[i] != 0 {
                        metal_plan::ACCESS_READ | metal_plan::ACCESS_WRITE
                    } else {
                        metal_plan::ACCESS_READ
                    };
                    (token_from_raw(ids[i], gens[i], kinds[i], flags[i]), acc)
                });
                p.set_compute_bindless_at_iter(
                    bnd.bl_slot,
                    pool_tok,
                    bnd.bl_offset,
                    bnd.bl_slice_bytes,
                    iter,
                )?;
            }
            if (f & NM_V2_COMPUTE_BUNDLE_TIER2) != 0 {
                if bnd.tier2_tex_id != 0 {
                    let tok = token_from_raw(
                        bnd.tier2_tex_id,
                        bnd.tier2_tex_gen,
                        bnd.tier2_tex_kind,
                        bnd.tier2_tex_flags,
                    );
                    let _ = p.set_compute_bindless(2u32, tok);
                }
                if bnd.tier2_smp_id != 0 {
                    let tok = token_from_raw(
                        bnd.tier2_smp_id,
                        bnd.tier2_smp_gen,
                        bnd.tier2_smp_kind,
                        bnd.tier2_smp_flags,
                    );
                    let _ = p.set_compute_bindless(3u32, tok);
                }
            }
            if (f & NM_V2_COMPUTE_BUNDLE_CONSTS_UBO) != 0 {
                let ubo_tok = token_from_raw(bnd.ubo_id, bnd.ubo_gen, bnd.ubo_kind, bnd.ubo_flags);
                p.set_shader_ubo(5u32, bnd.ubo_idx, ubo_tok, bnd.ubo_offset, bnd.ubo_size)?;
            }
            if (f & NM_V2_COMPUTE_BUNDLE_IMM_CONSTS) != 0 {
                let bytes = unsafe { core::slice::from_raw_parts(bnd.imm_data, bnd.imm_byte_len as usize) };
                p.set_graphics_constants_slice(5u32, bnd.imm_dst_off_vec4s, bytes)?;
            }
            if (f & NM_V2_COMPUTE_BUNDLE_DP_CONSTS) != 0 {
                let bytes = unsafe { core::slice::from_raw_parts(bnd.dp_data, bnd.dp_byte_len as usize) };
                p.set_graphics_constants_slice(5u32, bnd.dp_dst_off_vec4s, bytes)?;
            }
            if (f & NM_V2_COMPUTE_BUNDLE_DISPATCH_INDIRECT) != 0 {
                let n = bnd.bound_count as usize;
                let mut bound: Vec<(NmResourceToken, u32)> = Vec::with_capacity(n);
                if n > 0 {
                    let mut ordered: Vec<(u32, NmResourceToken, u32)> = Vec::with_capacity(n);
                    let mut sorted = true;
                    let mut prev_slot = 0u32;
                    for i in 0..n {
                        let id = unsafe { *bnd.bound_ids.add(i) };
                        if id == 0 {
                            continue;
                        }
                        let generation = unsafe { *bnd.bound_gens.add(i) };
                        let kind = unsafe { *bnd.bound_kinds.add(i) };
                        let slot = if !bnd.bound_slots.is_null() {
                            unsafe { *bnd.bound_slots.add(i) }
                        } else {
                            i as u32
                        };
                        let access = if bnd.bound_is_write.is_null() || unsafe { *bnd.bound_is_write.add(i) } != 0 {
                            ACCESS_READ | ACCESS_WRITE
                        } else {
                            ACCESS_READ
                        };
                        if !ordered.is_empty() && slot < prev_slot {
                            sorted = false;
                        }
                        prev_slot = slot;
                        ordered.push((slot, token_from_raw(id, generation, kind, 0), access));
                    }
                    if !sorted {
                        ordered.sort_by_key(|&(slot, _, _)| slot);
                    }
                    bound.extend(ordered.into_iter().map(|(_, tok, acc)| (tok, acc)));
                }
                let pc = if bnd.push_const_bytes > 0 {
                    unsafe { core::slice::from_raw_parts(bnd.push_consts, bnd.push_const_bytes as usize).to_vec() }
                } else {
                    Vec::new()
                };
                let scratch = if bnd.scratch_id != 0 {
                    Some((
                        token_from_raw(bnd.scratch_id, bnd.scratch_gen, bnd.scratch_kind, bnd.scratch_flags),
                        bnd.scratch_offset,
                    ))
                } else {
                    None
                };
                p.dispatch_compute_indirect_with_scratch(
                    token_from_raw(bnd.ind_id, bnd.ind_gen, bnd.ind_kind, bnd.ind_flags),
                    bnd.ind_offset,
                    [bnd.lx, bnd.ly, bnd.lz],
                    bnd.ind_num_wg_constid,
                    None,
                    bound,
                    pc,
                    scratch,
                )?;
            } else if (f & NM_V2_COMPUTE_BUNDLE_DISPATCH) != 0 {
                let pc = if bnd.push_const_bytes > 0 {
                    unsafe { core::slice::from_raw_parts(bnd.push_consts, bnd.push_const_bytes as usize) }
                } else {
                    &[]
                };
                let _ = bnd.bound_offsets;
                let n = bnd.bound_count as usize;
                if n <= 32 {
                    let mut stack_ordered = [(0u32, token_from_raw(0, 0, 0, 0), 0u32); 32];
                    let mut n_ord = 0usize;
                    let mut sorted = true;
                    let mut prev_slot = 0u32;
                    for i in 0..n {
                        let id = unsafe { *bnd.bound_ids.add(i) };
                        if id == 0 {
                            continue;
                        }
                        let generation = unsafe { *bnd.bound_gens.add(i) };
                        let kind = unsafe { *bnd.bound_kinds.add(i) };
                        let slot = if !bnd.bound_slots.is_null() {
                            unsafe { *bnd.bound_slots.add(i) }
                        } else {
                            i as u32
                        };
                        let access = if bnd.bound_is_write.is_null() || unsafe { *bnd.bound_is_write.add(i) } != 0 {
                            ACCESS_READ | ACCESS_WRITE
                        } else {
                            ACCESS_READ
                        };
                        if n_ord > 0 && slot < prev_slot {
                            sorted = false;
                        }
                        prev_slot = slot;
                        stack_ordered[n_ord] = (slot, token_from_raw(id, generation, kind, 0), access);
                        n_ord += 1;
                    }
                    if !sorted {
                        stack_ordered[..n_ord].sort_by_key(|&(slot, _, _)| slot);
                    }
                    let mut stack_bound = [(token_from_raw(0, 0, 0, 0), 0u32); 32];
                    for i in 0..n_ord {
                        stack_bound[i] = (stack_ordered[i].1, stack_ordered[i].2);
                    }
                    p.dispatch_compute_unaligned_slice(
                        [bnd.gx, bnd.gy, bnd.gz],
                        [bnd.lx, bnd.ly, bnd.lz],
                        [bnd.last_lx, bnd.last_ly, bnd.last_lz],
                        None,
                        &stack_bound[..n_ord],
                        pc,
                    );
                } else {
                    let mut ordered: Vec<(u32, NmResourceToken, u32)> = Vec::with_capacity(n);
                    for i in 0..n {
                        let id = unsafe { *bnd.bound_ids.add(i) };
                        if id == 0 {
                            continue;
                        }
                        let generation = unsafe { *bnd.bound_gens.add(i) };
                        let kind = unsafe { *bnd.bound_kinds.add(i) };
                        let slot = if !bnd.bound_slots.is_null() {
                            unsafe { *bnd.bound_slots.add(i) }
                        } else {
                            i as u32
                        };
                        let access = if bnd.bound_is_write.is_null() || unsafe { *bnd.bound_is_write.add(i) } != 0 {
                            ACCESS_READ | ACCESS_WRITE
                        } else {
                            ACCESS_READ
                        };
                        ordered.push((slot, token_from_raw(id, generation, kind, 0), access));
                    }
                    ordered.sort_by_key(|&(slot, _, _)| slot);
                    let bound: Vec<(NmResourceToken, u32)> =
                        ordered.into_iter().map(|(_, tok, acc)| (tok, acc)).collect();
                    p.dispatch_compute_unaligned_slice(
                        [bnd.gx, bnd.gy, bnd.gz],
                        [bnd.lx, bnd.ly, bnd.lz],
                        [bnd.last_lx, bnd.last_ly, bnd.last_lz],
                        None,
                        &bound,
                        pc,
                    );
                }
            }
            Ok(())
        });
        match res {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NmV2DrawIndexedItem {
    pub primitive_type: u32,
    pub index_count: u32,
    pub index_type: u32,
    pub instance_count: u32,
    pub base_vertex: i32,
    pub base_instance: u32,
    pub prim_restart_flags: u32,
    pub prim_restart_index: u32,
    pub index_buffer_offset: u64,
    pub index_token_id: u64,
    pub index_token_gen: u32,
    pub index_token_kind: u16,
    pub index_token_flags: u16,
}

#[inline]
fn map_index_type(raw: u32) -> Option<IndexType> {
    match raw {
        0 => Some(IndexType::UInt16),
        1 => Some(IndexType::UInt32),
        _ => None,
    }
}

/// R14-2: Commit N consecutive pure indexed draws (no state changes between draws) in a single
/// FFI call and a single `b.plan` lock acquisition with deduplicated index-buffer lease tracking.
///
/// # Safety
/// `batch` must be a valid `NmV2CommandBatch` pointer owned by the caller, and when `count > 0`,
/// `items` must be non-null and valid for reads of `count` contiguous `NmV2DrawIndexedItem` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_batch_draw_indexed_multi(
    batch: *mut NmV2CommandBatch,
    items: *const NmV2DrawIndexedItem,
    count: u32,
) -> i32 {
    unsafe { nm_v2_batch_draw_indexed_multi_ubo(batch, items, count, core::ptr::null(), core::ptr::null()) }
}

/// # Safety
/// The item slice obeys the same contract as nm_v2_batch_draw_indexed_multi.
/// When present, uniform describes one VS buffer, and offsets contains exactly
/// count byte offsets. Both are borrowed only for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_v2_batch_draw_indexed_multi_ubo(
    batch: *mut NmV2CommandBatch,
    items: *const NmV2DrawIndexedItem,
    count: u32,
    uniform: *const NmV2ShaderUboBinding,
    offsets: *const u64,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if count == 0 {
            return NM_V2_OK;
        }
        if items.is_null() || uniform.is_null() != offsets.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let slice = unsafe { core::slice::from_raw_parts(items, count as usize) };
        // Pre-validate all entries before taking lock so a bad entry never partially mutates.
        for it in slice {
            if it.index_token_id == 0 || map_index_type(it.index_type).is_none() {
                return NM_V2_ERR_INVALID_ARG;
            }
            if map_prim_type(it.primitive_type).is_none() {
                return NM_V2_ERR_UNSUPPORTED;
            }
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let iter = slice.iter().map(|it| {
            (
                map_prim_type(it.primitive_type).unwrap(),
                token_from_raw(
                    it.index_token_id,
                    it.index_token_gen,
                    it.index_token_kind,
                    it.index_token_flags,
                ),
                it.index_buffer_offset,
                map_index_type(it.index_type).unwrap(),
                it.index_count,
                it.instance_count,
                it.base_vertex,
                it.base_instance,
                it.prim_restart_flags,
                it.prim_restart_index,
            )
        });
        let recorded = if uniform.is_null() {
            p.draw_indexed_primitives_multi(slice.len(), iter)
        } else {
            let u = unsafe { &*uniform };
            if u.stage != 0 || u.patch_id != 0 || u.offset != 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            let offs = unsafe { core::slice::from_raw_parts(offsets, count as usize) };
            let token = token_from_raw(u.buf_id, u.buf_gen, u.buf_kind, u.buf_flags);
            p.draw_indexed_multi_with_ubo(iter, token, u.ubo_idx, u.size_bytes, offs)
        };
        match recorded {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_commit_draw_bundle(
    batch: *mut NmV2CommandBatch,
    bundle: *const NmV2DrawBundle,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || bundle.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let bnd = unsafe { &*bundle };
        let f = bnd.flags;
        if (f & NM_V2_DRAW_BUNDLE_DRAW_DIRECT) != 0 && (f & NM_V2_DRAW_BUNDLE_DRAW_INDEXED) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        // R14-2 fast-path: single-op direct/indexed draw needs no transactional undo log
        // (eliminates extra FxHashMap::get + tx_undo.push/realloc on repeated draws!).
        if f == NM_V2_DRAW_BUNDLE_DRAW_INDEXED && bnd.extra_ubo_count == 0 {
            if bnd.draw_idx_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            let Some(pt) = map_prim_type(bnd.draw_prim_type) else {
                return NM_V2_ERR_UNSUPPORTED;
            };
            let Some(it) = map_index_type(bnd.draw_index_type) else {
                return NM_V2_ERR_INVALID_ARG;
            };
            let b = unsafe { &*batch };
            let Ok(mut p) = b.plan.lock() else {
                return NM_V2_ERR_FAULT;
            };
            return match p.draw_indexed_primitives_ex(
                pt,
                token_from_raw(bnd.draw_idx_id, bnd.draw_idx_gen, bnd.draw_idx_kind, bnd.draw_idx_flags),
                bnd.draw_idx_offset,
                it,
                bnd.draw_count,
                bnd.draw_instance_count,
                bnd.draw_vertex_offset,
                bnd.draw_base_instance,
                bnd.draw_prim_restart_flags,
                bnd.draw_prim_restart_index,
            ) {
                Ok(()) => NM_V2_OK,
                Err(_) => NM_V2_ERR_PLAN,
            };
        }
        if f == NM_V2_DRAW_BUNDLE_DRAW_DIRECT && bnd.extra_ubo_count == 0 {
            let Some(pt) = map_prim_type(bnd.draw_prim_type) else {
                return NM_V2_ERR_UNSUPPORTED;
            };
            let b = unsafe { &*batch };
            let Ok(mut p) = b.plan.lock() else {
                return NM_V2_ERR_FAULT;
            };
            return match p.draw_primitives(
                pt,
                bnd.draw_vertex_start,
                bnd.draw_count,
                bnd.draw_instance_count,
                bnd.draw_base_instance,
            ) {
                Ok(()) => NM_V2_OK,
                Err(_) => NM_V2_ERR_PLAN,
            };
        }

        commit_draw_bundle_slow(batch, bnd)
    })
}

#[inline(never)]
fn commit_draw_bundle_slow(batch: *mut NmV2CommandBatch, bnd: &NmV2DrawBundle) -> i32 {
        let f = bnd.flags;
        // Pre-validate & unpack all optional sections BEFORE acquiring `b.plan` lock.
        let cached_pso_ref = if (f & NM_V2_DRAW_BUNDLE_BIND_PIPELINE) != 0 && !bnd.cached_pso.is_null() {
            if bnd.cached_cull_mode > 2 {
                return NM_V2_ERR_INVALID_ARG;
            }
            Some(unsafe { &*bnd.cached_pso })
        } else {
            None
        };
        let pipe_args = if (f & NM_V2_DRAW_BUNDLE_BIND_PIPELINE) != 0 && cached_pso_ref.is_none() {
            match build_render_pipeline_args(
                bnd.pipe_desc,
                bnd.mrt_ext,
                bnd.linkage_ext,
                bnd.ext2,
                bnd.vs_pvt_id,
                bnd.vs_pvt_gen,
                bnd.vs_pvt_kind,
                bnd.vs_pvt_flags,
                bnd.fs_pvt_id,
                bnd.fs_pvt_gen,
                bnd.fs_pvt_kind,
                bnd.fs_pvt_flags,
            ) {
                Ok(v) => Some(v),
                Err(rc) => return rc,
            }
        } else {
            None
        };

        let prefetch_pl = if (f & NM_V2_DRAW_BUNDLE_FS_PREFETCH) != 0 {
            if bnd.fs_prefetch.is_null() {
                return NM_V2_ERR_INVALID_ARG;
            }
            let d = unsafe { &*bnd.fs_prefetch };
            if d.count > 4 {
                return NM_V2_ERR_INVALID_ARG;
            }
            let mut pl = NmFsPrefetchPayload {
                count: d.count,
                ij_write_disable: d.ij_write_disable,
                end_of_quad: d.end_of_quad,
                reserved: 0,
                cmds: [NmFsPrefetchCmd::default(); 4],
            };
            for i in 0..d.count as usize {
                let c = d.cmds[i];
                pl.cmds[i] = NmFsPrefetchCmd {
                    samp_bindless_id: c.samp_bindless_id,
                    tex_bindless_id: c.tex_bindless_id,
                    src: c.src,
                    samp_id: c.samp_id,
                    tex_id: c.tex_id,
                    dst: c.dst,
                    wrmask: c.wrmask,
                    half_precision: c.half_precision,
                    bindless: c.bindless,
                    cmd: c.cmd,
                    reserved: 0,
                };
            }
            Some(pl)
        } else {
            None
        };

        enum BundleViewports {
            One((ViewportRect, ScissorRect, u32, u32)),
            Many(Vec<(ViewportRect, ScissorRect, u32, u32)>),
        }
        let vp_mapped = if (f & NM_V2_DRAW_BUNDLE_VIEWPORTS) != 0 {
            if bnd.viewports.is_null() || bnd.viewport_count == 0 || bnd.viewport_count > 16 {
                return NM_V2_ERR_INVALID_ARG;
            }
            if bnd.viewport_count == 1 {
                let e = unsafe { &*bnd.viewports };
                if e.viewport_index >= 16 {
                    return NM_V2_ERR_INVALID_ARG;
                }
                Some(BundleViewports::One((
                    ViewportRect {
                        origin_x: e.origin_x,
                        origin_y: e.origin_y,
                        width: e.width,
                        height: e.height,
                        znear: e.znear,
                        zfar: e.zfar,
                    },
                    ScissorRect {
                        x: e.scissor_x,
                        y: e.scissor_y,
                        width: e.scissor_w,
                        height: e.scissor_h,
                    },
                    e.viewport_index,
                    e.flags,
                )))
            } else {
                let slice = unsafe { core::slice::from_raw_parts(bnd.viewports, bnd.viewport_count as usize) };
                let mut mapped = Vec::with_capacity(slice.len());
                for e in slice {
                    if e.viewport_index >= 16 {
                        return NM_V2_ERR_INVALID_ARG;
                    }
                    mapped.push((
                        ViewportRect {
                            origin_x: e.origin_x,
                            origin_y: e.origin_y,
                            width: e.width,
                            height: e.height,
                            znear: e.znear,
                            zfar: e.zfar,
                        },
                        ScissorRect {
                            x: e.scissor_x,
                            y: e.scissor_y,
                            width: e.scissor_w,
                            height: e.scissor_h,
                        },
                        e.viewport_index,
                        e.flags,
                    ));
                }
                Some(BundleViewports::Many(mapped))
            }
        } else {
            None
        };

        let bl0 = if (f & NM_V2_DRAW_BUNDLE_BINDLESS_0) != 0 {
            match parse_bindless_slot(&bnd.bindless[0]) {
                Ok(v) => Some(v),
                Err(rc) => return rc,
            }
        } else {
            None
        };
        let bl1 = if (f & NM_V2_DRAW_BUNDLE_BINDLESS_1) != 0 {
            match parse_bindless_slot(&bnd.bindless[1]) {
                Ok(v) => Some(v),
                Err(rc) => return rc,
            }
        } else {
            None
        };

        if (f & NM_V2_DRAW_BUNDLE_VS_UBO) != 0 && (bnd.vs_ubo_id == 0 || bnd.vs_ubo_size == 0) {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_DRAW_BUNDLE_FS_UBO) != 0 && (bnd.fs_ubo_id == 0 || bnd.fs_ubo_size == 0) {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_DRAW_BUNDLE_VS_CONSTS) != 0 && (f & NM_V2_DRAW_BUNDLE_VS_CONSTS_INDIRECT) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_DRAW_BUNDLE_FS_CONSTS) != 0 && (f & NM_V2_DRAW_BUNDLE_FS_CONSTS_INDIRECT) != 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_DRAW_BUNDLE_VS_CONSTS_INDIRECT) != 0
            && (bnd.vs_consts_bo_id == 0 || bnd.vs_consts_num_vec4s == 0)
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        if (f & NM_V2_DRAW_BUNDLE_FS_CONSTS_INDIRECT) != 0
            && (bnd.fs_consts_bo_id == 0 || bnd.fs_consts_num_vec4s == 0)
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        let vs_consts = if (f & NM_V2_DRAW_BUNDLE_VS_CONSTS) != 0 {
            if bnd.vs_consts_byte_len == 0 || bnd.vs_consts_data.is_null() {
                return NM_V2_ERR_INVALID_ARG;
            }
            Some(unsafe {
                core::slice::from_raw_parts(bnd.vs_consts_data, bnd.vs_consts_byte_len as usize)
            })
        } else {
            None
        };
        let fs_consts = if (f & NM_V2_DRAW_BUNDLE_FS_CONSTS) != 0 {
            if bnd.fs_consts_byte_len == 0 || bnd.fs_consts_data.is_null() {
                return NM_V2_ERR_INVALID_ARG;
            }
            Some(unsafe {
                core::slice::from_raw_parts(bnd.fs_consts_data, bnd.fs_consts_byte_len as usize)
            })
        } else {
            None
        };

        let vb_args = if (f & NM_V2_DRAW_BUNDLE_VERTEX_BUFFERS) != 0 {
            if bnd.vertex_binding_count > 16
                || bnd.vertex_attr_count > 31
                || (bnd.vertex_binding_count > 0 && bnd.vertex_bindings.is_null())
                || (bnd.vertex_attr_count > 0 && bnd.vertex_attrs.is_null())
            {
                return NM_V2_ERR_INVALID_ARG;
            }
            match VertexInput::from_raw(
                bnd.vertex_bindings,
                bnd.vertex_binding_sizes,
                bnd.vertex_binding_count,
                bnd.vertex_attrs,
                bnd.vertex_attr_count,
            ) {
                Ok(v) => Some(v),
                Err(rc) => return rc,
            }
        } else {
            None
        };

        let draw_pt = if (f & (NM_V2_DRAW_BUNDLE_DRAW_DIRECT | NM_V2_DRAW_BUNDLE_DRAW_INDEXED)) != 0 {
            let Some(pt) = map_prim_type(bnd.draw_prim_type) else {
                return NM_V2_ERR_INVALID_ARG;
            };
            Some(pt)
        } else {
            None
        };
        let draw_it = if (f & NM_V2_DRAW_BUNDLE_DRAW_INDEXED) != 0 {
            if bnd.draw_idx_id == 0 {
                return NM_V2_ERR_INVALID_ARG;
            }
            match bnd.draw_index_type {
                0 => Some(IndexType::UInt16),
                1 => Some(IndexType::UInt32),
                _ => return NM_V2_ERR_INVALID_ARG,
            }
        } else {
            None
        };

        // Single Mutex lock acquisition + atomic transactional rollback (`#912` P1-5): if any
        // sub-op fails, `CommandPlan::run_transactional` reverts both `ops` and `explicit_leases`.
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };

        let tx_res: Result<(), i32> = p.run_transactional(|p| {
            if let Some(cached) = cached_pso_ref {
                if p.bind_cached_render_pipeline(
                    &cached.inner,
                    bnd.cached_cull_mode,
                    bnd.cached_front_facing_cw != 0,
                    bnd.fill_mode,
                )
                .is_err()
                {
                    return Err(NM_V2_ERR_PLAN);
                }
            } else if let Some((pso, ext, link, ext2_opt, mut ext2_bos)) = pipe_args {
                let sds_bo = if bnd.sds_bo_id != 0 {
                    Some(token_from_raw(
                        bnd.sds_bo_id,
                        bnd.sds_bo_gen,
                        bnd.sds_bo_kind,
                        bnd.sds_bo_flags,
                    ))
                } else {
                    None
                };
                let binning_ext = if bnd.binning_sds_va != 0 && bnd.binning_sds_dwords > 0 {
                    if bnd.binning_vs_id != 0 {
                        ext2_bos.push(token_from_raw(
                            bnd.binning_vs_id,
                            bnd.binning_vs_gen,
                            bnd.binning_vs_kind,
                            bnd.binning_vs_flags,
                        ));
                    }
                    if bnd.binning_sds_bo_id != 0 && bnd.binning_sds_bo_id != bnd.sds_bo_id {
                        ext2_bos.push(token_from_raw(
                            bnd.binning_sds_bo_id,
                            bnd.binning_sds_bo_gen,
                            bnd.binning_sds_bo_kind,
                            bnd.binning_sds_bo_flags,
                        ));
                    }
                    let mut vfd_dst = [0x00FCu16; 16];
                    let cnt = (bnd.binning_vfd_attr_count as usize).min(16);
                    if cnt > 0 && !bnd.binning_vfd_dst_regid.is_null() {
                        let s = unsafe { core::slice::from_raw_parts(bnd.binning_vfd_dst_regid, cnt) };
                        vfd_dst[..cnt].copy_from_slice(s);
                    }
                    Some(native_metal_schema::NmRenderPipelineBinningExtPayload {
                        binning_sds_va: bnd.binning_sds_va,
                        binning_sds_dwords: bnd.binning_sds_dwords,
                        binning_vs_dp_offset: bnd.binning_vs_dp_offset,
                        binning_vs_dp_dwords: bnd.binning_vs_dp_dwords,
                        binning_vfd_attr_count: cnt as u32,
                        binning_vfd_dst_regid: vfd_dst,
                    })
                } else {
                    None
                };
                if p.bind_render_pipeline_sds_binning_slice_with_bin(
                    pso,
                    ext,
                    link,
                    ext2_opt,
                    binning_ext,
                    ext2_bos.as_slice(),
                    bnd.fill_mode,
                    bnd.sds_va,
                    bnd.sds_dwords,
                    bnd.bin_sds_dwords,
                    sds_bo,
                )
                .is_err()
                {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            if let Some(pf) = prefetch_pl {
                if p.set_fs_prefetch(pf).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            if let Some(vp_b) = vp_mapped {
                match vp_b {
                    BundleViewports::One((vp, sc, idx, vp_flags)) => {
                        if p.set_viewport_and_scissor_with_flags(vp, sc, idx, vp_flags).is_err() {
                            return Err(NM_V2_ERR_PLAN);
                        }
                    }
                    BundleViewports::Many(vps) => {
                        if p.set_viewports_and_scissors_with_flags_slice(&vps).is_err() {
                            return Err(NM_V2_ERR_PLAN);
                        }
                    }
                }
            }
            if (f & NM_V2_DRAW_BUNDLE_BLEND_COLOR) != 0
                && p.set_blend_color(bnd.blend_color).is_err()
            {
                return Err(NM_V2_ERR_PLAN);
            }
            if (f & NM_V2_DRAW_BUNDLE_DEPTH_BIAS) != 0
                && p.set_depth_bias(
                    bnd.depth_bias,
                    bnd.depth_slope_scale,
                    bnd.depth_bias_clamp,
                    bnd.depth_clip_clamp != 0,
                    bnd.depth_bias_flags,
                )
                .is_err()
            {
                return Err(NM_V2_ERR_PLAN);
            }
            if (f & NM_V2_DRAW_BUNDLE_DEPTH_STENCIL) != 0 {
                let ds = DepthStencilState {
                    depth_test_enable: bnd.depth_test_enable != 0,
                    depth_write_enable: bnd.depth_write_enable != 0,
                    depth_compare_func: map_compare_func(bnd.depth_compare_func),
                    stencil_enable: bnd.stencil_enable != 0,
                    stencil_front_word: bnd.stencil_front_word,
                    stencil_back_word: bnd.stencil_back_word,
                    stencil_read_mask: bnd.stencil_front_read_mask,
                    stencil_back_read_mask: bnd.stencil_back_read_mask,
                    stencil_write_mask: bnd.stencil_front_write_mask,
                    stencil_back_write_mask: bnd.stencil_back_write_mask,
                    stencil_ref: bnd.stencil_front_ref,
                    stencil_back_ref: bnd.stencil_back_ref,
                };
                if p.set_depth_stencil_state(ds).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            if let Some((slot, pool_tok, off, sz, refs)) = bl0 {
                if p.set_graphics_bindless_at_iter(slot, pool_tok, off, sz, refs.iter()).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            if let Some((slot, pool_tok, off, sz, refs)) = bl1 {
                if p.set_graphics_bindless_at_iter(slot, pool_tok, off, sz, refs.iter()).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            if (f & NM_V2_DRAW_BUNDLE_VS_UBO) != 0
                && p.set_shader_ubo(
                    0,
                    bnd.vs_ubo_idx,
                    token_from_raw(bnd.vs_ubo_id, bnd.vs_ubo_gen, bnd.vs_ubo_kind, bnd.vs_ubo_flags),
                    bnd.vs_ubo_offset,
                    bnd.vs_ubo_size,
                )
                .is_err()
            {
                return Err(NM_V2_ERR_PLAN);
            }
            if (f & NM_V2_DRAW_BUNDLE_FS_UBO) != 0
                && p.set_shader_ubo(
                    4,
                    bnd.fs_ubo_idx,
                    token_from_raw(bnd.fs_ubo_id, bnd.fs_ubo_gen, bnd.fs_ubo_kind, bnd.fs_ubo_flags),
                    bnd.fs_ubo_offset,
                    bnd.fs_ubo_size,
                )
                .is_err()
            {
                return Err(NM_V2_ERR_PLAN);
            }
            if bnd.extra_ubo_count > 0 && !bnd.extra_ubos.is_null() {
                let extra = unsafe {
                    core::slice::from_raw_parts(bnd.extra_ubos, bnd.extra_ubo_count as usize)
                };
                for u in extra {
                    let tok = if u.buf_id != 0 {
                        token_from_raw(u.buf_id, u.buf_gen, u.buf_kind, u.buf_flags)
                    } else {
                        NmResourceToken {
                            id: 0,
                            generation: 0,
                            kind: 0,
                            flags: 0,
                        }
                    };
                    if p.set_shader_ubo_maybe_patch(
                        u.stage,
                        u.ubo_idx,
                        tok,
                        u.offset,
                        u.size_bytes,
                        u.patch_id,
                    )
                    .is_err()
                    {
                        return Err(NM_V2_ERR_PLAN);
                    }
                }
            }
            if let Some(data) = vs_consts {
                if p.set_graphics_constants_slice(0, bnd.vs_consts_dst_off_vec4s, data).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            } else if (f & NM_V2_DRAW_BUNDLE_VS_CONSTS_INDIRECT) != 0
                && p.set_graphics_constants_indirect(
                    0,
                    bnd.vs_consts_dst_off_vec4s,
                    token_from_raw(
                        bnd.vs_consts_bo_id,
                        bnd.vs_consts_bo_gen,
                        bnd.vs_consts_bo_kind,
                        bnd.vs_consts_bo_flags,
                    ),
                    bnd.vs_consts_bo_offset,
                    bnd.vs_consts_num_vec4s,
                )
                .is_err()
            {
                return Err(NM_V2_ERR_PLAN);
            }
            if let Some(data) = fs_consts {
                if p.set_graphics_constants_slice(4, bnd.fs_consts_dst_off_vec4s, data).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            } else if (f & NM_V2_DRAW_BUNDLE_FS_CONSTS_INDIRECT) != 0
                && p.set_graphics_constants_indirect(
                    4,
                    bnd.fs_consts_dst_off_vec4s,
                    token_from_raw(
                        bnd.fs_consts_bo_id,
                        bnd.fs_consts_bo_gen,
                        bnd.fs_consts_bo_kind,
                        bnd.fs_consts_bo_flags,
                    ),
                    bnd.fs_consts_bo_offset,
                    bnd.fs_consts_num_vec4s,
                )
                .is_err()
            {
                return Err(NM_V2_ERR_PLAN);
            }
            if let Some(vi) = vb_args {
                if p.set_vertex_buffers_slice(vi.bindings(), vi.sizes(), vi.attrs()).is_err() {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            if (f & NM_V2_DRAW_BUNDLE_FB_FETCH_BARRIER) != 0 {
                p.explicit_barrier_ex(true, true, true);
            }
            if (f & NM_V2_DRAW_BUNDLE_DRAW_DIRECT) != 0 {
                if p.draw_primitives(
                    draw_pt.unwrap(),
                    bnd.draw_vertex_start,
                    bnd.draw_count,
                    bnd.draw_instance_count,
                    bnd.draw_base_instance,
                )
                .is_err()
                {
                    return Err(NM_V2_ERR_PLAN);
                }
            } else if (f & NM_V2_DRAW_BUNDLE_DRAW_INDEXED) != 0 {
                if p.draw_indexed_primitives_ex(
                    draw_pt.unwrap(),
                    token_from_raw(bnd.draw_idx_id, bnd.draw_idx_gen, bnd.draw_idx_kind, bnd.draw_idx_flags),
                    bnd.draw_idx_offset,
                    draw_it.unwrap(),
                    bnd.draw_count,
                    bnd.draw_instance_count,
                    bnd.draw_vertex_offset,
                    bnd.draw_base_instance,
                    bnd.draw_prim_restart_flags,
                    bnd.draw_prim_restart_index,
                )
                .is_err()
                {
                    return Err(NM_V2_ERR_PLAN);
                }
            }
            Ok(())
        });
        match tx_res {
            Ok(()) => NM_V2_OK,
            Err(rc) => rc,
        }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_set_depth_bias(
    batch: *mut NmV2CommandBatch,
    depth_bias: f32,
    slope_scale: f32,
    clamp: f32,
    depth_clip_clamp: u32,
    flags: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.set_depth_bias(depth_bias, slope_scale, clamp, depth_clip_clamp != 0, flags) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_blit_copy_buffer_to_texture(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    src_offset: u64,
    src_bpr: u32,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_tex_byte_offset: u64,
    dst_tex_w: u32,
    dst_tex_h: u32,
    dst_tex_stride: u32,
    origin_x: u32,
    origin_y: u32,
    copy_w: u32,
    copy_h: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.blit_copy_buffer_to_texture(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            src_offset,
            src_bpr,
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            dst_tex_byte_offset,
            dst_tex_w,
            dst_tex_h,
            dst_tex_stride,
            origin_x,
            origin_y,
            copy_w,
            copy_h,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn nm_v2_batch_blit_copy_texture_to_buffer(
    batch: *mut NmV2CommandBatch,
    src_id: u64,
    src_gen: u32,
    src_kind: u16,
    src_flags: u16,
    src_tex_byte_offset: u64,
    src_tex_w: u32,
    src_tex_h: u32,
    src_tex_stride: u32,
    origin_x: u32,
    origin_y: u32,
    copy_w: u32,
    copy_h: u32,
    dst_id: u64,
    dst_gen: u32,
    dst_kind: u16,
    dst_flags: u16,
    dst_offset: u64,
    dst_bpr: u32,
) -> i32 {
    guard_ffi(|| {
        if batch.is_null() || src_id == 0 || dst_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        match p.blit_copy_texture_to_buffer(
            token_from_raw(src_id, src_gen, src_kind, src_flags),
            src_tex_byte_offset,
            src_tex_w,
            src_tex_h,
            src_tex_stride,
            origin_x,
            origin_y,
            copy_w,
            copy_h,
            token_from_raw(dst_id, dst_gen, dst_kind, dst_flags),
            dst_offset,
            dst_bpr,
        ) {
            Ok(()) => NM_V2_OK,
            Err(_) => NM_V2_ERR_PLAN,
        }
    })
}

/// Overflow- and bounds-checked slicing of `NmPm4SegmentedResult` IB1 segments paired with
/// per-segment intra-BO IB2 patches (P1-2 + NM02 G2-2 fail-closed validation).
#[allow(dead_code)]
fn validate_and_slice_segments_with_ib2<'a>(
    all_words: &'a [u32],
    segs: &[NmIbSegmentDesc],
    ib2_words: &'a [u32],
    ib2_patches: &[NmPm4Ib2Patch],
) -> Result<(Vec<&'a [u32]>, Vec<Vec<Ib2Patch>>), i32> {
    let mut slices = Vec::with_capacity(segs.len());
    let mut ib_index_to_slice: Vec<(u32, usize)> = Vec::with_capacity(segs.len());
    for s in segs {
        if s.word_count == 0 {
            continue;
        }
        let start = s.word_offset as usize;
        let len = s.word_count as usize;
        let Some(end) = start.checked_add(len) else {
            return Err(NM_V2_ERR_EMIT);
        };
        if end > all_words.len() {
            return Err(NM_V2_ERR_EMIT);
        }
        let idx = slices.len();
        slices.push(&all_words[start..end]);
        ib_index_to_slice.push((s.ib_index, idx));
    }
    let mut per_seg_patches: Vec<Vec<Ib2Patch>> = vec![Vec::new(); slices.len()];
    if !ib2_patches.is_empty() {
        if slices.len() == 1 {
            let only_ib_i = ib_index_to_slice[0].0;
            let dst = &mut per_seg_patches[0];
            dst.reserve(ib2_patches.len());
            for p in ib2_patches {
                if p.segment_index != only_ib_i {
                    return Err(NM_V2_ERR_EMIT);
                }
                let ib2_start = p.ib2_word_offset as usize;
                let ib2_len = p.ib2_word_count as usize;
                if ib2_len == 0 || ib2_start.checked_add(ib2_len).is_none_or(|e| e > ib2_words.len()) {
                    return Err(NM_V2_ERR_EMIT);
                }
                dst.push(Ib2Patch {
                    ib1_word_offset: p.ib1_word_offset,
                    ib2_word_offset: p.ib2_word_offset,
                    ib2_word_count: p.ib2_word_count,
                });
            }
        } else {
            for p in ib2_patches {
                let slice_idx = if let Some(&(ib_i, si)) = ib_index_to_slice.get(p.segment_index as usize)
                {
                    if ib_i == p.segment_index {
                        si
                    } else if let Some(&(_, si2)) =
                        ib_index_to_slice.iter().find(|&&(ib_i2, _)| ib_i2 == p.segment_index)
                    {
                        si2
                    } else {
                        return Err(NM_V2_ERR_EMIT);
                    }
                } else if let Some(&(_, si2)) =
                    ib_index_to_slice.iter().find(|&&(ib_i2, _)| ib_i2 == p.segment_index)
                {
                    si2
                } else {
                    return Err(NM_V2_ERR_EMIT);
                };
                let ib2_start = p.ib2_word_offset as usize;
                let ib2_len = p.ib2_word_count as usize;
                if ib2_len == 0 || ib2_start.checked_add(ib2_len).is_none_or(|e| e > ib2_words.len()) {
                    return Err(NM_V2_ERR_EMIT);
                }
                per_seg_patches[slice_idx].push(Ib2Patch {
                    ib1_word_offset: p.ib1_word_offset,
                    ib2_word_offset: p.ib2_word_offset,
                    ib2_word_count: p.ib2_word_count,
                });
            }
        }
    }
    Ok((slices, per_seg_patches))
}

/// Overflow- and bounds-checked slicing of `NmPm4SegmentedResult` IB segments (P1-2).
#[allow(dead_code)]
fn validate_and_slice_segments<'a>(
    all_words: &'a [u32],
    segs: &[NmIbSegmentDesc],
) -> Result<Vec<&'a [u32]>, i32> {
    validate_and_slice_segments_with_ib2(all_words, segs, &[], &[]).map(|(s, _)| s)
}

/// Freezes the planned batch -> validates -> runs C++ `pm4-a740` emitter -> flushes required
/// host-import caches -> submits segmented IBs to XNU `AGXAccelerator` -> returns fence value!
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_commit(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    out_fence_value: *mut u64,
) -> i32 {
    batch_commit_impl(dev, batch, &[], out_fence_value)
}

/// Commit variant carrying commit-time `IOSurfaceGetSeed()` snapshots for `UniXNU/Adreno740`
/// Method 19 `SubmitManifest` `P0-B1` `cpu_tag` `impw` cache-clean skipping.
/// Non-IOSurface imports (or any token absent from `import_seeds`) conservatively receive
/// `cpu_tag = 0`, forcing full kernel cache maintenance.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_commit_with_seeds(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    import_seeds: *const NmV2ImportSeed,
    import_seed_count: u32,
    out_fence_value: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if import_seed_count > 0 && import_seeds.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let seeds = if import_seed_count == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(import_seeds, import_seed_count as usize) }
        };
        batch_commit_impl(dev, batch, seeds, out_fence_value)
    })
}

fn batch_commit_impl(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    import_seeds: &[NmV2ImportSeed],
    out_fence_value: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || batch.is_null() || out_fence_value.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            *out_fence_value = 0;
        }
        let d = unsafe { &*dev };
        let b = unsafe { &*batch };
        // C2-P0.5: Reject committing a batch against a different device than created it.
        if b.owner_device_id != d.device_id {
            return NM_V2_ERR_INVALID_ARG;
        }
        let next_id = d.next_batch_id.fetch_add(1, Ordering::Relaxed);
        let mut replacement = CommandPlan::empty_for_retired(
            next_id,
            BackendKind::XnuAdreno,
            0,
            XNU_BATCH_FLAGS,
        );
        replacement.set_ib_limits(
            DESKTOP_MAX_DWORDS_PER_IB,
            DESKTOP_MAX_BO_REFS_PER_IB,
            DESKTOP_MAX_RELOCS_PER_IB,
        );
        replacement.set_chip_id(d.chip_id);
        replacement.set_global_write_filter(Some(Arc::clone(&d.batch_write_filter)));
        replacement.set_global_import_filter(Some(Arc::clone(&d.imported_token_filter)));
        let mut taken_plan = {
            let Ok(mut p) = b.plan.lock() else {
                return NM_V2_ERR_FAULT;
            };
            if p.active_pass_id() != 0 {
                return NM_V2_ERR_PLAN;
            }
            core::mem::replace(&mut *p, replacement)
        };

        // Phase 1 (locked): drain queued CPU writes, resolve registry/hazards/cache ownership
        // (deferring wire `Vec<u8>` serialization copies to unlocked Phase 2!), return the warm
        // plan to the pool, drain freed-BO LRZ invalidations, and lazily allocate the LRZ & VSC BOs.
        let oq_scratch = taken_plan.oq_scratch();
        let mut prepared_vecs_opt = Some(d.checkout_prepared_vecs());
        let mut plan_to_checkin: Option<CommandPlan>;
        // Probe profiler env/trigger files strictly OUTSIDE `d.inner.lock()` so VFS `stat()`
        // syscalls and `Instant::now()` never stall the Phase 1 critical section when profiling is off.
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let (prof_mode, prof_sub_range, pre_pid_trig, pre_global_trig) = {
            static PROF_MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let prof_mode = *PROF_MODE.get_or_init(|| {
                match std::env::var("NATIVE_METAL_PROFILE_PASSES").as_deref() {
                    Ok("2") => 2u32,
                    Ok(v) if !v.is_empty() && v != "0" => 1u32,
                    _ => 0u32,
                }
            });
            static PROF_SUB_RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
            let sub_range = *PROF_SUB_RANGE.get_or_init(|| {
                let s = std::env::var("NM_PROF_SUB_RANGE").ok()?;
                let (a, b) = s.split_once(':')?;
                Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?))
            });
            let mut pre_pid: Option<(&'static str, u64, bool, bool)> = None;
            let mut pre_global = false;
            if prof_mode == 0u32 {
                let approx_sub = d.submit_seq_atomic.load(Ordering::Relaxed);
                if approx_sub % 10 == 0 {
                    static PID_TRIGGER_PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
                    let pid_trig = PID_TRIGGER_PATH
                        .get_or_init(|| format!("/tmp/nm_prof_trigger_{}", std::process::id()));
                    if let Ok(meta) = std::fs::metadata(pid_trig) {
                        let mtime_key = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                            .map_or(1u64, |dur| dur.as_nanos() as u64 | 1u64);
                        let mut want_big = meta.len() > 0;
                        let mut want_ctrs = false;
                        if meta.len() > 0 {
                            if let Ok(txt) = std::fs::read_to_string(pid_trig) {
                                let t = txt.trim();
                                if t.starts_with("ctrs") {
                                    want_ctrs = true;
                                    want_big = t.contains("big");
                                }
                            } else if meta.len() == 5 {
                                want_ctrs = true;
                                want_big = false;
                            } else if meta.len() == 9 {
                                want_ctrs = true;
                                want_big = true;
                            }
                        }
                        pre_pid = Some((pid_trig.as_str(), mtime_key, want_big, want_ctrs));
                    } else if approx_sub % 60 == 0
                        && std::path::Path::new("/tmp/nm_prof_trigger").exists()
                    {
                        pre_global = true;
                    }
                }
            }
            (prof_mode, sub_range, pre_pid, pre_global)
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let prof_t_plan = if prof_mode > 0u32
            || prof_sub_range.is_some()
            || pre_pid_trig.is_some()
            || pre_global_trig
        {
            Some(std::time::Instant::now())
        } else {
            None
        };
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock"))))]
        let prof_t_plan: Option<std::time::Instant> = None;
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let pin_in_phase1 = d.wait_fence_handle.is_some();
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let pin_in_phase1 = false;
        // v411: Checkout and reset `PrepareScratch` + `PreparedVecs` strictly OUTSIDE `d.inner.lock()`
        // on the macOS tunnel path so Phase 1 only holds `d.inner` for the single-pass resolve+pin.
        let mut opt_scratch = if pin_in_phase1 {
            let est_res = taken_plan.explicit_lease_count().max(16);
            let est_ops = taken_plan.op_count().max(16);
            let mut s = d.checkout_prepare_scratch();
            s.reset(est_res, taken_plan.pass_count() + 1);
            if let Some(ref mut pv) = prepared_vecs_opt {
                let skip_relocs =
                    (XNU_BATCH_FLAGS & native_metal_schema::batch_flags::SKIP_RELOC_TABLES) != 0;
                pv.prepare_for_batch_ex(est_res, est_ops, skip_relocs);
            }
            Some(s)
        } else {
            None
        };
        static EMPTY_BATCH_ELIDE_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable_empty_batch_elide = *EMPTY_BATCH_ELIDE_DISABLED.get_or_init(|| {
            matches!(std::env::var("NATIVE_METAL_DISABLE_EMPTY_BATCH_ELIDE").as_deref(), Ok(v) if !v.is_empty() && v != "0")
        });
        static BL_DEDUP_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dedup_off = *BL_DEDUP_DISABLED.get_or_init(|| {
            matches!(std::env::var("NM_DISABLE_BINDLESS_CONTENT_DEDUP").as_deref(), Ok(v) if !v.is_empty() && v != "0")
        });
        // Cache diagnostic env flags once per process (zero per-submit libc getenv locking).
        struct CommitDiagEnv {
            dump_commit: bool,
            skip_compute: bool,
            skip_shaders: bool,
            dump_pm4_dir: Option<String>,
            dump_min: u64,
            dump_max: u64,
            dump_custom_range: bool,
            dump_large_cs_min: usize,
            dump_render_only: bool,
            skip_batch_id: Option<u64>,
            skip_huge_words: usize,
        }
        static COMMIT_DIAG_ENV: std::sync::OnceLock<CommitDiagEnv> = std::sync::OnceLock::new();
        let diag = COMMIT_DIAG_ENV.get_or_init(|| CommitDiagEnv {
            dump_commit: std::env::var("NATIVE_METAL_DUMP_COMMIT")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false),
            skip_compute: std::env::var("NATIVE_METAL_SKIP_COMPUTE")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false),
            skip_shaders: std::env::var("NATIVE_METAL_SKIP_SHADERS")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false),
            dump_pm4_dir: std::env::var("NATIVE_METAL_DUMP_PM4_DIR")
                .ok()
                .filter(|v| !v.is_empty()),
            dump_min: std::env::var("NATIVE_METAL_DUMP_BATCH_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
            dump_max: std::env::var("NATIVE_METAL_DUMP_BATCH_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(64),
            dump_custom_range: std::env::var("NATIVE_METAL_DUMP_BATCH_MIN").is_ok()
                || std::env::var("NATIVE_METAL_DUMP_BATCH_MAX").is_ok(),
            dump_large_cs_min: std::env::var("NATIVE_METAL_DUMP_LARGE_CS_MIN_CMDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            dump_render_only: std::env::var("NATIVE_METAL_DUMP_RENDER_ONLY").as_deref() == Ok("1"),
            skip_batch_id: std::env::var("NATIVE_METAL_SKIP_BATCH_ID")
                .ok()
                .and_then(|v| v.parse().ok()),
            skip_huge_words: std::env::var("NATIVE_METAL_SKIP_HUGE_WORDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        });
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let diag_allows_direct = diag.dump_pm4_dir.is_none()
            && !diag.skip_compute
            && !diag.skip_shaders
            && diag.skip_batch_id.is_none()
            && diag.skip_huge_words == 0;
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let want_direct_ring = pin_in_phase1 && diag_allows_direct && !taken_plan.is_empty();
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let empty_pre_status = if !disable_empty_batch_elide
            && taken_plan.is_empty()
            && d.status_page_ptr.is_none()
        {
            d.wait_fence_handle.map(|(connect, selector)| {
                backend_xnu_adreno::transport::iokit::poll_status_tunnel_raw(connect, selector)
            })
        } else {
            None
        };
        let (as_gen, mut opt_prepared, mut bl_cpu_ptrs, lrz_scratch_va, lrz_scratch_bytes, lrz_reset_tracker, lrz_invals, vsc_bo_va, vsc_bo_bytes, event_va, prof_ts_va, prof_ts_cpu, prof_ts_tok, prof_from_trigger, prof_want_ctrs, prof_trigger_path, fb_adapt_cfg, direct_ring_win) = {
            let Ok(mut g) = d.inner.lock() else {
                if let Some(s) = opt_scratch.take() {
                    d.checkin_prepare_scratch(s);
                }
                if let Some(pv) = prepared_vecs_opt.take() {
                    d.checkin_prepared_vecs(pv);
                }
                d.checkin_plan(taken_plan);
                return NM_V2_ERR_FAULT;
            };
            d.drain_pending_heap_ops(&mut g);
            d.drain_pending_cpu_writes(&mut g);
            g.last_error.clear();
            // Empty-batch CP_NOP kernel submit elision (Phase 1 fast path):
            // When a committed batch has zero ops, zero leases, and zero pending UBO patches
            // and a real fence has already been issued on a healthy device, reuse
            // `last_submitted_fence` without submitting a CP_NOP IB. `NMV2Event` signal/wait
            // encodes its own ops so `!is_empty()`.
            let empty_poll_ok = if !disable_empty_batch_elide
                && taken_plan.is_empty()
                && g.last_submitted_fence > 0
            {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
                {
                    match empty_pre_status {
                        Some(Ok(st)) => g.backend.apply_polled_status(st).is_ok(),
                        Some(Err(_)) => false,
                        None => g.backend.poll_status().is_ok(),
                    }
                }
                #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
                {
                    g.backend.poll_status().is_ok()
                }
            } else {
                false
            };
            if empty_poll_ok {
                d.drain_pending_destroys(&mut g, true, None);
                let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                let reused_fence = g.last_submitted_fence;
                drop(g);
                // reclaim drains already-retired buckets outside the long-held lock, then waits
                // only while still over budget.
                if needs_reclaim {
                    reclaim_deferred_bo_free_budget(dev);
                }
                if let Some(s) = opt_scratch.take() {
                    d.checkin_prepare_scratch(s);
                }
                if let Some(pv) = prepared_vecs_opt.take() {
                    d.checkin_prepared_vecs(pv);
                }
                d.checkin_plan(taken_plan);
                unsafe {
                    *out_fence_value = reused_fence;
                }
                return NM_V2_OK;
            }
            let as_gen = g.backend.address_space_generation();
            let mut bl_cpu_ptrs: Vec<(u64, u32, usize, usize)> = Vec::new();
            let opt_prepared: Option<metal_plan::PreparedInProcessBatch> = if pin_in_phase1 {
                let scratch = opt_scratch.as_deref_mut().expect("pin_in_phase1 scratch");
                let pin_res = {
                    let DeviceInner {
                        ref mut registry,
                        ref mut lease_ancestors_scratch,
                        ..
                    } = *g;
                    let _ = metal_plan::take_last_reject_detail();
                    let r = taken_plan.pin_and_snapshot_with_scratch(
                        registry,
                        scratch,
                        prepared_vecs_opt.as_mut().expect("prepared_vecs"),
                        lease_ancestors_scratch,
                    );
                    if lease_ancestors_scratch.capacity() > 1024 {
                        *lease_ancestors_scratch = Vec::with_capacity(128);
                    }
                    r
                };
                if let Err(e) = pin_res {
                    g.last_error = match metal_plan::take_last_reject_detail() {
                        Some(detail) => format!("prepare_inprocess failed: {:?} ({})", e, detail),
                        None => format!("prepare_inprocess failed: {:?}", e),
                    };
                    let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                    drop(g);
                    if needs_reclaim {
                        reclaim_deferred_bo_free_budget(dev);
                    }
                    if let Some(s) = opt_scratch.take() {
                        d.checkin_prepare_scratch(s);
                    }
                    if let Some(pv) = prepared_vecs_opt.take() {
                        d.checkin_prepared_vecs(pv);
                    }
                    d.checkin_plan(taken_plan);
                    return NM_V2_ERR_PLAN;
                }
                if scratch.resolved_meta.can_unlock {
                    // Resolve CPU pointers for the 1..4 pinned descriptor-pool BOs before dropping `d.inner`.
                    if !dedup_off {
                        let mut bl_toks: Vec<NmResourceToken> = Vec::new();
                        taken_plan.collect_pinned_bindless_tokens(&mut bl_toks);
                        if !bl_toks.is_empty() {
                            bl_cpu_ptrs.reserve(bl_toks.len());
                            for tok in bl_toks {
                                if let Some((p, l)) = g.backend.bo_cpu_ptr(tok) {
                                    bl_cpu_ptrs.push((tok.id, tok.generation, p as usize, l));
                                }
                            }
                        }
                    }
                    None
                } else {
                    // Rare `HeapUnrangedChild` / zero-size `HeapRange`: complete locked against live registry.
                    if !scratch.managed_root_ids.is_empty() {
                        scratch.managed_root_ids.clear();
                    }
                    for entry in import_seeds {
                        if entry.reserved == NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY && entry.token_id != 0 {
                            scratch.managed_root_ids.insert(entry.token_id);
                        }
                    }
                    let prep_res = {
                        let DeviceInner {
                            ref registry,
                            ref mut cache,
                            ..
                        } = *g;
                        let r = taken_plan.prepare_inprocess_after_pin_locked_with_scratch(
                            registry,
                            cache,
                            as_gen,
                            scratch,
                            prepared_vecs_opt.take().expect("prepared_vecs"),
                            false,
                        );
                        if !scratch.managed_root_ids.is_empty() {
                            scratch.managed_root_ids.clear();
                        }
                        r
                    };
                    let p = match prep_res {
                        Ok(p) => p,
                        Err(e) => {
                            let freed = g.registry.unpin_prepared_leases(taken_plan.explicit_leases());
                            g.finish_retired_tokens(freed);
                            g.last_error = match metal_plan::take_last_reject_detail() {
                                Some(detail) => format!("prepare_inprocess failed: {:?} ({})", e, detail),
                                None => format!("prepare_inprocess failed: {:?}", e),
                            };
                            drop(g);
                            reclaim_deferred_bo_free_budget(dev);
                            if let Some(s) = opt_scratch.take() {
                                d.checkin_prepare_scratch(s);
                            }
                            d.checkin_plan(taken_plan);
                            return NM_V2_ERR_PLAN;
                        }
                    };
                    if !dedup_off {
                        let mut bl_toks: Vec<NmResourceToken> = Vec::new();
                        p.collect_pinned_bindless_tokens(&mut bl_toks);
                        if !bl_toks.is_empty() {
                            bl_cpu_ptrs.reserve(bl_toks.len());
                            for tok in bl_toks {
                                if let Some((pt, l)) = g.backend.bo_cpu_ptr(tok) {
                                    bl_cpu_ptrs.push((tok.id, tok.generation, pt as usize, l));
                                }
                            }
                        }
                    }
                    Some(p)
                }
            } else {
                let prepared_res = {
                    let DeviceInner {
                        ref registry,
                        ref mut cache,
                        ref mut prepare_scratch,
                        ..
                    } = *g;
                    if !prepare_scratch.managed_root_ids.is_empty() {
                        prepare_scratch.managed_root_ids.clear();
                    }
                    for entry in import_seeds {
                        if entry.reserved == NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY && entry.token_id != 0 {
                            prepare_scratch.managed_root_ids.insert(entry.token_id);
                        }
                    }
                    let _ = metal_plan::take_last_reject_detail();
                    let res = taken_plan.prepare_inprocess_in_place_with_scratch(
                        registry,
                        cache,
                        as_gen,
                        prepare_scratch,
                        prepared_vecs_opt.take().expect("prepared_vecs"),
                    );
                    if !prepare_scratch.managed_root_ids.is_empty() {
                        prepare_scratch.managed_root_ids.clear();
                    }
                    res
                };
                match prepared_res {
                    Ok(mut p) => {
                        if !dedup_off {
                            let _ = p.dedup_graphics_bindless_by_content(|tok| {
                                g.backend
                                    .bo_cpu_ptr(tok)
                                    .map(|(pt, l)| (pt as *const u8, l))
                            });
                        }
                        Some(p)
                    }
                    Err(e) => {
                        g.last_error = match metal_plan::take_last_reject_detail() {
                            Some(detail) => format!("prepare_inprocess failed: {:?} ({})", e, detail),
                            None => format!("prepare_inprocess failed: {:?}", e),
                        };
                        let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                        drop(g);
                        if needs_reclaim {
                            reclaim_deferred_bo_free_budget(dev);
                        }
                        d.checkin_plan(taken_plan);
                        return NM_V2_ERR_PLAN;
                    }
                }
            };

            let mut lrz_va = 0u64;
            let mut lrz_bytes = 0u32;
            let mut lrz_reset = false;
            let mut vsc_va = 0u64;
            let mut vsc_bytes = 0u32;
            #[allow(unused_mut)]
            let mut event_va = 0u64;
            let lrz_invals = if g.pending_lrz_invalidations.is_empty() {
                Vec::new()
            } else {
                core::mem::take(&mut g.pending_lrz_invalidations)
            };
            #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
            {
                if g.event_bo.map(|e| e.0) != Some(as_gen) {
                    let req = ResourceAllocRequest {
                        kind: ResourceKind::Buffer as u16,
                        size_bytes: 4096,
                        align_bytes: 4096,
                        layout: ImageLayout::Linear as u16,
                        pixel_format: 0,
                        width: 4096,
                        height: 1,
                        stride_bytes: 4096,
                        visibility: NmVisibilityContract {
                            coherency_mode: CoherencyMode::OwnedCoherent as u32,
                            cpu_access_mask: 3,
                            gpu_access_mask: 3,
                            capability_flags: 0,
                        },
                        external_handle: None,
                    };
                    if let Ok(desc) = g.backend.allocate_or_import(&req) {
                        let _ = g.backend.make_gpu_visible(desc.token);
                        g.event_bo = Some((as_gen, desc.gpu_addr.va));
                    }
                }
                event_va = g.event_bo.map_or(0, |e| e.1);
                static LRZ_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let lrz_disabled = *LRZ_DISABLED.get_or_init(|| {
                    matches!(std::env::var("NATIVE_METAL_DISABLE_LRZ").as_deref(), Ok(v) if !v.is_empty() && v != "0")
                });
                if !lrz_disabled {
                    // Only allocate the 2 MiB wired LRZ scratch BO when a batch actually contains
                    // a depth pass (2D desktop/UI clients with color-only passes pay 0 bytes!).
                    let has_depth_rp = opt_prepared.as_ref().map_or_else(
                        || taken_plan.has_depth_pass(),
                        |p| p.telemetry.depth_pass_count > 0,
                    );
                    let need_alloc = match g.lrz_scratch_bo {
                        Some((saved_gen, _, va, sz)) if saved_gen == as_gen && va != 0 && sz > 0 => {
                            if has_depth_rp {
                                g.lrz_last_used = Some(std::time::Instant::now());
                            }
                            lrz_va = va;
                            lrz_bytes = sz;
                            false
                        }
                        _ => has_depth_rp,
                    };
                    if need_alloc {
                        if let Some((_, old_tok, _, _)) = g.lrz_scratch_bo.take() {
                            if g.lrz_commit_pins > 0
                                || !g.submitted_fences.is_empty()
                                || g.backend.free_bo(old_tok).is_err()
                            {
                                g.queue_lrz_bo_free(old_tok);
                            }
                            g.lrz_last_used = None;
                        }
                        // A750: 12 MiB / 8 active slots = 1.5 MiB per LRZ slot (fits 4K 3840x2160
                        // and 4096x4096 shadow maps). A740: 6 MiB / 12 active slots = 512 KiB/slot.
                        let is_a750 = d.chip_id == native_metal_schema::ADRENO750_CHIP_ID;
                        let lrz_scratch_bytes_cfg: u64 = if is_a750 {
                            12 * 1024 * 1024
                        } else {
                            6 * 1024 * 1024
                        };
                        let req = ResourceAllocRequest {
                            kind: ResourceKind::Buffer as u16,
                            size_bytes: lrz_scratch_bytes_cfg,
                            align_bytes: 4096,
                            layout: ImageLayout::Linear as u16,
                            pixel_format: 0,
                            width: lrz_scratch_bytes_cfg as u32,
                            height: 1,
                            stride_bytes: lrz_scratch_bytes_cfg as u32,
                            visibility: NmVisibilityContract {
                                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                                cpu_access_mask: 3,
                                gpu_access_mask: 3,
                                capability_flags: 0,
                            },
                            external_handle: None,
                        };
                        if let Ok(desc) = g.backend.allocate_or_import(&req) {
                            if let Some((ptr, len)) = g.backend.bo_cpu_ptr(desc.token) {
                                let zero_n = len.min(lrz_scratch_bytes_cfg as usize);
                                if !ptr.is_null() && zero_n > 0 {
                                    unsafe {
                                        core::ptr::write_bytes(ptr, 0, zero_n);
                                    }
                                }
                            }
                            let _ = g.backend.make_gpu_visible(desc.token);
                            lrz_va = desc.gpu_addr.va;
                            lrz_bytes = lrz_scratch_bytes_cfg as u32;
                            lrz_reset = true;
                            g.lrz_scratch_bo = Some((as_gen, desc.token, lrz_va, lrz_bytes));
                            g.lrz_last_used = Some(std::time::Instant::now());
                        }
                    } else if g.lrz_scratch_bo.is_some() && lrz_va == 0 {
                        // as_gen bumped on non-depth batch -> reset stale tracker slots and retire stale BO safely.
                        if let Some((_, old_tok, _, _)) = g.lrz_scratch_bo.take() {
                            if g.lrz_commit_pins > 0
                                || !g.submitted_fences.is_empty()
                                || g.backend.free_bo(old_tok).is_err()
                            {
                                g.queue_lrz_bo_free(old_tok);
                            }
                            g.lrz_last_used = None;
                        }
                        lrz_reset = true;
                    }
                }
                static VSC_OVERRIDE: std::sync::OnceLock<i8> = std::sync::OnceLock::new();
                let vsc_override = *VSC_OVERRIDE.get_or_init(|| {
                    match std::env::var("NATIVE_METAL_DISABLE_HW_VSC").as_deref() {
                        Ok(v) if !v.is_empty() && v != "0" => 1,
                        Ok("0") => 0,
                        _ => -1,
                    }
                });
                let is_a750 = d.chip_id == native_metal_schema::ADRENO750_CHIP_ID;
                let vsc_disabled = if vsc_override >= 0 {
                    vsc_override != 0
                } else {
                    !is_a750
                };
                if !vsc_disabled {
                    let has_rp = opt_prepared.as_ref().map_or_else(
                        || taken_plan.pass_count() > 0,
                        |p| p.telemetry.sysmem_pass_count > 0 || p.telemetry.gmem_pass_count > 0,
                    );
                    let need_vsc_alloc = match g.vsc_bo {
                        Some((saved_gen, _, va, sz)) if saved_gen == as_gen && va != 0 && sz > 0 => {
                            if has_rp {
                                g.vsc_last_used = Some(std::time::Instant::now());
                            }
                            vsc_va = va;
                            vsc_bytes = sz;
                            false
                        }
                        _ => has_rp,
                    };
                    if need_vsc_alloc {
                        if let Some((_, old_tok, _, _)) = g.vsc_bo.take() {
                            if g.vsc_commit_pins > 0
                                || !g.submitted_fences.is_empty()
                                || g.backend.free_bo(old_tok).is_err()
                            {
                                g.queue_vsc_bo_free(old_tok);
                            }
                            g.vsc_last_used = None;
                        }
                        // A750: double-buffered 82 MiB VSC BO (2 x 41 MiB slots) for HW Concurrent
                        // Binning (BV + BR), zeroing only the 8 KiB size+state tail per slot.
                        // A740: 8..64 MiB (default 8 MiB, via `NATIVE_METAL_VSC_BO_MB`), fully zeroed.
                        const A750_VSC_SLOT_STRIDE: usize = 0x2900000;
                        let vsc_bo_bytes_cfg: u64 = if is_a750 {
                            (2 * A750_VSC_SLOT_STRIDE) as u64
                        } else {
                            static A740_VSC_BO_BYTES_CFG: std::sync::OnceLock<u64> =
                                std::sync::OnceLock::new();
                            *A740_VSC_BO_BYTES_CFG.get_or_init(|| {
                                parse_vsc_bo_bytes(
                                    std::env::var("NATIVE_METAL_VSC_BO_MB").ok().as_deref(),
                                )
                            })
                        };
                        let req = ResourceAllocRequest {
                            kind: ResourceKind::Buffer as u16,
                            size_bytes: vsc_bo_bytes_cfg,
                            align_bytes: 4096,
                            layout: ImageLayout::Linear as u16,
                            pixel_format: 0,
                            width: vsc_bo_bytes_cfg as u32,
                            height: 1,
                            stride_bytes: vsc_bo_bytes_cfg as u32,
                            visibility: NmVisibilityContract {
                                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                                cpu_access_mask: 3,
                                gpu_access_mask: 3,
                                capability_flags: 0,
                            },
                            external_handle: None,
                        };
                        if let Ok(desc) = g.backend.allocate_or_import(&req) {
                            if let Some((ptr, len)) = g.backend.bo_cpu_ptr(desc.token) {
                                if !ptr.is_null() {
                                    if is_a750 {
                                        // Only zero the VSC size + state tail (8 KiB @ +0x2800000) in both slots;
                                        // prim/draw streams are written by VSC_BINNING_START before any read.
                                        const VSC_META_OFF: usize = 0x2800000;
                                        const VSC_META_BYTES: usize = 0x2000;
                                        for slot_i in 0..2usize {
                                            let off = slot_i * A750_VSC_SLOT_STRIDE + VSC_META_OFF;
                                            if len >= off + VSC_META_BYTES {
                                                unsafe {
                                                    core::ptr::write_bytes(
                                                        ptr.add(off),
                                                        0,
                                                        VSC_META_BYTES,
                                                    );
                                                }
                                            }
                                        }
                                    } else {
                                        let zero_n = len.min(vsc_bo_bytes_cfg as usize);
                                        if zero_n > 0 {
                                            unsafe {
                                                core::ptr::write_bytes(ptr, 0, zero_n);
                                            }
                                        }
                                    }
                                }
                            }
                            let _ = g.backend.make_gpu_visible(desc.token);
                            vsc_va = desc.gpu_addr.va;
                            vsc_bytes = vsc_bo_bytes_cfg as u32;
                            g.vsc_bo = Some((as_gen, desc.token, vsc_va, vsc_bytes));
                            g.vsc_last_used = Some(std::time::Instant::now());
                        }
                    } else if g.vsc_bo.is_some() && vsc_va == 0 {
                        // as_gen bumped on non-RP batch -> safely retire stale VSC BO.
                        if let Some((_, old_tok, _, _)) = g.vsc_bo.take() {
                            if g.vsc_commit_pins > 0
                                || !g.submitted_fences.is_empty()
                                || g.backend.free_bo(old_tok).is_err()
                            {
                                g.queue_vsc_bo_free(old_tok);
                            }
                            g.vsc_last_used = None;
                        }
                    }
                }
            }
            let mut prof_va = 0u64;
            let mut prof_cpu = 0usize;
            let mut prof_tok: Option<NmResourceToken> = None;
            let mut prof_from_trigger = false;
            let mut prof_want_ctrs = false;
            let mut prof_trigger_path: Option<String> = None;
            #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
            {
                let prof_on = prof_mode > 0u32;
                let sub_idx = g.telemetry.submit_count;
                let total_rp = opt_prepared.as_ref().map_or_else(
                    || taken_plan.pass_count() as u64,
                    |p| p.telemetry.gmem_pass_count + p.telemetry.sysmem_pass_count,
                );
                let has_work = if prof_mode == 2u32 {
                    total_rp >= 1
                } else {
                    total_rp >= 2
                };
                static LAST_PID_TRIG_MTIME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let mut pid_trig_hit = false;
                if let Some((pid_trig, mtime_key, want_big, want_ctrs)) = pre_pid_trig {
                    if !prof_on && has_work {
                        let prev_key = LAST_PID_TRIG_MTIME.load(std::sync::atomic::Ordering::Relaxed);
                        let matches_cb = !want_big || total_rp >= 20;
                        if mtime_key != prev_key && matches_cb {
                            LAST_PID_TRIG_MTIME.store(mtime_key, std::sync::atomic::Ordering::Relaxed);
                            pid_trig_hit = true;
                            prof_want_ctrs = want_ctrs;
                            prof_trigger_path = Some(pid_trig.to_string());
                        }
                    }
                }
                let global_trig_hit = !prof_on && !pid_trig_hit && has_work && pre_global_trig;
                let trigger_hit = pid_trig_hit || global_trig_hit;
                if global_trig_hit {
                    prof_trigger_path = Some("/tmp/nm_prof_trigger".to_string());
                }
                let in_sub_range = match prof_sub_range {
                    Some((lo, hi)) => sub_idx >= lo && sub_idx <= hi,
                    None => false,
                };
                let prof_sample_hit = if in_sub_range {
                    true
                } else if prof_mode == 2u32 {
                    has_work && sub_idx >= 200 && (sub_idx % 400) < 16
                } else {
                    prof_on && has_work && sub_idx >= 30 && (sub_idx % 40) == 0
                };
                if prof_sample_hit || trigger_hit {
                    prof_from_trigger = trigger_hit;
                    let ctrs_needed = nm_prof_ctrs_on() || prof_want_ctrs;
                    let prof_bo_bytes_v: u64 = if ctrs_needed {
                        (16 * 1024 + 2048 * 208 + 4095) / 4096 * 4096
                    } else {
                        16 * 1024
                    };
                    let need_prof_alloc = match g.profile_ts_bo {
                        Some((saved_gen, tok, va, ptr, sz)) if saved_gen == as_gen && va != 0 && ptr != 0 && sz >= prof_bo_bytes_v => {
                            prof_va = va;
                            prof_cpu = ptr;
                            prof_tok = Some(tok);
                            false
                        }
                        _ => true,
                    };
                    if need_prof_alloc {
                        if let Some((_, old_tok, _, _, _)) = g.profile_ts_bo.take() {
                            let _ = g.backend.free_bo(old_tok);
                        }
                        // NATIVE_METAL_PROFILE_CTRS=1 (or trigger "ctrs") appends 2048 x 208-byte perf-counter
                        // snapshots after the 16 KiB timestamp area (pm4_a740_cabi.h layout).
                        #[allow(non_snake_case)]
                        let PROF_BO_BYTES: u64 = prof_bo_bytes_v;
                        let req = ResourceAllocRequest {
                            kind: ResourceKind::Buffer as u16,
                            size_bytes: PROF_BO_BYTES,
                            align_bytes: 4096,
                            layout: ImageLayout::Linear as u16,
                            pixel_format: 0,
                            width: PROF_BO_BYTES as u32,
                            height: 1,
                            stride_bytes: PROF_BO_BYTES as u32,
                            visibility: NmVisibilityContract {
                                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                                cpu_access_mask: 3,
                                gpu_access_mask: 3,
                                capability_flags: 0,
                            },
                            external_handle: None,
                        };
                        if let Ok(desc) = g.backend.allocate_or_import(&req) {
                            if let Some((ptr, len)) = g.backend.bo_cpu_ptr(desc.token) {
                                if !ptr.is_null() && len >= PROF_BO_BYTES as usize {
                                    unsafe { core::ptr::write_bytes(ptr, 0, PROF_BO_BYTES as usize); }
                                    let _ = g.backend.make_gpu_visible(desc.token);
                                    prof_va = desc.gpu_addr.va;
                                    prof_cpu = ptr as usize;
                                    prof_tok = Some(desc.token);
                                    g.profile_ts_bo = Some((as_gen, desc.token, prof_va, prof_cpu, PROF_BO_BYTES));
                                }
                            }
                        }
                    }
                }
            }
            let fb_adapt_cfg: ([u64; 16], u32, [u64; 16], u32, u64) = {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
                {
                    if g.linear_fb_adapt.seen_candidate {
                        // Reap completed async probe timestamps without blocking.
                        let retired = d.retired_fence.load(Ordering::Acquire).max(g.last_completed_fence);
                        let reap_ready = g
                            .linear_fb_adapt
                            .pending
                            .as_ref()
                            .is_some_and(|(pf, _)| retired >= *pf);
                        if reap_ready {
                            if let Some((_, entries)) = g.linear_fb_adapt.pending.take() {
                                if let Some((saved_gen, tok, _, cpu_ptr)) = g.linear_fb_adapt.probe_bo {
                                    if saved_gen == as_gen && cpu_ptr != 0 {
                                        let _ = g.backend.make_cpu_visible(tok);
                                        let ts = unsafe {
                                            core::slice::from_raw_parts(cpu_ptr as *const u64, 32)
                                        };
                                        for e in entries {
                                            let s = e.start_slot as usize;
                                            let en = e.end_slot as usize;
                                            if s < 32 && en < 32 && ts[en] > ts[s] {
                                                let us = (ts[en] - ts[s]) as f64 / 19.2;
                                                if us >= 1600.0 {
                                                    g.linear_fb_adapt.upsert(e.sig, true, 120, 0);
                                                } else {
                                                    g.linear_fb_adapt.upsert(e.sig, false, 0, 30);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let (prom, prom_n, cool, cool_n) = g.linear_fb_adapt.tick_and_collect();
                        let mut probe_va = 0u64;
                        if g.linear_fb_adapt.pending.is_none() && prof_va == 0 {
                            let need_alloc = match g.linear_fb_adapt.probe_bo {
                                Some((saved_gen, _, va, ptr)) if saved_gen == as_gen && va != 0 && ptr != 0 => {
                                    probe_va = va;
                                    false
                                }
                                _ => true,
                            };
                            if need_alloc {
                                if let Some((_, old_tok, _, _)) = g.linear_fb_adapt.probe_bo.take() {
                                    let _ = g.backend.free_bo(old_tok);
                                }
                                const FB_PROBE_BO_BYTES: u64 = 4096;
                                let req = ResourceAllocRequest {
                                    kind: ResourceKind::Buffer as u16,
                                    size_bytes: FB_PROBE_BO_BYTES,
                                    align_bytes: 4096,
                                    layout: ImageLayout::Linear as u16,
                                    pixel_format: 0,
                                    width: FB_PROBE_BO_BYTES as u32,
                                    height: 1,
                                    stride_bytes: FB_PROBE_BO_BYTES as u32,
                                    visibility: NmVisibilityContract {
                                        coherency_mode: CoherencyMode::OwnedCoherent as u32,
                                        cpu_access_mask: 3,
                                        gpu_access_mask: 3,
                                        capability_flags: 0,
                                    },
                                    external_handle: None,
                                };
                                if let Ok(desc) = g.backend.allocate_or_import(&req) {
                                    if let Some((ptr, len)) = g.backend.bo_cpu_ptr(desc.token) {
                                        if !ptr.is_null() && len >= FB_PROBE_BO_BYTES as usize {
                                            unsafe { core::ptr::write_bytes(ptr, 0, FB_PROBE_BO_BYTES as usize); }
                                            let _ = g.backend.make_gpu_visible(desc.token);
                                            probe_va = desc.gpu_addr.va;
                                            g.linear_fb_adapt.probe_bo =
                                                Some((as_gen, desc.token, probe_va, ptr as usize));
                                        }
                                    }
                                }
                            }
                        }
                        (prom, prom_n, cool, cool_n, probe_va)
                    } else {
                        ([0u64; 16], 0u32, [0u64; 16], 0u32, 0u64)
                    }
                }
                #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
                {
                    ([0u64; 16], 0u32, [0u64; 16], 0u32, 0u64)
                }
            };
            if lrz_va != 0 {
                g.lrz_commit_pins = g.lrz_commit_pins.saturating_add(1);
            }
            if vsc_va != 0 {
                g.vsc_commit_pins = g.vsc_commit_pins.saturating_add(1);
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
            let direct_ring_win = if want_direct_ring {
                g.backend.begin_direct_ring_window()
            } else {
                None
            };
            #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
            let direct_ring_win: Option<()> = None;
            (as_gen, opt_prepared, bl_cpu_ptrs, lrz_va, lrz_bytes, lrz_reset, lrz_invals, vsc_va, vsc_bytes, event_va, prof_va, prof_cpu, prof_tok, prof_from_trigger, prof_want_ctrs, prof_trigger_path, fb_adapt_cfg, direct_ring_win)
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        struct DirectRingPinGuard<'a> {
            inner: &'a std::sync::Mutex<DeviceInner>,
            active: bool,
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        impl DirectRingPinGuard<'_> {
            fn disarm(&mut self) {
                self.active = false;
            }
            fn abort_locked(&mut self, g: &mut DeviceInner) {
                if self.active {
                    self.active = false;
                    g.backend.abort_direct_ring_window();
                }
            }
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        impl Drop for DirectRingPinGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    if let Ok(mut g) = self.inner.lock() {
                        g.backend.abort_direct_ring_window();
                    }
                }
            }
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let mut direct_ring_pin = DirectRingPinGuard {
            inner: &d.inner,
            active: direct_ring_win.is_some(),
        };
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let _ = direct_ring_win;
        struct LrzCommitPin<'a> {
            inner: &'a std::sync::Mutex<DeviceInner>,
            active: bool,
        }
        impl LrzCommitPin<'_> {
            fn disarm_locked(&mut self, g: &mut DeviceInner) {
                if self.active {
                    self.active = false;
                    g.lrz_commit_pins = g.lrz_commit_pins.saturating_sub(1);
                    g.drain_pending_lrz_bo_frees();
                }
            }
        }
        impl Drop for LrzCommitPin<'_> {
            fn drop(&mut self) {
                if self.active {
                    if let Ok(mut g) = self.inner.lock() {
                        self.disarm_locked(&mut g);
                    }
                }
            }
        }
        struct VscCommitPin<'a> {
            inner: &'a std::sync::Mutex<DeviceInner>,
            active: bool,
        }
        impl VscCommitPin<'_> {
            fn disarm_locked(&mut self, g: &mut DeviceInner) {
                if self.active {
                    self.active = false;
                    g.vsc_commit_pins = g.vsc_commit_pins.saturating_sub(1);
                    g.drain_pending_vsc_bo_frees();
                }
            }
        }
        impl Drop for VscCommitPin<'_> {
            fn drop(&mut self) {
                if self.active {
                    if let Ok(mut g) = self.inner.lock() {
                        self.disarm_locked(&mut g);
                    }
                }
            }
        }
        // Declared BEFORE Phase 3's lock guard `g` so `g` drops (unlocking Mutex after inserting
        // the fence into `submitted_fences`) strictly BEFORE commit-pin drops decrement pins
        // on error paths. On the normal success path we disarm directly under `g` to avoid
        // extra `d.inner.lock()` round-trips per submit!
        let mut lrz_commit_pin = LrzCommitPin {
            inner: &d.inner,
            active: lrz_scratch_va != 0,
        };
        let mut vsc_commit_pin = VscCommitPin {
            inner: &d.inner,
            active: vsc_bo_va != 0,
        };
        struct CommitScratchGuard<'a> {
            dev: &'a NmV2Device,
            scratch: Option<Box<metal_plan::PrepareScratch>>,
            recycled_vecs: Option<metal_plan::PreparedVecs>,
            deferred_cache_prep: Vec<(NmResourceDescriptor, u32)>,
        }
        impl Drop for CommitScratchGuard<'_> {
            fn drop(&mut self) {
                if let Some(s) = self.scratch.take() {
                    self.dev.checkin_prepare_scratch(s);
                }
                if let Some(mut rv) = self.recycled_vecs.take() {
                    if !self.deferred_cache_prep.is_empty()
                        || self.deferred_cache_prep.capacity() > rv.pending_cache_prep.capacity()
                    {
                        self.deferred_cache_prep.clear();
                        rv.pending_cache_prep = core::mem::take(&mut self.deferred_cache_prep);
                    }
                    self.dev.checkin_prepared_vecs(rv);
                }
            }
        }
        let mut scratch_guard = CommitScratchGuard {
            dev: d,
            scratch: opt_scratch.take(),
            recycled_vecs: None,
            deferred_cache_prep: Vec::new(),
        };
        let prof_p1a_us = if prof_ts_va != 0 {
            prof_t_plan.map_or(0u64, |t| t.elapsed().as_micros() as u64)
        } else {
            0u64
        };
        let prof_t_p1b = if prof_ts_va != 0 { Some(std::time::Instant::now()) } else { None };
        // Phase 1b (UNLOCKED): Run `prepare_batch_impl` strictly against `resolved_meta` with NO
        // `d.inner` lock held (falling back to locked live registry only if an un-leased token
        // triggers `PlanError::NeedsLiveRegistry`).
        let mut used_unlocked = false;
        let mut prepared = if let Some(p) = opt_prepared.take() {
            plan_to_checkin = Some(taken_plan);
            p
        } else {
            let scratch = scratch_guard.scratch.as_deref_mut().expect("unlocked scratch");
            let pv = prepared_vecs_opt.take().expect("prepared_vecs");
            match taken_plan.prepare_inprocess_unlocked_with_scratch(as_gen, scratch, pv) {
                Ok(p) => {
                    used_unlocked = true;
                    plan_to_checkin = Some(taken_plan);
                    p
                }
                Err(metal_plan::PlanError::NeedsLiveRegistry) => {
                    let fb_vecs = d.checkout_prepared_vecs();
                    let Ok(mut g) = d.inner.lock() else {
                        d.checkin_prepared_vecs(fb_vecs);
                        d.checkin_plan(taken_plan);
                        return NM_V2_ERR_FAULT;
                    };
                    if !scratch.managed_root_ids.is_empty() {
                        scratch.managed_root_ids.clear();
                    }
                    for entry in import_seeds {
                        if entry.reserved == NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY && entry.token_id != 0 {
                            scratch.managed_root_ids.insert(entry.token_id);
                        }
                    }
                    let prep_res = {
                        let DeviceInner {
                            ref registry,
                            ref mut cache,
                            ..
                        } = *g;
                        let r = taken_plan.prepare_inprocess_after_pin_locked_with_scratch(
                            registry,
                            cache,
                            as_gen,
                            scratch,
                            fb_vecs,
                            true,
                        );
                        if !scratch.managed_root_ids.is_empty() {
                            scratch.managed_root_ids.clear();
                        }
                        r
                    };
                    match prep_res {
                        Ok(p) => {
                            if !dedup_off {
                                bl_cpu_ptrs.clear();
                                let mut bl_toks: Vec<NmResourceToken> = Vec::new();
                                p.collect_pinned_bindless_tokens(&mut bl_toks);
                                for tok in bl_toks {
                                    if let Some((pt, l)) = g.backend.bo_cpu_ptr(tok) {
                                        bl_cpu_ptrs.push((tok.id, tok.generation, pt as usize, l));
                                    }
                                }
                            }
                            drop(g);
                            plan_to_checkin = Some(taken_plan);
                            p
                        }
                        Err(e) => {
                            let freed = g.registry.unpin_prepared_leases(taken_plan.explicit_leases());
                            g.finish_retired_tokens(freed);
                            g.last_error = match metal_plan::take_last_reject_detail() {
                                Some(detail) => format!("prepare_inprocess failed: {:?} ({})", e, detail),
                                None => format!("prepare_inprocess failed: {:?}", e),
                            };
                            drop(g);
                            reclaim_deferred_bo_free_budget(dev);
                            d.checkin_plan(taken_plan);
                            return NM_V2_ERR_PLAN;
                        }
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = d.inner.lock() {
                        let freed = g.registry.unpin_prepared_leases(taken_plan.explicit_leases());
                        g.finish_retired_tokens(freed);
                        g.last_error = match metal_plan::take_last_reject_detail() {
                            Some(detail) => format!("prepare_inprocess failed: {:?} ({})", e, detail),
                            None => format!("prepare_inprocess failed: {:?}", e),
                        };
                    }
                    reclaim_deferred_bo_free_budget(dev);
                    d.checkin_plan(taken_plan);
                    return NM_V2_ERR_PLAN;
                }
            }
        };
        if let Some(p) = plan_to_checkin.take() {
            d.checkin_plan(p);
        }
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let wire_buf = d.checkout_wire_buf();
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let _ = (
            lrz_scratch_va,
            lrz_scratch_bytes,
            lrz_reset_tracker,
            lrz_invals,
            vsc_bo_va,
            vsc_bo_bytes,
            event_va,
            build_nm_pm4_oq_config(oq_scratch),
        );

        let prof_p1b_us = if prof_ts_va != 0 {
            prof_t_p1b.map_or(0u64, |t| t.elapsed().as_micros() as u64)
        } else {
            0u64
        };
        let prof_t_dedup = if prof_ts_va != 0 { Some(std::time::Instant::now()) } else { None };
        // Phase 2 (UNLOCKED): Emit A740/A750 PM4 directly from Rust slices (`NmCommandBatchView`)
        // into `Pm4RingArena` (zero `wire_buf` serialization, zero wire re-validation, zero IB1 copy)
        // completely outside `d.inner.lock()`!
        if !bl_cpu_ptrs.is_empty() {
            let _ = prepared.dedup_graphics_bindless_by_content(|tok| {
                bl_cpu_ptrs
                    .iter()
                    .find(|&&(id, tgen, _, _)| id == tok.id && tgen == tok.generation)
                    .map(|&(_, _, p, l)| (p as *const u8, l))
            });
            drop(bl_cpu_ptrs);
        }
        let prof_dedup_us = if prof_ts_va != 0 {
            prof_t_dedup.map_or(0u64, |t| t.elapsed().as_micros() as u64)
        } else {
            0u64
        };
        let prof_plan_us = if prof_ts_va != 0 {
            prof_t_plan.map_or(0u64, |t| t.elapsed().as_micros() as u64)
        } else {
            0u64
        };
        let prof_t0 = if prof_ts_va != 0 { Some(std::time::Instant::now()) } else { None };
        if used_unlocked {
            scratch_guard.deferred_cache_prep = core::mem::take(&mut prepared.pending_cache_prep);
        }
        let saved_pinned_leases = if pin_in_phase1 {
            Some(core::mem::take(&mut prepared.leases))
        } else {
            None
        };
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let (mut frozen, recycled_vecs) = match prepared.serialize_inprocess_into(wire_buf) {
            Ok((mut fb, rv)) => {
                if let Some(leases) = saved_pinned_leases {
                    fb.leases = leases;
                }
                (fb, rv)
            }
            Err(e) => {
                if let Ok(mut g) = d.inner.lock() {
                    if let Some(ref leases) = saved_pinned_leases {
                        let freed = g.registry.unpin_prepared_leases(leases);
                        g.finish_retired_tokens(freed);
                    }
                    g.last_error = format!("serialize_inprocess failed: {:?}", e);
                    drop(g);
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_PLAN;
                }
                return NM_V2_ERR_PLAN;
            }
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let prof_ser_us = 0u64;
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let prof_ser_us = prof_t0.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let _ = prof_t0;
        let prof_t1 = if prof_ts_va != 0 { Some(std::time::Instant::now()) } else { None };

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        struct BorrowedPm4Guard {
            res: NmPm4SegmentedResult,
            borrowed: bool,
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        impl Drop for BorrowedPm4Guard {
            fn drop(&mut self) {
                if self.borrowed {
                    unsafe {
                        nm_pm4_a740_release_borrowed();
                    }
                }
            }
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let (mut frozen, recycled_vecs, borrowed_pm4, direct_emit_out, fb_adapt_captured) = {
            static GMEM_IB2_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let enable_ib2 = *GMEM_IB2_ENABLED.get_or_init(|| {
                std::env::var("NM_V2_DISABLE_GMEM_IB2").as_deref() != Ok("1")
            });
            let mut lrz_guard = d.lrz_tracker.lock().ok();
            let lrz_tracker_ptr: *mut NmPm4LrzTracker = if let Some(ref mut tr) = lrz_guard {
                if lrz_reset_tracker {
                    **tr = NmPm4LrzTracker::default();
                }
                let is_a750 = d.chip_id == native_metal_schema::ADRENO750_CHIP_ID;
                let active_slots: usize = if is_a750 { 8 } else { 12 };
                if lrz_scratch_va != 0 && lrz_scratch_bytes >= (active_slots as u32) * 0x2000 {
                    let slot_bytes = (lrz_scratch_bytes / (active_slots as u32)) & !0xFFF;
                    if tr.slot_bytes != slot_bytes || tr.slots[0].lrz_buf_va != lrz_scratch_va {
                        **tr = NmPm4LrzTracker::default();
                        tr.slot_bytes = slot_bytes;
                        for i in 0..active_slots {
                            tr.slots[i].lrz_buf_va = lrz_scratch_va + (i as u64) * (slot_bytes as u64);
                        }
                    }
                    for (va, sz) in &lrz_invals {
                        let hi = va.saturating_add(*sz);
                        for slot in &mut tr.slots {
                            if slot.valid != 0 && slot.depth_va >= *va && slot.depth_va < hi {
                                slot.valid = 0;
                            }
                        }
                    }
                    (&mut **tr) as *mut NmPm4LrzTracker
                } else {
                    core::ptr::null_mut()
                }
            } else {
                core::ptr::null_mut()
            };
            let cfg = NmPm4EmitConfig {
                max_dwords_per_ib: DESKTOP_MAX_DWORDS_PER_IB,
                max_bo_refs_per_ib: DESKTOP_MAX_BO_REFS_PER_IB,
                max_relocs_per_ib: DESKTOP_MAX_RELOCS_PER_IB,
                max_segments: DESKTOP_MAX_SEGMENTS,
                chip_id: d.chip_id,
                flags: (if enable_ib2 { NM_PM4_EMIT_FLAG_GMEM_IB2 } else { 0 })
                    | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES,
                lrz_scratch_va,
                lrz_scratch_bytes,
                reserved_lrz: 0,
                lrz_tracker: lrz_tracker_ptr,
                vsc_bo_va,
                vsc_bo_bytes,
                reserved_vsc: 0,
                event_va,
            };
            let mut seg_res = NmPm4SegmentedResult {
                words: core::ptr::null_mut(),
                word_count: 0,
                _pad0: 0,
                segments: core::ptr::null_mut(),
                segment_count: 0,
                _pad1: 0,
                bo_refs: core::ptr::null_mut(),
                bo_ref_count: 0,
                _pad2: 0,
                relocs: core::ptr::null_mut(),
                reloc_count: 0,
                _pad3: 0,
                fences: core::ptr::null_mut(),
                fence_count: 0,
                _pad4: 0,
                ib2_words: core::ptr::null_mut(),
                ib2_word_count: 0,
                _pad5: 0,
                ib2_patches: core::ptr::null_mut(),
                ib2_patch_count: 0,
                _pad6: 0,
            };
            let mut direct_target = match direct_ring_win {
                Some(w) if w.as_generation == as_gen => NmPm4DirectRingTarget {
                    ring_cpu_ptr: w.cpu_ptr,
                    ring_gpu_iova: w.gpu_iova,
                    ring_capacity_bytes: w.capacity_bytes as u32,
                    out_used_bytes: 0,
                    out_ib1_bytes: 0,
                    out_seg_flags: 0,
                    out_direct_used: 0,
                    out_saw_fb_candidate: 0,
                },
                _ => NmPm4DirectRingTarget {
                    ring_cpu_ptr: core::ptr::null_mut(),
                    ring_gpu_iova: 0,
                    ring_capacity_bytes: 0,
                    out_used_bytes: 0,
                    out_ib1_bytes: 0,
                    out_seg_flags: 0,
                    out_direct_used: 0,
                    out_saw_fb_candidate: 0,
                },
            };
            let oq_cfg = build_nm_pm4_oq_config(oq_scratch);
            let cmd_cnt = prepared.commands().len();
            if prof_ts_va != 0 && cmd_cnt > 0 {
                let arm_slots = 2048u32 | if prof_want_ctrs { 0x8000_0000u32 } else { 0u32 };
                unsafe { nm_pm4_a740_profile_arm(prof_ts_va, arm_slots); }
            }
            let fb_adapt_armed = fb_adapt_cfg.1 > 0 || fb_adapt_cfg.3 > 0 || fb_adapt_cfg.4 != 0;
            if fb_adapt_armed {
                unsafe {
                    nm_pm4_a740_linear_fb_adapt_arm(
                        fb_adapt_cfg.0.as_ptr(),
                        fb_adapt_cfg.1,
                        fb_adapt_cfg.2.as_ptr(),
                        fb_adapt_cfg.3,
                        fb_adapt_cfg.4,
                        if fb_adapt_cfg.4 != 0 { 32 } else { 0 },
                    );
                }
            }
            let view = NmCommandBatchView {
                feature_bits: prepared.feature_bits(),
                address_space_generation: prepared.address_space_generation,
                batch_id: prepared.batch_id,
                backend_kind: prepared.backend_kind() as u32,
                flags: prepared.batch_flags(),
                view_flags: NM_PM4_VIEW_FLAG_TRUSTED_INPROCESS,
                command_count: prepared.commands().len() as u32,
                resource_count: prepared.resources().len() as u32,
                reloc_count: prepared.relocs().len() as u32,
                fence_count: prepared.fences().len() as u32,
                payload_bytes: prepared.payload().len() as u32,
                commands: if prepared.commands().is_empty() {
                    core::ptr::null()
                } else {
                    prepared.commands().as_ptr()
                },
                resources: if prepared.resources().is_empty() {
                    core::ptr::null()
                } else {
                    prepared.resources().as_ptr()
                },
                relocs: if prepared.relocs().is_empty() {
                    core::ptr::null()
                } else {
                    prepared.relocs().as_ptr()
                },
                fences: if prepared.fences().is_empty() {
                    core::ptr::null()
                } else {
                    prepared.fences().as_ptr()
                },
                payload: if prepared.payload().is_empty() {
                    core::ptr::null()
                } else {
                    prepared.payload().as_ptr()
                },
            };
            let rc = unsafe {
                nm_pm4_a740_emit_batch_view_inprocess_borrowed_with_oq(
                    &view,
                    as_gen,
                    &cfg,
                    oq_cfg.as_ref().map_or(core::ptr::null(), |o| o as *const NmPm4OqConfig),
                    &mut direct_target,
                    &mut seg_res,
                )
            };
            let (mut fb, rv) = prepared.into_frozen_zero_copy();
            if let Some(leases) = saved_pinned_leases {
                fb.leases = leases;
            }
            if rc != 0 {
                if fb_adapt_armed {
                    unsafe {
                        nm_pm4_a740_linear_fb_adapt_take(core::ptr::null_mut(), 0, core::ptr::null_mut());
                    }
                }
                let pm4_detail = unsafe {
                    let p = nm_pm4_a740_last_error_detail();
                    if p.is_null() {
                        ""
                    } else {
                        core::ffi::CStr::from_ptr(p).to_str().unwrap_or("")
                    }
                };
                if let Ok(mut g) = d.inner.lock() {
                    direct_ring_pin.abort_locked(&mut g);
                    if pin_in_phase1 {
                        let freed = g.registry.unpin_prepared_leases(&fb.leases);
                        g.finish_retired_tokens(freed);
                    }
                    g.last_error = format!(
                        "nm_pm4_a740_emit_batch_view status={} [{}] cmds={} leases={} gmem={} sysmem={}",
                        rc,
                        pm4_detail,
                        fb.command_count,
                        fb.leases.len(),
                        fb.telemetry.gmem_pass_count,
                        fb.telemetry.sysmem_pass_count
                    );
                    drop(g);
                    reclaim_deferred_bo_free_budget(dev);
                }
                d.checkin_prepared_vecs(rv);
                return NM_V2_ERR_EMIT;
            }
            let fb_cap = if fb_adapt_armed {
                let mut probes = [NmPm4LinearFbProbeEntry::default(); 16];
                let mut saw_cand = 0u32;
                let n = unsafe {
                    nm_pm4_a740_linear_fb_adapt_take(probes.as_mut_ptr(), 16, &mut saw_cand)
                } as usize;
                let v = if n > 0 { probes[..n].to_vec() } else { Vec::new() };
                (saw_cand != 0 || direct_target.out_saw_fb_candidate != 0, v)
            } else {
                (direct_target.out_saw_fb_candidate != 0, Vec::new())
            };
            let direct_used = direct_target.out_direct_used != 0;
            let direct_out = if direct_used {
                direct_ring_win.map(|w| {
                    (
                        w.slice_start,
                        direct_target.out_used_bytes as usize,
                        direct_target.out_ib1_bytes as usize,
                        direct_target.out_seg_flags,
                    )
                })
            } else {
                None
            };
            (
                fb,
                rv,
                BorrowedPm4Guard {
                    res: seg_res,
                    borrowed: !direct_used,
                },
                direct_out,
                fb_cap,
            )
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let prof_captured = if prof_ts_va != 0 && frozen.command_count > 0 {
            let mut entries = vec![NmPm4PassProfileEntry::default(); 512];
            let mut total_slots = 0u32;
            let mut b_start = u32::MAX;
            let mut b_end = u32::MAX;
            let n = unsafe {
                nm_pm4_a740_profile_take(
                    entries.as_mut_ptr(),
                    entries.len() as u32,
                    &mut total_slots,
                    &mut b_start,
                    &mut b_end,
                )
            } as usize;
            entries.truncate(n);
            Some((entries, total_slots, b_start, b_end))
        } else {
            None
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let seg_res = &borrowed_pm4.res;

        // `recycled_vecs` & `scratch` are returned by `scratch_guard` once Phase 3a finishes
        // (after `d.inner` drops) to reuse `pending_cache_prep` capacity with zero allocations.
        if used_unlocked {
            scratch_guard.recycled_vecs = Some(recycled_vecs);
        } else {
            d.checkin_prepared_vecs(recycled_vecs);
            if let Some(s) = scratch_guard.scratch.take() {
                d.checkin_prepare_scratch(s);
            }
        }
        let prof_emit_us = prof_t1.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let prof_t2 = if prof_ts_va != 0 { Some(std::time::Instant::now()) } else { None };
        // Lock ordering: always acquire `submit_ioctl_lock` strictly in Phase 3 (BEFORE `d.inner`)
        // so concurrent threads NEVER serialize during unlocked Phase 1b (`plan`) or Phase 2 (`emit`)!
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let _submit_ioctl_guard = if d.wait_fence_handle.is_some() {
            match d.submit_ioctl_lock.lock() {
                Ok(guard) => Some(guard),
                Err(_) => {
                    if pin_in_phase1 {
                        if let Ok(mut g) = d.inner.lock() {
                            let freed = g.registry.unpin_prepared_leases(&frozen.leases);
                            g.finish_retired_tokens(freed);
                        }
                    }
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_FAULT;
                }
            }
        } else {
            None
        };
        // Phase 3 (locked): Cache maintenance, lease verification, kernel submit, and fence commit.
        let mut g = match d.inner.lock() {
            Ok(guard) => guard,
            Err(_) => return NM_V2_ERR_FAULT,
        };
        d.drain_pending_cpu_writes(&mut g);

        // Mirror view cache transitions onto their owning root BO token and evaluate verified
        // Managed NoCopy roots atomically under Phase 3 lock using `root_cleaned_cpu_gen`:
        // (1) CPU writes via parent or sibling view are cleaned before GPU reads/writes,
        // (2) Managed NoCopy roots ONLY advance `root_cleaned_cpu_gen` AFTER `make_gpu_visible`
        //     returns `Ok(())`, closing both Phase-2-error and two-queue interleaving races, and
        // (3) GPU writes via a view mark the root BO `GpuDirty` so CPU readbacks invalidate.
        g.managed_roots_phase3.clear();
        for entry in import_seeds {
            if entry.reserved == NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY && entry.token_id != 0 {
                g.managed_roots_phase3.insert(entry.token_id);
            }
        }
        let mut clean_roots = core::mem::take(&mut g.clean_roots_scratch);
        clean_roots.clear();
        let has_views = !g.view_to_root.is_empty();
        let has_managed = !g.managed_roots_phase3.is_empty();
        let mut extra_clean_calls = 0u64;
        let mut extra_clean_bytes = 0u64;
        if !scratch_guard.deferred_cache_prep.is_empty() {
            for (desc, access) in scratch_guard.deferred_cache_prep.drain(..) {
                let is_managed_nocopy = if !has_managed {
                    false
                } else if g.managed_roots_phase3.contains(&desc.token.id) {
                    true
                } else {
                    let mut cur = desc.token;
                    let mut found = false;
                    for _ in 0..8 {
                        if let Ok(meta) = g.registry.get_live(cur) {
                            if let Some(p) = meta.parent_token {
                                if g.managed_roots_phase3.contains(&p.id) {
                                    found = true;
                                    break;
                                }
                                cur = p;
                                continue;
                            }
                        }
                        break;
                    }
                    found
                };
                let act = g.cache.prepare_for_gpu_with_managed(&desc, access, is_managed_nocopy);
                match act {
                    CacheAction::MakeGpuVisible(_) => {
                        extra_clean_calls = extra_clean_calls.saturating_add(1);
                        extra_clean_bytes = extra_clean_bytes.saturating_add(desc.gpu_addr.size_bytes);
                        frozen.required_cache_actions.push(act);
                    }
                    CacheAction::MakeCpuVisible(_) => {
                        g.telemetry.cache_invalidate_calls = g.telemetry.cache_invalidate_calls.saturating_add(1);
                        g.telemetry.cache_invalidate_bytes = g.telemetry.cache_invalidate_bytes.saturating_add(desc.gpu_addr.size_bytes);
                        frozen.required_cache_actions.push(act);
                    }
                    CacheAction::None => {}
                }
            }
        }
        for action in &frozen.required_cache_actions {
            if let CacheAction::MakeGpuVisible(tok) = *action {
                let root_tok = if has_views { g.root_bo_token(tok) } else { tok };
                if !clean_roots.iter().any(|(r, _)| r.id == root_tok.id) {
                    clean_roots.push((root_tok, false));
                }
            }
        }
        static DISABLE_FAST_PHASE3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fast_phase3 = !*DISABLE_FAST_PHASE3.get_or_init(|| {
            matches!(
                std::env::var("NATIVE_METAL_DISABLE_FAST_PHASE3").as_deref(),
                Ok(v) if !v.is_empty() && v != "0"
            )
        });
        let has_imported_views = !g.imported_view_ids.is_empty() && frozen.leases.may_have_imported();
        let owned_coherent = g.backend.owned_is_coherent();
        if has_managed || has_views {
            if fast_phase3 && !has_managed && owned_coherent {
                if used_unlocked && !has_imported_views {
                    // v411: Phase 1 already captured `written_view_roots` while scanning `registry`;
                    // skip iterating all `frozen.leases` and probing `g.view_to_root`.
                    if let Some(ref s) = scratch_guard.scratch {
                        for &(tok_id, root_tok) in &s.resolved_meta.written_view_roots {
                            if (tok_id & VIEW_TOKEN_TAG) != 0 {
                                g.cache.mark_gpu_written(root_tok);
                            }
                        }
                    }
                } else {
                    // Fast path: GPU-private OwnedCoherent views never need CPU clean; only imported
                    // views (`g.imported_view_ids`, typically 0..3 swapchain views) need `prepare_for_gpu`,
                    // while GPU-written private views only need `mark_gpu_written(root_tok)`.
                    for (tok, access) in frozen.leases.iter() {
                        if (tok.id & VIEW_TOKEN_TAG) == 0 {
                            continue;
                        }
                        let is_imp_view = has_imported_views && g.imported_view_ids.contains(&tok.id);
                        if !is_imp_view {
                            if (access & metal_plan::ACCESS_WRITE) != 0 {
                                if let Some(root_tok) = g.view_to_root.get(&tok.id).copied() {
                                    if root_tok != tok {
                                        g.cache.mark_gpu_written(root_tok);
                                    }
                                }
                            }
                            continue;
                        }
                        if let Some(root_tok) = g.view_to_root.get(&tok.id).copied() {
                            if root_tok != tok {
                                let root_desc = g.registry.get_live(root_tok).ok().map(|m| m.descriptor);
                                let root_action = root_desc
                                    .as_ref()
                                    .map(|d| g.cache.prepare_for_gpu(d, access));
                                match root_action {
                                    Some(CacheAction::MakeGpuVisible(r)) => {
                                        if !clean_roots.iter().any(|(x, _)| x.id == r.id) {
                                            clean_roots.push((r, false));
                                            extra_clean_calls = extra_clean_calls.saturating_add(1);
                                            extra_clean_bytes = extra_clean_bytes.saturating_add(
                                                root_desc.map_or(0, |d| d.gpu_addr.size_bytes),
                                            );
                                        }
                                    }
                                    None if (access & metal_plan::ACCESS_WRITE) != 0 => {
                                        g.cache.mark_gpu_written(root_tok);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            } else {
                for (tok, access) in frozen.leases.iter() {
                    let mapped_root = if has_views && (tok.id & VIEW_TOKEN_TAG) != 0 {
                        g.view_to_root.get(&tok.id).copied()
                    } else {
                        None
                    };
                    if mapped_root.is_none() && !has_managed {
                        continue;
                    }
                    let root_tok = mapped_root.unwrap_or(tok);
                    let is_managed_nocopy = has_managed && g.managed_roots_phase3.contains(&root_tok.id);
                    if is_managed_nocopy {
                        let root_desc = g.registry.get_live(root_tok).ok().map(|m| m.descriptor);
                        if let Some(d) = root_desc {
                            let needs_clean = (d.visibility.capability_flags
                                & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
                                != 0
                                || d.visibility.coherency_mode
                                    == native_metal_schema::CoherencyMode::HostImportExplicitMaint as u32;
                            if needs_clean {
                                let cur_gen = g.root_cpu_write_gen.get(&root_tok.id).copied().unwrap_or(0);
                                let cleaned_gen = g.root_cleaned_cpu_gen.get(&root_tok.id).copied();
                                if cleaned_gen != Some(cur_gen)
                                    && !clean_roots.iter().any(|(r, _)| r.id == root_tok.id)
                                {
                                    clean_roots.push((root_tok, true));
                                }
                            }
                        }
                    } else if root_tok != tok {
                        let root_desc = g.registry.get_live(root_tok).ok().map(|m| m.descriptor);
                        let root_action = root_desc
                            .as_ref()
                            .map(|d| g.cache.prepare_for_gpu(d, access));
                        match root_action {
                            Some(CacheAction::MakeGpuVisible(r)) => {
                                if !clean_roots.iter().any(|(x, _)| x.id == r.id) {
                                    clean_roots.push((r, false));
                                    extra_clean_calls = extra_clean_calls.saturating_add(1);
                                    extra_clean_bytes = extra_clean_bytes.saturating_add(
                                        root_desc.map_or(0, |d| d.gpu_addr.size_bytes),
                                    );
                                }
                            }
                            None if (access & metal_plan::ACCESS_WRITE) != 0 => {
                                g.cache.mark_gpu_written(root_tok);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        let dump_commit = diag.dump_commit;
        let skip_compute = diag.skip_compute;
        let skip_shaders = diag.skip_shaders;
        let dump_pm4_dir = diag.dump_pm4_dir.as_deref();
        if dump_commit {
            eprintln!(
                "[NM-V2-RUST] COMMIT-STEP1 batch_id={} cmds={} leases={} clean_roots={}",
                next_id,
                frozen.command_count,
                frozen.leases.len(),
                clean_roots.len()
            );
        }
        let prof_clean_cnt = clean_roots.len();
        let mut prof_clean_bytes = 0u64;
        let mut prof_clean_top: Vec<(u64, u16, u64, u32, bool)> = Vec::new();
        let mut pending_cleans = Vec::with_capacity(clean_roots.len());
        let mut clean_err: Option<(NmResourceToken, _)> = None;
        for &(root_tok, managed) in &clean_roots {
            let cpu_gen = g.root_cpu_write_gen.get(&root_tok.id).copied().unwrap_or(0);
            let (off, req_len) = if managed {
                match g.root_dirty_byte_range.get(&root_tok.id).copied() {
                    Some(Some((s, e))) if e > s => (s, e - s),
                    _ => (0u64, u64::MAX),
                }
            } else {
                (0u64, u64::MAX)
            };
            let (ptr, len) = match g.backend.prepare_gpu_visible_range(root_tok, off, req_len) {
                Ok(Some((ptr, len))) => {
                    prof_clean_bytes = prof_clean_bytes.saturating_add(len as u64);
                    if prof_ts_va != 0 {
                        let coh = g
                            .registry
                            .get_live(root_tok)
                            .ok()
                            .map_or(0, |m| m.descriptor.visibility.coherency_mode);
                        prof_clean_top.push((
                            root_tok.id,
                            root_tok.kind,
                            len as u64,
                            coh,
                            managed,
                        ));
                    }
                    (ptr, len)
                }
                Ok(None) => (0, 0),
                Err(e) => {
                    clean_err = Some((root_tok, e));
                    break;
                }
            };
            pending_cleans.push(PendingClean {
                root_id: root_tok.id,
                cpu_gen,
                managed,
                ptr,
                len,
            });
        }
        if clean_roots.capacity() <= 1024 {
            clean_roots.clear();
            g.clean_roots_scratch = clean_roots;
        }
        if let Some((root_tok, e)) = clean_err {
            if pin_in_phase1 {
                let freed = g.registry.unpin_prepared_leases(&frozen.leases);
                g.finish_retired_tokens(freed);
            }
            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
            g.last_error = format!("make_gpu_visible(tok={}) failed: {:?}", root_tok.id, e);
            drop(g);
            if needs_reclaim {
                reclaim_deferred_bo_free_budget(dev);
            }
            return NM_V2_ERR_BACKEND;
        }
        // v493: Run ARM64 `dc cvac` strictly OUTSIDE `d.inner.lock()` on macOS tunnel submits
        // (Phase 1 already pinned every leased resource/root in `g.registry` and `_submit_ioctl_guard`
        // serializes submits), eliminating multi-ms `d.inner.lock()` stalls on WindowServer `newTex`/`newBuf`.
        let has_real_cleans = pending_cleans.iter().any(|c| c.ptr != 0 && c.len > 0);
        if pin_in_phase1 && has_real_cleans {
            drop(g);
            for &PendingClean { ptr, len, .. } in &pending_cleans {
                if ptr != 0 && len > 0 {
                    backend_xnu_adreno::clean_dcache_range_unlocked(ptr, len);
                }
            }
            g = match d.inner.lock() {
                Ok(guard) => guard,
                Err(_) => return NM_V2_ERR_FAULT,
            };
            if g.backend.address_space_generation() != as_gen {
                let freed = g.registry.unpin_prepared_leases(&frozen.leases);
                g.finish_retired_tokens(freed);
                let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                g.last_error = "address-space generation changed during unlocked dcache clean".to_string();
                drop(g);
                if needs_reclaim {
                    reclaim_deferred_bo_free_budget(dev);
                }
                return NM_V2_ERR_BACKEND;
            }
        } else {
            for &PendingClean { ptr, len, .. } in &pending_cleans {
                if ptr != 0 && len > 0 {
                    backend_xnu_adreno::clean_dcache_range_unlocked(ptr, len);
                }
            }
        }
        for PendingClean { root_id, cpu_gen, managed, ptr, len } in pending_cleans {
            if ptr != 0 && len > 0 {
                g.backend.record_cpu_clean(len);
            }
            g.finish_cpu_clean(root_id, cpu_gen, managed);
            if managed {
                g.telemetry.cache_clean_calls = g.telemetry.cache_clean_calls.saturating_add(1);
                g.telemetry.cache_clean_bytes =
                    g.telemetry.cache_clean_bytes.saturating_add(len as u64);
            }
        }
        let prof_clean_us = prof_t2.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let prof_t3 = if prof_ts_va != 0 { Some(std::time::Instant::now()) } else { None };
        let prof_lease_cnt = frozen.leases.len();
        let prof_cmd_cnt = frozen.command_count;
        if dump_commit {
            eprintln!("[NM-V2-RUST] COMMIT-STEP2 make_gpu_visible done");
        }
        g.telemetry.cache_clean_calls = g
            .telemetry
            .cache_clean_calls
            .saturating_add(extra_clean_calls);
        g.telemetry.cache_clean_bytes = g
            .telemetry
            .cache_clean_bytes
            .saturating_add(extra_clean_bytes);

        // P0 Fix / R15-3 / R16-4 + Item 5: Pre-validate inflight slot capacity and resource/ancestor
        // lease liveness IN PLACE on `frozen.leases` reusing `lease_ancestors_scratch` (zero heap
        // allocs!). On macOS unlocked-ioctl submits with >=1 segment, fuse `active_leases += 1`
        // pinning into the exact same pass (eliminating the separate `pin_prepared_leases` pass!).
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let pre_pin_leases = pin_in_phase1
            || (d.wait_fence_handle.is_some() && (direct_emit_out.is_some() || seg_res.segment_count > 0));
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let pre_pin_leases = pin_in_phase1;
        let prepared_submit = {
            let mut inflight_err_leases: Option<metal_plan::ResourceLeaseSet> = None;
            let DeviceInner {
                ref lifecycle,
                ref mut registry,
                ref mut lease_ancestors_scratch,
                ..
            } = *g;
            let res = if pin_in_phase1 {
                match lifecycle.prepare_already_pinned_submit(
                    frozen.batch_id,
                    core::mem::take(&mut frozen.leases),
                ) {
                    Ok(p) => Ok(p),
                    Err((e, leases)) => {
                        inflight_err_leases = Some(leases);
                        Err(e)
                    }
                }
            } else if pre_pin_leases {
                lifecycle.prepare_and_pin_submit_in_place_with_scratch(
                    registry,
                    frozen.batch_id,
                    core::mem::take(&mut frozen.leases),
                    lease_ancestors_scratch,
                )
            } else {
                lifecycle.prepare_submit_in_place_with_scratch(
                    registry,
                    frozen.batch_id,
                    core::mem::take(&mut frozen.leases),
                    lease_ancestors_scratch,
                )
            };
            if lease_ancestors_scratch.capacity() > 1024 {
                *lease_ancestors_scratch = Vec::with_capacity(128);
            }
            if let Some(ref leases) = inflight_err_leases {
                let freed = g.registry.unpin_prepared_leases(leases);
                g.finish_retired_tokens(freed);
            }
            res
        };
        let prepared_submit = match prepared_submit {
            Ok(p) => p,
            Err(e) => {
                let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                g.last_error = format!("lifecycle.prepare_submit failed: {:?}", e);
                drop(g);
                if needs_reclaim {
                    reclaim_deferred_bo_free_budget(dev);
                }
                return NM_V2_ERR_PLAN;
            }
        };

        // Helper: build non-zero `P0-B1` `cpu_tag` strictly from commit-time `IOSurfaceGetSeed()`
        // combined with per-root-BO in-process CPU write generation. Any non-IOSurface import
        // (absent from `import_seeds`) or conflicting duplicate seed conservatively gets `0`.
        let compute_cpu_tag = |root_id: u64, root_gens: &metal_plan::FxHashMap<u64, u32>| -> u64 {
            if import_seeds.is_empty() {
                return 0;
            }
            let mut matched_seed: Option<u32> = None;
            for entry in import_seeds {
                if entry.token_id == root_id {
                    match matched_seed {
                        None => matched_seed = Some(entry.seed),
                        Some(prev) if prev == entry.seed => {}
                        Some(_) => return 0,
                    }
                }
            }
            let Some(seed) = matched_seed else {
                return 0;
            };
            let cpu_gen = root_gens.get(&root_id).copied().unwrap_or(0);
            (1u64 << 63) | (u64::from(cpu_gen & 0x7fff_ffff) << 32) | u64::from(seed)
        };

        // Collect deduplicated imported root BO leases (`ScopedImportAccess`) for kernel Method 19
        // `SubmitManifest` (`OPT-A1` + `P0-B1`) / A750 scoped-import maintenance.
        // Only imported BOs (`IOSurface` / `HostImport`) can ever enter the kernel manifest;
        // skipping non-imported GPU-owned BOs via `backend.is_imported_id()` cuts 1,500+
        // HashMap probes per submit down to 0..3 entries!
        let mut scoped_imports = core::mem::take(&mut g.scoped_imports_scratch);
        scoped_imports.clear();
        if g.backend.has_imported_bos() && prepared_submit.leases().may_have_imported() {
            for (tok, access) in prepared_submit.leases().iter() {
                if fast_phase3 && (tok.id & VIEW_TOKEN_TAG) != 0
                    && (!has_imported_views || !g.imported_view_ids.contains(&tok.id))
                {
                    continue;
                }
                let root_tok = g.root_bo_token(tok);
                if !g.backend.is_imported_id(root_tok.id) {
                    continue;
                }
                let is_write = (access & metal_plan::ACCESS_WRITE) != 0;
                if let Some(existing) = scoped_imports.iter_mut().find(|e| e.token.id == root_tok.id)
                {
                    existing.is_write |= is_write;
                } else {
                    let cpu_tag = compute_cpu_tag(root_tok.id, &g.root_cpu_write_gen);
                    scoped_imports.push(ScopedImportAccess {
                        token: root_tok,
                        is_write,
                        cpu_tag,
                    });
                }
            }
        }

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        if direct_emit_out.is_none()
            && seg_res.segment_count == 0
            && !disable_empty_batch_elide
            && g.last_submitted_fence > 0
            && (if g.backend.status_page_active() {
                g.backend.poll_status().is_ok()
            } else {
                d.retired_fence.load(Ordering::Acquire) > 0
            })
        {
            // Phase 3 empty-batch CP_NOP elision: batches containing only UseResource/UseHeap or
            // emitter-elided empty render passes produce 0 PM4 segments (zero GPU memory accesses).
            // Unpin Phase-1 pre-pinned leases so `active_leases` can never leak, disarm LRZ/VSC
            // commit pins, and reuse `last_submitted_fence` without submitting a CP_NOP IB.
            let reused_fence = g.last_submitted_fence;
            d.drain_pending_destroys(&mut g, true, None);
            if scoped_imports.capacity() <= 1024 {
                scoped_imports.clear();
                g.scoped_imports_scratch = scoped_imports;
            }
            g.managed_roots_phase3.clear();
            let mut elided_leases = prepared_submit.into_leases();
            let mut elided_unlocked_frees = Vec::new();
            if pre_pin_leases {
                let freed = g.registry.unpin_prepared_leases(&elided_leases);
                if d.has_unlocked_free_tunnel() {
                    g.finish_retired_tokens_collecting(freed, Some(&mut elided_unlocked_frees));
                } else {
                    g.finish_retired_tokens(freed);
                }
            }
            direct_ring_pin.abort_locked(&mut g);
            lrz_commit_pin.disarm_locked(&mut g);
            vsc_commit_pin.disarm_locked(&mut g);
            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
            drop(borrowed_pm4);
            drop(g);
            let _ = d.run_unlocked_bo_frees(elided_unlocked_frees);
            if needs_reclaim {
                reclaim_deferred_bo_free_budget(dev);
            }
            elided_leases.clear();
            if let Ok(mut bp) = d.pools.lock() {
                if bp.lease_set_pool.len() < MAX_POOLED_PLANS {
                    bp.lease_set_pool.push(elided_leases);
                }
            }
            unsafe {
                *out_fence_value = reused_fence;
            }
            return NM_V2_OK;
        }

        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let fence = {
            let submit_res = if let Some((slice_start, used_bytes, ib1_bytes, _seg_flags)) = direct_emit_out {
                // P2 zero-copy fast path: PM4 IB1 + patched IB2 already live in `Pm4RingArena`!
                // Zero TLS copy, zero `validate_and_slice_segments_with_ib2`, zero Vec allocs.
                if let Some((connect, selector)) = d.wait_fence_handle {
                    if !pre_pin_leases {
                        g.registry.pin_prepared_leases(prepared_submit.leases());
                    }
                    direct_ring_pin.disarm();
                    let prep = match g.backend.prepare_submit_direct_ring_with_manifest(
                        slice_start,
                        used_bytes,
                        ib1_bytes,
                        &scoped_imports,
                        None,
                        5_000_000_000,
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                            g.finish_retired_tokens(freed);
                            drop(borrowed_pm4);
                            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                            g.last_error = format!("prepare_submit_direct_ring failed: {:?}", e);
                            drop(g);
                            if needs_reclaim {
                                reclaim_deferred_bo_free_budget(dev);
                            }
                            return NM_V2_ERR_BACKEND;
                        }
                    };
                    drop(borrowed_pm4);
                    let submit_gen = g.begin_unlocked_submit();
                    drop(g);
                    // SAFETY: this device owns the live tunnel and the matching preparation.
                    let outcome = unsafe {
                        backend_xnu_adreno::execute_prepared_submit_tunnel_raw(connect, selector, &prep)
                    };
                    g = match d.inner.lock() {
                        Ok(guard) => guard,
                        Err(_) => return NM_V2_ERR_FAULT,
                    };
                    let last_for_gen = g.end_unlocked_submit(submit_gen);
                    let r = g.backend.finish_prepared_submit(prep, outcome);
                    match r {
                        Ok(f) => {
                            if submit_gen != g.registry.address_space_generation() as u32 && last_for_gen {
                                g.flush_pending_submit_bo_frees_for_gen(submit_gen, None);
                            }
                            (f, true)
                        }
                        Err(e) => {
                            if last_for_gen {
                                g.flush_pending_submit_bo_frees_for_gen(submit_gen, None);
                            }
                            let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                            g.finish_retired_tokens(freed);
                            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                            g.last_error = format!("submit_direct_ring failed: {:?}", e);
                            drop(g);
                            if needs_reclaim {
                                reclaim_deferred_bo_free_budget(dev);
                            }
                            return NM_V2_ERR_BACKEND;
                        }
                    }
                } else {
                    direct_ring_pin.abort_locked(&mut g);
                    g.last_error = "direct ring path requires tunnel wait_fence_handle".to_string();
                    return NM_V2_ERR_BACKEND;
                }
            } else if seg_res.segment_count == 0 {
                direct_ring_pin.abort_locked(&mut g);
                // Empty batch: emit a minimal CP_NOP IB so fence ordering still advances cleanly.
                let nop = [0x7010_0001u32, 0u32];
                let r = g
                    .backend
                    .submit_ibs_with_manifest(&[&nop], &scoped_imports, None, 5_000_000_000);
                drop(borrowed_pm4);
                match r {
                    Ok(f) => (f, pin_in_phase1),
                    Err(e) => {
                        if pin_in_phase1 {
                            let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                            g.finish_retired_tokens(freed);
                        }
                        let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                        let err = record_submit_error(&mut g, &e);
                        drop(g);
                        if needs_reclaim {
                            reclaim_deferred_bo_free_budget(dev);
                        }
                        return err;
                    }
                }
            } else {
                direct_ring_pin.abort_locked(&mut g);
                // P1-2 + NM02 G2-2: Validate C++ emitter pointers (IB1 + IB2 + patches) before
                // constructing Rust slices so malformed/corrupt FFI output can never UB or panic.
                if seg_res.segments.is_null()
                    || (seg_res.word_count > 0 && seg_res.words.is_null())
                    || (seg_res.ib2_word_count > 0 && seg_res.ib2_words.is_null())
                    || (seg_res.ib2_patch_count > 0 && seg_res.ib2_patches.is_null())
                {
                    let sc = seg_res.segment_count;
                    let wc = seg_res.word_count;
                    let i2w = seg_res.ib2_word_count;
                    let i2p = seg_res.ib2_patch_count;
                    if pre_pin_leases {
                        let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                        g.finish_retired_tokens(freed);
                    }
                    g.last_error = format!(
                        "pm4 emitter returned null ptrs segs={} words={} ib2_words={} ib2_patches={}",
                        sc, wc, i2w, i2p
                    );
                    drop(g);
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_EMIT;
                }
                let all_words = if seg_res.word_count == 0 {
                    &[]
                } else {
                    unsafe { core::slice::from_raw_parts(seg_res.words, seg_res.word_count as usize) }
                };
                let segs = unsafe {
                    core::slice::from_raw_parts(seg_res.segments, seg_res.segment_count as usize)
                };
                let ib2_words = if seg_res.ib2_word_count == 0 {
                    &[]
                } else {
                    unsafe {
                        core::slice::from_raw_parts(seg_res.ib2_words, seg_res.ib2_word_count as usize)
                    }
                };
                let ib2_patches = if seg_res.ib2_patch_count == 0 {
                    &[]
                } else {
                    unsafe {
                        core::slice::from_raw_parts(
                            seg_res.ib2_patches,
                            seg_res.ib2_patch_count as usize,
                        )
                    }
                };
                let Ok((slices, per_seg_patches)) =
                    validate_and_slice_segments_with_ib2(all_words, segs, ib2_words, ib2_patches)
                else {
                    let sc = seg_res.segment_count;
                    let wc = seg_res.word_count;
                    let i2w = seg_res.ib2_word_count;
                    let i2p = seg_res.ib2_patch_count;
                    if pre_pin_leases {
                        let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                        g.finish_retired_tokens(freed);
                    }
                    g.last_error = format!(
                        "pm4 emitter invalid segment/ib2 slice segs={} words={} ib2_words={} ib2_patches={}",
                        sc, wc, i2w, i2p
                    );
                    drop(g);
                    reclaim_deferred_bo_free_budget(dev);
                    return NM_V2_ERR_EMIT;
                };
                let has_compute = segs.iter().any(|s| (s.flags & 0x8u32) != 0);
                let has_render = segs.iter().any(|s| (s.flags & 0x20u32) != 0);
                let has_shaders = has_compute || has_render;
                let dump_min = diag.dump_min;
                let dump_max = diag.dump_max;
                let dump_custom_range = diag.dump_custom_range;
                let dump_large_cs_min = diag.dump_large_cs_min;
                let match_large_cs = dump_large_cs_min > 0
                    && has_compute
                    && frozen.command_count >= dump_large_cs_min;
                let dump_render_only = diag.dump_render_only;
                if let Some(dir) = dump_pm4_dir {
                    if match_large_cs
                        || (next_id >= dump_min
                            && next_id <= dump_max
                            && (!dump_render_only || has_render)
                            && (dump_custom_range || has_shaders))
                    {
                        static DUMPED_LARGE_CS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        let allow_dump = if match_large_cs {
                            DUMPED_LARGE_CS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6
                        } else {
                            true
                        };
                        if allow_dump {
                            use std::io::Write;
                            let _ = std::fs::create_dir_all(dir);
                            let sync_write = |path: &str, data: &[u8]| {
                                if let Ok(mut f) = std::fs::File::create(path) {
                                    let _ = f.write_all(data);
                                    let _ = f.sync_all();
                                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                                    {
                                        use std::os::unix::io::AsRawFd;
                                        unsafe {
                                            unsafe extern "C" {
                                                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
                                            }
                                            let _ = fcntl(f.as_raw_fd(), 51 /* F_FULLFSYNC */);
                                        }
                                    }
                                }
                            };
                            let pm4_path = format!("{}/batch_{:04}.pm4", dir, next_id);
                            let bytes: Vec<u8> = all_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                            sync_write(&pm4_path, &bytes);
                            let txt_path = format!("{}/batch_{:04}.txt", dir, next_id);
                            let mut info = format!(
                                "batch_id={} cmds={} leases={} words={} segs={} scoped_imports={} has_compute={} has_render={} gmem={} sysmem={}\n",
                                next_id, frozen.command_count, prepared_submit.leases().len(), all_words.len(), slices.len(),
                                scoped_imports.len(), has_compute, has_render,
                                frozen.telemetry.gmem_pass_count, frozen.telemetry.sysmem_pass_count
                            );
                            for (si, seg) in segs.iter().enumerate() {
                                info.push_str(&format!("seg[{}]: start={} count={} flags=0x{:x}\n", si, seg.word_offset, seg.word_count, seg.flags));
                            }
                            for (tok, acc) in prepared_submit.leases().iter() {
                                if let Ok(meta) = g.registry.get_live(tok) {
                                    let res = meta.descriptor;
                                    info.push_str(&format!(
                                        "lease tok={} gen={} va=0x{:x} sz=0x{:x} acc=0x{:x} coh={:?}\n",
                                        tok.id, tok.generation, res.gpu_addr.va, res.gpu_addr.size_bytes, acc, res.visibility.coherency_mode
                                    ));
                                }
                            }
                            sync_write(&txt_path, info.as_bytes());
                            #[cfg(any(target_os = "macos", target_os = "ios"))]
                            if let Ok(df) = std::fs::File::open(dir) {
                                use std::os::unix::io::AsRawFd;
                                unsafe {
                                    unsafe extern "C" {
                                        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
                                    }
                                    let _ = fcntl(df.as_raw_fd(), 51 /* F_FULLFSYNC */);
                                }
                            }
                        }
                    }
                }
                let skip_batch_id = diag.skip_batch_id;
                let skip_huge_words = diag.skip_huge_words;
                if dump_commit {
                    eprintln!(
                        "[NM-V2-RUST] COMMIT-STEP3 batch_id={} segs={} words={} scoped_imports={} has_compute={} has_render={}",
                        next_id,
                        slices.len(),
                        all_words.len(),
                        scoped_imports.len(),
                        has_compute,
                        has_render
                    );
                }
                let use_nop = slices.is_empty()
                    || (skip_compute && has_compute)
                    || (skip_shaders && has_shaders)
                    || skip_batch_id == Some(next_id)
                    || (skip_huge_words > 0 && all_words.len() > skip_huge_words);
                let nop = [0x7010_0001u32, 0u32];
                let submit_segs: Vec<IbSubmitSegment<'_>> = if use_nop {
                    if dump_commit && ((skip_compute && has_compute) || (skip_shaders && has_shaders)) {
                        eprintln!("[NM-V2-RUST] COMMIT-SKIPPED shader IB (cs={} rp={}) -> CP_NOP", has_compute, has_render);
                    }
                    vec![IbSubmitSegment {
                        ib1_words: &nop,
                        ib2_words: &[],
                        ib2_patches: &[],
                    }]
                } else {
                    if dump_commit {
                        eprintln!("[NM-V2-RUST] COMMIT-STEP4 calling submit_ib_segments_with_manifest...");
                    }
                    slices
                        .iter()
                        .zip(per_seg_patches.iter())
                        .map(|(&ib1_w, patches)| IbSubmitSegment {
                            ib1_words: ib1_w,
                            ib2_words,
                            ib2_patches: patches.as_slice(),
                        })
                        .collect()
                };
                if let Some((connect, selector)) = d.wait_fence_handle {
                    // Leases were already pinned in `prepare_and_pin_submit_in_place_with_scratch`
                    // (when `pre_pin_leases == true`); prepare PM4 ring/IB BOs under `d.inner`,
                    // then RELEASE `d.inner` during the blocking IOKit submit ioctl so concurrent
                    // alloc/view/completion threads never stall behind kernel ring submission!
                    if !pre_pin_leases {
                        g.registry.pin_prepared_leases(prepared_submit.leases());
                    }
                    let prep = match g.backend.prepare_submit_ib_segments_with_manifest(
                        &submit_segs,
                        &scoped_imports,
                        None,
                        5_000_000_000,
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                            g.finish_retired_tokens(freed);
                            drop(borrowed_pm4);
                            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                            g.last_error = format!("prepare_submit_ibs failed: {:?}", e);
                            drop(g);
                            if needs_reclaim {
                                reclaim_deferred_bo_free_budget(dev);
                            }
                            return NM_V2_ERR_BACKEND;
                        }
                    };
                    drop(borrowed_pm4);
                    let submit_gen = g.begin_unlocked_submit();
                    drop(g);
                    // SAFETY: this device owns the live tunnel and the matching preparation.
                    let outcome = unsafe {
                        backend_xnu_adreno::execute_prepared_submit_tunnel_raw(connect, selector, &prep)
                    };
                    g = match d.inner.lock() {
                        Ok(guard) => guard,
                        Err(_) => return NM_V2_ERR_FAULT,
                    };
                    let last_for_gen = g.end_unlocked_submit(submit_gen);
                    let r = g.backend.finish_prepared_submit(prep, outcome);
                    if dump_commit {
                        eprintln!("[NM-V2-RUST] COMMIT-STEP5 unlocked submit_ib_segments_with_manifest returned {:?}", r);
                    }
                    match r {
                        Ok(f) => {
                            if submit_gen != g.registry.address_space_generation() as u32 && last_for_gen {
                                g.flush_pending_submit_bo_frees_for_gen(submit_gen, None);
                            }
                            (f, true)
                        }
                        Err(e) => {
                            if last_for_gen {
                                g.flush_pending_submit_bo_frees_for_gen(submit_gen, None);
                            }
                            let freed = g.registry.unpin_prepared_leases(prepared_submit.leases());
                            g.finish_retired_tokens(freed);
                            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                            let err = record_submit_error(&mut g, &e);
                            drop(g);
                            if needs_reclaim {
                                reclaim_deferred_bo_free_budget(dev);
                            }
                            return err;
                        }
                    }
                } else {
                    let r = g.backend.submit_ib_segments_with_manifest(
                        &submit_segs,
                        &scoped_imports,
                        None,
                        5_000_000_000,
                    );
                    drop(borrowed_pm4);
                    if dump_commit {
                        eprintln!("[NM-V2-RUST] COMMIT-STEP5 submit_ib_segments_with_manifest returned {:?}", r);
                    }
                    match r {
                        Ok(f) => (f, false),
                        Err(e) => {
                            let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                            let err = record_submit_error(&mut g, &e);
                            drop(g);
                            if needs_reclaim {
                                reclaim_deferred_bo_free_budget(dev);
                            }
                            return err;
                        }
                    }
                }
            };
            submit_res
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        let (fence, leases_already_pinned) = fence;

        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        let (fence, leases_already_pinned) = {
            let nop = [0x7010_0001u32, 0u32];
            match g
                .backend
                .submit_ibs_with_manifest(&[&nop], &scoped_imports, None, 5_000_000_000)
            {
                Ok(f) => (f, false),
                Err(e) => {
                    let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
                    let err = record_submit_error(&mut g, &e);
                    drop(g);
                    if needs_reclaim {
                        reclaim_deferred_bo_free_budget(dev);
                    }
                    return err;
                }
            }
        };

        if scoped_imports.capacity() <= 1024 {
            scoped_imports.clear();
            g.scoped_imports_scratch = scoped_imports;
        }
        // R15-1: Mark GPU-written Managed NoCopy views & roots `GpuDirty` strictly AFTER
        // kernel submit succeeds (so aborted Phase 2 or failed submit never leaves stale `GpuDirty`).
        if !g.managed_roots_phase3.is_empty() {
            for (tok, access) in prepared_submit.leases().iter() {
                if (access & metal_plan::ACCESS_WRITE) != 0 {
                    let root_tok = g.root_bo_token(tok);
                    if g.managed_roots_phase3.contains(&root_tok.id) {
                        g.cache.mark_gpu_written(tok);
                        if root_tok != tok {
                            g.cache.mark_gpu_written(root_tok);
                        }
                    }
                }
            }
            g.managed_roots_phase3.clear();
        }
        // Record per-resource last_use_fence on every root BO (including views) in this batch.
        for (tok, _) in prepared_submit.leases().iter() {
            let root_tok = g.root_bo_token(tok);
            let slot = g.root_last_use_fence.entry(root_tok.id).or_insert(0);
            if fence.value > *slot {
                *slot = fence.value;
            }
        }
        // Infallibly bind pre-validated leases & inflight slot to the live kernel fence.
        {
            let DeviceInner {
                ref mut registry,
                ref mut lifecycle,
                ..
            } = *g;
            if !frozen.ubwc_flags_initialized.is_empty() {
                for &tok_id in &frozen.ubwc_flags_initialized {
                    registry.clear_needs_ubwc_flag_init(tok_id);
                }
            }
            if leases_already_pinned {
                #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
                lifecycle.commit_pinned_fast(prepared_submit, fence);
                #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
                lifecycle.commit_pinned(registry, prepared_submit, fence);
            } else {
                lifecycle.commit_prepared(registry, prepared_submit, fence);
            }
        }
        g.submitted_fences.insert(fence.value, fence);
        g.last_submitted_fence = g.last_submitted_fence.max(fence.value);
        let cur_gen = g.registry.address_space_generation() as u32;
        g.flush_pending_submit_bo_frees_for_gen(cur_gen, Some(fence.value));
        d.submitted_fence.store(g.last_submitted_fence, Ordering::Release);
        d.drain_pending_destroys(&mut g, true, None);
        unsafe {
            *out_fence_value = fence.value;
        }
        g.telemetry.gmem_pass_count = g
            .telemetry
            .gmem_pass_count
            .saturating_add(frozen.telemetry.gmem_pass_count);
        g.telemetry.gmem_fused_pass_count = g
            .telemetry
            .gmem_fused_pass_count
            .saturating_add(frozen.telemetry.gmem_fused_pass_count);
        g.telemetry.sysmem_pass_count = g
            .telemetry
            .sysmem_pass_count
            .saturating_add(frozen.telemetry.sysmem_pass_count);
        g.telemetry.ubwc_pass_count = g
            .telemetry
            .ubwc_pass_count
            .saturating_add(frozen.telemetry.ubwc_pass_count);
        g.telemetry.cache_clean_calls = g
            .telemetry
            .cache_clean_calls
            .saturating_add(frozen.telemetry.cache_clean_calls);
        g.telemetry.cache_clean_bytes = g
            .telemetry
            .cache_clean_bytes
            .saturating_add(frozen.telemetry.cache_clean_bytes);
        #[cfg(any(test, feature = "host-mock"))]
        {
            g.last_frozen_batch_bytes.clear();
            g.last_frozen_batch_bytes.extend_from_slice(&frozen.batch_bytes);
            g.last_frozen_as_gen = as_gen;
            d.checkin_wire_buf(core::mem::take(&mut frozen.batch_bytes));
        }
        g.telemetry.submit_count = g.telemetry.submit_count.saturating_add(1);
        d.submit_seq_atomic.store(g.telemetry.submit_count, Ordering::Relaxed);
        g.telemetry.last_submit_ns = g.start_time.elapsed().as_nanos() as u64;
        lrz_commit_pin.disarm_locked(&mut g);
        vsc_commit_pin.disarm_locked(&mut g);
        let prof_submit_id = g.telemetry.submit_count;
        let prof_submit_us = prof_t3.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let _ = (prof_ser_us, prof_emit_us, prof_clean_us, prof_submit_us, prof_p1a_us, prof_p1b_us, prof_dedup_us, prof_clean_cnt, prof_clean_bytes, prof_lease_cnt, prof_cmd_cnt);
        let _ = (prof_ts_va, prof_ts_cpu, prof_ts_tok, prof_submit_id, prof_from_trigger, &prof_trigger_path, &fb_adapt_cfg);
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        {
            if fb_adapt_captured.0 {
                g.linear_fb_adapt.seen_candidate = true;
            }
            if !fb_adapt_captured.1.is_empty() && g.linear_fb_adapt.pending.is_none() {
                for pr in &fb_adapt_captured.1 {
                    g.linear_fb_adapt.upsert(pr.sig, false, 0, 30);
                }
                g.linear_fb_adapt.pending = Some((fence.value, fb_adapt_captured.1));
            }
        }
        let needs_reclaim = g.pending_fence_bo_free_bytes > 0;
        drop(g);
        if needs_reclaim {
            reclaim_deferred_bo_free_budget(dev);
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        if let Some((entries, total_slots, b_start, b_end)) = prof_captured {
            if let Some(ptok) = prof_ts_tok {
                let _ = nm_v2_wait_fence(dev, fence.value, 5_000_000_000);
                if let Ok(mut g2) = d.inner.lock() {
                    let _ = g2.backend.make_cpu_visible(ptok);
                    let ts = unsafe { core::slice::from_raw_parts(prof_ts_cpu as *const u64, 2048) };
                    let to_us = |s: u32, e: u32| -> f64 {
                        if (s as usize) < 2048 && (e as usize) < 2048 && ts[e as usize] >= ts[s as usize] {
                            (ts[e as usize] - ts[s as usize]) as f64 / 19.2
                        } else {
                            0.0
                        }
                    };
                    let total_us = to_us(b_start, b_end);
                    let mut sum_rp_gmem = 0.0f64;
                    let mut sum_rp_sys = 0.0f64;
                    let mut sum_cs = 0.0f64;
                    let mut sum_cs_ind = 0.0f64;
                    let mut sum_blit = 0.0f64;
                    let mut total_draws = 0u32;
                    let mut total_bar = 0u32;
                    let mut sum_gaps = 0.0f64;
                    let mut prev_slot = b_start;
                    for e in &entries {
                        if e.kind == 7 {
                            continue;
                        }
                        if prev_slot != u32::MAX && e.ts_start_slot != u32::MAX {
                            sum_gaps += to_us(prev_slot, e.ts_start_slot);
                        }
                        if e.ts_end_slot != u32::MAX {
                            prev_slot = e.ts_end_slot;
                        }
                        let us = to_us(e.ts_start_slot, e.ts_end_slot);
                        total_bar += e.barriers_before;
                        match e.kind {
                            1 | 6 => { sum_rp_gmem += us; if e.kind == 1 { total_draws += e.draws as u32; } }
                            2 => { sum_rp_sys += us; total_draws += e.draws as u32; }
                            3 => { sum_cs += us; }
                            4 => { sum_blit += us; }
                            5 => { sum_cs_ind += us; }
                            _ => {}
                        }
                    }
                    let tail_us = if prev_slot != u32::MAX && b_end != u32::MAX {
                        to_us(prev_slot, b_end)
                    } else {
                        0.0
                    };
                    let sum_passes = sum_rp_gmem + sum_rp_sys + sum_cs + sum_cs_ind + sum_blit;
                    let mut report = String::with_capacity(4096);
                    use std::fmt::Write as _;
                    let ctrs_on = nm_prof_ctrs_on() || prof_want_ctrs;
                    let ctr_at = |slot: u32| -> Option<[u64; 26]> {
                        if !ctrs_on || (slot as usize) >= 2048 {
                            return None;
                        }
                        let base = (prof_ts_cpu + 16 * 1024 + (slot as usize) * 208) as *const u32;
                        let dw = unsafe { core::slice::from_raw_parts(base, 52) };
                        let mut v = [0u64; 26];
                        for i in 0..26 {
                            v[i] = (dw[2 * i] as u64) | ((dw[2 * i + 1] as u64) << 32);
                        }
                        Some(v)
                    };
                    let ctr_str = |s: u32, e: u32| -> String {
                        match (ctr_at(s), ctr_at(e)) {
                            (Some(a), Some(b)) => {
                                let d = |i: usize| b[i].wrapping_sub(a[i]) as f64;
                                if nm_prof_ctrs_geom() {
                                    format!(
                                        " | gctr pcB={:.2}M pcVfd={:.2}M pcVpc={:.2}M pcIdx={:.2}M pcDi={:.2}M liveP={:.2}M iaP={:.2}M vfdB={:.2}M vfdU={:.2}M vfdVpc={:.2}M vfdSpI={:.2}M vfdSpA={:.2}M vpcB={:.2}M vpcSp={:.2}M vpcPos={:.2}M vpcTse={:.2}M vpcCcu={:.2}M tseB={:.2}M tseRas={:.2}M visP={:.2}M rbB={:.2}M rbCcu={:.2}M zW={:.2}M zP={:.2}M zF={:.2}M gx={:.3}M",
                                        d(0) / 1e6, d(1) / 1e6, d(2) / 1e6, d(3) / 1e6, d(4) / 1e6, d(5) / 1e6, d(6) / 1e6,
                                        d(7) / 1e6, d(8) / 1e6, d(9) / 1e6, d(10) / 1e6, d(11) / 1e6,
                                        d(12) / 1e6, d(13) / 1e6, d(14) / 1e6, d(15) / 1e6, d(16) / 1e6,
                                        d(17) / 1e6, d(18) / 1e6, d(19) / 1e6,
                                        d(20) / 1e6, d(21) / 1e6, d(22) / 1e6, d(23) / 1e6, d(24) / 1e6,
                                        d(25) / 1e6
                                    )
                                } else {
                                    format!(
                                        " | ctr alu={:.2}M h={:.2}M efu={:.2}M tex={:.2}M gm={:.3}M pix={:.3}M spb={:.2}M aluw={:.2}M stTP={:.2}M nonx={:.2}M csEU={:.2}M fsEU={:.2}M wctx={:.2}M stU={:.2}M tpb={:.2}M l1r={:.2}M l1m={:.2}M tpx={:.2}M rdTP={:.1}MB rdSP={:.1}MB rd={:.1}MB wr={:.1}MB gx={:.3}M",
                                        d(5) / 1e6, d(6) / 1e6, d(7) / 1e6, d(8) / 1e6, d(9) / 1e6, d(10) / 1e6,
                                        d(0) / 1e6, d(1) / 1e6, d(3) / 1e6, d(4) / 1e6, d(11) / 1e6, d(12) / 1e6,
                                        d(13) / 1e6, d(14) / 1e6, d(15) / 1e6, d(16) / 1e6, d(17) / 1e6, d(18) / 1e6,
                                        d(19) * 32.0 / 1e6, d(20) * 32.0 / 1e6, (d(21) + d(22)) * 32.0 / 1e6,
                                        (d(23) + d(24)) * 32.0 / 1e6, d(25) / 1e6
                                    )
                                }
                            }
                            _ => String::new(),
                        }
                    };
                    if ctrs_on {
                        let _ = writeln!(report, "[NM-PROF-CTR sub=#{} total_us={:.1}]{}", prof_submit_id, total_us, ctr_str(b_start, b_end));
                    }
                    let _ = writeln!(
                        report,
                        "[NM-PROF pid={} sub=#{} fence={}] total={:.2}ms (gmem={:.2}ms sys={:.2}ms cs={:.2}ms cs_ind={:.2}ms blit={:.2}ms gaps={:.2}ms tail={:.2}ms other={:.2}ms) entries={} slots={} draws={} bar={} | cpu_us(plan={}[p1a={},p1b={},dd={}] ser={} emit={} clean={} sub={}) cleans={}({}KB) leases={} cmds={}",
                        std::process::id(),
                        prof_submit_id,
                        fence.value,
                        total_us / 1000.0,
                        sum_rp_gmem / 1000.0,
                        sum_rp_sys / 1000.0,
                        sum_cs / 1000.0,
                        sum_cs_ind / 1000.0,
                        sum_blit / 1000.0,
                        sum_gaps / 1000.0,
                        tail_us / 1000.0,
                        (total_us - sum_passes) / 1000.0,
                        entries.len(),
                        total_slots,
                        total_draws,
                        total_bar,
                        prof_plan_us,
                        prof_p1a_us,
                        prof_p1b_us,
                        prof_dedup_us,
                        prof_ser_us,
                        prof_emit_us,
                        prof_clean_us,
                        prof_submit_us,
                        prof_clean_cnt,
                        prof_clean_bytes / 1024,
                        prof_lease_cnt,
                        prof_cmd_cnt
                    );
                    if !prof_clean_top.is_empty() {
                        prof_clean_top.sort_by(|a, b| b.2.cmp(&a.2));
                        let mut top_s = String::from("  CLEAN_TOP:");
                        for &(tid, kind, sz, coh, mgd) in prof_clean_top.iter().take(6) {
                            let _ = write!(
                                top_s,
                                " tok={}k{}={}KB(c{},m{})",
                                tid,
                                kind,
                                sz / 1024,
                                coh,
                                u8::from(mgd)
                            );
                        }
                        let _ = writeln!(report, "{}", top_s);
                    }
                    let mut prev_end_slot = b_start;
                    for (idx, e) in entries.iter().enumerate() {
                        if e.kind == 7 {
                            let us = to_us(e.ts_start_slot, e.ts_end_slot);
                            let est_all_ms = (us * (e.tiles as f64)) / 1000.0;
                            let _ = writeln!(
                                report,
                                "  #{:02} TILE-SUB {:4}x{:<4} mrt={} tiles={:<2} phase={:<2} -> {:7.1} us (x{} ~ {:5.2}ms)",
                                idx, e.width, e.height, e.mrt, e.tiles, e.draws, us, e.tiles, est_all_ms
                            );
                            continue;
                        }
                        let gap_us = if prev_end_slot != u32::MAX && e.ts_start_slot != u32::MAX {
                            to_us(prev_end_slot, e.ts_start_slot)
                        } else {
                            0.0
                        };
                        if e.ts_end_slot != u32::MAX {
                            prev_end_slot = e.ts_end_slot;
                        }
                        let us = to_us(e.ts_start_slot, e.ts_end_slot);
                        if us >= 100.0 || gap_us >= 100.0 || entries.len() <= 30 || prof_from_trigger {
                            let kind_s = match e.kind {
                                1 => match e.flags & 3 {
                                    3 => "GMEM+VSC+LRZ",
                                    1 => "GMEM+VSC",
                                    2 => "GMEM+LRZ",
                                    _ => "GMEM",
                                },
                                2 => if (e.flags & 2) != 0 { "SYS+LRZ" } else { "SYSMEM" },
                                3 => "COMPUTE",
                                4 => match e.c0_fmt {
                                    20 => "BLIT_FILL",
                                    21 => "BLIT_CBUF",
                                    22 => "BLIT_B2T",
                                    23 => "BLIT_T2B",
                                    24 => "BLIT_CTEX",
                                    25 => "BLIT_CLRT",
                                    26 => "BLIT_MIPS",
                                    _ => "BLIT",
                                },
                                5 => "CS_IND",
                                6 => "VSC-BIN",
                                _ => "OTHER",
                            };
                            let c0_lay = if (e.flags & 8) != 0 { "UBWC" } else if (e.flags & 16) != 0 { "T63" } else { "LIN" };
                            let ds_s = if (e.flags & 4) != 0 {
                                format!("ds=f{}/{}{}{}", e.ds_fmt, if (e.flags & 32) != 0 { "U" } else { "T" }, if (e.flags & 64) != 0 { "L" } else { "" }, if (e.flags & 128) != 0 { "S" } else { "" })
                            } else {
                                "ds=none".to_string()
                            };
                            let fs_s = if e.kind == 1 || e.kind == 2 {
                                let fr = e.fs_stats & 0x3F;
                                let hr = (e.fs_stats >> 6) & 0x3F;
                                let il = (e.fs_stats >> 17) & 0xFF;
                                format!(
                                    " fs={}/{}i{}{}{}{}{}{}",
                                    fr,
                                    hr,
                                    il,
                                    if (e.fs_stats & (1 << 13)) != 0 { " W64" } else { " W128" },
                                    if (e.fs_stats & (1 << 12)) != 0 { " SP" } else { "" },
                                    if (e.fs_stats & (1 << 14)) != 0 { " LZ" } else { "" },
                                    if (e.fs_stats & (1 << 15)) != 0 { " KL" } else { "" },
                                    if (e.fs_stats & (1 << 16)) != 0 { " PF" } else { "" },
                                )
                            } else if e.kind == 3 || e.kind == 5 {
                                let fr = e.fs_stats & 0x3F;
                                let sh = (e.fs_stats >> 6) & 0x3F;
                                let il = (e.fs_stats >> 17) & 0x3FF;
                                format!(
                                    " cs={}/sh{}i{}{} tpg={}{}",
                                    fr,
                                    sh,
                                    il,
                                    if (e.fs_stats & (1 << 13)) != 0 { " W64" } else { " W128" },
                                    e.c0_fmt,
                                    if (e.fs_stats & (1 << 12)) != 0 { " SP" } else { "" },
                                )
                            } else {
                                String::new()
                            };
                            let _ = writeln!(
                                report,
                                "  #{:02} {:8} {:4}x{:<4} mrt={} tiles={:<2} draws={:<4} c0=f{}/{}{}{} {} bar={} gap={:6.1}us fl={}{}{}{} -> {:7.1} us",
                                idx, kind_s, e.width, e.height, e.mrt, e.tiles, e.draws,
                                e.c0_fmt, c0_lay, if (e.flags & 256) != 0 { "L" } else { "" }, if (e.flags & 512) != 0 { "S" } else { "" },
                                ds_s, e.barriers_before, gap_us,
                                if (e.flags & 1024) != 0 { "F" } else { "." },
                                if (e.flags & 2048) != 0 { "B" } else { "." },
                                if (e.flags & 4096) != 0 { "R" } else { "." },
                                fs_s,
                                us
                            );
                            if ctrs_on {
                                let c = ctr_str(e.ts_start_slot, e.ts_end_slot);
                                if !c.is_empty() {
                                    if report.ends_with('\n') {
                                        report.pop();
                                    }
                                    let _ = writeln!(report, "{}", c);
                                }
                            }
                        }
                    }
                    if prof_from_trigger {
                        let tmp_dir = std::env::temp_dir();
                        let _ = std::fs::write(tmp_dir.join(format!("nm_prof_dump_{}.txt", std::process::id())), &report);
                        let _ = std::fs::write(tmp_dir.join(format!("nm_prof_dump_{}_{}.txt", std::process::id(), prof_submit_id)), &report);
                        let _ = std::fs::write(tmp_dir.join("nm_prof_dump.txt"), &report);
                        let dump_path = format!("/tmp/nm_prof_dump_{}.txt", std::process::id());
                        let _ = std::fs::write(&dump_path, &report);
                        let _ = std::fs::write("/tmp/nm_prof_dump.txt", &report);
                        if let Some(ref tp) = prof_trigger_path {
                            let _ = std::fs::remove_file(tp);
                        }
                    } else {
                        eprint!("{}", report);
                    }
                }
            }
        }
        NM_V2_OK
    })
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_host_test_copy_last_frozen_batch(
    dev: *mut NmV2Device,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
    out_as_gen: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || out_len.is_null() || out_as_gen.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let n = g.last_frozen_batch_bytes.len();
        unsafe {
            *out_len = n;
            *out_as_gen = g.last_frozen_as_gen;
        }
        if n == 0 {
            return NM_V2_OK;
        }
        if out_buf.is_null() || buf_cap < n {
            return NM_V2_ERR_INVALID_ARG;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(g.last_frozen_batch_bytes.as_ptr(), out_buf, n);
        }
        NM_V2_OK
    })
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_host_test_set_dpu_ubwc_mode(dev: *mut NmV2Device, mode: u32) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || mode > 2 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let shift = backend_xnu_adreno::abi::params_flags::DPU_UBWC_MODE_SHIFT;
        let mask = backend_xnu_adreno::abi::params_flags::DPU_UBWC_MODE_MASK << shift;
        let Ok(tr) = g.backend.mock_controls() else { return NM_V2_ERR_BACKEND; };
        *tr.params_flags = (*tr.params_flags & !mask) | ((mode & 3) << shift);
        let _ = g.backend.query_dpu_ubwc_scanout_mode();
        NM_V2_OK
    })
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_host_test_ubwc_mock_stats(
    dev: *mut NmV2Device,
    out_paired_count: *mut u32,
    out_unpair_count: *mut u32,
    out_last_unpair_handle: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let tr = g.backend.transport();
        unsafe {
            if !out_paired_count.is_null() {
                *out_paired_count = tr.ubwc_comp_by_anchor.len() as u32;
            }
            if !out_unpair_count.is_null() {
                *out_unpair_count = tr.ubwc_unpair_handles.len() as u32;
            }
            if !out_last_unpair_handle.is_null() {
                *out_last_unpair_handle = tr.ubwc_unpair_handles.last().copied().unwrap_or(0);
            }
        }
        NM_V2_OK
    })
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_host_test_ubwc_inject_no_resources(dev: *mut NmV2Device, count: u32) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let Ok(tr) = g.backend.mock_controls() else { return NM_V2_ERR_BACKEND; };
        *tr.ubwc_pair_no_resources_remaining = count;
        NM_V2_OK
    })
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_host_test_ubwc_set_ubw0_unsupported(dev: *mut NmV2Device, unsupported: u32) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let Ok(tr) = g.backend.mock_controls() else { return NM_V2_ERR_BACKEND; };
        *tr.ubw0_unsupported = unsupported != 0;
        NM_V2_OK
    })
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_host_test_resource_kernel_handle(dev: *mut NmV2Device, token_id: u64) -> u64 {
    if dev.is_null() || token_id == 0 {
        return 0;
    }
    let d = unsafe { &*dev };
    let Ok(g) = d.inner.lock() else {
        return 0;
    };
    let root_tok = g.root_bo_token(token_from_raw(token_id, 0, 0, 0));
    g.backend.bo_kernel_handle(root_tok.id).unwrap_or(0)
}

const DEFAULT_WAIT_SPIN_US: u64 = 15;
const MAX_WAIT_SPIN_US: u64 = 500;

#[allow(dead_code)]
fn parse_wait_spin_budget_ns(env_val: Option<&str>) -> u64 {
    let us = env_val
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_WAIT_SPIN_US)
        .min(MAX_WAIT_SPIN_US);
    us.saturating_mul(1000)
}

#[allow(dead_code)]
fn remaining_timeout_after_spin(timeout_ns: u64, elapsed_ns: u64) -> u64 {
    if timeout_ns == 0 {
        0
    } else {
        timeout_ns.saturating_sub(elapsed_ns).max(1)
    }
}

#[allow(dead_code)]
fn status_page_can_spin(flags: u32, submitted: u32, fence_u32: u32) -> bool {
    (flags & backend_xnu_adreno::abi::status_page::FLAG_POISONED) == 0
        && (flags & backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE) != 0
        && (submitted.wrapping_sub(fence_u32) as i32) >= 0
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
fn wait_spin_budget_ns() -> u64 {
    static SPIN_NS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SPIN_NS.get_or_init(|| {
        let val = std::env::var("NM_V2_WAIT_SPIN_US").ok();
        parse_wait_spin_budget_ns(val.as_deref())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_wait_fence(
    dev: *mut NmV2Device,
    fence_value: u64,
    timeout_ns: u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        if fence_value == 0 {
            return NM_V2_OK;
        }
        let d = unsafe { &*dev };

        // On macOS Tunnel mode, avoid acquiring `d.inner.lock()` BEFORE kernel wait:
        // 1) 0-lock fast return if `retired_fence >= fence_value` (already retired by an earlier CB).
        // 2) Lock-free RO status-page peek + short bounded spin (`NM_V2_WAIT_SPIN_US`) to skip
        //    kernel `WAIT_FENCE` when HW retires quickly, or sleep in `wait_fence_tunnel_raw`
        //    without blocking `submit`/`alloc` threads.
        // 3) Single post-wait `d.inner.lock()` that batch-retires all completed fences up to latest HW retired.
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test), not(feature = "host-mock")))]
        {
            if d.retired_fence.load(Ordering::Acquire) >= fence_value {
                return NM_V2_OK;
            }
            if let Some((connect, selector)) = d.wait_fence_handle {
                let mut hw_already_retired = false;
                let mut hw_retired_u64 = fence_value;
                let mut kernel_timeout_ns = timeout_ns;
                if fence_value <= u32::MAX as u64 {
                    if d.status_page_ptr.is_some() {
                        let f32v = fence_value as u32;
                        let mut can_spin = false;
                        if let Some((flags, submitted, global_retired, max_ring_retired)) = d.peek_status_page() {
                            if (flags & backend_xnu_adreno::abi::status_page::FLAG_POISONED) == 0
                                && (submitted.wrapping_sub(f32v) as i32) >= 0
                            {
                                if (global_retired.wrapping_sub(f32v) as i32) >= 0 {
                                    hw_already_retired = true;
                                    hw_retired_u64 = u64::from(global_retired).max(fence_value);
                                } else if timeout_ns == 0
                                    && (flags & backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE) != 0
                                    && (max_ring_retired.wrapping_sub(f32v) as i32) < 0
                                {
                                    return NM_V2_ERR_TIMEOUT;
                                } else if timeout_ns > 0 && status_page_can_spin(flags, submitted, f32v) {
                                    can_spin = true;
                                }
                            }
                        }
                        if !hw_already_retired && can_spin {
                            let spin_ns = wait_spin_budget_ns().min(timeout_ns);
                            if spin_ns > 0 {
                                let spin_limit = std::time::Duration::from_nanos(spin_ns);
                                let t0 = std::time::Instant::now();
                                let mut iters: u32 = 0;
                                loop {
                                    if let Some((flags, submitted, global_retired, _)) = d.peek_status_page() {
                                        if !status_page_can_spin(flags, submitted, f32v) {
                                            break;
                                        }
                                        if (global_retired.wrapping_sub(f32v) as i32) >= 0 {
                                            hw_already_retired = true;
                                            hw_retired_u64 = u64::from(global_retired).max(fence_value);
                                            break;
                                        }
                                    } else {
                                        break;
                                    }
                                    iters = iters.wrapping_add(1);
                                    if (iters & 7) == 0 && t0.elapsed() >= spin_limit {
                                        break;
                                    }
                                    core::hint::spin_loop();
                                }
                                if !hw_already_retired && timeout_ns > 0 {
                                    let elapsed_ns =
                                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                    kernel_timeout_ns =
                                        remaining_timeout_after_spin(timeout_ns, elapsed_ns);
                                }
                            }
                        }
                    }
                }
                if !hw_already_retired {
                    match backend_xnu_adreno::transport::iokit::wait_fence_tunnel_raw(
                        connect,
                        selector,
                        fence_value,
                        kernel_timeout_ns,
                    ) {
                        Ok(()) => {
                            if let Some((flags, submitted, global_retired, _)) = d.peek_status_page() {
                                if (flags & backend_xnu_adreno::abi::status_page::FLAG_POISONED) == 0
                                    && (submitted.wrapping_sub(global_retired) as i32) >= 0
                                    && (global_retired.wrapping_sub(fence_value as u32) as i32) >= 0
                                {
                                    hw_retired_u64 = u64::from(global_retired).max(fence_value);
                                }
                            }
                        }
                        Err(backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. })
                            if status == K_IORETURN_TIMEOUT =>
                        {
                            return NM_V2_ERR_TIMEOUT;
                        }
                        Err(_) => {
                            if let Ok(mut g) = d.inner.lock() {
                                let _ = g.backend.poll_status();
                                d.retired_fence.store(0, Ordering::Release);
                            }
                            return NM_V2_ERR_FAULT;
                        }
                    }
                }
                if d.retired_fence.load(Ordering::Acquire) >= fence_value {
                    return NM_V2_OK;
                }
                // v435: Fetch kernel GET_STATUS strictly OUTSIDE `d.inner.lock()` when the RO
                // shared status page is unavailable so `rt-completion` never stalls `ws_main_thread`
                // (`nm_v2_resource_alloc_in_heap` / `newTex` / `newTexIOS`) on an IOKit trap.
                let unlocked_status = if d.status_page_ptr.is_none() {
                    Some(backend_xnu_adreno::transport::iokit::poll_status_tunnel_raw(
                        connect, selector,
                    ))
                } else {
                    None
                };
                let Ok(mut g) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                let poll_ok = match unlocked_status {
                    Some(Ok(st)) => g.backend.apply_polled_status(st).is_ok(),
                    Some(Err(_)) => false,
                    None => g.backend.poll_status().is_ok(),
                };
                if g.last_completed_fence >= fence_value && poll_ok {
                    d.retired_fence.store(g.last_completed_fence, Ordering::Release);
                    return NM_V2_OK;
                }
                let poll_err = !poll_ok;
                let as_gen = g.backend.address_space_generation();
                let retire_to = if poll_err {
                    fence_value
                } else {
                    hw_retired_u64.min(g.last_submitted_fence).max(fence_value)
                };
                let fence = NmFenceToken::new(
                    BackendKind::XnuAdreno as u32,
                    d.queue_id,
                    as_gen,
                    retire_to,
                );
                let mut unlocked_frees: Vec<(backend_xnu_adreno::PreparedBoFree, bool)> = Vec::new();
                d.drain_pending_destroys(&mut g, false, Some(&mut unlocked_frees));
                g.retire_completed_fences_up_to_collecting(retire_to, fence, Some(&mut unlocked_frees));
                g.last_completed_fence = g.last_completed_fence.max(retire_to);
                if poll_err {
                    g.sync_registry_generation();
                    d.retired_fence.store(0, Ordering::Release);
                    drop(g);
                    let _ = finish_unlocked_bo_frees(d, unlocked_frees);
                    return NM_V2_ERR_FAULT;
                }
                d.retired_fence.store(g.last_completed_fence, Ordering::Release);
                g.telemetry.completed_count = g.telemetry.completed_count.saturating_add(1);
                g.telemetry.last_complete_ns = g.start_time.elapsed().as_nanos() as u64;
                drop(g);
                let _ = finish_unlocked_bo_frees(d, unlocked_frees);
                return NM_V2_OK;
            }
            // Mailbox fallback: poll in short <=2ms slices bounded by remaining deadline,
            // releasing `d.inner` between slices and returning distinct `NM_V2_ERR_TIMEOUT`.
            let start = std::time::Instant::now();
            let deadline = std::time::Duration::from_nanos(timeout_ns);
            loop {
                if d.retired_fence.load(Ordering::Acquire) >= fence_value {
                    return NM_V2_OK;
                }
                let Ok(mut g) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                let fence = NmFenceToken::new(
                    BackendKind::XnuAdreno as u32,
                    g.backend.queue_id() as u32,
                    g.backend.address_space_generation(),
                    fence_value,
                );
                let remaining = deadline.saturating_sub(start.elapsed());
                let slice_ns = (remaining.as_nanos().min(2_000_000)) as u64;
                match g.backend.wait(fence, slice_ns) {
                    Ok(true) => {
                        g.retire_completed_fences_up_to(fence_value, fence);
                        g.last_completed_fence = g.last_completed_fence.max(fence.value);
                        g.telemetry.completed_count = g.telemetry.completed_count.saturating_add(1);
                        g.telemetry.last_complete_ns = g.start_time.elapsed().as_nanos() as u64;
                        return NM_V2_OK;
                    }
                    Ok(false) => {
                        let rem = deadline.saturating_sub(start.elapsed());
                        if rem.is_zero() {
                            return NM_V2_ERR_TIMEOUT;
                        }
                        drop(g);
                        std::thread::sleep(rem.min(std::time::Duration::from_micros(500)));
                    }
                    Err(backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. })
                        if status == K_IORETURN_TIMEOUT =>
                    {
                        let rem = deadline.saturating_sub(start.elapsed());
                        if rem.is_zero() {
                            return NM_V2_ERR_TIMEOUT;
                        }
                        drop(g);
                        std::thread::sleep(rem.min(std::time::Duration::from_micros(500)));
                    }
                    Err(
                        backend_xnu_adreno::XnuAdrenoError::GpuFault { .. }
                        | backend_xnu_adreno::XnuAdrenoError::GpuSuspended { .. },
                    ) => {
                        // `backend.wait()` only returns GpuFault/GpuSuspended AFTER kernel WAIT_FENCE
                        // succeeded and subsequent poll_status() observed the fault/suspend.
                        g.retire_completed_fences_up_to(fence_value, fence);
                        g.last_completed_fence = g.last_completed_fence.max(fence.value);
                        g.sync_registry_generation();
                        return NM_V2_ERR_FAULT;
                    }
                    Err(_) => {
                        let _ = g.backend.poll_status();
                        return NM_V2_ERR_FAULT;
                    }
                }
            }
        }

        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test, feature = "host-mock"))]
        {
            if d.retired_fence.load(Ordering::Acquire) >= fence_value {
                return NM_V2_OK;
            }
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            let fence = NmFenceToken::new(
                BackendKind::XnuAdreno as u32,
                g.backend.queue_id() as u32,
                g.backend.address_space_generation(),
                fence_value,
            );
            #[cfg(feature = "host-mock")]
            if g.force_wait_timeout {
                return NM_V2_ERR_TIMEOUT;
            }
            match g.backend.wait(fence, timeout_ns) {
                Ok(true) => {}
                Ok(false) => return NM_V2_ERR_TIMEOUT,
                Err(backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. })
                    if status == K_IORETURN_TIMEOUT =>
                {
                    return NM_V2_ERR_TIMEOUT;
                }
                Err(
                    backend_xnu_adreno::XnuAdrenoError::GpuFault { .. }
                    | backend_xnu_adreno::XnuAdrenoError::GpuSuspended { .. },
                ) => {
                    g.retire_completed_fences_up_to(fence_value, fence);
                    g.last_completed_fence = g.last_completed_fence.max(fence.value);
                    return NM_V2_ERR_FAULT;
                }
                Err(_) => return NM_V2_ERR_FAULT,
            }
            g.retire_completed_fences_up_to(fence_value, fence);
            g.last_completed_fence = g.last_completed_fence.max(fence.value);
            g.telemetry.completed_count = g.telemetry.completed_count.saturating_add(1);
            g.telemetry.last_complete_ns = g.start_time.elapsed().as_nanos() as u64;
            NM_V2_OK
        }
    })
}

/// Required linear row alignment for `requiredLinearTextureBytesPerRowForDescriptor:` SPI.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_required_linear_bytes_per_row(
    pixel_format: u16,
    width: u32,
) -> u32 {
    metal_plan::required_linear_bytes_per_row_msaa(pixel_format, width, 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_required_linear_bytes_per_row_msaa(
    pixel_format: u16,
    width: u32,
    sample_count: u32,
) -> u32 {
    metal_plan::required_linear_bytes_per_row_msaa(pixel_format, width, sample_count)
}

/// Exact bytes per pixel for a schema `PixelFormat` code (`0` if unsupported/unknown or BC).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_bytes_per_pixel(pixel_format: u16) -> u32 {
    metal_plan::bytes_per_pixel(pixel_format)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_format_block_info(
    pixel_format: u16,
    out_block_w: *mut u32,
    out_block_h: *mut u32,
    out_bytes_per_block: *mut u32,
) -> u32 {
    let (bw, bh, bpb) = metal_plan::format_block_info(pixel_format);
    if !out_block_w.is_null() {
        unsafe {
            *out_block_w = bw;
        }
    }
    if !out_block_h.is_null() {
        unsafe {
            *out_block_h = bh;
        }
    }
    if !out_bytes_per_block.is_null() {
        unsafe {
            *out_bytes_per_block = bpb;
        }
    }
    if bpb > 0 { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_is_bc_format(pixel_format: u16) -> u32 {
    if metal_plan::is_bc_format(pixel_format) { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_block_size_bytes(pixel_format: u16) -> u32 {
    metal_plan::block_size_bytes(pixel_format)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_block_width(pixel_format: u16) -> u32 {
    metal_plan::block_width(pixel_format)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_block_height(pixel_format: u16) -> u32 {
    metal_plan::block_height(pixel_format)
}

/// Maps Apple `MTLPixelFormat` numeric code -> `PixelFormat` schema code.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_map_mtl_pixel_format(mtl_fmt: u64) -> u16 {
    match mtl_fmt {
        1 => PixelFormat::A8Unorm as u16,               // MTLPixelFormatA8Unorm
        10 => PixelFormat::R8Unorm as u16,              // MTLPixelFormatR8Unorm
        11 => PixelFormat::R8UnormSrgb as u16,          // MTLPixelFormatR8Unorm_sRGB
        12 => PixelFormat::R8Snorm as u16,              // MTLPixelFormatR8Snorm
        13 => PixelFormat::R8Uint as u16,               // MTLPixelFormatR8Uint
        14 => PixelFormat::R8Sint as u16,               // MTLPixelFormatR8Sint
        20 => PixelFormat::R16Unorm as u16,             // MTLPixelFormatR16Unorm (P010 Y plane)
        22 => PixelFormat::R16Snorm as u16,             // MTLPixelFormatR16Snorm
        23 => PixelFormat::R16Uint as u16,              // MTLPixelFormatR16Uint
        24 => PixelFormat::R16Sint as u16,              // MTLPixelFormatR16Sint
        25 => PixelFormat::R16Float as u16,             // MTLPixelFormatR16Float
        30 => PixelFormat::Rg8Unorm as u16,             // MTLPixelFormatRG8Unorm
        31 => PixelFormat::Rg8UnormSrgb as u16,         // MTLPixelFormatRG8Unorm_sRGB
        32 => PixelFormat::Rg8Snorm as u16,             // MTLPixelFormatRG8Snorm
        33 => PixelFormat::Rg8Uint as u16,              // MTLPixelFormatRG8Uint
        34 => PixelFormat::Rg8Sint as u16,              // MTLPixelFormatRG8Sint
        40 => PixelFormat::B5G6R5Unorm as u16,          // MTLPixelFormatB5G6R5Unorm
        41 => PixelFormat::A1Bgr5Unorm as u16,          // MTLPixelFormatA1BGR5Unorm
        42 => PixelFormat::Abgr4Unorm as u16,           // MTLPixelFormatABGR4Unorm
        43 => PixelFormat::Bgr5A1Unorm as u16,          // MTLPixelFormatBGR5A1Unorm
        53 => PixelFormat::R32Uint as u16,              // MTLPixelFormatR32Uint
        54 => PixelFormat::R32Sint as u16,              // MTLPixelFormatR32Sint
        55 => PixelFormat::R32Float as u16,             // MTLPixelFormatR32Float
        60 => PixelFormat::Rg16Unorm as u16,            // MTLPixelFormatRG16Unorm (P010 UV plane)
        62 => PixelFormat::Rg16Snorm as u16,            // MTLPixelFormatRG16Snorm
        63 => PixelFormat::Rg16Uint as u16,             // MTLPixelFormatRG16Uint
        64 => PixelFormat::Rg16Sint as u16,             // MTLPixelFormatRG16Sint
        65 => PixelFormat::Rg16Float as u16,            // MTLPixelFormatRG16Float
        70 => PixelFormat::Rgba8Unorm as u16,           // MTLPixelFormatRGBA8Unorm
        71 => PixelFormat::Rgba8UnormSrgb as u16,       // MTLPixelFormatRGBA8Unorm_sRGB
        72 => PixelFormat::Rgba8Snorm as u16,           // MTLPixelFormatRGBA8Snorm
        73 => PixelFormat::Rgba8Uint as u16,            // MTLPixelFormatRGBA8Uint
        74 => PixelFormat::Rgba8Sint as u16,            // MTLPixelFormatRGBA8Sint
        80 => PixelFormat::Bgra8Unorm as u16,           // MTLPixelFormatBGRA8Unorm
        81 => PixelFormat::Bgra8UnormSrgb as u16,       // MTLPixelFormatBGRA8Unorm_sRGB
        90 => PixelFormat::Rgb10A2Unorm as u16,         // MTLPixelFormatRGB10A2Unorm
        91 => PixelFormat::Rgb10A2Uint as u16,          // MTLPixelFormatRGB10A2Uint
        92 => PixelFormat::Rg11B10Float as u16,         // MTLPixelFormatRG11B10Float
        93 => PixelFormat::Rgb9E5Float as u16,          // MTLPixelFormatRGB9E5Float
        94 => PixelFormat::Bgr10A2Unorm as u16,         // MTLPixelFormatBGR10A2Unorm
        103 => PixelFormat::Rg32Uint as u16,            // MTLPixelFormatRG32Uint
        104 => PixelFormat::Rg32Sint as u16,            // MTLPixelFormatRG32Sint
        105 => PixelFormat::Rg32Float as u16,           // MTLPixelFormatRG32Float
        110 => PixelFormat::Rgba16Unorm as u16,         // MTLPixelFormatRGBA16Unorm
        112 => PixelFormat::Rgba16Snorm as u16,         // MTLPixelFormatRGBA16Snorm
        113 => PixelFormat::Rgba16Uint as u16,          // MTLPixelFormatRGBA16Uint
        114 => PixelFormat::Rgba16Sint as u16,          // MTLPixelFormatRGBA16Sint
        115 => PixelFormat::Rgba16Float as u16,         // MTLPixelFormatRGBA16Float
        123 => PixelFormat::Rgba32Uint as u16,          // MTLPixelFormatRGBA32Uint
        124 => PixelFormat::Rgba32Sint as u16,          // MTLPixelFormatRGBA32Sint
        125 => PixelFormat::Rgba32Float as u16,         // MTLPixelFormatRGBA32Float
        130 => PixelFormat::Bc1Rgba as u16,             // MTLPixelFormatBC1_RGBA
        131 => PixelFormat::Bc1RgbaSrgb as u16,         // MTLPixelFormatBC1_RGBA_sRGB
        132 => PixelFormat::Bc2Rgba as u16,             // MTLPixelFormatBC2_RGBA
        133 => PixelFormat::Bc2RgbaSrgb as u16,         // MTLPixelFormatBC2_RGBA_sRGB
        134 => PixelFormat::Bc3Rgba as u16,             // MTLPixelFormatBC3_RGBA
        135 => PixelFormat::Bc3RgbaSrgb as u16,         // MTLPixelFormatBC3_RGBA_sRGB
        140 => PixelFormat::Bc4RUnorm as u16,           // MTLPixelFormatBC4_RUnorm
        141 => PixelFormat::Bc4RSnorm as u16,           // MTLPixelFormatBC4_RSnorm
        142 => PixelFormat::Bc5RgUnorm as u16,          // MTLPixelFormatBC5_RGUnorm
        143 => PixelFormat::Bc5RgSnorm as u16,          // MTLPixelFormatBC5_RGSnorm
        150 => PixelFormat::Bc6hRgbFloat as u16,        // MTLPixelFormatBC6H_RGBFloat
        151 => PixelFormat::Bc6hRgbUfloat as u16,       // MTLPixelFormatBC6H_RGBUfloat
        152 => PixelFormat::Bc7RgbaUnorm as u16,        // MTLPixelFormatBC7_RGBAUnorm
        153 => PixelFormat::Bc7RgbaUnormSrgb as u16,    // MTLPixelFormatBC7_RGBAUnorm_sRGB
        170 => PixelFormat::EacR11Unorm as u16,         // MTLPixelFormatEAC_R11Unorm
        172 => PixelFormat::EacR11Snorm as u16,         // MTLPixelFormatEAC_R11Snorm
        174 => PixelFormat::EacRg11Unorm as u16,        // MTLPixelFormatEAC_RG11Unorm
        176 => PixelFormat::EacRg11Snorm as u16,        // MTLPixelFormatEAC_RG11Snorm
        178 => PixelFormat::EacRgba8 as u16,            // MTLPixelFormatEAC_RGBA8
        179 => PixelFormat::EacRgba8Srgb as u16,        // MTLPixelFormatEAC_RGBA8_sRGB
        180 => PixelFormat::Etc2Rgb8 as u16,            // MTLPixelFormatETC2_RGB8
        181 => PixelFormat::Etc2Rgb8Srgb as u16,        // MTLPixelFormatETC2_RGB8_sRGB
        182 => PixelFormat::Etc2Rgb8A1 as u16,          // MTLPixelFormatETC2_RGB8A1
        183 => PixelFormat::Etc2Rgb8A1Srgb as u16,      // MTLPixelFormatETC2_RGB8A1_sRGB
        186 => PixelFormat::Astc4x4Srgb as u16,         // MTLPixelFormatASTC_4x4_sRGB
        187 => PixelFormat::Astc5x4Srgb as u16,         // MTLPixelFormatASTC_5x4_sRGB
        188 => PixelFormat::Astc5x5Srgb as u16,         // MTLPixelFormatASTC_5x5_sRGB
        189 => PixelFormat::Astc6x5Srgb as u16,         // MTLPixelFormatASTC_6x5_sRGB
        190 => PixelFormat::Astc6x6Srgb as u16,         // MTLPixelFormatASTC_6x6_sRGB
        192 => PixelFormat::Astc8x5Srgb as u16,         // MTLPixelFormatASTC_8x5_sRGB
        193 => PixelFormat::Astc8x6Srgb as u16,         // MTLPixelFormatASTC_8x6_sRGB
        194 => PixelFormat::Astc8x8Srgb as u16,         // MTLPixelFormatASTC_8x8_sRGB
        195 => PixelFormat::Astc10x5Srgb as u16,        // MTLPixelFormatASTC_10x5_sRGB
        196 => PixelFormat::Astc10x6Srgb as u16,        // MTLPixelFormatASTC_10x6_sRGB
        197 => PixelFormat::Astc10x8Srgb as u16,        // MTLPixelFormatASTC_10x8_sRGB
        198 => PixelFormat::Astc10x10Srgb as u16,       // MTLPixelFormatASTC_10x10_sRGB
        199 => PixelFormat::Astc12x10Srgb as u16,       // MTLPixelFormatASTC_12x10_sRGB
        200 => PixelFormat::Astc12x12Srgb as u16,       // MTLPixelFormatASTC_12x12_sRGB
        204 => PixelFormat::Astc4x4Ldr as u16,          // MTLPixelFormatASTC_4x4_LDR
        205 => PixelFormat::Astc5x4Ldr as u16,          // MTLPixelFormatASTC_5x4_LDR
        206 => PixelFormat::Astc5x5Ldr as u16,          // MTLPixelFormatASTC_5x5_LDR
        207 => PixelFormat::Astc6x5Ldr as u16,          // MTLPixelFormatASTC_6x5_LDR
        208 => PixelFormat::Astc6x6Ldr as u16,          // MTLPixelFormatASTC_6x6_LDR
        210 => PixelFormat::Astc8x5Ldr as u16,          // MTLPixelFormatASTC_8x5_LDR
        211 => PixelFormat::Astc8x6Ldr as u16,          // MTLPixelFormatASTC_8x6_LDR
        212 => PixelFormat::Astc8x8Ldr as u16,          // MTLPixelFormatASTC_8x8_LDR
        213 => PixelFormat::Astc10x5Ldr as u16,         // MTLPixelFormatASTC_10x5_LDR
        214 => PixelFormat::Astc10x6Ldr as u16,         // MTLPixelFormatASTC_10x6_LDR
        215 => PixelFormat::Astc10x8Ldr as u16,         // MTLPixelFormatASTC_10x8_LDR
        216 => PixelFormat::Astc10x10Ldr as u16,        // MTLPixelFormatASTC_10x10_LDR
        217 => PixelFormat::Astc12x10Ldr as u16,        // MTLPixelFormatASTC_12x10_LDR
        218 => PixelFormat::Astc12x12Ldr as u16,        // MTLPixelFormatASTC_12x12_LDR
        222 => PixelFormat::Astc4x4Hdr as u16,          // MTLPixelFormatASTC_4x4_HDR
        223 => PixelFormat::Astc5x4Hdr as u16,          // MTLPixelFormatASTC_5x4_HDR
        224 => PixelFormat::Astc5x5Hdr as u16,          // MTLPixelFormatASTC_5x5_HDR
        225 => PixelFormat::Astc6x5Hdr as u16,          // MTLPixelFormatASTC_6x5_HDR
        226 => PixelFormat::Astc6x6Hdr as u16,          // MTLPixelFormatASTC_6x6_HDR
        228 => PixelFormat::Astc8x5Hdr as u16,          // MTLPixelFormatASTC_8x5_HDR
        229 => PixelFormat::Astc8x6Hdr as u16,          // MTLPixelFormatASTC_8x6_HDR
        230 => PixelFormat::Astc8x8Hdr as u16,          // MTLPixelFormatASTC_8x8_HDR
        231 => PixelFormat::Astc10x5Hdr as u16,         // MTLPixelFormatASTC_10x5_HDR
        232 => PixelFormat::Astc10x6Hdr as u16,         // MTLPixelFormatASTC_10x6_HDR
        233 => PixelFormat::Astc10x8Hdr as u16,         // MTLPixelFormatASTC_10x8_HDR
        234 => PixelFormat::Astc10x10Hdr as u16,        // MTLPixelFormatASTC_10x10_HDR
        235 => PixelFormat::Astc12x10Hdr as u16,        // MTLPixelFormatASTC_12x10_HDR
        236 => PixelFormat::Astc12x12Hdr as u16,        // MTLPixelFormatASTC_12x12_HDR
        240 => PixelFormat::Gbgr422 as u16,             // MTLPixelFormatGBGR422 ('yuvs' / YUYV)
        241 => PixelFormat::Bgrg422 as u16,             // MTLPixelFormatBGRG422 ('2vuy' / UYVY)
        250 => PixelFormat::Depth16Unorm as u16,        // MTLPixelFormatDepth16Unorm
        252 => PixelFormat::Depth32Float as u16,        // MTLPixelFormatDepth32Float
        253 => PixelFormat::Stencil8 as u16,            // MTLPixelFormatStencil8
        260 => PixelFormat::Depth32FloatStencil8 as u16,// MTLPixelFormatDepth32Float_Stencil8
        // Apple internal 4-channel padded GLES RGB formats (AppleMetalGLRenderer maps GL_RGB*
        // to 300..304 / 313..315 / 323..325 with RGBA storage and {R,G,B,1} view swizzles).
        300 => PixelFormat::Rgba8Unorm as u16,          // MTLPixelFormatRGB8Unorm
        301 => PixelFormat::Rgba8UnormSrgb as u16,      // MTLPixelFormatRGB8Unorm_sRGB
        302 => PixelFormat::Rgba8Snorm as u16,          // MTLPixelFormatRGB8Snorm
        303 => PixelFormat::Rgba8Uint as u16,           // MTLPixelFormatRGB8Uint
        304 => PixelFormat::Rgba8Sint as u16,           // MTLPixelFormatRGB8Sint
        313 => PixelFormat::Rgba16Uint as u16,          // MTLPixelFormatRGB16Uint
        314 => PixelFormat::Rgba16Sint as u16,          // MTLPixelFormatRGB16Sint
        315 => PixelFormat::Rgba16Float as u16,         // MTLPixelFormatRGB16Float
        323 => PixelFormat::Rgba32Uint as u16,          // MTLPixelFormatRGB32Uint
        324 => PixelFormat::Rgba32Sint as u16,          // MTLPixelFormatRGB32Sint
        325 => PixelFormat::Rgba32Float as u16,         // MTLPixelFormatRGB32Float
        _ => PixelFormat::None as u16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_batch_write_timestamp_validates_args_and_records_a_write() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let mut buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut buf,
            ),
            NM_V2_OK
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        let (id, g, k, f) = (buf.token_id, buf.token_generation, buf.token_kind, buf.token_flags);
        assert_eq!(nm_v2_batch_write_timestamp(core::ptr::null_mut(), id, g, k, f, 0), NM_V2_ERR_INVALID_ARG);
        assert_eq!(nm_v2_batch_write_timestamp(batch, 0, g, k, f, 0), NM_V2_ERR_INVALID_ARG);
        assert_eq!(nm_v2_batch_write_timestamp(batch, id, g, k, f, 4), NM_V2_ERR_INVALID_ARG);
        assert_eq!(nm_v2_batch_has_write_to(dev, batch, id), 0);
        assert_eq!(nm_v2_batch_write_timestamp(batch, id, g, k, f, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_barrier(batch, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_write_timestamp(batch, id, g, k, f, 8), NM_V2_OK);
        assert_ne!(nm_v2_batch_has_write_to(dev, batch, id), 0, "a timestamp is a GPU write to dst");
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch);
        assert_eq!(nm_v2_resource_destroy(dev, id, g, k, f), NM_V2_OK);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_device_resource_blit_commit_wait_and_deferred_destroy() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let mut info = NmV2DeviceInfo::default();
        assert_eq!(nm_v2_device_get_info(dev, &mut info), NM_V2_OK);
        assert_eq!(info.chip_id, DEFAULT_CHIP_ID);
        assert_eq!(info.gpu_core_count, 8);

        let mut buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut buf,
            ),
            NM_V2_OK
        );
        assert_ne!(buf.token_id, 0);
        assert!(!buf.cpu_ptr.is_null());

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_fill_buffer(
                batch,
                buf.token_id,
                buf.token_generation,
                buf.token_kind,
                buf.token_flags,
                0,
                256,
                0xCAFE_BABE,
            ),
            NM_V2_OK
        );

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        nm_v2_batch_destroy(batch);

        // Request destroy while batch is still in flight -> must stay leased until wait completes!
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                buf.token_id,
                buf.token_generation,
                buf.token_kind,
                buf.token_flags
            ),
            NM_V2_OK
        );
        let mut stats = NmV2MemoryStats::default();
        assert_eq!(nm_v2_device_memory_stats(dev, &mut stats), NM_V2_OK);
        assert_eq!(stats.active_resources, 1, "must not free while GPU lease active");

        // Wait retires fence -> resource physically freed!
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);
        assert_eq!(nm_v2_device_memory_stats(dev, &mut stats), NM_V2_OK);
        assert_eq!(stats.active_resources, 0);
        assert_eq!(stats.retired_count, 1);

        // Linear row alignment SPI & bytes-per-pixel checks:
        // BGRA8 (80): 4 bpp, 256B align; RGBA16F (115): 8 bpp, 512B align; RG8 (30): 2 bpp, w=128 -> 256B!
        assert_eq!(nm_v2_bytes_per_pixel(nm_v2_map_mtl_pixel_format(80)), 4);
        assert_eq!(nm_v2_bytes_per_pixel(nm_v2_map_mtl_pixel_format(115)), 8);
        assert_eq!(nm_v2_bytes_per_pixel(nm_v2_map_mtl_pixel_format(30)), 2);
        assert_eq!(nm_v2_required_linear_bytes_per_row(nm_v2_map_mtl_pixel_format(80), 64), 256);
        assert_eq!(nm_v2_required_linear_bytes_per_row(nm_v2_map_mtl_pixel_format(115), 64), 512);
        assert_eq!(nm_v2_required_linear_bytes_per_row(nm_v2_map_mtl_pixel_format(30), 128), 256);

        // Apple internal 4-channel padded GLES RGB formats (300..304 / 313..315 / 323..325):
        assert_eq!(nm_v2_map_mtl_pixel_format(300), PixelFormat::Rgba8Unorm as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(301), PixelFormat::Rgba8UnormSrgb as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(302), PixelFormat::Rgba8Snorm as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(303), PixelFormat::Rgba8Uint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(304), PixelFormat::Rgba8Sint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(313), PixelFormat::Rgba16Uint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(314), PixelFormat::Rgba16Sint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(315), PixelFormat::Rgba16Float as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(323), PixelFormat::Rgba32Uint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(324), PixelFormat::Rgba32Sint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(325), PixelFormat::Rgba32Float as u16);
        for fmt in 300..=304 {
            assert_eq!(nm_v2_bytes_per_pixel(nm_v2_map_mtl_pixel_format(fmt)), 4);
        }
        for fmt in 313..=315 {
            assert_eq!(nm_v2_bytes_per_pixel(nm_v2_map_mtl_pixel_format(fmt)), 8);
        }
        for fmt in 323..=325 {
            assert_eq!(nm_v2_bytes_per_pixel(nm_v2_map_mtl_pixel_format(fmt)), 16);
        }

        // Aliased buffer-backed texture view (#179.4): exact VA + CPU ptr offset, zero extra BO!
        let mut parent_buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                65536,
                4096,
                PixelFormat::None as u16,
                65536,
                1,
                65536,
                0,
                &mut parent_buf,
            ),
            NM_V2_OK
        );
        let mut view_tex = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                parent_buf.token_id,
                parent_buf.token_generation,
                parent_buf.token_kind,
                parent_buf.token_flags,
                ResourceKind::Texture2D as u16,
                256,
                16384,
                PixelFormat::Bgra8Unorm as u16,
                64,
                64,
                256,
                &mut view_tex,
            ),
            NM_V2_OK
        );
        assert_eq!(view_tex.gpu_va, parent_buf.gpu_va + 256);
        assert_eq!(view_tex.cpu_ptr as usize, (parent_buf.cpu_ptr as usize) + 256);
        // OOB view must fail cleanly
        let mut bad_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                parent_buf.token_id,
                parent_buf.token_generation,
                parent_buf.token_kind,
                parent_buf.token_flags,
                ResourceKind::Texture2D as u16,
                60000,
                16384,
                PixelFormat::Bgra8Unorm as u16,
                64,
                64,
                256,
                &mut bad_view,
            ),
            NM_V2_ERR_INVALID_ARG
        );
        // Destroy view first (parent must remain alive and accessible), then destroy parent!
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                view_tex.token_id,
                view_tex.token_generation,
                view_tex.token_kind,
                view_tex.token_flags,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                parent_buf.token_id,
                parent_buf.token_generation,
                parent_buf.token_kind,
                parent_buf.token_flags,
            ),
            NM_V2_OK
        );

        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_phase3_layer1_sysmem_3d_render_pass_and_indexed_draw() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 512 * 512 * 4, 4096,
                PixelFormat::Bgra8Unorm as u16, 512, 512, 2048, 0, &mut rt
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        let mut vb = NmV2ResourceInfo::default();
        let mut ib = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vb), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut ib), NM_V2_OK);

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 512;
        rp.render_height = 512;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Sysmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0x3F00_0000, 0, 0, 0x3F80_0000],
        };
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            vs_instrlen: 8,
            vs_constlen_vec4s: 4,
            vs_full_regs: 4,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            fs_instrlen: 6,
            fs_constlen_vec4s: 2,
            fs_full_regs: 4,
            vpc_stride: 8,
            psize_loc: 255,
            vs_out_count: 1,
            vfd_instance_regid: 0xFC,
            sample_count: 1,
            color_write_mask: 0xF,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_viewport_scissor(batch, 0.0, 0.0, 512.0, 512.0, 0.0, 1.0, 0, 0, 512, 512, 0), NM_V2_OK);
        let vbs = [NmV2VertexBindingDesc {
            token_id: vb.token_id,
            token_generation: vb.token_generation,
            token_kind: vb.token_kind,
            token_flags: vb.token_flags,
            offset: 0,
            stride: 16,
            per_instance: 0,
        }];
        let vas = [NmV2VertexAttrDesc {
            buffer_index: 0,
            offset: 0,
            vertex_format: VertexFormat::Float4 as u32,
            dst_regid: 0,
        }];
        assert_eq!(nm_v2_batch_set_vertex_buffers(batch, vbs.as_ptr(), 1, vas.as_ptr(), 1), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_depth_stencil(batch, 0, 0, CompareFunc::Always as u32, 0, 0xFF, 0xFF, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_blend_color(batch, 1.0, 0.0, 0.0, 1.0), NM_V2_OK);
        let fc = [0u8; 16];
        assert_eq!(nm_v2_batch_set_graphics_constants(batch, 4, 0, fc.as_ptr(), 16), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_draw_indexed_primitives(
                batch, PrimitiveType::TriangleList as u32,
                ib.token_id, ib.token_generation, ib.token_kind, ib.token_flags,
                0, IndexType::UInt16 as u32, 6, 1, 0, 0
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_layer15_bindless_ubo_prefetch_stencil_and_pipeline_cache_key() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(1, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        let mut cs = NmV2ResourceInfo::default();
        let mut desc_pool = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 256 * 256 * 4, 4096,
                PixelFormat::Bgra8Unorm as u16, 256, 256, 1024, 0, &mut rt
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut cs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::DescriptorPool as u16, 16384, 4096, 0, 16384, 1, 16384, 0, &mut desc_pool),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        // Compute bindless_ex (#203.4) + reflection + CS imm_words (#203.2) + shader UBO
        assert_eq!(
            nm_v2_batch_bind_compute_pipeline_ex(
                batch, cs.token_id, cs.token_generation, cs.token_kind, cs.token_flags,
                0, 4, 8, 2, 2, 4, 2048, 1, 0x1F, 0x00, 0xC0, 0xFC, 0xFC
            ),
            NM_V2_OK
        );
        let cs_imm = [0x11u8; 32];
        assert_eq!(
            nm_v2_batch_set_graphics_constants(batch, 5, 4, cs_imm.as_ptr(), cs_imm.len() as u32),
            NM_V2_OK
        );
        let cs_ref_ids = [rt.token_id];
        let cs_ref_gens = [rt.token_generation];
        let cs_ref_kinds = [rt.token_kind];
        let cs_ref_flags = [rt.token_flags];
        let cs_ref_writes = [1u8];
        assert_eq!(
            nm_v2_batch_set_compute_bindless_ex(
                batch, 0, desc_pool.token_id, desc_pool.token_generation,
                desc_pool.token_kind, desc_pool.token_flags,
                cs_ref_ids.as_ptr(), cs_ref_gens.as_ptr(), cs_ref_kinds.as_ptr(),
                cs_ref_flags.as_ptr(), cs_ref_writes.as_ptr(), 1
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_set_shader_ubo(
                batch, 5, 0, cs.token_id, cs.token_generation, cs.token_kind, cs.token_flags, 512, 128
            ),
            NM_V2_OK
        );

        // Render pass with graphics bindless, VS UBO, FS prefetch, and explicit front/back stencil ops
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.colors[0].token_id = rt.token_id;
        rp.colors[0].token_generation = rt.token_generation;
        rp.colors[0].token_kind = rt.token_kind;
        rp.colors[0].token_flags = rt.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::Store as u32;
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        let gr_ref_ids = [rt.token_id];
        let gr_ref_gens = [rt.token_generation];
        let gr_ref_kinds = [rt.token_kind];
        let gr_ref_flags = [rt.token_flags];
        let gr_ref_writes = [0u8];
        assert_eq!(
            nm_v2_batch_set_graphics_bindless_ex(
                batch, 0, desc_pool.token_id, desc_pool.token_generation,
                desc_pool.token_kind, desc_pool.token_flags,
                gr_ref_ids.as_ptr(), gr_ref_gens.as_ptr(), gr_ref_kinds.as_ptr(),
                gr_ref_flags.as_ptr(), gr_ref_writes.as_ptr(), 1
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_set_shader_ubo(
                batch, 0, 1, vs.token_id, vs.token_generation, vs.token_kind, vs.token_flags, 512, 128
            ),
            NM_V2_OK
        );
        let mut pf = NmV2FsPrefetchDesc::default();
        pf.count = 1;
        pf.end_of_quad = 1;
        pf.cmds[0] = NmV2FsPrefetchCmdDesc {
            samp_bindless_id: 160,
            tex_bindless_id: 32,
            src: 0,
            samp_id: 0,
            tex_id: 0,
            dst: 1,
            wrmask: 0xF,
            half_precision: 0,
            bindless: 1,
            cmd: 1,
            reserved: 0,
        };
        assert_eq!(nm_v2_batch_set_fs_prefetch(batch, &pf), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_set_depth_stencil_ex(
                batch, 1, 1, CompareFunc::Less as u32, 1,
                (1 << 16) | 2 | (2 << 8), (1 << 16) | 7,
                0xFF, 0xFF, 0xFF, 0x00, 1, 2
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        // 10-dimension PipelineCacheKey FFI + Contract 7 missing linked function rejection
        let rev = b"air-to-nir-mesa-85fda3b3\0";
        let sh = [0x11u8; 32];
        let fc = [0x22u8; 32];
        let rl = [0x33u8; 32];
        let sp = [0x44u8; 32];
        let fmts = [PixelFormat::Bgra8Unorm as u16];
        let mut d1 = [0u8; 16];
        let mut d2 = [0u8; 16];
        assert_eq!(
            nm_v2_pipeline_cache_key_digest(
                rev.as_ptr().cast(), 1, sh.as_ptr(), fc.as_ptr(), fmts.as_ptr(), 1, 1,
                rl.as_ptr(), sp.as_ptr(), 0x3, 0, d1.as_mut_ptr()
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_pipeline_cache_key_digest(
                rev.as_ptr().cast(), 1, sh.as_ptr(), fc.as_ptr(), fmts.as_ptr(), 1, 2,
                rl.as_ptr(), sp.as_ptr(), 0x3, 0, d2.as_mut_ptr()
            ),
            NM_V2_OK
        );
        assert_ne!(d1, d2);
        // Contract 7: missing_linked_function_count > 0 MUST fail!
        assert_eq!(
            nm_v2_pipeline_cache_key_digest(
                rev.as_ptr().cast(), 1, sh.as_ptr(), fc.as_ptr(), fmts.as_ptr(), 1, 1,
                rl.as_ptr(), sp.as_ptr(), 0x3, 1, d2.as_mut_ptr()
            ),
            NM_V2_ERR_UNSUPPORTED
        );

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_phase3_layer2_gmem_ffi_and_iosurface_gmem_gate() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(1, &mut dev), NM_V2_OK);

        // 1. Owned 1024x768 BGRA8 + Depth32F -> RenderMode::Gmem accepted and committed cleanly.
        let mut rt = NmV2ResourceInfo::default();
        let mut depth = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 4096 * 768, 4096,
                PixelFormat::Bgra8Unorm as u16, 1024, 768, 4096, 0, &mut rt
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::Texture2D as u16, 4096 * 768, 4096,
                PixelFormat::Depth32Float as u16, ImageLayout::Tiled6_3 as u16,
                1024, 768, 4096, 0, &mut depth
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 0, 0, 0, 0, &mut vs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 0, 0, 0, 0, &mut fs),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        let mut rp = NmV2RenderPassDesc::default();
        rp.render_mode = RenderMode::Gmem as u32;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 1024;
        rp.render_height = 768;
        rp.sample_count = 1;
        rp.colors[0].token_id = rt.token_id;
        rp.colors[0].token_generation = rt.token_generation;
        rp.colors[0].token_kind = rt.token_kind;
        rp.colors[0].token_flags = rt.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::Store as u32;
        rp.depth_stencil.token_id = depth.token_id;
        rp.depth_stencil.token_generation = depth.token_generation;
        rp.depth_stencil.token_kind = depth.token_kind;
        rp.depth_stencil.token_flags = depth.token_flags;
        rp.depth_stencil.load_action = LoadAction::Clear as u32;
        rp.depth_stencil.store_action = StoreAction::DontCare as u32;
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        // Invalid render_mode=99, unsupported sample_count=8, and MultisampleResolve without a
        // resolve target or on 1x attachment are all rejected strictly under Contract 7 (#214 + Layer 5).
        let mut bad_rp = rp;
        bad_rp.render_mode = 99;
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &bad_rp), NM_V2_ERR_UNSUPPORTED);
        let mut bad_msaa = rp;
        bad_msaa.sample_count = 8;
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &bad_msaa), NM_V2_ERR_UNSUPPORTED);
        let mut bad_store = rp;
        bad_store.colors[0].store_action = 2; // MTLStoreActionMultisampleResolve without resolve target / 1x
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &bad_store), NM_V2_ERR_UNSUPPORTED);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        // 2. Imported IOSurface GMEM gate: 16x4-aligned surface approves GMEM (with explicit cache flags);
        //    tight unpadded 3048x2032 (stride=12192) does NOT set GMEM_APPROVED_BY_BACKEND.
        let mut aligned_backing = vec![0u8; 4096 * 256 + 4096];
        let mut tight_backing = vec![0u8; 3048 * 4 * 2032 + 4096];
        let aligned_ptr = ((aligned_backing.as_mut_ptr() as usize + 4095) & !4095) as u64;
        let tight_ptr = ((tight_backing.as_mut_ptr() as usize + 4095) & !4095) as u64;
        let mut imp_aligned = NmV2ResourceInfo::default();
        let mut imp_tight = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 4096 * 256, 4096,
                PixelFormat::Bgra8Unorm as u16, 1024, 256, 4096,
                aligned_ptr, &mut imp_aligned
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 3048 * 4 * 2032, 4096,
                PixelFormat::Bgra8Unorm as u16, 3048, 2032, 3048 * 4,
                tight_ptr, &mut imp_tight
            ),
            NM_V2_OK
        );
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let a_desc = g
                .registry
                .get_live(token_from_raw(
                    imp_aligned.token_id, imp_aligned.token_generation,
                    imp_aligned.token_kind, imp_aligned.token_flags,
                ))
                .unwrap()
                .descriptor;
            let t_desc = g
                .registry
                .get_live(token_from_raw(
                    imp_tight.token_id, imp_tight.token_generation,
                    imp_tight.token_kind, imp_tight.token_flags,
                ))
                .unwrap()
                .descriptor;
            assert_ne!(
                a_desc.visibility.capability_flags & native_metal_schema::visibility_flags::GMEM_APPROVED_BY_BACKEND,
                0
            );
            assert_ne!(
                a_desc.visibility.capability_flags & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU,
                0
            );
            assert_eq!(
                t_desc.visibility.capability_flags & native_metal_schema::visibility_flags::GMEM_APPROVED_BY_BACKEND,
                0
            );
        }

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_phase3_layer3_ubwc4_ffi_gmem_and_layout_transitions() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let ubwc_c = metal_plan::compute_ubwc4_layout(1024, 768, PixelFormat::Bgra8Unorm as u16, 1, 1, 1)
            .expect("1024x768 BGRA8 UBWC layout");

        let mut rt_ubwc = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                ubwc_c.total_bo_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                1024,
                768,
                ubwc_c.pixel_pitch,
                0,
                &mut rt_ubwc,
            ),
            NM_V2_OK
        );
        assert!(rt_ubwc.token_id != 0 && (rt_ubwc.gpu_va & 4095) == 0);
        // Verify backend initialized UBWC flag plane to 0x1F (all uncompressed blocks)
        assert!(!rt_ubwc.cpu_ptr.is_null());
        let flag_slice = unsafe {
            core::slice::from_raw_parts(rt_ubwc.cpu_ptr.cast::<u8>(), ubwc_c.flag_total_bytes as usize)
        };
        assert!(flag_slice.iter().all(|&b| b == metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE));

        // Verify capability flags: UBWC_APPROVED_BY_BACKEND + GMEM_APPROVED_BY_BACKEND, NOT SCANOUT_COMPATIBLE
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let desc = g
                .registry
                .get_live(token_from_raw(
                    rt_ubwc.token_id,
                    rt_ubwc.token_generation,
                    rt_ubwc.token_kind,
                    rt_ubwc.token_flags,
                ))
                .unwrap()
                .descriptor;
            assert_eq!(desc.layout, ImageLayout::Ubwc4 as u16);
            assert_ne!(
                desc.visibility.capability_flags & native_metal_schema::visibility_flags::UBWC_APPROVED_BY_BACKEND,
                0
            );
            assert_ne!(
                desc.visibility.capability_flags & native_metal_schema::visibility_flags::GMEM_APPROVED_BY_BACKEND,
                0
            );
            assert_eq!(
                desc.visibility.capability_flags & native_metal_schema::visibility_flags::SCANOUT_COMPATIBLE,
                0
            );
        }

        // Negative 1: UBWC on external host-imported surface (IOSurface) rejected with NM_V2_ERR_UNSUPPORTED
        let mut ext_buf = vec![0u8; (ubwc_c.total_bo_bytes as usize) + 4096];
        let ext_ptr = ((ext_buf.as_mut_ptr() as usize + 4095) & !4095) as u64;
        let mut bad_ext = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                ubwc_c.total_bo_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                1024,
                768,
                ubwc_c.pixel_pitch,
                ext_ptr,
                &mut bad_ext,
            ),
            NM_V2_ERR_UNSUPPORTED
        );

        // Negative 2: Linear view over UBWC parent BO rejected with NM_V2_ERR_UNSUPPORTED
        let mut bad_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                rt_ubwc.token_id,
                rt_ubwc.token_generation,
                rt_ubwc.token_kind,
                rt_ubwc.token_flags,
                ResourceKind::Texture2D as u16,
                0,
                4096 * 64,
                PixelFormat::Bgra8Unorm as u16,
                1024,
                64,
                4096,
                &mut bad_view,
            ),
            NM_V2_ERR_UNSUPPORTED
        );

        // Allocate linear destination + shaders, run GMEM+UBWC render pass + UBWC_4 -> LINEAR copy!
        let mut rt_lin = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 4096 * 768, 4096,
                PixelFormat::Bgra8Unorm as u16, 1024, 768, 4096, 0, &mut rt_lin
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 1024;
        rp.render_height = 768;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0].token_id = rt_ubwc.token_id;
        rp.colors[0].token_generation = rt_ubwc.token_generation;
        rp.colors[0].token_kind = rt_ubwc.token_kind;
        rp.colors[0].token_flags = rt_ubwc.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::Store as u32;
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        // Hardware UBWC_4 -> LINEAR decompress transition
        assert_eq!(
            nm_v2_batch_blit_copy_texture(
                batch,
                rt_ubwc.token_id, rt_ubwc.token_generation, rt_ubwc.token_kind, rt_ubwc.token_flags,
                rt_lin.token_id, rt_lin.token_generation, rt_lin.token_kind, rt_lin.token_flags,
                1024, 768
            ),
            NM_V2_OK
        );

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_phase3_layer4_and_layer5_msaa4x_resolve_vp16_present_edr_ycbcr() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        // 1. EDR RGBA16F linear row alignment + P010 R16/RG16 format mappings
        assert_eq!(nm_v2_map_mtl_pixel_format(20), PixelFormat::R16Unorm as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(60), PixelFormat::Rg16Unorm as u16);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::R16Unorm as u16), 2);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::Rg16Unorm as u16), 4);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::Rgba16Float as u16), 8);
        assert_eq!(nm_v2_required_linear_bytes_per_row(PixelFormat::Rgba16Float as u16, 64), 512);
        assert_eq!(
            nm_v2_required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 256, 4),
            4096
        );

        // 2. Allocate 4x MSAA BGRA8 color, 4x Depth32F, 1x Linear IOSurface-style resolve target,
        //    and 1x UBWC 4.0 resolve target + VS/FS shaders.
        let mut msaa_c = NmV2ResourceInfo::default();
        let mut msaa_d = NmV2ResourceInfo::default();
        let mut res_lin = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 4096 * 256, 4096,
                PixelFormat::Bgra8Unorm as u16, 256, 256, 4096, 0, &mut msaa_c
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::Texture2D as u16, 4096 * 256, 4096,
                PixelFormat::Depth32Float as u16, ImageLayout::Tiled6_3 as u16,
                256, 256, 4096, 0, &mut msaa_d
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 1024 * 256, 4096,
                PixelFormat::Bgra8Unorm as u16, 256, 256, 1024, 0, &mut res_lin
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 4;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0].token_id = msaa_c.token_id;
        rp.colors[0].token_generation = msaa_c.token_generation;
        rp.colors[0].token_kind = msaa_c.token_kind;
        rp.colors[0].token_flags = msaa_c.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::MultisampleResolve as u32;
        rp.depth_stencil.token_id = msaa_d.token_id;
        rp.depth_stencil.token_generation = msaa_d.token_generation;
        rp.depth_stencil.token_kind = msaa_d.token_kind;
        rp.depth_stencil.token_flags = msaa_d.token_flags;
        rp.depth_stencil.load_action = LoadAction::Clear as u32;
        rp.depth_stencil.store_action = StoreAction::DontCare as u32;

        let resolve_att = NmV2RenderAttachmentDesc {
            token_id: res_lin.token_id,
            token_generation: res_lin.token_generation,
            token_kind: res_lin.token_kind,
            token_flags: res_lin.token_flags,
            load_action: LoadAction::DontCare as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        assert_eq!(nm_v2_batch_begin_render_pass_ex(batch, &rp, &resolve_att), NM_V2_OK);

        // Set all 16 viewports + 16 scissors in one FFI call!
        let mut entries = [NmV2ViewportScissorEntry::default(); 16];
        for (i, e) in entries.iter_mut().enumerate() {
            e.origin_x = ((i % 4) * 64) as f32;
            e.origin_y = ((i / 4) * 64) as f32;
            e.width = 64.0;
            e.height = 64.0;
            e.znear = 0.0;
            e.zfar = 1.0;
            e.scissor_x = ((i % 4) * 64) as u32;
            e.scissor_y = ((i / 4) * 64) as u32;
            e.scissor_w = 64;
            e.scissor_h = 64;
            e.viewport_index = i as u32;
        }
        assert_eq!(nm_v2_batch_set_viewports_scissors(batch, entries.as_ptr(), 16), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            sample_count: 4,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        // Layer 4: Present the 1x Linear drawable (flush CCU + UCHE + WFI)
        assert_eq!(
            nm_v2_batch_present_drawable(
                batch,
                res_lin.token_id, res_lin.token_generation, res_lin.token_kind, res_lin.token_flags
            ),
            NM_V2_OK
        );

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        // Zero redundant cache maintenance on OwnedCoherent drawable prepare_cpu_read!
        assert_eq!(
            nm_v2_resource_prepare_cpu_read(
                dev,
                res_lin.token_id, res_lin.token_generation, res_lin.token_kind, res_lin.token_flags
            ),
            NM_V2_OK
        );

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_phase3_layer6_and_layer7_ffi_heap_indirect_mipgen_events_mrt4() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        // 1. Linear mip layout FFI check (128x128 BGRA8, 4 mips, 2 layers)
        let mut mip = NmV2LinearMipLayout::default();
        assert_eq!(
            nm_v2_compute_linear_mip_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 4, 2, &mut mip),
            NM_V2_OK
        );
        assert_eq!(mip.level_pitch[0], 512);
        assert_eq!(mip.level_pitch[3], 64);
        assert_eq!(mip.total_bo_bytes, u64::from(mip.layer_size_bytes) * 2);

        // 2. MTLHeap allocation + aliased sub-resources + makeAliasable + UBWC-in-heap negative
        let mut heap = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Heap as u16, 262_144, 4096, 0, 262_144, 1, 262_144, 0, &mut heap
            ),
            NM_V2_OK
        );
        let mut hbuf_a = NmV2ResourceInfo::default();
        let mut hbuf_b = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev, heap.token_id, heap.token_generation, heap.token_kind, heap.token_flags,
                ResourceKind::Buffer as u16, 0, 8192, 4096, 0, ImageLayout::Linear as u16,
                8192, 1, 8192, &mut hbuf_a
            ),
            NM_V2_OK
        );
        assert_eq!(hbuf_a.gpu_va, heap.gpu_va);
        let mut is_alias = 99u32;
        assert_eq!(
            nm_v2_resource_is_aliasable(
                dev, hbuf_a.token_id, hbuf_a.token_generation, hbuf_a.token_kind, hbuf_a.token_flags,
                &mut is_alias
            ),
            NM_V2_OK
        );
        assert_eq!(is_alias, 0);
        assert_eq!(
            nm_v2_resource_make_aliasable(
                dev, hbuf_a.token_id, hbuf_a.token_generation, hbuf_a.token_kind, hbuf_a.token_flags
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_is_aliasable(
                dev, hbuf_a.token_id, hbuf_a.token_generation, hbuf_a.token_kind, hbuf_a.token_flags,
                &mut is_alias
            ),
            NM_V2_OK
        );
        assert_eq!(is_alias, 1);

        // Overlapping sub-allocation at offset 4096 inside the same heap!
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev, heap.token_id, heap.token_generation, heap.token_kind, heap.token_flags,
                ResourceKind::Buffer as u16, 4096, 8192, 4096, 0, ImageLayout::Linear as u16,
                8192, 1, 8192, &mut hbuf_b
            ),
            NM_V2_OK
        );
        assert_eq!(hbuf_b.gpu_va, heap.gpu_va + 4096);

        // Contract 7 negative: under-sized UBWC4 inside MTLHeap rejected with NM_V2_ERR_PLAN!
        let mut bad_heap_ubwc = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev, heap.token_id, heap.token_generation, heap.token_kind, heap.token_flags,
                ResourceKind::Texture2D as u16, 16384, 65536, 4096,
                PixelFormat::Bgra8Unorm as u16, ImageLayout::Ubwc4 as u16,
                128, 128, 512, &mut bad_heap_ubwc
            ),
            NM_V2_ERR_PLAN
        );

        // 3. Allocate mipmap texture, UBWC4 texture (+ valid same-layout sRGB view!), indirect/index/event buffers,
        //    shaders, and 4 MRT render targets + TILE6_3 depth.
        let mut mip_tex = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, mip.total_bo_bytes, 4096,
                PixelFormat::Bgra8Unorm as u16, 128, 128, mip.level_pitch[0], 0, &mut mip_tex
            ),
            NM_V2_OK
        );
        let ubwc_128 = metal_plan::compute_ubwc4_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 1, 1, 1).unwrap();
        let mut ubwc_tex = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::Texture2D as u16, ubwc_128.total_bo_bytes, 4096,
                PixelFormat::Bgra8Unorm as u16, ImageLayout::Ubwc4 as u16,
                128, 128, ubwc_128.pixel_pitch, 0, &mut ubwc_tex
            ),
            NM_V2_OK
        );
        let mut ubwc_srgb_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view_with_layout(
                dev, ubwc_tex.token_id, ubwc_tex.token_generation, ubwc_tex.token_kind, ubwc_tex.token_flags,
                ResourceKind::TextureView as u16, ImageLayout::Ubwc4 as u16,
                0, ubwc_128.total_bo_bytes, PixelFormat::Bgra8UnormSrgb as u16,
                128, 128, ubwc_128.pixel_pitch, &mut ubwc_srgb_view
            ),
            NM_V2_OK
        );
        assert_eq!(ubwc_srgb_view.gpu_va, ubwc_tex.gpu_va);

        let mut ind_buf = NmV2ResourceInfo::default();
        let mut idx_buf = NmV2ResourceInfo::default();
        let mut ev_buf = NmV2ResourceInfo::default();
        let mut cs = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut ind_buf), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut idx_buf), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut ev_buf), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut cs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);

        let mut mrt = [NmV2ResourceInfo::default(); 4];
        let fmts = [
            (PixelFormat::Bgra8Unorm, 1024u32),
            (PixelFormat::Rgba8UnormSrgb, 1024u32),
            (PixelFormat::Rgba16Float, 2048u32),
            (PixelFormat::Rg8Unorm, 512u32),
        ];
        for (i, &(fmt, stride)) in fmts.iter().enumerate() {
            assert_eq!(
                nm_v2_resource_alloc(
                    dev, ResourceKind::Texture2D as u16, u64::from(stride) * 256, 4096,
                    fmt as u16, 256, 256, stride, 0, &mut mrt[i]
                ),
                NM_V2_OK
            );
        }
        let depth_t = metal_plan::compute_tiled63_layout(256, 256, PixelFormat::Depth32Float as u16, 1, 1).unwrap();
        let mut depth = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::Texture2D as u16, depth_t.total_bo_bytes, 4096,
                PixelFormat::Depth32Float as u16, ImageLayout::Tiled6_3 as u16,
                256, 256, depth_t.pixel_pitch, 0, &mut depth
            ),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        // Heap alias blit + useResource + Indirect Compute + MipGen + Events + Multi-MRT 4x + Indirect Draws!
        assert_eq!(nm_v2_batch_use_resource(batch, heap.token_id, heap.token_generation, heap.token_kind, heap.token_flags, 1), NM_V2_OK);
        assert_eq!(nm_v2_batch_blit_fill_buffer(batch, hbuf_a.token_id, hbuf_a.token_generation, hbuf_a.token_kind, hbuf_a.token_flags, 0, 256, 0x1111_2222), NM_V2_OK);
        assert_eq!(nm_v2_batch_blit_fill_buffer(batch, hbuf_b.token_id, hbuf_b.token_generation, hbuf_b.token_kind, hbuf_b.token_flags, 0, 256, 0x3333_4444), NM_V2_OK);
        assert_eq!(nm_v2_batch_bind_compute_pipeline(batch, cs.token_id, cs.token_generation, cs.token_kind, cs.token_flags, 0, 4, 8, 2, 1), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_dispatch_compute_indirect(
                batch, ind_buf.token_id, ind_buf.token_generation, ind_buf.token_kind, ind_buf.token_flags,
                0, 8, 8, 1, 0x10, core::ptr::null(), core::ptr::null(), core::ptr::null(),
                core::ptr::null(), core::ptr::null(), 0, core::ptr::null(), 0
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_blit_generate_mipmaps(
                batch, mip_tex.token_id, mip_tex.token_generation, mip_tex.token_kind, mip_tex.token_flags,
                4, 2
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_signal_event(batch, ev_buf.token_id, ev_buf.token_generation, ev_buf.token_kind, ev_buf.token_flags, 0, 10), NM_V2_OK);
        assert_eq!(nm_v2_batch_wait_event(batch, ev_buf.token_id, ev_buf.token_generation, ev_buf.token_kind, ev_buf.token_flags, 0, 10, 1), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 4;
        rp.has_depth_stencil = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        for i in 0..4 {
            rp.colors[i] = NmV2RenderAttachmentDesc {
                token_id: mrt[i].token_id,
                token_generation: mrt[i].token_generation,
                token_kind: mrt[i].token_kind,
                token_flags: mrt[i].token_flags,
                load_action: LoadAction::Clear as u32,
                store_action: StoreAction::Store as u32,
                clear_value: [0, 0, 0, 0x3F80_0000],
            };
        }
        rp.depth_stencil = NmV2RenderAttachmentDesc {
            token_id: depth.token_id,
            token_generation: depth.token_generation,
            token_kind: depth.token_kind,
            token_flags: depth.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::DontCare as u32,
            clear_value: [0x3F80_0000, 0, 0, 0],
        };
        assert_eq!(nm_v2_batch_begin_render_pass_mrt(batch, &rp, core::ptr::null(), 0), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        let mut ext = NmV2RenderPipelineMrtExt {
            mrt_count: 4,
            fs_depth_regid: 0xFC,
            fs_smask_regid: 0xFC,
            flags: 0,
            mrts: [NmV2RenderPipelineMrtState::default(); 8],
        };
        for (i, &(fmt, _)) in fmts.iter().enumerate() {
            ext.mrts[i] = NmV2RenderPipelineMrtState {
                pixel_format: fmt as u16,
                color_write_mask: 0xF,
                blend_enable: u8::from(i == 1),
                src_rgb_factor: BlendFactor::SrcAlpha as u8,
                dst_rgb_factor: BlendFactor::OneMinusSrcAlpha as u8,
                rgb_blend_op: BlendOp::Add as u8,
                src_alpha_factor: BlendFactor::One as u8,
                dst_alpha_factor: BlendFactor::OneMinusSrcAlpha as u8,
                alpha_blend_op: BlendOp::Add as u8,
                ps_output_regid: (i * 4) as u8,
                ps_output_half: u8::from(i == 2),
                reserved: 0,
            };
        }
        assert_eq!(nm_v2_batch_bind_render_pipeline_mrt(batch, &pso, &ext), NM_V2_OK);
        assert_eq!(nm_v2_batch_fence_sync(batch, 1), NM_V2_OK);
        assert_eq!(nm_v2_batch_fence_sync(batch, 0), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_draw_primitives_indirect(
                batch, PrimitiveType::TriangleList as u32,
                ind_buf.token_id, ind_buf.token_generation, ind_buf.token_kind, ind_buf.token_flags,
                64, 1, 16
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_draw_indexed_primitives_indirect(
                batch, PrimitiveType::TriangleList as u32,
                idx_buf.token_id, idx_buf.token_generation, idx_buf.token_kind, idx_buf.token_flags,
                0, IndexType::UInt16 as u32,
                ind_buf.token_id, ind_buf.token_generation, ind_buf.token_kind, ind_buf.token_flags,
                128, 1, 20
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn xr10_is_a_frontend_alias_only_and_fp16_views_share_their_backing() {
        // XR10 data supplied by other clients must never be read as RGBA16Float.
        for code in 552..=555 {
            assert_eq!(nm_v2_map_mtl_pixel_format(code), 0);
        }
        let fp16 = nm_v2_map_mtl_pixel_format(115);
        assert_eq!(fp16, PixelFormat::Rgba16Float as u16);
        assert_eq!(nm_v2_bytes_per_pixel(fp16), 8);
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        for side in [64u32, 128] {
            let pitch = side * 8;
            let bytes = u64::from(pitch * side);
            let mut base = NmV2ResourceInfo::default();
            let mut view = NmV2ResourceInfo::default();
            assert_eq!(
                nm_v2_resource_alloc(dev, ResourceKind::Texture2D as u16, bytes, 4096,
                    fp16, side, side, pitch, 0, &mut base),
                NM_V2_OK
            );
            assert_eq!(
                nm_v2_resource_create_view(dev, base.token_id, base.token_generation,
                    base.token_kind, base.token_flags, ResourceKind::TextureView as u16,
                    0, bytes, fp16, side, side, pitch, &mut view),
                NM_V2_OK
            );
            assert_eq!(view.gpu_va, base.gpu_va);
            assert_eq!(view.stride_bytes, pitch);
            for res in [view, base] {
                assert_eq!(
                    nm_v2_resource_destroy(dev, res.token_id, res.token_generation, res.token_kind, res.token_flags),
                    NM_V2_OK
                );
            }
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_maps_packed16_mtl_pixel_formats_and_allocates_linear_textures() {
        // MTLPixelFormatB5G6R5Unorm = 40, A1BGR5Unorm = 41, ABGR4Unorm = 42, BGR5A1Unorm = 43.
        let cases = [
            (40u64, PixelFormat::B5G6R5Unorm),
            (41, PixelFormat::A1Bgr5Unorm),
            (42, PixelFormat::Abgr4Unorm),
            (43, PixelFormat::Bgr5A1Unorm),
        ];
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        for (mtl_fmt, fmt) in cases {
            let code = nm_v2_map_mtl_pixel_format(mtl_fmt);
            assert_eq!(code, fmt as u16, "MTLPixelFormat {mtl_fmt}");
            assert_eq!(nm_v2_bytes_per_pixel(code), 2, "{fmt:?}");
            let mut tex = NmV2ResourceInfo::default();
            assert_eq!(
                nm_v2_resource_alloc(dev, ResourceKind::Texture2D as u16, 16384, 4096, code, 64, 64, 128, 0, &mut tex),
                NM_V2_OK,
                "{fmt:?}"
            );
            assert_eq!(
                nm_v2_resource_destroy(dev, tex.token_id, tex.token_generation, tex.token_kind, tex.token_flags),
                NM_V2_OK
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_phase3_layer8a_desktop_formats_depth_bias_buftex_telemetry_and_237() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        // 1. All real desktop + WebKit/CoreImage Apple MTLPixelFormat mappings
        assert_eq!(nm_v2_map_mtl_pixel_format(1), PixelFormat::A8Unorm as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(25), PixelFormat::R16Float as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(63), PixelFormat::Rg16Uint as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(65), PixelFormat::Rg16Float as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(92), PixelFormat::Rg11B10Float as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(125), PixelFormat::Rgba32Float as u16);
        assert_eq!(nm_v2_map_mtl_pixel_format(250), PixelFormat::Depth16Unorm as u16);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::A8Unorm as u16), 1);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::Rg16Float as u16), 4);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::Rgba32Float as u16), 16);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::Depth16Unorm as u16), 2);

        // 2. Allocate UBWC4 RG16Float, Linear A8Unorm, Tiled D16, Staging Buffer, Shaders, Bindless Pools
        let ubwc_rg16f = metal_plan::compute_ubwc4_layout(128, 128, PixelFormat::Rg16Float as u16, 1, 1, 1).unwrap();
        let d16_t = metal_plan::compute_tiled63_layout(128, 128, PixelFormat::Depth16Unorm as u16, 1, 1).unwrap();
        let mut tex_rg16f = NmV2ResourceInfo::default();
        let mut tex_a8 = NmV2ResourceInfo::default();
        let mut tex_d16 = NmV2ResourceInfo::default();
        let mut staging = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        let mut bl_vs = NmV2ResourceInfo::default();
        let mut bl_fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::Texture2D as u16, ubwc_rg16f.total_bo_bytes, 4096,
                PixelFormat::Rg16Float as u16, ImageLayout::Ubwc4 as u16,
                128, 128, ubwc_rg16f.pixel_pitch, 0, &mut tex_rg16f
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 128 * 128, 4096,
                PixelFormat::A8Unorm as u16, 128, 128, 128, 0, &mut tex_a8
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::Texture2D as u16, d16_t.total_bo_bytes, 4096,
                PixelFormat::Depth16Unorm as u16, ImageLayout::Tiled6_3 as u16,
                128, 128, d16_t.pixel_pitch, 0, &mut tex_d16
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 65536, 4096, 0, 65536, 1, 65536, 0, &mut staging), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 16384, 4096, 0, 16384, 1, 16384, 0, &mut bl_vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 16384, 4096, 0, 16384, 1, 16384, 0, &mut bl_fs), NM_V2_OK);

        // 3. Record Blit buf<->tex, Depth-only MRT=0 pass (#237.2), GMEM UBWC4 pass + DepthBias + VS/FS Bindless(0,1)
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer_to_texture(
                batch, staging.token_id, staging.token_generation, staging.token_kind, staging.token_flags,
                0, 256, tex_rg16f.token_id, tex_rg16f.token_generation, tex_rg16f.token_kind, tex_rg16f.token_flags,
                0, 128, 128, ubwc_rg16f.pixel_pitch, 0, 0, 64, 32
            ),
            NM_V2_OK
        );

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 2;
        rp.has_depth_stencil = 1;
        rp.render_width = 128;
        rp.render_height = 128;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: tex_rg16f.token_id,
            token_generation: tex_rg16f.token_generation,
            token_kind: tex_rg16f.token_kind,
            token_flags: tex_rg16f.token_flags,
            load_action: LoadAction::Load as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        rp.colors[1] = NmV2RenderAttachmentDesc {
            token_id: tex_a8.token_id,
            token_generation: tex_a8.token_generation,
            token_kind: tex_a8.token_kind,
            token_flags: tex_a8.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0, 0, 0, 0x3F80_0000],
        };
        rp.depth_stencil = NmV2RenderAttachmentDesc {
            token_id: tex_d16.token_id,
            token_generation: tex_d16.token_generation,
            token_kind: tex_d16.token_kind,
            token_flags: tex_d16.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0x3F80_0000, 0, 0, 0],
        };
        assert_eq!(nm_v2_batch_begin_render_pass_mrt(batch, &rp, core::ptr::null(), 0), NM_V2_OK);
        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Rg16Float as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_graphics_bindless(batch, 0, bl_vs.token_id, bl_vs.token_generation, bl_vs.token_kind, bl_vs.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_graphics_bindless(batch, 1, bl_fs.token_id, bl_fs.token_generation, bl_fs.token_kind, bl_fs.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_depth_bias(batch, 1.0, 2.0, 0.05, 1, 3), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        // Depth-only Sysmem pass (#237.2)
        let mut rp_d = NmV2RenderPassDesc::default();
        rp_d.color_count = 0;
        rp_d.has_depth_stencil = 1;
        rp_d.render_width = 128;
        rp_d.render_height = 128;
        rp_d.sample_count = 1;
        rp_d.render_mode = RenderMode::Sysmem as u32;
        rp_d.depth_stencil = rp.depth_stencil;
        assert_eq!(nm_v2_batch_begin_render_pass_mrt(batch, &rp_d, core::ptr::null(), 0), NM_V2_OK);
        let mut depth_pso = pso;
        depth_pso.mrt0_format = PixelFormat::None as u32;
        depth_pso.ps_output_regid = 0xFC;
        let depth_ext = NmV2RenderPipelineMrtExt {
            mrt_count: 0,
            fs_depth_regid: 0xFC,
            fs_smask_regid: 0xFC,
            flags: 0,
            mrts: [NmV2RenderPipelineMrtState::default(); 8],
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline_mrt(batch, &depth_pso, &depth_ext), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        assert_eq!(
            nm_v2_batch_blit_copy_texture_to_buffer(
                batch, tex_rg16f.token_id, tex_rg16f.token_generation, tex_rg16f.token_kind, tex_rg16f.token_flags,
                0, 128, 128, ubwc_rg16f.pixel_pitch, 0, 0, 64, 32,
                staging.token_id, staging.token_generation, staging.token_kind, staging.token_flags, 0, 256
            ),
            NM_V2_OK
        );

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_device_wait_idle(dev, 1_000_000), NM_V2_OK);

        // 4. Verify Phase 5 Telemetry Counters!
        let mut snap = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.ubwc_alloc_count, 1);
        assert_eq!(snap.linear_alloc_count, 1);
        assert_eq!(snap.tiled_alloc_count, 1);
        assert_eq!(snap.gmem_pass_count, 1);
        assert_eq!(snap.sysmem_pass_count, 1);
        assert_eq!(snap.ubwc_pass_count, 1);
        assert_eq!(snap.submit_count, 1);
        assert_eq!(snap.completed_count, 1);
        assert!(snap.last_complete_ns >= snap.last_submit_ns);

        // 5. Verify pipeline cache key digest with linked_hashes changes digest!
        let rev = c"nm-air-v2";
        let z = [0u8; 32];
        let lh1 = [0x11u8; 32];
        let lh2 = [0x22u8; 32];
        let mut d1 = [0u8; 16];
        let mut d2 = [0u8; 16];
        let fmts = [PixelFormat::Rg16Float as u16];
        assert_eq!(
            nm_v2_pipeline_cache_key_digest_ex(
                rev.as_ptr(), 1, z.as_ptr(), z.as_ptr(), fmts.as_ptr(), 1, 1,
                lh1.as_ptr(), 1, z.as_ptr(), z.as_ptr(), 0, 0, d1.as_mut_ptr()
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_pipeline_cache_key_digest_ex(
                rev.as_ptr(), 1, z.as_ptr(), z.as_ptr(), fmts.as_ptr(), 1, 1,
                lh2.as_ptr(), 1, z.as_ptr(), z.as_ptr(), 0, 0, d2.as_mut_ptr()
            ),
            NM_V2_OK
        );
        assert_ne!(d1, d2);

        // Reset telemetry clears counters cleanly
        assert_eq!(nm_v2_device_reset_telemetry(dev), NM_V2_OK);
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.submit_count, 0);
        assert_eq!(snap.gmem_pass_count, 0);

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_phase5a_gmem_pass_fusion_telemetry() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 256 * 256 * 4, 4096,
                PixelFormat::Bgra8Unorm as u16, 256, 256, 1024, 0, &mut rt
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };

        for load in [LoadAction::Clear as u32, LoadAction::Load as u32, LoadAction::Load as u32] {
            let mut rp = NmV2RenderPassDesc::default();
            rp.color_count = 1;
            rp.render_width = 256;
            rp.render_height = 256;
            rp.sample_count = 1;
            rp.render_mode = RenderMode::Gmem as u32;
            rp.colors[0] = NmV2RenderAttachmentDesc {
                token_id: rt.token_id,
                token_generation: rt.token_generation,
                token_kind: rt.token_kind,
                token_flags: rt.token_flags,
                load_action: load,
                store_action: StoreAction::Store as u32,
                clear_value: [0, 0, 0, 0x3F80_0000],
            };
            assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);
            assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
            assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
            assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);
        }

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        let mut snap = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.gmem_pass_count, 1);
        assert_eq!(snap.sysmem_pass_count, 0);
        assert_eq!(snap.gmem_fused_pass_count, 2);

        assert_eq!(nm_v2_device_reset_telemetry(dev), NM_V2_OK);
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.gmem_fused_pass_count, 0);

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn p0_1_full_linkage_bind_and_p1_2_ffi_bounds_hardening() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 128 * 128 * 4, 4096,
                PixelFormat::Bgra8Unorm as u16, 128, 128, 512, 0, &mut rt
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        // P1-2: oversized ref_count (> 4096) rejected cleanly without OOM / panic!
        assert_eq!(
            nm_v2_batch_set_compute_bindless_ex(
                batch, 0, rt.token_id, rt.token_generation, rt.token_kind, rt.token_flags,
                core::ptr::null(), core::ptr::null(), core::ptr::null(), core::ptr::null(),
                core::ptr::null(), MAX_BINDLESS_REFS + 1
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_batch_set_graphics_bindless_ex(
                batch, 0, rt.token_id, rt.token_generation, rt.token_kind, rt.token_flags,
                core::ptr::null(), core::ptr::null(), core::ptr::null(), core::ptr::null(),
                core::ptr::null(), MAX_BINDLESS_REFS + 1
            ),
            NM_V2_ERR_INVALID_ARG
        );

        // P1-2: segment range validation rejects OOB and u32 overflow safely.
        let words = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        let good_seg = NmIbSegmentDesc {
            ib_index: 0, word_offset: 1, word_count: 2,
            bo_ref_start: 0, bo_ref_count: 0, reloc_start: 0, reloc_count: 0, flags: 0,
        };
        assert_eq!(validate_and_slice_segments(&words, &[good_seg]).unwrap(), vec![&words[1..3]]);
        let oob_seg = NmIbSegmentDesc { word_offset: 3, word_count: 2, ..good_seg };
        assert_eq!(validate_and_slice_segments(&words, &[oob_seg]), Err(NM_V2_ERR_EMIT));
        let ovf_seg = NmIbSegmentDesc { word_offset: u32::MAX, word_count: 2, ..good_seg };
        assert_eq!(validate_and_slice_segments(&words, &[ovf_seg]), Err(NM_V2_ERR_EMIT));

        // P0-1: bind_render_pipeline_full accepts valid 12-output linkage ext and rejects bad counts.
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 128;
        rp.render_height = 128;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Sysmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0, 0, 0, 0x3F80_0000],
        };
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            vs_out_count: 12,
            ..NmV2RenderPipelineDesc::default()
        };
        let mut link = NmV2RenderPipelineLinkageExt {
            flags: native_metal_schema::linkage_flags::HAS_VARMASK
                | native_metal_schema::linkage_flags::FRAG_FACE,
            sp_out_reg_count: 6,
            sp_vpc_dst_count: 3,
            layer_loc: 48,
            viewport_loc: 49,
            primid_loc: 50,
            viewid_loc: 51,
            fs_fragcoord_compmask: 0xF,
            fs_face_regid: 8,
            fs_sample_id_regid: 0xFC,
            fs_sample_mask_in_regid: 0xFC,
            fs_coord_xy_regid: 4,
            fs_coord_zw_regid: 6,
            fs_stencilref_regid: 0xFC,
            fs_ij_regid: [0, 0xFC, 0xFC, 0xFC, 0xFC, 0xFC, 0xFC],
            reserved: 0,
            vs_out_reg: [0x0F00_0F00; 16],
            vs_vpc_dst: [0x0C08_0400; 8],
            vpc_interp_mode: [0x5555_5555; 8],
            vpc_ps_repl_mode: [0; 8],
            varmask: [0xFF, 0, 0, 0],
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline_full(batch, &pso, core::ptr::null(), &link), NM_V2_OK);
        link.sp_out_reg_count = 17;
        assert_eq!(nm_v2_batch_bind_render_pipeline_full(batch, &pso, core::ptr::null(), &link), NM_V2_ERR_INVALID_ARG);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn bgr10a2_unorm_texture_alloc_and_format_map() {
        assert_eq!(nm_v2_map_mtl_pixel_format(94), PixelFormat::Bgr10A2Unorm as u16);
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let mut tex = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4,
                4096,
                PixelFormat::Bgr10A2Unorm as u16,
                256,
                256,
                1024,
                0,
                &mut tex
            ),
            NM_V2_OK
        );
        assert_eq!(tex.stride_bytes, 1024);
        assert!(tex.size_bytes >= 256 * 1024);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn audit_v6_pass_c2_ffi_regressions() {
        // 1. C2-P0.5: Cross-device batch commit MUST fail with NM_V2_ERR_INVALID_ARG!
        let mut dev_a: *mut NmV2Device = core::ptr::null_mut();
        let mut dev_b: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev_a), NM_V2_OK);
        assert_eq!(nm_v2_device_create(0, &mut dev_b), NM_V2_OK);
        let mut batch_a: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev_a, &mut batch_a), NM_V2_OK);
        assert!(!batch_a.is_null());
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev_b, batch_a, &mut fence), NM_V2_ERR_INVALID_ARG);

        // 2. C2-P1: Non-zero bound_count or push_const_bytes with NULL pointers MUST fail cleanly!
        assert_eq!(
            nm_v2_batch_dispatch_compute_indirect_ex(
                batch_a,
                1, 1, ResourceKind::Buffer as u16, 0, 0,
                8, 1, 1, 0xFC,
                core::ptr::null(), core::ptr::null(), core::ptr::null(),
                core::ptr::null(), core::ptr::null(), 1,
                core::ptr::null(), 0,
                0, 0, 0, 0, 0,
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_batch_dispatch_compute_indirect_ex(
                batch_a,
                1, 1, ResourceKind::Buffer as u16, 0, 0,
                8, 1, 1, 0xFC,
                core::ptr::null(), core::ptr::null(), core::ptr::null(),
                core::ptr::null(), core::ptr::null(), 0,
                core::ptr::null(), 16, // non-zero len with NULL ptr!
                0, 0, 0, 0, 0,
            ),
            NM_V2_ERR_INVALID_ARG
        );

        // 3. Additive ext2 + barrier + begin_render_pass FFI roundtrip on dev_a!
        let mut rt = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        let mut pvt = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev_a, ResourceKind::Texture2D as u16, 256 * 256 * 4, 4096, PixelFormat::Bgra8Unorm as u16, 256, 256, 1024, 0, &mut rt), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev_a, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev_a, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev_a, ResourceKind::Buffer as u16, 12 * 1024 * 1024, 4096, 0, 12 * 1024 * 1024, 1, 12 * 1024 * 1024, 0, &mut pvt), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Sysmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_ex(batch_a, &rp, core::ptr::null(), 0, 1),
            NM_V2_OK
        );
        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            vs_out_count: 1,
            ..NmV2RenderPipelineDesc::default()
        };
        let ext2 = NmV2RenderPipelineExt2 {
            fs_pvtmem_va: pvt.gpu_va,
            fs_pvtmem_size_per_item: 512,
            fs_pvtmem_total_size: 2 * 1024 * 1024,
            clip_dist_03_loc: 255,
            clip_dist_47_loc: 255,
            ..NmV2RenderPipelineExt2::default()
        };
        assert_eq!(
            nm_v2_batch_bind_render_pipeline_full_ext2(
                batch_a,
                &pso,
                core::ptr::null(),
                core::ptr::null(),
                &ext2,
                0, 0, 0, 0,
                pvt.token_id, pvt.token_generation, pvt.token_kind, pvt.token_flags,
                0,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_barrier(batch_a, 1, 1), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch_a), NM_V2_OK);
        assert_eq!(nm_v2_batch_commit(dev_a, batch_a, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev_a, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch_a);
        unsafe { nm_v2_device_destroy(dev_b) };
        unsafe { nm_v2_device_destroy(dev_a) };
    }

    #[test]
    fn stage_b_run7_desktop_quota_high_draw_and_last_error_regressions() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        // 1. Bug #2 regression: desktop resident memory quota must exceed the old 512 MiB cap
        //    so 3048x2032 WindowServer surfaces + IOSurfaces (~608 MiB) never hit QuotaExceeded.
        let mut owned_res = Vec::new();
        for _ in 0..4 {
            let mut r = NmV2ResourceInfo::default();
            assert_eq!(
                nm_v2_resource_alloc(
                    dev,
                    ResourceKind::Texture2D as u16,
                    32 * 1024 * 1024,
                    4096,
                    PixelFormat::Bgra8Unorm as u16,
                    3048,
                    2032,
                    12288,
                    0,
                    &mut r,
                ),
                NM_V2_OK
            );
            owned_res.push(r);
        }
        let mut ios_backing = vec![0u8; 48 * 1024 * 1024 + 4096];
        let aligned_ptr = ((ios_backing.as_mut_ptr() as usize) + 4095) & !4095;
        let mut imported_res = Vec::new();
        for _ in 0..10 {
            let mut r = NmV2ResourceInfo::default();
            assert_eq!(
                nm_v2_resource_alloc(
                    dev,
                    ResourceKind::ExternalIoSurface as u16,
                    48 * 1024 * 1024,
                    4096,
                    PixelFormat::Bgra8Unorm as u16,
                    3048,
                    2032,
                    12288,
                    aligned_ptr as u64,
                    &mut r,
                ),
                NM_V2_OK
            );
            imported_res.push(r);
        }
        let mut stats = NmV2MemoryStats::default();
        assert_eq!(nm_v2_device_memory_stats(dev, &mut stats), NM_V2_OK);
        assert!(
            stats.resident_bytes >= 600 * 1024 * 1024,
            "expected >=600 MiB resident (old 512 MiB cap lifted), got {}",
            stats.resident_bytes
        );

        // 2. Diagnostic detail API (`nm_v2_device_copy_last_error`) reports exact error strings.
        let mut bad_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                owned_res[0].token_id,
                owned_res[0].token_generation,
                owned_res[0].token_kind,
                owned_res[0].token_flags,
                ResourceKind::TextureView as u16,
                64 * 1024 * 1024, // out of bounds for 32 MiB parent!
                4096,
                PixelFormat::Bgra8Unorm as u16,
                32,
                32,
                128,
                &mut bad_view,
            ),
            NM_V2_ERR_INVALID_ARG
        );
        let mut err_buf = [0 as core::ffi::c_char; 256];
        let n = nm_v2_device_copy_last_error(dev, err_buf.as_mut_ptr(), err_buf.len() as u32);
        assert!(n > 0);
        let detail = unsafe { std::ffi::CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            detail.contains("out of bounds"),
            "unexpected last_error detail: {detail}"
        );

        // 3. Bug #1 regression: 48-draw WindowServer-scale render pass with per-draw VS/FS bindless
        //    pools & UBOs (>200 BOs, >600 relocs) commits cleanly via nm_v2_batch_commit.
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs
            ),
            NM_V2_OK
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 3048;
        rp.render_height = 2032;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: owned_res[0].token_id,
            token_generation: owned_res[0].token_generation,
            token_kind: owned_res[0].token_kind,
            token_flags: owned_res[0].token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_ex(batch, &rp, core::ptr::null(), 0, 1),
            NM_V2_OK
        );
        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            vs_out_count: 1,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(
            nm_v2_batch_bind_render_pipeline_full_ext2(
                batch, &pso, core::ptr::null(), core::ptr::null(), core::ptr::null(),
                0, 0, 0, 0, 0, 0, 0, 0, 0
            ),
            NM_V2_OK
        );
        let mut pools = Vec::new();
        for _ in 0..48 {
            let mut p0 = NmV2ResourceInfo::default();
            let mut p1 = NmV2ResourceInfo::default();
            assert_eq!(
                nm_v2_resource_alloc(
                    dev, ResourceKind::DescriptorPool as u16, 16384, 4096, 0, 16384, 1, 16384, 0, &mut p0
                ),
                NM_V2_OK
            );
            assert_eq!(
                nm_v2_resource_alloc(
                    dev, ResourceKind::DescriptorPool as u16, 16384, 4096, 0, 16384, 1, 16384, 0, &mut p1
                ),
                NM_V2_OK
            );
            let ref_ids = [owned_res[1].token_id, owned_res[2].token_id, owned_res[3].token_id];
            let ref_gens = [owned_res[1].token_generation, owned_res[2].token_generation, owned_res[3].token_generation];
            let ref_kinds = [owned_res[1].token_kind, owned_res[2].token_kind, owned_res[3].token_kind];
            let ref_flags = [0u16; 3];
            let ref_writes = [0u8; 3];
            assert_eq!(
                nm_v2_batch_set_graphics_bindless_ex(
                    batch, 0, p0.token_id, p0.token_generation, p0.token_kind, p0.token_flags,
                    ref_ids.as_ptr(), ref_gens.as_ptr(), ref_kinds.as_ptr(), ref_flags.as_ptr(), ref_writes.as_ptr(), 3
                ),
                NM_V2_OK
            );
            assert_eq!(
                nm_v2_batch_set_graphics_bindless_ex(
                    batch, 1, p1.token_id, p1.token_generation, p1.token_kind, p1.token_flags,
                    ref_ids.as_ptr(), ref_gens.as_ptr(), ref_kinds.as_ptr(), ref_flags.as_ptr(), ref_writes.as_ptr(), 3
                ),
                NM_V2_OK
            );
            assert_eq!(
                nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 6, 1, 0),
                NM_V2_OK
            );
            pools.push(p0);
            pools.push(p1);
        }
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        for r in pools.into_iter().chain(imported_res).chain(owned_res).chain([vs, fs]) {
            assert_eq!(
                nm_v2_resource_destroy(dev, r.token_id, r.token_generation, r.token_kind, r.token_flags),
                NM_V2_OK
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn stage_b_run8_stencil8_format_map_and_persistent_stencil_commit() {
        assert_eq!(nm_v2_map_mtl_pixel_format(253), PixelFormat::Stencil8 as u16);
        assert_eq!(nm_v2_bytes_per_pixel(PixelFormat::Stencil8 as u16), 1);

        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                256,
                256,
                1024,
                0,
                &mut rt,
            ),
            NM_V2_OK
        );

        let s8_layout = metal_plan::layout::compute_tiled63_layout(
            256,
            256,
            PixelFormat::Stencil8 as u16,
            1,
            1,
        )
        .unwrap();
        let mut s8 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                s8_layout.total_bo_bytes,
                4096,
                PixelFormat::Stencil8 as u16,
                ImageLayout::Tiled6_3 as u16,
                256,
                256,
                s8_layout.pixel_pitch,
                0,
                &mut s8,
            ),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert!(!batch.is_null());
        let mut rp = NmV2RenderPassDesc::default();
        rp.render_width = 256;
        rp.render_height = 256;
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.stencil_clear_value = 0x11;
        rp.stencil_flags = native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS
            | ((LoadAction::Clear as u32) << native_metal_schema::attachment_flags::STENCIL_LOAD_SHIFT)
            | ((StoreAction::Store as u32) << native_metal_schema::attachment_flags::STENCIL_STORE_SHIFT);
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        rp.depth_stencil = NmV2RenderAttachmentDesc {
            token_id: s8.token_id,
            token_generation: s8.token_generation,
            token_kind: s8.token_kind,
            token_flags: s8.token_flags,
            load_action: LoadAction::DontCare as u32,
            store_action: StoreAction::DontCare as u32,
            clear_value: [0; 4],
        };
        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_ex(batch, &rp, core::ptr::null(), 0, 1),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        assert_eq!(
            nm_v2_resource_destroy(dev, s8.token_id, s8.token_generation, s8.token_kind, s8.token_flags),
            NM_V2_OK
        );

        // Stage B Run #9: 2-slice TILE6_3 Stencil8 allows slice-1 sub-view while rejecting
        // misaligned/OOB tiled views!
        let s8_arr_layout = metal_plan::layout::compute_tiled63_layout(
            256,
            256,
            PixelFormat::Stencil8 as u16,
            1,
            2,
        )
        .unwrap();
        let mut s8_arr = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                s8_arr_layout.total_bo_bytes,
                4096,
                PixelFormat::Stencil8 as u16,
                ImageLayout::Tiled6_3 as u16,
                256,
                256,
                s8_arr_layout.pixel_pitch,
                0,
                &mut s8_arr,
            ),
            NM_V2_OK
        );
        let mut s8_slice1 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view_with_layout(
                dev,
                s8_arr.token_id,
                s8_arr.token_generation,
                s8_arr.token_kind,
                s8_arr.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                u64::from(s8_arr_layout.layer_size),
                u64::from(s8_arr_layout.layer_size),
                PixelFormat::Stencil8 as u16,
                256,
                256,
                s8_arr_layout.pixel_pitch,
                &mut s8_slice1,
            ),
            NM_V2_OK
        );
        assert_eq!(
            s8_slice1.gpu_va,
            s8_arr.gpu_va + u64::from(s8_arr_layout.layer_size)
        );
        // Misaligned offset over TILE6_3 must still be rejected!
        let mut bad_view = NmV2ResourceInfo::default();
        assert_ne!(
            nm_v2_resource_create_view_with_layout(
                dev,
                s8_arr.token_id,
                s8_arr.token_generation,
                s8_arr.token_kind,
                s8_arr.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                4096,
                u64::from(s8_arr_layout.layer_size),
                PixelFormat::Stencil8 as u16,
                256,
                256,
                s8_arr_layout.pixel_pitch,
                &mut bad_view,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                s8_slice1.token_id,
                s8_slice1.token_generation,
                s8_slice1.token_kind,
                s8_slice1.token_flags
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                s8_arr.token_id,
                s8_arr.token_generation,
                s8_arr.token_kind,
                s8_arr.token_flags
            ),
            NM_V2_OK
        );

        assert_eq!(
            nm_v2_resource_destroy(dev, rt.token_id, rt.token_generation, rt.token_kind, rt.token_flags),
            NM_V2_OK
        );
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn stage_b_run9_followup_regressions() {
        let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        mock.params_flags &= !backend_xnu_adreno::abi::params_flags::OWNED_COHERENT;
        let backend = XnuAdrenoBackend::new(mock, 1).expect("connect non-coherent mock backend");
        let dev = device_create_with_backend(backend);

        // 1) Exact parent sample_count validation for TILE6_3 slice views:
        //    (a) A 64x1 1x Stencil8 surface with padded stride=256 (size=8192) MUST reject
        //        offset=4096, size=4096 even though 2x Stencil8 has pixel_pitch=256, layer_size=4096.
        //    (b) A 2-slice 256x256 2x Stencil8 surface MUST reject slice-1 views until its true
        //        sample_count=2 is registered via `nm_v2_resource_set_sample_count`, and then accept
        //        slice-1 at `layer_size` while rejecting half-slice / 1x-stride offsets!
        let s8_2x_small = metal_plan::layout::compute_tiled63_layout(
            64,
            1,
            PixelFormat::Stencil8 as u16,
            2,
            1,
        )
        .unwrap();
        assert_eq!(s8_2x_small.pixel_pitch, 256);
        assert_eq!(s8_2x_small.layer_size, 4096);

        let mut p1x = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                8192,
                4096,
                PixelFormat::Stencil8 as u16,
                ImageLayout::Tiled6_3 as u16,
                64,
                1,
                256,
                0,
                &mut p1x,
            ),
            NM_V2_OK
        );
        let mut bad_half = NmV2ResourceInfo::default();
        assert_ne!(
            nm_v2_resource_create_view_with_layout(
                dev,
                p1x.token_id,
                p1x.token_generation,
                p1x.token_kind,
                p1x.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                4096,
                4096,
                PixelFormat::Stencil8 as u16,
                64,
                1,
                256,
                &mut bad_half,
            ),
            NM_V2_OK
        );

        let s8_2x = metal_plan::layout::compute_tiled63_layout(
            256,
            256,
            PixelFormat::Stencil8 as u16,
            2,
            2,
        )
        .unwrap();
        let mut p2x = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                s8_2x.total_bo_bytes,
                4096,
                PixelFormat::Stencil8 as u16,
                ImageLayout::Tiled6_3 as u16,
                256,
                256,
                s8_2x.pixel_pitch,
                0,
                &mut p2x,
            ),
            NM_V2_OK
        );
        // Before registering sample_count=2, parent defaults to 1x -> slice-1 MUST fail!
        let mut unreg_slice = NmV2ResourceInfo::default();
        assert_ne!(
            nm_v2_resource_create_view_with_layout(
                dev,
                p2x.token_id,
                p2x.token_generation,
                p2x.token_kind,
                p2x.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                u64::from(s8_2x.layer_size),
                u64::from(s8_2x.layer_size),
                PixelFormat::Stencil8 as u16,
                256,
                256,
                s8_2x.pixel_pitch,
                &mut unreg_slice,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_resource_set_sample_count(dev, p2x.token_id, 2), NM_V2_OK);
        let mut ok_slice1 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view_with_layout(
                dev,
                p2x.token_id,
                p2x.token_generation,
                p2x.token_kind,
                p2x.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                u64::from(s8_2x.layer_size),
                u64::from(s8_2x.layer_size),
                PixelFormat::Stencil8 as u16,
                256,
                256,
                s8_2x.pixel_pitch,
                &mut ok_slice1,
            ),
            NM_V2_OK
        );
        assert_eq!(ok_slice1.gpu_va, p2x.gpu_va + u64::from(s8_2x.layer_size));
        // Misaligned half-slice offset (1x layer_size) MUST still be rejected on 2x parent!
        assert_ne!(
            nm_v2_resource_create_view_with_layout(
                dev,
                p2x.token_id,
                p2x.token_generation,
                p2x.token_kind,
                p2x.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                u64::from(s8_2x.layer_size) / 2,
                u64::from(s8_2x.layer_size),
                PixelFormat::Stencil8 as u16,
                256,
                256,
                s8_2x.pixel_pitch,
                &mut unreg_slice,
            ),
            NM_V2_OK
        );

        // 2) Aliased HostImport view cache maintenance in BOTH directions:
        //    - GPU write to view `v1` -> CPU read of parent `parent` invalidates `parent`
        //    - GPU write to view `v1` -> CPU read of sibling view `v2` invalidates `parent`
        //    - CPU write to `parent` -> GPU read via view `v2` cleans `parent`
        let mut backing = vec![0u8; 16384];
        let aligned_backing = (backing.as_mut_ptr() as usize + 4095) & !4095;
        let mut parent = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                8192,
                4096,
                0,
                0,
                0,
                0,
                aligned_backing as u64,
                &mut parent,
            ),
            NM_V2_OK
        );
        let mut v1 = NmV2ResourceInfo::default();
        let mut v2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                parent.token_id,
                parent.token_generation,
                parent.token_kind,
                parent.token_flags,
                ResourceKind::Buffer as u16,
                0,
                4096,
                0,
                0,
                0,
                0,
                &mut v1,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                parent.token_id,
                parent.token_generation,
                parent.token_kind,
                parent.token_flags,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                0,
                0,
                0,
                0,
                &mut v2,
            ),
            NM_V2_OK
        );

        let mut dst = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 0, 0, 0, 0, &mut dst),
            NM_V2_OK
        );

        // (a) GPU write via `v1`, then CPU read via `parent` -> cache_invalidate_calls increments!
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_fill_buffer(
                batch,
                v1.token_id,
                v1.token_generation,
                v1.token_kind,
                v1.token_flags,
                0,
                64,
                0xDEADBEEF,
            ),
            NM_V2_OK
        );
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch);

        let mut t0 = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut t0), NM_V2_OK);
        assert_eq!(
            nm_v2_resource_prepare_cpu_read(
                dev,
                parent.token_id,
                parent.token_generation,
                parent.token_kind,
                parent.token_flags,
            ),
            NM_V2_OK
        );
        let mut t1 = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut t1), NM_V2_OK);
        assert_eq!(t1.cache_invalidate_calls, t0.cache_invalidate_calls + 1);

        // (b) GPU write via `v1`, then CPU read via sibling view `v2` -> cache_invalidate_calls increments!
        let mut batch2: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch2), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_fill_buffer(
                batch2,
                v1.token_id,
                v1.token_generation,
                v1.token_kind,
                v1.token_flags,
                0,
                64,
                0xCAFEBABE,
            ),
            NM_V2_OK
        );
        let mut fence2 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch2, &mut fence2), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence2, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch2);

        assert_eq!(
            nm_v2_resource_prepare_cpu_read(
                dev,
                v2.token_id,
                v2.token_generation,
                v2.token_kind,
                v2.token_flags,
            ),
            NM_V2_OK
        );
        let mut t2 = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut t2), NM_V2_OK);
        assert_eq!(t2.cache_invalidate_calls, t1.cache_invalidate_calls + 1);

        // (c) CPU write via `parent`, then GPU read via view `v2` -> cache_clean_calls increments!
        assert_eq!(
            nm_v2_resource_mark_cpu_written(
                dev,
                parent.token_id,
                parent.token_generation,
                parent.token_kind,
                parent.token_flags,
            ),
            NM_V2_OK
        );
        let mut batch3: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch3), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                batch3,
                v2.token_id,
                v2.token_generation,
                v2.token_kind,
                v2.token_flags,
                0,
                dst.token_id,
                dst.token_generation,
                dst.token_kind,
                dst.token_flags,
                0,
                64,
            ),
            NM_V2_OK
        );
        let mut fence3 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch3, &mut fence3), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence3, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch3);

        let mut t3 = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut t3), NM_V2_OK);
        assert_eq!(t3.cache_clean_calls, t2.cache_clean_calls + 1);

        let _ = nm_v2_resource_destroy(dev, ok_slice1.token_id, ok_slice1.token_generation, ok_slice1.token_kind, ok_slice1.token_flags);
        let _ = nm_v2_resource_destroy(dev, p2x.token_id, p2x.token_generation, p2x.token_kind, p2x.token_flags);
        let _ = nm_v2_resource_destroy(dev, p1x.token_id, p1x.token_generation, p1x.token_kind, p1x.token_flags);
        let _ = nm_v2_resource_destroy(dev, v2.token_id, v2.token_generation, v2.token_kind, v2.token_flags);
        let _ = nm_v2_resource_destroy(dev, v1.token_id, v1.token_generation, v1.token_kind, v1.token_flags);
        let _ = nm_v2_resource_destroy(dev, parent.token_id, parent.token_generation, parent.token_kind, parent.token_flags);
        let _ = nm_v2_resource_destroy(dev, dst.token_id, dst.token_generation, dst.token_kind, dst.token_flags);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn phase5_import_ro_ffi_and_deferred_retire_drain_retry() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            *g.backend.mock_controls().unwrap().enforce_import_alias_class = true;
        }

        let mut nv12_buf = vec![0u8; 20480];
        let nv12_base = (nv12_buf.as_mut_ptr() as usize + 4095) & !4095;

        // 1. Allocate single shared RO root for NV12 (Y + UV planes), verifying `import ro`
        //    (`BO_MAP(READ)`, OwnedCoherent, gpu_access_mask == 1).
        let mut ro_root = NmV2ResourceInfo::default();
        let mut eff_mask = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                12288,
                4096,
                PixelFormat::R8Unorm as u16,
                ImageLayout::Linear as u16,
                64,
                64,
                64,
                nv12_base as u64,
                1,
                &mut eff_mask,
                &mut ro_root,
            ),
            NM_V2_OK
        );
        assert_eq!(eff_mask, 1);
        assert_eq!(ro_root.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(
                g.backend.transport().last_mapped_permissions,
                Some(backend_xnu_adreno::abi::map_perm::READ)
            );
        }

        // 2. Two sub-views (Y + UV) share the single RO root without duplicate BO_IMPORT!
        let mut y_view = NmV2ResourceInfo::default();
        let mut uv_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                ro_root.token_id,
                ro_root.token_generation,
                ro_root.token_kind,
                ro_root.token_flags,
                ResourceKind::ExternalIoSurface as u16,
                0,
                4096,
                PixelFormat::R8Unorm as u16,
                64,
                64,
                64,
                &mut y_view,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                ro_root.token_id,
                ro_root.token_generation,
                ro_root.token_kind,
                ro_root.token_flags,
                ResourceKind::ExternalIoSurface as u16,
                4096,
                4096,
                PixelFormat::Rg8Unorm as u16,
                32,
                32,
                64,
                &mut uv_view,
            ),
            NM_V2_OK
        );
        assert_eq!(uv_view.gpu_va, ro_root.gpu_va + 4096);

        // 3. GPU WRITE targeting RO view MUST be rejected by `metal-plan` BEFORE PM4 emit!
        let mut bad_batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut bad_batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_fill_buffer(
                bad_batch,
                y_view.token_id,
                y_view.token_generation,
                y_view.token_kind,
                y_view.token_flags,
                0,
                64,
                0x11223344,
            ),
            NM_V2_OK
        );
        let mut bad_fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, bad_batch, &mut bad_fence), NM_V2_ERR_PLAN);
        assert_eq!(bad_fence, 0);
        nm_v2_batch_destroy(bad_batch);

        // 4. Submit an in-flight batch READING `y_view`, then destroy `y_view`, `uv_view`, and
        //    `ro_root` BEFORE waiting (so `ro_root` enters deferred destruction while still mapped
        //    RO in kernel SMMU!). An immediate RW import of the SAME address MUST trigger
        //    deferred-retire fence drain + retry and SUCCEED cleanly!
        let mut dst = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 0, 0, 0, 0, &mut dst),
            NM_V2_OK
        );
        let mut read_batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut read_batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                read_batch,
                y_view.token_id,
                y_view.token_generation,
                y_view.token_kind,
                y_view.token_flags,
                0,
                dst.token_id,
                dst.token_generation,
                dst.token_kind,
                dst.token_flags,
                0,
                64,
            ),
            NM_V2_OK
        );
        let mut inflight_fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, read_batch, &mut inflight_fence), NM_V2_OK);
        assert!(inflight_fence > 0);
        nm_v2_batch_destroy(read_batch);

        assert_eq!(
            nm_v2_resource_destroy(dev, uv_view.token_id, uv_view.token_generation, uv_view.token_kind, uv_view.token_flags),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(dev, y_view.token_id, y_view.token_generation, y_view.token_kind, y_view.token_flags),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(dev, ro_root.token_id, ro_root.token_generation, ro_root.token_kind, ro_root.token_flags),
            NM_V2_OK
        );

        let mut rw_root = NmV2ResourceInfo::default();
        let mut rw_mask = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                12288,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                64,
                48,
                256,
                nv12_base as u64,
                3,
                &mut rw_mask,
                &mut rw_root,
            ),
            NM_V2_OK
        );
        assert_eq!(rw_mask, 3);
        assert_eq!(
            rw_root.coherency_mode,
            CoherencyMode::HostImportExplicitMaint as u32
        );

        // 5. While `rw_root` is live, requesting an RO import of the SAME address auto-falls back
        //    to RW (`out_gpu_access_mask == 3`) instead of failing!
        let mut ro_fb = NmV2ResourceInfo::default();
        let mut fb_mask = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                12288,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                64,
                48,
                256,
                nv12_base as u64,
                1,
                &mut fb_mask,
                &mut ro_fb,
            ),
            NM_V2_OK
        );
        assert_eq!(fb_mask, 3);

        let _ = nm_v2_resource_destroy(dev, ro_fb.token_id, ro_fb.token_generation, ro_fb.token_kind, ro_fb.token_flags);
        let _ = nm_v2_resource_destroy(dev, rw_root.token_id, rw_root.token_generation, rw_root.token_kind, rw_root.token_flags);
        let _ = nm_v2_resource_destroy(dev, dst.token_id, dst.token_generation, dst.token_kind, dst.token_flags);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn phase5_arena_ffi_bindless_vbo_and_ro_compute_access() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut desc_arena = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::DescriptorPool as u16,
                1024 * 1024,
                4096,
                PixelFormat::None as u16,
                1024 * 1024,
                1,
                1024 * 1024,
                0,
                &mut desc_arena,
            ),
            NM_V2_OK
        );
        let mut data_arena = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                256 * 1024,
                4096,
                PixelFormat::None as u16,
                256 * 1024,
                1,
                256 * 1024,
                0,
                &mut data_arena,
            ),
            NM_V2_OK
        );
        let mut ssbo = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut ssbo,
            ),
            NM_V2_OK
        );
        let mut ind_buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut ind_buf,
            ),
            NM_V2_OK
        );
        let mut cs_shader = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut cs_shader,
            ),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_bind_compute_pipeline(
                batch,
                cs_shader.token_id,
                cs_shader.token_generation,
                cs_shader.token_kind,
                cs_shader.token_flags,
                0,
                4,
                4,
                0,
                0,
            ),
            NM_V2_OK
        );

        let ref_ids = [data_arena.token_id, ssbo.token_id];
        let ref_gens = [data_arena.token_generation, ssbo.token_generation];
        let ref_kinds = [data_arena.token_kind, ssbo.token_kind];
        let ref_flags = [data_arena.token_flags, ssbo.token_flags];
        let ref_writes = [0u8, 1u8];
        let bound_offs = [64u64, 0u64];
        let bound_slots = [0u32, 1u32];

        assert_eq!(
            nm_v2_batch_set_compute_bindless_at(
                batch,
                0,
                desc_arena.token_id,
                desc_arena.token_generation,
                desc_arena.token_kind,
                desc_arena.token_flags,
                16384,
                16384,
                ref_ids.as_ptr(),
                ref_gens.as_ptr(),
                ref_kinds.as_ptr(),
                ref_flags.as_ptr(),
                ref_writes.as_ptr(),
                2,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_dispatch_compute_ex(
                batch,
                1,
                1,
                1,
                64,
                1,
                1,
                ref_ids.as_ptr(),
                ref_gens.as_ptr(),
                ref_kinds.as_ptr(),
                bound_offs.as_ptr(),
                bound_slots.as_ptr(),
                ref_writes.as_ptr(),
                2,
                core::ptr::null(),
                0,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_dispatch_compute_indirect_ex2(
                batch,
                ind_buf.token_id,
                ind_buf.token_generation,
                ind_buf.token_kind,
                ind_buf.token_flags,
                0,
                64,
                1,
                1,
                0xFC,
                ref_ids.as_ptr(),
                ref_gens.as_ptr(),
                ref_kinds.as_ptr(),
                bound_offs.as_ptr(),
                bound_slots.as_ptr(),
                ref_writes.as_ptr(),
                2,
                core::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                0,
            ),
            NM_V2_OK
        );

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000_000), NM_V2_OK);

        // Verify `data_arena` (bound with is_write=0) stayed Clean (NOT GpuDirty), while `ssbo`
        // (is_write=1) became GpuDirty!
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let da_tok = token_from_raw(
                data_arena.token_id,
                data_arena.token_generation,
                data_arena.token_kind,
                data_arena.token_flags,
            );
            let ssbo_tok = token_from_raw(
                ssbo.token_id,
                ssbo.token_generation,
                ssbo.token_kind,
                ssbo.token_flags,
            );
            assert_eq!(g.cache.owner(da_tok), metal_plan::CacheOwner::Clean);
            assert_eq!(g.cache.owner(ssbo_tok), metal_plan::CacheOwner::GpuDirty);
        }

        // Verify tiny (<16 KiB) explicit bindless slice is rejected cleanly.
        assert_eq!(
            nm_v2_batch_set_compute_bindless_at(
                batch,
                0,
                desc_arena.token_id,
                desc_arena.token_generation,
                desc_arena.token_kind,
                desc_arena.token_flags,
                1024 * 1024 - 4096,
                1,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                0,
            ),
            NM_V2_ERR_PLAN
        );

        // Verify P0 pre-submit inflight validation: filling all 256 inflight slots rejects the
        // 257th commit BEFORE issuing any untracked kernel fence (out_fence stays 0!).
        let mut last_ok_fence = 0u64;
        for _ in 0..DESKTOP_MAX_INFLIGHT_BATCHES {
            let mut b: *mut NmV2CommandBatch = core::ptr::null_mut();
            assert_eq!(nm_v2_batch_create(dev, &mut b), NM_V2_OK);
            assert_eq!(nm_v2_batch_barrier(b, 1, 1), NM_V2_OK);
            let mut f = 0u64;
            assert_eq!(nm_v2_batch_commit(dev, b, &mut f), NM_V2_OK);
            assert!(f > last_ok_fence);
            last_ok_fence = f;
            nm_v2_batch_destroy(b);
        }
        {
            let mut overflow_b: *mut NmV2CommandBatch = core::ptr::null_mut();
            assert_eq!(nm_v2_batch_create(dev, &mut overflow_b), NM_V2_OK);
            assert_eq!(nm_v2_batch_barrier(overflow_b, 1, 1), NM_V2_OK);
            let mut overflow_f = 0u64;
            assert_eq!(nm_v2_batch_commit(dev, overflow_b, &mut overflow_f), NM_V2_ERR_PLAN);
            assert_eq!(overflow_f, 0, "must fail BEFORE kernel submit_ibs issues a live fence");
            nm_v2_batch_destroy(overflow_b);
        }
        assert_eq!(nm_v2_device_wait_idle(dev, 1_000_000_000), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(g.lifecycle.inflight_count(), 0);
            assert!(g.last_completed_fence >= last_ok_fence);
        }

        nm_v2_batch_destroy(batch);
        let _ = nm_v2_resource_destroy(dev, cs_shader.token_id, cs_shader.token_generation, cs_shader.token_kind, cs_shader.token_flags);
        let _ = nm_v2_resource_destroy(dev, ind_buf.token_id, ind_buf.token_generation, ind_buf.token_kind, ind_buf.token_flags);
        let _ = nm_v2_resource_destroy(dev, ssbo.token_id, ssbo.token_generation, ssbo.token_kind, ssbo.token_flags);
        let _ = nm_v2_resource_destroy(dev, data_arena.token_id, data_arena.token_generation, data_arena.token_kind, data_arena.token_flags);
        let _ = nm_v2_resource_destroy(dev, desc_arena.token_id, desc_arena.token_generation, desc_arena.token_kind, desc_arena.token_flags);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn phase5_resource_destroy_ex_tracks_freed_pending_and_retry() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(1, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        // 1. Unleased imported RO root -> immediate NM_V2_DESTROY_FREED.
        let mut host_page = vec![0u8; 4096 * 4];
        let host_addr = ((host_page.as_mut_ptr() as usize + 4095) & !4095) as u64;
        let mut ro_root = NmV2ResourceInfo::default();
        let mut eff_mask = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                4096,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                32,
                32,
                128,
                host_addr,
                1,
                &mut eff_mask,
                &mut ro_root,
            ),
            NM_V2_OK
        );
        assert_eq!(eff_mask, 1);
        let mut status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_root.token_id,
                ro_root.token_generation,
                ro_root.token_kind,
                ro_root.token_flags,
                &mut status,
            ),
            NM_V2_OK
        );
        assert_eq!(status, NM_V2_DESTROY_FREED);

        // 2. Leased imported RO root -> NM_V2_DESTROY_PENDING until wait_fence retires it,
        //    then polling nm_v2_resource_destroy_ex confirms NM_V2_DESTROY_FREED exactly once.
        let mut ro_leased = NmV2ResourceInfo::default();
        let mut eff2 = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                4096,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                32,
                32,
                128,
                host_addr,
                1,
                &mut eff2,
                &mut ro_leased,
            ),
            NM_V2_OK
        );
        let mut ro_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags,
                ResourceKind::ExternalIoSurface as u16,
                0,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                32,
                32,
                128,
                &mut ro_view,
            ),
            NM_V2_OK
        );
        let mut dst = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut dst,
            ),
            NM_V2_OK
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                batch,
                ro_view.token_id,
                ro_view.token_generation,
                ro_view.token_kind,
                ro_view.token_flags,
                0,
                dst.token_id,
                dst.token_generation,
                dst.token_kind,
                dst.token_flags,
                0,
                256,
            ),
            NM_V2_OK
        );
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        nm_v2_batch_destroy(batch);

        // Null out_status MUST be rejected!
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags,
                core::ptr::null_mut(),
            ),
            NM_V2_ERR_INVALID_ARG
        );
        // nm03 P0-3: View tokens also track deferred retirement via nm_v2_resource_destroy_ex
        // (returning PENDING while in-flight, FREED once retired, without freeing parent BO).
        let mut v_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_view.token_id,
                ro_view.token_generation,
                ro_view.token_kind,
                ro_view.token_flags,
                &mut v_status,
            ),
            NM_V2_OK
        );
        assert_eq!(v_status, NM_V2_DESTROY_PENDING);

        let mut r_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags,
                &mut r_status,
            ),
            NM_V2_OK
        );
        assert_eq!(r_status, NM_V2_DESTROY_PENDING);

        // Re-polling while fence still in flight continues to report PENDING.
        r_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags,
                &mut r_status,
            ),
            NM_V2_OK
        );
        assert_eq!(r_status, NM_V2_DESTROY_PENDING);

        // Retire fence -> backend frees BO!
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000_000), NM_V2_OK);

        // P2 #1: Wrong flags/kind MUST NOT steal the valid root token's one-shot receipt!
        let mut bad_status = 0u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags ^ 1,
                &mut bad_status,
            ),
            NM_V2_ERR_PLAN
        );
        assert_eq!(bad_status, NM_V2_DESTROY_FAILED);

        // Exact token still receives FREED receipt!
        r_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags,
                &mut r_status,
            ),
            NM_V2_OK
        );
        assert_eq!(r_status, NM_V2_DESTROY_FREED);
        v_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_view.token_id,
                ro_view.token_generation,
                ro_view.token_kind,
                ro_view.token_flags,
                &mut v_status,
            ),
            NM_V2_OK
        );
        assert_eq!(v_status, NM_V2_DESTROY_FREED);

        // Re-polling after already reaped returns NM_V2_ERR_PLAN + FAILED (unknown token).
        r_status = 0u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                ro_leased.token_id,
                ro_leased.token_generation,
                ro_leased.token_kind,
                ro_leased.token_flags,
                &mut r_status,
            ),
            NM_V2_ERR_PLAN
        );
        assert_eq!(r_status, NM_V2_DESTROY_FAILED);

        // 3. Simulate a queued failed BO_FREE retry -> legacy destroy retry preserves receipt for _ex!
        let mut retry_bo = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut retry_bo,
            ),
            NM_V2_OK
        );
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            let tok = token_from_raw(
                retry_bo.token_id,
                retry_bo.token_generation,
                retry_bo.token_kind,
                retry_bo.token_flags,
            );
            assert_eq!(g.registry.request_destroy(tok).unwrap(), true);
            g.queue_failed_bo_free(tok);
            g.pending_ex_roots.insert(ex_root_key(tok));
        }
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                retry_bo.token_id,
                retry_bo.token_generation,
                retry_bo.token_kind,
                retry_bo.token_flags,
            ),
            NM_V2_OK
        );
        let mut retry_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                retry_bo.token_id,
                retry_bo.token_generation,
                retry_bo.token_kind,
                retry_bo.token_flags,
                &mut retry_status,
            ),
            NM_V2_OK
        );
        assert_eq!(retry_status, NM_V2_DESTROY_FREED);

        // 4. P1 #4: Address-space generation bump between submit and wait MUST NOT strand
        //    older-generation leases or pending_ex_roots, and stale-generation view creation fails.
        let mut gen_root = NmV2ResourceInfo::default();
        let mut gen_mask = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                4096,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                32,
                32,
                128,
                host_addr,
                1,
                &mut gen_mask,
                &mut gen_root,
            ),
            NM_V2_OK
        );
        let mut b2: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b2), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                b2,
                gen_root.token_id,
                gen_root.token_generation,
                gen_root.token_kind,
                gen_root.token_flags,
                0,
                dst.token_id,
                dst.token_generation,
                dst.token_kind,
                dst.token_flags,
                0,
                128,
            ),
            NM_V2_OK
        );
        let mut fence2 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b2, &mut fence2), NM_V2_OK);
        nm_v2_batch_destroy(b2);
        // Simulate a GPU fault bumping address_space_generation before wait completes!
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            *g.backend.mock_controls().unwrap().faults += 1;
            assert!(g.backend.poll_status().is_err());
        }
        // Creating a view over a stale-generation parent MUST fail with NM_V2_ERR_FAULT!
        let mut stale_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                gen_root.token_id,
                gen_root.token_generation,
                gen_root.token_kind,
                gen_root.token_flags,
                ResourceKind::ExternalIoSurface as u16,
                0,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                32,
                32,
                128,
                &mut stale_view,
            ),
            NM_V2_ERR_FAULT
        );
        let mut g_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                gen_root.token_id,
                gen_root.token_generation,
                gen_root.token_kind,
                gen_root.token_flags,
                &mut g_status,
            ),
            NM_V2_OK
        );
        assert_eq!(g_status, NM_V2_DESTROY_PENDING);
        // Waiting for fence2 after generation bump still retires gen-1 lease & frees BO!
        assert_eq!(nm_v2_wait_fence(dev, fence2, 1_000_000_000), NM_V2_OK);
        g_status = 99u32;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                gen_root.token_id,
                gen_root.token_generation,
                gen_root.token_kind,
                gen_root.token_flags,
                &mut g_status,
            ),
            NM_V2_OK
        );
        assert_eq!(g_status, NM_V2_DESTROY_FREED);

        let _ = nm_v2_resource_destroy(dev, dst.token_id, dst.token_generation, dst.token_kind, dst.token_flags);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_draw_indexed_prim_restart_ex_payload_serialization() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                128 * 128 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                128,
                128,
                512,
                0,
                &mut rt,
            ),
            NM_V2_OK
        );
        let mut idx_buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut idx_buf,
            ),
            NM_V2_OK
        );
        let mut ind_buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut ind_buf,
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut vs,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut fs,
            ),
            NM_V2_OK
        );

        let record_draws = |batch: *mut NmV2CommandBatch| {
            let mut rp = NmV2RenderPassDesc::default();
            rp.color_count = 1;
            rp.render_width = 128;
            rp.render_height = 128;
            rp.sample_count = 1;
            rp.colors[0] = NmV2RenderAttachmentDesc {
                token_id: rt.token_id,
                token_generation: rt.token_generation,
                token_kind: rt.token_kind,
                token_flags: rt.token_flags,
                load_action: 1, // CLEAR
                store_action: 1, // STORE
                clear_value: [0, 0, 0, 0x3F80_0000],
            };
            assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);
            let pso = NmV2RenderPipelineDesc {
                vs_token_id: vs.token_id,
                vs_token_generation: vs.token_generation,
                vs_token_kind: vs.token_kind,
                vs_token_flags: vs.token_flags,
                vs_instrlen: 2,
                vs_full_regs: 2,
                fs_token_id: fs.token_id,
                fs_token_generation: fs.token_generation,
                fs_token_kind: fs.token_kind,
                fs_token_flags: fs.token_flags,
                fs_instrlen: 2,
                fs_full_regs: 2,
                vpc_stride: 4,
                pos_loc: 0,
                psize_loc: 255,
                vs_out_count: 1,
                vfd_vertex_regid: 0xFC,
                vfd_instance_regid: 0xFC,
                ps_ij_persp_pixel_regid: 0xFC,
                front_facing_cw: 1,
                sample_count: 1,
                color_write_mask: 0xF,
                mrt0_format: PixelFormat::Bgra8Unorm as u32,
                ..Default::default()
            };
            assert_eq!(
                nm_v2_batch_bind_render_pipeline_mrt(batch, &pso, core::ptr::null()),
                NM_V2_OK
            );

            // 1. Default direct indexed draw (flags=0 -> payload_bytes == 0).
            assert_eq!(
                nm_v2_batch_draw_indexed_primitives_ex(
                    batch,
                    4, // TRIANGLE_STRIP
                    idx_buf.token_id,
                    idx_buf.token_generation,
                    idx_buf.token_kind,
                    idx_buf.token_flags,
                    0,
                    0, // UINT16
                    16,
                    1,
                    0,
                    0,
                    0,
                    0,
                ),
                NM_V2_OK
            );
            // 2. Direct indexed draw with SPI disable (flags=1 -> 8-byte payload).
            assert_eq!(
                nm_v2_batch_draw_indexed_primitives_ex(
                    batch,
                    4,
                    idx_buf.token_id,
                    idx_buf.token_generation,
                    idx_buf.token_kind,
                    idx_buf.token_flags,
                    0,
                    0,
                    16,
                    1,
                    0,
                    0,
                    1, // DISABLE
                    0,
                ),
                NM_V2_OK
            );
            // 3. Indirect indexed draw with SPI custom restart index (flags=2, idx=0x4321 -> 8-byte payload).
            assert_eq!(
                nm_v2_batch_draw_indexed_primitives_indirect_ex(
                    batch,
                    4,
                    idx_buf.token_id,
                    idx_buf.token_generation,
                    idx_buf.token_kind,
                    idx_buf.token_flags,
                    0,
                    0,
                    ind_buf.token_id,
                    ind_buf.token_generation,
                    ind_buf.token_kind,
                    ind_buf.token_flags,
                    0,
                    1,
                    20,
                    2, // CUSTOM_INDEX
                    0x4321,
                ),
                NM_V2_OK
            );
            assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);
        };

        // Batch 1: freeze directly to verify exact CommandBatch wire encoding!
        let mut batch1: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch1), NM_V2_OK);
        record_draws(batch1);
        let frozen = {
            let d = unsafe { &*dev };
            let b = unsafe { &*batch1 };
            let mut g = d.inner.lock().unwrap();
            let mut p = b.plan.lock().unwrap();
            let as_gen = g.backend.address_space_generation();
            let taken = core::mem::replace(
                &mut *p,
                CommandPlan::new(999, BackendKind::XnuAdreno, 0, 0),
            );
            let DeviceInner { ref registry, ref mut cache, .. } = *g;
            taken.freeze_to_batch_inprocess(registry, cache, as_gen).unwrap()
        };
        nm_v2_batch_destroy(batch1);

        let hdr = unsafe {
            &*(frozen.batch_bytes.as_ptr() as *const native_metal_schema::NmCommandBatchHeader)
        };
        let cmds = unsafe {
            core::slice::from_raw_parts(
                frozen.batch_bytes.as_ptr().add(hdr.commands_offset as usize)
                    as *const native_metal_schema::NmCommandRecord,
                hdr.command_count as usize,
            )
        };
        let payload = &frozen.batch_bytes
            [hdr.payload_offset as usize..(hdr.payload_offset + hdr.payload_bytes) as usize];
        let idx_cmds: Vec<_> = cmds
            .iter()
            .filter(|c| {
                c.opcode == native_metal_schema::CommandOpcode::DrawIndexedPrimitives as u16
                    || c.opcode
                        == native_metal_schema::CommandOpcode::DrawIndexedPrimitivesIndirect as u16
            })
            .collect();
        assert_eq!(idx_cmds.len(), 3);
        assert_eq!(idx_cmds[0].payload_bytes, 0);
        assert_eq!(idx_cmds[1].payload_bytes, 8);
        let p1 = &payload
            [idx_cmds[1].payload_offset as usize..idx_cmds[1].payload_offset as usize + 8];
        assert_eq!(u32::from_le_bytes(p1[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(p1[4..8].try_into().unwrap()), 0);
        assert_eq!(idx_cmds[2].payload_bytes, 8);
        let p2 = &payload
            [idx_cmds[2].payload_offset as usize..idx_cmds[2].payload_offset as usize + 8];
        assert_eq!(u32::from_le_bytes(p2[0..4].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(p2[4..8].try_into().unwrap()), 0x4321);

        // Batch 2: verify full nm_v2_batch_commit + wait_fence roundtrip!
        let mut batch2: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch2), NM_V2_OK);
        record_draws(batch2);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch2, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch2);

        for r in [rt, idx_buf, ind_buf, vs, fs] {
            let _ = nm_v2_resource_destroy(
                dev,
                r.token_id,
                r.token_generation,
                r.token_kind,
                r.token_flags,
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_deferred_store_actions_and_padded_300x150_msaa_gmem_commit() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        // 300x150 4x MSAA BGRA8 linear texture with height padded to align_up(150, 4) = 152 rows:
        // pitch = 4864 B, alloc = 4864 * 152 = 739,328 B (satisfies A740 16x4 CCU_RESOLVE check).
        let msaa_pitch = nm_v2_required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 300, 4);
        assert_eq!(msaa_pitch, 4864);
        let msaa_alloc_bytes = u64::from(msaa_pitch) * 152;
        assert_eq!(msaa_alloc_bytes, 739_328);

        let res_pitch = nm_v2_required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 300, 1);
        assert!(res_pitch >= 304 * 4 && (res_pitch & 63) == 0);
        let res_alloc_bytes = u64::from(res_pitch) * 152;

        let mut msaa_c = NmV2ResourceInfo::default();
        let mut res_lin = NmV2ResourceInfo::default();
        let mut ds_tex = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                msaa_alloc_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                300,
                150,
                msaa_pitch,
                0,
                &mut msaa_c,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                res_alloc_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                300,
                150,
                res_pitch,
                0,
                &mut res_lin,
            ),
            NM_V2_OK
        );
        let ds_tiled = metal_plan::layout::compute_tiled63_layout(
            300,
            150,
            PixelFormat::Depth32FloatStencil8 as u16,
            4,
            1,
        )
        .expect("tiled63 layout");
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                ds_tiled.total_bo_bytes,
                4096,
                PixelFormat::Depth32FloatStencil8 as u16,
                ImageLayout::Tiled6_3 as u16,
                300,
                150,
                ds_tiled.pixel_pitch,
                0,
                &mut ds_tex,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_resource_set_sample_count(dev, ds_tex.token_id, 4), NM_V2_OK);
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                0,
                &mut vs,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                0,
                &mut fs,
            ),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        // Calling deferred store-action updates outside a render pass fails with NM_V2_ERR_PLAN.
        assert_eq!(
            nm_v2_batch_set_color_store_action(batch, 0, StoreAction::DontCare as u32, core::ptr::null()),
            NM_V2_ERR_PLAN
        );
        assert_eq!(
            nm_v2_batch_set_depth_store_action(batch, StoreAction::DontCare as u32),
            NM_V2_ERR_PLAN
        );
        assert_eq!(
            nm_v2_batch_set_stencil_store_action(batch, StoreAction::DontCare as u32),
            NM_V2_ERR_PLAN
        );

        // Open pass with initially DontCare (simulating MTLStoreActionUnknown on Memoryless MSAA).
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.has_depth_stencil = 1;
        rp.render_width = 300;
        rp.render_height = 150;
        rp.sample_count = 4;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0].token_id = msaa_c.token_id;
        rp.colors[0].token_generation = msaa_c.token_generation;
        rp.colors[0].token_kind = msaa_c.token_kind;
        rp.colors[0].token_flags = msaa_c.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::DontCare as u32;
        rp.depth_stencil.token_id = ds_tex.token_id;
        rp.depth_stencil.token_generation = ds_tex.token_generation;
        rp.depth_stencil.token_kind = ds_tex.token_kind;
        rp.depth_stencil.token_flags = ds_tex.token_flags;
        rp.depth_stencil.load_action = LoadAction::Clear as u32;
        rp.depth_stencil.store_action = StoreAction::Store as u32;
        rp.stencil_flags = native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS
            | ((LoadAction::Clear as u32) << native_metal_schema::attachment_flags::STENCIL_LOAD_SHIFT)
            | ((StoreAction::DontCare as u32) << native_metal_schema::attachment_flags::STENCIL_STORE_SHIFT);

        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_ex(batch, &rp, core::ptr::null(), 0, 0),
            NM_V2_OK
        );

        let resolve_att = NmV2RenderAttachmentDesc {
            token_id: res_lin.token_id,
            token_generation: res_lin.token_generation,
            token_kind: res_lin.token_kind,
            token_flags: res_lin.token_flags,
            load_action: LoadAction::DontCare as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        // Reject out-of-range color index & missing resolve target.
        assert_eq!(
            nm_v2_batch_set_color_store_action(batch, 8, StoreAction::Store as u32, core::ptr::null()),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_batch_set_color_store_action(
                batch,
                0,
                StoreAction::MultisampleResolve as u32,
                core::ptr::null()
            ),
            NM_V2_ERR_UNSUPPORTED
        );
        // Reject MultisampleResolve on depth/stencil.
        assert_eq!(
            nm_v2_batch_set_depth_store_action(batch, StoreAction::MultisampleResolve as u32),
            NM_V2_ERR_UNSUPPORTED
        );
        assert_eq!(
            nm_v2_batch_set_stencil_store_action(batch, StoreAction::MultisampleResolve as u32),
            NM_V2_ERR_UNSUPPORTED
        );

        // Apply deferred store actions before endEncoding:
        // - Color 0: DontCare -> StoreAndMultisampleResolve (exercises padded 300x150 4x MSAA store + resolve!)
        // - Depth: Store -> DontCare
        // - Stencil: DontCare -> Store
        assert_eq!(
            nm_v2_batch_set_color_store_action(
                batch,
                0,
                StoreAction::StoreAndMultisampleResolve as u32,
                &resolve_att,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_set_depth_store_action(batch, StoreAction::DontCare as u32),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_set_stencil_store_action(batch, StoreAction::Store as u32),
            NM_V2_OK
        );

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            sample_count: 4,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            color_write_mask: 0xF,
            psize_loc: 255,
            ..NmV2RenderPipelineDesc::default()
        };
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch);

        for r in [fs, vs, ds_tex, res_lin, msaa_c] {
            assert_eq!(
                nm_v2_resource_destroy(
                    dev,
                    r.token_id,
                    r.token_generation,
                    r.token_kind,
                    r.token_flags,
                ),
                NM_V2_OK
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_method19_import_seeds_and_r21_status_page_and_pressure_trim() {
        let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        mock.params_flags |= backend_xnu_adreno::abi::params_flags::SUBMIT_MANIFEST
            | backend_xnu_adreno::abi::params_flags::SUBMIT_MANIFEST_SEED
            | backend_xnu_adreno::abi::params_flags::STATUS_PAGE;
        mock.auto_retire_status_page = false;
        let backend = XnuAdrenoBackend::new(mock, 1).expect("connect mock backend");
        assert!(backend.manifest_submit_active());
        assert!(backend.status_page_active());
        let dev = device_create_with_backend(backend);
        assert!(!dev.is_null());

        // Create two 4 KiB-aligned host backing buffers: one simulated IOSurface (seeded) and
        // one non-IOSurface bytesNoCopy buffer (unseeded -> cpu_tag must stay 0).
        let mut backing_a = vec![0u8; 8192];
        let mut backing_b = vec![0u8; 8192];
        let addr_a = ((backing_a.as_mut_ptr() as usize + 4095) & !4095) as u64;
        let addr_b = ((backing_b.as_mut_ptr() as usize + 4095) & !4095) as u64;

        let mut imp_a = NmV2ResourceInfo::default();
        let mut imp_b = NmV2ResourceInfo::default();
        let mut eff_a = 0u32;
        let mut eff_b = 0u32;
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                ImageLayout::Linear as u16,
                0,
                0,
                0,
                addr_a,
                ACCESS_READ | ACCESS_WRITE,
                &mut eff_a,
                &mut imp_a,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_ex(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                ImageLayout::Linear as u16,
                0,
                0,
                0,
                addr_b,
                ACCESS_READ | ACCESS_WRITE,
                &mut eff_b,
                &mut imp_b,
            ),
            NM_V2_OK
        );

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert!(!batch.is_null());

        // Null pointer with non-zero count must be rejected cleanly.
        let mut fence0 = 0u64;
        assert_eq!(
            nm_v2_batch_commit_with_seeds(dev, batch, core::ptr::null(), 1, &mut fence0),
            NM_V2_ERR_INVALID_ARG
        );

        // Disable auto-retire on status page to verify 0-trap non-blocking timeout + fast complete.
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            *g.backend.mock_controls().unwrap().auto_retire_status_page = false;
        }

        // Batch 1: copy imp_a -> imp_b; only imp_a carries an IOSurface seed (seed = 42).
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                batch,
                imp_a.token_id,
                imp_a.token_generation,
                imp_a.token_kind,
                imp_a.token_flags,
                0,
                imp_b.token_id,
                imp_b.token_generation,
                imp_b.token_kind,
                imp_b.token_flags,
                0,
                256,
            ),
            NM_V2_OK
        );
        let seeds1 = [NmV2ImportSeed {
            token_id: imp_a.token_id,
            seed: 42,
            reserved: 0,
        }];
        let mut fence1 = 0u64;
        assert_eq!(
            nm_v2_batch_commit_with_seeds(dev, batch, seeds1.as_ptr(), 1, &mut fence1),
            NM_V2_OK
        );
        assert_eq!(fence1, 1);

        // Inspect Method 19 manifest accesses & verify 0-trap non-blocking WAIT_FENCE timeout!
        let expected_tag_1 = (1u64 << 63) | 42u64;
        let wait_calls_before;
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let t = g.backend.transport();
            assert_eq!(t.manifest_submit_calls, 1);
            assert_ne!(
                t.last_manifest_flags & backend_xnu_adreno::abi::manifest_flags::HAS_CPU_TAGS,
                0
            );
            assert_eq!(t.last_manifest_accesses.len(), 2);
            let mut tags: Vec<u64> = t.last_manifest_accesses.iter().map(|a| a.3).collect();
            tags.sort_unstable();
            assert_eq!(tags, vec![0, expected_tag_1]);
            wait_calls_before = t.wait_fence_calls;
        }

        // Fence 1 is not retired yet -> non-blocking wait must return NM_V2_ERR_TIMEOUT in 0 traps!
        assert_eq!(nm_v2_wait_fence(dev, fence1, 0), NM_V2_ERR_TIMEOUT);
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            assert_eq!(g.backend.transport().wait_fence_calls, wait_calls_before);
            // Publish global_retired = 1 on shared status page -> 0-trap fast wait succeeds!
            g.backend.publish_mock_status_page(
                backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE,
                1,
                1,
                [1, 0],
                0,
                0,
            );
        }
        assert_eq!(nm_v2_wait_fence(dev, fence1, 0), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(g.backend.transport().wait_fence_calls, wait_calls_before);
            assert!(g.backend.pm4_ring_active() || g.backend.pooled_ib_count() >= 1);
        }

        // In-process CPU write on imp_a must bump root_cpu_write_gen so cpu_tag changes even if
        // IOSurfaceGetSeed() stays 42!
        assert_eq!(
            nm_v2_resource_mark_cpu_written(
                dev,
                imp_a.token_id,
                imp_a.token_generation,
                imp_a.token_kind,
                imp_a.token_flags,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                batch,
                imp_a.token_id,
                imp_a.token_generation,
                imp_a.token_kind,
                imp_a.token_flags,
                0,
                imp_b.token_id,
                imp_b.token_generation,
                imp_b.token_kind,
                imp_b.token_flags,
                0,
                256,
            ),
            NM_V2_OK
        );
        let mut fence2 = 0u64;
        assert_eq!(
            nm_v2_batch_commit_with_seeds(dev, batch, seeds1.as_ptr(), 1, &mut fence2),
            NM_V2_OK
        );
        assert_eq!(fence2, 2);
        let expected_tag_2 = (1u64 << 63) | (1u64 << 32) | 42u64;
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            let mut tags: Vec<u64> = g
                .backend
                .transport()
                .last_manifest_accesses
                .iter()
                .map(|a| a.3)
                .collect();
            tags.sort_unstable();
            assert_eq!(tags, vec![0, expected_tag_2]);
            g.backend.publish_mock_status_page(
                backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE,
                2,
                2,
                [2, 0],
                0,
                0,
            );
        }
        assert_eq!(nm_v2_wait_fence(dev, fence2, 0), NM_V2_OK);

        // Verify memory-pressure trim purges pooled IB BOs when MEMORY_PRESSURE flag is set.
        let mut under_pressure = 99u32;
        assert_eq!(
            nm_v2_device_trim_on_pressure(dev, &mut under_pressure),
            NM_V2_OK
        );
        assert_eq!(under_pressure, 0);
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            assert!(g.backend.pm4_ring_active() || g.backend.pooled_ib_count() >= 1);
            *g.backend.mock_controls().unwrap().params_flags |=
                backend_xnu_adreno::abi::params_flags::MEMORY_PRESSURE;
        }
        assert_eq!(
            nm_v2_device_trim_on_pressure(dev, &mut under_pressure),
            NM_V2_OK
        );
        assert_eq!(under_pressure, 1);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(!g.backend.pm4_ring_active());
            assert_eq!(g.backend.pooled_ib_count(), 0);
        }
        assert_eq!(nm_v2_device_purge_pools(dev), NM_V2_OK);

        nm_v2_batch_destroy(batch);
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                imp_a.token_id,
                imp_a.token_generation,
                imp_a.token_kind,
                imp_a.token_flags,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                imp_b.token_id,
                imp_b.token_generation,
                imp_b.token_kind,
                imp_b.token_flags,
            ),
            NM_V2_OK
        );
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn nm02_validate_and_slice_segments_with_ib2_routes_and_rejects_bad_patches() {
        let all_words = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let segs = [
            NmIbSegmentDesc {
                ib_index: 0, word_offset: 0, word_count: 4,
                bo_ref_start: 0, bo_ref_count: 0, reloc_start: 0, reloc_count: 0, flags: 0,
            },
            NmIbSegmentDesc {
                ib_index: 1, word_offset: 4, word_count: 0,
                bo_ref_start: 0, bo_ref_count: 0, reloc_start: 0, reloc_count: 0, flags: 0,
            },
            NmIbSegmentDesc {
                ib_index: 2, word_offset: 4, word_count: 6,
                bo_ref_start: 0, bo_ref_count: 0, reloc_start: 0, reloc_count: 0, flags: 0,
            },
        ];
        let ib2_words = [0x11u32; 20];
        let patches = [
            NmPm4Ib2Patch { segment_index: 0, ib1_word_offset: 1, ib2_word_offset: 0, ib2_word_count: 10 },
            NmPm4Ib2Patch { segment_index: 2, ib1_word_offset: 2, ib2_word_offset: 10, ib2_word_count: 10 },
        ];
        let (slices, grouped) =
            validate_and_slice_segments_with_ib2(&all_words, &segs, &ib2_words, &patches).unwrap();
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0], &[1, 2, 3, 4]);
        assert_eq!(slices[1], &[5, 6, 7, 8, 9, 10]);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].len(), 1);
        assert_eq!(grouped[0][0].ib2_word_offset, 0);
        assert_eq!(grouped[1].len(), 1);
        assert_eq!(grouped[1][0].ib2_word_offset, 10);

        // Orphan patch targeting empty segment_index=1 or out-of-range segment_index=9 fails closed!
        let bad_seg = [NmPm4Ib2Patch { segment_index: 1, ib1_word_offset: 1, ib2_word_offset: 0, ib2_word_count: 10 }];
        assert_eq!(
            validate_and_slice_segments_with_ib2(&all_words, &segs, &ib2_words, &bad_seg),
            Err(NM_V2_ERR_EMIT)
        );
        // Out-of-bounds ib2_words fails closed!
        let bad_oob = [NmPm4Ib2Patch { segment_index: 2, ib1_word_offset: 1, ib2_word_offset: 12, ib2_word_count: 10 }];
        assert_eq!(
            validate_and_slice_segments_with_ib2(&all_words, &segs, &ib2_words, &bad_oob),
            Err(NM_V2_ERR_EMIT)
        );
    }

    #[test]
    fn nm03_opt_nm1_gmem_fb_fetch_and_status_page_view_retire() {
        let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        mock.params_flags |= backend_xnu_adreno::abi::params_flags::SUBMIT_MANIFEST
            | backend_xnu_adreno::abi::params_flags::SUBMIT_MANIFEST_SEED
            | backend_xnu_adreno::abi::params_flags::STATUS_PAGE;
        mock.auto_retire_status_page = false;
        let backend = XnuAdrenoBackend::new(mock, 1).expect("connect mock backend");
        let dev = device_create_with_backend(backend);
        assert!(!dev.is_null());

        // 1. Verify 0-trap status-page retirement for deferred view tokens (P0-3 small-buffer slab).
        let mut slab = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                256 * 1024,
                4096,
                PixelFormat::None as u16,
                256 * 1024,
                1,
                256 * 1024,
                0,
                &mut slab,
            ),
            NM_V2_OK
        );
        let mut view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                slab.token_id,
                slab.token_generation,
                slab.token_kind,
                slab.token_flags,
                ResourceKind::Buffer as u16,
                256,
                512,
                PixelFormat::None as u16,
                512,
                1,
                512,
                &mut view,
            ),
            NM_V2_OK
        );
        let mut dst = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                PixelFormat::None as u16,
                4096,
                1,
                4096,
                0,
                &mut dst,
            ),
            NM_V2_OK
        );

        let mut b0: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b0), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                b0,
                view.token_id,
                view.token_generation,
                view.token_kind,
                view.token_flags,
                0,
                dst.token_id,
                dst.token_generation,
                dst.token_kind,
                dst.token_flags,
                0,
                256,
            ),
            NM_V2_OK
        );
        let mut fence0: u64 = 0;
        assert_eq!(nm_v2_batch_commit(dev, b0, &mut fence0), NM_V2_OK);
        assert!(fence0 > 0);
        // Mock transport status page starts at global_retired = 0 -> view destroy is PENDING.
        let mut dstat: u32 = 99;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                view.token_id,
                view.token_generation,
                view.token_kind,
                view.token_flags,
                &mut dstat,
            ),
            NM_V2_OK
        );
        assert_eq!(dstat, NM_V2_DESTROY_PENDING);
        // Advance status page global_retired WITHOUT calling nm_v2_wait_fence!
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.backend.publish_mock_status_page(
                backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE,
                fence0 as u32,
                fence0 as u32,
                [fence0 as u32, 0],
                0,
                0,
            );
        }
        // Retry nm_v2_resource_destroy_ex -> 0-trap status-page poll immediately frees the view!
        dstat = 99;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev,
                view.token_id,
                view.token_generation,
                view.token_kind,
                view.token_flags,
                &mut dstat,
            ),
            NM_V2_OK
        );
        assert_eq!(dstat, NM_V2_DESTROY_FREED);
        nm_v2_batch_destroy(b0);

        // 2. Verify OPT-NM1: 1x color pass with fs_flags fb_fetch_mask + fb_fetch_only barrier
        // stays in GMEM, whereas 2-pass FB-fetch does NOT fuse and 4x MSAA FB-fetch demotes to SYSMEM!
        let mut color1x = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                256,
                256,
                256 * 4,
                0,
                &mut color1x,
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                0,
                &mut vs,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ShaderBinary as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                0,
                &mut fs,
            ),
            NM_V2_OK
        );
        // Sub-allocate a 256B-aligned shader view from `fs` (tests P0-3 shader slab path in Rust).
        let mut fs_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                fs.token_id,
                fs.token_generation,
                fs.token_kind,
                fs.token_flags,
                ResourceKind::ShaderBinary as u16,
                256,
                256,
                0,
                256,
                1,
                256,
                &mut fs_view,
            ),
            NM_V2_OK
        );
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0].token_id = color1x.token_id;
        rp.colors[0].token_generation = color1x.token_generation;
        rp.colors[0].token_kind = color1x.token_kind;
        rp.colors[0].token_flags = color1x.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::Store as u32;

        let mut pso = NmV2RenderPipelineDesc::default();
        pso.vs_token_id = vs.token_id;
        pso.vs_token_generation = vs.token_generation;
        pso.vs_token_kind = vs.token_kind;
        pso.vs_token_flags = vs.token_flags;
        pso.vs_instrlen = 1;
        pso.fs_token_id = fs_view.token_id;
        pso.fs_token_generation = fs_view.token_generation;
        pso.fs_token_kind = fs_view.token_kind;
        pso.fs_token_flags = fs_view.token_flags;
        pso.fs_instrlen = 1;
        pso.fs_flags = 1u32 << 8; // fb_fetch_mask = color[0]
        pso.sample_count = 1;
        pso.color_write_mask = 0xF;
        pso.mrt0_format = PixelFormat::Bgra8Unorm as u32;

        nm_v2_device_reset_telemetry(dev);
        let mut b1: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b1), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(b1, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_bind_render_pipeline_mrt(b1, &pso, core::ptr::null()), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(b1, 0, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_barrier(b1, 2, 1), NM_V2_OK); // fb_fetch_only=true
        assert_eq!(nm_v2_batch_draw_primitives(b1, 0, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(b1), NM_V2_OK);
        // Second consecutive FB-fetch pass on same target MUST NOT fuse (keeps CCU/TPL1 sync clean).
        rp.colors[0].load_action = LoadAction::Load as u32;
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(b1, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_bind_render_pipeline_mrt(b1, &pso, core::ptr::null()), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(b1, 0, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(b1), NM_V2_OK);
        let mut fence1: u64 = 0;
        assert_eq!(nm_v2_batch_commit(dev, b1, &mut fence1), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.backend.publish_mock_status_page(
                backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE,
                fence1 as u32,
                fence1 as u32,
                [fence1 as u32, 0],
                0,
                0,
            );
        }
        assert_eq!(nm_v2_wait_fence(dev, fence1, 1_000_000_000), NM_V2_OK);
        let mut snap = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.gmem_pass_count, 2, "OPT-NM1 1x color FB-fetch passes MUST stay in GMEM");
        assert_eq!(snap.sysmem_pass_count, 0);
        assert_eq!(snap.gmem_fused_pass_count, 0, "FB-fetch passes must not fuse without sync");
        nm_v2_batch_destroy(b1);

        // Cleanup
        assert_eq!(nm_v2_resource_destroy(dev, fs_view.token_id, fs_view.token_generation, fs_view.token_kind, fs_view.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_resource_destroy(dev, fs.token_id, fs.token_generation, fs.token_kind, fs.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_resource_destroy(dev, vs.token_id, vs.token_generation, vs.token_kind, vs.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_resource_destroy(dev, color1x.token_id, color1x.token_generation, color1x.token_kind, color1x.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_resource_destroy(dev, dst.token_id, dst.token_generation, dst.token_kind, dst.token_flags), NM_V2_OK);
        assert_eq!(nm_v2_resource_destroy(dev, slab.token_id, slab.token_generation, slab.token_kind, slab.token_flags), NM_V2_OK);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn nm04a_draw_bundle_byte_identical_to_unbundled_and_sds_and_reuse_retire() {
        let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        mock.params_flags |= backend_xnu_adreno::abi::params_flags::SUBMIT_MANIFEST
            | backend_xnu_adreno::abi::params_flags::STATUS_PAGE;
        mock.auto_retire_status_page = false;
        let backend = XnuAdrenoBackend::new(mock, 1).expect("connect mock backend");
        let dev = device_create_with_backend(backend);
        assert!(!dev.is_null());

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4 + 16384,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                256,
                256,
                256 * 4,
                0,
                &mut rt,
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        let mut sds_bo = NmV2ResourceInfo::default();
        let mut pool_bo = NmV2ResourceInfo::default();
        let mut vb_bo = NmV2ResourceInfo::default();
        let mut ubo_bo = NmV2ResourceInfo::default();
        let mut idx_bo = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 65536, 4096, 0, 65536, 1, 65536, 0, &mut sds_bo), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::DescriptorPool as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut pool_bo), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vb_bo), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut ubo_bo), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut idx_bo), NM_V2_OK);

        // 1. Pre-compile PSO SDS draw state via FFI.
        let mut pso = NmV2RenderPipelineDesc::default();
        pso.vs_token_id = vs.token_id;
        pso.vs_token_generation = vs.token_generation;
        pso.vs_token_kind = vs.token_kind;
        pso.vs_token_flags = vs.token_flags;
        pso.vs_instrlen = 1;
        pso.fs_token_id = fs.token_id;
        pso.fs_token_generation = fs.token_generation;
        pso.fs_token_kind = fs.token_kind;
        pso.fs_token_flags = fs.token_flags;
        pso.fs_instrlen = 1;
        pso.sample_count = 1;
        pso.color_write_mask = 0xF;
        pso.mrt0_format = PixelFormat::Bgra8Unorm as u32;

        let mut sds_words = [0u32; 512];
        let mut sds_written = 0u32;
        assert_eq!(
            nm_v2_compile_pso_draw_state(
                dev,
                &pso,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                sds_words.as_mut_ptr(),
                sds_words.len() as u32,
                &mut sds_written,
            ),
            NM_V2_OK
        );
        assert!(sds_written > 0);
        let sds_va = sds_bo.gpu_va + 64;

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0].token_id = rt.token_id;
        rp.colors[0].token_generation = rt.token_generation;
        rp.colors[0].token_kind = rt.token_kind;
        rp.colors[0].token_flags = rt.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::Store as u32;

        let vp = NmV2ViewportScissorEntry {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 256.0,
            height: 256.0,
            znear: 0.0,
            zfar: 1.0,
            scissor_x: 0,
            scissor_y: 0,
            scissor_w: 256,
            scissor_h: 256,
            viewport_index: 0,
            flags: 0,
        };
        let vs_consts = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let fs_consts = [16u8, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
        let vb_desc = NmV2VertexBindingDesc {
            token_id: vb_bo.token_id,
            token_generation: vb_bo.token_generation,
            token_kind: vb_bo.token_kind,
            token_flags: vb_bo.token_flags,
            offset: 0,
            stride: 16,
            per_instance: 0,
        };
        let vb_sizes = [4096u64];
        let vattr = NmV2VertexAttrDesc {
            buffer_index: 0,
            vertex_format: VertexFormat::Float4 as u32,
            offset: 0,
            dst_regid: 0,
        };
        let bl_ref_ids = [ubo_bo.token_id];
        let bl_ref_gens = [ubo_bo.token_generation];
        let bl_ref_kinds = [ubo_bo.token_kind];
        let bl_ref_flags = [ubo_bo.token_flags];
        let bl_ref_w = [0u8];

        // 2. Build batch A via individual unbundled FFI calls.
        let mut b_unbundled: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_unbundled), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(b_unbundled, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_bind_render_pipeline_full_ext2_sds(
                b_unbundled, &pso, core::ptr::null(), core::ptr::null(), core::ptr::null(),
                0, 0, 0, 0, 0, 0, 0, 0, 0,
                sds_va, sds_written, sds_bo.token_id, sds_bo.token_generation, sds_bo.token_kind, sds_bo.token_flags,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_set_viewport_scissor(b_unbundled, 0.0, 0.0, 256.0, 256.0, 0.0, 1.0, 0, 0, 256, 256, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_blend_color(b_unbundled, 0.25, 0.5, 0.75, 1.0), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_depth_bias(b_unbundled, 1.0, 2.0, 0.5, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_depth_stencil_ex(b_unbundled, 1, 1, 1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_set_graphics_bindless_at(
                b_unbundled, 0, pool_bo.token_id, pool_bo.token_generation, pool_bo.token_kind, pool_bo.token_flags,
                0, 4096, bl_ref_ids.as_ptr(), bl_ref_gens.as_ptr(), bl_ref_kinds.as_ptr(), bl_ref_flags.as_ptr(), bl_ref_w.as_ptr(), 1,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_set_shader_ubo(b_unbundled, 0, 0, ubo_bo.token_id, ubo_bo.token_generation, ubo_bo.token_kind, ubo_bo.token_flags, 0, 256), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_shader_ubo(b_unbundled, 4, 1, ubo_bo.token_id, ubo_bo.token_generation, ubo_bo.token_kind, ubo_bo.token_flags, 256, 256), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_graphics_constants(b_unbundled, 0, 0, vs_consts.as_ptr(), vs_consts.len() as u32), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_graphics_constants(b_unbundled, 4, 2, fs_consts.as_ptr(), fs_consts.len() as u32), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_vertex_buffers_ex(b_unbundled, &vb_desc, vb_sizes.as_ptr(), 1, &vattr, 1), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_draw_indexed_primitives_ex(
                b_unbundled, 0, idx_bo.token_id, idx_bo.token_generation, idx_bo.token_kind, idx_bo.token_flags,
                0, 0, 6, 1, 0, 0, 0, 0,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(b_unbundled), NM_V2_OK);

        // 3. Build batch B via single `nm_v2_batch_commit_draw_bundle` FFI call!
        let mut b_bundled: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_bundled), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(b_bundled, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        let bundle = NmV2DrawBundle {
            cached_pso: core::ptr::null(),
            cached_cull_mode: 0,
            cached_front_facing_cw: 0,
            extra_ubos: core::ptr::null(),
            extra_ubo_count: 0,
            _pad_extra_ubos: 0,
            flags: NM_V2_DRAW_BUNDLE_BIND_PIPELINE
                | NM_V2_DRAW_BUNDLE_VIEWPORTS
                | NM_V2_DRAW_BUNDLE_BLEND_COLOR
                | NM_V2_DRAW_BUNDLE_DEPTH_BIAS
                | NM_V2_DRAW_BUNDLE_DEPTH_STENCIL
                | NM_V2_DRAW_BUNDLE_BINDLESS_0
                | NM_V2_DRAW_BUNDLE_VS_UBO
                | NM_V2_DRAW_BUNDLE_FS_UBO
                | NM_V2_DRAW_BUNDLE_VS_CONSTS
                | NM_V2_DRAW_BUNDLE_FS_CONSTS
                | NM_V2_DRAW_BUNDLE_VERTEX_BUFFERS
                | NM_V2_DRAW_BUNDLE_DRAW_INDEXED,
            fill_mode: 0,
            pipe_desc: &pso,
            mrt_ext: core::ptr::null(),
            linkage_ext: core::ptr::null(),
            ext2: core::ptr::null(),
            vs_pvt_id: 0, vs_pvt_gen: 0, vs_pvt_kind: 0, vs_pvt_flags: 0,
            fs_pvt_id: 0, fs_pvt_gen: 0, fs_pvt_kind: 0, fs_pvt_flags: 0,
            sds_va,
            sds_dwords: sds_written,
            bin_sds_dwords: 0,
            sds_bo_id: sds_bo.token_id,
            sds_bo_gen: sds_bo.token_generation,
            sds_bo_kind: sds_bo.token_kind,
            sds_bo_flags: sds_bo.token_flags,
            fs_prefetch: core::ptr::null(),
            viewports: &vp,
            viewport_count: 1,
            depth_clip_clamp: 1,
            depth_bias: 1.0,
            depth_slope_scale: 2.0,
            depth_bias_clamp: 0.5,
            depth_bias_flags: 0,
            blend_color: [0.25, 0.5, 0.75, 1.0],
            depth_test_enable: 1,
            depth_write_enable: 1,
            depth_compare_func: 1,
            stencil_enable: 0,
            stencil_front_word: 0,
            stencil_back_word: 0,
            stencil_front_read_mask: 0xFF,
            stencil_back_read_mask: 0xFF,
            stencil_front_write_mask: 0xFF,
            stencil_back_write_mask: 0xFF,
            stencil_front_ref: 0,
            stencil_back_ref: 0,
            _pad_ds: [0, 0],
            bindless: [
                NmV2BindlessBundleSlot {
                    slot: 0,
                    ref_count: 1,
                    pool_id: pool_bo.token_id,
                    pool_gen: pool_bo.token_generation,
                    pool_kind: pool_bo.token_kind,
                    pool_flags: pool_bo.token_flags,
                    pool_offset: 0,
                    pool_slice_bytes: 4096,
                    ref_ids: bl_ref_ids.as_ptr(),
                    ref_gens: bl_ref_gens.as_ptr(),
                    ref_kinds: bl_ref_kinds.as_ptr(),
                    ref_flags: bl_ref_flags.as_ptr(),
                    ref_is_write: bl_ref_w.as_ptr(),
                },
                NmV2BindlessBundleSlot {
                    slot: 0, ref_count: 0, pool_id: 0, pool_gen: 0, pool_kind: 0, pool_flags: 0,
                    pool_offset: 0, pool_slice_bytes: 0,
                    ref_ids: core::ptr::null(), ref_gens: core::ptr::null(),
                    ref_kinds: core::ptr::null(), ref_flags: core::ptr::null(), ref_is_write: core::ptr::null(),
                },
            ],
            vs_ubo_idx: 0,
            fs_ubo_idx: 1,
            vs_ubo_id: ubo_bo.token_id, vs_ubo_gen: ubo_bo.token_generation, vs_ubo_kind: ubo_bo.token_kind, vs_ubo_flags: ubo_bo.token_flags,
            vs_ubo_offset: 0, vs_ubo_size: 256,
            fs_ubo_id: ubo_bo.token_id, fs_ubo_gen: ubo_bo.token_generation, fs_ubo_kind: ubo_bo.token_kind, fs_ubo_flags: ubo_bo.token_flags,
            fs_ubo_offset: 256, fs_ubo_size: 256,
            vs_consts_dst_off_vec4s: 0,
            vs_consts_byte_len: vs_consts.len() as u32,
            vs_consts_data: vs_consts.as_ptr(),
            fs_consts_dst_off_vec4s: 2,
            fs_consts_byte_len: fs_consts.len() as u32,
            fs_consts_data: fs_consts.as_ptr(),
            vertex_bindings: &vb_desc,
            vertex_binding_sizes: vb_sizes.as_ptr(),
            vertex_attrs: &vattr,
            vertex_binding_count: 1,
            vertex_attr_count: 1,
            draw_prim_type: 0,
            draw_vertex_start: 0,
            draw_count: 6,
            draw_instance_count: 1,
            draw_base_instance: 0,
            draw_vertex_offset: 0,
            draw_index_type: 0,
            draw_idx_id: idx_bo.token_id, draw_idx_gen: idx_bo.token_generation, draw_idx_kind: idx_bo.token_kind, draw_idx_flags: idx_bo.token_flags,
            draw_idx_offset: 0,
            draw_prim_restart_flags: 0,
            draw_prim_restart_index: 0,
            vs_consts_bo_id: 0, vs_consts_bo_gen: 0, vs_consts_bo_kind: 0, vs_consts_bo_flags: 0,
            vs_consts_bo_offset: 0, vs_consts_num_vec4s: 0, _pad_vs_consts_ind: 0,
            fs_consts_bo_id: 0, fs_consts_bo_gen: 0, fs_consts_bo_kind: 0, fs_consts_bo_flags: 0,
            fs_consts_bo_offset: 0, fs_consts_num_vec4s: 0, _pad_fs_consts_ind: 0,
            binning_sds_va: 0, binning_sds_dwords: 0, binning_vs_dp_offset: 0, binning_vs_dp_dwords: 0,
            binning_vfd_attr_count: 0, binning_vfd_dst_regid: core::ptr::null(),
            binning_vs_id: 0, binning_vs_gen: 0, binning_vs_kind: 0, binning_vs_flags: 0,
            binning_sds_bo_id: 0, binning_sds_bo_gen: 0, binning_sds_bo_kind: 0, binning_sds_bo_flags: 0,
        };
        assert_eq!(nm_v2_batch_commit_draw_bundle(b_bundled, &bundle), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(b_bundled), NM_V2_OK);

        // 4. Freeze both plans & verify EXACT byte-identical CommandBatch (ignoring batch_id)!
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let as_gen = g.backend.address_space_generation();
            let mut p_a = unsafe { &*b_unbundled }.plan.lock().unwrap();
            let mut p_b = unsafe { &*b_bundled }.plan.lock().unwrap();
            let plan_a = core::mem::replace(&mut *p_a, CommandPlan::new(1, BackendKind::XnuAdreno, 0, 0));
            let plan_b = core::mem::replace(&mut *p_b, CommandPlan::new(2, BackendKind::XnuAdreno, 0, 0));
            let mut cache_a = CacheOwnershipTracker::default();
            let mut cache_b = CacheOwnershipTracker::default();
            let frozen_a = plan_a.freeze_to_batch_inprocess(&g.registry, &mut cache_a, as_gen).unwrap();
            let frozen_b = plan_b.freeze_to_batch_inprocess(&g.registry, &mut cache_b, as_gen).unwrap();
            assert_eq!(frozen_a.batch_bytes.len(), frozen_b.batch_bytes.len());
            assert_eq!(&frozen_a.batch_bytes[..40], &frozen_b.batch_bytes[..40]);
            assert_eq!(
                &frozen_a.batch_bytes[48..],
                &frozen_b.batch_bytes[48..],
                "nm_v2_batch_commit_draw_bundle MUST produce byte-identical CommandBatch!"
            );
        }

        // 5b. #912 P1-5: Verify transactional rollback on mid-bundle error leaves ops & leases untouched!
        let mut b_tx: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_tx), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(b_tx, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        let mut bad_bundle = bundle;
        // Valid pipeline + bindless + UBOs, followed by invalid misaligned bindless slot in `bindless[1]`!
        bad_bundle.flags |= NM_V2_DRAW_BUNDLE_BINDLESS_1;
        bad_bundle.bindless[1] = NmV2BindlessBundleSlot {
            slot: 1,
            ref_count: 0,
            pool_id: pool_bo.token_id,
            pool_gen: pool_bo.token_generation,
            pool_kind: pool_bo.token_kind,
            pool_flags: pool_bo.token_flags,
            pool_offset: 32, // misaligned (< 64B aligned) -> fails mid-bundle!
            pool_slice_bytes: 4096,
            ref_ids: core::ptr::null(),
            ref_gens: core::ptr::null(),
            ref_kinds: core::ptr::null(),
            ref_flags: core::ptr::null(),
            ref_is_write: core::ptr::null(),
        };
        assert_eq!(nm_v2_batch_commit_draw_bundle(b_tx, &bad_bundle), NM_V2_ERR_PLAN);
        // Batch MUST only contain BeginPass (zero partial BindPipeline/Viewport/Bindless0 ops or leases)!
        assert_eq!(nm_v2_batch_end_render_pass(b_tx), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let mut p_tx = unsafe { &*b_tx }.plan.lock().unwrap();
            let plan_tx = core::mem::replace(&mut *p_tx, CommandPlan::new(99, BackendKind::XnuAdreno, 0, 0));
            let mut c_tx = CacheOwnershipTracker::default();
            let f_tx = plan_tx.freeze_to_batch_inprocess(&g.registry, &mut c_tx, g.backend.address_space_generation()).unwrap();
            assert_eq!(f_tx.leases.len(), 1, "rollback MUST drop vs/fs/sds/pool/ubo leases added before mid-bundle error");
        }
        nm_v2_batch_destroy(b_tx);

        // 5. Commit a bundled batch and verify 0-trap `nm_v2_resource_try_retire_for_reuse` + `reset_ubwc_flags`!
        let mut b_commit: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_commit), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(b_commit, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_commit_draw_bundle(b_commit, &bundle), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(b_commit), NM_V2_OK);
        let mut fence = 0u64;
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            *g.backend.mock_controls().unwrap().auto_retire_status_page = false;
        }
        assert_eq!(nm_v2_batch_commit(dev, b_commit, &mut fence), NM_V2_OK);
        nm_v2_batch_destroy(b_commit);
        let mut reusable = 99u32;
        assert_eq!(nm_v2_resource_try_retire_for_reuse(dev, rt.token_id, rt.token_generation, rt.token_kind, rt.token_flags, &mut reusable), NM_V2_OK);
        assert_eq!(reusable, 0, "in-flight RT must NOT be reusable while GPU lease is active");
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.backend.publish_mock_status_page(
                backend_xnu_adreno::abi::status_page::FLAG_IRQ_RETIRE,
                fence as u32,
                fence as u32,
                [fence as u32, 0],
                0,
                0,
            );
        }
        assert_eq!(nm_v2_resource_try_retire_for_reuse(dev, rt.token_id, rt.token_generation, rt.token_kind, rt.token_flags, &mut reusable), NM_V2_OK);
        assert_eq!(reusable, 1, "retired RT MUST become reusable in 0 kernel traps via status page");
        assert_eq!(
            nm_v2_resource_reset_ubwc_flags(
                dev, rt.token_id, rt.token_generation, rt.token_kind, rt.token_flags,
                256, 256, PixelFormat::Bgra8Unorm as u16, 1, 256 * 4,
            ),
            NM_V2_OK
        );

        nm_v2_batch_destroy(b_unbundled);
        nm_v2_batch_destroy(b_bundled);
        for r in [idx_bo, ubo_bo, vb_bo, pool_bo, sds_bo, fs, vs, rt] {
            assert_eq!(nm_v2_resource_destroy(dev, r.token_id, r.token_generation, r.token_kind, r.token_flags), NM_V2_OK);
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn committed_plans_are_pooled_and_reused_by_the_next_command_buffer() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let mut rt = NmV2ResourceInfo::default();
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        let mut vb = NmV2ResourceInfo::default();
        let mut pool = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Texture2D as u16, 256 * 256 * 4, 4096, PixelFormat::Bgra8Unorm as u16, 256, 256, 1024, 0, &mut rt), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vb), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::DescriptorPool as u16, 8192, 4096, 0, 8192, 1, 8192, 0, &mut pool), NM_V2_OK);
        let pool_len = |dev: *mut NmV2Device| unsafe { &*dev }.pools.lock().unwrap().plan_pool.len();

        let encode = |batch: *mut NmV2CommandBatch| {
            let mut rp = NmV2RenderPassDesc::default();
            rp.color_count = 1;
            rp.render_width = 256;
            rp.render_height = 256;
            rp.sample_count = 1;
            rp.render_mode = RenderMode::Sysmem as u32;
            rp.colors[0].token_id = rt.token_id;
            rp.colors[0].token_generation = rt.token_generation;
            rp.colors[0].token_kind = rt.token_kind;
            rp.colors[0].token_flags = rt.token_flags;
            rp.colors[0].load_action = LoadAction::Load as u32;
            rp.colors[0].store_action = StoreAction::Store as u32;
            assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(batch, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
            let mut pso = NmV2RenderPipelineDesc::default();
            pso.vs_token_id = vs.token_id;
            pso.vs_token_generation = vs.token_generation;
            pso.vs_token_kind = vs.token_kind;
            pso.vs_token_flags = vs.token_flags;
            pso.vs_instrlen = 1;
            pso.fs_token_id = fs.token_id;
            pso.fs_token_generation = fs.token_generation;
            pso.fs_token_kind = fs.token_kind;
            pso.fs_token_flags = fs.token_flags;
            pso.fs_instrlen = 1;
            pso.sample_count = 1;
            pso.color_write_mask = 0xF;
            pso.mrt0_format = PixelFormat::Bgra8Unorm as u32;
            assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
            let vbd = NmV2VertexBindingDesc {
                token_id: vb.token_id,
                token_generation: vb.token_generation,
                token_kind: vb.token_kind,
                token_flags: vb.token_flags,
                offset: 0,
                stride: 16,
                per_instance: 0,
            };
            let va = NmV2VertexAttrDesc { buffer_index: 0, offset: 0, vertex_format: VertexFormat::Float4 as u32, dst_regid: 0 };
            let ids = [vb.token_id];
            let gens = [vb.token_generation];
            let kinds = [vb.token_kind];
            let flags = [vb.token_flags];
            for d in 0..4u32 {
                assert_eq!(nm_v2_batch_set_vertex_buffers_ex(batch, &vbd, [4096u64].as_ptr(), 1, &va, 1), NM_V2_OK);
                let c = [d as u8; 16];
                assert_eq!(nm_v2_batch_set_graphics_constants(batch, 4, 0, c.as_ptr(), 16), NM_V2_OK);
                assert_eq!(
                    nm_v2_batch_set_graphics_bindless_at(
                        batch, 0, pool.token_id, pool.token_generation, pool.token_kind, pool.token_flags,
                        u64::from(d % 2) * 4096, 4096, ids.as_ptr(), gens.as_ptr(), kinds.as_ptr(), flags.as_ptr(),
                        core::ptr::null(), 1,
                    ),
                    NM_V2_OK
                );
                assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleStrip as u32, d * 4, 4, 1, 0), NM_V2_OK);
            }
            assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);
        };
        let freeze = |batch: *mut NmV2CommandBatch| -> Vec<u8> {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let mut p = unsafe { &*batch }.plan.lock().unwrap();
            let plan = core::mem::replace(&mut *p, CommandPlan::new(0, BackendKind::XnuAdreno, 0, 0));
            let mut cache = CacheOwnershipTracker::default();
            plan.freeze_to_batch_inprocess(&g.registry, &mut cache, g.backend.address_space_generation())
                .unwrap()
                .batch_bytes
        };

        // 1. A committed plan goes back to the device's pool...
        assert_eq!(pool_len(dev), 0);
        let mut first: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut first), NM_V2_OK);
        encode(first);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, first, &mut fence), NM_V2_OK);
        nm_v2_batch_destroy(first);
        assert_eq!(pool_len(dev), 1);

        // 2. ...the next command buffer takes it, and records the same batch a fresh plan would.
        let mut reused: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut reused), NM_V2_OK);
        assert_eq!(pool_len(dev), 0);
        encode(reused);
        let mut fresh: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut fresh), NM_V2_OK);
        encode(fresh);
        let a = freeze(reused);
        let b = freeze(fresh);
        assert_eq!(a.len(), b.len());
        assert_eq!(&a[..40], &b[..40]);
        assert_eq!(&a[48..], &b[48..], "a pooled plan must freeze byte-identically to a fresh one");
        nm_v2_batch_destroy(reused);
        nm_v2_batch_destroy(fresh);

        // 3. Committing with an open pass rejects without dropping the active pass; closing and
        //    committing (or failing freeze) returns the plan to the pool; purging drops the pool.
        let mut open_pass: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut open_pass), NM_V2_OK);
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.colors[0].token_id = rt.token_id;
        rp.colors[0].token_generation = rt.token_generation;
        rp.colors[0].token_kind = rt.token_kind;
        rp.colors[0].token_flags = rt.token_flags;
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(open_pass, &rp, core::ptr::null(), 0, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_commit(dev, open_pass, &mut fence), NM_V2_ERR_PLAN);
        assert_eq!(nm_v2_batch_end_render_pass(open_pass), NM_V2_OK);
        assert_eq!(nm_v2_batch_commit(dev, open_pass, &mut fence), NM_V2_OK);
        nm_v2_batch_destroy(open_pass);
        assert_eq!(pool_len(dev), 1);
        assert_eq!(nm_v2_device_purge_pools(dev), NM_V2_OK);
        assert_eq!(pool_len(dev), 0);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn bc1_to_bc7_ffi_mapping_validation_and_views() {
        let all_bc: &[(u64, PixelFormat, u32)] = &[
            (130, PixelFormat::Bc1Rgba, 8),
            (131, PixelFormat::Bc1RgbaSrgb, 8),
            (132, PixelFormat::Bc2Rgba, 16),
            (133, PixelFormat::Bc2RgbaSrgb, 16),
            (134, PixelFormat::Bc3Rgba, 16),
            (135, PixelFormat::Bc3RgbaSrgb, 16),
            (140, PixelFormat::Bc4RUnorm, 8),
            (141, PixelFormat::Bc4RSnorm, 8),
            (142, PixelFormat::Bc5RgUnorm, 16),
            (143, PixelFormat::Bc5RgSnorm, 16),
            (150, PixelFormat::Bc6hRgbFloat, 16),
            (151, PixelFormat::Bc6hRgbUfloat, 16),
            (152, PixelFormat::Bc7RgbaUnorm, 16),
            (153, PixelFormat::Bc7RgbaUnormSrgb, 16),
        ];

        for &(mtl_fmt, schema_fmt, bpb) in all_bc {
            let code = nm_v2_map_mtl_pixel_format(mtl_fmt);
            assert_eq!(code, schema_fmt as u16, "MTLPixelFormat {mtl_fmt}");
            assert_eq!(nm_v2_bytes_per_pixel(code), 0, "BC {mtl_fmt} must have bpp=0");

            let (mut bw, mut bh, mut out_bpb) = (0u32, 0u32, 0u32);
            assert_eq!(nm_v2_format_block_info(code, &mut bw, &mut bh, &mut out_bpb), 1);
            assert_eq!((bw, bh, out_bpb), (4, 4, bpb));

            let exp_4080 = if bpb == 8 { 8192 } else { 16320 };
            assert_eq!(nm_v2_required_linear_bytes_per_row(code, 4080), exp_4080);
            assert_eq!(nm_v2_required_linear_bytes_per_row(code, 1), 64);
            assert_eq!(nm_v2_required_linear_bytes_per_row_msaa(code, 4080, 4), 0);

            let mut mip = NmV2LinearMipLayout::default();
            assert_eq!(nm_v2_compute_linear_mip_layout(4080, 240, code, 4, 1, &mut mip), NM_V2_OK);
            assert_eq!(mip.cpp, bpb);
            assert_eq!(mip.level_pitch[0], exp_4080);
            assert_eq!(mip.level_size[0], exp_4080 * 60);
        }

        // Uncompressed & unknown format_block_info checks.
        let (mut bw, mut bh, mut out_bpb) = (0u32, 0u32, 0u32);
        assert_eq!(
            nm_v2_format_block_info(PixelFormat::Bgra8Unorm as u16, &mut bw, &mut bh, &mut out_bpb),
            1
        );
        assert_eq!((bw, bh, out_bpb), (1, 1, 4));
        assert_eq!(nm_v2_format_block_info(PixelFormat::None as u16, &mut bw, &mut bh, &mut out_bpb), 0);
        assert_eq!((bw, bh, out_bpb), (0, 0, 0));
        assert_eq!(nm_v2_format_block_info(PixelFormat::YCbCr420v as u16, &mut bw, &mut bh, &mut out_bpb), 0);

        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let bc7_unorm = PixelFormat::Bc7RgbaUnorm as u16;
        let bc7_srgb = PixelFormat::Bc7RgbaUnormSrgb as u16;
        let bc1_unorm = PixelFormat::Bc1Rgba as u16;
        let bc7_pitch = nm_v2_required_linear_bytes_per_row(bc7_unorm, 4080);
        assert_eq!(bc7_pitch, 16320);
        let bc7_bytes = u64::from(bc7_pitch) * 60; // 979,200 B

        // 1. UBWC_4 MUST be rejected for compressed BC1..BC7.
        let mut bad_res = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                bc7_bytes,
                4096,
                bc7_unorm,
                ImageLayout::Ubwc4 as u16,
                4080,
                240,
                bc7_pitch,
                0,
                &mut bad_res,
            ),
            NM_V2_ERR_UNSUPPORTED
        );

        // 2. Undersized stride (4080 < 16320), non-64B stride (16336), and undersized BO must fail.
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                bc7_bytes,
                4096,
                bc7_unorm,
                4080,
                240,
                4080,
                0,
                &mut bad_res,
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                bc7_bytes,
                4096,
                bc7_unorm,
                4080,
                240,
                16336,
                0,
                &mut bad_res,
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                bc7_bytes - 4096,
                4096,
                bc7_unorm,
                4080,
                240,
                bc7_pitch,
                0,
                &mut bad_res,
            ),
            NM_V2_ERR_INVALID_ARG
        );

        // 3. Valid 4080x240 BC7_RGBA_UNORM Linear allocation + stripped GMEM/UBWC/scanout flags.
        let mut bc7_tex = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                bc7_bytes,
                4096,
                bc7_unorm,
                4080,
                240,
                bc7_pitch,
                0,
                &mut bc7_tex,
            ),
            NM_V2_OK
        );
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let desc = g
                .registry
                .get_live(token_from_raw(
                    bc7_tex.token_id,
                    bc7_tex.token_generation,
                    bc7_tex.token_kind,
                    bc7_tex.token_flags,
                ))
                .unwrap()
                .descriptor;
            assert_eq!(
                desc.visibility.capability_flags
                    & (native_metal_schema::visibility_flags::GMEM_APPROVED_BY_BACKEND
                        | native_metal_schema::visibility_flags::UBWC_APPROVED_BY_BACKEND
                        | native_metal_schema::visibility_flags::SCANOUT_COMPATIBLE),
                0
            );
        }

        // 4. BC7_UNORM -> BC7_SRGB Linear view works; undersized Linear view rejected.
        let mut bc7_srgb_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                bc7_tex.token_id,
                bc7_tex.token_generation,
                bc7_tex.token_kind,
                bc7_tex.token_flags,
                ResourceKind::TextureView as u16,
                0,
                bc7_bytes,
                bc7_srgb,
                4080,
                240,
                bc7_pitch,
                &mut bc7_srgb_view,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                bc7_tex.token_id,
                bc7_tex.token_generation,
                bc7_tex.token_kind,
                bc7_tex.token_flags,
                ResourceKind::TextureView as u16,
                0,
                4096,
                bc7_srgb,
                4080,
                240,
                bc7_pitch,
                &mut bad_res,
            ),
            NM_V2_ERR_INVALID_ARG
        );

        // 5. Valid TILE6_3 BC7_UNORM allocation + BC7_SRGB view works; BC1 (8B/blk) view rejected.
        let t63 = metal_plan::compute_tiled63_layout(256, 256, bc7_unorm, 1, 1).unwrap();
        let mut bc7_t63 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                t63.total_bo_bytes,
                4096,
                bc7_unorm,
                ImageLayout::Tiled6_3 as u16,
                256,
                256,
                t63.pixel_pitch,
                0,
                &mut bc7_t63,
            ),
            NM_V2_OK
        );
        let mut bc7_t63_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view_with_layout(
                dev,
                bc7_t63.token_id,
                bc7_t63.token_generation,
                bc7_t63.token_kind,
                bc7_t63.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                0,
                bc7_t63.size_bytes,
                bc7_srgb,
                256,
                256,
                t63.pixel_pitch,
                &mut bc7_t63_view,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view_with_layout(
                dev,
                bc7_t63.token_id,
                bc7_t63.token_generation,
                bc7_t63.token_kind,
                bc7_t63.token_flags,
                ResourceKind::TextureView as u16,
                ImageLayout::Tiled6_3 as u16,
                0,
                bc7_t63.size_bytes,
                bc1_unorm,
                256,
                256,
                t63.pixel_pitch,
                &mut bad_res,
            ),
            NM_V2_ERR_UNSUPPORTED
        );

        // 6. Heap sub-allocation validates BC7 block stride & size.
        let mut heap = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Heap as u16,
                2 * 1024 * 1024,
                4096,
                0,
                2 * 1024 * 1024,
                1,
                2 * 1024 * 1024,
                0,
                &mut heap,
            ),
            NM_V2_OK
        );
        let mut heap_bc7 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev,
                heap.token_id,
                heap.token_generation,
                heap.token_kind,
                heap.token_flags,
                ResourceKind::Texture2D as u16,
                0,
                bc7_bytes,
                4096,
                bc7_unorm,
                ImageLayout::Linear as u16,
                4080,
                240,
                bc7_pitch,
                &mut heap_bc7,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev,
                heap.token_id,
                heap.token_generation,
                heap.token_kind,
                heap.token_flags,
                ResourceKind::Texture2D as u16,
                0,
                bc7_bytes,
                4096,
                bc7_unorm,
                ImageLayout::Linear as u16,
                4080,
                240,
                4080,
                &mut bad_res,
            ),
            NM_V2_ERR_INVALID_ARG
        );

        // 7. Blit B2T into BC7 freezes cleanly, while using BC7 as a render-pass color RT is rejected.
        let mut staging = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                bc7_bytes,
                4096,
                0,
                bc7_bytes as u32,
                1,
                bc7_bytes as u32,
                0,
                &mut staging,
            ),
            NM_V2_OK
        );
        let mut b_ok: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_ok), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer_to_texture(
                b_ok,
                staging.token_id,
                staging.token_generation,
                staging.token_kind,
                staging.token_flags,
                0,
                bc7_pitch,
                bc7_tex.token_id,
                bc7_tex.token_generation,
                bc7_tex.token_kind,
                bc7_tex.token_flags,
                0,
                4080,
                240,
                bc7_pitch,
                0,
                0,
                4080,
                240,
            ),
            NM_V2_OK
        );
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b_ok, &mut fence), NM_V2_OK);
        assert!(fence > 0);
        nm_v2_batch_destroy(b_ok);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);

        let mut b_bad_rp: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_bad_rp), NM_V2_OK);
        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 4080;
        rp.render_height = 240;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Sysmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: bc7_tex.token_id,
            token_generation: bc7_tex.token_generation,
            token_kind: bc7_tex.token_kind,
            token_flags: bc7_tex.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };
        assert_eq!(nm_v2_batch_begin_render_pass(b_bad_rp, &rp), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(b_bad_rp), NM_V2_OK);
        let mut bad_fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b_bad_rp, &mut bad_fence), NM_V2_ERR_PLAN);
        nm_v2_batch_destroy(b_bad_rp);

        for res in [
            heap_bc7,
            bc7_t63_view,
            bc7_srgb_view,
            staging,
            heap,
            bc7_t63,
            bc7_tex,
        ] {
            assert_eq!(
                nm_v2_resource_destroy(
                    dev,
                    res.token_id,
                    res.token_generation,
                    res.token_kind,
                    res.token_flags,
                ),
                NM_V2_OK
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn r1c_draw_bundle_fb_fetch_barrier_sets_fb_fetch_only() {
        let mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        let backend = XnuAdrenoBackend::new(mock, 1).expect("connect mock backend");
        let dev = device_create_with_backend(backend);
        assert!(!dev.is_null());

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                256,
                256,
                256 * 4,
                0,
                &mut rt,
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.colors[0].token_id = rt.token_id;
        rp.colors[0].token_generation = rt.token_generation;
        rp.colors[0].token_kind = rt.token_kind;
        rp.colors[0].token_flags = rt.token_flags;
        rp.colors[0].load_action = 2; // CLEAR
        rp.colors[0].store_action = 1; // STORE
        rp.has_depth_stencil = 0;
        assert_eq!(nm_v2_batch_begin_render_pass_mrt_ex(batch, &rp, core::ptr::null(), 0, 0), NM_V2_OK);

        let mut pso = NmV2RenderPipelineDesc::default();
        pso.vs_token_id = vs.token_id;
        pso.vs_token_generation = vs.token_generation;
        pso.vs_token_kind = vs.token_kind;
        pso.vs_token_flags = vs.token_flags;
        pso.vs_instrlen = 1;
        pso.fs_token_id = fs.token_id;
        pso.fs_token_generation = fs.token_generation;
        pso.fs_token_kind = fs.token_kind;
        pso.fs_token_flags = fs.token_flags;
        pso.fs_instrlen = 1;
        pso.fs_flags = 1u32 << 8; // fb_fetch color(0)
        pso.sample_count = 1;
        pso.color_write_mask = 0xF;
        pso.mrt0_format = PixelFormat::Bgra8Unorm as u32;
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);

        let mut bnd: NmV2DrawBundle = unsafe { core::mem::zeroed() };
        bnd.flags = NM_V2_DRAW_BUNDLE_FB_FETCH_BARRIER | NM_V2_DRAW_BUNDLE_DRAW_DIRECT;
        bnd.draw_prim_type = 0; // MTLPrimitiveTypeTriangle
        bnd.draw_count = 3;
        bnd.draw_instance_count = 1;
        assert_eq!(nm_v2_batch_commit_draw_bundle(batch, &bnd), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let (frozen, as_gen) = {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let as_gen = g.backend.address_space_generation();
            let mut p = unsafe { &*batch }.plan.lock().unwrap();
            let plan = core::mem::replace(&mut *p, CommandPlan::new(0, BackendKind::XnuAdreno, 0, 0));
            let mut cache = CacheOwnershipTracker::default();
            let f = plan.freeze_to_batch(&g.registry, &mut cache, as_gen)
                .expect("freeze GMEM batch with draw-bundle FB-fetch barrier");
            (f, as_gen)
        };
        let hdr = native_metal_schema::validate_command_batch(&frozen.batch_bytes, as_gen)
            .expect("validate batch");
        let rec_sz = core::mem::size_of::<native_metal_schema::NmCommandRecord>();
        let mut barrier_flags = Vec::new();
        for idx in 0..hdr.command_count as usize {
            let off = hdr.commands_offset as usize + idx * rec_sz;
            let rec: native_metal_schema::NmCommandRecord = unsafe {
                core::ptr::read_unaligned(frozen.batch_bytes.as_ptr().add(off) as *const _)
            };
            if rec.opcode == native_metal_schema::CommandOpcode::Barrier as u16 {
                barrier_flags.push(rec.inline_args[0]);
            }
        }
        assert!(!barrier_flags.is_empty(), "expected NM_CMD_BARRIER from NM_V2_DRAW_BUNDLE_FB_FETCH_BARRIER");
        assert!(
            barrier_flags.iter().all(|&v| v == 1),
            "every draw-bundle FB-fetch barrier must set inline_args[0] == 1 (fb_fetch_only=true), got {:?}",
            barrier_flags
        );

        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn r5_lrz_pin_blocks_premature_free_and_sweep_reports_retry_ms() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        // Allocate a real mock BO to serve as a synthetic lrz_scratch_bo.
        let mut info = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut info),
            NM_V2_OK
        );
        let tok = NmResourceToken {
            id: info.token_id,
            generation: info.token_generation,
            kind: info.token_kind,
            flags: info.token_flags,
        };
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.lrz_scratch_bo = Some((1, tok, info.gpu_va, 4096));
            g.lrz_last_used = Some(std::time::Instant::now());
            g.lrz_commit_pins = 1;
        }

        // 1. While lrz_commit_pins == 1, purge_pools AND 0ms sweep MUST NOT free lrz_scratch_bo,
        //    and sweep must report non-zero retry_ms so the ObjC timer re-arms.
        assert_eq!(nm_v2_device_purge_pools(dev), NM_V2_OK);
        let mut retry_ms = 0u64;
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 0, &mut retry_ms), NM_V2_OK);
        assert!(retry_ms >= 100, "expected retry_ms >= 100 while pin held, got {}", retry_ms);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(g.lrz_scratch_bo.is_some(), "pinned LRZ BO must survive purge & sweep");
        }

        // 2. Release pin: 3000ms sweep sees unexpired LRZ BO -> retains it and reports retry_ms > 0.
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.lrz_commit_pins = 0;
        }
        retry_ms = 0;
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert!(retry_ms >= 100, "expected retry_ms > 0 for unexpired LRZ BO");
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(g.lrz_scratch_bo.is_some());
        }

        // 3. Immediate 0ms sweep honors Duration::ZERO -> frees unpinned LRZ BO and reports retry_ms == 0.
        retry_ms = 999;
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 0, &mut retry_ms), NM_V2_OK);
        assert_eq!(retry_ms, 0);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(g.lrz_scratch_bo.is_none());
        }

        // 4. Simulate as_gen bump replacing lrz_scratch_bo while a Phase-2 commit pin is active:
        //    retry_pending_bo_frees() MUST NOT free the pinned old LRZ BO prematurely; freeing
        //    only occurs once lrz_commit_pins drops to 0.
        let mut info2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut info2),
            NM_V2_OK
        );
        let old_lrz_tok = NmResourceToken {
            id: info2.token_id,
            generation: info2.token_generation,
            kind: info2.token_kind,
            flags: info2.token_flags,
        };
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.lrz_commit_pins = 1;
            g.queue_lrz_bo_free(old_lrz_tok);
            g.retry_pending_bo_frees();
            g.drain_pending_lrz_bo_frees();
            assert_eq!(g.pending_lrz_bo_frees.len(), 1, "pinned old LRZ BO must remain deferred");
            assert!(g.backend.bo_descriptor(old_lrz_tok).is_some(), "pinned old LRZ BO must stay mapped");
        }
        retry_ms = 0;
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert!(retry_ms >= 100, "pending_lrz_bo_frees must request sweep retry while pinned");
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.lrz_commit_pins = 0;
            g.drain_pending_lrz_bo_frees();
            assert!(g.pending_lrz_bo_frees.is_empty(), "old LRZ BO must free once pin drops");
            assert!(g.backend.bo_descriptor(old_lrz_tok).is_none());
        }

        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_r14_draw_indexed_multi_wire_pool_and_last_use_fences() {
        // 1. Verify `LastUseFences` inline fast-path + multi-domain overflow & retirement.
        let mut luf = metal_plan::LastUseFences::default();
        assert!(luf.is_empty());
        let f_d1_5 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 1, 1, 5);
        let f_d1_9 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 1, 1, 9);
        let f_d2_3 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 2, 1, 3);
        let f_d3_7 = NmFenceToken::new(BackendKind::XnuAdreno as u32, 3, 1, 7);
        luf.record(1, f_d1_5);
        luf.record(1, f_d1_9);
        let mut seen = Vec::new();
        luf.for_each_fence(|f| seen.push((f.ctx_id, f.value)));
        assert_eq!(seen, vec![(1, 9)]);
        luf.record(2, f_d2_3);
        luf.record(3, f_d3_7);
        seen.clear();
        luf.for_each_fence(|f| seen.push((f.ctx_id, f.value)));
        seen.sort();
        assert_eq!(seen, vec![(1, 9), (2, 3), (3, 7)]);
        luf.retain_unreached(&NmFenceToken::new(BackendKind::XnuAdreno as u32, 1, 1, 10));
        luf.retain_unreached(&NmFenceToken::new(BackendKind::XnuAdreno as u32, 2, 1, 3));
        assert!(!luf.is_empty());
        seen.clear();
        luf.for_each_fence(|f| seen.push((f.ctx_id, f.value)));
        assert_eq!(seen, vec![(3, 7)]);
        luf.retain_unreached(&NmFenceToken::new(BackendKind::XnuAdreno as u32, 3, 1, 7));
        assert!(luf.is_empty());

        // 2. Verify `nm_v2_batch_draw_indexed_multi` produces a byte-identical CommandBatch
        //    to N single `nm_v2_batch_commit_draw_bundle` calls, rejects invalid items without
        //    partial mutation, and exercises `PrepareScratch` + `wire_buf_pool` reuse across commits.
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                64 * 64 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                64,
                64,
                64 * 4,
                0,
                &mut rt
            ),
            NM_V2_OK
        );
        let mut rp = NmV2RenderPassDesc::default();
        rp.render_width = 64;
        rp.render_height = 64;
        rp.color_count = 1;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.colors[0].token_id = rt.token_id;
        rp.colors[0].token_generation = rt.token_generation;
        rp.colors[0].token_kind = rt.token_kind;
        rp.colors[0].token_flags = rt.token_flags;
        rp.colors[0].load_action = LoadAction::Clear as u32;
        rp.colors[0].store_action = StoreAction::Store as u32;
        let mut ib_info = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut ib_info),
            NM_V2_OK
        );

        let items = [
            NmV2DrawIndexedItem {
                primitive_type: 3, // TriangleList
                index_count: 6,
                index_type: 0, // UInt16
                instance_count: 1,
                base_vertex: 0,
                base_instance: 0,
                prim_restart_flags: 0,
                prim_restart_index: 0xFFFF,
                index_buffer_offset: 0,
                index_token_id: ib_info.token_id,
                index_token_gen: ib_info.token_generation,
                index_token_kind: ib_info.token_kind,
                index_token_flags: ib_info.token_flags,
            },
            NmV2DrawIndexedItem {
                primitive_type: 3,
                index_count: 12,
                index_type: 1, // UInt32
                instance_count: 2,
                base_vertex: 4,
                base_instance: 1,
                prim_restart_flags: 1,
                prim_restart_index: 0xFFFF_FFFF,
                index_buffer_offset: 64,
                index_token_id: ib_info.token_id,
                index_token_gen: ib_info.token_generation,
                index_token_kind: ib_info.token_kind,
                index_token_flags: ib_info.token_flags,
            },
        ];

        // Batch A: two single draw bundles
        let mut b_a: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_a), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass(b_a, &rp), NM_V2_OK);
        for it in &items {
            let mut bnd: NmV2DrawBundle = unsafe { core::mem::zeroed() };
            bnd.flags = NM_V2_DRAW_BUNDLE_DRAW_INDEXED;
            bnd.draw_prim_type = it.primitive_type;
            bnd.draw_count = it.index_count;
            bnd.draw_index_type = it.index_type;
            bnd.draw_instance_count = it.instance_count;
            bnd.draw_vertex_offset = it.base_vertex;
            bnd.draw_base_instance = it.base_instance;
            bnd.draw_prim_restart_flags = it.prim_restart_flags;
            bnd.draw_prim_restart_index = it.prim_restart_index;
            bnd.draw_idx_offset = it.index_buffer_offset;
            bnd.draw_idx_id = it.index_token_id;
            bnd.draw_idx_gen = it.index_token_gen;
            bnd.draw_idx_kind = it.index_token_kind;
            bnd.draw_idx_flags = it.index_token_flags;
            assert_eq!(nm_v2_batch_commit_draw_bundle(b_a, &bnd), NM_V2_OK);
        }
        assert_eq!(nm_v2_batch_end_render_pass(b_a), NM_V2_OK);
        let mut fence_a = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b_a, &mut fence_a), NM_V2_OK);
        let mut bytes_a = vec![0u8; 65536];
        let mut len_a = 0usize;
        let mut gen_a = 0u64;
        assert_eq!(
            nm_v2_host_test_copy_last_frozen_batch(dev, bytes_a.as_mut_ptr(), bytes_a.len(), &mut len_a, &mut gen_a),
            NM_V2_OK
        );
        bytes_a.truncate(len_a);
        nm_v2_batch_destroy(b_a);

        // Verify wire_buf_pool AND prepared_vecs_pool now hold 1 warm entry after commit A!
        {
            let d = unsafe { &*dev };
            let p = d.pools.lock().unwrap();
            assert_eq!(p.wire_buf_pool.len(), 1, "commit must return wire buffer to pool");
            assert_eq!(p.prepared_vecs_pool.len(), 1, "commit must return prepared_vecs to pool");
        }

        // Batch B: single `nm_v2_batch_draw_indexed_multi` call (plus bad-item rejection check)
        let mut b_b: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b_b), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass(b_b, &rp), NM_V2_OK);
        let mut bad_items = items;
        bad_items[1].index_token_id = 0;
        assert_eq!(
            unsafe { nm_v2_batch_draw_indexed_multi(b_b, bad_items.as_ptr(), bad_items.len() as u32) },
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { nm_v2_batch_draw_indexed_multi(b_b, items.as_ptr(), items.len() as u32) },
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(b_b), NM_V2_OK);
        let mut fence_b = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b_b, &mut fence_b), NM_V2_OK);
        let mut bytes_b = vec![0u8; 65536];
        let mut len_b = 0usize;
        let mut gen_b = 0u64;
        assert_eq!(
            nm_v2_host_test_copy_last_frozen_batch(dev, bytes_b.as_mut_ptr(), bytes_b.len(), &mut len_b, &mut gen_b),
            NM_V2_OK
        );
        bytes_b.truncate(len_b);
        nm_v2_batch_destroy(b_b);

        // Zero out batch_id (bytes 40..48 of NmCommandBatchHeader) so CommandBatch payload/cmds compare byte-for-byte!
        assert_eq!(bytes_a.len(), bytes_b.len());
        let id_off = core::mem::offset_of!(native_metal_schema::NmCommandBatchHeader, batch_id);
        bytes_a[id_off..id_off + 8].fill(0);
        bytes_b[id_off..id_off + 8].fill(0);
        assert_eq!(bytes_a, bytes_b, "nm_v2_batch_draw_indexed_multi MUST match N single draws byte-for-byte");

        // A changing direct constant offset must emit a real UBO command
        // before every draw. A bad second offset must leave no partial run.
        let mut constants = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16,
            4096, 4096, 0, 4096, 1, 4096, 0, &mut constants), NM_V2_OK);
        let uniform = NmV2ShaderUboBinding {
            stage: 0, ubo_idx: 3, buf_id: constants.token_id, buf_gen: constants.token_generation,
            buf_kind: constants.token_kind, buf_flags: constants.token_flags,
            offset: 0, size_bytes: 4096, patch_id: 0, _pad: 0,
        };
        let offsets = [256u64, 4080u64];
        let record = |many: bool| {
            let mut cb = core::ptr::null_mut();
            assert_eq!(nm_v2_batch_create(dev, &mut cb), NM_V2_OK);
            assert_eq!(nm_v2_batch_begin_render_pass(cb, &rp), NM_V2_OK);
            if many {
                for invalid in [[256u64, 4096], [256, 3], [256, u64::MAX]] {
                    assert_ne!(unsafe { nm_v2_batch_draw_indexed_multi_ubo(
                        cb, items.as_ptr(), 2, &uniform, invalid.as_ptr()) }, NM_V2_OK);
                }
                assert_eq!(unsafe { nm_v2_batch_draw_indexed_multi_ubo(
                    cb, items.as_ptr(), 2, &uniform, offsets.as_ptr()) }, NM_V2_OK);
            } else {
                for (it, off) in items.iter().zip(offsets) {
                    assert_eq!(nm_v2_batch_set_shader_ubo(cb, 0, 3, uniform.buf_id, uniform.buf_gen,
                        uniform.buf_kind, uniform.buf_flags, off, 4096-off), NM_V2_OK);
                    assert_eq!(unsafe { nm_v2_batch_draw_indexed_multi(cb, it, 1) }, NM_V2_OK);
                }
            }
            assert_eq!(nm_v2_batch_end_render_pass(cb), NM_V2_OK);
            let mut fence = 0;
            assert_eq!(nm_v2_batch_commit(dev, cb, &mut fence), NM_V2_OK);
            let mut bytes = unsafe { &*dev }.inner.lock().unwrap().last_frozen_batch_bytes.clone();
            bytes[id_off..id_off+8].fill(0);
            nm_v2_batch_destroy(cb);
            bytes
        };
        assert_eq!(record(false),record(true));
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_r15_managed_nocopy_dcache_skip_compute_bundle_and_lease_pool() {
        let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        mock.reject_rw_coherent_map = true;
        let backend = XnuAdrenoBackend::new(mock, 1).expect("connect mock backend");
        let dev = device_create_with_backend(backend);
        assert!(!dev.is_null());

        // Allocate two host-imported buffers (one Managed NoCopy, one Shared NoCopy), plus a
        // compute shader + descriptor pool for `nm_v2_batch_commit_compute_bundle`.
        #[repr(align(4096))]
        #[allow(dead_code)]
        struct AlignedPage([u8; 4096]);
        let mut backing_m = Box::new(AlignedPage([0xA5u8; 4096]));
        let mut backing_s = Box::new(AlignedPage([0x5Au8; 4096]));
        let mut res_managed = NmV2ResourceInfo::default();
        let mut res_shared = NmV2ResourceInfo::default();
        let mut res_view = NmV2ResourceInfo::default();
        let mut res_cs = NmV2ResourceInfo::default();
        let mut res_pool = NmV2ResourceInfo::default();

        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                backing_m.0.as_mut_ptr() as u64,
                &mut res_managed,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                res_managed.token_id,
                res_managed.token_generation,
                res_managed.token_kind,
                res_managed.token_flags,
                ResourceKind::Buffer as u16,
                0,
                4096,
                0,
                4096,
                1,
                4096,
                &mut res_view,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                backing_s.0.as_mut_ptr() as u64,
                &mut res_shared,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut res_cs),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::DescriptorPool as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut res_pool),
            NM_V2_OK
        );

        let managed_seed = [NmV2ImportSeed {
            token_id: res_managed.token_id,
            seed: 1,
            reserved: NM_V2_IMPORT_SEED_FLAG_MANAGED_NOCOPY,
        }];
        let dp_bytes = [1u8; 64];

        let run_cs = |buf_res: NmV2ResourceInfo, seeds: &[NmV2ImportSeed]| -> u64 {
            let mut b: *mut NmV2CommandBatch = core::ptr::null_mut();
            assert_eq!(nm_v2_batch_create(dev, &mut b), NM_V2_OK);
            assert_eq!(
                nm_v2_batch_bind_compute_pipeline(
                    b,
                    res_cs.token_id,
                    res_cs.token_generation,
                    res_cs.token_kind,
                    res_cs.token_flags,
                    0, 8, 1, 1, 0,
                ),
                NM_V2_OK
            );
            let ref_ids = [buf_res.token_id];
            let ref_gens = [buf_res.token_generation];
            let ref_kinds = [buf_res.token_kind];
            let ref_flags = [buf_res.token_flags];
            let ref_writes = [0u8];
            let mut bundle: NmV2ComputeBundle = unsafe { core::mem::zeroed() };
            bundle.flags = NM_V2_COMPUTE_BUNDLE_BINDLESS
                | NM_V2_COMPUTE_BUNDLE_DP_CONSTS
                | NM_V2_COMPUTE_BUNDLE_DISPATCH;
            bundle.bl_slot = 0;
            bundle.bl_pool_id = res_pool.token_id;
            bundle.bl_pool_gen = res_pool.token_generation;
            bundle.bl_pool_kind = res_pool.token_kind;
            bundle.bl_pool_flags = res_pool.token_flags;
            bundle.bl_offset = 64; // R15-2: 64B-aligned bindless offset
            bundle.bl_slice_bytes = 192;
            bundle.bl_ref_ids = ref_ids.as_ptr();
            bundle.bl_ref_gens = ref_gens.as_ptr();
            bundle.bl_ref_kinds = ref_kinds.as_ptr();
            bundle.bl_ref_flags = ref_flags.as_ptr();
            bundle.bl_ref_writes = ref_writes.as_ptr();
            bundle.bl_ref_count = 1;
            bundle.dp_dst_off_vec4s = 0;
            bundle.dp_byte_len = 64;
            bundle.dp_data = dp_bytes.as_ptr();
            bundle.gx = 1;
            bundle.gy = 1;
            bundle.gz = 1;
            bundle.lx = 64;
            bundle.ly = 1;
            bundle.lz = 1;
            assert_eq!(unsafe { nm_v2_batch_commit_compute_bundle(b, &bundle) }, NM_V2_OK);
            let mut fence = 0u64;
            assert_eq!(
                nm_v2_batch_commit_with_seeds(
                    dev,
                    b,
                    if seeds.is_empty() { core::ptr::null() } else { seeds.as_ptr() },
                    seeds.len() as u32,
                    &mut fence,
                ),
                NM_V2_OK
            );
            assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000_000), NM_V2_OK);
            nm_v2_batch_destroy(b);
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            g.telemetry.cache_clean_calls
        };

        // 1st Managed NoCopy submit (via view) MUST clean initial host import once!
        let c1 = run_cs(res_view, &managed_seed);
        assert_eq!(c1, 1, "initial Managed NoCopy host import must clean once on first submit");

        // 2nd unmodified Managed NoCopy submit MUST skip redundant userspace dcache clean!
        let c2 = run_cs(res_view, &managed_seed);
        assert_eq!(c2, 1, "unmodified Managed NoCopy root/view must skip redundant make_gpu_visible");

        // After `didModifyRange:` -> `nm_v2_resource_mark_cpu_written`, next submit MUST clean once!
        assert_eq!(
            nm_v2_resource_mark_cpu_written(
                dev,
                res_view.token_id,
                res_view.token_generation,
                res_view.token_kind,
                res_view.token_flags,
            ),
            NM_V2_OK
        );
        let c3 = run_cs(res_view, &managed_seed);
        assert_eq!(c3, 2, "didModifyRange: must re-trigger make_gpu_visible on next submit");

        // Unflagged Shared NoCopy MUST continue cleaning on EVERY submit!
        let c4 = run_cs(res_shared, &managed_seed);
        assert_eq!(c4, 3, "Shared NoCopy 1st submit must clean");
        let c5 = run_cs(res_shared, &managed_seed);
        assert_eq!(c5, 4, "Shared NoCopy 2nd submit must still clean unconditionally");

        // Verify lease_set_pool recycled at least one ResourceLeaseSet across retirements.
        {
            let d = unsafe { &*dev };
            let p = d.pools.lock().unwrap();
            assert!(!p.lease_set_pool.is_empty(), "R15-3 lease_set_pool must recycle retired leases");
        }

        // MUST-FIX #2a: Injected Phase 2 failure (or mid-Phase 3 clean failure) MUST NOT mark
        // `root_cleaned_cpu_gen`, so the next read-only submit still runs `make_gpu_visible`!
        assert_eq!(
            nm_v2_resource_mark_cpu_written(
                dev,
                res_view.token_id,
                res_view.token_generation,
                res_view.token_kind,
                res_view.token_flags,
            ),
            NM_V2_OK
        );
        {
            // Simulate CB1 running Phase 1 (`prepare_inprocess_in_place_with_scratch`) and aborting
            // in Phase 2 (never reaching Phase 3 `make_gpu_visible`).
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            d.drain_pending_cpu_writes(&mut g);
            let as_gen = g.backend.address_space_generation();
            let mut aborted_plan = g.checkout_plan(999_001);
            aborted_plan.use_resource(
                token_from_raw(res_view.token_id, res_view.token_generation, res_view.token_kind, res_view.token_flags),
                metal_plan::ACCESS_READ,
            );
            let vecs = g.checkout_prepared_vecs();
            let DeviceInner {
                ref registry,
                ref mut cache,
                ref mut prepare_scratch,
                ..
            } = *g;
            prepare_scratch.managed_root_ids.clear();
            prepare_scratch.managed_root_ids.insert(res_managed.token_id);
            let prep = aborted_plan.prepare_inprocess_in_place_with_scratch(
                registry,
                cache,
                as_gen,
                prepare_scratch,
                vecs,
            );
            prepare_scratch.managed_root_ids.clear();
            assert!(prep.is_ok());
            // Drop `prep` here -> simulates Phase 2 error! `root_cleaned_cpu_gen` MUST still lag!
            assert_ne!(
                g.root_cleaned_cpu_gen.get(&res_managed.token_id).copied(),
                g.root_cpu_write_gen.get(&res_managed.token_id).copied()
            );
        }
        // Next read-only submit MUST still clean!
        let c6 = run_cs(res_view, &managed_seed);
        assert_eq!(c6, c5 + 1, "aborted Phase 2 commit must NOT suppress clean on next read-only submit");

        // MUST-FIX #2b: Two interleaved commits (CB1 runs Phase 1 & pauses; CB2 runs full commit
        // and cleans before GPU submit; CB1 resumes and commits without double-cleaning).
        assert_eq!(
            nm_v2_resource_mark_cpu_written(
                dev,
                res_view.token_id,
                res_view.token_generation,
                res_view.token_kind,
                res_view.token_flags,
            ),
            NM_V2_OK
        );
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            d.drain_pending_cpu_writes(&mut g);
            let as_gen = g.backend.address_space_generation();
            let mut cb1_plan = g.checkout_plan(999_002);
            cb1_plan.use_resource(
                token_from_raw(res_view.token_id, res_view.token_generation, res_view.token_kind, res_view.token_flags),
                metal_plan::ACCESS_READ,
            );
            let vecs = g.checkout_prepared_vecs();
            let DeviceInner {
                ref registry,
                ref mut cache,
                ref mut prepare_scratch,
                ..
            } = *g;
            prepare_scratch.managed_root_ids.clear();
            prepare_scratch.managed_root_ids.insert(res_managed.token_id);
            assert!(cb1_plan
                .prepare_inprocess_in_place_with_scratch(registry, cache, as_gen, prepare_scratch, vecs)
                .is_ok());
            prepare_scratch.managed_root_ids.clear();
        }
        // CB2 overtakes CB1 and commits first -> MUST clean before GPU submit!
        let c7 = run_cs(res_view, &managed_seed);
        assert_eq!(c7, c6 + 1, "interleaved CB2 overtaking CB1 must clean before GPU submit");
        // CB1 finishes commit -> clean already completed for this gen, so no redundant clean!
        let c8 = run_cs(res_view, &managed_seed);
        assert_eq!(c8, c7, "CB1 after CB2 already cleaned this gen must not double-clean");

        // R16-1: Range-scoped `didModifyRange:` clean ONLY cleans the modified subrange union
        // ([256, 512) U [1024, 1280) = 1024 bytes instead of full 4096B BO!).
        let prev_bytes = {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            g.telemetry.cache_clean_bytes
        };
        assert_eq!(
            unsafe {
                nm_v2_resource_mark_cpu_written_range(
                    dev,
                    res_view.token_id,
                    res_view.token_generation,
                    res_view.token_kind,
                    res_view.token_flags,
                    256,
                    256,
                )
            },
            NM_V2_OK
        );
        assert_eq!(
            unsafe {
                nm_v2_resource_mark_cpu_written_range(
                    dev,
                    res_view.token_id,
                    res_view.token_generation,
                    res_view.token_kind,
                    res_view.token_flags,
                    1024,
                    256,
                )
            },
            NM_V2_OK
        );
        let c9 = run_cs(res_view, &managed_seed);
        assert_eq!(c9, c8 + 1);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(
                g.telemetry.cache_clean_bytes - prev_bytes,
                1280 - 256,
                "R16-1 must clean only merged dirty subrange [256, 1280) = 1024 bytes"
            );
            assert!(!g.root_dirty_byte_range.contains_key(&res_managed.token_id));
        }

        // R16-1 MUST-FIX #1: Sub-view at non-zero offset (512..1536): in-bounds cleans 128B,
        // while view-OOB (off=512, len=1024 > view_sz=1024) conservatively falls back to full 4096B BO!
        let mut res_sub = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev,
                res_managed.token_id,
                res_managed.token_generation,
                res_managed.token_kind,
                res_managed.token_flags,
                ResourceKind::Buffer as u16,
                512,
                1024,
                0,
                1024,
                1,
                1024,
                &mut res_sub,
            ),
            NM_V2_OK
        );
        let prev_sub = {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            g.telemetry.cache_clean_bytes
        };
        assert_eq!(
            unsafe {
                nm_v2_resource_mark_cpu_written_range(
                    dev,
                    res_sub.token_id,
                    res_sub.token_generation,
                    res_sub.token_kind,
                    res_sub.token_flags,
                    64,
                    128,
                )
            },
            NM_V2_OK
        );
        let c10 = run_cs(res_sub, &managed_seed);
        assert_eq!(c10, c9 + 1);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(g.telemetry.cache_clean_bytes - prev_sub, 128);
        }
        let prev_oob = {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            g.telemetry.cache_clean_bytes
        };
        assert_eq!(
            unsafe {
                nm_v2_resource_mark_cpu_written_range(
                    dev,
                    res_sub.token_id,
                    res_sub.token_generation,
                    res_sub.token_kind,
                    res_sub.token_flags,
                    512,
                    1024, // exceeds view_sz=1024 even though 512+512+1024 <= root_sz=4096!
                )
            },
            NM_V2_OK
        );
        let c11 = run_cs(res_sub, &managed_seed);
        assert_eq!(c11, c10 + 1);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(g.telemetry.cache_clean_bytes - prev_oob, 4096, "view-OOB must fall back to full BO clean");
        }
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                res_sub.token_id,
                res_sub.token_generation,
                res_sub.token_kind,
                res_sub.token_flags,
            ),
            NM_V2_OK
        );

        // Verify destroy cleans up `root_cleaned_cpu_gen` and `root_dirty_byte_range`.
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                res_view.token_id,
                res_view.token_generation,
                res_view.token_kind,
                res_view.token_flags,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(
                dev,
                res_managed.token_id,
                res_managed.token_generation,
                res_managed.token_kind,
                res_managed.token_flags,
            ),
            NM_V2_OK
        );
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(!g.root_cleaned_cpu_gen.contains_key(&res_managed.token_id));
        }

        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn ffi_oq_render_pass_visibility_and_zero_overhead_contract() {
        assert_eq!(core::mem::size_of::<NmPm4OqConfig>(), 32);
        assert_eq!(core::mem::size_of::<NmV2VisibilityPassDesc>(), 56);
        assert!(build_nm_pm4_oq_config(None).is_none());

        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                256,
                256,
                256 * 4,
                0,
                &mut rt,
            ),
            NM_V2_OK
        );
        let mut vis_buf = NmV2ResourceInfo::default();
        let mut oq_scratch = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                64,
                4096,
                0,
                64,
                1,
                64,
                0,
                &mut vis_buf,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Buffer as u16,
                4096,
                4096,
                0,
                4096,
                1,
                4096,
                0,
                &mut oq_scratch,
            ),
            NM_V2_OK
        );

        let mut rp = NmV2RenderPassDesc::default();
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Gmem as u32;
        rp.color_count = 1;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0; 4],
        };

        // 1. Null visibility descriptor preserves zero OQ overhead.
        let mut batch_plain: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch_plain), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_with_visibility(
                batch_plain,
                &rp,
                core::ptr::null(),
                0,
                0,
                core::ptr::null(),
            ),
            NM_V2_OK
        );
        assert!({
            let b = unsafe { &*batch_plain };
            b.plan.lock().unwrap().oq_scratch().is_none()
        });
        assert_eq!(
            nm_v2_batch_draw_primitives(batch_plain, PrimitiveType::TriangleList as u32, 0, 3, 1, 0),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_end_render_pass(batch_plain), NM_V2_OK);
        let mut fence0 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch_plain, &mut fence0), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence0, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch_plain);

        // 2. Active OQ pass + Counting/Disabled + NmPm4OqConfig forwarding.
        let mut batch_oq: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch_oq), NM_V2_OK);
        let vis_desc = NmV2VisibilityPassDesc {
            buffer_id: vis_buf.token_id,
            buffer_gen: vis_buf.token_generation,
            buffer_kind: vis_buf.token_kind,
            buffer_flags: vis_buf.token_flags,
            visibility_result_type: 0, // Reset
            reserved: 0,
            scratch_id: oq_scratch.token_id,
            scratch_gen: oq_scratch.token_generation,
            scratch_kind: oq_scratch.token_kind,
            scratch_flags: oq_scratch.token_flags,
            scratch_va: oq_scratch.gpu_va,
            scratch_bytes: 4096,
            scratch_reserved: 0,
        };
        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_with_visibility(
                batch_oq,
                &rp,
                core::ptr::null(),
                0,
                0,
                &vis_desc,
            ),
            NM_V2_OK
        );
        let oq_cfg = {
            let b = unsafe { &*batch_oq };
            let p = b.plan.lock().unwrap();
            build_nm_pm4_oq_config(p.oq_scratch()).expect("oq_scratch must be populated")
        };
        assert_eq!(oq_cfg.scratch_va, oq_scratch.gpu_va);
        assert_eq!(oq_cfg.scratch_bytes, 4096);
        assert_eq!(oq_cfg.scratch_token.id, oq_scratch.token_id);

        assert_eq!(nm_v2_batch_set_visibility_result(batch_oq, 2, 8), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_draw_primitives(batch_oq, PrimitiveType::TriangleList as u32, 0, 3, 1, 0),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_set_visibility_result(batch_oq, 0, 0), NM_V2_OK);
        // Validation negatives.
        assert_eq!(nm_v2_batch_set_visibility_result(batch_oq, 3, 0), NM_V2_ERR_INVALID_ARG);
        assert_eq!(nm_v2_batch_set_visibility_result(batch_oq, 1, 4), NM_V2_ERR_INVALID_ARG);
        assert_eq!(nm_v2_batch_end_render_pass(batch_oq), NM_V2_OK);

        let mut bad_vis = vis_desc;
        bad_vis.scratch_va += 4;
        assert_eq!(
            nm_v2_batch_begin_render_pass_mrt_with_visibility(
                batch_oq,
                &rp,
                core::ptr::null(),
                0,
                0,
                &bad_vis,
            ),
            NM_V2_ERR_INVALID_ARG
        );

        let mut fence1 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch_oq, &mut fence1), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence1, 1_000_000), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let bytes = &g.last_frozen_batch_bytes;
            let hdr = unsafe { &*(bytes.as_ptr().cast::<native_metal_schema::NmCommandBatchHeader>()) };
            let cmds = unsafe {
                core::slice::from_raw_parts(
                    bytes
                        .as_ptr()
                        .add(hdr.commands_offset as usize)
                        .cast::<native_metal_schema::NmCommandRecord>(),
                    hdr.command_count as usize,
                )
            };
            let begin = cmds
                .iter()
                .find(|c| c.opcode == native_metal_schema::CommandOpcode::BeginPass as u16)
                .unwrap();
            assert_eq!(begin.inline_args[3], vis_buf.gpu_va);
            assert_eq!(begin.inline_args[4], vis_buf.size_bytes);
            let vis_cmds: Vec<_> = cmds
                .iter()
                .filter(|c| c.opcode == native_metal_schema::CommandOpcode::SetVisibilityResult as u16)
                .collect();
            assert_eq!(vis_cmds.len(), 2);
            assert_eq!(vis_cmds[0].inline_args[..2], [2, 8]);
            assert_eq!(vis_cmds[1].inline_args[..2], [0, 0]);
        }
        nm_v2_batch_destroy(batch_oq);

        for r in [oq_scratch, vis_buf, rt] {
            assert_eq!(
                nm_v2_resource_destroy(dev, r.token_id, r.token_generation, r.token_kind, r.token_flags),
                NM_V2_OK
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_opengl_mode_viewport_and_depth_bias_flags_serialize_into_batch() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Texture2D as u16,
                256 * 256 * 4,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                256,
                256,
                256 * 4,
                0,
                &mut rt,
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.render_width = 256;
        rp.render_height = 256;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Sysmem as u32;
        rp.color_count = 1;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0, 0, 0, 0x3F80_0000],
        };

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            vs_instrlen: 1,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            fs_instrlen: 1,
            sample_count: 1,
            color_write_mask: 0xF,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            ..NmV2RenderPipelineDesc::default()
        };

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert!(!batch.is_null());
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);
        let ext2 = NmV2RenderPipelineExt2 {
            ext2_flags: native_metal_schema::ext2_flags::DEPTH_CLIP_NEG1_TO_1,
            ..NmV2RenderPipelineExt2::default()
        };
        assert_eq!(
            nm_v2_batch_bind_render_pipeline_full_ext2(
                batch,
                &pso,
                core::ptr::null(),
                core::ptr::null(),
                &ext2,
                0, 0, 0, 0, 0, 0, 0, 0,
                0,
            ),
            NM_V2_OK
        );

        let vp = NmV2ViewportScissorEntry {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 256.0,
            height: 256.0,
            znear: 0.0,
            zfar: 1.0,
            scissor_x: 0,
            scissor_y: 0,
            scissor_w: 256,
            scissor_h: 256,
            viewport_index: 0,
            flags: native_metal_schema::viewport_flags::DEPTH_CLIP_NEG1_TO_1,
        };
        assert_eq!(nm_v2_batch_set_viewports_scissors(batch, &vp, 1), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_set_depth_bias(
                batch,
                0.0,
                0.0,
                0.0,
                0,
                native_metal_schema::depth_bias_flags::APPLY_CLIP_MODE
                    | native_metal_schema::depth_bias_flags::DEPTH_CLIP_NEG1_TO_1
                    | native_metal_schema::depth_bias_flags::VP_XFORM_DISABLE,
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleList as u32, 0, 3, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);

        let frozen = {
            let b = unsafe { &*batch };
            let mut p = b.plan.lock().unwrap();
            let d = unsafe { &*dev };
            let mut inner = d.inner.lock().unwrap();
            let generation = inner.backend.address_space_generation();
            let taken = core::mem::replace(
                &mut *p,
                CommandPlan::new(0, BackendKind::XnuAdreno, 0, 0),
            );
            let DeviceInner { ref registry, ref mut cache, .. } = *inner;
            let frozen = taken.freeze_to_batch_inprocess(registry, cache, generation).expect("freeze");
            drop(inner);
            drop(p);
            frozen
        };
        let hdr = unsafe { &*(frozen.batch_bytes.as_ptr().cast::<native_metal_schema::NmCommandBatchHeader>()) };
        let cmds = unsafe {
            core::slice::from_raw_parts(
                frozen.batch_bytes.as_ptr().add(hdr.commands_offset as usize).cast::<native_metal_schema::NmCommandRecord>(),
                hdr.command_count as usize,
            )
        };
        let mut saw_vp_gl_flag = false;
        let mut saw_db_flags = false;
        let mut saw_ext2_gl_flag = false;
        for c in cmds {
            if c.opcode == native_metal_schema::CommandOpcode::SetViewportScissor as u16 {
                let off = hdr.payload_offset as usize + c.payload_offset as usize;
                let pl = unsafe { &*(frozen.batch_bytes.as_ptr().add(off).cast::<native_metal_schema::NmViewportScissorPayload>()) };
                assert_eq!(pl.flags, native_metal_schema::viewport_flags::DEPTH_CLIP_NEG1_TO_1);
                saw_vp_gl_flag = true;
            } else if c.opcode == native_metal_schema::CommandOpcode::SetDepthBias as u16 {
                let f = (c.inline_args[2] & 0xFFFF_FFFF) as u32;
                assert_ne!(f & native_metal_schema::depth_bias_flags::DEPTH_CLIP_NEG1_TO_1, 0);
                assert_ne!(f & native_metal_schema::depth_bias_flags::VP_XFORM_DISABLE, 0);
                saw_db_flags = true;
            } else if c.opcode == native_metal_schema::CommandOpcode::BindRenderPipeline as u16 {
                let ext2_off = hdr.payload_offset as usize
                    + c.payload_offset as usize
                    + core::mem::size_of::<native_metal_schema::NmRenderPipelinePayload>()
                    + core::mem::size_of::<native_metal_schema::NmRenderPipelineMrtExtPayload>()
                    + core::mem::size_of::<native_metal_schema::NmRenderPipelineLinkageExtPayload>();
                if (c.payload_bytes as usize)
                    >= core::mem::size_of::<native_metal_schema::NmRenderPipelinePayload>()
                        + core::mem::size_of::<native_metal_schema::NmRenderPipelineMrtExtPayload>()
                        + core::mem::size_of::<native_metal_schema::NmRenderPipelineLinkageExtPayload>()
                        + core::mem::size_of::<native_metal_schema::NmRenderPipelineExt2Payload>()
                {
                    let ext2 = unsafe { &*(frozen.batch_bytes.as_ptr().add(ext2_off).cast::<native_metal_schema::NmRenderPipelineExt2Payload>()) };
                    assert_ne!(ext2.ext2_flags & native_metal_schema::ext2_flags::DEPTH_CLIP_NEG1_TO_1, 0);
                    saw_ext2_gl_flag = true;
                }
            }
        }
        assert!(saw_vp_gl_flag && saw_db_flags && saw_ext2_gl_flag);

        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch);
        for r in [fs, vs, rt] {
            assert_eq!(nm_v2_resource_destroy(dev, r.token_id, r.token_generation, r.token_kind, r.token_flags), NM_V2_OK);
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn gles_line_loop_and_triangle_fan_emit() {
        assert_eq!(map_prim_type(5), Some(PrimitiveType::LineLoop));
        assert_eq!(map_prim_type(6), Some(PrimitiveType::TriangleFan));
        assert_eq!(map_prim_type(7), Some(PrimitiveType::PatchTriangle));
        assert_eq!(map_prim_type(9), None);

        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        let mut rt = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::Texture2D as u16, 1280 * 720 * 4, 4096,
                PixelFormat::Bgra8Unorm as u16, 1280, 720, 1280 * 4, 0, &mut rt
            ),
            NM_V2_OK
        );
        let mut vs = NmV2ResourceInfo::default();
        let mut fs = NmV2ResourceInfo::default();
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut vs), NM_V2_OK);
        assert_eq!(nm_v2_resource_alloc(dev, ResourceKind::ShaderBinary as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut fs), NM_V2_OK);

        let mut rp = NmV2RenderPassDesc::default();
        rp.color_count = 1;
        rp.render_width = 1280;
        rp.render_height = 720;
        rp.sample_count = 1;
        rp.render_mode = RenderMode::Sysmem as u32;
        rp.colors[0] = NmV2RenderAttachmentDesc {
            token_id: rt.token_id,
            token_generation: rt.token_generation,
            token_kind: rt.token_kind,
            token_flags: rt.token_flags,
            load_action: LoadAction::Clear as u32,
            store_action: StoreAction::Store as u32,
            clear_value: [0, 0, 0, 0x3F80_0000],
        };

        let pso = NmV2RenderPipelineDesc {
            vs_token_id: vs.token_id,
            vs_token_generation: vs.token_generation,
            vs_token_kind: vs.token_kind,
            vs_token_flags: vs.token_flags,
            vs_instrlen: 8,
            vs_constlen_vec4s: 2,
            vs_full_regs: 4,
            fs_token_id: fs.token_id,
            fs_token_generation: fs.token_generation,
            fs_token_kind: fs.token_kind,
            fs_token_flags: fs.token_flags,
            fs_instrlen: 6,
            fs_constlen_vec4s: 2,
            fs_full_regs: 4,
            vpc_stride: 8,
            psize_loc: 255,
            vs_out_count: 1,
            vfd_instance_regid: 0xFC,
            sample_count: 1,
            color_write_mask: 0xF,
            mrt0_format: PixelFormat::Bgra8Unorm as u32,
            ..NmV2RenderPipelineDesc::default()
        };

        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(nm_v2_batch_begin_render_pass(batch, &rp), NM_V2_OK);
        assert_eq!(nm_v2_batch_bind_render_pipeline(batch, &pso), NM_V2_OK);
        assert_eq!(nm_v2_batch_set_viewport_scissor(batch, 0.0, 720.0, 1280.0, -720.0, 0.0, 1.0, 0, 0, 1280, 720, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::TriangleFan as u32, 0, 4, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_draw_primitives(batch, PrimitiveType::LineLoop as u32, 0, 4, 1, 0), NM_V2_OK);
        assert_eq!(nm_v2_batch_end_render_pass(batch), NM_V2_OK);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch);

        for r in [fs, vs, rt] {
            assert_eq!(nm_v2_resource_destroy(dev, r.token_id, r.token_generation, r.token_kind, r.token_flags), NM_V2_OK);
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_vsc_bo_commit_pin_deferred_free_and_size_override() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(parse_vsc_bo_bytes(None), 8 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("")), 8 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("0")), 8 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("4")), 8 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("8")), 8 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("12")), 8 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("16")), 16 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("32")), 32 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("64")), 64 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("128")), 64 * MIB);
        assert_eq!(parse_vsc_bo_bytes(Some("invalid")), 8 * MIB);

        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let mut info = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut info),
            NM_V2_OK
        );
        let tok = NmResourceToken {
            id: info.token_id,
            generation: info.token_generation,
            kind: info.token_kind,
            flags: info.token_flags,
        };
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.vsc_bo = Some((1, tok, info.gpu_va, 8 * 1024 * 1024));
            g.vsc_commit_pins = 1;
        }

        // 1. Pinned vsc_bo MUST NOT be freed by purge_pools while a Phase-2 commit holds a pin.
        assert_eq!(nm_v2_device_purge_pools(dev), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(g.vsc_bo.is_some(), "pinned VSC BO must survive purge_pools");
            assert!(g.backend.bo_descriptor(tok).is_some());
        }

        // 2. Simulate as_gen bump replacing vsc_bo while vsc_commit_pins == 1: old BO must stay
        //    deferred & mapped until vsc_commit_pins drops to 0, and sweep reports retry_ms >= 100.
        let mut info2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut info2),
            NM_V2_OK
        );
        let old_vsc_tok = NmResourceToken {
            id: info2.token_id,
            generation: info2.token_generation,
            kind: info2.token_kind,
            flags: info2.token_flags,
        };
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.queue_vsc_bo_free(old_vsc_tok);
            g.retry_pending_bo_frees();
            g.drain_pending_vsc_bo_frees();
            assert_eq!(g.pending_vsc_bo_frees.len(), 1);
            assert!(g.backend.bo_descriptor(old_vsc_tok).is_some());
        }
        let mut retry_ms = 0u64;
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert!(retry_ms >= 100, "pending_vsc_bo_frees must request sweep retry while pinned");

        // 3. Releasing pin drains pending_vsc_bo_frees and lets purge_pools release g.vsc_bo.
        {
            let d = unsafe { &*dev };
            let mut g = d.inner.lock().unwrap();
            g.vsc_commit_pins = 0;
            g.drain_pending_vsc_bo_frees();
            assert!(g.pending_vsc_bo_frees.is_empty());
            assert!(g.backend.bo_descriptor(old_vsc_tok).is_none());
        }
        assert_eq!(nm_v2_device_purge_pools(dev), NM_V2_OK);
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert!(g.vsc_bo.is_none(), "unpinned VSC BO must release on purge_pools");
        }

        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn heap_ubwc_alloc_inits_flags_when_unaliased_and_preserves_live_overlap() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let u = metal_plan::compute_ubwc4_layout(128, 128, PixelFormat::Bgra8Unorm as u16, 1, 1, 1)
            .unwrap();
        let heap_bytes = u.total_bo_bytes * 2 + 65536;
        let mut heap = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::Heap as u16,
                heap_bytes,
                4096,
                0,
                0,
                0,
                0,
                0,
                &mut heap,
            ),
            NM_V2_OK
        );
        assert!(!heap.cpu_ptr.is_null());
        let flag_len = u.flag_total_bytes as usize;
        assert!(flag_len > 0);

        // 1. Fresh non-overlapping UBWC_4 heap allocation initializes its UBWC flag plane to 0xFF.
        let mut tex1 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev,
                heap.token_id,
                heap.token_generation,
                heap.token_kind,
                heap.token_flags,
                ResourceKind::Texture2D as u16,
                0,
                u.total_bo_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                128,
                128,
                u.pixel_pitch,
                &mut tex1,
            ),
            NM_V2_OK
        );
        assert!(!tex1.cpu_ptr.is_null());
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let r1 = g
                .registry
                .get_live(token_from_raw(
                    tex1.token_id,
                    tex1.token_generation,
                    tex1.token_kind,
                    tex1.token_flags,
                ))
                .unwrap();
            assert!(
                r1.needs_ubwc_flag_init,
                "fresh heap UBWC_4 allocation must arm GPU-timeline lazy flag init"
            );
        }

        // 2. Overlapping placement-heap allocation while tex1 is STILL live must NOT overwrite tex1's bytes.
        unsafe {
            core::ptr::write_bytes(tex1.cpu_ptr.cast::<u8>(), 0x5A, flag_len);
        }
        let mut tex2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev,
                heap.token_id,
                heap.token_generation,
                heap.token_kind,
                heap.token_flags,
                ResourceKind::Texture2D as u16,
                0,
                u.total_bo_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                128,
                128,
                u.pixel_pitch,
                &mut tex2,
            ),
            NM_V2_OK
        );
        let f2 = unsafe { core::slice::from_raw_parts(tex2.cpu_ptr.cast::<u8>(), flag_len) };
        assert!(
            f2.iter().all(|&b| b == 0x5A),
            "overlapping live heap UBWC_4 allocation must not clobber live alias bytes"
        );

        // 3. After destroying both overlapping resources, reusing offset 0 re-inits flags to 0xFF.
        assert_eq!(
            nm_v2_resource_destroy(dev, tex1.token_id, tex1.token_generation, tex1.token_kind, tex1.token_flags),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(dev, tex2.token_id, tex2.token_generation, tex2.token_kind, tex2.token_flags),
            NM_V2_OK
        );
        let mut tex3 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_in_heap(
                dev,
                heap.token_id,
                heap.token_generation,
                heap.token_kind,
                heap.token_flags,
                ResourceKind::Texture2D as u16,
                0,
                u.total_bo_bytes,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                128,
                128,
                u.pixel_pitch,
                &mut tex3,
            ),
            NM_V2_OK
        );
        let f3 = unsafe { core::slice::from_raw_parts(tex3.cpu_ptr.cast::<u8>(), flag_len) };
        assert!(
            f3.iter().all(|&b| b == 0x5A),
            "heap UBWC_4 re-allocation must defer flag init to GPU timeline without CPU memset race"
        );
        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            let r3 = g
                .registry
                .get_live(token_from_raw(
                    tex3.token_id,
                    tex3.token_generation,
                    tex3.token_kind,
                    tex3.token_flags,
                ))
                .unwrap();
            assert!(
                r3.needs_ubwc_flag_init,
                "re-allocated heap UBWC_4 resource must re-arm GPU-timeline lazy flag init"
            );
        }

        assert_eq!(
            nm_v2_resource_destroy(dev, tex3.token_id, tex3.token_generation, tex3.token_kind, tex3.token_flags),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_destroy(dev, heap.token_id, heap.token_generation, heap.token_kind, heap.token_flags),
            NM_V2_OK
        );
        unsafe { nm_v2_device_destroy(dev) };
    }

    fn cpu_write_test_buffer(dev: *mut NmV2Device) -> NmResourceToken {
        let kind = ResourceKind::Buffer as u16;
        let mut buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, kind, 4096, 4096, 0, 4096, 1, 4096, 0, &mut buf),
            NM_V2_OK
        );
        token_from_raw(buf.token_id, buf.token_generation, buf.token_kind, buf.token_flags)
    }

    fn cpu_write_test_view(dev: *mut NmV2Device, root: NmResourceToken) -> NmResourceToken {
        let mut info = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev, root.id, root.generation, root.kind, root.flags, root.kind,
                512, 1024, 0, 1024, 1, 1024, &mut info,
            ),
            NM_V2_OK
        );
        token_from_raw(info.token_id, info.token_generation, info.token_kind, info.token_flags)
    }

    #[test]
    fn pending_cpu_writes_coalesce_ranges_and_full_writes() {
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let buf = cpu_write_test_buffer(dev);
        let other = cpu_write_test_buffer(dev);
        let mark_range = |t: NmResourceToken, off, len| {
            assert_eq!(
                unsafe {
                    nm_v2_resource_mark_cpu_written_range(
                        dev, t.id, t.generation, t.kind, t.flags, off, len,
                    )
                },
                NM_V2_OK
            );
        };
        let d = unsafe { &*dev };
        let mut g = d.inner.lock().unwrap();
        for _ in 0..4096 {
            mark_range(buf, 128, 128);
            mark_range(buf, 64, 96);
            mark_range(buf, 1024, 32);
        }
        assert_eq!(d.pending.lock().unwrap().writes.len(), 1);
        d.drain_pending_cpu_writes(&mut g);
        assert_eq!(g.root_dirty_byte_range[&buf.id], Some((64, 1056)));

        mark_range(buf, 16, 32);
        for _ in 0..4096 {
            assert_eq!(
                nm_v2_resource_mark_cpu_written(dev, buf.id, buf.generation, buf.kind, buf.flags),
                NM_V2_OK
            );
        }
        mark_range(buf, 2048, 64);
        assert_eq!(d.pending.lock().unwrap().writes.len(), 1);
        d.drain_pending_cpu_writes(&mut g);
        assert_eq!(g.root_dirty_byte_range[&buf.id], None);

        // Holding inner forces a deferred destroy between writes to different tokens.
        mark_range(buf, 0, 32);
        assert_eq!(
            nm_v2_resource_destroy(dev, buf.id, buf.generation, buf.kind, buf.flags),
            NM_V2_OK
        );
        mark_range(other, 64, 32);
        mark_range(other, u64::MAX, 0);
        d.drain_pending_destroys(&mut g, false, None);
        mark_range(buf, 32, 32);
        d.drain_pending_cpu_writes(&mut g);
        assert!(!g.root_cpu_write_gen.contains_key(&buf.id));
        assert!(!g.root_dirty_byte_range.contains_key(&buf.id));
        assert_eq!(g.cache.owner(buf), metal_plan::CacheOwner::Clean);
        assert_eq!(g.root_dirty_byte_range[&other.id], Some((64, 96)));

        mark_range(other, u64::MAX, 1);
        d.drain_pending_cpu_writes(&mut g);
        assert_eq!(g.root_dirty_byte_range[&other.id], None);
        drop(g);
        assert_eq!(
            nm_v2_resource_destroy(dev, other.id, other.generation, other.kind, other.flags),
            NM_V2_OK
        );
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn unlocked_clean_preserves_newer_high_water_write() {
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let bufs: Vec<_> = (0..=PENDING_CPU_WRITES_HIGH_WATER)
            .map(|_| cpu_write_test_buffer(dev))
            .collect();
        let d = unsafe { &*dev };
        let root = bufs[0];
        for managed in [true, false] {
            let mut g = d.inner.lock().unwrap();
            assert_eq!(d.enqueue_cpu_writes([root], Some((64, 128))), NM_V2_OK);
            d.drain_pending_cpu_writes(&mut g);
            let snapshot = g.root_cpu_write_gen[&root.id];
            drop(g);

            // The 257th token drains the second write before the first clean finishes.
            assert_eq!(d.enqueue_cpu_writes(bufs.iter().copied(), Some((2048, 2112))), NM_V2_OK);
            let mut g = d.inner.lock().unwrap();
            assert_ne!(g.root_cpu_write_gen[&root.id], snapshot);
            g.finish_cpu_clean(root.id, snapshot, managed);
            assert!(!g.root_cleaned_cpu_gen.contains_key(&root.id));
            assert_eq!(d.enqueue_cpu_writes([root], Some((512, 576))), NM_V2_OK);
            d.drain_pending_cpu_writes(&mut g);
            assert_eq!(g.root_dirty_byte_range[&root.id], Some((64, 2112)));
            let current = g.root_cpu_write_gen[&root.id];
            g.finish_cpu_clean(root.id, current, managed);
            assert!(!g.root_dirty_byte_range.contains_key(&root.id));
            assert_eq!(g.root_cleaned_cpu_gen.get(&root.id).copied(), managed.then_some(current));
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn contended_cpu_write_overflow_is_bounded_and_nonblocking() {
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let bufs: Vec<_> = (0..2 * PENDING_CPU_WRITES_HIGH_WATER + 1)
            .map(|_| cpu_write_test_buffer(dev))
            .collect();
        let view = cpu_write_test_view(dev, bufs[0]);
        let dead = cpu_write_test_buffer(dev);
        assert_eq!(nm_v2_resource_destroy(dev, dead.id, dead.generation, dead.kind, dead.flags), NM_V2_OK);
        let d = unsafe { &*dev };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let mut g = d.inner.lock().unwrap();
            let first = bufs[0];
            g.root_cleaned_cpu_gen.insert(first.id, 0);
            let limit = PENDING_CPU_WRITES_HIGH_WATER;
            assert_eq!(d.enqueue_cpu_writes(bufs[..limit].iter().copied(), Some((8, 16))), NM_V2_OK);
            let capacity = d.pending.lock().unwrap().writes.capacity();
            let rest = &bufs[limit..];
            scope.spawn(move || {
                let rc = d.enqueue_cpu_writes(rest.iter().copied(), Some((32, 64)));
                let _ = tx.send(rc);
            });
            assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(NM_V2_OK));
            assert_eq!(d.enqueue_cpu_writes([view, dead], Some((128, 192))), NM_V2_OK);
            {
                let pending = d.pending.lock().unwrap();
                assert!(pending.overflow_all_dirty);
                assert!(pending.writes.is_empty());
                assert!(pending.writes.capacity() <= capacity);
            }
            d.drain_pending_cpu_writes(&mut g);
            assert!(!d.pending.lock().unwrap().overflow_all_dirty);
            assert!(!d.has_pending_cpu_writes.load(Ordering::Acquire));
            assert_eq!(g.cache.owner(view), metal_plan::CacheOwner::CpuDirty);
            assert_eq!(g.cache.owner(dead), metal_plan::CacheOwner::Clean);
            assert_eq!(g.root_cpu_write_gen.len(), bufs.len());
            assert_eq!(g.root_dirty_byte_range.len(), bufs.len());
            for buf in &bufs {
                assert_eq!(g.cache.owner(*buf), metal_plan::CacheOwner::CpuDirty);
                assert_eq!(g.root_cpu_write_gen[&buf.id], 1);
                assert_eq!(g.root_dirty_byte_range[&buf.id], None);
                assert!(!g.root_cleaned_cpu_gen.contains_key(&buf.id));
            }
            g.finish_cpu_clean(first.id, 1, true);
            assert_eq!(d.enqueue_cpu_writes([first], Some((32, 64))), NM_V2_OK);
            d.drain_pending_cpu_writes(&mut g);
            assert_eq!(g.root_dirty_byte_range[&first.id], Some((32, 64)));
        });
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn cpu_write_overflow_preserves_gpu_invalidation_and_cpu_clean() {
        let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
        mock.params_flags &= !backend_xnu_adreno::abi::params_flags::OWNED_COHERENT;
        let dev = device_create_with_backend(XnuAdrenoBackend::new(mock, 1).unwrap());
        let d = unsafe { &*dev };
        let unrelated = cpu_write_test_buffer(dev);
        let view = cpu_write_test_view(dev, unrelated);
        let written: Vec<_> = (0..=PENDING_CPU_WRITES_HIGH_WATER)
            .map(|_| cpu_write_test_buffer(dev))
            .collect();
        let src = written[PENDING_CPU_WRITES_HIGH_WATER];
        let dst = written[0];
        {
            let mut g = d.inner.lock().unwrap();
            // The final write overflows the queue. Only src was actually CPU-written
            // among these GPU-dirty tokens, but the drain can no longer tell which.
            for tok in [unrelated, view, src] {
                g.cache.mark_gpu_written(tok);
            }
            assert_eq!(d.enqueue_cpu_writes(written.iter().copied(), Some((8, 16))), NM_V2_OK);
            assert!(d.pending.lock().unwrap().overflow_all_dirty);
            d.drain_pending_cpu_writes(&mut g);
            for tok in [unrelated, view, src] {
                assert_eq!(g.cache.owner(tok), metal_plan::CacheOwner::GpuDirty);
            }
            assert_eq!(g.cache.owner(dst), metal_plan::CacheOwner::CpuDirty);
            assert_eq!(g.root_cpu_write_gen[&src.id], 1);
            assert_eq!(g.root_dirty_byte_range[&src.id], None);
        }

        let dirty = |t: NmResourceToken| {
            nm_v2_resource_is_self_gpu_dirty(dev, t.id, t.generation, t.kind, t.flags)
        };
        assert_eq!((dirty(unrelated), dirty(view)), (1, 1));
        assert_eq!(
            nm_v2_resource_prepare_cpu_read(dev, view.id, view.generation, view.kind, view.flags),
            NM_V2_OK
        );
        assert_eq!((dirty(unrelated), dirty(view)), (0, 0));
        {
            let g = d.inner.lock().unwrap();
            assert_eq!(g.telemetry.cache_invalidate_calls, 1);
            assert_eq!(g.cache.owner(unrelated), metal_plan::CacheOwner::CpuDirty);
        }

        // Cleaning src for a GPU read must leave its independent CPU invalidation pending.
        let mut batch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_copy_buffer(
                batch, src.id, src.generation, src.kind, src.flags, 0,
                dst.id, dst.generation, dst.kind, dst.flags, 0, 64,
            ),
            NM_V2_OK
        );
        let mut fence = 0;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000_000), NM_V2_OK);
        nm_v2_batch_destroy(batch);
        assert_eq!(dirty(src), 1);
        {
            let g = d.inner.lock().unwrap();
            assert_eq!(g.telemetry.cache_clean_calls, 2);
            assert!(!g.root_dirty_byte_range.contains_key(&src.id));
            assert!(!g.root_dirty_byte_range.contains_key(&dst.id));
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn pending_cpu_writes_bound_large_batches_without_losing_tokens() {
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let kind = ResourceKind::Buffer as u16;
        let mut bufs = vec![NmV2ResourceInfo::default(); 2 * PENDING_CPU_WRITES_HIGH_WATER + 1];
        for buf in &mut bufs {
            assert_eq!(
                nm_v2_resource_alloc(dev, kind, 4096, 4096, 0, 4096, 1, 4096, 0, buf),
                NM_V2_OK
            );
        }
        let mark_batch = |infos: &[NmV2ResourceInfo]| {
            assert_eq!(
                unsafe { nm_v2_resources_mark_cpu_written_batch(dev, infos.as_ptr(), infos.len()) },
                NM_V2_OK
            );
        };
        let d = unsafe { &*dev };
        mark_batch(&vec![bufs[0]; 8192]);
        {
            let pending = &d.pending.lock().unwrap().writes;
            assert_eq!(pending.len(), 1);
            assert!(pending.capacity() <= PENDING_CPU_WRITES_HIGH_WATER);
        }
        mark_batch(&bufs);
        assert!(d.pending.lock().unwrap().writes.len() <= PENDING_CPU_WRITES_HIGH_WATER);
        let mut g = d.inner.lock().unwrap();
        d.drain_pending_cpu_writes(&mut g);
        assert_eq!(d.pending.lock().unwrap().writes.capacity(), 0);
        for buf in &bufs {
            assert_eq!(g.root_dirty_byte_range[&buf.token_id], None);
        }
        drop(g);
        for buf in bufs {
            assert_eq!(
                nm_v2_resource_destroy(dev, buf.token_id, buf.token_generation, kind, buf.token_flags),
                NM_V2_OK
            );
        }
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn late_cpu_write_after_deferred_view_destroy_preserves_gpu_dirty_root() {
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let root = cpu_write_test_buffer(dev);
        let view = cpu_write_test_view(dev, root);
        let d = unsafe { &*dev };
        let mut g = d.inner.lock().unwrap();
        g.cache.mark_gpu_written(root);
        assert_eq!(nm_v2_resource_destroy(dev, view.id, view.generation, view.kind, view.flags), NM_V2_OK);
        assert_eq!(d.pending.lock().unwrap().destroys, [view]);
        assert_eq!(
            nm_v2_resource_mark_cpu_written(dev, view.id, view.generation, view.kind, view.flags),
            NM_V2_OK
        );
        d.drain_pending_destroys(&mut g, false, None);
        assert!(g.registry.get_live(view).is_err());
        assert!(g.registry.get_live(root).is_ok());
        assert_eq!(g.cache.owner(root), metal_plan::CacheOwner::GpuDirty);
        assert_eq!(g.cache.owner(view), metal_plan::CacheOwner::Clean);
        assert!(g.root_cpu_write_gen.is_empty());
        assert!(g.root_dirty_byte_range.is_empty());
        assert!(!g.view_to_root.contains_key(&view.id));
        assert!(d.pending.lock().unwrap().writes.is_empty());
        drop(g);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn deferred_destroy_cannot_resurrect_cpu_write_metadata() {
        let mut dev = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let root = cpu_write_test_buffer(dev);
        let view = cpu_write_test_view(dev, root);
        let sibling = cpu_write_test_view(dev, root);
        let mark = |t: NmResourceToken| {
            assert_eq!(
                nm_v2_resource_mark_cpu_written(dev, t.id, t.generation, t.kind, t.flags),
                NM_V2_OK
            );
        };
        let destroy = |t: NmResourceToken| {
            assert_eq!(
                nm_v2_resource_destroy(dev, t.id, t.generation, t.kind, t.flags),
                NM_V2_OK
            );
        };

        // Holding inner forces destroy down the contended try_lock path.
        let d = unsafe { &*dev };
        let mut g = d.inner.lock().unwrap();
        mark(NmResourceToken {
            generation: view.generation.wrapping_add(1),
            ..view
        });
        assert_eq!(
            unsafe {
                nm_v2_resource_mark_cpu_written_range(
                    dev, view.id, view.generation, view.kind, view.flags, 64, 128,
                )
            },
            NM_V2_OK
        );
        destroy(view);
        assert_eq!(d.pending.lock().unwrap().destroys, [view]);
        mark(view); // This late full write must not widen the earlier valid range.
        d.drain_pending_destroys(&mut g, false, None);
        d.drain_pending_cpu_writes(&mut g);
        assert!(!g.root_cpu_write_gen.contains_key(&view.id));
        assert!(!g.root_dirty_byte_range.contains_key(&view.id));
        assert_eq!(g.cache.owner(view), metal_plan::CacheOwner::Clean);
        // Only the valid write survives on the live root, at its root-relative offset.
        assert_eq!(g.root_cpu_write_gen[&root.id], 1);
        assert_eq!(g.root_dirty_byte_range[&root.id], Some((576, 704)));

        mark(root);
        destroy(root);
        d.drain_pending_destroys(&mut g, false, None);
        assert!(g.registry.get_live(root).is_err());
        assert!(g.registry.get_live(sibling).is_ok());
        // Late notifications include a still-registered view whose root is gone.
        for tok in [view, root, sibling] {
            mark(tok);
        }
        d.drain_pending_cpu_writes(&mut g);
        assert!(g.root_cpu_write_gen.is_empty());
        assert!(g.root_dirty_byte_range.is_empty());
        for tok in [view, root, sibling] {
            assert_eq!(g.cache.owner(tok), metal_plan::CacheOwner::Clean);
        }
        drop(g);
        destroy(sibling);
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_cd88bp_lock_split_batch_pools_pending_destroys_and_pin_disarm() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        let dev_addr = dev as usize;

        // 1. Allocate 8 buffers + 4 sub-views for non-blocking contended destroy verification.
        let mut bufs = [NmV2ResourceInfo::default(); 8];
        for b in &mut bufs {
            assert_eq!(
                nm_v2_resource_alloc(
                    dev,
                    ResourceKind::Buffer as u16,
                    4096,
                    4096,
                    0,
                    4096,
                    1,
                    4096,
                    0,
                    b,
                ),
                NM_V2_OK
            );
        }
        let mut views = [NmV2ResourceInfo::default(); 4];
        for (i, v) in views.iter_mut().enumerate() {
            assert_eq!(
                nm_v2_resource_create_view(
                    dev,
                    bufs[i].token_id,
                    bufs[i].token_generation,
                    bufs[i].token_kind,
                    bufs[i].token_flags,
                    ResourceKind::Buffer as u16,
                    0,
                    2048,
                    0,
                    2048,
                    1,
                    2048,
                    v,
                ),
                NM_V2_OK
            );
        }
        let mut stats_before = NmV2MemoryStats::default();
        assert_eq!(nm_v2_device_memory_stats(dev, &mut stats_before), NM_V2_OK);
        assert_eq!(stats_before.active_resources, 12);

        // 2. Hold `d.inner` on the main thread while a worker thread runs `nm_v2_batch_create`
        //    (must NOT touch `d.inner`!) AND `nm_v2_resource_destroy` on all 12 tokens (must NOT
        //    block on `d.inner`, instead enqueuing into `pending_destroys`!).
        let buf_toks: Vec<(u64, u32, u16, u16)> = bufs
            .iter()
            .map(|r| (r.token_id, r.token_generation, r.token_kind, r.token_flags))
            .collect();
        let view_toks: Vec<(u64, u32, u16, u16)> = views
            .iter()
            .map(|r| (r.token_id, r.token_generation, r.token_kind, r.token_flags))
            .collect();
        {
            let d = unsafe { &*dev };
            let _held = d.inner.lock().unwrap();
            let handle = std::thread::spawn(move || {
                let pdev = dev_addr as *mut NmV2Device;
                let mut b: *mut NmV2CommandBatch = core::ptr::null_mut();
                assert_eq!(nm_v2_batch_create(pdev, &mut b), NM_V2_OK);
                assert!(!b.is_null());
                nm_v2_batch_destroy(b);
                for (id, tgen, kind, flags) in view_toks {
                    assert_eq!(nm_v2_resource_destroy(pdev, id, tgen, kind, flags), NM_V2_OK);
                }
                for (id, tgen, kind, flags) in buf_toks {
                    assert_eq!(nm_v2_resource_destroy(pdev, id, tgen, kind, flags), NM_V2_OK);
                }
            });
            handle.join().expect("worker must complete while d.inner is held");
            assert!(d.has_pending_destroys.load(Ordering::Acquire));
            assert_eq!(d.pending.lock().unwrap().destroys.len(), 12);
        }

        // 3. `nm_v2_device_memory_stats` drains `pending_destroys` atomically in one batch.
        let mut stats_after = NmV2MemoryStats::default();
        assert_eq!(nm_v2_device_memory_stats(dev, &mut stats_after), NM_V2_OK);
        assert_eq!(stats_after.active_resources, 0);
        {
            let d = unsafe { &*dev };
            assert!(!d.has_pending_destroys.load(Ordering::Acquire));
            assert!(d.pending.lock().unwrap().destroys.is_empty());
        }

        // 4. Commit a batch with a queued pending destroy, verify Phase 1/3 drains it,
        //    `empty_for_retired` leaves zero heap capacity in `b.plan`, `lease_set_pool` recycles
        //    into `d.pools`, and commit pins return to 0!
        let mut live_buf = NmV2ResourceInfo::default();
        let mut drop_buf = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut live_buf),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(dev, ResourceKind::Buffer as u16, 4096, 4096, 0, 4096, 1, 4096, 0, &mut drop_buf),
            NM_V2_OK
        );
        let drop_tok = (
            drop_buf.token_id,
            drop_buf.token_generation,
            drop_buf.token_kind,
            drop_buf.token_flags,
        );
        {
            let d = unsafe { &*dev };
            let _held = d.inner.lock().unwrap();
            let handle = std::thread::spawn(move || {
                let pdev = dev_addr as *mut NmV2Device;
                assert_eq!(
                    nm_v2_resource_destroy(pdev, drop_tok.0, drop_tok.1, drop_tok.2, drop_tok.3),
                    NM_V2_OK
                );
            });
            handle.join().unwrap();
        }
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_fill_buffer(
                batch,
                live_buf.token_id,
                live_buf.token_generation,
                live_buf.token_kind,
                live_buf.token_flags,
                0,
                64,
                0x11223344,
            ),
            NM_V2_OK
        );
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut fence), NM_V2_OK);
        // Verify replacement shell in `batch` allocated zero ops heap capacity.
        {
            let b = unsafe { &*batch };
            let p = b.plan.lock().unwrap();
            assert_eq!(p.ops_capacity(), 0);
        }
        assert_eq!(nm_v2_wait_fence(dev, fence, 1_000_000_000), NM_V2_OK);
        // Verify `retired_fence` atomic fast-path was updated on retire so repeat waits skip `d.inner`!
        {
            let d = unsafe { &*dev };
            assert!(d.retired_fence.load(Ordering::Acquire) >= fence);
            let _held = d.inner.lock().unwrap();
            let handle = std::thread::spawn(move || {
                let pdev = dev_addr as *mut NmV2Device;
                assert_eq!(nm_v2_wait_fence(pdev, fence, 1_000_000_000), NM_V2_OK);
            });
            handle.join().expect("wait_fence on already-retired fence must not block on d.inner");
        }
        nm_v2_batch_destroy(batch);

        {
            let d = unsafe { &*dev };
            let g = d.inner.lock().unwrap();
            assert_eq!(g.lrz_commit_pins, 0);
            assert_eq!(g.vsc_commit_pins, 0);
            assert!(!d.has_pending_destroys.load(Ordering::Acquire));
            let bp = d.pools.lock().unwrap();
            assert!(!bp.plan_pool.is_empty());
            assert!(!bp.wire_buf_pool.is_empty());
            assert!(!bp.prepared_vecs_pool.is_empty());
            assert!(!bp.lease_set_pool.is_empty());
        }
        assert_eq!(
            nm_v2_resource_destroy(dev, live_buf.token_id, live_buf.token_generation, live_buf.token_kind, live_buf.token_flags),
            NM_V2_OK
        );
        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn test_cd88bu_empty_batch_elision_and_scoped_sync_ffi() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);

        // 1. First empty batch allocates fence 1 (last_submitted_fence == 0 cannot elide).
        let mut b0: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b0), NM_V2_OK);
        let mut f0 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b0, &mut f0), NM_V2_OK);
        assert_eq!(f0, 1);
        nm_v2_batch_destroy(b0);

        let mut snap = NmV2TelemetrySnapshot::default();
        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.submit_count, 1);

        // 2. Subsequent empty batch elides kernel submit and reuses fence 1 cleanly!
        let mut b1: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b1), NM_V2_OK);
        let mut f1 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b1, &mut f1), NM_V2_OK);
        assert_eq!(f1, f0, "empty batch after real submit must reuse last_submitted_fence");
        assert_eq!(nm_v2_wait_fence(dev, f1, 1_000_000_000), NM_V2_OK);
        nm_v2_batch_destroy(b1);

        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.submit_count, 1, "elided empty batch must not increment kernel submit_count");

        // 3. Non-empty batch with scoped fence + scoped barrier submits fence 2.
        let mut b2: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b2), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_fence_sync_scoped(
                b2,
                1,
                native_metal_schema::stage_mask::COMPUTE,
                native_metal_schema::stage_mask::COMPUTE,
                1 | 2 | 128,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_batch_barrier_scoped(
                b2,
                1,
                1,
                native_metal_schema::stage_mask::VERTEX,
                native_metal_schema::stage_mask::FRAGMENT,
                4,
            ),
            NM_V2_OK
        );
        let mut f2 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b2, &mut f2), NM_V2_OK);
        assert_eq!(f2, 2);
        assert_eq!(nm_v2_wait_fence(dev, f2, 1_000_000_000), NM_V2_OK);
        nm_v2_batch_destroy(b2);

        // 4. Another empty batch after fence 2 reuses fence 2.
        let mut b3: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut b3), NM_V2_OK);
        let mut f3 = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, b3, &mut f3), NM_V2_OK);
        assert_eq!(f3, 2);
        nm_v2_batch_destroy(b3);

        assert_eq!(nm_v2_device_get_telemetry(dev, &mut snap), NM_V2_OK);
        assert_eq!(snap.submit_count, 2);

        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn wait_spin_budget_timeout_and_status_page_guards() {
        use backend_xnu_adreno::abi::status_page::{FLAG_IRQ_RETIRE, FLAG_POISONED};

        assert_eq!(parse_wait_spin_budget_ns(None), 15_000);
        assert_eq!(parse_wait_spin_budget_ns(Some("0")), 0);
        assert_eq!(parse_wait_spin_budget_ns(Some(" 120 ")), 120_000);
        assert_eq!(parse_wait_spin_budget_ns(Some("9999")), 500_000);
        assert_eq!(parse_wait_spin_budget_ns(Some("not-a-number")), 15_000);

        assert_eq!(remaining_timeout_after_spin(100_000, 45_000), 55_000);
        assert_eq!(remaining_timeout_after_spin(30_000, 50_000), 1);
        assert_eq!(remaining_timeout_after_spin(1, 1), 1);
        assert_eq!(remaining_timeout_after_spin(0, 50_000), 0);

        // Guard (a): require FLAG_IRQ_RETIRE set and FLAG_POISONED clear.
        assert!(!status_page_can_spin(0, 10, 10));
        assert!(!status_page_can_spin(FLAG_IRQ_RETIRE | FLAG_POISONED, 10, 10));
        assert!(status_page_can_spin(FLAG_IRQ_RETIRE, 10, 10));

        // Guard (b): require (submitted.wrapping_sub(fence) as i32) >= 0 (wraparound-safe).
        assert!(!status_page_can_spin(FLAG_IRQ_RETIRE, 9, 10));
        assert!(status_page_can_spin(FLAG_IRQ_RETIRE, 2, u32::MAX));
        assert!(!status_page_can_spin(FLAG_IRQ_RETIRE, u32::MAX, 2));
    }

    #[test]
    fn ffi_ubwc_unpair_ubw0_and_no_resources_mapping() {
        let u = metal_plan::compute_ubwc4_layout(
            64,
            64,
            PixelFormat::Bgra8Unorm as u16,
            1,
            1,
            1,
        )
        .expect("valid 64x64 BGRA8 UBWC4 layout");
        let comp_bytes = ((u.total_bo_bytes as usize) + 4095) & !4095;
        #[repr(align(4096))]
        #[allow(dead_code)]
        struct AlignedPage([u8; 4096]);
        let mut anchor_mem: Vec<AlignedPage> = (0..4).map(|_| AlignedPage([0u8; 4096])).collect();
        let mut comp1_mem: Vec<AlignedPage> =
            (0..(comp_bytes / 4096)).map(|_| AlignedPage([0u8; 4096])).collect();
        let mut comp2_mem: Vec<AlignedPage> =
            (0..(comp_bytes / 4096)).map(|_| AlignedPage([0u8; 4096])).collect();
        let anchor_addr = anchor_mem.as_mut_ptr() as u64;
        let comp1_addr = comp1_mem.as_mut_ptr() as u64;
        let comp2_addr = comp2_mem.as_mut_ptr() as u64;

        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let mut anchor = NmV2ResourceInfo::default();
        let mut comp1 = NmV2ResourceInfo::default();
        let mut comp2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                16384,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Linear as u16,
                64,
                64,
                256,
                anchor_addr,
                &mut anchor,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                comp_bytes as u64,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                64,
                64,
                u.pixel_pitch,
                comp1_addr,
                &mut comp1,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                comp_bytes as u64,
                4096,
                PixelFormat::Bgra8Unorm as u16,
                ImageLayout::Ubwc4 as u16,
                64,
                64,
                u.pixel_pitch,
                comp2_addr,
                &mut comp2,
            ),
            NM_V2_OK
        );

        assert_eq!(
            nm_v2_resource_pair_ubwc_companion(
                dev,
                anchor.token_id,
                anchor.token_generation,
                anchor.token_kind,
                anchor.token_flags,
                comp1.token_id,
                comp1.token_generation,
                comp1.token_kind,
                comp1.token_flags,
                u.pixel_offset as u32,
                u.pixel_pitch,
                u.flag_pitch,
                u.total_bo_bytes as u32,
            ),
            NM_V2_OK
        );

        // Duplicate live pairing on the same anchor surfaces NM_V2_ERR_NO_RESOURCES (-11).
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion(
                dev,
                anchor.token_id,
                anchor.token_generation,
                anchor.token_kind,
                anchor.token_flags,
                comp2.token_id,
                comp2.token_generation,
                comp2.token_kind,
                comp2.token_flags,
                u.pixel_offset as u32,
                u.pixel_pitch,
                u.flag_pitch,
                u.total_bo_bytes as u32,
            ),
            NM_V2_ERR_NO_RESOURCES
        );

        // Unpairing anchor via "UBW0" clears kernel slot on the exact anchor handle.
        let anchor_handle = nm_v2_host_test_resource_kernel_handle(dev, anchor.token_id);
        assert_ne!(anchor_handle, 0);
        assert_eq!(
            nm_v2_resource_unpair_ubwc_anchor(
                dev,
                anchor.token_id,
                anchor.token_generation,
                anchor.token_kind,
                anchor.token_flags,
            ),
            NM_V2_OK
        );
        let (mut paired, mut unpairs, mut last_handle) = (99u32, 0u32, 0u64);
        assert_eq!(
            nm_v2_host_test_ubwc_mock_stats(dev, &mut paired, &mut unpairs, &mut last_handle),
            NM_V2_OK
        );
        // comp2 still holds its self-UBW4 registration until paired; anchor itself was cleared.
        assert_eq!(unpairs, 1);
        assert_eq!(last_handle, anchor_handle);

        // Re-pairing comp2 now succeeds cleanly.
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion(
                dev,
                anchor.token_id,
                anchor.token_generation,
                anchor.token_kind,
                anchor.token_flags,
                comp2.token_id,
                comp2.token_generation,
                comp2.token_kind,
                comp2.token_flags,
                u.pixel_offset as u32,
                u.pixel_pitch,
                u.flag_pitch,
                u.total_bo_bytes as u32,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_host_test_ubwc_mock_stats(dev, &mut paired, &mut unpairs, &mut last_handle),
            NM_V2_OK
        );
        assert_eq!(paired, 1);

        // Older kernel returning kIOReturnUnsupported maps to NM_V2_ERR_UNSUPPORTED cleanly.
        assert_eq!(nm_v2_host_test_ubwc_set_ubw0_unsupported(dev, 1), NM_V2_OK);
        assert_eq!(
            nm_v2_resource_unpair_ubwc_anchor(
                dev,
                anchor.token_id,
                anchor.token_generation,
                anchor.token_kind,
                anchor.token_flags,
            ),
            NM_V2_ERR_UNSUPPORTED
        );

        unsafe { nm_v2_device_destroy(dev) };
    }

    #[test]
    fn p3_batch_commit_maps_display_cancel_strictly() {
        use backend_xnu_adreno::abi::params_flags;
        use backend_xnu_adreno::K_IORETURN_ABORTED;
        const K_IORETURN_TIMEOUT_LOCAL: i32 = -536_870_186;

        let mk_dev = |flags: u32, force_status: Option<i32>| -> *mut NmV2Device {
            let mut tr = backend_xnu_adreno::transport::MockXnuTransport::default();
            tr.params_flags |= flags;
            tr.force_submit_status = force_status;
            let backend = XnuAdrenoBackend::new(tr, 1).unwrap();
            device_create_with_backend(backend)
        };

        // 1) Method 21 (flex) + flag 512 + kIOReturnAborted -> NM_V2_ERR_DISPLAY_CANCELLED (-12)
        // Must clear output fence to 0, issue zero new submitted fences, and take Method 21 with no fallback.
        let dev_flex = mk_dev(
            params_flags::SUBMIT_MANIFEST
                | params_flags::SUBMIT_MANIFEST_FLEX
                | params_flags::SCANOUT_CANCEL_RETURN,
            Some(K_IORETURN_ABORTED),
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev_flex, &mut batch), NM_V2_OK);
        let mut fence = 99u64;
        assert_eq!(nm_v2_batch_commit(dev_flex, batch, &mut fence), NM_V2_ERR_DISPLAY_CANCELLED);
        assert_eq!(fence, 0);
        {
            let g = unsafe { &*dev_flex }.inner.lock().unwrap();
            assert_eq!(g.last_submitted_fence, 0);
            assert_eq!(g.backend.transport().status_page_box.submitted, 0);
            assert_eq!(g.backend.transport().manifest_flex_attempts, 1);
            assert_eq!(g.backend.transport().manifest_flex_submit_calls, 0);
            assert_eq!(g.backend.transport().manifest_submit_calls, 0);
        }
        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev_flex) };

        // 2) Method 19 (manifest) + flag 512 + kIOReturnAborted -> NM_V2_ERR_DISPLAY_CANCELLED (-12)
        let dev_m19 = mk_dev(
            params_flags::SUBMIT_MANIFEST | params_flags::SCANOUT_CANCEL_RETURN,
            Some(K_IORETURN_ABORTED),
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev_m19, &mut batch), NM_V2_OK);
        let mut fence = 99u64;
        assert_eq!(nm_v2_batch_commit(dev_m19, batch, &mut fence), NM_V2_ERR_DISPLAY_CANCELLED);
        assert_eq!(fence, 0);
        {
            let g = unsafe { &*dev_m19 }.inner.lock().unwrap();
            assert_eq!(g.last_submitted_fence, 0);
            assert_eq!(g.backend.transport().status_page_box.submitted, 0);
            assert_eq!(g.backend.transport().manifest_flex_attempts, 0);
            assert_eq!(g.backend.transport().manifest_submit_calls, 0);
        }
        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev_m19) };

        // 3) Missing flag 512 -> NM_V2_ERR_BACKEND (-2)
        let dev_no_flag = mk_dev(
            params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_FLEX,
            Some(K_IORETURN_ABORTED),
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev_no_flag, &mut batch), NM_V2_OK);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev_no_flag, batch, &mut fence), NM_V2_ERR_BACKEND);
        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev_no_flag) };

        // 4) kIOReturnTimeout with flag 512 -> NM_V2_ERR_BACKEND (-2)
        let dev_to = mk_dev(
            params_flags::SUBMIT_MANIFEST
                | params_flags::SUBMIT_MANIFEST_FLEX
                | params_flags::SCANOUT_CANCEL_RETURN,
            Some(K_IORETURN_TIMEOUT_LOCAL),
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev_to, &mut batch), NM_V2_OK);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev_to, batch, &mut fence), NM_V2_ERR_BACKEND);
        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev_to) };

        // 5) Method 5 (no manifest flags) + flag 512 + kIOReturnAborted -> NM_V2_ERR_BACKEND (-2)
        let dev_m5 = mk_dev(
            params_flags::SCANOUT_CANCEL_RETURN,
            Some(K_IORETURN_ABORTED),
        );
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev_m5, &mut batch), NM_V2_OK);
        let mut fence = 0u64;
        assert_eq!(nm_v2_batch_commit(dev_m5, batch, &mut fence), NM_V2_ERR_BACKEND);
        nm_v2_batch_destroy(batch);
        unsafe { nm_v2_device_destroy(dev_m5) };
    }

    #[test]
    fn p4_ffi_ubwc_companion_state_lifecycle() {
        use backend_xnu_adreno::abi::params_flags;
        let anchor_pages = vec![0u8; 8192];
        let comp_pages = vec![0u8; 16384];
        let align4k = |p: *const u8| -> u64 { ((p as u64) + 4095) & !4095 };

        let mut tr = backend_xnu_adreno::transport::MockXnuTransport::default();
        tr.params_flags |= params_flags::UBWC_COMPANION_STATE;
        let dev = device_create_with_backend(XnuAdrenoBackend::new(tr, 1).unwrap());
        assert_eq!(nm_v2_device_supports_ubwc_companion_state(dev), 1);

        let mut anchor = NmV2ResourceInfo::default();
        let mut comp = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                4096,
                4096,
                0,
                64,
                64,
                256,
                align4k(anchor_pages.as_ptr()),
                &mut anchor,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev,
                ResourceKind::ExternalIoSurface as u16,
                8192,
                4096,
                0,
                64,
                64,
                256,
                align4k(comp_pages.as_ptr()),
                &mut comp,
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags,
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192, 0
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags,
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192, 7
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags, 8
            ),
            NM_V2_ERR_BACKEND
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags, 7
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 512, 64, 8192
            ),
            NM_V2_ERR_BACKEND
        );
        let mut anchor_view = NmV2ResourceInfo::default();
        let mut comp_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_create_view(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags,
                ResourceKind::ExternalIoSurface as u16, 0, 4096, 0, 64, 64, 256, &mut anchor_view
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev, comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                ResourceKind::ExternalIoSurface as u16, 0, 8192, 0, 64, 64, 256, &mut comp_view
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp_view.token_id, comp_view.token_generation, comp_view.token_kind, comp_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp_view.token_id, comp_view.token_generation.wrapping_add(1), comp_view.token_kind, comp_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion(
                dev,
                anchor_view.token_id, anchor_view.token_generation.wrapping_add(1), anchor_view.token_kind, anchor_view.token_flags,
                comp_view.token_id, comp_view.token_generation, comp_view.token_kind, comp_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev,
                anchor_view.token_id, anchor_view.token_generation, anchor_view.token_kind, anchor_view.token_flags,
                comp_view.token_id, comp_view.token_generation, comp_view.token_kind.wrapping_add(1), comp_view.token_flags,
                4096, 256, 64, 8192, 9
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor_view.token_id, anchor_view.token_generation, anchor_view.token_kind, anchor_view.token_flags.wrapping_add(1), 7
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_invalidate_ubwc_companion(
                dev, anchor_view.token_id, anchor_view.token_generation.wrapping_add(1), anchor_view.token_kind, anchor_view.token_flags, 7
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_link_scanout_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp_view.token_id, comp_view.token_generation.wrapping_add(1), comp_view.token_kind, comp_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_invalidate_ubwc_companion(
                dev, anchor_view.token_id, anchor_view.token_generation, anchor_view.token_kind, anchor_view.token_flags, 7
            ),
            NM_V2_OK
        );
        // Deferred view destruction queued while device mutex is busy is drained before commit/query.
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags,
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192, 11
            ),
            NM_V2_OK
        );
        {
            let _held = unsafe { &*dev }.inner.lock().unwrap();
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, anchor_view.token_id, anchor_view.token_generation, anchor_view.token_kind, anchor_view.token_flags
                ),
                NM_V2_OK
            );
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, comp_view.token_id, comp_view.token_generation, comp_view.token_kind, comp_view.token_flags
                ),
                NM_V2_OK
            );
        }
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor_view.token_id, anchor_view.token_generation, anchor_view.token_kind, anchor_view.token_flags, 11
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp_view.token_id, comp_view.token_generation, comp_view.token_kind, comp_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags, 11
            ),
            NM_V2_OK
        );
        // Failed temp-BO free on UBWQ exposes has_quarantined_raw_bos()==1 & sweep retry 500ms,
        // and recovers to 0 once BO_FREE succeeds again.
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().fail_method = Some(backend_xnu_adreno::abi::method::BO_FREE);
        }
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_OK
        );
        assert_eq!(nm_v2_device_has_quarantined_raw_bos(dev), 1);
        let mut retry_ms: u64 = 0;
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert_eq!(retry_ms, 500);
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().fail_method = None;
        }
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert_eq!(nm_v2_device_has_quarantined_raw_bos(dev), 0);
        assert_eq!(retry_ms, 0);
        assert_eq!(
            nm_v2_resource_invalidate_ubwc_companion(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags, 11
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_BACKEND
        );
        // Operational readiness loss (native kIOReturnUnsupported) maps to NM_V2_ERR_UNSUPPORTED (-5).
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().mock_dpu_ubwc_ready = false;
        }
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor_pages.as_ptr()),
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_UNSUPPORTED
        );
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().mock_dpu_ubwc_ready = true;
        }
        // UBWI stays allowed when operational readiness drops during shutdown.
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags,
                comp.token_id, comp.token_generation, comp.token_kind, comp.token_flags,
                4096, 256, 64, 8192, 12
            ),
            NM_V2_OK
        );
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().mock_dpu_ubwc_ready = false;
        }
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags, 12
            ),
            NM_V2_ERR_BACKEND
        );
        assert_eq!(
            nm_v2_resource_invalidate_ubwc_companion(
                dev, anchor.token_id, anchor.token_generation, anchor.token_kind, anchor.token_flags, 12
            ),
            NM_V2_OK
        );
        // Deferred destruction of direct ROOT tokens rejects immediate commit & query-first calls.
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().mock_dpu_ubwc_ready = true;
        }
        let anchor2_pages = vec![0u8; 8192];
        let comp2_pages = vec![0u8; 16384];
        let mut anchor2 = NmV2ResourceInfo::default();
        let mut comp2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 4096, 4096, 0, 64, 64, 256,
                align4k(anchor2_pages.as_ptr()), &mut anchor2
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256,
                align4k(comp2_pages.as_ptr()), &mut comp2
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, anchor2.token_id, anchor2.token_generation, anchor2.token_kind, anchor2.token_flags,
                comp2.token_id, comp2.token_generation, comp2.token_kind, comp2.token_flags,
                4096, 256, 64, 8192, 21
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor2.token_id, anchor2.token_generation, anchor2.token_kind, anchor2.token_flags, 21
            ),
            NM_V2_OK
        );
        {
            let _held = unsafe { &*dev }.inner.lock().unwrap();
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, comp2.token_id, comp2.token_generation, comp2.token_kind, comp2.token_flags
                ),
                NM_V2_OK
            );
        }
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor2_pages.as_ptr()),
                comp2.token_id, comp2.token_generation, comp2.token_kind, comp2.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_INVALID_ARG
        );
        {
            let _held = unsafe { &*dev }.inner.lock().unwrap();
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, anchor2.token_id, anchor2.token_generation, anchor2.token_kind, anchor2.token_flags
                ),
                NM_V2_OK
            );
        }
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor2.token_id, anchor2.token_generation, anchor2.token_kind, anchor2.token_flags, 21
            ),
            NM_V2_ERR_INVALID_ARG
        );

        // Destroying ONLY the root while keeping a tagged view live must reject BOTH UBWQ and UBWR via the view.
        let anchor3_pages = vec![0u8; 8192];
        let comp3_pages = vec![0u8; 16384];
        let mut anchor3 = NmV2ResourceInfo::default();
        let mut comp3 = NmV2ResourceInfo::default();
        let mut anchor3_view = NmV2ResourceInfo::default();
        let mut comp3_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 4096, 4096, 0, 64, 64, 256,
                align4k(anchor3_pages.as_ptr()), &mut anchor3
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256,
                align4k(comp3_pages.as_ptr()), &mut comp3
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev, anchor3.token_id, anchor3.token_generation, anchor3.token_kind, anchor3.token_flags,
                ResourceKind::ExternalIoSurface as u16, 0, 4096, 0, 64, 64, 256, &mut anchor3_view
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev, comp3.token_id, comp3.token_generation, comp3.token_kind, comp3.token_flags,
                ResourceKind::ExternalIoSurface as u16, 0, 8192, 0, 64, 64, 256, &mut comp3_view
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, anchor3.token_id, anchor3.token_generation, anchor3.token_kind, anchor3.token_flags,
                comp3.token_id, comp3.token_generation, comp3.token_kind, comp3.token_flags,
                4096, 256, 64, 8192, 31
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor3.token_id, anchor3.token_generation, anchor3.token_kind, anchor3.token_flags, 31
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor3_pages.as_ptr()),
                comp3_view.token_id, comp3_view.token_generation, comp3_view.token_kind, comp3_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_OK
        );
        let saved_fences = {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            let prev = (g.last_submitted_fence, g.last_completed_fence);
            g.last_submitted_fence = g.last_completed_fence + 1;
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, comp3.token_id, comp3.token_generation, comp3.token_kind, comp3.token_flags
                ),
                NM_V2_OK
            );
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, anchor3.token_id, anchor3.token_generation, anchor3.token_kind, anchor3.token_flags
                ),
                NM_V2_OK
            );
            prev
        };
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(anchor3_pages.as_ptr()),
                comp3_view.token_id, comp3_view.token_generation, comp3_view.token_kind, comp3_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_INVALID_ARG
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, anchor3_view.token_id, anchor3_view.token_generation, anchor3_view.token_kind, anchor3_view.token_flags, 31
            ),
            NM_V2_ERR_INVALID_ARG
        );
        {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            g.last_submitted_fence = saved_fences.0;
            g.last_completed_fence = saved_fences.1;
            g.drain_retired_fence_bo_frees(true);
        }

        // Tracked destroy_ex failure (finish_free_bo -> quarantined_raw_bos + pending_bo_free_retries
        // + pending_ex_roots) must NEVER be stolen by raw quarantine retries; idle sweep recovers it
        // AND publishes the retirement receipt so destroy_ex poll succeeds.
        let track_pages = vec![0u8; 8192];
        let mut tracked_res = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 4096, 4096, 0, 64, 64, 256,
                align4k(track_pages.as_ptr()), &mut tracked_res
            ),
            NM_V2_OK
        );
        let tracked_tok = token_from_raw(
            tracked_res.token_id,
            tracked_res.token_generation,
            tracked_res.token_kind,
            tracked_res.token_flags,
        );
        {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            assert_eq!(g.registry.request_destroy(tracked_tok), Ok(true));
            let prep = g.backend.prepare_free_bo(tracked_tok).unwrap();
            assert!(g.backend.mock_failed_free(prep).is_err());
            g.queue_failed_bo_free(tracked_tok);
            g.pending_ex_roots.insert(ex_root_key(tracked_tok));
            g.backend.retry_quarantined_raw_bos();
            assert!(g.backend.has_quarantined_raw_bos());
            *g.backend.mock_controls().unwrap().fail_method = Some(backend_xnu_adreno::abi::method::BO_FREE);
        }
        assert_eq!(nm_v2_device_has_quarantined_raw_bos(dev), 1);
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert_eq!(retry_ms, 500);
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().fail_method = None;
        }
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert_eq!(retry_ms, 0);
        assert_eq!(nm_v2_device_has_quarantined_raw_bos(dev), 0);
        let mut ex_status: u32 = 0;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev, tracked_res.token_id, tracked_res.token_generation, tracked_res.token_kind, tracked_res.token_flags,
                &mut ex_status
            ),
            NM_V2_OK
        );
        assert_eq!(ex_status, NM_V2_DESTROY_FREED);

        // Failed allocate_or_import UBWC rollback BO_FREE -> take_last_failed_rollback_token()
        // -> idle sweep publishes retirement receipt so destroy_ex poll succeeds.
        let rb_pages = vec![0u8; 65536];
        let mut rb_res = NmV2ResourceInfo::default();
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().mock_dpu_ubwc_ready = false;
            *g.backend.mock_controls().unwrap().fail_method = Some(backend_xnu_adreno::abi::method::BO_FREE);
        }
        assert_eq!(
            nm_v2_resource_alloc_with_layout(
                dev, ResourceKind::ExternalIoSurface as u16, 32768, 4096,
                PixelFormat::Bgra8Unorm as u16, ImageLayout::Ubwc4 as u16,
                64, 64, 256, align4k(rb_pages.as_ptr()), &mut rb_res
            ),
            NM_V2_ERR_BACKEND
        );
        assert_ne!(rb_res.token_id, 0);
        assert_eq!(nm_v2_device_has_quarantined_raw_bos(dev), 1);
        if let Ok(mut g) = unsafe { &*dev }.inner.lock() {
            *g.backend.mock_controls().unwrap().mock_dpu_ubwc_ready = true;
            *g.backend.mock_controls().unwrap().fail_method = None;
            g.backend.retry_quarantined_raw_bos();
            assert!(g.backend.has_quarantined_raw_bos());
        }
        assert_eq!(nm_v2_device_sweep_idle_pools(dev, 3000, &mut retry_ms), NM_V2_OK);
        assert_eq!(retry_ms, 0);
        assert_eq!(nm_v2_device_has_quarantined_raw_bos(dev), 0);
        ex_status = 0;
        assert_eq!(
            nm_v2_resource_destroy_ex(
                dev, rb_res.token_id, rb_res.token_generation, rb_res.token_kind, rb_res.token_flags,
                &mut ex_status
            ),
            NM_V2_OK
        );
        assert_eq!(ex_status, NM_V2_DESTROY_FREED);

        // M2: Pending -> destroy companion C (queued under mutex with defer_bo_frees=true, OR
        // direct destroy with in-flight fence, OR transient UBWI failure) must NEVER publish C as Ready!
        let m2_a_pages = vec![0u8; 8192];
        let m2_c_pages = vec![0u8; 16384];
        let mut m2_a = NmV2ResourceInfo::default();
        let mut m2_c = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 4096, 4096, 0, 64, 64, 256,
                align4k(m2_a_pages.as_ptr()), &mut m2_a
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256,
                align4k(m2_c_pages.as_ptr()), &mut m2_c
            ),
            NM_V2_OK
        );
        // Sub-case A: queued destroy drained by commit_ubwc_companion with defer_bo_frees=true.
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags,
                m2_c.token_id, m2_c.token_generation, m2_c.token_kind, m2_c.token_flags,
                4096, 256, 64, 8192, 51
            ),
            NM_V2_OK
        );
        {
            let _held = unsafe { &*dev }.inner.lock().unwrap();
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, m2_c.token_id, m2_c.token_generation, m2_c.token_kind, m2_c.token_flags
                ),
                NM_V2_OK
            );
        }
        assert_ne!(
            nm_v2_resource_commit_ubwc_companion(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags, 51
            ),
            NM_V2_OK
        );
        {
            let g = unsafe { &*dev }.inner.lock().unwrap();
            assert!(g.backend.transport().ubwc_companions.is_empty());
        }
        // Sub-case B: direct destroy with in-flight fence keeping kernel BO mapped.
        let mut m2_c2 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256,
                align4k(m2_c_pages.as_ptr()), &mut m2_c2
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags,
                m2_c2.token_id, m2_c2.token_generation, m2_c2.token_kind, m2_c2.token_flags,
                4096, 256, 64, 8192, 52
            ),
            NM_V2_OK
        );
        let saved_fences_m2 = {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            let prev = (g.last_submitted_fence, g.last_completed_fence);
            g.last_submitted_fence = g.last_completed_fence + 1;
            prev
        };
        assert_eq!(
            nm_v2_resource_destroy(
                dev, m2_c2.token_id, m2_c2.token_generation, m2_c2.token_kind, m2_c2.token_flags
            ),
            NM_V2_OK
        );
        assert_ne!(
            nm_v2_resource_commit_ubwc_companion(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags, 52
            ),
            NM_V2_OK
        );
        {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            assert!(g.backend.transport().ubwc_companions.is_empty());
            g.last_submitted_fence = saved_fences_m2.0;
            g.last_completed_fence = saved_fences_m2.1;
            g.drain_retired_fence_bo_frees(true);
        }
        // Sub-case C: transient UBWI failure during destroy keeps tombstone so commit retries UBWI & refuses.
        let mut m2_c3 = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256,
                align4k(m2_c_pages.as_ptr()), &mut m2_c3
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags,
                m2_c3.token_id, m2_c3.token_generation, m2_c3.token_kind, m2_c3.token_flags,
                4096, 256, 64, 8192, 53
            ),
            NM_V2_OK
        );
        {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            *g.backend.mock_controls().unwrap().fail_method = Some(backend_xnu_adreno::abi::method::SET_METADATA);
            assert_eq!(
                nm_v2_resource_destroy(
                    dev, m2_c3.token_id, m2_c3.token_generation, m2_c3.token_kind, m2_c3.token_flags
                ),
                NM_V2_OK
            );
        }
        // Keep fail_method active for first commit: drain sees transient UBWI failure and keeps tombstone;
        // commit refuses with INVALID_ARG and leaves companion non-Ready.
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags, 53
            ),
            NM_V2_ERR_INVALID_ARG
        );
        {
            let mut g = unsafe { &*dev }.inner.lock().unwrap();
            assert!(!g.backend.transport().ubwc_companions.values().any(|e| e.ready));
            *g.backend.mock_controls().unwrap().fail_method = None;
        }
        // Second commit after SET_METADATA recovers sees tombstone, retries UBWI, clears kernel entry, returns INVALID_ARG.
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags, 53
            ),
            NM_V2_ERR_INVALID_ARG
        );
        {
            let g = unsafe { &*dev }.inner.lock().unwrap();
            assert!(g.backend.transport().ubwc_companions.is_empty());
        }

        // M3: Subview offset & length bounds enforced before view->root substitution.
        let m3_big_pages = vec![0u8; 32768];
        let mut m3_big = NmV2ResourceInfo::default();
        let mut m3_off_view = NmV2ResourceInfo::default();
        let mut m3_short_view = NmV2ResourceInfo::default();
        let mut m3_ok_comp_view = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev, ResourceKind::ExternalIoSurface as u16, 16384, 4096, 0, 64, 64, 256,
                align4k(m3_big_pages.as_ptr()), &mut m3_big
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev, m3_big.token_id, m3_big.token_generation, m3_big.token_kind, m3_big.token_flags,
                ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256, &mut m3_off_view
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev, m3_big.token_id, m3_big.token_generation, m3_big.token_kind, m3_big.token_flags,
                ResourceKind::ExternalIoSurface as u16, 0, 4096, 0, 64, 64, 256, &mut m3_short_view
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_create_view(
                dev, m3_big.token_id, m3_big.token_generation, m3_big.token_kind, m3_big.token_flags,
                ResourceKind::ExternalIoSurface as u16, 0, 8192, 0, 64, 64, 256, &mut m3_ok_comp_view
            ),
            NM_V2_OK
        );
        // Offset & undersized views rejected as companions on UBWP, UBWC, UBWQ, and link_scanout_address.
        for bad_view in [m3_off_view, m3_short_view] {
            assert_eq!(
                nm_v2_resource_pair_ubwc_companion_pending(
                    dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags,
                    bad_view.token_id, bad_view.token_generation, bad_view.token_kind, bad_view.token_flags,
                    4096, 256, 64, 8192, 60
                ),
                NM_V2_ERR_INVALID_ARG
            );
            assert_eq!(
                nm_v2_resource_pair_ubwc_companion(
                    dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags,
                    bad_view.token_id, bad_view.token_generation, bad_view.token_kind, bad_view.token_flags,
                    4096, 256, 64, 8192
                ),
                NM_V2_ERR_INVALID_ARG
            );
            assert_eq!(
                nm_v2_query_ubwc_companion_address(
                    dev, align4k(m2_a_pages.as_ptr()),
                    bad_view.token_id, bad_view.token_generation, bad_view.token_kind, bad_view.token_flags,
                    4096, 256, 64, 8192
                ),
                NM_V2_ERR_INVALID_ARG
            );
            assert_eq!(
                nm_v2_link_scanout_address(
                    dev, align4k(m2_a_pages.as_ptr()),
                    bad_view.token_id, bad_view.token_generation, bad_view.token_kind, bad_view.token_flags,
                    4096, 256, 64, 8192
                ),
                NM_V2_ERR_INVALID_ARG
            );
        }
        // Offset & partial views (including 8 KiB prefix of 16 KiB root) rejected as anchors.
        for bad_anchor in [m3_off_view, m3_short_view, m3_ok_comp_view] {
            assert_eq!(
                nm_v2_resource_pair_ubwc_companion_pending(
                    dev, bad_anchor.token_id, bad_anchor.token_generation, bad_anchor.token_kind, bad_anchor.token_flags,
                    m3_big.token_id, m3_big.token_generation, m3_big.token_kind, m3_big.token_flags,
                    4096, 256, 64, 8192, 61
                ),
                NM_V2_ERR_INVALID_ARG
            );
            assert_eq!(
                nm_v2_resource_commit_ubwc_companion(
                    dev, bad_anchor.token_id, bad_anchor.token_generation, bad_anchor.token_kind, bad_anchor.token_flags, 61
                ),
                NM_V2_ERR_INVALID_ARG
            );
            assert_eq!(
                nm_v2_resource_invalidate_ubwc_companion(
                    dev, bad_anchor.token_id, bad_anchor.token_generation, bad_anchor.token_kind, bad_anchor.token_flags, 61
                ),
                NM_V2_ERR_INVALID_ARG
            );
            assert_eq!(
                nm_v2_resource_unpair_ubwc_anchor(
                    dev, bad_anchor.token_id, bad_anchor.token_generation, bad_anchor.token_kind, bad_anchor.token_flags
                ),
                NM_V2_ERR_INVALID_ARG
            );
        }
        // Zero-offset 8 KiB view covering total_bytes=8192 succeeds as companion on UBWP/UBWR/UBWQ.
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags,
                m3_ok_comp_view.token_id, m3_ok_comp_view.token_generation, m3_ok_comp_view.token_kind, m3_ok_comp_view.token_flags,
                4096, 256, 64, 8192, 62
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags, 62
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev, align4k(m2_a_pages.as_ptr()),
                m3_ok_comp_view.token_id, m3_ok_comp_view.token_generation, m3_ok_comp_view.token_kind, m3_ok_comp_view.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_invalidate_ubwc_companion(
                dev, m2_a.token_id, m2_a.token_generation, m2_a.token_kind, m2_a.token_flags, 62
            ),
            NM_V2_OK
        );
        unsafe { nm_v2_device_destroy(dev) };

        // M1: Fault bumping address_space_generation between pending and commit (before registry sync)
        // rejects UBWR/UBWP/UBWQ with NM_V2_ERR_FAULT while allowing cleanup-only UBWI/UBW0.
        let mut tr_m1 = backend_xnu_adreno::transport::MockXnuTransport::default();
        tr_m1.params_flags |= params_flags::UBWC_COMPANION_STATE;
        let dev_m1 = device_create_with_backend(XnuAdrenoBackend::new(tr_m1, 1).unwrap());
        let m1_a_pages = vec![0u8; 8192];
        let m1_c_pages = vec![0u8; 16384];
        let mut m1_a = NmV2ResourceInfo::default();
        let mut m1_c = NmV2ResourceInfo::default();
        assert_eq!(
            nm_v2_resource_alloc(
                dev_m1, ResourceKind::ExternalIoSurface as u16, 4096, 4096, 0, 64, 64, 256,
                align4k(m1_a_pages.as_ptr()), &mut m1_a
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_alloc(
                dev_m1, ResourceKind::ExternalIoSurface as u16, 8192, 4096, 0, 64, 64, 256,
                align4k(m1_c_pages.as_ptr()), &mut m1_c
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev_m1, m1_a.token_id, m1_a.token_generation, m1_a.token_kind, m1_a.token_flags,
                m1_c.token_id, m1_c.token_generation, m1_c.token_kind, m1_c.token_flags,
                4096, 256, 64, 8192, 41
            ),
            NM_V2_OK
        );
        {
            let mut g = unsafe { &*dev_m1 }.inner.lock().unwrap();
            *g.backend.mock_controls().unwrap().faults += 1;
            assert!(g.backend.poll_status().is_err());
        }
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(
                dev_m1, m1_a.token_id, m1_a.token_generation, m1_a.token_kind, m1_a.token_flags, 41
            ),
            NM_V2_ERR_FAULT
        );
        assert_eq!(
            nm_v2_resource_pair_ubwc_companion_pending(
                dev_m1, m1_a.token_id, m1_a.token_generation, m1_a.token_kind, m1_a.token_flags,
                m1_c.token_id, m1_c.token_generation, m1_c.token_kind, m1_c.token_flags,
                4096, 256, 64, 8192, 42
            ),
            NM_V2_ERR_FAULT
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(
                dev_m1, align4k(m1_a_pages.as_ptr()),
                m1_c.token_id, m1_c.token_generation, m1_c.token_kind, m1_c.token_flags,
                4096, 256, 64, 8192
            ),
            NM_V2_ERR_FAULT
        );
        assert_eq!(
            nm_v2_resource_invalidate_ubwc_companion(
                dev_m1, m1_a.token_id, m1_a.token_generation, m1_a.token_kind, m1_a.token_flags, 41
            ),
            NM_V2_OK
        );
        assert_eq!(
            nm_v2_resource_unpair_ubwc_anchor(
                dev_m1, m1_a.token_id, m1_a.token_generation, m1_a.token_kind, m1_a.token_flags
            ),
            NM_V2_OK
        );
        {
            let g = unsafe { &*dev_m1 }.inner.lock().unwrap();
            assert!(g.backend.transport().ubwc_companions.is_empty());
        }
        unsafe { nm_v2_device_destroy(dev_m1) };

        // Legacy kernel (flag 4096 absent) reports 0 and returns NM_V2_ERR_UNSUPPORTED.
        let dev_leg = device_create_with_backend(
            XnuAdrenoBackend::new(backend_xnu_adreno::transport::MockXnuTransport::default(), 1).unwrap(),
        );
        assert_eq!(nm_v2_device_supports_ubwc_companion_state(dev_leg), 0);
        assert_eq!(
            nm_v2_resource_commit_ubwc_companion(dev_leg, 1, 1, 0, 0, 1),
            NM_V2_ERR_UNSUPPORTED
        );
        assert_eq!(
            nm_v2_query_ubwc_companion_address(dev_leg, align4k(anchor_pages.as_ptr()), 1, 1, 0, 0, 4096, 256, 64, 8192),
            NM_V2_ERR_UNSUPPORTED
        );
        unsafe { nm_v2_device_destroy(dev_leg) };
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_set_params_flags(
    dev: *mut NmV2Device,
    add_flags: u32,
    clear_flags: u32,
) {
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        let mut flags = g.backend.params().flags;
        flags = (flags | add_flags) & !clear_flags;
        g.backend.set_test_params_flags(flags);
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_set_force_submit_status(
    dev: *mut NmV2Device,
    has_status: i32,
    status: i32,
) {
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        let Ok(tr) = g.backend.mock_controls() else { return; };
        *tr.force_submit_status = if has_status != 0 {
            Some(status)
        } else {
            None
        };
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_copy_ubwc_meta_events(
    dev: *mut NmV2Device,
    out_tags: *mut u32,
    out_gens: *mut u64,
    cap: u32,
) -> u32 {
    if dev.is_null() {
        return 0;
    }
    let d = unsafe { &*dev };
    let Ok(g) = d.inner.lock() else {
        return 0;
    };
    let events = &g.backend.transport().ubwc_meta_events;
    if !out_tags.is_null() && !out_gens.is_null() && cap > 0 {
        let n = events.len().min(cap as usize);
        for (i, &(tag, _anchor, ubwc_gen)) in events.iter().take(n).enumerate() {
            unsafe {
                *out_tags.add(i) = u32::from_le_bytes(tag);
                *out_gens.add(i) = ubwc_gen;
            }
        }
    }
    events.len() as u32
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_clear_ubwc_meta_events(dev: *mut NmV2Device) {
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        let Ok(tr) = g.backend.mock_controls() else { return; };
        tr.ubwc_meta_events.clear();
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_reset_ubwc_companions(dev: *mut NmV2Device) {
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        let Ok(tr) = g.backend.mock_controls() else { return; };
        tr.ubwc_companions.clear();
        tr.ubwc_comp_by_anchor.clear();
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_register_mock_ubwc_companion(
    dev: *mut NmV2Device,
    anchor_addr: u64,
    comp_addr: u64,
    pixel_offset: u32,
    pixel_pitch: u32,
    flag_pitch: u32,
    total_bytes: u32,
    ready: i32,
) {
    if dev.is_null() || anchor_addr == 0 || comp_addr == 0 {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        let synthetic_key = 0x8000_0000_0000_0000u64 ^ anchor_addr;
        let Ok(tr) = g.backend.mock_controls() else { return; };
        tr.ubwc_companions.insert(
            synthetic_key,
            backend_xnu_adreno::transport::MockUbwcCompanion {
                anchor_addr,
                comp_handle: 0,
                comp_addr,
                layout: [pixel_offset, pixel_pitch, flag_pitch, total_bytes],
                comp_gen: 1,
                ready: ready != 0,
                owned: true,
            },
        );
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_ubwc_query_calls(dev: *mut NmV2Device) -> u64 {
    if dev.is_null() {
        return 0;
    }
    let d = unsafe { &*dev };
    d.inner
        .lock()
        .map(|g| g.backend.transport().ubwc_query_calls)
        .unwrap_or(0)
}

#[cfg(feature = "host-mock")]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_fail_bo_free(dev: *mut NmV2Device, enabled: bool) {
    if let Some(d) = unsafe { dev.as_ref() } {
        if let Ok(mut g) = d.inner.lock() {
            if let Ok(controls) = g.backend.mock_controls() {
                *controls.fail_method = enabled.then_some(backend_xnu_adreno::abi::method::BO_FREE);
            }
        }
    }
}

#[cfg(feature = "host-mock")]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_set_close_failures(dev: *mut NmV2Device, failures: u32) {
    if let Some(d) = unsafe { dev.as_ref() } {
        if let Ok(mut g) = d.inner.lock() {
            g.backend.set_mock_close_failures(failures);
        }
    }
}

#[cfg(test)]
#[test]
fn checked_close_invalidates_cached_status_page_before_retry() {
    let mut mock = backend_xnu_adreno::transport::MockXnuTransport::default();
    mock.params_flags |= backend_xnu_adreno::abi::params_flags::STATUS_PAGE;
    mock.close_failures = 1;
    let dev = device_create_with_backend(XnuAdrenoBackend::new(mock, 1).unwrap());
    assert!(unsafe { &*dev }.peek_status_page().is_some());
    assert_ne!(unsafe { nm_v2_device_destroy_checked(dev) }, NM_V2_OK);
    let device = unsafe { &*dev };
    assert!(device.peek_status_page().is_none());
    let inner = device.inner.lock().unwrap();
    assert!(inner.backend.status_page_raw_ptr().is_none());
    assert!(!inner.backend.status_page_active());
    drop(inner);
    assert_eq!(unsafe { nm_v2_device_destroy_checked(dev) }, NM_V2_OK);
}

#[cfg(all(test, feature = "host-mock"))]
#[test]
fn checked_close_preserves_failure_until_transport_confirms_shutdown() {
    let mut dev = core::ptr::null_mut();
    assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
    let mut bo = NmV2ResourceInfo::default();
    assert_eq!(
        nm_v2_resource_alloc(
            dev, ResourceKind::Buffer as u16, 4096, 4096, PixelFormat::None as u16,
            4096, 1, 4096, 0, &mut bo,
        ),
        NM_V2_OK
    );
    nm_v2_test_set_close_failures(dev, u32::MAX);
    for _ in 0..2 {
        assert_eq!(unsafe { nm_v2_device_destroy_checked(dev) }, -536_870_212);
        let device = unsafe { &*dev };
        let inner = device.inner.lock().unwrap();
        assert!(inner.backend.transport().live_bo_count() > 0);
    }
    nm_v2_test_set_close_failures(dev, 1);
    assert_eq!(unsafe { nm_v2_device_destroy_checked(dev) }, -536_870_212);
    assert_eq!(unsafe { nm_v2_device_destroy_checked(dev) }, NM_V2_OK);
}

/// Keep real mock submissions and their leases outstanding until waits are enabled again.
#[cfg(feature = "host-mock")]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_set_force_wait_timeout(dev: *mut NmV2Device, enabled: bool) {
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        g.force_wait_timeout = enabled;
    }


}

#[cfg(test)]
#[test]
fn test_p1_08_per_resource_last_use_fence_and_pending_bo_free_byte_budget() {
    let mut dev: *mut NmV2Device = core::ptr::null_mut();
    assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
    assert!(!dev.is_null());

    let alloc_buf = |sz: u64| -> NmV2ResourceInfo {
        let mut info = NmV2ResourceInfo::default();
        let rc = nm_v2_resource_alloc(
            dev,
            ResourceKind::Buffer as u16,
            sz,
            4096,
            ImageLayout::Linear as u16,
            sz as u32,
            1,
            sz as u32,
            0,
            &mut info,
        );
        assert_eq!(rc, NM_V2_OK);
        info
    };

    let commit_fill = |target: &NmV2ResourceInfo| -> u64 {
        let mut batch: *mut NmV2CommandBatch = core::ptr::null_mut();
        assert_eq!(nm_v2_batch_create(dev, &mut batch), NM_V2_OK);
        assert_eq!(
            nm_v2_batch_blit_fill_buffer(
                batch,
                target.token_id,
                target.token_generation,
                target.token_kind,
                target.token_flags,
                0,
                16,
                0x1122_3344,
            ),
            NM_V2_OK
        );
        let mut f = 0u64;
        assert_eq!(nm_v2_batch_commit(dev, batch, &mut f), NM_V2_OK);
        nm_v2_batch_destroy(batch);
        f
    };

    let scratch = alloc_buf(4096);

    // 1. Buffer allocated AFTER F1 was submitted (never used on GPU, no inflight unlocked submit)
    //    frees IMMEDIATELY even though F1 > last_completed_fence.
    let f1 = commit_fill(&scratch);
    assert!(f1 > 0);
    let buf_after = alloc_buf(4096);
    assert_eq!(
        nm_v2_resource_destroy(
            dev,
            buf_after.token_id,
            buf_after.token_generation,
            buf_after.token_kind,
            buf_after.token_flags
        ),
        NM_V2_OK
    );
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.pending_fence_bo_frees.is_empty());
        assert_eq!(g.pending_fence_bo_free_bytes, 0);
        assert!(!g.root_created_fence.contains_key(&buf_after.token_id));
    }

    // 2. bindless safety: buf_used leased in F_used (completed), then unrelated F_later is
    //    submitted while buf_used is still alive. Destroying buf_used MUST defer until F_later
    //    so unleased Tier-2 bindless gpuAddress readers in F_later never hit use-after-unmap.
    let buf_used = alloc_buf(4096);
    let f_used = commit_fill(&buf_used);
    assert_eq!(nm_v2_wait_fence(dev, f_used, 1_000_000_000), NM_V2_OK);
    let f_later = commit_fill(&scratch);
    assert!(f_later > f_used);
    assert_eq!(
        nm_v2_resource_destroy(
            dev,
            buf_used.token_id,
            buf_used.token_generation,
            buf_used.token_kind,
            buf_used.token_flags
        ),
        NM_V2_OK
    );
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.pending_fence_bo_frees.contains_key(&f_later));
        assert_eq!(g.pending_fence_bo_free_bytes, 4096);
    }
    assert_eq!(nm_v2_wait_fence(dev, f_later, 1_000_000_000), NM_V2_OK);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.pending_fence_bo_frees.is_empty());
        assert_eq!(g.pending_fence_bo_free_bytes, 0);
        assert!(!g.root_last_use_fence.contains_key(&buf_used.token_id));
        assert!(!g.root_created_fence.contains_key(&buf_used.token_id));
    }

    // 3. active-lease retirement cleans root_created_fence & root_last_use_fence.
    let buf_active = alloc_buf(4096);
    let f_act = commit_fill(&buf_active);
    assert_eq!(
        nm_v2_resource_destroy(
            dev,
            buf_active.token_id,
            buf_active.token_generation,
            buf_active.token_kind,
            buf_active.token_flags
        ),
        NM_V2_OK
    );
    assert_eq!(nm_v2_wait_fence(dev, f_act, 1_000_000_000), NM_V2_OK);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(!g.root_created_fence.contains_key(&buf_active.token_id));
        assert!(!g.root_last_use_fence.contains_key(&buf_active.token_id));
    }

    // 4. Fence-ordered BTreeMap avoids head-of-line blocking:
    //    buf_a destroyed at F2, then F3 submitted and buf_b destroyed at F3.
    //    Wait ONLY for F2 -> buf_a retires & frees while buf_b remains pending for F3.
    let buf_a = alloc_buf(8192);
    let buf_b = alloc_buf(8192);
    let f2 = commit_fill(&scratch);
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_a.token_id, buf_a.token_generation, buf_a.token_kind, buf_a.token_flags),
        NM_V2_OK
    );
    let f3 = commit_fill(&scratch);
    assert!(f3 > f2);
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_b.token_id, buf_b.token_generation, buf_b.token_kind, buf_b.token_flags),
        NM_V2_OK
    );
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert_eq!(g.pending_fence_bo_free_bytes, 16384);
        assert!(g.pending_fence_bo_frees.contains_key(&f2));
        assert!(g.pending_fence_bo_frees.contains_key(&f3));
    }
    assert_eq!(nm_v2_wait_fence(dev, f2, 1_000_000_000), NM_V2_OK);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(!g.pending_fence_bo_frees.contains_key(&f2));
        assert!(g.pending_fence_bo_frees.contains_key(&f3));
        assert_eq!(g.pending_fence_bo_free_bytes, 8192);
    }
    assert_eq!(nm_v2_wait_fence(dev, f3, 1_000_000_000), NM_V2_OK);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.pending_fence_bo_frees.is_empty());
        assert_eq!(g.pending_fence_bo_free_bytes, 0);
    }

    // 5. Byte budget enforcement (direct destroy AND queued destroy reclaimed on alloc):
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        g.pending_fence_bo_free_budget_bytes = 8192;
    }
    let buf_c = alloc_buf(8192);
    let buf_d = alloc_buf(8192);
    let f4 = commit_fill(&scratch);
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_c.token_id, buf_c.token_generation, buf_c.token_kind, buf_c.token_flags),
        NM_V2_OK
    );
    let f5 = commit_fill(&scratch);
    assert!(f5 > f4);
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_d.token_id, buf_d.token_generation, buf_d.token_kind, buf_d.token_flags),
        NM_V2_OK
    );
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.pending_fence_bo_free_bytes <= g.pending_fence_bo_free_budget_bytes);
        assert!(!g.pending_fence_bo_frees.contains_key(&f4));
    }
    assert_eq!(nm_v2_wait_fence(dev, f5, 1_000_000_000), NM_V2_OK);

    // 6. Active-lease retirement + bindless overlap:
    //    F1 explicitly leases buf_g, F2 submits after buf_g was created (potential bindless reader).
    //    Destroying buf_g before F1 retires makes request_destroy return PENDING; retiring F1 must NOT
    //    free buf_g while F2 is still outstanding. Retiring F2 frees buf_g and cleans metadata.
    let buf_g = alloc_buf(4096);
    let g_tok = NmResourceToken {
        id: buf_g.token_id,
        generation: buf_g.token_generation,
        kind: buf_g.token_kind,
        flags: buf_g.token_flags,
    };
    let f_g1 = commit_fill(&buf_g);
    let f_g2 = commit_fill(&scratch);
    assert!(f_g2 > f_g1);
    let mut status_g = 0u32;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_g.token_id, buf_g.token_generation, buf_g.token_kind, buf_g.token_flags, &mut status_g),
        NM_V2_OK
    );
    assert_eq!(status_g, NM_V2_DESTROY_PENDING);
    assert_eq!(nm_v2_wait_fence(dev, f_g1, 1_000_000_000), NM_V2_OK);
    // Re-polling destroy_ex after F1 retires but while F2 is still in flight must return PENDING
    // and must NOT prematurely free buf_g.
    status_g = 0;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_g.token_id, buf_g.token_generation, buf_g.token_kind, buf_g.token_flags, &mut status_g),
        NM_V2_OK
    );
    assert_eq!(status_g, NM_V2_DESTROY_PENDING);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.backend.bo_descriptor(g_tok).is_some(), "buf_g must stay mapped until bindless fence f_g2 retires");
        assert!(g.pending_fence_bo_frees.contains_key(&f_g2));
        assert_eq!(g.pending_fence_bo_free_bytes, 4096);
    }
    assert_eq!(nm_v2_wait_fence(dev, f_g2, 1_000_000_000), NM_V2_OK);
    // Polling destroy_ex after F2 retires must receive the FREED receipt (not NM_V2_ERR_PLAN).
    status_g = 0;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_g.token_id, buf_g.token_generation, buf_g.token_kind, buf_g.token_flags, &mut status_g),
        NM_V2_OK
    );
    assert_eq!(status_g, NM_V2_DESTROY_FREED);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.backend.bo_descriptor(g_tok).is_none(), "buf_g must be freed once f_g2 retires");
        assert_eq!(g.pending_fence_bo_free_bytes, 0);
        assert!(!g.root_created_fence.contains_key(&buf_g.token_id));
        assert!(!g.root_last_use_fence.contains_key(&buf_g.token_id));
    }

    // 6b. Initial destroy_ex with zero active leases while a bindless submit is in flight must also
    //     return PENDING until the fence retires, then report FREED on re-poll.
    let buf_ex = alloc_buf(4096);
    let ex_tok = NmResourceToken {
        id: buf_ex.token_id,
        generation: buf_ex.token_generation,
        kind: buf_ex.token_kind,
        flags: buf_ex.token_flags,
    };
    let f_ex = commit_fill(&scratch);
    let mut status_ex = 0u32;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_ex.token_id, buf_ex.token_generation, buf_ex.token_kind, buf_ex.token_flags, &mut status_ex),
        NM_V2_OK
    );
    assert_eq!(status_ex, NM_V2_DESTROY_PENDING);
    {
        let g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.backend.bo_descriptor(ex_tok).is_some());
    }
    assert_eq!(nm_v2_wait_fence(dev, f_ex, 1_000_000_000), NM_V2_OK);
    status_ex = 0;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_ex.token_id, buf_ex.token_generation, buf_ex.token_kind, buf_ex.token_flags, &mut status_ex),
        NM_V2_OK
    );
    assert_eq!(status_ex, NM_V2_DESTROY_FREED);

    // 6c. While a root BO has an in-flight unlocked tunnel free (prepared but not yet finished),
    //     polling destroy_ex must report PENDING rather than NM_V2_ERR_PLAN or double-freeing.
    //     When the in-flight free completes with track_ex_status (simulating the initiator), any
    //     concurrent poller's pending_ex_roots registration must be preserved as a FREED receipt.
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        g.inflight_unlocked_bo_frees.insert(ex_root_key(ex_tok));
    }
    status_ex = 0;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_ex.token_id, buf_ex.token_generation, buf_ex.token_kind, buf_ex.token_flags, &mut status_ex),
        NM_V2_OK
    );
    assert_eq!(status_ex, NM_V2_DESTROY_PENDING);
    // Also verify: even if a token appears in pending_bo_free_retries while inflight,
    // inflight check runs first and returns PENDING without retrying.
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        g.pending_bo_free_retries.push(ex_tok);
    }
    status_ex = 0;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_ex.token_id, buf_ex.token_generation, buf_ex.token_kind, buf_ex.token_flags, &mut status_ex),
        NM_V2_OK
    );
    assert_eq!(status_ex, NM_V2_DESTROY_PENDING);
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.pending_ex_roots.contains(&ex_root_key(ex_tok)));
        g.pending_bo_free_retries.retain(|t| *t != ex_tok);
        g.inflight_unlocked_bo_frees.remove(&ex_root_key(ex_tok));
        // Simulate initiator completing an unlocked free with track_ex_status == true:
        // must convert concurrent pending_ex_roots into a FREED receipt (not clear both).
        if g.pending_ex_roots.remove(&ex_root_key(ex_tok)) {
            g.retired_freed_ex_roots.insert(ex_root_key(ex_tok));
        }
    }
    status_ex = 0;
    assert_eq!(
        nm_v2_resource_destroy_ex(dev, buf_ex.token_id, buf_ex.token_generation, buf_ex.token_kind, buf_ex.token_flags, &mut status_ex),
        NM_V2_OK
    );
    assert_eq!(status_ex, NM_V2_DESTROY_FREED);

    // 6d. Over-budget BO deferred into pending_submit_bo_frees during an unlocked submit is
    //     promoted on commit and immediately reclaimed by commit's post-submit budget wait.
    //     Also cover failed-submit promotion: flush onto last_submitted_fence then reclaim.
    let buf_over = alloc_buf(16 * 1024);
    let over_gen = {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        g.pending_fence_bo_free_budget_bytes = 8 * 1024;
        g.begin_unlocked_submit()
    };
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_over.token_id, buf_over.token_generation, buf_over.token_kind, buf_over.token_flags),
        NM_V2_OK
    );
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert_eq!(g.pending_fence_bo_free_bytes, 16 * 1024);
        assert!(g.end_unlocked_submit(over_gen));
        // Simulate failed-submit promotion onto an already-completed fence, then reclaim outside lock.
        g.flush_pending_submit_bo_frees_for_gen(over_gen, None);
        assert!(g.pending_fence_bo_free_bytes >= 16 * 1024 || g.pending_fence_bo_free_bytes == 0);
    }
    reclaim_deferred_bo_free_budget(dev);
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(
            g.pending_fence_bo_free_bytes <= g.pending_fence_bo_free_budget_bytes,
            "failed-submit promotion must reclaim over-budget pending_submit_bo_frees (left={})",
            g.pending_fence_bo_free_bytes
        );
    }
    // Also verify successful-commit reclaim path.
    let buf_over2 = alloc_buf(16 * 1024);
    let over_gen2 = {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        g.begin_unlocked_submit()
    };
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_over2.token_id, buf_over2.token_generation, buf_over2.token_kind, buf_over2.token_flags),
        NM_V2_OK
    );
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(g.end_unlocked_submit(over_gen2));
    }
    let _f_reclaim = commit_fill(&scratch);
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(
            g.pending_fence_bo_free_bytes <= g.pending_fence_bo_free_budget_bytes,
            "commit must reclaim over-budget pending_submit_bo_frees (left={})",
            g.pending_fence_bo_free_bytes
        );
        g.pending_fence_bo_free_budget_bytes = 8 * 1024;
    }
    // 6e. Cascading reclamation across two successive fences:
    // Destroy first 8 KiB BO targeting F_c1 BEFORE submitting F_c2, then destroy another 8 KiB
    // targeting F_c2, so reclaim must wait F_c1 then re-evaluate and wait F_c2.
    let buf_f1_bindless = alloc_buf(8 * 1024);
    let f_c1 = commit_fill(&scratch);
    assert_eq!(
        nm_v2_resource_destroy(
            dev,
            buf_f1_bindless.token_id,
            buf_f1_bindless.token_generation,
            buf_f1_bindless.token_kind,
            buf_f1_bindless.token_flags,
        ),
        NM_V2_OK
    );
    let buf_f2_bindless = alloc_buf(8 * 1024);
    let f_c2 = commit_fill(&scratch);
    assert!(f_c2 > f_c1);
    assert_eq!(
        nm_v2_resource_destroy(
            dev,
            buf_f2_bindless.token_id,
            buf_f2_bindless.token_generation,
            buf_f2_bindless.token_kind,
            buf_f2_bindless.token_flags,
        ),
        NM_V2_OK
    );
    reclaim_deferred_bo_free_budget(dev);
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert!(
            g.pending_fence_bo_free_bytes <= g.pending_fence_bo_free_budget_bytes,
            "cascading reclamation must bring deferred bytes within budget (left={})",
            g.pending_fence_bo_free_bytes
        );
        g.drain_retired_fence_bo_frees(true);
        g.pending_fence_bo_free_budget_bytes = 64 * 1024 * 1024;
        assert_eq!(g.pending_fence_bo_free_bytes, 0);
        assert!(g.pending_fence_bo_frees.is_empty());
        assert!(g.pending_submit_bo_frees.is_empty());
    }

    // 7. Unlocked submit window safety + cross-generation isolation:
    let buf_win = alloc_buf(4096);
    let cur_gen = {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        g.begin_unlocked_submit()
    };
    assert_eq!(
        nm_v2_resource_destroy(dev, buf_win.token_id, buf_win.token_generation, buf_win.token_kind, buf_win.token_flags),
        NM_V2_OK
    );
    {
        let mut g = unsafe { &*dev }.inner.lock().unwrap();
        assert_eq!(g.pending_submit_bo_frees.get(&cur_gen).map(|v| v.len()), Some(1));
        assert_eq!(g.pending_fence_bo_free_bytes, 4096);
        assert!(g.end_unlocked_submit(cur_gen));
        let next_fence = g.last_completed_fence + 10;
        g.flush_pending_submit_bo_frees_for_gen(cur_gen, Some(next_fence));
        assert!(!g.pending_submit_bo_frees.contains_key(&cur_gen));
        assert!(g.pending_fence_bo_frees.contains_key(&next_fence));
        assert_eq!(g.pending_fence_bo_free_bytes, 4096);
        g.drain_retired_fence_bo_frees(true);
        assert!(g.pending_fence_bo_frees.is_empty());
        assert_eq!(g.pending_fence_bo_free_bytes, 0);
        assert!(!g.root_created_fence.contains_key(&buf_win.token_id));

        // Cross-generation isolation: an outstanding unlocked submit from cur_gen - 1 must not
        // intercept cur_gen destroys, and flushing it must not associate cur_gen roots with old fences.
        let old_gen = cur_gen.wrapping_sub(1);
        *g.inflight_unlocked_submits.entry(old_gen).or_insert(0) += 1;
        assert!(!g.has_inflight_unlocked_submit_for_gen(cur_gen));
        assert!(g.end_unlocked_submit(old_gen));
        g.flush_pending_submit_bo_frees_for_gen(old_gen, Some(999));
        assert!(g.pending_fence_bo_frees.is_empty());
    }

    assert_eq!(
        nm_v2_resource_destroy(dev, scratch.token_id, scratch.token_generation, scratch.token_kind, scratch.token_flags),
        NM_V2_OK
    );
    unsafe { nm_v2_device_destroy(dev); }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_set_fence_state(
    dev: *mut NmV2Device,
    submitted: u64,
    completed: u64,
) {
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(mut g) = d.inner.lock() {
        g.last_submitted_fence = submitted;
        g.last_completed_fence = completed;
        let (flags, fe, su) = {
            let sp = &g.backend.transport().status_page_box;
            (sp.flags, sp.fault_epoch, sp.suspends)
        };
        g.backend.publish_mock_status_page(
            flags,
            submitted as u32,
            completed as u32,
            [completed as u32, 0],
            fe,
            su,
        );
        d.submitted_fence.store(submitted, Ordering::Release);
        d.retired_fence.store(completed, Ordering::Release);
    }
}

#[cfg(any(test, feature = "host-mock"))]
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_test_ubwc_companion_state(
    dev: *mut NmV2Device,
    out_found: *mut i32,
    out_ready: *mut i32,
    out_gen: *mut u64,
) {
    if !out_found.is_null() { unsafe { *out_found = 0; } }
    if !out_ready.is_null() { unsafe { *out_ready = 0; } }
    if !out_gen.is_null() { unsafe { *out_gen = 0; } }
    if dev.is_null() {
        return;
    }
    let d = unsafe { &*dev };
    if let Ok(g) = d.inner.lock() {
        if let Some(entry) = g.backend.transport().ubwc_companions.values().next() {
            if !out_found.is_null() { unsafe { *out_found = 1; } }
            if !out_ready.is_null() { unsafe { *out_ready = i32::from(entry.ready); } }
            if !out_gen.is_null() { unsafe { *out_gen = entry.comp_gen; } }
        }
    }
}


/// NATIVE_METAL_PROFILE_CTRS=1: capture A7xx SP/TP/UCHE perf counters alongside pass profiling.
#[allow(dead_code)]
fn nm_prof_ctrs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("NATIVE_METAL_PROFILE_CTRS").as_deref(), Ok(v) if !v.is_empty() && v != "0"))
}

#[allow(dead_code)]
fn nm_prof_ctrs_geom() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("NATIVE_METAL_PROFILE_CTRS").as_deref(), Ok("3")))
}
