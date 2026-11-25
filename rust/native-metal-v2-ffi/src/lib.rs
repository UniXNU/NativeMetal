//! Coarse-grained C FFI staticlib (`libnative_metal_v2_ffi.a`) for `NativeAdrenoMetalV2.bundle`.
//!
//! Enforces Contract 4:
//! - Coarse-grained calls ONLY (device, resource alloc/import/free, batch submit/wait, priority, status).
//! - EVERY `extern "C"` entry point wraps its body in `std::panic::catch_unwind` (never unwinds across C/ObjC).
//! - ZERO `metal2vulkan`, Vulkan, or Turnip runtime references.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

use backend_xnu_adreno::XnuAdrenoBackend;
use metal_plan::{
    BatchLifecycleManager, CacheAction, CacheOwnershipTracker, CommandPlan, GpuBackendPrimitives,
    MemoryLimits, ResourceAllocRequest, ResourceRegistry, ACCESS_READ, ACCESS_WRITE,
};
use native_metal_schema::{
    BackendKind, CoherencyMode, ImageLayout, NmFenceToken, NmGpuAddress, NmResourceDescriptor,
    NmResourceToken, NmVisibilityContract, PixelFormat, ResourceKind, ADRENO740_CHIP_ID,
    ADRENO740_GMEM_BYTES,
};

#[cfg(target_os = "macos")]
type ActiveTransport = backend_xnu_adreno::transport::iokit::IoKitAdrenoTransport;
#[cfg(not(target_os = "macos"))]
type ActiveTransport = backend_xnu_adreno::transport::MockXnuTransport;

// Direct C ABI symbols provided by `libpm4_a740.a` and `libcompiler_shim.a` when linked into
// `NativeAdrenoMetal.bundle` on macOS (`bl _nm_pm4_a740_emit_batch` — zero indirect PAC hazards).
#[cfg(target_os = "macos")]
#[repr(C)]
struct NmPm4EmitConfig {
    max_dwords_per_ib: u32,
    max_bo_refs_per_ib: u32,
    max_relocs_per_ib: u32,
    max_segments: u32,
}

#[cfg(target_os = "macos")]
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
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn nm_pm4_a740_emit_batch(
        batch_bytes: *const u8,
        batch_len: usize,
        expected_as_generation: u64,
        config: *const NmPm4EmitConfig,
        out_result: *mut NmPm4SegmentedResult,
    ) -> i32;
    fn nm_pm4_a740_result_free(result: *mut NmPm4SegmentedResult);
}

pub const NM_V2_OK: i32 = 0;
pub const NM_V2_ERR_INVALID_ARG: i32 = -1;
pub const NM_V2_ERR_BACKEND: i32 = -2;
pub const NM_V2_ERR_PLAN: i32 = -3;
pub const NM_V2_ERR_EMIT: i32 = -4;
pub const NM_V2_ERR_UNSUPPORTED: i32 = -5;
pub const NM_V2_ERR_FAULT: i32 = -6;
pub const NM_V2_ERR_PANIC: i32 = -99;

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

const VIEW_TOKEN_TAG: u64 = 1u64 << 62;

struct DeviceInner {
    backend: XnuAdrenoBackend<ActiveTransport>,
    registry: ResourceRegistry,
    lifecycle: BatchLifecycleManager,
    cache: CacheOwnershipTracker,
    next_batch_id: u64,
    next_view_seq: u64,
    /// Maps aliased view token id -> owning root BO token (for cache maintenance & non-BO retire).
    view_to_root: BTreeMap<u64, NmResourceToken>,
}

impl DeviceInner {
    fn root_bo_token(&self, tok: NmResourceToken) -> NmResourceToken {
        self.view_to_root.get(&tok.id).copied().unwrap_or(tok)
    }

    fn is_view_token(&self, id: u64) -> bool {
        (id & VIEW_TOKEN_TAG) != 0 || self.view_to_root.contains_key(&id)
    }
}

pub struct NmV2Device {
    inner: Mutex<DeviceInner>,
}

pub struct NmV2CommandBatch {
    plan: Mutex<CommandPlan>,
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
        #[cfg(target_os = "macos")]
        let transport = match backend_xnu_adreno::transport::iokit::IoKitAdrenoTransport::open(
            accelerator_port,
        ) {
            Ok(t) => t,
            Err(_) => return NM_V2_ERR_BACKEND,
        };
        #[cfg(not(target_os = "macos"))]
        let transport = {
            let _ = accelerator_port;
            backend_xnu_adreno::transport::MockXnuTransport::default()
        };

        let backend = match XnuAdrenoBackend::new(transport, 1) {
            Ok(b) => b,
            Err(_) => return NM_V2_ERR_BACKEND,
        };
        let registry = ResourceRegistry::new(backend.address_space_generation(), MemoryLimits::default());
        let dev = Box::new(NmV2Device {
            inner: Mutex::new(DeviceInner {
                backend,
                registry,
                lifecycle: BatchLifecycleManager::new(64),
                cache: CacheOwnershipTracker::default(),
                next_batch_id: 1,
                next_view_seq: 1,
                view_to_root: BTreeMap::new(),
            }),
        });
        unsafe {
            *out_dev = Box::into_raw(dev);
        }
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_device_destroy(dev: *mut NmV2Device) {
    let _ = guard_ffi(|| {
        if !dev.is_null() {
            unsafe {
                drop(Box::from_raw(dev));
            }
        }
        NM_V2_OK
    });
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
                chip_id: if di.chip_id != 0 { di.chip_id } else { ADRENO740_CHIP_ID },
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
        let Ok(g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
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
        NM_V2_OK
    })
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
        if dev.is_null() || out_res.is_null() || size_bytes == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let req = ResourceAllocRequest {
            kind: if kind == 0 { ResourceKind::Buffer as u16 } else { kind },
            size_bytes,
            align_bytes: align_bytes.max(4096),
            layout: ImageLayout::Linear as u16,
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
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: if host_import_addr != 0 {
                Some(host_import_addr)
            } else {
                None
            },
        };
        let desc = match g.backend.allocate_or_import(&req) {
            Ok(d) => d,
            Err(_) => return NM_V2_ERR_BACKEND,
        };
        if g.registry.register_resource(desc, None, None).is_err() {
            let _ = g.backend.free_bo(desc.token);
            return NM_V2_ERR_PLAN;
        }
        let cpu_ptr = g
            .backend
            .bo_cpu_ptr(desc.token)
            .map(|(p, _)| p.cast::<c_void>())
            .unwrap_or(core::ptr::null_mut());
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
        NM_V2_OK
    })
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
        if dev.is_null() || out_res.is_null() || parent_id == 0 || view_size_bytes == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let parent_tok = token_from_raw(parent_id, parent_gen, parent_kind, parent_flags);
        let parent_desc = match g.registry.get_live(parent_tok) {
            Ok(r) => r.descriptor,
            Err(_) => return NM_V2_ERR_PLAN,
        };
        let Some(end_off) = byte_offset.checked_add(view_size_bytes) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        if end_off > parent_desc.gpu_addr.size_bytes {
            return NM_V2_ERR_INVALID_ARG;
        }
        let Some(view_va) = parent_desc.gpu_addr.va.checked_add(byte_offset) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let root_tok = g.root_bo_token(parent_tok);
        let root_cpu_ptr = g
            .backend
            .bo_cpu_ptr(root_tok)
            .map(|(p, sz)| {
                let root_va = g
                    .backend
                    .bo_descriptor(root_tok)
                    .map(|d| d.gpu_addr.va)
                    .unwrap_or(view_va);
                let total_off = view_va.saturating_sub(root_va) as usize;
                if total_off.saturating_add(view_size_bytes as usize) <= sz {
                    unsafe { p.add(total_off).cast::<c_void>() }
                } else {
                    core::ptr::null_mut()
                }
            })
            .unwrap_or(core::ptr::null_mut());

        let seq = g.next_view_seq;
        g.next_view_seq += 1;
        let view_tok = NmResourceToken {
            id: VIEW_TOKEN_TAG | seq,
            generation: parent_desc.token.generation,
            kind: if view_kind == 0 {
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
            layout: ImageLayout::Linear as u16,
            pixel_format,
            width,
            height,
            stride_bytes,
        };
        if g.registry
            .register_resource(view_desc, Some(parent_tok), None)
            .is_err()
        {
            return NM_V2_ERR_PLAN;
        }
        g.view_to_root.insert(view_tok.id, root_tok);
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
    })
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
        if dev.is_null() || token_id == 0 {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        let is_view = g.is_view_token(token_id);
        match g.registry.request_destroy(tok) {
            Ok(true) => {
                // Zero active GPU leases -> immediately safe to retire!
                // Views never free the parent's kernel BO.
                if is_view {
                    g.view_to_root.remove(&token_id);
                } else {
                    let _ = g.backend.free_bo(tok);
                }
                NM_V2_OK
            }
            Ok(false) => NM_V2_OK, // Deferred until GPU completion retires its fence!
            Err(_) => NM_V2_ERR_PLAN,
        }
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
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        let root_tok = g.root_bo_token(tok);
        g.cache.mark_cpu_written(tok);
        if root_tok != tok {
            g.cache.mark_cpu_written(root_tok);
        }
        NM_V2_OK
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
        let tok = token_from_raw(token_id, token_generation, token_kind, token_flags);
        let desc = match g.registry.get_live(tok) {
            Ok(r) => r.descriptor,
            Err(_) => return NM_V2_ERR_PLAN,
        };
        if g.cache.prepare_for_cpu_read(&desc) == CacheAction::MakeCpuVisible(tok) {
            let root_tok = g.root_bo_token(tok);
            if g.backend.make_cpu_visible(root_tok).is_err() {
                return NM_V2_ERR_BACKEND;
            }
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
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let bid = g.next_batch_id;
        g.next_batch_id += 1;
        let plan = CommandPlan::new(bid, BackendKind::XnuAdreno, 0, 1);
        let batch = Box::new(NmV2CommandBatch {
            plan: Mutex::new(plan),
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
    guard_ffi(|| {
        if batch.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let b = unsafe { &*batch };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let mut ordered: Vec<(u32, NmResourceToken, u64)> = Vec::new();
        if bound_count > 0
            && !bound_token_ids.is_null()
            && !bound_token_gens.is_null()
            && !bound_token_kinds.is_null()
        {
            for i in 0..bound_count as usize {
                let id = unsafe { *bound_token_ids.add(i) };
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
                if id != 0 {
                    ordered.push((slot, token_from_raw(id, generation, kind, 0), offset));
                }
            }
        }
        ordered.sort_by_key(|&(slot, _, _)| slot);
        let bound: Vec<(NmResourceToken, u32)> = ordered
            .iter()
            .map(|&(_, tok, _)| (tok, ACCESS_READ | ACCESS_WRITE))
            .collect();
        let pc = if push_const_bytes > 0 && !push_consts.is_null() {
            unsafe { core::slice::from_raw_parts(push_consts, push_const_bytes as usize).to_vec() }
        } else {
            Vec::new()
        };
        p.dispatch_compute([gx, gy, gz], [lx, ly, lz], None, bound, pc);
        NM_V2_OK
    })
}

/// Freezes the planned batch -> validates -> runs C++ `pm4-a740` emitter -> flushes required
/// host-import caches -> submits segmented IBs to XNU `AGXAccelerator` -> returns fence value!
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_batch_commit(
    dev: *mut NmV2Device,
    batch: *mut NmV2CommandBatch,
    out_fence_value: *mut u64,
) -> i32 {
    guard_ffi(|| {
        if dev.is_null() || batch.is_null() || out_fence_value.is_null() {
            return NM_V2_ERR_INVALID_ARG;
        }
        let d = unsafe { &*dev };
        let b = unsafe { &*batch };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_FAULT;
        };
        let Ok(mut p) = b.plan.lock() else {
            return NM_V2_ERR_FAULT;
        };

        let as_gen = g.backend.address_space_generation();
        let next_id = g.next_batch_id;
        g.next_batch_id += 1;
        let taken_plan = core::mem::replace(
            &mut *p,
            CommandPlan::new(next_id, BackendKind::XnuAdreno, 0, 1),
        );
        let frozen = {
            let DeviceInner {
                ref registry,
                ref mut cache,
                ..
            } = *g;
            match taken_plan.freeze_to_batch(registry, cache, as_gen) {
                Ok(f) => f,
                Err(_) => return NM_V2_ERR_PLAN,
            }
        };

        // Perform explicit cache cleans BEFORE submit ONLY for resources whose contract requires it.
        for action in &frozen.required_cache_actions {
            if let CacheAction::MakeGpuVisible(tok) = *action {
                let root_tok = g.root_bo_token(tok);
                if g.backend.make_gpu_visible(root_tok).is_err() {
                    return NM_V2_ERR_BACKEND;
                }
            }
        }

        // Emit A740 PM4 IB segments via C++ `pm4-a740` on macOS (or NOP IB in Linux host CI mock).
        #[cfg(target_os = "macos")]
        let fence = {
            let cfg = NmPm4EmitConfig {
                max_dwords_per_ib: 16384,
                max_bo_refs_per_ib: 256,
                max_relocs_per_ib: 1024,
                max_segments: 128,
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
            };
            let rc = unsafe {
                nm_pm4_a740_emit_batch(
                    frozen.batch_bytes.as_ptr(),
                    frozen.batch_bytes.len(),
                    as_gen,
                    &cfg,
                    &mut seg_res,
                )
            };
            if rc != 0 {
                return NM_V2_ERR_EMIT;
            }
            let submit_res = if seg_res.segment_count == 0 {
                // Empty batch: emit a minimal CP_NOP IB so fence ordering still advances cleanly.
                let nop = [0x7010_0001u32, 0u32];
                g.backend.submit_ibs(&[&nop], None, 5_000_000_000)
            } else {
                let all_words = unsafe {
                    core::slice::from_raw_parts(seg_res.words, seg_res.word_count as usize)
                };
                let segs = unsafe {
                    core::slice::from_raw_parts(seg_res.segments, seg_res.segment_count as usize)
                };
                let slices: Vec<&[u32]> = segs
                    .iter()
                    .filter(|s| s.word_count > 0)
                    .map(|s| {
                        let start = s.word_offset as usize;
                        let end = start + s.word_count as usize;
                        &all_words[start..end]
                    })
                    .collect();
                if slices.is_empty() {
                    let nop = [0x7010_0001u32, 0u32];
                    g.backend.submit_ibs(&[&nop], None, 5_000_000_000)
                } else {
                    g.backend.submit_ibs(&slices, None, 5_000_000_000)
                }
            };
            unsafe {
                nm_pm4_a740_result_free(&mut seg_res);
            }
            match submit_res {
                Ok(f) => f,
                Err(_) => return NM_V2_ERR_BACKEND,
            }
        };

        #[cfg(not(target_os = "macos"))]
        let fence = {
            let nop = [0x7010_0001u32, 0u32];
            match g.backend.submit_ibs(&[&nop], None, 5_000_000_000) {
                Ok(f) => f,
                Err(_) => return NM_V2_ERR_BACKEND,
            }
        };

        let track_res = {
            let DeviceInner {
                ref mut registry,
                ref mut lifecycle,
                ..
            } = *g;
            lifecycle.track_submitted(registry, &frozen, fence)
        };
        if track_res.is_err() {
            return NM_V2_ERR_PLAN;
        }
        unsafe {
            *out_fence_value = fence.value;
        }
        NM_V2_OK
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

        // On macOS Tunnel mode, sleep inside kernel WAIT_FENCE WITHOUT holding `d.inner`
        // so background completion threads never starve main-thread alloc/commit calls (#179.4).
        #[cfg(target_os = "macos")]
        {
            let wait_info = {
                let Ok(g) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                (
                    g.backend.transport().wait_fence_handle(),
                    g.backend.queue_id() as u32,
                    g.backend.address_space_generation(),
                )
            };
            let (tunnel_handle, queue_id, as_gen) = wait_info;
            if let Some((connect, selector)) = tunnel_handle {
                if backend_xnu_adreno::transport::iokit::wait_fence_tunnel_raw(
                    connect,
                    selector,
                    fence_value,
                    timeout_ns,
                )
                .is_err()
                {
                    return NM_V2_ERR_FAULT;
                }
                let Ok(mut g) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                if g.backend.poll_status().is_err() {
                    return NM_V2_ERR_FAULT;
                }
                let fence = NmFenceToken::new(
                    BackendKind::XnuAdreno as u32,
                    queue_id,
                    as_gen,
                    fence_value,
                );
                let _ = g.backend.retire(fence);
                let retired_tokens = {
                    let DeviceInner {
                        ref mut registry,
                        ref mut lifecycle,
                        ..
                    } = *g;
                    lifecycle.on_gpu_completion(registry, fence)
                };
                for tok in retired_tokens {
                    if g.is_view_token(tok.id) {
                        g.view_to_root.remove(&tok.id);
                    } else {
                        let _ = g.backend.free_bo(tok);
                    }
                }
                return NM_V2_OK;
            }
            // Mailbox fallback: poll in short 2ms slices releasing `d.inner` between slices.
            let start = std::time::Instant::now();
            let deadline = std::time::Duration::from_nanos(timeout_ns);
            loop {
                let Ok(mut g) = d.inner.lock() else {
                    return NM_V2_ERR_FAULT;
                };
                let fence = NmFenceToken::new(
                    BackendKind::XnuAdreno as u32,
                    g.backend.queue_id() as u32,
                    g.backend.address_space_generation(),
                    fence_value,
                );
                let slice_ns = timeout_ns.min(2_000_000);
                match g.backend.wait(fence, slice_ns) {
                    Ok(_) => {
                        let _ = g.backend.retire(fence);
                        let retired_tokens = {
                            let DeviceInner {
                                ref mut registry,
                                ref mut lifecycle,
                                ..
                            } = *g;
                            lifecycle.on_gpu_completion(registry, fence)
                        };
                        for tok in retired_tokens {
                            if g.is_view_token(tok.id) {
                                g.view_to_root.remove(&tok.id);
                            } else {
                                let _ = g.backend.free_bo(tok);
                            }
                        }
                        return NM_V2_OK;
                    }
                    Err(backend_xnu_adreno::XnuAdrenoError::IoKitError { status, .. })
                        if status == -536_870_186 && start.elapsed() < deadline =>
                    {
                        // kIOReturnTimeout: drop lock and yield briefly so main thread proceeds.
                        drop(g);
                        std::thread::sleep(std::time::Duration::from_micros(500));
                    }
                    Err(_) => return NM_V2_ERR_FAULT,
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            let Ok(mut g) = d.inner.lock() else {
                return NM_V2_ERR_FAULT;
            };
            let fence = NmFenceToken::new(
                BackendKind::XnuAdreno as u32,
                g.backend.queue_id() as u32,
                g.backend.address_space_generation(),
                fence_value,
            );
            if g.backend.wait(fence, timeout_ns).is_err() {
                return NM_V2_ERR_FAULT;
            }
            let _ = g.backend.retire(fence);
            let retired_tokens = {
                let DeviceInner {
                    ref mut registry,
                    ref mut lifecycle,
                    ..
                } = *g;
                lifecycle.on_gpu_completion(registry, fence)
            };
            for tok in retired_tokens {
                if g.is_view_token(tok.id) {
                    g.view_to_root.remove(&tok.id);
                } else {
                    let _ = g.backend.free_bo(tok);
                }
            }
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
    let bpp = metal_plan::bytes_per_pixel(pixel_format).max(1);
    let align = metal_plan::required_linear_row_alignment(pixel_format).max(64);
    let raw = width.max(1).saturating_mul(bpp);
    let rem = raw % align;
    if rem == 0 { raw } else { raw.saturating_add(align - rem) }
}

/// Exact bytes per pixel for a schema `PixelFormat` code (`0` if unsupported/unknown).
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_bytes_per_pixel(pixel_format: u16) -> u32 {
    metal_plan::bytes_per_pixel(pixel_format)
}

/// Maps Apple `MTLPixelFormat` numeric code -> `PixelFormat` schema code.
#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_map_mtl_pixel_format(mtl_fmt: u64) -> u16 {
    match mtl_fmt {
        10 => PixelFormat::R8Unorm as u16,              // MTLPixelFormatR8Unorm
        30 => PixelFormat::Rg8Unorm as u16,             // MTLPixelFormatRG8Unorm
        70 => PixelFormat::Rgba8Unorm as u16,           // MTLPixelFormatRGBA8Unorm
        71 => PixelFormat::Rgba8UnormSrgb as u16,       // MTLPixelFormatRGBA8Unorm_sRGB
        80 => PixelFormat::Bgra8Unorm as u16,           // MTLPixelFormatBGRA8Unorm
        81 => PixelFormat::Bgra8UnormSrgb as u16,       // MTLPixelFormatBGRA8Unorm_sRGB
        90 => PixelFormat::Rgb10A2Unorm as u16,         // MTLPixelFormatRGB10A2Unorm
        115 => PixelFormat::Rgba16Float as u16,         // MTLPixelFormatRGBA16Float
        252 => PixelFormat::Depth32Float as u16,        // MTLPixelFormatDepth32Float
        260 => PixelFormat::Depth32FloatStencil8 as u16,// MTLPixelFormatDepth32Float_Stencil8
        _ => PixelFormat::None as u16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_device_resource_blit_commit_wait_and_deferred_destroy() {
        let mut dev: *mut NmV2Device = core::ptr::null_mut();
        assert_eq!(nm_v2_device_create(0, &mut dev), NM_V2_OK);
        assert!(!dev.is_null());

        let mut info = NmV2DeviceInfo::default();
        assert_eq!(nm_v2_device_get_info(dev, &mut info), NM_V2_OK);
        assert_eq!(info.chip_id, ADRENO740_CHIP_ID);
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

        nm_v2_device_destroy(dev);
    }
}
