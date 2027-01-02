// SPDX-License-Identifier: BSD-2-Clause-Patent
//! macOS / XNU `NativeAdrenoABI` v2 backend implementing Contract 1 (`GpuBackendPrimitives`).
//!
//! Coherency Contract (explicit, zero guessing):
//! - Owned BOs when `NativeAdrenoParamsOwnedCoherent` is reported: mapped WB inner-shareable
//!   (`writeback=1, shareability=3`), `CoherencyMode::OwnedCoherent`, ZERO CPU cache maintenance.
//! - Imported `IOSurface` / host-pinned BOs (`BoImport`): GPU non-cacheable (`writeback=0,
//!   shareability=2`), `CoherencyMode::HostImportExplicitMaint`, explicit ARM64 `dc cvac` (clean)
//!   before GPU use and `dc civac` (clean+invalidate) after GPU writes.

pub mod abi;
pub mod transport;

use core::sync::atomic::{fence, AtomicU32, Ordering};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use metal_plan::{GpuBackendPrimitives, ResourceAllocRequest};
use native_metal_schema::{
    is_supported_adreno_chip, visibility_flags, BackendKind, CoherencyMode, NmFenceToken,
    NmGpuAddress, NmResourceDescriptor, NmResourceToken, NmVisibilityContract,
    ADRENO740_PAGE_BYTES,
};

use crate::abi::{
    access_flags, as_bytes, as_bytes_mut, manifest_flags, map_flag, map_perm, method, params_flags,
    status_page, NativeAdrenoAbiBoAlloc, NativeAdrenoAbiBoAllocReply, NativeAdrenoAbiBoCpuMap,
    NativeAdrenoAbiBoCpuMapReply, NativeAdrenoAbiBoCpuUnmap, NativeAdrenoAbiBoFree,
    NativeAdrenoAbiBoImport, NativeAdrenoAbiBoMap, NativeAdrenoAbiBoMapReply,
    NativeAdrenoAbiMapCompanion, NativeAdrenoAbiMapCompanionReply, NativeAdrenoAbiUnmapCompanion,
    NativeAdrenoAbiDeviceInfo, NativeAdrenoAbiMetadata, NativeAdrenoAbiParams,
    NativeAdrenoAbiPriority,
    NativeAdrenoAbiQueue, NativeAdrenoAbiQueueReply, NativeAdrenoAbiStatus, NativeAdrenoAbiSubmit,
    NativeAdrenoAbiSubmitAccess, NativeAdrenoAbiSubmitAccessLegacy, NativeAdrenoAbiSubmitBuffer,
    NativeAdrenoAbiSubmitManifest, NativeAdrenoAbiSubmitManifestFlexHdr, NativeAdrenoAbiSubmitReply,
    NativeAdrenoAbiSubmitScoped,
    NativeAdrenoAbiTimestamp, NativeAdrenoAbiWaitFence, NativeAdrenoSharedStatus, NgpMode,
    NATIVE_ADRENO_ABI_MAX_BUFFERS, NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES, NATIVE_ADRENO_ABI_METADATA_BYTES,
    NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS,
    NATIVE_ADRENO_ABI_VERSION, NATIVE_ADRENO_HANDOFF_BASE, NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS,
    NGP_METHOD_MODE,
};
use crate::transport::XnuAdrenoTransport;

/// `kIOReturnAborted` (`0xe000_02eb`): returned from Methods 19/21 strictly on a pre-submission
/// scanout-protection / system-sleep display-cancel rejection when `SCANOUT_CANCEL_RETURN` is set.
pub const K_IORETURN_ABORTED: i32 = 0xe000_02ebu32 as i32;

/// Host-imported BO access metadata for kernel Method 19 `SubmitManifest` (`OPT-A1` + `P0-B1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopedImportAccess {
    pub token: NmResourceToken,
    pub is_write: bool,
    /// `0` = untracked (kernel always cleans); nonzero = `bit63 | ((cpu_gen & 0x7fff_ffff) << 32) | seed`.
    pub cpu_tag: u64,
}

/// Intra-BO IB2 relocation entry patching `CP_INDIRECT_BUFFER` (0x3f) payload[0..2] (`IB_BASE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ib2Patch {
    /// Word offset within `ib1_words` to `CP_INDIRECT_BUFFER` payload[0] (`IB_BASE_LO`).
    pub ib1_word_offset: u32,
    /// Word offset within `ib2_words` of the target IB2 body.
    pub ib2_word_offset: u32,
    /// Dword count of the target IB2 body (`1..=0xFFFFF`).
    pub ib2_word_count: u32,
}

/// Single IB1 segment with optional intra-BO IB2 bodies packed after IB1 inside the same BO.
#[derive(Debug, Clone, Copy)]
pub struct IbSubmitSegment<'a> {
    pub ib1_words: &'a [u32],
    pub ib2_words: &'a [u32],
    pub ib2_patches: &'a [Ib2Patch],
}

/// P2: Pre-reserved contiguous window inside `Pm4RingArena` for zero-copy C++ direct emission.
#[derive(Debug, Clone, Copy)]
pub struct DirectRingWindow {
    pub slice_start: usize,
    pub cpu_ptr: *mut u8,
    pub gpu_iova: u64,
    pub capacity_bytes: usize,
    pub as_generation: u64,
}

// SAFETY: Exclusively owned by the single thread that set `pm4_ring_direct_pinned == true`
// under `DeviceInner`; no concurrent submit, retire-reset, or purge mutates `pm4_ring` while pinned.
unsafe impl Send for DirectRingWindow {}

/// Exact A7XX PM4 Type-7 packet header for `CP_INDIRECT_BUFFER` (opcode `0x3f`, count `3`).
pub const CP_INDIRECT_BUFFER_PKT7_HDR_3: u32 = 0x70bf_8003;
/// Exact A7XX PM4 Type-7 packet header for `CP_SET_DRAW_STATE` (opcode `0x43`, count `3`).
pub const CP_SET_DRAW_STATE_PKT7_HDR_3: u32 = 0x7043_8003;

/// Compute exact A7XX PM4 Type-7 packet header for `CP_SET_DRAW_STATE` (opcode `0x43`) with
/// payload count `cnt` (3 * N, N = 1..=32).
#[inline]
const fn cp_set_draw_state_pkt7_hdr(cnt: u32) -> u32 {
    let cnt_par = ((cnt.count_ones() ^ 1) & 1) << 15;
    0x7043_0000 | cnt_par | (cnt & 0x7FFF)
}

/// Validate that `ib2_words[dst_w..dst_w+2]` is the VA placeholder of entry `k` (0..32) inside a
/// single-entry or coalesced multi-entry `CP_SET_DRAW_STATE` PKT7 whose header word lies in
/// `ib2_words` and whose w0 count matches `target_dw`.
#[inline]
fn is_valid_ib2_sds_patch(ib2_words: &[u32], dst_w: usize, target_dw: u32) -> bool {
    if dst_w < 2 || dst_w + 2 > ib2_words.len() {
        return false;
    }
    if (ib2_words[dst_w - 1] & 0xFFFF) != target_dw {
        return false;
    }
    if ib2_words[dst_w - 2] == CP_SET_DRAW_STATE_PKT7_HDR_3 {
        return true;
    }
    let mut k: usize = 0;
    while k < 32 {
        let back = 2 + k * 3;
        if dst_w < back {
            break;
        }
        let hdr = ib2_words[dst_w - back];
        let cnt = (hdr & 0x7FFF) as usize;
        if cnt >= (k + 1) * 3 && cnt <= 96 && (cnt % 3) == 0 {
            if hdr == cp_set_draw_state_pkt7_hdr(cnt as u32) {
                return true;
            }
        }
        k += 1;
    }
    false
}
/// High-bit flag on `Ib2Patch::ib1_word_offset` indicating the patch destination lies inside
/// `ib2_words` (e.g. a `CP_SET_DRAW_STATE` packet inside a GMEM draw body IB2) rather than IB1.
pub const IB2_PATCH_IN_IB2_FLAG: u32 = 0x8000_0000;
/// Exact A7XX PM4 Type-7 packet header for `CP_LOAD_STATE6_FRAG` (opcode `0x34`, count `3`).
pub const CP_LOAD_STATE6_FRAG_PKT7_HDR_3: u32 = 0x7034_8003;
/// Exact A7XX PM4 Type-4 packet header for `REG_A6XX_SP_PS_TEXMEMOBJ_BASE` (`0xa9e4`, count `2`).
pub const SP_PS_TEXMEMOBJ_BASE_PKT4_HDR_2: u32 = 0x48a9_e402;
const CP_LOAD_STATE6_FS_TEX_INDIRECT_MASK: u32 = 0x003F_C000;
const CP_LOAD_STATE6_FS_TEX_INDIRECT_VAL: u32 = 0x0012_4000;
const IB2_BLOCK_ALIGN_BYTES: usize = 64;
const IB2_MAX_DWORDS: u32 = 0x000F_FFFF;
const MIN_POOLED_IB_BUCKET_BYTES: u64 = 16 * 1024;

#[inline]
fn ib_pool_bucket_size(aligned_sz: u64) -> u64 {
    if aligned_sz <= MAX_SINGLE_POOLED_IB_BYTES {
        aligned_sz
            .max(MIN_POOLED_IB_BUCKET_BYTES)
            .next_power_of_two()
            .min(MAX_SINGLE_POOLED_IB_BYTES)
    } else {
        aligned_sz
    }
}

#[derive(Debug, Clone, Copy)]
struct SharedStatusPagePtr(*const NativeAdrenoSharedStatus);

// SAFETY: Points to a read-only kernel-mapped shared status page (or stable heap mock in tests),
// accessed exclusively via atomic seqlock loads until unmapped in Drop.
unsafe impl Send for SharedStatusPagePtr {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XnuAdrenoError {
    ConnectionClosed,
    InvalidArgument(&'static str),
    AbiMismatch(&'static str),
    UnsupportedChip(u32),
    UnsupportedMethod(u32),
    InvalidBoHandle,
    VaSpaceExhausted,
    IoKitError { method: u32, status: i32 },
    GpuFault { faults_before: u64, faults_after: u64 },
    GpuSuspended { suspends_before: u64, suspends_after: u64 },
    EmptySubmission,
    TooManyIbs(usize),
}

#[derive(Debug)]
struct XnuBo {
    token: NmResourceToken,
    handle: u64,
    iova: u64,
    size_bytes: u64,
    as_generation: u64,
    cpu_ptr: Option<*mut u8>,
    cpu_token: Option<u32>,
    is_imported: bool,
    descriptor: NmResourceDescriptor,
}

// SAFETY: `XnuAdrenoBackend` owns all mapped BO views exclusively (`&mut self`).
unsafe impl Send for XnuBo {}

#[derive(Debug)]
struct PendingIbBo {
    fence: NmFenceToken,
    handle: u64,
    iova: u64,
    size_bytes: u64,
    as_generation: u64,
    cpu_token: Option<u32>,
    cpu_ptr: Option<*mut u8>,
}

unsafe impl Send for PendingIbBo {}

/// Bounded fence-retired IB BO pool entry (Stage B Run #9 Phase 5 120 Hz win):
/// eliminates per-submit `BO_ALLOC`/`BO_MAP`/`BO_CPU_MAP`/`BO_CPU_UNMAP`/`BO_FREE` syscalls
/// while strictly bounding peak wired memory and purging on fault/suspend/pressure/drop.
#[derive(Debug)]
struct PooledIbBo {
    handle: u64,
    iova: u64,
    size_bytes: u64,
    as_generation: u64,
    cpu_token: u32,
    cpu_ptr: *mut u8,
    retired_at: Instant,
}

unsafe impl Send for PooledIbBo {}

#[derive(Debug, Clone, Copy)]
struct QuarantinedRawBo {
    token: NmResourceToken,
    handle: u64,
    iova_range: Option<(u64, u64)>,
    cpu_token: u32,
    cpu_ptr: *mut u8,
    /// True when the FFI layer tracks this token in `pending_bo_free_retries` (and possibly
    /// `pending_ex_roots`) for retirement-receipt accounting. Generic `retry_quarantined_raw_bos`
    /// skips tracked entries so `retry_pending_bo_frees` retains exclusive ownership.
    tracked: bool,
}

unsafe impl Send for QuarantinedRawBo {}

const MAX_POOLED_IB_BOS: usize = 24;
#[cfg(any(test, not(any(target_os = "macos", target_os = "ios"))))]
const MAX_POOLED_IB_BYTES: u64 = 8 * 1024 * 1024;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test)))]
const MAX_POOLED_IB_BYTES_WS: u64 = 4 * 1024 * 1024;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test)))]
const MAX_POOLED_IB_BYTES_CLIENT: u64 = 8 * 1024 * 1024;
const MAX_SINGLE_POOLED_IB_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(test)))]
fn is_window_server_process() -> bool {
    static IS_WS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_WS.get_or_init(|| unsafe {
        unsafe extern "C" {
            fn getprogname() -> *const core::ffi::c_char;
        }
        let p = getprogname();
        if p.is_null() {
            return false;
        }
        let name = core::ffi::CStr::from_ptr(p).to_bytes();
        name == b"WindowServer" || name == b"backboardd"
    })
}

/// Coalescing free-list IOVA allocator preventing VA exhaustion across 1000x/desktop loops (#179.3).
#[derive(Debug, Clone)]
struct IovaAllocator {
    /// Non-overlapping, non-adjacent free intervals: `start_va -> length_bytes`.
    free_ranges: BTreeMap<u64, u64>,
}

impl IovaAllocator {
    fn new(va_start: u64, va_size: u64) -> Result<Self, XnuAdrenoError> {
        if va_size == 0 || va_start.checked_add(va_size).is_none() {
            return Err(XnuAdrenoError::VaSpaceExhausted);
        }
        let mut free_ranges = BTreeMap::new();
        free_ranges.insert(va_start, va_size);
        Ok(Self { free_ranges })
    }

    fn alloc(&mut self, size: u64, align: u64) -> Result<u64, XnuAdrenoError> {
        let page = u64::from(ADRENO740_PAGE_BYTES);
        let min_align = align.max(page);
        if size == 0 || !min_align.is_power_of_two() {
            return Err(XnuAdrenoError::InvalidArgument("invalid IOVA alloc size/align"));
        }
        let aligned_size = size
            .checked_add(page - 1)
            .map(|v| (v / page) * page)
            .ok_or(XnuAdrenoError::VaSpaceExhausted)?;

        // Align >= 2 MiB BOs to 2 MiB (bottom-up) for SMMU L2 2 MiB block descriptors,
        // and >= 64 KiB BOs to 64 KiB for L3 CONTIGUOUS (bit 52) TLB coalescing.
        // Allocate < 2 MiB BOs top-down when the VA aperture is large (>= 1 GiB) so
        // empty L3 tables from small BOs never collide with 2 MiB L2 block slots.
        // If fragmented VA space cannot satisfy the preferred alignment, gracefully retry
        // with smaller alignments down to `min_align` (>= 4 KiB page alignment) before OOM.
        const ALIGN_2M: u64 = 2 << 20;
        const ALIGN_64K: u64 = 64 << 10;
        let (pref_align, top_down) = if aligned_size >= ALIGN_2M {
            (min_align.max(ALIGN_2M), false)
        } else {
            let pref = if aligned_size >= ALIGN_64K {
                min_align.max(ALIGN_64K)
            } else {
                min_align
            };
            let td = self
                .free_ranges
                .values()
                .next_back()
                .copied()
                .unwrap_or(0)
                >= (1u64 << 30)
                || self.free_ranges.keys().next_back().copied().unwrap_or(0) >= (1u64 << 32);
            (pref, td)
        };

        let mut align_candidates = [0u64; 3];
        let mut n_candidates = 0usize;
        for cand in [pref_align, ALIGN_64K.max(min_align), min_align] {
            if cand <= pref_align
                && cand >= min_align
                && !align_candidates[..n_candidates].contains(&cand)
            {
                align_candidates[n_candidates] = cand;
                n_candidates += 1;
            }
        }

        // The CP firmware loses the carry into the high 32 bits when it restores an IB1 after a
        // preemption, so nothing that can hold an IB1 may span two 4 GiB ranges (Mesa 118ec7f45b13,
        // cc656a6ce1ec). Larger BOs never hold command streams.
        const FOUR_GIB: u64 = 1 << 32;
        const MAX_COMMAND_BO: u64 = 16 << 20;
        let spans_4g = |va: u64| {
            aligned_size <= MAX_COMMAND_BO
                && va
                    .checked_add(aligned_size - 1)
                    .is_some_and(|last| (va ^ last) >= FOUR_GIB)
        };

        let mut chosen: Option<(u64, u64, u64)> = None;
        for &a in &align_candidates[..n_candidates] {
            if top_down {
                for (&start, &len) in self.free_ranges.iter().rev() {
                    let end = start.saturating_add(len);
                    if end < aligned_size {
                        continue;
                    }
                    let mut aligned_start = (end - aligned_size) & !(a - 1);
                    if spans_4g(aligned_start) {
                        let boundary = (aligned_start + aligned_size - 1) & !(FOUR_GIB - 1);
                        aligned_start = (boundary - aligned_size) & !(a - 1);
                    }
                    if aligned_start >= start {
                        chosen = Some((start, len, aligned_start));
                        break;
                    }
                }
            }
            if chosen.is_none() {
                for (&start, &len) in &self.free_ranges {
                    let end = start.saturating_add(len);
                    let Some(mut aligned_start) = start.checked_add(a - 1).map(|v| v & !(a - 1))
                    else {
                        continue;
                    };
                    if spans_4g(aligned_start) {
                        aligned_start = (aligned_start + aligned_size - 1) & !(FOUR_GIB - 1);
                    }
                    let Some(alloc_end) = aligned_start.checked_add(aligned_size) else {
                        continue;
                    };
                    if alloc_end <= end {
                        chosen = Some((start, len, aligned_start));
                        break;
                    }
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let (orig_start, orig_len, aligned_start) =
            chosen.ok_or(XnuAdrenoError::VaSpaceExhausted)?;
        self.free_ranges.remove(&orig_start);
        if aligned_start > orig_start {
            self.free_ranges.insert(orig_start, aligned_start - orig_start);
        }
        let alloc_end = aligned_start + aligned_size;
        let orig_end = orig_start + orig_len;
        if alloc_end < orig_end {
            self.free_ranges.insert(alloc_end, orig_end - alloc_end);
        }
        Ok(aligned_start)
    }

    fn free(&mut self, addr: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut new_start = addr;
        let mut new_end = addr.saturating_add(size);

        // Coalesce with immediately preceding free interval if contiguous.
        if let Some((&prev_start, &prev_len)) = self.free_ranges.range(..=new_start).next_back() {
            let prev_end = prev_start.saturating_add(prev_len);
            if prev_end >= new_start {
                self.free_ranges.remove(&prev_start);
                new_start = prev_start.min(new_start);
                new_end = prev_end.max(new_end);
            }
        }

        // Coalesce with any immediately following contiguous/overlapping free intervals.
        loop {
            let next = self
                .free_ranges
                .range(new_start..=new_end)
                .next()
                .map(|(&s, &l)| (s, l));
            let Some((next_start, next_len)) = next else {
                break;
            };
            self.free_ranges.remove(&next_start);
            new_end = new_end.max(next_start.saturating_add(next_len));
        }

        self.free_ranges.insert(new_start, new_end - new_start);
    }

    fn free_bytes(&self) -> u64 {
        self.free_ranges.values().copied().sum()
    }

    #[cfg(test)]
    fn free_interval_count(&self) -> usize {
        self.free_ranges.len()
    }
}

/// Explicit ARM64 cache-line maintenance (64B CTR_EL0.DminLine safe stride).
#[inline]
fn arm64_clean_dcache_range(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if ptr.is_null() || len == 0 {
            return;
        }
        const LINE: usize = 64;
        let start = (ptr as usize) & !(LINE - 1);
        let end = (ptr as usize).saturating_add(len);
        let mut cur = start;
        while cur < end {
            core::arch::asm!("dc cvac, {0}", in(reg) cur, options(nostack, preserves_flags));
            cur = cur.saturating_add(LINE);
        }
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ptr, len);
    }
}

#[inline]
fn arm64_clean_invalidate_dcache_range(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if ptr.is_null() || len == 0 {
            return;
        }
        const LINE: usize = 64;
        let start = (ptr as usize) & !(LINE - 1);
        let end = (ptr as usize).saturating_add(len);
        let mut cur = start;
        while cur < end {
            core::arch::asm!("dc civac, {0}", in(reg) cur, options(nostack, preserves_flags));
            cur = cur.saturating_add(LINE);
        }
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ptr, len);
    }
}

const PM4_RING_BYTES: usize = 4 * 1024 * 1024;
const PM4_RING_INITIAL_BYTES_CLIENT: usize = 256 * 1024;
const PM4_RING_MAX_SUBMIT_BYTES: usize = 2 * 1024 * 1024;
const PM4_RING_MIN_FREE_IOVA: u64 = 16 * 1024 * 1024;

struct Pm4RingSpan {
    fence: NmFenceToken,
    start: usize,
    _len: usize,
}

struct Pm4RingArena {
    handle: u64,
    iova: u64,
    size_bytes: usize,
    as_generation: u64,
    cpu_token: u32,
    cpu_ptr: *mut u8,
    tail: usize,
    in_flight: VecDeque<Pm4RingSpan>,
    pending_purge: bool,
    last_used: Instant,
}

// SAFETY: Access to `Pm4RingArena` is strictly serialized under `XnuAdrenoBackend` (`&mut self`).
unsafe impl Send for Pm4RingArena {}

#[inline]
fn arm64_release_store_barrier() {
    fence(Ordering::Release);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dsb ishst", options(nostack, preserves_flags));
    }
}

#[inline]
pub fn clean_dcache_range_unlocked(ptr: usize, len: usize) {
    if ptr != 0 && len > 0 {
        arm64_clean_dcache_range(ptr as *const u8, len);
    }
}

#[derive(Clone, Copy)]
struct PreparedSegRange {
    ib1_byte_len: usize,
    total_bytes: usize,
    aligned_64: usize,
    placed_start: usize,
    placed_end: usize,
    patch_start: usize,
    patch_end: usize,
}

// A connection name, queue ID or generation can be reused. Outstanding
// preparations keep this identity unique across backend moves and drops.
struct BackendOwner {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    tunnel: Option<(u32, u32)>,
}

pub struct XnuAdrenoBackend<T: XnuAdrenoTransport> {
    transport: T,
    owner: Arc<BackendOwner>,
    params: NativeAdrenoAbiParams,
    dev_info: NativeAdrenoAbiDeviceInfo,
    queue_id: u64,
    shutdown_started: bool,
    address_space_generation: u64,
    next_token_id: u64,
    iova_alloc: IovaAllocator,
    last_faults: u64,
    last_suspends: u64,
    bos: metal_plan::FxHashMap<u64, XnuBo>,
    /// Compact set of currently live imported BO token IDs (IOSurface / HostImport), allowing
    /// commit-time `scoped_imports` collection to skip 99%+ of GPU-owned BOs in O(1).
    imported_ids: metal_plan::FxHashSet<u64>,
    /// L1-resident inline mirror of `imported_ids` when `len <= 8` (typical: 3 swapchain IOSurfaces),
    /// turning 1,300+ per-submit `FxHashSet` probes into a 3-compare register loop.
    imported_inline: [u64; 8],
    imported_inline_len: u8,
    imported_inline_valid: bool,
    pending_ibs: VecDeque<PendingIbBo>,
    retired_ib_bos: Vec<PooledIbBo>,
    quarantined_ibs: Vec<PooledIbBo>,
    quarantined_raw_bos: BTreeMap<u64, QuarantinedRawBo>,
    last_failed_rollback_token: Option<NmResourceToken>,
    retired_ib_bytes: u64,
    max_pooled_ib_bytes: u64,
    pm4_ring: Option<Pm4RingArena>,
    pm4_ring_enabled: bool,
    pm4_ring_initial_bytes: usize,
    pm4_ring_promoted: bool,
    /// True while an unlocked tunnel submit ioctl has reserved a slice in `pm4_ring`,
    /// preventing concurrent idle-sweep/purge calls from freeing the ring while in flight.
    pm4_ring_submit_pinned: bool,
    /// True while an unlocked Phase-2 C++ direct emitter owns a free window in `pm4_ring`
    /// without holding `submit_ioctl_lock` (concurrent Phase-3 submits cleanly use pooled IB BOs).
    pm4_ring_direct_pinned: bool,
    is_ws_process: bool,
    pub pm4_ring_hits: u64,
    pub pm4_ring_fallbacks: u64,
    pub ib_pool_hits: u64,
    pub ib_pool_misses: u64,
    pub cpu_clean_count: u64,
    pub cpu_clean_bytes: u64,
    pub cpu_invalidate_count: u64,
    pub status_page_poll_hits: u64,
    pub status_page_wait_hits: u64,
    pub manifest_submit_count: u64,
    manifest_submit_supported: bool,
    /// Submissions the kernel accepted as Method 21 (also counted in `manifest_submit_count`).
    pub manifest_flex_submit_count: u64,
    /// Cleared when a kernel that advertises Method 21 refuses it; Method 19 is used from then on.
    manifest_flex_supported: bool,
    /// Latch set when any QUERY advertised `UBWC_COMPANION_STATE` (bit 12), so `"UBWI"` cleanup of
    /// already-accepted transactions remains allowed even if a later refresh clears live readiness.
    ubwc_companion_state_ever_supported: bool,
    manifest_seq: u64,
    scoped_submit_supported: bool,
    status_page: Option<SharedStatusPagePtr>,
    cached_fault_epoch: u32,
    cached_suspends: u32,
    cached_recovery_epoch: u32,
    status_epoch_valid: bool,
    /// Reusable scratch buffers for `prepare_submit_ib_segments_with_manifest` (eliminates
    /// O(N^2) IB2 patch scans and per-submit heap allocations while holding `d.inner`).
    submit_used_spans: Vec<(usize, usize)>,
    submit_ib2_place_map: metal_plan::FxHashMap<(u32, u32), usize>,
    submit_resolved_imports: Vec<(u64, u32, bool, u64)>,
    submit_placed_ib2: Vec<(u32, u32, usize)>,
    submit_patch_entries: Vec<(usize, usize)>,
    submit_prepared_segs: Vec<PreparedSegRange>,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct XnuVideoUbwcInfo {
    pub comp_id: u64,
    pub generation: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub total_bytes: u32,
    pub y_meta_size: u32,
    pub y_stride: u32,
    pub y_meta_stride: u32,
    pub y_plane_size: u32,
    pub uv_meta_offset: u32,
    pub uv_pixel_offset: u32,
    pub uv_stride: u32,
    pub uv_meta_stride: u32,
    pub color_matrix: u32,
    pub full_range: u32,
    pub transfer: u32,
    pub reserved: u32,
}

fn parse_video_ubwc_reply(
    reply: &NativeAdrenoAbiMetadata,
    expected_tag: &[u8; 4],
) -> Option<(XnuVideoUbwcInfo, u64)> {
    if reply.bytes != 64 || &reply.text[0..4] != expected_tag {
        return None;
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes(reply.text[off..off + 4].try_into().ok().unwrap_or([0; 4]))
    };
    let u64_at = |off: usize| -> u64 {
        u64::from_le_bytes(reply.text[off..off + 8].try_into().ok().unwrap_or([0; 8]))
    };
    let fmt_word = u32_at(4);
    let comp_id = u64_at(8);
    let generation = u64_at(16);
    let bo_handle = u64_at(24);
    let dim_word = u32_at(32);
    let total_bytes = u32_at(36);
    let y_meta_size = u32_at(40);
    let y_str_word = u32_at(44);
    let uv_meta_offset = u32_at(48);
    let uv_pixel_offset = u32_at(52);
    let uv_str_word = u32_at(56);
    let y_plane_size = u32_at(60);
    let format = fmt_word & 0xff;
    let width = dim_word & 0xffff;
    let height = (dim_word >> 16) & 0xffff;
    if comp_id == 0 || generation == 0 || (format != 1 && format != 2) || width == 0 || height == 0 || total_bytes == 0 {
        return None;
    }
    Some((
        XnuVideoUbwcInfo {
            comp_id,
            generation,
            format,
            width,
            height,
            total_bytes,
            y_meta_size,
            y_stride: y_str_word & 0xffff,
            y_meta_stride: (y_str_word >> 16) & 0xffff,
            y_plane_size,
            uv_meta_offset,
            uv_pixel_offset,
            uv_stride: uv_str_word & 0xffff,
            uv_meta_stride: (uv_str_word >> 16) & 0xffff,
            color_matrix: (fmt_word >> 8) & 0xff,
            full_range: (fmt_word >> 16) & 0xff,
            transfer: (fmt_word >> 24) & 0xff,
            reserved: 0,
        },
        bo_handle,
    ))
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    fn read_shared_status_raw(ptr: *const NativeAdrenoSharedStatus) -> Option<NativeAdrenoSharedStatus> {
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` points to a 64-byte-aligned read-only NativeAdrenoSharedStatus page.
        unsafe {
            let seq_atom = &*(&(*ptr).seq as *const u32 as *const AtomicU32);
            let flags_atom = &*(&(*ptr).flags as *const u32 as *const AtomicU32);
            let sub_atom = &*(&(*ptr).submitted as *const u32 as *const AtomicU32);
            let gret_atom = &*(&(*ptr).global_retired as *const u32 as *const AtomicU32);
            let r0_atom = &*(&(*ptr).ring_retired[0] as *const u32 as *const AtomicU32);
            let r1_atom = &*(&(*ptr).ring_retired[1] as *const u32 as *const AtomicU32);
            let fe_atom = &*(&(*ptr).fault_epoch as *const u32 as *const AtomicU32);
            let susp_atom = &*(&(*ptr).suspends as *const u32 as *const AtomicU32);
            let rec_atom = &*(&(*ptr).recovery_epoch as *const u32 as *const AtomicU32);
            for _ in 0..4 {
                let s1 = seq_atom.load(Ordering::Acquire);
                if (s1 & 1u32) != 0 {
                    continue;
                }
                let snap = NativeAdrenoSharedStatus {
                    magic: status_page::MAGIC,
                    version: status_page::VERSION,
                    seq: s1,
                    flags: flags_atom.load(Ordering::Relaxed),
                    submitted: sub_atom.load(Ordering::Relaxed),
                    global_retired: gret_atom.load(Ordering::Relaxed),
                    ring_retired: [
                        r0_atom.load(Ordering::Relaxed),
                        r1_atom.load(Ordering::Relaxed),
                    ],
                    fault_epoch: fe_atom.load(Ordering::Relaxed),
                    suspends: susp_atom.load(Ordering::Relaxed),
                    recovery_epoch: rec_atom.load(Ordering::Relaxed),
                    reserved: [0; 5],
                };
                fence(Ordering::Acquire);
                if seq_atom.load(Ordering::Relaxed) == s1 {
                    return Some(snap);
                }
            }
        }
        None
    }

    pub fn new(mut transport: T, address_space_generation: u64) -> Result<Self, XnuAdrenoError> {
        // C2-P0.1: Reject single-page 0xC0DE mailbox at open time — NativeAdrenoAbiSubmit is
        // 3104 B > 0x700 (1792 B) mailbox limit, so every mailbox submit would fail.
        if !transport.supports_submit() {
            return Err(XnuAdrenoError::InvalidArgument(
                "mailbox transport cannot carry 3104-byte NativeAdrenoAbiSubmit; IOKit tunnel required",
            ));
        }
        let mut params = NativeAdrenoAbiParams::default();
        transport.call_tunnel(method::QUERY, &[], as_bytes_mut(&mut params))?;
        if params.abi_version != NATIVE_ADRENO_ABI_VERSION {
            return Err(XnuAdrenoError::AbiMismatch("expected NativeAdrenoAbiVersion == 2"));
        }

        let mut dev_info = NativeAdrenoAbiDeviceInfo::default();
        transport.call_tunnel(method::GET_DEVICE_INFO, &[], as_bytes_mut(&mut dev_info))?;
        if !is_supported_adreno_chip(dev_info.chip_id) {
            return Err(XnuAdrenoError::UnsupportedChip(dev_info.chip_id));
        }

        let iova_alloc = IovaAllocator::new(dev_info.va_start, dev_info.va_size)?;

        let q_req = NativeAdrenoAbiQueue { queue: 0 };
        let mut q_rep = NativeAdrenoAbiQueueReply::default();
        transport.call_tunnel(method::CREATE_QUEUE, as_bytes(&q_req), as_bytes_mut(&mut q_rep))?;

        // M4.9 R2-1: Map RO shared status page and read initial snapshot strictly BEFORE initial
        // GET_STATUS so `cached_fault_epoch <= observed kernel epoch` (never misses a fault!).
        let status_page = if (params.flags & params_flags::STATUS_PAGE) != 0 {
            transport.map_status_page().map(SharedStatusPagePtr)
        } else {
            None
        };
        let init_snap = status_page.and_then(|p| Self::read_shared_status_raw(p.0));

        let mut st = NativeAdrenoAbiStatus::default();
        if let Err(e) = transport.call_tunnel(method::GET_STATUS, &[], as_bytes_mut(&mut st)) {
            if let Some(sp) = status_page {
                transport.unmap_status_page(sp.0);
            }
            let close_q = NativeAdrenoAbiQueue { queue: q_rep.queue };
            let _ = transport.call_tunnel(method::CLOSE_QUEUE, as_bytes(&close_q), &mut []);
            return Err(e);
        }

        let (cached_fault_epoch, cached_suspends, cached_recovery_epoch, status_epoch_valid) =
            match init_snap {
                Some(s) if (s.flags & status_page::FLAG_POISONED) == 0 => {
                    (s.fault_epoch, s.suspends, s.recovery_epoch, true)
                }
                _ => (0, 0, 0, false),
            };
        let manifest_submit_supported = (params.flags & params_flags::SUBMIT_MANIFEST) != 0;
        let ubwc_companion_state_ever_supported =
            (params.flags & params_flags::UBWC_COMPANION_STATE) != 0;
        let pm4_ring_enabled = std::env::var("NM_V2_DISABLE_PM4_RING").as_deref() != Ok("1");
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(test)))]
        let (is_ws_process, pm4_ring_initial_bytes, max_pooled_ib_bytes) = {
            let ws = is_window_server_process();
            if ws {
                (true, PM4_RING_BYTES, MAX_POOLED_IB_BYTES_WS)
            } else {
                (false, PM4_RING_INITIAL_BYTES_CLIENT, MAX_POOLED_IB_BYTES_CLIENT)
            }
        };
        #[cfg(any(not(any(target_os = "macos", target_os = "ios")), test))]
        let (is_ws_process, pm4_ring_initial_bytes, max_pooled_ib_bytes) =
            (false, PM4_RING_BYTES, MAX_POOLED_IB_BYTES);

        Ok(Self {
            owner: Arc::new(BackendOwner {
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                tunnel: transport.direct_tunnel(),
            }),
            transport,
            params,
            dev_info,
            queue_id: q_rep.queue,
            shutdown_started: false,
            address_space_generation,
            next_token_id: 1,
            iova_alloc,
            last_faults: st.faults,
            last_suspends: st.suspends,
            bos: metal_plan::FxHashMap::default(),
            imported_ids: metal_plan::FxHashSet::default(),
            imported_inline: [0u64; 8],
            imported_inline_len: 0,
            imported_inline_valid: true,
            pending_ibs: VecDeque::new(),
            retired_ib_bos: Vec::new(),
            quarantined_ibs: Vec::new(),
            quarantined_raw_bos: BTreeMap::new(),
            last_failed_rollback_token: None,
            retired_ib_bytes: 0,
            max_pooled_ib_bytes,
            pm4_ring: None,
            pm4_ring_enabled,
            pm4_ring_initial_bytes,
            pm4_ring_promoted: false,
            pm4_ring_submit_pinned: false,
            pm4_ring_direct_pinned: false,
            is_ws_process,
            pm4_ring_hits: 0,
            pm4_ring_fallbacks: 0,
            ib_pool_hits: 0,
            ib_pool_misses: 0,
            cpu_clean_count: 0,
            cpu_clean_bytes: 0,
            cpu_invalidate_count: 0,
            status_page_poll_hits: 0,
            status_page_wait_hits: 0,
            manifest_submit_count: 0,
            manifest_submit_supported,
            manifest_flex_submit_count: 0,
            manifest_flex_supported: true,
            ubwc_companion_state_ever_supported,
            manifest_seq: 0,
            scoped_submit_supported: true,
            status_page,
            cached_fault_epoch,
            cached_suspends,
            cached_recovery_epoch,
            status_epoch_valid,
            submit_used_spans: Vec::new(),
            submit_ib2_place_map: metal_plan::FxHashMap::default(),
            submit_resolved_imports: Vec::new(),
            submit_placed_ib2: Vec::new(),
            submit_patch_entries: Vec::new(),
            submit_prepared_segs: Vec::new(),
        })
    }

    pub fn status_page_active(&self) -> bool {
        !self.shutdown_started() && self.status_page.is_some() && self.status_epoch_valid
    }

    /// R16-1: Clean only the cache lines covering `[byte_offset, byte_offset + byte_len)`
    /// (clamped to `[0, bo.size_bytes]`) for a CPU-modified BO (e.g., `didModifyRange:` on a
    /// 16 MiB Sodium Managed NoCopy VBO modifying 4 KiB -> 64 `dc cvac` instead of 262,144!).
    pub fn prepare_gpu_visible_range(
        &self,
        token: NmResourceToken,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<Option<(usize, usize)>, XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if bo.as_generation != self.address_space_generation {
            return Err(XnuAdrenoError::InvalidArgument(
                "BO belongs to lost address-space generation",
            ));
        }
        if (bo.descriptor.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
            != 0
        {
            if let Some(ptr) = bo.cpu_ptr {
                if byte_offset < bo.size_bytes && byte_len > 0 {
                    let avail = bo.size_bytes - byte_offset;
                    let clean_len = byte_len.min(avail) as usize;
                    let clean_ptr = unsafe { ptr.add(byte_offset as usize) } as usize;
                    return Ok(Some((clean_ptr, clean_len)));
                }
            }
        }
        Ok(None)
    }

    #[inline]
    pub fn record_cpu_clean(&mut self, len: usize) {
        if len > 0 {
            self.cpu_clean_count += 1;
            self.cpu_clean_bytes = self.cpu_clean_bytes.saturating_add(len as u64);
        }
    }

    pub fn make_gpu_visible_range(
        &mut self,
        token: NmResourceToken,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<(), XnuAdrenoError> {
        if let Some((ptr, len)) = self.prepare_gpu_visible_range(token, byte_offset, byte_len)? {
            clean_dcache_range_unlocked(ptr, len);
            self.record_cpu_clean(len);
        }
        Ok(())
    }

    /// Raw read-only mapping for lock-free pre-wait peeks. Expires at the first close attempt.
    pub fn status_page_raw_ptr(&self) -> Option<usize> {
        self.ensure_open().ok()?;
        self.status_page.map(|p| p.0 as usize)
    }

    /// Lock-free peek of `(flags, submitted, global_retired, max_ring_retired)` from the RO shared status page.
    ///
    /// # Safety
    /// A nonzero `ptr` must come from `status_page_raw_ptr` on a live backend.
    /// Exclude close, drop and non-atomic writes for the entire read.
    /// Never reuse the address after a close attempt, even if it failed.
    pub unsafe fn peek_status_page_retired(ptr: usize) -> Option<(u32, u32, u32, u32)> {
        if ptr == 0 {
            return None;
        }
        let s = Self::read_shared_status_raw(ptr as *const NativeAdrenoSharedStatus)?;
        let mut max_ring_ret = s.ring_retired[0];
        if (s.flags & status_page::FLAG_PREEMPTION) != 0
            && (s.ring_retired[1].wrapping_sub(max_ring_ret) as i32) > 0
        {
            max_ring_ret = s.ring_retired[1];
        }
        Some((s.flags, s.submitted, s.global_retired, max_ring_ret))
    }

    /// 0-trap cross-ring retired check for a submitted fence using the RO shared status page.
    /// Returns `false` conservatively if status page is unavailable, poisoned, or epoch/gen mismatched.
    pub fn status_page_fence_retired(&self, fence: NmFenceToken) -> bool {
        if self.shutdown_started() {
            return false;
        }
        if !self.status_epoch_valid
            || fence.generation != self.address_space_generation
            || fence.value == 0
            || fence.value > u64::from(u32::MAX)
        {
            return false;
        }
        let Some(s) = self.status_page.and_then(|p| Self::read_shared_status_raw(p.0)) else {
            return false;
        };
        if (s.flags & status_page::FLAG_POISONED) != 0
            || s.fault_epoch != self.cached_fault_epoch
            || s.suspends != self.cached_suspends
            || s.recovery_epoch != self.cached_recovery_epoch
        {
            return false;
        }
        let f32v = fence.value as u32;
        (s.submitted.wrapping_sub(f32v) as i32) >= 0
            && (s.global_retired.wrapping_sub(f32v) as i32) >= 0
    }

    pub fn manifest_submit_active(&self) -> bool {
        self.manifest_submit_supported && (self.params.flags & params_flags::SUBMIT_MANIFEST) != 0
    }

    /// Whether the connected kernel advertises `NativeAdrenoParamsScanoutCancelReturn` (bit 9).
    pub fn scanout_cancel_return_supported(&self) -> bool {
        (self.params.flags & params_flags::SCANOUT_CANCEL_RETURN) != 0
    }

    /// Whether the connected kernel advertises `NativeAdrenoParamsUbwcCompanionState` (bit 12).
    pub fn companion_map_supported(&self) -> bool {
        (self.params.flags & params_flags::MAP_COMPANION) != 0
    }

    /// Map the UBWC companion that the producer in another process paired with the surface at `surface`
    /// (page aligned, in this process). Undone by `unmap_ubwc_companion` with the returned address.
    pub fn map_ubwc_companion(
        &mut self,
        surface: u64,
    ) -> Result<NativeAdrenoAbiMapCompanionReply, XnuAdrenoError> {
        if !self.companion_map_supported() {
            return Err(XnuAdrenoError::UnsupportedMethod(method::MAP_COMPANION));
        }
        let mut reply = NativeAdrenoAbiMapCompanionReply::default();
        self.transport.call_tunnel(
            method::MAP_COMPANION,
            as_bytes(&NativeAdrenoAbiMapCompanion { surface }),
            as_bytes_mut(&mut reply),
        )?;
        Ok(reply)
    }

    pub fn unmap_ubwc_companion(&mut self, address: u64) -> Result<(), XnuAdrenoError> {
        self.transport.call_tunnel(
            method::UNMAP_COMPANION,
            as_bytes(&NativeAdrenoAbiUnmapCompanion { address }),
            &mut [],
        )?;
        Ok(())
    }

    pub fn ubwc_companion_state_supported(&self) -> bool {
        (self.params.flags & params_flags::UBWC_COMPANION_STATE) != 0
    }

    fn note_params_flags(&mut self, flags: u32) {
        if (flags & params_flags::UBWC_COMPANION_STATE) != 0 {
            self.ubwc_companion_state_ever_supported = true;
        }
    }

    /// True strictly when `err` is a pre-submit display-cancel rejection (`kIOReturnAborted` from
    /// Method 19 or 21) AND the connected backend advertised `SCANOUT_CANCEL_RETURN` (bit 9).
    pub fn is_scanout_display_cancel_error(&self, err: &XnuAdrenoError) -> bool {
        self.scanout_cancel_return_supported()
            && matches!(
                err,
                XnuAdrenoError::IoKitError {
                    method: method::SUBMIT_MANIFEST | method::SUBMIT_MANIFEST_FLEX,
                    status: K_IORETURN_ABORTED,
                }
            )
    }

    /// Whether manifest submissions go out as Method 21 (`SubmitManifestFlex`, up to 160 accesses).
    pub fn manifest_flex_active(&self) -> bool {
        self.manifest_flex_supported
            && self.manifest_submit_active()
            && (self.params.flags & params_flags::SUBMIT_MANIFEST_FLEX) != 0
    }

    /// Sends `sub` with its manifest as Method 21: a 48 B header, then only the IBs used and up
    /// to 160 accesses (Method 19 carries 128 IB slots and 40 accesses in a fixed 4080 B record).
    /// Returns `None` when Method 21 does not apply (no capability, more than 32 IBs) or the
    /// kernel refused it; the caller then sends Method 19, and a refusal disables Method 21.
    fn try_submit_manifest_flex(
        &mut self,
        sub: &NativeAdrenoAbiSubmit,
        imports: &[(u64, u32, bool, u64)],
        imports_all_valid: bool,
        rep: &mut NativeAdrenoAbiSubmitReply,
    ) -> Option<Result<usize, XnuAdrenoError>> {
        const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
        const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
        let n_ib = sub.buffer_count as usize;
        if !self.manifest_flex_active() || n_ib > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS {
            return None;
        }
        let max_accesses =
            NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES.min(NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES - n_ib);
        let mut reasons = 0u32;
        if !imports_all_valid {
            reasons |= manifest_flags::REASON_UNRESOLVED_LEASE;
        }
        let n_acc = if imports.len() > max_accesses {
            reasons |= manifest_flags::REASON_TOO_MANY_ACCESSES;
            max_accesses
        } else {
            imports.len()
        };
        self.manifest_seq = self.manifest_seq.wrapping_add(1);
        let hdr = NativeAdrenoAbiSubmitManifestFlexHdr {
            buffer_count: n_ib as u32,
            access_count: n_acc as u32,
            manifest_flags: manifest_flags::HAS_MANIFEST
                | if reasons == 0 { manifest_flags::COMPLETE } else { 0 }
                | manifest_flags::HAS_CPU_TAGS
                | ((reasons & manifest_flags::REASON_MASK) << manifest_flags::REASON_SHIFT),
            reserved: 0,
            queue: sub.queue,
            wait_fence: sub.wait_fence,
            wait_timeout_ns: sub.wait_timeout_ns,
            manifest_seq: self.manifest_seq,
        };
        // Packed on the stack: at most 4080 B.
        let mut wire = [0u8; NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES];
        let mut len = 0usize;
        let mut put = |bytes: &[u8]| {
            wire[len..len + bytes.len()].copy_from_slice(bytes);
            len += bytes.len();
        };
        put(as_bytes(&hdr));
        for b in &sub.buffers[..n_ib] {
            put(as_bytes(b));
        }
        for &(handle, pages, is_write, cpu_tag) in &imports[..n_acc] {
            put(as_bytes(&NativeAdrenoAbiSubmitAccess {
                handle,
                offset_pages: 0,
                pages_and_flags: (pages & access_flags::PAGE_COUNT_MASK)
                    | access_flags::READ
                    | if is_write { access_flags::WRITE } else { 0 },
                cpu_tag,
            }));
        }
        let res = self
            .transport
            .call_tunnel(method::SUBMIT_MANIFEST_FLEX, &wire[..len], as_bytes_mut(rep));
        if matches!(
            res,
            Err(XnuAdrenoError::UnsupportedMethod(method::SUBMIT_MANIFEST_FLEX))
                | Err(XnuAdrenoError::IoKitError {
                    method: method::SUBMIT_MANIFEST_FLEX,
                    status: K_IORETURN_BAD_ARGUMENT | K_IORETURN_UNSUPPORTED,
                })
        ) {
            self.manifest_flex_supported = false;
            return None;
        }
        if res.is_ok() {
            self.manifest_submit_count += 1;
            self.manifest_flex_submit_count += 1;
        }
        Some(res)
    }

    /// 0-trap userspace fence-completion fast path via the RO shared status page (`M4.9 R2-1`).
    /// Returns:
    /// - `Some(true)`: fence is guaranteed software-retired (kernel `release(*job)` + imported
    ///   surface cache acquire already completed, and zero new faults/suspends occurred).
    /// - `Some(false)`: `non_blocking` poll confirmed fence is still in-flight while IRQ retire is active.
    /// - `None`: caller must fall through to kernel `WAIT_FENCE`.
    pub fn try_fast_wait_fence(&mut self, fence_value: u64, non_blocking: bool) -> Option<bool> {
        self.ensure_open().ok()?;
        if fence_value == 0 || fence_value > u32::MAX as u64 || !self.status_epoch_valid {
            return None;
        }
        let sp = self.status_page?;
        let s = Self::read_shared_status_raw(sp.0)?;
        if (s.flags & status_page::FLAG_POISONED) != 0
            || s.fault_epoch != self.cached_fault_epoch
            || s.suspends != self.cached_suspends
            || s.recovery_epoch != self.cached_recovery_epoch
        {
            return None;
        }
        let fence32 = fence_value as u32;
        if (s.submitted.wrapping_sub(fence32) as i32) < 0 {
            return None;
        }
        if (s.global_retired.wrapping_sub(fence32) as i32) >= 0 {
            self.status_page_wait_hits += 1;
            return Some(true);
        }
        if non_blocking && (s.flags & status_page::FLAG_IRQ_RETIRE) != 0 {
            let mut max_ring_ret = s.ring_retired[0];
            if (s.flags & status_page::FLAG_PREEMPTION) != 0
                && (s.ring_retired[1].wrapping_sub(max_ring_ret) as i32) > 0
            {
                max_ring_ret = s.ring_retired[1];
            }
            if (max_ring_ret.wrapping_sub(fence32) as i32) < 0 {
                self.status_page_wait_hits += 1;
                return Some(false);
            }
        }
        None
    }

    pub const fn params(&self) -> NativeAdrenoAbiParams {
        self.params
    }

    pub const fn device_info(&self) -> NativeAdrenoAbiDeviceInfo {
        self.dev_info
    }

    pub const fn queue_id(&self) -> u64 {
        self.queue_id
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    #[cfg(test)]
    fn transport_mut(&mut self) -> Result<&mut T, XnuAdrenoError> {
        self.ensure_open()?;
        Ok(&mut self.transport)
    }

    pub fn bo_kernel_handle(&self, token_id: u64) -> Option<u64> {
        self.ensure_open().ok()?;
        self.bos.get(&token_id).map(|b| b.handle)
    }

    pub fn owned_is_coherent(&self) -> bool {
        (self.params.flags & params_flags::OWNED_COHERENT) != 0
    }

    fn is_compositor_exe_name(name: &str) -> bool {
        matches!(name, "WindowServer" | "backboardd")
    }

    fn parse_coherent_iosurface_env(val: Option<&str>) -> bool {
        match val {
            Some(v) => !matches!(v.trim(), "0" | "false" | "FALSE" | "off" | "OFF"),
            None => true,
        }
    }

    fn coherent_client_iosurface_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            if let Ok(exe) = std::env::current_exe() {
                if let Some(name) = exe.file_name().and_then(|n| n.to_str()) {
                    if Self::is_compositor_exe_name(name) {
                        return false;
                    }
                }
            }
            let env_val = std::env::var("NM_V2_COHERENT_CLIENT_IOSURFACE").ok();
            Self::parse_coherent_iosurface_env(env_val.as_deref())
        })
    }

    pub fn import_rw_coherent_supported(&self) -> bool {
        self.owned_is_coherent()
            && (self.params.flags & params_flags::IMPORT_RW_COHERENT) != 0
            && Self::coherent_client_iosurface_enabled()
    }

    fn skip_wc_import_maint_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            let env_val = std::env::var("NM_V2_SKIP_WC_IMPORT_MAINT").ok();
            Self::parse_coherent_iosurface_env(env_val.as_deref())
        })
    }

    pub fn import_uncached_probe_supported(&self) -> bool {
        (self.params.flags & params_flags::IMPORT_UNCACHED_PROBE) != 0
            && Self::skip_wc_import_maint_enabled()
    }

    pub fn import_prefer_uncached_supported(&self) -> bool {
        (self.params.flags & params_flags::IMPORT_PREFER_UNCACHED) != 0
            && Self::skip_wc_import_maint_enabled()
    }

    pub fn host_import_supported(&self) -> bool {
        (self.params.flags & params_flags::HOST_IMPORT) != 0
    }

    pub fn has_memory_pressure(&mut self) -> Result<bool, XnuAdrenoError> {
        let mut p = NativeAdrenoAbiParams::default();
        self.transport.call_tunnel(method::QUERY, &[], as_bytes_mut(&mut p))?;
        self.params = p;
        self.note_params_flags(p.flags);
        let pressure = (p.flags & params_flags::MEMORY_PRESSURE) != 0;
        if pressure {
            self.purge_ib_pool();
        }
        Ok(pressure)
    }

    pub fn query_dpu_ubwc_scanout_mode(&mut self) -> Result<u32, XnuAdrenoError> {
        let mut p = NativeAdrenoAbiParams::default();
        self.transport.call_tunnel(method::QUERY, &[], as_bytes_mut(&mut p))?;
        self.params = p;
        self.note_params_flags(p.flags);
        let mode = (p.flags >> params_flags::DPU_UBWC_MODE_SHIFT) & params_flags::DPU_UBWC_MODE_MASK;
        Ok(if mode <= 2 { mode } else { 0 })
    }

    pub fn pooled_ib_count(&self) -> usize {
        self.retired_ib_bos.len()
    }

    pub fn pooled_ib_bytes(&self) -> u64 {
        self.retired_ib_bytes
    }

    fn retry_quarantined_ibs(&mut self) {
        if self.quarantined_ibs.is_empty() {
            return;
        }
        let pending: Vec<PooledIbBo> = self.quarantined_ibs.drain(..).collect();
        for b in pending {
            let range = if b.size_bytes > 0 { Some((b.iova, b.size_bytes)) } else { None };
            let tok = if b.cpu_token != 0 { Some(b.cpu_token) } else { None };
            let ptr = if !b.cpu_ptr.is_null() { Some(b.cpu_ptr) } else { None };
            if let Some((rem_tok, rem_ptr)) = self.cleanup_raw_bo_step(b.handle, tok, ptr, range) {
                self.quarantined_ibs.push(PooledIbBo {
                    cpu_token: rem_tok,
                    cpu_ptr: rem_ptr,
                    ..b
                });
            }
        }
    }

    pub fn purge_ib_pool(&mut self) {
        self.purge_pm4_ring(false);
        self.retry_quarantined_ibs();
        let to_free: Vec<PooledIbBo> = self.retired_ib_bos.drain(..).collect();
        self.retired_ib_bytes = 0;
        for b in to_free {
            if let Some((rem_tok, rem_ptr)) = self.cleanup_raw_bo_step(
                b.handle,
                Some(b.cpu_token),
                Some(b.cpu_ptr),
                Some((b.iova, b.size_bytes)),
            ) {
                self.quarantined_ibs.push(PooledIbBo {
                    cpu_token: rem_tok,
                    cpu_ptr: rem_ptr,
                    ..b
                });
            }
        }
    }

    fn pop_pooled_ib_bo(&mut self, aligned_sz: u64) -> Option<PooledIbBo> {
        let bucket_sz = ib_pool_bucket_size(aligned_sz);
        let max_fit = bucket_sz.saturating_mul(2);
        let mut best_idx: Option<usize> = None;
        let mut best_sz = u64::MAX;
        for (i, b) in self.retired_ib_bos.iter().enumerate() {
            if b.as_generation == self.address_space_generation
                && b.size_bytes >= aligned_sz
                && b.size_bytes <= max_fit
                && b.size_bytes < best_sz
            {
                best_sz = b.size_bytes;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            // Preserve FIFO recency order (pool has <= 24 entries) so oldest-evict drops LRU buckets.
            let b = self.retired_ib_bos.remove(idx);
            self.retired_ib_bytes = self.retired_ib_bytes.saturating_sub(b.size_bytes);
            Some(b)
        } else {
            None
        }
    }

    fn push_or_free_retired_ib(&mut self, ib: PendingIbBo, pressure: bool) {
        if pressure
            || ib.as_generation != self.address_space_generation
            || ib.size_bytes > MAX_SINGLE_POOLED_IB_BYTES
        {
            self.release_or_quarantine_ib(
                ib.handle,
                ib.cpu_token,
                ib.cpu_ptr,
                ib.iova,
                ib.size_bytes,
                ib.as_generation,
            );
            return;
        }
        let (Some(tok), Some(ptr)) = (ib.cpu_token, ib.cpu_ptr) else {
            self.release_or_quarantine_ib(
                ib.handle,
                ib.cpu_token,
                ib.cpu_ptr,
                ib.iova,
                ib.size_bytes,
                ib.as_generation,
            );
            return;
        };
        // G4-2: Strictly honor `MAX_POOLED_IB_BOS` and `MAX_POOLED_IB_BYTES` via oldest-evict,
        // freeing every evicted entry using its exact `evicted.size_bytes`.
        while !self.retired_ib_bos.is_empty()
            && (self.retired_ib_bos.len() >= MAX_POOLED_IB_BOS
                || self.retired_ib_bytes.saturating_add(ib.size_bytes) > self.max_pooled_ib_bytes)
        {
            let evicted = self.retired_ib_bos.remove(0);
            self.retired_ib_bytes = self.retired_ib_bytes.saturating_sub(evicted.size_bytes);
            self.release_or_quarantine_ib(
                evicted.handle,
                Some(evicted.cpu_token),
                Some(evicted.cpu_ptr),
                evicted.iova,
                evicted.size_bytes,
                evicted.as_generation,
            );
        }
        if self.retired_ib_bos.len() < MAX_POOLED_IB_BOS
            && self.retired_ib_bytes.saturating_add(ib.size_bytes) <= self.max_pooled_ib_bytes
        {
            self.retired_ib_bytes += ib.size_bytes;
            self.retired_ib_bos.push(PooledIbBo {
                handle: ib.handle,
                iova: ib.iova,
                size_bytes: ib.size_bytes,
                as_generation: ib.as_generation,
                cpu_token: tok,
                cpu_ptr: ptr,
                retired_at: Instant::now(),
            });
        } else {
            self.release_or_quarantine_ib(
                ib.handle,
                Some(tok),
                Some(ptr),
                ib.iova,
                ib.size_bytes,
                ib.as_generation,
            );
        }
    }

    /// PERF-2 + R5: Lazy adaptive persistent coherent PM4 ring arena (`256 KiB` initial for light
    /// clients, promoted on demand to `4 MiB`; `4 MiB` immediate for WindowServer).
    fn ensure_pm4_ring_for_bytes(&mut self, needed_bytes: usize) -> bool {
        if !self.pm4_ring_enabled || self.pm4_ring_direct_pinned {
            return false;
        }
        let target_bytes = if self.pm4_ring_promoted || needed_bytes > (self.pm4_ring_initial_bytes / 2) {
            PM4_RING_BYTES
        } else {
            self.pm4_ring_initial_bytes
        };
        if let Some(ref mut ring) = self.pm4_ring {
            let needs_upgrade = ring.size_bytes < target_bytes && needed_bytes >= ring.size_bytes / 2;
            if ring.as_generation == self.address_space_generation
                && !ring.pending_purge
                && !needs_upgrade
            {
                return true;
            }
            if needs_upgrade {
                self.pm4_ring_promoted = true;
            }
            if ring.in_flight.is_empty() {
                self.purge_pm4_ring(true);
            } else {
                if needs_upgrade {
                    ring.pending_purge = true;
                }
                return false;
            }
        }
        if (self.params.flags & params_flags::MEMORY_PRESSURE) != 0 {
            return false;
        }
        if self.iova_alloc.free_bytes() < PM4_RING_MIN_FREE_IOVA {
            return false;
        }
        if target_bytes >= PM4_RING_BYTES && self.pm4_ring_initial_bytes < PM4_RING_BYTES {
            self.pm4_ring_promoted = true;
        }
        let ring_bytes = target_bytes;
        let ring_sz = ring_bytes as u64;
        let alloc_req = NativeAdrenoAbiBoAlloc {
            bytes: ring_sz,
            align_log2: 12,
            contiguous: 0,
        };
        let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
        if self
            .transport
            .call_tunnel(method::BO_ALLOC, as_bytes(&alloc_req), as_bytes_mut(&mut alloc_rep))
            .is_err()
        {
            return false;
        }
        let handle = alloc_rep.handle;
        let page_sz = u64::from(ADRENO740_PAGE_BYTES);
        let rollback_gen = self.address_space_generation;
        let iova = match self.alloc_iova(ring_sz, page_sz) {
            Ok(va) => va,
            Err(_) => {
                self.release_or_quarantine_ib(handle, None, None, 0, 0, rollback_gen);
                return false;
            }
        };
        let coherent = self.owned_is_coherent();
        let map_req = NativeAdrenoAbiBoMap {
            handle,
            iova,
            permissions: map_perm::READ,
            writeback: u32::from(coherent),
            shareability: if coherent {
                map_perm::SHARE_INNER
            } else {
                map_perm::SHARE_OUTER
            },
            reserved: 0,
        };
        let mut map_rep = NativeAdrenoAbiBoMapReply::default();
        if self
            .transport
            .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep))
            .is_err()
        {
            self.release_or_quarantine_ib(handle, None, None, iova, ring_sz, rollback_gen);
            return false;
        }
        let cmap_req = NativeAdrenoAbiBoCpuMap { handle };
        let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
        if self
            .transport
            .call_tunnel(method::BO_CPU_MAP, as_bytes(&cmap_req), as_bytes_mut(&mut cmap_rep))
            .is_err()
        {
            self.release_or_quarantine_ib(handle, None, None, iova, ring_sz, rollback_gen);
            return false;
        }
        let (ptr, _mapped_len) = match self.transport.map_cpu_view(cmap_rep.token) {
            Ok(v) if !v.0.is_null() && v.1 >= ring_bytes => v,
            Ok(v) => {
                self.release_or_quarantine_ib(
                    handle,
                    Some(cmap_rep.token),
                    if v.0.is_null() { None } else { Some(v.0) },
                    iova,
                    ring_sz,
                    rollback_gen,
                );
                return false;
            }
            Err(_) => {
                self.release_or_quarantine_ib(
                    handle,
                    Some(cmap_rep.token),
                    None,
                    iova,
                    ring_sz,
                    rollback_gen,
                );
                return false;
            }
        };
        self.pm4_ring = Some(Pm4RingArena {
            handle,
            iova: map_rep.iova,
            size_bytes: ring_bytes,
            as_generation: self.address_space_generation,
            cpu_token: cmap_rep.token,
            cpu_ptr: ptr,
            tail: 0,
            in_flight: VecDeque::new(),
            pending_purge: false,
            last_used: Instant::now(),
        });
        true
    }

    pub fn set_pm4_ring_enabled(&mut self, enabled: bool) {
        self.pm4_ring_enabled = enabled;
        if !enabled {
            self.purge_pm4_ring(false);
        }
    }

    pub fn pm4_ring_in_flight_count(&self) -> usize {
        self.pm4_ring.as_ref().map(|r| r.in_flight.len()).unwrap_or(0)
    }

    pub fn pm4_ring_active(&self) -> bool {
        self.pm4_ring.is_some()
    }

    pub fn pm4_ring_size_bytes(&self) -> usize {
        self.pm4_ring.as_ref().map(|r| r.size_bytes).unwrap_or(0)
    }

    /// Reclaims idle `retired_ib_bos` older than `idle_ttl` and (for non-WindowServer clients)
    /// idle `pm4_ring` arenas with zero in-flight spans after `max(idle_ttl, 5s)`.
    pub fn sweep_idle_pools(&mut self, idle_ttl: Duration) -> usize {
        if self.shutdown_started() {
            return 0;
        }
        self.retire_pm4_ring_from_status_page();
        self.retry_quarantined_ibs();
        let now = Instant::now();
        let mut freed = 0usize;
        let mut kept = Vec::with_capacity(self.retired_ib_bos.len());
        let mut evicted = Vec::new();
        for b in self.retired_ib_bos.drain(..) {
            if now.saturating_duration_since(b.retired_at) >= idle_ttl {
                self.retired_ib_bytes = self.retired_ib_bytes.saturating_sub(b.size_bytes);
                evicted.push(b);
            } else {
                kept.push(b);
            }
        }
        self.retired_ib_bos = kept;
        for b in evicted {
            freed += 1;
            self.release_or_quarantine_ib(
                b.handle,
                Some(b.cpu_token),
                Some(b.cpu_ptr),
                b.iova,
                b.size_bytes,
                b.as_generation,
            );
        }
        if !self.is_ws_process {
            let ring_ttl = if idle_ttl.is_zero() {
                Duration::ZERO
            } else {
                idle_ttl.max(Duration::from_secs(5))
            };
            let ring_idle = self
                .pm4_ring
                .as_ref()
                .is_some_and(|r| r.in_flight.is_empty() && now.saturating_duration_since(r.last_used) >= ring_ttl);
            if ring_idle {
                self.purge_pm4_ring(false);
                // Allow returning to compact 256 KiB after full idle reclamation.
                self.pm4_ring_promoted = false;
                freed += 1;
            }
        }
        freed
    }

    /// Returns milliseconds until the next idle pool item (`retired_ib_bos` or non-WS `pm4_ring`)
    /// or quarantined/in-flight resource should be checked again, or `None` if all idle pools are empty.
    pub fn next_idle_sweep_retry_ms(&self, idle_ttl: Duration) -> Option<u64> {
        let now = Instant::now();
        let mut next_ms: Option<u64> = None;
        let mut fold = |ms: u64| {
            let clamped = ms.max(100);
            next_ms = Some(match next_ms {
                Some(cur) => cur.min(clamped),
                None => clamped,
            });
        };
        for b in &self.retired_ib_bos {
            let rem = idle_ttl.saturating_sub(now.saturating_duration_since(b.retired_at));
            fold(rem.as_millis() as u64);
        }
        if !self.quarantined_ibs.is_empty() || !self.quarantined_raw_bos.is_empty() {
            fold(500);
        }
        if !self.is_ws_process {
            if let Some(r) = self.pm4_ring.as_ref() {
                if !r.in_flight.is_empty() {
                    fold(500);
                } else {
                    let ring_ttl = if idle_ttl.is_zero() {
                        Duration::ZERO
                    } else {
                        idle_ttl.max(Duration::from_secs(5))
                    };
                    let rem = ring_ttl.saturating_sub(now.saturating_duration_since(r.last_used));
                    fold(rem.as_millis() as u64);
                }
            }
        }
        next_ms
    }

    fn purge_pm4_ring(&mut self, force: bool) {
        if !force {
            self.retire_pm4_ring_from_status_page();
        }
        let should_free = match self.pm4_ring.as_mut() {
            Some(r) => {
                if self.pm4_ring_submit_pinned || self.pm4_ring_direct_pinned {
                    r.pending_purge = true;
                    false
                } else if force || r.in_flight.is_empty() {
                    true
                } else {
                    r.pending_purge = true;
                    false
                }
            }
            None => false,
        };
        if should_free {
            if let Some(r) = self.pm4_ring.take() {
                self.release_or_quarantine_ib(
                    r.handle,
                    Some(r.cpu_token),
                    Some(r.cpu_ptr),
                    r.iova,
                    r.size_bytes as u64,
                    r.as_generation,
                );
            }
        }
    }

    /// 0-trap retirement of completed PM4 ring spans via RO shared status page with strict
    /// poisoned/epoch validation and safe 32-bit modular fence wrap bounds (`span < 2^30`).
    fn retire_pm4_ring_from_status_page(&mut self) {
        if !self.status_epoch_valid {
            return;
        }
        let has_pending = self
            .pm4_ring
            .as_ref()
            .is_some_and(|r| !r.in_flight.is_empty());
        if !has_pending {
            return;
        }
        let Some(s) = self.status_page.and_then(|p| Self::read_shared_status_raw(p.0)) else {
            return;
        };
        if (s.flags & status_page::FLAG_POISONED) != 0
            || s.fault_epoch != self.cached_fault_epoch
            || s.suspends != self.cached_suspends
            || s.recovery_epoch != self.cached_recovery_epoch
        {
            return;
        }
        let cur_gen = self.address_space_generation;
        let mut free_now = false;
        if let Some(ref mut ring) = self.pm4_ring {
            if ring.as_generation != cur_gen {
                return;
            }
            // Reject ambiguous 32-bit wrap windows (fall back to kernel WAIT_FENCE retire).
            if let (Some(front), Some(back)) = (ring.in_flight.front(), ring.in_flight.back()) {
                if front.fence.value == 0
                    || back.fence.value == 0
                    || front.fence.value > u64::from(u32::MAX)
                    || back.fence.value > u64::from(u32::MAX)
                    || (back.fence.value as u32).wrapping_sub(front.fence.value as u32)
                        >= (1u32 << 30)
                {
                    return;
                }
            }
            while let Some(front) = ring.in_flight.front() {
                if front.fence.generation != cur_gen
                    || front.fence.value == 0
                    || front.fence.value > u64::from(u32::MAX)
                {
                    break;
                }
                let f32v = front.fence.value as u32;
                let retired = (s.submitted.wrapping_sub(f32v) as i32) >= 0
                    && (s.global_retired.wrapping_sub(f32v) as i32) >= 0;
                if retired {
                    ring.in_flight.pop_front();
                } else {
                    break;
                }
            }
            if ring.in_flight.is_empty()
                && !self.pm4_ring_direct_pinned
                && !self.pm4_ring_submit_pinned
            {
                ring.tail = 0;
                if ring.pending_purge {
                    free_now = true;
                }
            }
        }
        if free_now {
            self.purge_pm4_ring(true);
        }
    }

    /// P2: Retire completed spans, ensure `pm4_ring` exists, pin it against concurrent idle sweeps,
    /// and return the largest contiguous 64B-aligned free window for zero-copy C++ direct emission.
    pub fn begin_direct_ring_window(&mut self) -> Option<DirectRingWindow> {
        self.ensure_open().ok()?;
        if !self.pm4_ring_enabled || self.pm4_ring_submit_pinned || self.pm4_ring_direct_pinned {
            return None;
        }
        self.retire_completed_ibs_from_status_page();
        if !self.ensure_pm4_ring_for_bytes(64 * 1024) {
            return None;
        }
        let ring = self.pm4_ring.as_ref()?;
        if ring.pending_purge || ring.as_generation != self.address_space_generation {
            return None;
        }
        let cap = ring.size_bytes;
        let (slice_start, raw_avail) = if ring.in_flight.is_empty() {
            (0usize, cap.saturating_sub(IB2_BLOCK_ALIGN_BYTES))
        } else {
            let head = ring.in_flight.front()?.start;
            if ring.tail >= head {
                let tail_space = cap.saturating_sub(ring.tail);
                let head_space = head.saturating_sub(IB2_BLOCK_ALIGN_BYTES);
                if tail_space >= head_space {
                    (ring.tail, tail_space)
                } else {
                    (0usize, head_space)
                }
            } else {
                (ring.tail, head.saturating_sub(ring.tail).saturating_sub(IB2_BLOCK_ALIGN_BYTES))
            }
        };
        let avail = (raw_avail.min(PM4_RING_MAX_SUBMIT_BYTES)) & !(IB2_BLOCK_ALIGN_BYTES - 1);
        if avail < 4096 || slice_start.checked_add(avail).is_none_or(|e| e > cap) {
            return None;
        }
        let cpu_ptr = unsafe { ring.cpu_ptr.add(slice_start) };
        let gpu_iova = ring.iova.wrapping_add(slice_start as u64);
        let as_generation = ring.as_generation;
        self.pm4_ring_direct_pinned = true;
        Some(DirectRingWindow {
            slice_start,
            cpu_ptr,
            gpu_iova,
            capacity_bytes: avail,
            as_generation,
        })
    }

    /// Release a reserved direct-ring window without advancing `ring.tail` (used on fallback/error).
    pub fn abort_direct_ring_window(&mut self) {
        self.pm4_ring_direct_pinned = false;
    }

    /// P2: Commit a single-segment PM4 submission already written & patched directly into
    /// `Pm4RingArena` at `slice_start` (zero IB1 copy, zero IB2 re-validation, zero Vec allocs).
    pub fn prepare_submit_direct_ring_with_manifest(
        &mut self,
        slice_start: usize,
        used_bytes: usize,
        ib1_bytes: usize,
        scoped_imports: &[ScopedImportAccess],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<PreparedKernelSubmit, XnuAdrenoError> {
        self.ensure_open()?;
        self.pm4_ring_direct_pinned = false;
        if used_bytes == 0
            || ib1_bytes == 0
            || ib1_bytes > used_bytes
            || (used_bytes & (IB2_BLOCK_ALIGN_BYTES - 1)) != 0
        {
            return Err(XnuAdrenoError::InvalidArgument("invalid direct ring submit bounds"));
        }
        if let Some(wf) = wait_fence {
            self.validate_wait_fence(wf)?;
        }
        let (ring_handle, ring_iova, ring_ptr, ring_cap) = match self.pm4_ring.as_ref() {
            Some(r) if r.as_generation == self.address_space_generation => {
                (r.handle, r.iova, r.cpu_ptr, r.size_bytes)
            }
            _ => {
                return Err(XnuAdrenoError::InvalidArgument("direct ring invalidated before commit"));
            }
        };
        let Some(new_tail) = slice_start.checked_add(used_bytes) else {
            return Err(XnuAdrenoError::InvalidArgument("direct ring tail overflow"));
        };
        if new_tail > ring_cap {
            return Err(XnuAdrenoError::InvalidArgument("direct ring slice out of bounds"));
        }

        let coherent = self.owned_is_coherent();
        if coherent {
            arm64_release_store_barrier();
        } else {
            arm64_clean_dcache_range(unsafe { ring_ptr.add(slice_start) }, used_bytes);
            self.cpu_clean_count += 1;
        }

        let use_manifest = self.manifest_submit_active();
        let manifest_flex_active = self.manifest_flex_active();
        let include_ro_iosurface = use_manifest && manifest_flex_active;
        let kernel_has_seed = (self.params.flags & params_flags::SUBMIT_MANIFEST_SEED) != 0;
        let mut resolved_imports = core::mem::take(&mut self.submit_resolved_imports);
        resolved_imports.clear();
        let mut imports_all_valid = true;
        if use_manifest || self.scoped_submit_supported {
            for entry in scoped_imports {
                if let Some(bo) = self.bos.get(&entry.token.id) {
                    if bo.token != entry.token || bo.as_generation != self.address_space_generation {
                        imports_all_valid = false;
                        break;
                    }
                    // Wave 4: Under Method 21 SubmitManifestFlex (160 accesses), include RO coherent
                    // `ExternalIoSurface` reads (`is_write=false`) so kernel `NativeAdrenoSubmit` sees
                    // 100% of WindowServer's reads of Ring-1 client IOSurfaces for cross-ring RAW/WAW/WAR
                    // preemption ordering (kernel skips DC CIVAC & iosid-write tracking on RO WB-IS BOs).
                    let needs_manifest = bo.is_imported
                        && (bo.descriptor.visibility.coherency_mode
                            != CoherencyMode::OwnedCoherent as u32
                            || (bo.descriptor.visibility.gpu_access_mask & map_perm::WRITE) != 0
                            || entry.is_write
                            || (include_ro_iosurface
                                && bo.descriptor.token.kind
                                    == native_metal_schema::ResourceKind::ExternalIoSurface as u16));
                    if needs_manifest {
                        let pages_u64 = (bo.size_bytes.saturating_add(4095)) >> 12;
                        if pages_u64 == 0
                            || pages_u64 > u64::from(access_flags::PAGE_COUNT_MASK)
                        {
                            imports_all_valid = false;
                            break;
                        }
                        let pages = pages_u64 as u32;
                        if let Some(existing) =
                            resolved_imports.iter_mut().find(|e| e.0 == bo.handle)
                        {
                            existing.2 |= entry.is_write;
                            if existing.3 != entry.cpu_tag {
                                existing.3 = 0;
                            }
                        } else {
                            resolved_imports.push((
                                bo.handle,
                                pages,
                                entry.is_write,
                                entry.cpu_tag,
                            ));
                        }
                    }
                } else {
                    imports_all_valid = false;
                    break;
                }
            }
        }
        let scoped_entries: Option<Vec<(u64, u64)>> = if !use_manifest
            && self.scoped_submit_supported
            && imports_all_valid
            && 1 + resolved_imports.len() <= NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS
        {
            Some(
                resolved_imports
                    .iter()
                    .map(|&(h, _, is_write, _)| (h, if is_write { 3u64 } else { 1u64 }))
                    .collect(),
            )
        } else {
            None
        };

        let mut sub = NativeAdrenoAbiSubmit {
            buffer_count: 1,
            reserved: 0,
            queue: self.queue_id,
            wait_fence: wait_fence.map(|f| f.value).unwrap_or(0),
            wait_timeout_ns,
            ..NativeAdrenoAbiSubmit::default()
        };
        sub.buffers[0] = NativeAdrenoAbiSubmitBuffer {
            handle: ring_handle,
            iova: ring_iova.wrapping_add(slice_start as u64),
            bytes: ib1_bytes as u64,
        };
        let manifest_seq = if use_manifest && imports_all_valid {
            self.manifest_seq = self.manifest_seq.wrapping_add(1);
            self.manifest_seq
        } else {
            0
        };
        self.pm4_ring_submit_pinned = true;
        Ok(PreparedKernelSubmit {
            owner: Arc::clone(&self.owner),
            sub,
            resolved_imports,
            imports_all_valid,
            use_manifest,
            manifest_flex_active,
            kernel_has_seed,
            manifest_seq,
            scoped_entries,
            ring_commit: Some((slice_start, used_bytes, new_tail)),
            uploaded: Vec::new(),
        })
    }

    fn reserve_pm4_ring_slice(&self, req_bytes: usize) -> Option<(usize, usize)> {
        if self.pm4_ring_direct_pinned || self.pm4_ring_submit_pinned {
            return None;
        }
        let ring = self.pm4_ring.as_ref()?;
        if ring.pending_purge
            || ring.as_generation != self.address_space_generation
            || req_bytes == 0
            || req_bytes >= ring.size_bytes
        {
            return None;
        }
        let cap = ring.size_bytes;
        if ring.in_flight.is_empty() {
            return Some((0, req_bytes));
        }
        let head = ring.in_flight.front()?.start;
        if ring.tail >= head {
            if ring.tail.checked_add(req_bytes).is_some_and(|end| end <= cap) {
                Some((ring.tail, ring.tail + req_bytes))
            } else if req_bytes < head {
                // Strictly `< head` preserves `new_tail < head` (zero tail==head full/empty ambiguity).
                Some((0, req_bytes))
            } else {
                None
            }
        } else if ring.tail.checked_add(req_bytes).is_some_and(|end| end < head) {
            Some((ring.tail, ring.tail + req_bytes))
        } else {
            None
        }
    }

    /// Re-initialize an owned UBWC 4.0 texture BO's flag plane to `0xFF` (all uncompressed blocks)
    /// when recycling a pooled UBWC texture BO (`nm04a` 64K..2M BO pool invariant).
    pub fn reset_ubwc_flag_plane(
        &mut self,
        token: NmResourceToken,
        width: u32,
        height: u32,
        pixel_format: u16,
        sample_count: u32,
        stride_bytes: u32,
    ) -> Result<(), XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if bo.as_generation != self.address_space_generation || bo.is_imported {
            return Err(XnuAdrenoError::InvalidArgument(
                "reset_ubwc_flag_plane requires live owned BO",
            ));
        }
        let eff_samples = if sample_count == 0 { 1 } else { sample_count };
        let Some(u) = metal_plan::compute_ubwc4_layout(
            width,
            height,
            pixel_format,
            eff_samples,
            1,
            1,
        )
        .filter(|u| u.pixel_pitch == stride_bytes && bo.size_bytes >= u.total_bo_bytes) else {
            return Err(XnuAdrenoError::InvalidArgument(
                "reset_ubwc_flag_plane layout mismatch",
            ));
        };
        let Some(ptr) = bo.cpu_ptr else {
            return Err(XnuAdrenoError::InvalidArgument(
                "reset_ubwc_flag_plane BO has no CPU mapping",
            ));
        };
        let total_len = (u.total_bo_bytes as usize).min(bo.size_bytes as usize);
        let flag_len = (u.flag_total_bytes as usize).min(total_len);
        if !ptr.is_null() && flag_len > 0 {
            unsafe {
                core::ptr::write_bytes(
                    ptr,
                    metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE,
                    flag_len,
                );
                if total_len > flag_len {
                    core::ptr::write_bytes(ptr.add(flag_len), 0, total_len - flag_len);
                }
            }
            if !self.owned_is_coherent() {
                arm64_clean_dcache_range(ptr, total_len);
                self.cpu_clean_count += 1;
            }
        }
        Ok(())
    }

    /// Initialize the UBWC 4.0 flag plane of a sub-allocated owned heap BO slice at
    /// `byte_offset` to `0xFF` (uncompressed), cleaning CPU dcache when owned BOs are not
    /// hardware I/O coherent. Writes strictly the flag plane inside
    /// `[byte_offset, byte_offset + size_bytes)` and leaves adjacent/pixel bytes intact.
    pub fn init_ubwc_flag_plane_at_offset(
        &mut self,
        token: NmResourceToken,
        byte_offset: u64,
        size_bytes: u64,
        width: u32,
        height: u32,
        pixel_format: u16,
        sample_count: u32,
        stride_bytes: u32,
    ) -> Result<(), XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if bo.as_generation != self.address_space_generation || bo.is_imported {
            return Err(XnuAdrenoError::InvalidArgument(
                "init_ubwc_flag_plane_at_offset requires live owned BO",
            ));
        }
        let eff_samples = if sample_count == 0 { 1 } else { sample_count };
        let Some(u) = metal_plan::compute_ubwc4_layout(
            width,
            height,
            pixel_format,
            eff_samples,
            1,
            1,
        )
        .filter(|u| u.pixel_pitch == stride_bytes && size_bytes >= u.total_bo_bytes) else {
            return Err(XnuAdrenoError::InvalidArgument(
                "init_ubwc_flag_plane_at_offset layout mismatch",
            ));
        };
        let Some(end) = byte_offset.checked_add(size_bytes) else {
            return Err(XnuAdrenoError::InvalidArgument(
                "init_ubwc_flag_plane_at_offset range overflow",
            ));
        };
        if end > bo.size_bytes {
            return Err(XnuAdrenoError::InvalidArgument(
                "init_ubwc_flag_plane_at_offset range out of bounds",
            ));
        }
        let Some(ptr) = bo.cpu_ptr else {
            return Err(XnuAdrenoError::InvalidArgument(
                "init_ubwc_flag_plane_at_offset BO has no CPU mapping",
            ));
        };
        let flag_len = (u.flag_total_bytes as usize).min(size_bytes as usize);
        if !ptr.is_null() && flag_len > 0 {
            let sub_ptr = unsafe { ptr.add(byte_offset as usize) };
            unsafe {
                core::ptr::write_bytes(
                    sub_ptr,
                    metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE,
                    flag_len,
                );
            }
            if !self.owned_is_coherent() {
                arm64_clean_dcache_range(sub_ptr, flag_len);
                self.cpu_clean_count += 1;
            }
        }
        Ok(())
    }

    /// G4-1: 0-trap proactive retirement of GPU-completed `pending_ibs` via the RO shared status
    /// page (`global_retired` is the cross-ring minimum retired fence across ring 0 & ring 1).
    fn retire_completed_ibs_from_status_page(&mut self) {
        self.retire_pm4_ring_from_status_page();
        if self.pending_ibs.is_empty() || !self.status_epoch_valid {
            return;
        }
        let Some(s) = self.status_page.and_then(|p| Self::read_shared_status_raw(p.0)) else {
            return;
        };
        if (s.flags & status_page::FLAG_POISONED) != 0
            || s.fault_epoch != self.cached_fault_epoch
            || s.suspends != self.cached_suspends
            || s.recovery_epoch != self.cached_recovery_epoch
        {
            return;
        }
        self.retry_quarantined_ibs();
        let pressure = (self.params.flags & params_flags::MEMORY_PRESSURE) != 0;
        let mut remaining = VecDeque::with_capacity(self.pending_ibs.len());
        while let Some(ib) = self.pending_ibs.pop_front() {
            let retired = ib.as_generation == self.address_space_generation
                && ib.fence.value > 0
                && ib.fence.value <= u64::from(u32::MAX)
                && {
                    let f32v = ib.fence.value as u32;
                    (s.submitted.wrapping_sub(f32v) as i32) >= 0
                        && (s.global_retired.wrapping_sub(f32v) as i32) >= 0
                };
            if retired {
                self.push_or_free_retired_ib(ib, pressure);
            } else {
                remaining.push_back(ib);
            }
        }
        self.pending_ibs = remaining;
    }

    fn release_or_quarantine_ib(
        &mut self,
        handle: u64,
        cpu_token: Option<u32>,
        cpu_ptr: Option<*mut u8>,
        iova: u64,
        size_bytes: u64,
        as_generation: u64,
    ) {
        let range = if size_bytes > 0 { Some((iova, size_bytes)) } else { None };
        if let Some((rem_tok, rem_ptr)) = self.cleanup_raw_bo_step(handle, cpu_token, cpu_ptr, range) {
            self.quarantined_ibs.push(PooledIbBo {
                handle,
                iova,
                size_bytes,
                as_generation,
                cpu_token: rem_tok,
                cpu_ptr: rem_ptr,
                retired_at: Instant::now(),
            });
        }
    }

    fn alloc_iova(&mut self, size: u64, align: u64) -> Result<u64, XnuAdrenoError> {
        match self.iova_alloc.alloc(size, align) {
            Ok(va) => Ok(va),
            Err(XnuAdrenoError::VaSpaceExhausted)
                if !self.retired_ib_bos.is_empty() || !self.quarantined_ibs.is_empty() =>
            {
                // Reclaim pooled & retry quarantined IB IOVA ranges before reporting VaSpaceExhausted!
                self.purge_ib_pool();
                self.iova_alloc.alloc(size, align)
            }
            Err(e) => Err(e),
        }
    }

    pub fn free_iova_bytes(&self) -> u64 {
        self.iova_alloc.free_bytes()
    }

    /// Stepped rollback helper: unmaps CPU view -> `BO_CPU_UNMAP` -> `BO_FREE` in strict order,
    /// returning `None` when completely freed (and IOVA reclaimed) or `Some((rem_tok, rem_ptr))`
    /// capturing the exact remaining cleanup step for future quarantine retry.
    fn cleanup_raw_bo_step(
        &mut self,
        handle: u64,
        cpu_token: Option<u32>,
        cpu_ptr: Option<*mut u8>,
        iova_range: Option<(u64, u64)>,
    ) -> Option<(u32, *mut u8)> {
        if let Some(tok) = cpu_token.filter(|&t| t != 0) {
            if let Some(ptr) = cpu_ptr.filter(|p| !p.is_null()) {
                if self.transport.unmap_cpu_view(tok, ptr).is_err() {
                    return Some((tok, ptr));
                }
            }
            let unmap_req = NativeAdrenoAbiBoCpuUnmap {
                handle,
                token: tok,
                reserved: 0,
            };
            if self
                .transport
                .call_tunnel(method::BO_CPU_UNMAP, as_bytes(&unmap_req), &mut [])
                .is_err()
            {
                return Some((tok, core::ptr::null_mut()));
            }
        }
        let free_req = NativeAdrenoAbiBoFree { handle };
        let free_res = self
            .transport
            .call_tunnel(method::BO_FREE, as_bytes(&free_req), &mut []);
        // P1-2: Only recycle IOVA after kernel BO_FREE succeeds; otherwise quarantine IOVA so the
        // SMMU mapping can never alias a newly allocated BO.
        if free_res.is_ok() {
            if let Some((va, sz)) = iova_range {
                self.iova_alloc.free(va, sz);
            }
            None
        } else {
            Some((0, core::ptr::null_mut()))
        }
    }

    /// Leak-free rollback helper for mid-call error paths and Drop (#179.3).
    /// Returns `true` iff kernel `BO_FREE` succeeded (so IOVA was reclaimed).
    fn cleanup_raw_bo(
        &mut self,
        handle: u64,
        cpu_token: Option<u32>,
        cpu_ptr: Option<*mut u8>,
        iova_range: Option<(u64, u64)>,
    ) -> bool {
        self.cleanup_raw_bo_step(handle, cpu_token, cpu_ptr, iova_range)
            .is_none()
    }

    /// Rollback helper strictly for mid-`allocate_or_import` failures (NEVER called for IB retirement,
    /// which tracks failures exclusively in `quarantined_ibs`). If kernel `BO_FREE` fails, mints a
    /// pollable token in `quarantined_raw_bos` so FFI & ObjC retain IOSurface backing until freed.
    fn cleanup_or_quarantine_alloc_bo(
        &mut self,
        kind: u16,
        handle: u64,
        cpu_token: Option<u32>,
        cpu_ptr: Option<*mut u8>,
        iova_range: Option<(u64, u64)>,
    ) {
        if let Some((rem_tok, rem_ptr)) =
            self.cleanup_raw_bo_step(handle, cpu_token, cpu_ptr, iova_range)
        {
            let id = self.next_token_id;
            self.next_token_id += 1;
            let tok = NmResourceToken {
                id,
                generation: self.address_space_generation as u32,
                kind,
                flags: 0,
            };
            self.quarantined_raw_bos.insert(
                id,
                QuarantinedRawBo {
                    token: tok,
                    handle,
                    iova_range,
                    cpu_token: rem_tok,
                    cpu_ptr: rem_ptr,
                    tracked: false,
                },
            );
            self.last_failed_rollback_token = Some(tok);
        }
    }

    pub fn take_last_failed_rollback_token(&mut self) -> Option<NmResourceToken> {
        let tok = self.last_failed_rollback_token.take()?;
        if let Some(q) = self.quarantined_raw_bos.get_mut(&tok.id) {
            if q.token == tok {
                q.tracked = true;
            }
        }
        Some(tok)
    }

    /// Step 1 of unlocked owned-BO allocation (macOS Tunnel mode): validates layout/alignment and
    /// reserves an IOVA range under short `DeviceInner` lock so kernel `BO_ALLOC`/`BO_CPU_MAP`/
    /// `IOConnectMapMemory64`/UBWC flag init/`BO_MAP` execute completely outside `DeviceInner`.
    pub fn prepare_owned_alloc(
        &mut self,
        req: &ResourceAllocRequest,
    ) -> Result<PreparedOwnedBoAlloc, XnuAdrenoError> {
        self.ensure_open()?;
        self.last_failed_rollback_token = None;
        if req.external_handle.is_some() {
            return Err(XnuAdrenoError::InvalidArgument(
                "prepare_owned_alloc does not accept external_handle",
            ));
        }
        let page_sz = u64::from(ADRENO740_PAGE_BYTES);
        let align = u64::from(req.align_bytes.max(ADRENO740_PAGE_BYTES));
        if !align.is_power_of_two() {
            return Err(XnuAdrenoError::InvalidArgument("align_bytes not power of two"));
        }
        let aligned_sz = ((req.size_bytes.max(1) + page_sz - 1) / page_sz) * page_sz;
        let ubwc_flag_bytes = if req.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
            let Some(u) = [1u32, 2u32, 4u32].into_iter().find_map(|s| {
                metal_plan::compute_ubwc4_layout(
                    req.width,
                    req.height,
                    req.pixel_format,
                    s,
                    1,
                    1,
                )
                .filter(|u| u.pixel_pitch == req.stride_bytes && aligned_sz >= u.total_bo_bytes)
            }) else {
                return Err(XnuAdrenoError::InvalidArgument(
                    "UBWC 4.0 surface dimensions/stride/size do not match A740 macrotile layout",
                ));
            };
            (u.flag_total_bytes as usize).min(aligned_sz as usize)
        } else {
            if req.layout == native_metal_schema::ImageLayout::Tiled6_3 as u16
                && req.width > 0
                && req.height > 0
            {
                let ok = [1u32, 2u32, 4u32].into_iter().any(|s| {
                    metal_plan::compute_tiled63_layout(
                        req.width,
                        req.height,
                        req.pixel_format,
                        s,
                        1,
                    )
                    .is_some_and(|t| {
                        req.stride_bytes >= t.pixel_pitch
                            && (req.stride_bytes % t.pitch_align_bytes) == 0
                            && aligned_sz >= t.total_bo_bytes
                    })
                });
                if !ok {
                    return Err(XnuAdrenoError::InvalidArgument(
                        "TILE6_3 surface stride_bytes or size_bytes does not match A740 macrotile layout",
                    ));
                }
            }
            0usize
        };
        let iova = self.alloc_iova(aligned_sz, align)?;
        static PRIVATE_NONCOH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let private_noncoh = *PRIVATE_NONCOH.get_or_init(|| {
            matches!(
                std::env::var("NM_PRIVATE_BO_NONCOHERENT").as_deref(),
                Ok(v) if !v.is_empty() && v != "0"
            )
        });
        let bo_coherent = self.owned_is_coherent()
            && !(private_noncoh && req.visibility.cpu_access_mask == 0 && aligned_sz >= 65536);
        let no_cpu_map = (req.visibility.capability_flags & visibility_flags::NO_CPU_MAP) != 0;
        Ok(PreparedOwnedBoAlloc {
            owner: Arc::clone(&self.owner),
            req: *req,
            iova,
            aligned_sz,
            align,
            as_generation: self.address_space_generation,
            owned_is_coherent: bo_coherent,
            is_ubwc: req.layout == native_metal_schema::ImageLayout::Ubwc4 as u16,
            no_cpu_map,
            ubwc_flag_bytes,
        })
    }

    /// Step 3 of unlocked owned-BO allocation: commits the kernel-mapped BO into `self.bos`
    /// (or recycles/quarantines IOVA & handle on error / address-space generation change).
    pub fn finish_prepared_owned_alloc(
        &mut self,
        prep: PreparedOwnedBoAlloc,
        outcome: PreparedOwnedBoAllocOutcome,
    ) -> Result<NmResourceDescriptor, XnuAdrenoError> {
        self.check_owner(&prep.owner)?;
        self.last_failed_rollback_token = None;
        let iova_rng = Some((prep.iova, prep.aligned_sz));
        let mapped = match outcome.result {
            Ok(m) => m,
            Err(e) => {
                // self.iova_alloc is never reset across address_space_generation bumps,
                // so the reserved (prep.iova, prep.aligned_sz) range MUST always be reclaimed
                // (or quarantined with iova_rng until BO_FREE succeeds) even if generation changed.
                if let Some((handle, rem_tok, rem_ptr)) = outcome.failed_cleanup {
                    self.cleanup_or_quarantine_alloc_bo(
                        prep.req.kind,
                        handle,
                        if rem_tok != 0 { Some(rem_tok) } else { None },
                        if !rem_ptr.is_null() { Some(rem_ptr) } else { None },
                        iova_rng,
                    );
                } else {
                    self.iova_alloc.free(prep.iova, prep.aligned_sz);
                }
                return Err(e);
            }
        };
        if self.address_space_generation != prep.as_generation {
            self.cleanup_or_quarantine_alloc_bo(
                prep.req.kind,
                mapped.handle,
                if mapped.cpu_token != 0 { Some(mapped.cpu_token) } else { None },
                if !mapped.cpu_ptr.is_null() { Some(mapped.cpu_ptr) } else { None },
                iova_rng,
            );
            return Err(XnuAdrenoError::InvalidArgument(
                "address_space_generation changed during unlocked BO alloc",
            ));
        }
        let coherent = prep.owned_is_coherent;
        let eff_coherency = if coherent {
            CoherencyMode::OwnedCoherent
        } else {
            CoherencyMode::NonCoherent
        };
        let is_compressed = metal_plan::is_compressed_format(prep.req.pixel_format);
        let mut eff_vis_flags = if is_compressed {
            0
        } else {
            visibility_flags::GMEM_APPROVED_BY_BACKEND
        };
        if prep.is_ubwc {
            eff_vis_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
        } else if !is_compressed && prep.req.layout == native_metal_schema::ImageLayout::Linear as u16 {
            eff_vis_flags |= visibility_flags::SCANOUT_COMPATIBLE;
        }
        if !coherent {
            eff_vis_flags |= visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU;
        }
        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: prep.req.kind,
            flags: 0,
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va: mapped.mapped_iova,
                address_space_generation: self.address_space_generation,
                size_bytes: prep.aligned_sz,
                align_bytes: prep.align as u32,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: eff_coherency as u32,
                cpu_access_mask: prep.req.visibility.cpu_access_mask,
                gpu_access_mask: prep.req.visibility.gpu_access_mask,
                capability_flags: if eff_coherency == CoherencyMode::OwnedCoherent {
                    (prep.req.visibility.capability_flags | eff_vis_flags)
                        & !(visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                            | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU)
                } else {
                    prep.req.visibility.capability_flags | eff_vis_flags
                },
            },
            layout: prep.req.layout,
            pixel_format: prep.req.pixel_format,
            width: prep.req.width,
            height: prep.req.height,
            stride_bytes: prep.req.stride_bytes,
        };
        self.bos.insert(
            id,
            XnuBo {
                token,
                handle: mapped.handle,
                iova: mapped.mapped_iova,
                size_bytes: prep.aligned_sz,
                as_generation: self.address_space_generation,
                cpu_ptr: if !mapped.cpu_ptr.is_null() { Some(mapped.cpu_ptr) } else { None },
                cpu_token: if mapped.cpu_token != 0 { Some(mapped.cpu_token) } else { None },
                is_imported: false,
                descriptor,
            },
        );
        Ok(descriptor)
    }

    /// Step 1 of unlocked host/IOSurface import (macOS Tunnel mode): validates layout/alignment
    /// and reserves an IOVA range under short `DeviceInner` lock so kernel `BO_IMPORT`, `BO_MAP`
    /// (plus any RO->RW / uncached fallback probes), and `SET_METADATA` execute outside `DeviceInner`.
    pub fn prepare_host_import(
        &mut self,
        req: &ResourceAllocRequest,
    ) -> Result<PreparedHostImport, XnuAdrenoError> {
        self.ensure_open()?;
        self.last_failed_rollback_token = None;
        let Some(host_addr) = req.external_handle else {
            return Err(XnuAdrenoError::InvalidArgument(
                "prepare_host_import requires external_handle",
            ));
        };
        let page_sz = u64::from(ADRENO740_PAGE_BYTES);
        let align = u64::from(req.align_bytes.max(ADRENO740_PAGE_BYTES));
        if !align.is_power_of_two() {
            return Err(XnuAdrenoError::InvalidArgument("align_bytes not power of two"));
        }
        let aligned_sz = ((req.size_bytes.max(1) + page_sz - 1) / page_sz) * page_sz;
        let mut import_ubwc_layout: Option<metal_plan::Ubwc4Layout> = None;
        if req.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
            let is_bgra8 = req.pixel_format == native_metal_schema::PixelFormat::Bgra8Unorm as u16
                || req.pixel_format == native_metal_schema::PixelFormat::Bgra8UnormSrgb as u16;
            let Some(u) = (is_bgra8
                && req.kind == native_metal_schema::ResourceKind::ExternalIoSurface as u16)
                .then(|| {
                    metal_plan::compute_ubwc4_layout(
                        req.width,
                        req.height,
                        req.pixel_format,
                        1,
                        1,
                        1,
                    )
                })
                .flatten()
                .filter(|u| u.pixel_pitch == req.stride_bytes && aligned_sz >= u.total_bo_bytes)
            else {
                return Err(XnuAdrenoError::InvalidArgument(
                    "UBWC 4.0 external import requires validated BGRA8 IOSurface scanout layout",
                ));
            };
            import_ubwc_layout = Some(u);
        }
        if (self.params.flags & params_flags::HOST_IMPORT) == 0 {
            return Err(XnuAdrenoError::UnsupportedMethod(method::BO_IMPORT));
        }
        let iova = self.alloc_iova(aligned_sz, align)?;
        let is_compressed = metal_plan::is_compressed_format(req.pixel_format);
        let mut imp_flags = visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
            | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU
            | visibility_flags::EXTERNAL_SHARED;
        if !is_compressed {
            imp_flags |= visibility_flags::SCANOUT_COMPATIBLE;
        }
        if import_ubwc_layout.is_some() {
            imp_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND
                | visibility_flags::GMEM_APPROVED_BY_BACKEND;
        }
        let bpp = metal_plan::bytes_per_pixel_gmem(req.pixel_format);
        if req.width > 0
            && req.height > 0
            && bpp > 0
            && req.stride_bytes > 0
            && (req.stride_bytes & 63) == 0
        {
            let aligned_w = ((req.width + 15) / 16) * 16;
            let aligned_h = ((req.height + 3) / 4) * 4;
            let req_row = u64::from(aligned_w).saturating_mul(u64::from(bpp));
            let req_bytes = u64::from(req.stride_bytes).saturating_mul(u64::from(aligned_h));
            if u64::from(req.stride_bytes) >= req_row && aligned_sz >= req_bytes {
                imp_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
            }
        }
        let want_gpu_ro = (req.visibility.gpu_access_mask & map_perm::WRITE) == 0;
        let is_iosurface_import =
            req.kind == native_metal_schema::ResourceKind::ExternalIoSurface as u16;
        let want_rw_coherent_import = !want_gpu_ro
            && self.owned_is_coherent()
            && (req.kind == native_metal_schema::ResourceKind::Buffer as u16
                || (is_iosurface_import && self.import_rw_coherent_supported()));
        Ok(PreparedHostImport {
            owner: Arc::clone(&self.owner),
            req: *req,
            host_addr,
            iova,
            aligned_sz,
            align,
            as_generation: self.address_space_generation,
            want_gpu_ro,
            want_rw_coherent_import,
            import_uncached_probe: is_iosurface_import && self.import_uncached_probe_supported(),
            import_prefer_uncached: is_iosurface_import && self.import_prefer_uncached_supported(),
            base_vis_flags: imp_flags,
            import_ubwc_layout,
        })
    }

    /// Step 3 of unlocked host/IOSurface import: commits the kernel-mapped imported BO into
    /// `self.bos` & `self.imported_ids` (or recycles/quarantines IOVA & handle on error).
    pub fn finish_prepared_host_import(
        &mut self,
        prep: PreparedHostImport,
        outcome: PreparedHostImportOutcome,
    ) -> Result<NmResourceDescriptor, XnuAdrenoError> {
        self.check_owner(&prep.owner)?;
        self.last_failed_rollback_token = None;
        let iova_rng = Some((prep.iova, prep.aligned_sz));
        let mapped = match outcome.result {
            Ok(m) => m,
            Err(e) => {
                // Always reclaim (or quarantine until BO_FREE succeeds) the reserved IOVA
                // range even if address_space_generation changed while unlocked.
                if let Some(handle) = outcome.failed_cleanup_handle {
                    self.cleanup_or_quarantine_alloc_bo(
                        prep.req.kind,
                        handle,
                        None,
                        Some(prep.host_addr as *mut u8),
                        iova_rng,
                    );
                } else {
                    self.iova_alloc.free(prep.iova, prep.aligned_sz);
                }
                return Err(e);
            }
        };
        if self.address_space_generation != prep.as_generation {
            self.cleanup_or_quarantine_alloc_bo(
                prep.req.kind,
                mapped.handle,
                None,
                Some(prep.host_addr as *mut u8),
                iova_rng,
            );
            return Err(XnuAdrenoError::InvalidArgument(
                "address_space_generation changed during unlocked host import",
            ));
        }
        let ro_scanout_flag = if metal_plan::is_compressed_format(prep.req.pixel_format) {
            0
        } else {
            visibility_flags::SCANOUT_COMPATIBLE
        };
        let import_ubwc_flag = if prep.import_ubwc_layout.is_some() {
            visibility_flags::UBWC_APPROVED_BY_BACKEND
        } else {
            0
        };
        let effective_gpu_ro = (mapped.mapped_permissions & map_perm::WRITE) == 0;
        let (eff_coherency, eff_vis_flags, eff_gpu_access_mask) = if effective_gpu_ro {
            if self.owned_is_coherent() {
                (
                    CoherencyMode::OwnedCoherent,
                    visibility_flags::EXTERNAL_SHARED | ro_scanout_flag | import_ubwc_flag,
                    map_perm::READ,
                )
            } else {
                (
                    CoherencyMode::HostImportExplicitMaint,
                    visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::EXTERNAL_SHARED
                        | ro_scanout_flag
                        | import_ubwc_flag,
                    map_perm::READ,
                )
            }
        } else if mapped.effective_rw_coherent_import || mapped.effective_uncached_import {
            (
                CoherencyMode::OwnedCoherent,
                (prep.base_vis_flags
                    & !(visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU))
                    | visibility_flags::EXTERNAL_SHARED
                    | import_ubwc_flag,
                map_perm::READ | map_perm::WRITE,
            )
        } else {
            (
                CoherencyMode::HostImportExplicitMaint,
                prep.base_vis_flags | import_ubwc_flag,
                map_perm::READ | map_perm::WRITE,
            )
        };
        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: prep.req.kind,
            flags: 0,
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va: mapped.mapped_iova,
                address_space_generation: self.address_space_generation,
                size_bytes: prep.aligned_sz,
                align_bytes: prep.align as u32,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: eff_coherency as u32,
                cpu_access_mask: prep.req.visibility.cpu_access_mask,
                gpu_access_mask: eff_gpu_access_mask,
                capability_flags: if eff_coherency == CoherencyMode::OwnedCoherent {
                    (prep.req.visibility.capability_flags | eff_vis_flags)
                        & !(visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                            | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU)
                } else {
                    prep.req.visibility.capability_flags | eff_vis_flags
                },
            },
            layout: prep.req.layout,
            pixel_format: prep.req.pixel_format,
            width: prep.req.width,
            height: prep.req.height,
            stride_bytes: prep.req.stride_bytes,
        };
        self.imported_ids.insert(id);
        self.refresh_imported_inline();
        self.bos.insert(
            id,
            XnuBo {
                token,
                handle: mapped.handle,
                iova: mapped.mapped_iova,
                size_bytes: prep.aligned_sz,
                as_generation: self.address_space_generation,
                cpu_ptr: Some(prep.host_addr as *mut u8),
                cpu_token: None,
                is_imported: true,
                descriptor,
            },
        );
        Ok(descriptor)
    }

    pub fn has_quarantined_raw_bos(&self) -> bool {
        !self.quarantined_raw_bos.is_empty()
    }

    fn retry_quarantined_raw_bos_impl(&mut self, include_tracked: bool) {
        if self.quarantined_raw_bos.is_empty() {
            return;
        }
        let entries = core::mem::take(&mut self.quarantined_raw_bos);
        for (id, q) in entries {
            if !include_tracked && q.tracked {
                self.quarantined_raw_bos.insert(id, q);
                continue;
            }
            let tok = if q.cpu_token != 0 { Some(q.cpu_token) } else { None };
            let ptr = if !q.cpu_ptr.is_null() { Some(q.cpu_ptr) } else { None };
            if let Some((rem_tok, rem_ptr)) =
                self.cleanup_raw_bo_step(q.handle, tok, ptr, q.iova_range)
            {
                self.quarantined_raw_bos.insert(
                    id,
                    QuarantinedRawBo {
                        cpu_token: rem_tok,
                        cpu_ptr: rem_ptr,
                        ..q
                    },
                );
            }
        }
    }

    /// Retries untracked internal/temporary quarantined BOs (e.g. scanout query anchors).
    /// Entries claimed by FFI (`take_last_failed_rollback_token` or `finish_free_bo`) remain
    /// exclusively owned by `free_bo(tok)` / `prepare_free_bo(tok)` so FFI retirement receipts
    /// are never lost.
    pub fn retry_quarantined_raw_bos(&mut self) {
        self.retry_quarantined_raw_bos_impl(false);
    }

    pub fn poll_status(&mut self) -> Result<NativeAdrenoAbiStatus, XnuAdrenoError> {
        self.ensure_open()?;
        // M4.9 R2-1: Capture RO status-page snapshot BEFORE any GET_STATUS call.
        // If fault_epoch and suspends are unchanged and page is not poisoned, return in 0 traps.
        let snap_before = self.status_page.and_then(|p| Self::read_shared_status_raw(p.0));
        if self.status_epoch_valid {
            if let Some(s) = snap_before {
                if (s.flags & status_page::FLAG_POISONED) == 0
                    && s.fault_epoch == self.cached_fault_epoch
                    && s.suspends == self.cached_suspends
                    && s.recovery_epoch == self.cached_recovery_epoch
                {
                    self.status_page_poll_hits += 1;
                    return Ok(NativeAdrenoAbiStatus {
                        faults: self.last_faults,
                        suspends: self.last_suspends,
                    });
                }
            }
        }
        let mut st = NativeAdrenoAbiStatus::default();
        self.transport
            .call_tunnel(method::GET_STATUS, &[], as_bytes_mut(&mut st))?;
        if let Some(s) = snap_before {
            if (s.flags & status_page::FLAG_POISONED) == 0 {
                self.cached_fault_epoch = s.fault_epoch;
                self.cached_suspends = s.suspends;
                self.cached_recovery_epoch = s.recovery_epoch;
                self.status_epoch_valid = true;
            }
        }
        self.apply_polled_status(st)
    }

    /// Applies a `NativeAdrenoAbiStatus` fetched outside `DeviceInner`'s mutex (`poll_status_tunnel_raw`)
    /// so completion/wait threads never hold the device lock across an IOKit `GET_STATUS` syscall.
    pub fn apply_polled_status(
        &mut self,
        st: NativeAdrenoAbiStatus,
    ) -> Result<NativeAdrenoAbiStatus, XnuAdrenoError> {
        self.ensure_open()?;
        if st.faults != self.last_faults {
            let before = self.last_faults;
            self.last_faults = st.faults;
            self.last_suspends = st.suspends;
            self.address_space_generation += 1;
            self.purge_pm4_ring(true);
            self.purge_ib_pool();
            return Err(XnuAdrenoError::GpuFault {
                faults_before: before,
                faults_after: st.faults,
            });
        }
        if st.suspends != self.last_suspends {
            // NativeAdrenoPublish.cpp:369-382 increments `g.status.suspends` on a SUCCESSFUL
            // recoverable GPU restart ("after a restart every client goes on, as Metal's do")
            // while preserving every innocent client's SMMU address space and BO mappings.
            // Do NOT bump `address_space_generation` or return a fatal context-loss error here,
            // otherwise an unrelated app's recovered hang permanently bricks WindowServer with
            // StaleGeneration on every subsequent allocation.
            self.last_suspends = st.suspends;
            self.purge_pm4_ring(false);
            self.purge_ib_pool();
        }
        Ok(st)
    }

    pub fn query_timestamp(&mut self) -> Result<u64, XnuAdrenoError> {
        let mut ts = NativeAdrenoAbiTimestamp::default();
        self.transport
            .call_tunnel(method::GET_TIMESTAMP, &[], as_bytes_mut(&mut ts))?;
        Ok(ts.ticks)
    }

    pub fn set_priority(&mut self, foreground: u32, background: u32) -> Result<(), XnuAdrenoError> {
        let req = NativeAdrenoAbiPriority {
            foreground,
            background,
        };
        self.transport
            .call_tunnel(method::SET_PRIORITY, as_bytes(&req), &mut [])?;
        Ok(())
    }

    pub fn query_gop_mode(&mut self) -> Result<NgpMode, XnuAdrenoError> {
        let mut mode = NgpMode::default();
        self.transport.call_tunnel(
            NATIVE_ADRENO_HANDOFF_BASE + NGP_METHOD_MODE,
            &[],
            as_bytes_mut(&mut mode),
        )?;
        Ok(mode)
    }

    pub fn bo_cpu_ptr(&self, token: NmResourceToken) -> Option<(*mut u8, usize)> {
        self.ensure_open().ok()?;
        self.bos.get(&token.id).and_then(|b| {
            if b.token == token {
                b.cpu_ptr.map(|p| (p, b.size_bytes as usize))
            } else {
                None
            }
        })
    }

    pub fn write_bo(&mut self, token: NmResourceToken, offset: u64, data: &[u8]) -> Result<(), XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(XnuAdrenoError::InvalidArgument("write_bo overflow"))?;
        if end > bo.size_bytes {
            return Err(XnuAdrenoError::InvalidArgument("write_bo out of bounds"));
        }
        let ptr = bo.cpu_ptr.ok_or(XnuAdrenoError::InvalidBoHandle)?;
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset as usize), data.len());
        }
        Ok(())
    }

    pub fn read_bo(&mut self, token: NmResourceToken, offset: u64, len: usize) -> Result<Vec<u8>, XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let end = offset
            .checked_add(len as u64)
            .ok_or(XnuAdrenoError::InvalidArgument("read_bo overflow"))?;
        if end > bo.size_bytes {
            return Err(XnuAdrenoError::InvalidArgument("read_bo out of bounds"));
        }
        let ptr = bo.cpu_ptr.ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let mut out = vec![0u8; len];
        unsafe {
            core::ptr::copy_nonoverlapping(ptr.add(offset as usize), out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    pub fn free_bo(&mut self, token: NmResourceToken) -> Result<(), XnuAdrenoError> {
        self.ensure_open()?;
        self.free_bo_impl(token)
    }

    fn free_bo_impl(&mut self, token: NmResourceToken) -> Result<(), XnuAdrenoError> {
        // Also support retrying a quarantined mid-alloc rollback BO via its minted token!
        if let Some(q) = self
            .quarantined_raw_bos
            .get(&token.id)
            .copied()
            .filter(|q| q.token == token)
        {
            let tok = if q.cpu_token != 0 { Some(q.cpu_token) } else { None };
            let ptr = if !q.cpu_ptr.is_null() { Some(q.cpu_ptr) } else { None };
            if let Some((rem_tok, rem_ptr)) =
                self.cleanup_raw_bo_step(q.handle, tok, ptr, q.iova_range)
            {
                if let Some(entry) = self.quarantined_raw_bos.get_mut(&token.id) {
                    entry.cpu_token = rem_tok;
                    entry.cpu_ptr = rem_ptr;
                }
                return Err(XnuAdrenoError::IoKitError {
                    method: if rem_tok != 0 { method::BO_CPU_UNMAP } else { method::BO_FREE },
                    status: -1,
                });
            }
            self.quarantined_raw_bos.remove(&token.id);
            return Ok(());
        }
        // C2-P0.4: Validate & keep BO handle in `self.bos` until kernel BO_FREE succeeds so a
        // transient kernel error can be retried and never drops the handle silently.
        let (handle, cpu_token, cpu_ptr, iova, size_bytes) = {
            let bo = self
                .bos
                .get(&token.id)
                .filter(|b| b.token == token)
                .ok_or(XnuAdrenoError::InvalidBoHandle)?;
            (bo.handle, bo.cpu_token, bo.cpu_ptr, bo.iova, bo.size_bytes)
        };
        if let Some(tok) = cpu_token.filter(|&t| t != 0) {
            if let Some(ptr) = cpu_ptr.filter(|p| !p.is_null()) {
                self.transport.unmap_cpu_view(tok, ptr)?;
                if let Some(bo) = self.bos.get_mut(&token.id) {
                    bo.cpu_ptr = None;
                }
            }
            let unmap_req = NativeAdrenoAbiBoCpuUnmap {
                handle,
                token: tok,
                reserved: 0,
            };
            self.transport
                .call_tunnel(method::BO_CPU_UNMAP, as_bytes(&unmap_req), &mut [])?;
            if let Some(bo) = self.bos.get_mut(&token.id) {
                bo.cpu_token = None;
            }
        }
        let free_req = NativeAdrenoAbiBoFree { handle };
        let free_res = self
            .transport
            .call_tunnel(method::BO_FREE, as_bytes(&free_req), &mut []);
        // P1-2 & C2-P0.4: Check BO_FREE result BEFORE removing BO entry or recycling IOVA so a
        // failed kernel free quarantines the VA range and retains the handle for retry.
        free_res?;
        self.bos.remove(&token.id);
        if self.imported_ids.remove(&token.id) {
            self.refresh_imported_inline();
        }
        self.iova_alloc.free(iova, size_bytes);
        Ok(())
    }

    fn resolve_imported_handle(&self, tok: NmResourceToken) -> Result<u64, XnuAdrenoError> {
        self.ensure_open()?;
        self.bos
            .get(&tok.id)
            .filter(|b| b.token == tok && b.is_imported)
            .map(|b| b.handle)
            .ok_or(XnuAdrenoError::InvalidBoHandle)
    }

    fn resolve_live_imported_handle(&self, tok: NmResourceToken) -> Result<u64, XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&tok.id)
            .filter(|b| b.token == tok && b.is_imported)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if bo.as_generation != self.address_space_generation {
            return Err(XnuAdrenoError::InvalidArgument(
                "BO belongs to lost address-space generation",
            ));
        }
        Ok(bo.handle)
    }

    /// v352: Query whether a host-imported IOSurface BO's physical backing is currently registered
    /// as an active SM8650 DPU scanout slot (`NativeLegacyDisplay::directSlots[]`).
    pub fn is_dpu_scanout_surface(
        &mut self,
        ios_tok: NmResourceToken,
    ) -> Result<(), XnuAdrenoError> {
        let ios_handle = self.resolve_live_imported_handle(ios_tok)?;
        self.send_scanout_link(ios_handle, None, [0; 4])
    }

    /// v348: Pair a host-imported swapchain IOSurface BO (`ios_tok`) with a WC UBWC 4.0 companion
    /// IOSurface BO (`comp_tok`) in kernel `opd2404_note_ubwc_companion` so SM8650 DPU scans out
    /// the UBWC 4.0 companion directly when CoreAnimation presents the original IOSurface.
    pub fn pair_ubwc_companion(
        &mut self,
        ios_tok: NmResourceToken,
        comp_tok: NmResourceToken,
        pixel_offset: u32,
        pixel_pitch: u32,
        flag_pitch: u32,
        total_bytes: u32,
    ) -> Result<(), XnuAdrenoError> {
        let ios_handle = self.resolve_live_imported_handle(ios_tok)?;
        self.send_scanout_link(
            ios_handle,
            Some(comp_tok),
            [pixel_offset, pixel_pitch, flag_pitch, total_bytes],
        )
    }

    /// Pair a host-imported swapchain anchor (`ios_tok`) with a WC UBWC 4.0 companion (`comp_tok`)
    /// in `Pending` state via `"UBWP"` (36 B). The companion stays invisible to DPU until
    /// `commit_ubwc_companion(ios_tok, ubwc_gen)` sends `"UBWR"`.
    #[allow(clippy::too_many_arguments)]
    pub fn pair_ubwc_companion_pending(
        &mut self,
        ios_tok: NmResourceToken,
        comp_tok: NmResourceToken,
        pixel_offset: u32,
        pixel_pitch: u32,
        flag_pitch: u32,
        total_bytes: u32,
        ubwc_gen: u64,
    ) -> Result<(), XnuAdrenoError> {
        if ubwc_gen == 0 {
            return Err(XnuAdrenoError::InvalidArgument("ubwc companion gen must be nonzero"));
        }
        if !self.ubwc_companion_state_supported() {
            return Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA));
        }
        let ios_handle = self.resolve_live_imported_handle(ios_tok)?;
        let comp_handle = self.resolve_live_imported_handle(comp_tok)?;
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        text[..4].copy_from_slice(b"UBWP");
        text[4..12].copy_from_slice(&comp_handle.to_le_bytes());
        let layout = [pixel_offset, pixel_pitch, flag_pitch, total_bytes];
        for (word, value) in text[12..28].chunks_exact_mut(4).zip(layout) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        text[28..36].copy_from_slice(&ubwc_gen.to_le_bytes());
        self.send_scanout_meta(ios_handle, 36, text)
    }

    /// Commit a matching `(ios_tok, ubwc_gen)` companion from `Pending` to `Ready` via `"UBWR"` (12 B).
    pub fn commit_ubwc_companion(
        &mut self,
        ios_tok: NmResourceToken,
        ubwc_gen: u64,
    ) -> Result<(), XnuAdrenoError> {
        if ubwc_gen == 0 {
            return Err(XnuAdrenoError::InvalidArgument("ubwc companion gen must be nonzero"));
        }
        if !self.ubwc_companion_state_supported() {
            return Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA));
        }
        let ios_handle = self.resolve_live_imported_handle(ios_tok)?;
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        text[..4].copy_from_slice(b"UBWR");
        text[4..12].copy_from_slice(&ubwc_gen.to_le_bytes());
        self.send_scanout_meta(ios_handle, 12, text)
    }

    /// Whether `"UBWI"` invalidation is allowed for previously accepted companion transactions.
    pub fn ubwc_companion_invalidate_allowed(&self) -> bool {
        self.ubwc_companion_state_supported() || self.ubwc_companion_state_ever_supported
    }

    /// Invalidate a matching `(ios_tok, ubwc_gen)` companion via `"UBWI"` (12 B). Stale generations
    /// never remove a newer successor. Remains permitted during shutdown even if live operational
    /// readiness changed after the kernel advertised `UBWC_COMPANION_STATE` (bit 12).
    pub fn invalidate_ubwc_companion(
        &mut self,
        ios_tok: NmResourceToken,
        ubwc_gen: u64,
    ) -> Result<(), XnuAdrenoError> {
        if ubwc_gen == 0 {
            return Err(XnuAdrenoError::InvalidArgument("ubwc companion gen must be nonzero"));
        }
        if !self.ubwc_companion_invalidate_allowed() {
            return Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA));
        }
        let ios_handle = self.resolve_imported_handle(ios_tok)?;
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        text[..4].copy_from_slice(b"UBWI");
        text[4..12].copy_from_slice(&ubwc_gen.to_le_bytes());
        self.send_scanout_meta(ios_handle, 12, text)
    }

    /// Identify an IOSurface before a Metal root exists. The display needs
    /// only the physical key of its first page. Pin it for the metadata
    /// call without mapping an overlapping subrange into the GPU VM.
    pub fn link_scanout_address(
        &mut self,
        address: u64,
        companion: Option<NmResourceToken>,
        layout: [u32; 4],
    ) -> Result<(), XnuAdrenoError> {
        let bytes = u64::from(ADRENO740_PAGE_BYTES);
        if address == 0 || address % bytes != 0 || address.checked_add(bytes).is_none() {
            return Err(XnuAdrenoError::InvalidArgument("scanout anchor"));
        }
        if self.params.flags & params_flags::HOST_IMPORT == 0 {
            return Err(XnuAdrenoError::UnsupportedMethod(method::BO_IMPORT));
        }
        let mut reply = NativeAdrenoAbiBoAllocReply::default();
        self.transport.call_tunnel(
            method::BO_IMPORT,
            as_bytes(&NativeAdrenoAbiBoImport { address, bytes }),
            as_bytes_mut(&mut reply),
        )?;
        let result = self.send_scanout_link(reply.handle, companion, layout);
        // There is no GPU reference or client resource token for this BO.
        // A failed free still needs normal kernel-handle retirement.
        let previous = self.last_failed_rollback_token.take();
        self.cleanup_or_quarantine_alloc_bo(
            native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            reply.handle,
            None,
            None,
            None,
        );
        self.last_failed_rollback_token = previous;
        result
    }

    /// Unpair any kernel `gUbwcEntries[]` UBWC4 companion mapped to the imported anchor BO
    /// (`ios_tok`) by sending the 4-byte ASCII `"UBW0"` `SET_METADATA` payload on the anchor handle.
    pub fn unpair_ubwc_anchor(
        &mut self,
        ios_tok: NmResourceToken,
    ) -> Result<(), XnuAdrenoError> {
        let ios_handle = self
            .bos
            .get(&ios_tok.id)
            .filter(|b| b.token == ios_tok && b.is_imported)
            .map(|b| b.handle)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        self.send_unpair_ubwc_anchor(ios_handle)
    }

    /// Tag an imported IOSurface BO with its kernel `IOSurfaceID` via 8-byte `"ISID"` + LE `u32`
    /// `SET_METADATA` payload so kernel `IOSurfaceLock` can wait on any in-flight GPU write fence
    /// targeting this surface without stalling WindowServer on GPU completion.
    pub fn set_iosurface_id(
        &mut self,
        ios_tok: NmResourceToken,
        iosurface_id: u32,
    ) -> Result<(), XnuAdrenoError> {
        if iosurface_id == 0 {
            return Err(XnuAdrenoError::InvalidArgument("iosurface_id must be nonzero"));
        }
        let ios_handle = self
            .bos
            .get(&ios_tok.id)
            .filter(|b| b.token == ios_tok && b.is_imported)
            .map(|b| b.handle)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        text[..4].copy_from_slice(b"ISID");
        text[4..8].copy_from_slice(&iosurface_id.to_le_bytes());
        self.send_scanout_meta(ios_handle, 8, text)
    }

    /// Unpair any kernel `gUbwcEntries[]` UBWC4 companion mapped to an anchor IOSurface address
    /// when no Metal root BO exists yet (1-page unmapped `BO_IMPORT` -> `SET_METADATA("UBW0")`
    /// -> `BO_FREE`, mirroring `link_scanout_address`).
    pub fn unpair_ubwc_anchor_address(
        &mut self,
        address: u64,
    ) -> Result<(), XnuAdrenoError> {
        let bytes = u64::from(ADRENO740_PAGE_BYTES);
        if address == 0 || address % bytes != 0 || address.checked_add(bytes).is_none() {
            return Err(XnuAdrenoError::InvalidArgument("scanout anchor"));
        }
        if self.params.flags & params_flags::HOST_IMPORT == 0 {
            return Err(XnuAdrenoError::UnsupportedMethod(method::BO_IMPORT));
        }
        let mut reply = NativeAdrenoAbiBoAllocReply::default();
        self.transport.call_tunnel(
            method::BO_IMPORT,
            as_bytes(&NativeAdrenoAbiBoImport { address, bytes }),
            as_bytes_mut(&mut reply),
        )?;
        let result = self.send_unpair_ubwc_anchor(reply.handle);
        let previous = self.last_failed_rollback_token.take();
        self.cleanup_or_quarantine_alloc_bo(
            native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            reply.handle,
            None,
            None,
            None,
        );
        self.last_failed_rollback_token = previous;
        result
    }

    /// Read-only authoritative companion validation (`"UBWQ"`, 28 B): verifies that `(address,
    /// companion, layout)` matches a live `Ready` DPU companion registration without mutating BO
    /// state. Read-only imported `companion` BOs are allowed.
    pub fn query_ubwc_companion_address(
        &mut self,
        address: u64,
        companion: NmResourceToken,
        layout: [u32; 4],
    ) -> Result<(), XnuAdrenoError> {
        let bytes = u64::from(ADRENO740_PAGE_BYTES);
        if address == 0 || address % bytes != 0 || address.checked_add(bytes).is_none() {
            return Err(XnuAdrenoError::InvalidArgument("scanout anchor"));
        }
        if self.params.flags & params_flags::HOST_IMPORT == 0 {
            return Err(XnuAdrenoError::UnsupportedMethod(method::BO_IMPORT));
        }
        if !self.ubwc_companion_state_supported() {
            return Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA));
        }
        let comp_handle = self.resolve_live_imported_handle(companion)?;
        let mut reply = NativeAdrenoAbiBoAllocReply::default();
        self.transport.call_tunnel(
            method::BO_IMPORT,
            as_bytes(&NativeAdrenoAbiBoImport { address, bytes }),
            as_bytes_mut(&mut reply),
        )?;
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        text[..4].copy_from_slice(b"UBWQ");
        text[4..12].copy_from_slice(&comp_handle.to_le_bytes());
        for (word, value) in text[12..28].chunks_exact_mut(4).zip(layout) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        let result = match self.send_scanout_meta(reply.handle, 28, text) {
            Err(XnuAdrenoError::IoKitError {
                method: method::SET_METADATA,
                status,
            }) if status == (0xe000_02c7u32 as i32) => {
                Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA))
            }
            other => other,
        };
        let previous = self.last_failed_rollback_token.take();
        self.cleanup_or_quarantine_alloc_bo(
            native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            reply.handle,
            None,
            None,
            None,
        );
        self.last_failed_rollback_token = previous;
        result
    }

    /// Phase 2 Video UBWC (`"VIDQ"`, 64 B): fast read-only query of whether an imported anchor
    /// IOSurface BO currently has a ready Iris33 companion (`NV12_UBWC` / `TP10_UBWC`).
    pub fn resolve_live_imported_bo_handle(
        &self,
        anchor: NmResourceToken,
    ) -> Result<u64, XnuAdrenoError> {
        self.resolve_live_imported_handle(anchor)
    }

    pub fn resolve_imported_bo_handle_any_gen(
        &self,
        tok: NmResourceToken,
    ) -> Result<u64, XnuAdrenoError> {
        self.bos
            .get(&tok.id)
            .filter(|b| b.token == tok && b.is_imported)
            .map(|b| b.handle)
            .ok_or(XnuAdrenoError::InvalidBoHandle)
    }

    pub fn alloc_video_ubwc_iova(&mut self, aligned_sz: u64) -> Result<(u64, u64), XnuAdrenoError> {
        let page = u64::from(ADRENO740_PAGE_BYTES);
        let iova = self.iova_alloc.alloc(aligned_sz, page)?;
        Ok((iova, self.address_space_generation))
    }

    pub fn release_unused_iova(&mut self, iova: u64, aligned_sz: u64) {
        self.iova_alloc.free(iova, aligned_sz);
    }

    pub fn quarantine_failed_raw_bo(&mut self, handle: u64, iova_range: Option<(u64, u64)>) {
        self.cleanup_or_quarantine_alloc_bo(
            native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            handle,
            None,
            None,
            iova_range,
        );
    }

    pub fn finish_video_ubwc_import(
        &mut self,
        info: XnuVideoUbwcInfo,
        bo_handle: u64,
        mapped_iova: u64,
        aligned_sz: u64,
        prep_as_gen: u64,
    ) -> Result<(NmResourceDescriptor, XnuVideoUbwcInfo), XnuAdrenoError> {
        if self.address_space_generation != prep_as_gen {
            self.quarantine_failed_raw_bo(bo_handle, None);
            return Err(XnuAdrenoError::InvalidArgument(
                "address-space generation changed during unlocked VIDI import",
            ));
        }
        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            flags: 0,
        };
        let nm_fmt = if info.format == 2 {
            native_metal_schema::PixelFormat::YCbCrTp10 as u16
        } else {
            native_metal_schema::PixelFormat::YCbCr420v as u16
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va: mapped_iova,
                address_space_generation: self.address_space_generation,
                size_bytes: aligned_sz,
                align_bytes: ADRENO740_PAGE_BYTES,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: map_perm::READ,
                capability_flags: visibility_flags::EXTERNAL_SHARED
                    | visibility_flags::UBWC_APPROVED_BY_BACKEND,
            },
            layout: native_metal_schema::ImageLayout::Ubwc4 as u16,
            pixel_format: nm_fmt,
            width: info.width,
            height: info.height,
            stride_bytes: info.y_stride,
        };
        self.imported_ids.insert(id);
        self.refresh_imported_inline();
        self.bos.insert(
            id,
            XnuBo {
                token,
                handle: bo_handle,
                iova: mapped_iova,
                size_bytes: aligned_sz,
                as_generation: self.address_space_generation,
                cpu_ptr: None,
                cpu_token: None,
                is_imported: true,
                descriptor,
            },
        );
        Ok((descriptor, info))
    }

    pub fn query_video_ubwc(
        &mut self,
        anchor: NmResourceToken,
    ) -> Result<XnuVideoUbwcInfo, XnuAdrenoError> {
        let anchor_handle = self.resolve_live_imported_handle(anchor)?;
        let mut req = NativeAdrenoAbiMetadata {
            handle: anchor_handle,
            bytes: 64,
            reserved: 0,
            text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        req.text[0..4].copy_from_slice(b"VIDQ");
        let mut reply = NativeAdrenoAbiMetadata {
            handle: 0,
            bytes: 0,
            reserved: 0,
            text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        self.transport.call_tunnel(
            method::GET_METADATA,
            as_bytes(&req),
            as_bytes_mut(&mut reply),
        )?;
        parse_video_ubwc_reply(&reply, b"VIDQ")
            .map(|(info, _)| info)
            .ok_or(XnuAdrenoError::InvalidArgument("malformed VIDQ reply"))
    }

    /// Phase 2 Video UBWC (`"VIDI"`, 64 B): retains and imports the kernel-owned Iris33 companion
    /// `IOMemoryDescriptor` bound to `anchor` as a read-only GPU BO mapped into A750 SMMU.
    pub fn import_video_ubwc(
        &mut self,
        anchor: NmResourceToken,
        expected_comp_id: u64,
    ) -> Result<(NmResourceDescriptor, XnuVideoUbwcInfo), XnuAdrenoError> {
        let anchor_handle = self.resolve_live_imported_handle(anchor)?;
        let mut req = NativeAdrenoAbiMetadata {
            handle: anchor_handle,
            bytes: 64,
            reserved: 0,
            text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        req.text[0..4].copy_from_slice(b"VIDI");
        req.text[8..16].copy_from_slice(&expected_comp_id.to_le_bytes());
        let mut reply = NativeAdrenoAbiMetadata {
            handle: 0,
            bytes: 0,
            reserved: 0,
            text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        self.transport.call_tunnel(
            method::GET_METADATA,
            as_bytes(&req),
            as_bytes_mut(&mut reply),
        )?;
        let (info, bo_handle) = parse_video_ubwc_reply(&reply, b"VIDI")
            .ok_or(XnuAdrenoError::InvalidArgument("malformed VIDI reply"))?;
        if bo_handle == 0 {
            return Err(XnuAdrenoError::InvalidArgument("zero VIDI bo handle"));
        }
        let page = u64::from(ADRENO740_PAGE_BYTES);
        let aligned_sz = (u64::from(info.total_bytes) + page - 1) & !(page - 1);
        let iova = match self.iova_alloc.alloc(aligned_sz, page) {
            Ok(v) => v,
            Err(e) => {
                self.cleanup_or_quarantine_alloc_bo(
                    native_metal_schema::ResourceKind::ExternalIoSurface as u16,
                    bo_handle,
                    None,
                    None,
                    None,
                );
                return Err(e);
            }
        };
        let mut map_reply = NativeAdrenoAbiBoMapReply::default();
        let map_req = NativeAdrenoAbiBoMap {
            handle: bo_handle,
            iova,
            permissions: map_perm::READ,
            writeback: 0,
            shareability: map_perm::SHARE_OUTER,
            reserved: 0,
        };
        if let Err(e) = self.transport.call_tunnel(
            method::BO_MAP,
            as_bytes(&map_req),
            as_bytes_mut(&mut map_reply),
        ) {
            self.cleanup_or_quarantine_alloc_bo(
                native_metal_schema::ResourceKind::ExternalIoSurface as u16,
                bo_handle,
                None,
                None,
                Some((iova, aligned_sz)),
            );
            return Err(e);
        }
        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            flags: 0,
        };
        let nm_fmt = if info.format == 2 {
            native_metal_schema::PixelFormat::YCbCrTp10 as u16
        } else {
            native_metal_schema::PixelFormat::YCbCr420v as u16
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va: map_reply.iova,
                address_space_generation: self.address_space_generation,
                size_bytes: aligned_sz,
                align_bytes: ADRENO740_PAGE_BYTES,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: map_perm::READ,
                capability_flags: visibility_flags::EXTERNAL_SHARED
                    | visibility_flags::UBWC_APPROVED_BY_BACKEND,
            },
            layout: native_metal_schema::ImageLayout::Ubwc4 as u16,
            pixel_format: nm_fmt,
            width: info.width,
            height: info.height,
            stride_bytes: info.y_stride,
        };
        self.imported_ids.insert(id);
        self.refresh_imported_inline();
        self.bos.insert(
            id,
            XnuBo {
                token,
                handle: bo_handle,
                iova: map_reply.iova,
                size_bytes: aligned_sz,
                as_generation: self.address_space_generation,
                cpu_ptr: None,
                cpu_token: None,
                is_imported: true,
                descriptor,
            },
        );
        Ok((descriptor, info))
    }

    fn send_scanout_meta(
        &mut self,
        handle: u64,
        bytes: u32,
        text: [u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
    ) -> Result<(), XnuAdrenoError> {
        let meta_req = NativeAdrenoAbiMetadata {
            handle,
            bytes,
            reserved: 0,
            text,
        };
        self.transport
            .call_tunnel(method::SET_METADATA, as_bytes(&meta_req), &mut [])
            .map(|_| ())
    }

    fn send_unpair_ubwc_anchor(&mut self, ios_handle: u64) -> Result<(), XnuAdrenoError> {
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        text[..4].copy_from_slice(b"UBW0");
        self.send_scanout_meta(ios_handle, 4, text)
    }

    fn send_scanout_link(
        &mut self,
        ios_handle: u64,
        companion: Option<NmResourceToken>,
        layout: [u32; 4],
    ) -> Result<(), XnuAdrenoError> {
        let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
        let bytes = if let Some(token) = companion {
            let comp_handle = self.resolve_live_imported_handle(token)?;
            text[..4].copy_from_slice(b"UBWC");
            text[4..12].copy_from_slice(&comp_handle.to_le_bytes());
            for (word, value) in text[12..28].chunks_exact_mut(4).zip(layout) {
                word.copy_from_slice(&value.to_le_bytes());
            }
            28
        } else {
            text[..4].copy_from_slice(b"DPUQ");
            4
        };
        self.send_scanout_meta(ios_handle, bytes, text)
    }

    fn check_owner(&self, owner: &Arc<BackendOwner>) -> Result<(), XnuAdrenoError> {
        self.ensure_open()?;
        if !Arc::ptr_eq(&self.owner, owner) {
            return Err(XnuAdrenoError::InvalidArgument("foreign prepared operation"));
        }
        Ok(())
    }

    /// Step 1 of unlocked kernel BO free: extracts BO kernel handle & CPU mapping state under
    /// `DeviceInner` while keeping `(iova, size_bytes)` reserved in `iova_alloc` until kernel
    /// `BO_FREE` confirms success in `finish_free_bo`.
    pub fn prepare_free_bo(&mut self, token: NmResourceToken) -> Result<PreparedBoFree, XnuAdrenoError> {
        self.ensure_open()?;
        if let Some(q) = self
            .quarantined_raw_bos
            .get(&token.id)
            .copied()
            .filter(|q| q.token == token)
        {
            self.quarantined_raw_bos.remove(&token.id);
            return Ok(PreparedBoFree {
                owner: Arc::clone(&self.owner),
                token,
                handle: q.handle,
                cpu_token: if q.cpu_token != 0 { Some(q.cpu_token) } else { None },
                cpu_ptr: if !q.cpu_ptr.is_null() { Some(q.cpu_ptr) } else { None },
                iova_range: q.iova_range,
            });
        }
        let (handle, cpu_token, cpu_ptr, iova, size_bytes) = {
            let bo = self
                .bos
                .get(&token.id)
                .filter(|b| b.token == token)
                .ok_or(XnuAdrenoError::InvalidBoHandle)?;
            (bo.handle, bo.cpu_token, bo.cpu_ptr, bo.iova, bo.size_bytes)
        };
        self.bos.remove(&token.id);
        if self.imported_ids.remove(&token.id) {
            self.refresh_imported_inline();
        }
        Ok(PreparedBoFree {
            owner: Arc::clone(&self.owner),
            token,
            handle,
            cpu_token,
            cpu_ptr,
            iova_range: Some((iova, size_bytes)),
        })
    }

    /// Step 3 of unlocked kernel BO free: releases the reserved IOVA range on success, or
    /// quarantines the raw kernel handle (preserving remaining CPU unmap state) for retry.
    pub fn finish_free_bo(&mut self, outcome: PreparedBoFreeOutcome) -> Result<(), XnuAdrenoError> {
        let prep = outcome.prep;
        self.check_owner(&prep.owner)?;
        if outcome.result.is_ok() {
            if let Some((va, sz)) = prep.iova_range {
                self.iova_alloc.free(va, sz);
            }
            Ok(())
        } else {
            self.quarantined_raw_bos.insert(
                prep.token.id,
                QuarantinedRawBo {
                    token: prep.token,
                    handle: prep.handle,
                    iova_range: prep.iova_range,
                    cpu_token: prep.cpu_token.unwrap_or(0),
                    cpu_ptr: prep.cpu_ptr.unwrap_or_default(),
                    tracked: true,
                },
            );
            outcome.result
        }
    }

    /// Validates that a wait fence belongs to this backend's active timeline (`C2-P0.2`).
    fn validate_wait_fence(&self, f: NmFenceToken) -> Result<(), XnuAdrenoError> {
        if f.backend_kind != BackendKind::XnuAdreno as u32
            || f.ctx_id != self.queue_id as u32
            || f.generation != self.address_space_generation
        {
            return Err(XnuAdrenoError::InvalidArgument(
                "wait_fence belongs to different backend, queue, or address-space generation",
            ));
        }
        Ok(())
    }

    /// Uploads one or more PM4 IB word slices into kernel BOs and submits them via
    /// `NativeAdrenoMethodSubmit` (up to `NativeAdrenoAbiMaxBuffers = 128` IBs/submit).
    /// On any mid-call error, unwinds all temporary IB BOs, CPU maps, and IOVA ranges (#179.3).
    pub fn submit_ibs(
        &mut self,
        ibs: &[&[u32]],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        let segs: Vec<IbSubmitSegment<'_>> = ibs
            .iter()
            .map(|&words| IbSubmitSegment {
                ib1_words: words,
                ib2_words: &[],
                ib2_patches: &[],
            })
            .collect();
        self.submit_ibs_internal(&segs, None, wait_fence, wait_timeout_ns)
    }

    /// Scoped-import variant of `submit_ibs` supporting upstream `UniXNU/Adreno740` Method 19
    /// (`NativeAdrenoAbiSubmitManifest`, 4080 B) with automatic fallback to the A750 fork's
    /// 3872-byte `NativeAdrenoAbiSubmitScoped` and legacy 3104-byte `NativeAdrenoAbiSubmit`.
    pub fn submit_ibs_scoped(
        &mut self,
        ibs: &[&[u32]],
        scoped_imports: &[(NmResourceToken, bool)],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        let accesses: Vec<ScopedImportAccess> = scoped_imports
            .iter()
            .map(|&(token, is_write)| ScopedImportAccess {
                token,
                is_write,
                cpu_tag: 0,
            })
            .collect();
        let segs: Vec<IbSubmitSegment<'_>> = ibs
            .iter()
            .map(|&words| IbSubmitSegment {
                ib1_words: words,
                ib2_words: &[],
                ib2_patches: &[],
            })
            .collect();
        self.submit_ibs_internal(&segs, Some(&accesses), wait_fence, wait_timeout_ns)
    }

    /// Upstream `UniXNU/Adreno740` Method 19 `SubmitManifest` (`OPT-A1` + `P0-B1` `cpu_tag` skip)
    /// submission with automatic fallback to `NativeAdrenoAbiSubmitScoped` and legacy `Submit`.
    pub fn submit_ibs_with_manifest(
        &mut self,
        ibs: &[&[u32]],
        scoped_imports: &[ScopedImportAccess],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        let segs: Vec<IbSubmitSegment<'_>> = ibs
            .iter()
            .map(|&words| IbSubmitSegment {
                ib1_words: words,
                ib2_words: &[],
                ib2_patches: &[],
            })
            .collect();
        self.submit_ibs_internal(&segs, Some(scoped_imports), wait_fence, wait_timeout_ns)
    }

    /// Method 19 `SubmitManifest` submission supporting intra-BO IB2 blocks packed at 64B-aligned
    /// offsets after each IB1 segment (zero extra kernel BOs; `sub.buffers[idx].bytes = ib1_bytes`).
    pub fn submit_ib_segments_with_manifest(
        &mut self,
        segments: &[IbSubmitSegment<'_>],
        scoped_imports: &[ScopedImportAccess],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        self.submit_ibs_internal(segments, Some(scoped_imports), wait_fence, wait_timeout_ns)
    }

    fn submit_ibs_internal(
        &mut self,
        segments: &[IbSubmitSegment<'_>],
        scoped_imports: Option<&[ScopedImportAccess]>,
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        self.ensure_open()?;
        if segments.is_empty() {
            return Err(XnuAdrenoError::EmptySubmission);
        }
        if segments.len() > NATIVE_ADRENO_ABI_MAX_BUFFERS {
            return Err(XnuAdrenoError::TooManyIbs(segments.len()));
        }
        if let Some(wf) = wait_fence {
            self.validate_wait_fence(wf)?;
        }

        // G4-1: Proactively recycle GPU-completed IB BOs via the 0-trap shared status page
        // BEFORE popping from the IB pool so rapid async submits hit warm pool buckets!
        self.retire_completed_ibs_from_status_page();

        // Resolve deduplicated host-imported BO handles (+ page count & cpu_tag) once.
        // Entry tuple: (kernel_handle, page_count, is_write, cpu_tag).
        // Skip coherent `import ro` BOs (`OwnedCoherent` + `!(gpu_access_mask & WRITE)` + `!entry.is_write`):
        // kernel `NativeAdrenoVm.cpp:561-566,678` assigns `WorkSubmit=0, WorkComplete=0`, kernel `preflight`
        // forbids same-VM `import ro`+`import rw` physical aliasing, and `surfaceFenceProgress` only tracks
        // GPU writes. Keeping them out prevents WS from overflowing the 40-slot manifest!
        let use_manifest = self.manifest_submit_active() && scoped_imports.is_some();
        let include_ro_iosurface = use_manifest && self.manifest_flex_active();
        let mut resolved_imports: Vec<(u64, u32, bool, u64)> = Vec::new();
        let mut imports_all_valid = true;
        if let Some(leases) = scoped_imports {
            if use_manifest || self.scoped_submit_supported {
                for entry in leases {
                    if let Some(bo) = self.bos.get(&entry.token.id) {
                        if bo.token != entry.token
                            || bo.as_generation != self.address_space_generation
                        {
                            imports_all_valid = false;
                            break;
                        }
                        let needs_manifest = bo.is_imported
                            && (bo.descriptor.visibility.coherency_mode
                                != CoherencyMode::OwnedCoherent as u32
                                || (bo.descriptor.visibility.gpu_access_mask & map_perm::WRITE)
                                    != 0
                                || entry.is_write
                                || (include_ro_iosurface
                                    && bo.descriptor.token.kind
                                        == native_metal_schema::ResourceKind::ExternalIoSurface as u16));
                        if needs_manifest {
                            let pages_u64 = (bo.size_bytes.saturating_add(4095)) >> 12;
                            if pages_u64 == 0
                                || pages_u64 > u64::from(access_flags::PAGE_COUNT_MASK)
                            {
                                imports_all_valid = false;
                                break;
                            }
                            let pages = pages_u64 as u32;
                            if let Some(existing) =
                                resolved_imports.iter_mut().find(|e| e.0 == bo.handle)
                            {
                                existing.2 |= entry.is_write;
                                // Match NativeAdrenoVm.cpp:705: conflicting tags collapse to 0 (always clean).
                                if existing.3 != entry.cpu_tag {
                                    existing.3 = 0;
                                }
                            } else {
                                resolved_imports.push((
                                    bo.handle,
                                    pages,
                                    entry.is_write,
                                    entry.cpu_tag,
                                ));
                            }
                        }
                    } else {
                        imports_all_valid = false;
                        break;
                    }
                }
            }
        }
        let scoped_entries: Option<Vec<(u64, u64)>> = if !use_manifest
            && self.scoped_submit_supported
            && scoped_imports.is_some()
            && imports_all_valid
            && segments.len() + resolved_imports.len() <= NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS
        {
            Some(
                resolved_imports
                    .iter()
                    .map(|&(h, _, is_write, _)| (h, if is_write { 3u64 } else { 1u64 }))
                    .collect(),
            )
        } else {
            None
        };

        let mut sub = NativeAdrenoAbiSubmit {
            buffer_count: segments.len() as u32,
            reserved: 0,
            queue: self.queue_id,
            wait_fence: wait_fence.map(|f| f.value).unwrap_or(0),
            wait_timeout_ns,
            ..NativeAdrenoAbiSubmit::default()
        };

        // (handle, cpu_token, cpu_ptr, iova, bo_sz) — zero alloc on PM4 ring fast path
        let mut uploaded: Vec<(u64, Option<u32>, Option<*mut u8>, u64, u64)> = Vec::new();
        let coherent = self.owned_is_coherent();
        let rollback_gen = self.address_space_generation;

        // Pre-validate every segment & IB2 patch layout BEFORE touching either the PM4 ring or IB pool.
        struct PreparedSeg {
            ib1_byte_len: usize,
            total_bytes: usize,
            aligned_64: usize,
            placed_ib2: Vec<(u32, u32, usize)>,
            patch_entries: Vec<(usize, usize)>,
        }
        let mut prepared_segs: Vec<PreparedSeg> = Vec::with_capacity(segments.len());
        let mut total_ring_bytes: usize = 0;
        let mut used_spans = core::mem::take(&mut self.submit_used_spans);
        let mut ib2_place_map = core::mem::take(&mut self.submit_ib2_place_map);
        let prep_res: Result<(), XnuAdrenoError> = (|| {
            for seg in segments {
                let ib1_words = seg.ib1_words;
                let ib1_byte_len = match ib1_words.len().checked_mul(4) {
                    Some(n) if n > 0 => n,
                    _ => return Err(XnuAdrenoError::EmptySubmission),
                };
                let mut placed_ib2: Vec<(u32, u32, usize)> = Vec::new();
                let mut patch_entries: Vec<(usize, usize)> = Vec::new();
                let mut total_bytes = ib1_byte_len;
                if !seg.ib2_patches.is_empty() {
                    let mut cursor = ib1_byte_len;
                    used_spans.clear();
                    ib2_place_map.clear();
                    patch_entries.reserve(seg.ib2_patches.len());
                    let mut max_pkt_end: usize = 0;
                    let mut last_parent_idx: usize = 0;
                    for p in seg.ib2_patches {
                        let in_ib2 = (p.ib1_word_offset & IB2_PATCH_IN_IB2_FLAG) != 0;
                        let ib2_off = p.ib2_word_offset as usize;
                        let ib2_cnt = p.ib2_word_count as usize;
                        if p.ib2_word_count == 0
                            || p.ib2_word_count > IB2_MAX_DWORDS
                            || ib2_off.checked_add(ib2_cnt).is_none_or(|e| e > seg.ib2_words.len())
                        {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "malformed or out-of-bounds IB2 patch",
                            ));
                        }
                        let mut in_ib2_needs_align64 = false;
                        let dst_bo_off = if in_ib2 {
                            let dst_w = (p.ib1_word_offset & !IB2_PATCH_IN_IB2_FLAG) as usize;
                            if dst_w < 2
                                || dst_w.checked_add(2).is_none_or(|e| e > seg.ib2_words.len())
                            {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2-in-IB2 SDS patch",
                                ));
                            }
                            let valid_sds =
                                is_valid_ib2_sds_patch(seg.ib2_words, dst_w, p.ib2_word_count);
                            let valid_fs_tex =
                                seg.ib2_words[dst_w - 2] == CP_LOAD_STATE6_FRAG_PKT7_HDR_3
                                    && (seg.ib2_words[dst_w - 1] & CP_LOAD_STATE6_FS_TEX_INDIRECT_MASK)
                                        == CP_LOAD_STATE6_FS_TEX_INDIRECT_VAL
                                    && ((seg.ib2_words[dst_w - 1] >> 22) * 16) == p.ib2_word_count;
                            let valid_fs_tex_base =
                                seg.ib2_words[dst_w - 1] == SP_PS_TEXMEMOBJ_BASE_PKT4_HDR_2
                                    && (p.ib2_word_count % 16) == 0
                                    && p.ib2_word_count <= 128;
                            if !valid_sds && !valid_fs_tex && !valid_fs_tex_base {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2-in-IB2 SDS patch",
                                ));
                            }
                            in_ib2_needs_align64 = valid_fs_tex || valid_fs_tex_base;
                            let mut found_bo: Option<usize> = None;
                            if let Some(&(b_off, b_cnt, b_bo)) = placed_ib2.get(last_parent_idx) {
                                let bo_s = b_off as usize;
                                let bo_e = bo_s + (b_cnt as usize);
                                if dst_w >= bo_s && dst_w + 2 <= bo_e {
                                    found_bo = Some(b_bo + (dst_w - bo_s) * 4);
                                }
                            }
                            if found_bo.is_none() {
                                for (pi, &(b_off, b_cnt, b_bo)) in placed_ib2.iter().enumerate() {
                                    let bo_s = b_off as usize;
                                    let bo_e = bo_s + (b_cnt as usize);
                                    if dst_w >= bo_s && dst_w + 2 <= bo_e {
                                        last_parent_idx = pi;
                                        found_bo = Some(b_bo + (dst_w - bo_s) * 4);
                                        break;
                                    }
                                }
                            }
                            let Some(dbo) = found_bo else {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "IB2-in-IB2 SDS patch destination not in placed IB2",
                                ));
                            };
                            dbo
                        } else {
                            let ib1_off = p.ib1_word_offset as usize;
                            if ib1_off == 0
                                || ib1_off.checked_add(2).is_none_or(|e| e > ib1_words.len())
                            {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2 patch",
                                ));
                            }
                            let pkt_span = if ib1_off.checked_add(3).is_some_and(|e| e <= ib1_words.len())
                                && ib1_words[ib1_off - 1] == CP_INDIRECT_BUFFER_PKT7_HDR_3
                                && ib1_words[ib1_off + 2] == p.ib2_word_count
                            {
                                Some((ib1_off - 1, ib1_off + 3))
                            } else if ib1_off >= 2
                                && ib1_words[ib1_off - 2] == CP_LOAD_STATE6_FRAG_PKT7_HDR_3
                                && (ib1_words[ib1_off - 1] & CP_LOAD_STATE6_FS_TEX_INDIRECT_MASK)
                                    == CP_LOAD_STATE6_FS_TEX_INDIRECT_VAL
                                && ((ib1_words[ib1_off - 1] >> 22) * 16) == p.ib2_word_count
                            {
                                Some((ib1_off - 2, ib1_off + 2))
                            } else if ib1_words[ib1_off - 1] == SP_PS_TEXMEMOBJ_BASE_PKT4_HDR_2
                                && (p.ib2_word_count % 16) == 0
                                && p.ib2_word_count <= 128
                            {
                                Some((ib1_off - 1, ib1_off + 2))
                            } else {
                                None
                            };
                            let Some((pkt_start, pkt_end)) = pkt_span else {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2 patch",
                                ));
                            };
                            if pkt_start >= max_pkt_end {
                                max_pkt_end = pkt_end;
                            } else {
                                if used_spans
                                    .iter()
                                    .any(|&(s, e)| pkt_start < e && s < pkt_end)
                                {
                                    return Err(XnuAdrenoError::InvalidArgument(
                                        "duplicate or overlapping IB1 patch destination",
                                    ));
                                }
                                if pkt_end > max_pkt_end {
                                    max_pkt_end = pkt_end;
                                }
                            }
                            used_spans.push((pkt_start, pkt_end));
                            ib1_off * 4
                        };
                        let key = (p.ib2_word_offset, p.ib2_word_count);
                        let bo_off = if let Some(&existing_off) = ib2_place_map.get(&key) {
                            existing_off
                        } else if in_ib2 && !in_ib2_needs_align64 {
                            let ib2_bytes = ib2_cnt
                                .checked_mul(4)
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 byte overflow"))?;
                            if let Some(last) = placed_ib2.last_mut() {
                                if last.0.checked_add(last.1) == Some(p.ib2_word_offset)
                                    && last.2 + (last.1 as usize) * 4 == cursor
                                {
                                    let off_here = cursor;
                                    last.1 = last.1.checked_add(p.ib2_word_count)
                                        .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                    cursor = cursor.checked_add(ib2_bytes)
                                        .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                    ib2_place_map.insert(key, off_here);
                                    off_here
                                } else {
                                    let next_cur = cursor.checked_add(ib2_bytes)
                                        .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                    placed_ib2.push((p.ib2_word_offset, p.ib2_word_count, cursor));
                                    ib2_place_map.insert(key, cursor);
                                    let off_here = cursor;
                                    cursor = next_cur;
                                    off_here
                                }
                            } else {
                                let next_cur = cursor.checked_add(ib2_bytes)
                                    .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                placed_ib2.push((p.ib2_word_offset, p.ib2_word_count, cursor));
                                ib2_place_map.insert(key, cursor);
                                let off_here = cursor;
                                cursor = next_cur;
                                off_here
                            }
                        } else {
                            let aligned_cur = cursor
                                .checked_add(IB2_BLOCK_ALIGN_BYTES - 1)
                                .map(|v| v & !(IB2_BLOCK_ALIGN_BYTES - 1))
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                            let ib2_bytes = ib2_cnt
                                .checked_mul(4)
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 byte overflow"))?;
                            let next_cur = aligned_cur
                                .checked_add(ib2_bytes)
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                            placed_ib2.push((p.ib2_word_offset, p.ib2_word_count, aligned_cur));
                            ib2_place_map.insert(key, aligned_cur);
                            cursor = next_cur;
                            aligned_cur
                        };
                        patch_entries.push((dst_bo_off, bo_off));
                    }
                    total_bytes = cursor;
                }
                let aligned_64 = total_bytes
                    .checked_add(IB2_BLOCK_ALIGN_BYTES - 1)
                    .map(|v| v & !(IB2_BLOCK_ALIGN_BYTES - 1))
                    .ok_or(XnuAdrenoError::InvalidArgument("IB size overflow"))?;
                total_ring_bytes = total_ring_bytes
                    .checked_add(aligned_64)
                    .ok_or(XnuAdrenoError::InvalidArgument("IB total size overflow"))?;
                prepared_segs.push(PreparedSeg {
                    ib1_byte_len,
                    total_bytes,
                    aligned_64,
                    placed_ib2,
                    patch_entries,
                });
            }
            Ok(())
        })();
        used_spans.clear();
        if used_spans.capacity() <= 4096 {
            self.submit_used_spans = used_spans;
        }
        ib2_place_map.clear();
        if ib2_place_map.capacity() <= 4096 {
            self.submit_ib2_place_map = ib2_place_map;
        }
        prep_res?;

        // PERF-2: Try persistent 4 MiB PM4 ring first (0 BO_ALLOC / 0 BO_MAP / 0 BO_FREE).
        let mut ring_commit: Option<(usize, usize, usize)> = None; // (slice_start, len, new_tail)
        if total_ring_bytes <= PM4_RING_MAX_SUBMIT_BYTES && self.ensure_pm4_ring_for_bytes(total_ring_bytes) {
            if let Some((slice_start, new_tail)) = self.reserve_pm4_ring_slice(total_ring_bytes) {
                let (ring_handle, ring_iova, ring_ptr) = {
                    let r = self.pm4_ring.as_ref().unwrap();
                    (r.handle, r.iova, r.cpu_ptr)
                };
                let mut cur_off = slice_start;
                for (idx, (seg, prep)) in segments.iter().zip(prepared_segs.iter()).enumerate() {
                    let seg_ptr = unsafe { ring_ptr.add(cur_off) };
                    let seg_iova = ring_iova.wrapping_add(cur_off as u64);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            seg.ib1_words.as_ptr().cast::<u8>(),
                            seg_ptr,
                            prep.ib1_byte_len,
                        );
                        for &(src_off, word_cnt, bo_off) in &prep.placed_ib2 {
                            let src_ptr = seg.ib2_words.as_ptr().add(src_off as usize).cast::<u8>();
                            core::ptr::copy_nonoverlapping(
                                src_ptr,
                                seg_ptr.add(bo_off),
                                (word_cnt as usize) * 4,
                            );
                        }
                        for &(dst_bo_off, target_bo_off) in &prep.patch_entries {
                            let target_iova = seg_iova.wrapping_add(target_bo_off as u64);
                            let lo = (target_iova as u32).to_le_bytes();
                            let hi = ((target_iova >> 32) as u32).to_le_bytes();
                            let dst = seg_ptr.add(dst_bo_off);
                            core::ptr::copy_nonoverlapping(lo.as_ptr(), dst, 4);
                            core::ptr::copy_nonoverlapping(hi.as_ptr(), dst.add(4), 4);
                        }
                    }
                    sub.buffers[idx] = NativeAdrenoAbiSubmitBuffer {
                        handle: ring_handle,
                        iova: seg_iova,
                        bytes: prep.ib1_byte_len as u64,
                    };
                    cur_off += prep.aligned_64;
                }
                if coherent {
                    arm64_release_store_barrier();
                } else {
                    arm64_clean_dcache_range(unsafe { ring_ptr.add(slice_start) }, total_ring_bytes);
                    self.cpu_clean_count += 1;
                }
                ring_commit = Some((slice_start, total_ring_bytes, new_tail));
            } else {
                // If a compact 256 KiB client ring ran out of space while in-flight, schedule
                // promotion to 4 MiB once drained so sustained workloads avoid repeated fallbacks.
                if let Some(ref mut r) = self.pm4_ring {
                    if r.size_bytes < PM4_RING_BYTES {
                        self.pm4_ring_promoted = true;
                        r.pending_purge = true;
                    }
                }
                self.pm4_ring_fallbacks += 1;
            }
        } else if self.pm4_ring_enabled && self.pm4_ring.is_some() {
            self.pm4_ring_fallbacks += 1;
        }

        if ring_commit.is_none() {
        uploaded.reserve(segments.len());
        for (idx, (seg, prep)) in segments.iter().zip(prepared_segs.iter()).enumerate() {
            let ib1_words = seg.ib1_words;
            let ib1_byte_len = prep.ib1_byte_len;
            let placed_ib2 = &prep.placed_ib2;
            let total_bytes = prep.total_bytes;

            let page_sz = u64::from(ADRENO740_PAGE_BYTES);
            let aligned_sz = match (total_bytes as u64).checked_add(page_sz - 1) {
                Some(v) => (v / page_sz) * page_sz,
                None => {
                    for (h, tok, ptr, va, sz) in uploaded {
                        self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                    }
                    return Err(XnuAdrenoError::InvalidArgument("IB size overflow"));
                }
            };
            let (handle, cpu_token, ptr, iova, bo_sz) = if let Some(pooled) = self.pop_pooled_ib_bo(aligned_sz) {
                self.ib_pool_hits += 1;
                (
                    pooled.handle,
                    pooled.cpu_token,
                    pooled.cpu_ptr,
                    pooled.iova,
                    pooled.size_bytes,
                )
            } else {
                self.ib_pool_misses += 1;
                // G4-2: Bucket poolable IB BOs (<= 1 MiB) to power-of-two sizes (16 KiB..1 MiB)
                // so slight frame-to-frame PM4 size variation hits warm buckets!
                let alloc_sz = ib_pool_bucket_size(aligned_sz);
                let alloc_req = NativeAdrenoAbiBoAlloc {
                    bytes: alloc_sz,
                    align_log2: 12,
                    contiguous: 0,
                };
                let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
                let alloc_res = self.transport.call_tunnel(
                    method::BO_ALLOC,
                    as_bytes(&alloc_req),
                    as_bytes_mut(&mut alloc_rep),
                );
                let alloc_res = if alloc_res.is_err()
                    && (!self.retired_ib_bos.is_empty() || !self.quarantined_ibs.is_empty())
                {
                    // Reclaim cached/quarantined IB BOs under memory pressure and retry BO_ALLOC once!
                    self.purge_ib_pool();
                    self.transport.call_tunnel(
                        method::BO_ALLOC,
                        as_bytes(&alloc_req),
                        as_bytes_mut(&mut alloc_rep),
                    )
                } else {
                    alloc_res
                };
                if let Err(e) = alloc_res {
                    for (h, tok, ptr, va, sz) in uploaded {
                        self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                    }
                    return Err(e);
                }
                let handle = alloc_rep.handle;

                let iova = match self.alloc_iova(alloc_sz, page_sz) {
                    Ok(va) => va,
                    Err(e) => {
                        self.release_or_quarantine_ib(handle, None, None, 0, 0, rollback_gen);
                        for (h, tok, ptr, va, sz) in uploaded {
                            self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                        }
                        return Err(e);
                    }
                };

                let map_req = NativeAdrenoAbiBoMap {
                    handle,
                    iova,
                    permissions: map_perm::READ,
                    writeback: u32::from(coherent),
                    shareability: if coherent { map_perm::SHARE_INNER } else { map_perm::SHARE_OUTER },
                    reserved: 0,
                };
                let mut map_rep = NativeAdrenoAbiBoMapReply::default();
                if let Err(e) = self.transport.call_tunnel(
                    method::BO_MAP,
                    as_bytes(&map_req),
                    as_bytes_mut(&mut map_rep),
                ) {
                    self.release_or_quarantine_ib(handle, None, None, iova, alloc_sz, rollback_gen);
                    for (h, tok, ptr, va, sz) in uploaded {
                        self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                    }
                    return Err(e);
                }

                let cmap_req = NativeAdrenoAbiBoCpuMap { handle };
                let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
                if let Err(e) = self.transport.call_tunnel(
                    method::BO_CPU_MAP,
                    as_bytes(&cmap_req),
                    as_bytes_mut(&mut cmap_rep),
                ) {
                    self.release_or_quarantine_ib(handle, None, None, iova, alloc_sz, rollback_gen);
                    for (h, tok, ptr, va, sz) in uploaded {
                        self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                    }
                    return Err(e);
                }

                let (ptr, mapped_len) = match self.transport.map_cpu_view(cmap_rep.token) {
                    Ok(v) => v,
                    Err(e) => {
                        self.release_or_quarantine_ib(
                            handle,
                            Some(cmap_rep.token),
                            None,
                            iova,
                            alloc_sz,
                            rollback_gen,
                        );
                        for (h, tok, ptr, va, sz) in uploaded {
                            self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                        }
                        return Err(e);
                    }
                };
                if ptr.is_null() || (mapped_len as u64) < alloc_sz {
                    self.release_or_quarantine_ib(
                        handle,
                        Some(cmap_rep.token),
                        if ptr.is_null() { None } else { Some(ptr) },
                        iova,
                        alloc_sz,
                        rollback_gen,
                    );
                    for (h, tok, p, va, sz) in uploaded {
                        self.release_or_quarantine_ib(h, tok, p, va, sz, rollback_gen);
                    }
                    return Err(XnuAdrenoError::InvalidArgument(
                        "map_cpu_view returned mapping smaller than IB alloc_sz",
                    ));
                }
                (handle, cmap_rep.token, ptr, map_rep.iova, alloc_sz)
            };
            if (total_bytes as u64) > bo_sz {
                self.release_or_quarantine_ib(handle, Some(cpu_token), Some(ptr), iova, bo_sz, rollback_gen);
                for (h, tok, p, va, sz) in uploaded {
                    self.release_or_quarantine_ib(h, tok, p, va, sz, rollback_gen);
                }
                return Err(XnuAdrenoError::InvalidArgument("IB1+IB2 exceeds BO size"));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(ib1_words.as_ptr().cast::<u8>(), ptr, ib1_byte_len);
                for &(src_off, word_cnt, bo_off) in placed_ib2 {
                    let src_ptr = seg.ib2_words.as_ptr().add(src_off as usize).cast::<u8>();
                    core::ptr::copy_nonoverlapping(src_ptr, ptr.add(bo_off), (word_cnt as usize) * 4);
                }
                for &(dst_bo_off, target_bo_off) in &prep.patch_entries {
                    let target_iova = iova.wrapping_add(target_bo_off as u64);
                    let lo = (target_iova as u32).to_le_bytes();
                    let hi = ((target_iova >> 32) as u32).to_le_bytes();
                    let dst = ptr.add(dst_bo_off);
                    core::ptr::copy_nonoverlapping(lo.as_ptr(), dst, 4);
                    core::ptr::copy_nonoverlapping(hi.as_ptr(), dst.add(4), 4);
                }
            }
            if !coherent {
                // G2-2: Clean BOTH IB1 prefix AND all appended IB2 blocks!
                arm64_clean_dcache_range(ptr, total_bytes);
                self.cpu_clean_count += 1;
            }
            sub.buffers[idx] = NativeAdrenoAbiSubmitBuffer {
                handle,
                iova,
                bytes: ib1_byte_len as u64,
            };
            uploaded.push((handle, Some(cpu_token), Some(ptr), iova, bo_sz));
        }
        }

        let mut rep = NativeAdrenoAbiSubmitReply::default();
        const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
        const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
        let flex_res = if use_manifest {
            self.try_submit_manifest_flex(&sub, &resolved_imports, imports_all_valid, &mut rep)
        } else {
            None
        };
        let submit_res = if let Some(res) = flex_res {
            res
        } else if use_manifest {
            let kernel_has_seed = (self.params.flags & params_flags::SUBMIT_MANIFEST_SEED) != 0;
            let max_entries = if kernel_has_seed {
                NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES
            } else {
                NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES
            };
            let mut complete = imports_all_valid;
            let mut reasons: u32 = 0;
            if !imports_all_valid {
                reasons |= manifest_flags::REASON_UNRESOLVED_LEASE;
            }
            let send_count = if resolved_imports.len() > max_entries {
                complete = false;
                reasons |= manifest_flags::REASON_TOO_MANY_ACCESSES;
                max_entries
            } else {
                resolved_imports.len()
            };
            self.manifest_seq = self.manifest_seq.wrapping_add(1);
            let mut mreq = NativeAdrenoAbiSubmitManifest {
                base: sub,
                manifest_flags: manifest_flags::HAS_MANIFEST
                    | if complete { manifest_flags::COMPLETE } else { 0 }
                    | if kernel_has_seed { manifest_flags::HAS_CPU_TAGS } else { 0 }
                    | ((reasons & manifest_flags::REASON_MASK) << manifest_flags::REASON_SHIFT),
                access_count: send_count as u32,
                manifest_seq: self.manifest_seq,
                accesses: [NativeAdrenoAbiSubmitAccess::default();
                    NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES],
            };
            if kernel_has_seed {
                for (i, &(handle, pages, is_write, cpu_tag)) in
                    resolved_imports.iter().take(send_count).enumerate()
                {
                    let paf = (pages & access_flags::PAGE_COUNT_MASK)
                        | access_flags::READ
                        | if is_write { access_flags::WRITE } else { 0 };
                    mreq.accesses[i] = NativeAdrenoAbiSubmitAccess {
                        handle,
                        offset_pages: 0,
                        pages_and_flags: paf,
                        cpu_tag,
                    };
                }
            } else {
                // Legacy M4.7 kernel (bit 3 only): pack 60 x 16 B NativeAdrenoAbiSubmitAccessLegacy.
                let raw_dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        mreq.accesses.as_mut_ptr().cast::<u8>(),
                        core::mem::size_of::<NativeAdrenoAbiSubmitAccessLegacy>()
                            * NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES,
                    )
                };
                for (i, &(handle, pages, is_write, _)) in
                    resolved_imports.iter().take(send_count).enumerate()
                {
                    let paf = (pages & access_flags::PAGE_COUNT_MASK)
                        | access_flags::READ
                        | if is_write { access_flags::WRITE } else { 0 };
                    let leg = NativeAdrenoAbiSubmitAccessLegacy {
                        handle,
                        offset_pages: 0,
                        pages_and_flags: paf,
                    };
                    let off = i * core::mem::size_of::<NativeAdrenoAbiSubmitAccessLegacy>();
                    raw_dst[off..off + core::mem::size_of::<NativeAdrenoAbiSubmitAccessLegacy>()]
                        .copy_from_slice(as_bytes(&leg));
                }
            }
            let res = self.transport.call_tunnel(
                method::SUBMIT_MANIFEST,
                as_bytes(&mreq),
                as_bytes_mut(&mut rep),
            );
            if matches!(
                res,
                Err(XnuAdrenoError::UnsupportedMethod(method::SUBMIT_MANIFEST))
                    | Err(XnuAdrenoError::IoKitError {
                        method: method::SUBMIT_MANIFEST,
                        status: K_IORETURN_BAD_ARGUMENT | K_IORETURN_UNSUPPORTED,
                    })
            ) {
                self.manifest_submit_supported = false;
                self.transport
                    .call_tunnel(method::SUBMIT, as_bytes(&sub), as_bytes_mut(&mut rep))
            } else {
                if res.is_ok() {
                    self.manifest_submit_count += 1;
                }
                res
            }
        } else if let Some(ref entries) = scoped_entries {
            let mut sub_scoped = NativeAdrenoAbiSubmitScoped {
                buffer_count: sub.buffer_count,
                reserved: NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS | (entries.len() as u32),
                queue: sub.queue,
                wait_fence: sub.wait_fence,
                wait_timeout_ns: sub.wait_timeout_ns,
                ..NativeAdrenoAbiSubmitScoped::default()
            };
            let n_ib = sub.buffer_count as usize;
            sub_scoped.buffers[..n_ib].copy_from_slice(&sub.buffers[..n_ib]);
            for (i, &(handle, access)) in entries.iter().enumerate() {
                sub_scoped.buffers[n_ib + i] = NativeAdrenoAbiSubmitBuffer {
                    handle,
                    iova: 0,
                    bytes: access,
                };
            }
            let res = self.transport.call_tunnel(
                method::SUBMIT,
                as_bytes(&sub_scoped),
                as_bytes_mut(&mut rep),
            );
            if matches!(
                res,
                Err(XnuAdrenoError::IoKitError {
                    method: method::SUBMIT,
                    status: K_IORETURN_BAD_ARGUMENT,
                })
            ) {
                self.scoped_submit_supported = false;
                self.transport
                    .call_tunnel(method::SUBMIT, as_bytes(&sub), as_bytes_mut(&mut rep))
            } else {
                res
            }
        } else {
            self.transport
                .call_tunnel(method::SUBMIT, as_bytes(&sub), as_bytes_mut(&mut rep))
        };
        if let Err(e) = submit_res {
            let g = self.address_space_generation;
            for (h, tok, ptr, va, sz) in uploaded {
                self.release_or_quarantine_ib(h, tok, ptr, va, sz, g);
            }
            return Err(e);
        }

        let fence = NmFenceToken::new(
            BackendKind::XnuAdreno as u32,
            self.queue_id as u32,
            self.address_space_generation,
            rep.fence,
        );
        if let Some((slice_start, len, new_tail)) = ring_commit {
            self.pm4_ring_hits += 1;
            if let Some(ref mut ring) = self.pm4_ring {
                ring.tail = new_tail;
                ring.last_used = Instant::now();
                ring.in_flight.push_back(Pm4RingSpan {
                    fence,
                    start: slice_start,
                    _len: len,
                });
            }
        }
        let as_gen = self.address_space_generation;
        for (handle, cpu_token, cpu_ptr, iova, size_bytes) in uploaded {
            self.pending_ibs.push_back(PendingIbBo {
                fence,
                handle,
                iova,
                size_bytes,
                as_generation: as_gen,
                cpu_token,
                cpu_ptr,
            });
        }
        Ok(fence)
    }

    /// Step 1 of unlocked kernel submit: validate segments, upload IB1+IB2 into `pm4_ring` or
    /// pooled IB BOs, resolve manifest handles, and pin `pm4_ring` so the caller can release the
    /// device mutex during the blocking IOKit `SUBMIT`/`SUBMIT_MANIFEST` ioctl.
    pub fn prepare_submit_ib_segments_with_manifest(
        &mut self,
        segments: &[IbSubmitSegment<'_>],
        scoped_imports: &[ScopedImportAccess],
        wait_fence: Option<NmFenceToken>,
        wait_timeout_ns: u64,
    ) -> Result<PreparedKernelSubmit, XnuAdrenoError> {
        self.ensure_open()?;
        if segments.is_empty() {
            return Err(XnuAdrenoError::EmptySubmission);
        }
        if segments.len() > NATIVE_ADRENO_ABI_MAX_BUFFERS {
            return Err(XnuAdrenoError::TooManyIbs(segments.len()));
        }
        if let Some(wf) = wait_fence {
            self.validate_wait_fence(wf)?;
        }
        self.retire_completed_ibs_from_status_page();

        let use_manifest = self.manifest_submit_active();
        let manifest_flex_active = self.manifest_flex_active();
        let include_ro_iosurface = use_manifest && manifest_flex_active;
        let kernel_has_seed = (self.params.flags & params_flags::SUBMIT_MANIFEST_SEED) != 0;
        let mut resolved_imports = core::mem::take(&mut self.submit_resolved_imports);
        resolved_imports.clear();
        let mut imports_all_valid = true;
        if use_manifest || self.scoped_submit_supported {
            for entry in scoped_imports {
                if let Some(bo) = self.bos.get(&entry.token.id) {
                    if bo.token != entry.token || bo.as_generation != self.address_space_generation {
                        imports_all_valid = false;
                        break;
                    }
                    // Wave 4: Under Method 21 SubmitManifestFlex (160 accesses), include RO coherent
                    // `ExternalIoSurface` reads (`is_write=false`) so kernel `NativeAdrenoSubmit` sees
                    // 100% of WindowServer's reads of Ring-1 client IOSurfaces for cross-ring RAW/WAW/WAR
                    // preemption ordering (kernel skips DC CIVAC & iosid-write tracking on RO WB-IS BOs).
                    let needs_manifest = bo.is_imported
                        && (bo.descriptor.visibility.coherency_mode
                            != CoherencyMode::OwnedCoherent as u32
                            || (bo.descriptor.visibility.gpu_access_mask & map_perm::WRITE) != 0
                            || entry.is_write
                            || (include_ro_iosurface
                                && bo.descriptor.token.kind
                                    == native_metal_schema::ResourceKind::ExternalIoSurface as u16));
                    if needs_manifest {
                        let pages_u64 = (bo.size_bytes.saturating_add(4095)) >> 12;
                        if pages_u64 == 0
                            || pages_u64 > u64::from(access_flags::PAGE_COUNT_MASK)
                        {
                            imports_all_valid = false;
                            break;
                        }
                        let pages = pages_u64 as u32;
                        if let Some(existing) =
                            resolved_imports.iter_mut().find(|e| e.0 == bo.handle)
                        {
                            existing.2 |= entry.is_write;
                            if existing.3 != entry.cpu_tag {
                                existing.3 = 0;
                            }
                        } else {
                            resolved_imports.push((
                                bo.handle,
                                pages,
                                entry.is_write,
                                entry.cpu_tag,
                            ));
                        }
                    }
                } else {
                    imports_all_valid = false;
                    break;
                }
            }
        }
        let scoped_entries: Option<Vec<(u64, u64)>> = if !use_manifest
            && self.scoped_submit_supported
            && imports_all_valid
            && segments.len() + resolved_imports.len() <= NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS
        {
            Some(
                resolved_imports
                    .iter()
                    .map(|&(h, _, is_write, _)| (h, if is_write { 3u64 } else { 1u64 }))
                    .collect(),
            )
        } else {
            None
        };

        let mut sub = NativeAdrenoAbiSubmit {
            buffer_count: segments.len() as u32,
            reserved: 0,
            queue: self.queue_id,
            wait_fence: wait_fence.map(|f| f.value).unwrap_or(0),
            wait_timeout_ns,
            ..NativeAdrenoAbiSubmit::default()
        };
        let mut uploaded: Vec<(u64, Option<u32>, Option<*mut u8>, u64, u64)> = Vec::new();
        let coherent = self.owned_is_coherent();
        let rollback_gen = self.address_space_generation;

        let mut prepared_segs = core::mem::take(&mut self.submit_prepared_segs);
        prepared_segs.clear();
        let mut placed_ib2_all = core::mem::take(&mut self.submit_placed_ib2);
        placed_ib2_all.clear();
        let mut patch_entries_all = core::mem::take(&mut self.submit_patch_entries);
        patch_entries_all.clear();
        let mut total_ring_bytes: usize = 0;
        let mut used_spans = core::mem::take(&mut self.submit_used_spans);
        let mut ib2_place_map = core::mem::take(&mut self.submit_ib2_place_map);
        let prep_res: Result<(), XnuAdrenoError> = (|| {
            for seg in segments {
                let ib1_words = seg.ib1_words;
                let ib1_byte_len = match ib1_words.len().checked_mul(4) {
                    Some(n) if n > 0 => n,
                    _ => return Err(XnuAdrenoError::EmptySubmission),
                };
                let placed_start = placed_ib2_all.len();
                let patch_start = patch_entries_all.len();
                let mut total_bytes = ib1_byte_len;
                if !seg.ib2_patches.is_empty() {
                    let mut cursor = ib1_byte_len;
                    used_spans.clear();
                    ib2_place_map.clear();
                    patch_entries_all.reserve(seg.ib2_patches.len());
                    let mut max_pkt_end: usize = 0;
                    let mut last_parent_idx: usize = 0;
                    for p in seg.ib2_patches {
                        let in_ib2 = (p.ib1_word_offset & IB2_PATCH_IN_IB2_FLAG) != 0;
                        let ib2_off = p.ib2_word_offset as usize;
                        let ib2_cnt = p.ib2_word_count as usize;
                        if p.ib2_word_count == 0
                            || p.ib2_word_count > IB2_MAX_DWORDS
                            || ib2_off.checked_add(ib2_cnt).is_none_or(|e| e > seg.ib2_words.len())
                        {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "malformed or out-of-bounds IB2 patch",
                            ));
                        }
                        let mut in_ib2_needs_align64 = false;
                        let dst_bo_off = if in_ib2 {
                            let dst_w = (p.ib1_word_offset & !IB2_PATCH_IN_IB2_FLAG) as usize;
                            if dst_w < 2
                                || dst_w.checked_add(2).is_none_or(|e| e > seg.ib2_words.len())
                            {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2-in-IB2 SDS patch",
                                ));
                            }
                            let valid_sds =
                                is_valid_ib2_sds_patch(seg.ib2_words, dst_w, p.ib2_word_count);
                            let valid_fs_tex =
                                seg.ib2_words[dst_w - 2] == CP_LOAD_STATE6_FRAG_PKT7_HDR_3
                                    && (seg.ib2_words[dst_w - 1] & CP_LOAD_STATE6_FS_TEX_INDIRECT_MASK)
                                        == CP_LOAD_STATE6_FS_TEX_INDIRECT_VAL
                                    && ((seg.ib2_words[dst_w - 1] >> 22) * 16) == p.ib2_word_count;
                            let valid_fs_tex_base =
                                seg.ib2_words[dst_w - 1] == SP_PS_TEXMEMOBJ_BASE_PKT4_HDR_2
                                    && (p.ib2_word_count % 16) == 0
                                    && p.ib2_word_count <= 128;
                            if !valid_sds && !valid_fs_tex && !valid_fs_tex_base {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2-in-IB2 SDS patch",
                                ));
                            }
                            in_ib2_needs_align64 = valid_fs_tex || valid_fs_tex_base;
                            let seg_placed = &placed_ib2_all[placed_start..];
                            let mut found_bo: Option<usize> = None;
                            if let Some(&(b_off, b_cnt, b_bo)) = seg_placed.get(last_parent_idx) {
                                let bo_s = b_off as usize;
                                let bo_e = bo_s + (b_cnt as usize);
                                if dst_w >= bo_s && dst_w + 2 <= bo_e {
                                    found_bo = Some(b_bo + (dst_w - bo_s) * 4);
                                }
                            }
                            if found_bo.is_none() {
                                for (pi, &(b_off, b_cnt, b_bo)) in seg_placed.iter().enumerate() {
                                    let bo_s = b_off as usize;
                                    let bo_e = bo_s + (b_cnt as usize);
                                    if dst_w >= bo_s && dst_w + 2 <= bo_e {
                                        last_parent_idx = pi;
                                        found_bo = Some(b_bo + (dst_w - bo_s) * 4);
                                        break;
                                    }
                                }
                            }
                            let Some(dbo) = found_bo else {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "IB2-in-IB2 SDS patch destination not in placed IB2",
                                ));
                            };
                            dbo
                        } else {
                            let ib1_off = p.ib1_word_offset as usize;
                            if ib1_off == 0
                                || ib1_off.checked_add(2).is_none_or(|e| e > ib1_words.len())
                            {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2 patch",
                                ));
                            }
                            let pkt_span = if ib1_off.checked_add(3).is_some_and(|e| e <= ib1_words.len())
                                && ib1_words[ib1_off - 1] == CP_INDIRECT_BUFFER_PKT7_HDR_3
                                && ib1_words[ib1_off + 2] == p.ib2_word_count
                            {
                                Some((ib1_off - 1, ib1_off + 3))
                            } else if ib1_off >= 2
                                && ib1_words[ib1_off - 2] == CP_LOAD_STATE6_FRAG_PKT7_HDR_3
                                && (ib1_words[ib1_off - 1] & CP_LOAD_STATE6_FS_TEX_INDIRECT_MASK)
                                    == CP_LOAD_STATE6_FS_TEX_INDIRECT_VAL
                                && ((ib1_words[ib1_off - 1] >> 22) * 16) == p.ib2_word_count
                            {
                                Some((ib1_off - 2, ib1_off + 2))
                            } else if ib1_words[ib1_off - 1] == SP_PS_TEXMEMOBJ_BASE_PKT4_HDR_2
                                && (p.ib2_word_count % 16) == 0
                                && p.ib2_word_count <= 128
                            {
                                Some((ib1_off - 1, ib1_off + 2))
                            } else {
                                None
                            };
                            let Some((pkt_start, pkt_end)) = pkt_span else {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "malformed or out-of-bounds IB2 patch",
                                ));
                            };
                            if pkt_start >= max_pkt_end {
                                max_pkt_end = pkt_end;
                            } else {
                                if used_spans
                                    .iter()
                                    .any(|&(s, e)| pkt_start < e && s < pkt_end)
                                {
                                    return Err(XnuAdrenoError::InvalidArgument(
                                        "duplicate or overlapping IB1 patch destination",
                                    ));
                                }
                                if pkt_end > max_pkt_end {
                                    max_pkt_end = pkt_end;
                                }
                            }
                            used_spans.push((pkt_start, pkt_end));
                            ib1_off * 4
                        };
                        let key = (p.ib2_word_offset, p.ib2_word_count);
                        let bo_off = if let Some(&existing_off) = ib2_place_map.get(&key) {
                            existing_off
                        } else if in_ib2 && !in_ib2_needs_align64 {
                            let ib2_bytes = ib2_cnt
                                .checked_mul(4)
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 byte overflow"))?;
                            let seg_last = if placed_ib2_all.len() > placed_start {
                                placed_ib2_all.last_mut()
                            } else {
                                None
                            };
                            if let Some(last) = seg_last {
                                if last.0.checked_add(last.1) == Some(p.ib2_word_offset)
                                    && last.2 + (last.1 as usize) * 4 == cursor
                                {
                                    let off_here = cursor;
                                    last.1 = last.1.checked_add(p.ib2_word_count)
                                        .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                    cursor = cursor.checked_add(ib2_bytes)
                                        .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                    ib2_place_map.insert(key, off_here);
                                    off_here
                                } else {
                                    let next_cur = cursor.checked_add(ib2_bytes)
                                        .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                    placed_ib2_all.push((p.ib2_word_offset, p.ib2_word_count, cursor));
                                    ib2_place_map.insert(key, cursor);
                                    let off_here = cursor;
                                    cursor = next_cur;
                                    off_here
                                }
                            } else {
                                let next_cur = cursor.checked_add(ib2_bytes)
                                    .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                                placed_ib2_all.push((p.ib2_word_offset, p.ib2_word_count, cursor));
                                ib2_place_map.insert(key, cursor);
                                let off_here = cursor;
                                cursor = next_cur;
                                off_here
                            }
                        } else {
                            let aligned_cur = cursor
                                .checked_add(IB2_BLOCK_ALIGN_BYTES - 1)
                                .map(|v| v & !(IB2_BLOCK_ALIGN_BYTES - 1))
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                            let ib2_bytes = ib2_cnt
                                .checked_mul(4)
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 byte overflow"))?;
                            let next_cur = aligned_cur
                                .checked_add(ib2_bytes)
                                .ok_or(XnuAdrenoError::InvalidArgument("IB2 layout overflow"))?;
                            placed_ib2_all.push((p.ib2_word_offset, p.ib2_word_count, aligned_cur));
                            ib2_place_map.insert(key, aligned_cur);
                            cursor = next_cur;
                            aligned_cur
                        };
                        patch_entries_all.push((dst_bo_off, bo_off));
                    }
                    total_bytes = cursor;
                }
                let aligned_64 = total_bytes
                    .checked_add(IB2_BLOCK_ALIGN_BYTES - 1)
                    .map(|v| v & !(IB2_BLOCK_ALIGN_BYTES - 1))
                    .ok_or(XnuAdrenoError::InvalidArgument("IB size overflow"))?;
                total_ring_bytes = total_ring_bytes
                    .checked_add(aligned_64)
                    .ok_or(XnuAdrenoError::InvalidArgument("IB total size overflow"))?;
                prepared_segs.push(PreparedSegRange {
                    ib1_byte_len,
                    total_bytes,
                    aligned_64,
                    placed_start,
                    placed_end: placed_ib2_all.len(),
                    patch_start,
                    patch_end: patch_entries_all.len(),
                });
            }
            Ok(())
        })();
        used_spans.clear();
        if used_spans.capacity() <= 4096 {
            self.submit_used_spans = used_spans;
        }
        ib2_place_map.clear();
        if ib2_place_map.capacity() <= 4096 {
            self.submit_ib2_place_map = ib2_place_map;
        }
        if let Err(e) = prep_res {
            placed_ib2_all.clear();
            if placed_ib2_all.capacity() <= 4096 {
                self.submit_placed_ib2 = placed_ib2_all;
            }
            patch_entries_all.clear();
            if patch_entries_all.capacity() <= 4096 {
                self.submit_patch_entries = patch_entries_all;
            }
            prepared_segs.clear();
            if prepared_segs.capacity() <= 256 {
                self.submit_prepared_segs = prepared_segs;
            }
            resolved_imports.clear();
            if resolved_imports.capacity() <= 256 {
                self.submit_resolved_imports = resolved_imports;
            }
            return Err(e);
        }

        let mut ring_commit: Option<(usize, usize, usize)> = None;
        if total_ring_bytes <= PM4_RING_MAX_SUBMIT_BYTES
            && self.ensure_pm4_ring_for_bytes(total_ring_bytes)
        {
            if let Some((slice_start, new_tail)) = self.reserve_pm4_ring_slice(total_ring_bytes) {
                let (ring_handle, ring_iova, ring_ptr) = {
                    let r = self.pm4_ring.as_ref().unwrap();
                    (r.handle, r.iova, r.cpu_ptr)
                };
                let mut cur_off = slice_start;
                for (idx, (seg, prep)) in segments.iter().zip(prepared_segs.iter()).enumerate() {
                    let seg_ptr = unsafe { ring_ptr.add(cur_off) };
                    let seg_iova = ring_iova.wrapping_add(cur_off as u64);
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            seg.ib1_words.as_ptr().cast::<u8>(),
                            seg_ptr,
                            prep.ib1_byte_len,
                        );
                        for &(src_off, word_cnt, bo_off) in &placed_ib2_all[prep.placed_start..prep.placed_end] {
                            let src_ptr = seg.ib2_words.as_ptr().add(src_off as usize).cast::<u8>();
                            core::ptr::copy_nonoverlapping(
                                src_ptr,
                                seg_ptr.add(bo_off),
                                (word_cnt as usize) * 4,
                            );
                        }
                        for &(dst_bo_off, target_bo_off) in &patch_entries_all[prep.patch_start..prep.patch_end] {
                            let target_iova = seg_iova.wrapping_add(target_bo_off as u64);
                            let lo = (target_iova as u32).to_le_bytes();
                            let hi = ((target_iova >> 32) as u32).to_le_bytes();
                            let dst = seg_ptr.add(dst_bo_off);
                            core::ptr::copy_nonoverlapping(lo.as_ptr(), dst, 4);
                            core::ptr::copy_nonoverlapping(hi.as_ptr(), dst.add(4), 4);
                        }
                    }
                    sub.buffers[idx] = NativeAdrenoAbiSubmitBuffer {
                        handle: ring_handle,
                        iova: seg_iova,
                        bytes: prep.ib1_byte_len as u64,
                    };
                    cur_off += prep.aligned_64;
                }
                if coherent {
                    arm64_release_store_barrier();
                } else {
                    arm64_clean_dcache_range(unsafe { ring_ptr.add(slice_start) }, total_ring_bytes);
                    self.cpu_clean_count += 1;
                }
                ring_commit = Some((slice_start, total_ring_bytes, new_tail));
                self.pm4_ring_submit_pinned = true;
            } else {
                if let Some(ref mut r) = self.pm4_ring {
                    if r.size_bytes < PM4_RING_BYTES {
                        self.pm4_ring_promoted = true;
                        r.pending_purge = true;
                    }
                }
                self.pm4_ring_fallbacks += 1;
            }
        } else if self.pm4_ring_enabled && self.pm4_ring.is_some() {
            self.pm4_ring_fallbacks += 1;
        }

        if ring_commit.is_none() {
            uploaded.reserve(segments.len());
            for (idx, (seg, prep)) in segments.iter().zip(prepared_segs.iter()).enumerate() {
                let ib1_words = seg.ib1_words;
                let ib1_byte_len = prep.ib1_byte_len;
                let placed_ib2 = &placed_ib2_all[prep.placed_start..prep.placed_end];
                let patch_entries = &patch_entries_all[prep.patch_start..prep.patch_end];
                let total_bytes = prep.total_bytes;
                let page_sz = u64::from(ADRENO740_PAGE_BYTES);
                let aligned_sz = match (total_bytes as u64).checked_add(page_sz - 1) {
                    Some(v) => (v / page_sz) * page_sz,
                    None => {
                        for (h, tok, ptr, va, sz) in uploaded {
                            self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                        }
                        return Err(XnuAdrenoError::InvalidArgument("IB size overflow"));
                    }
                };
                let (handle, cpu_token, ptr, iova, bo_sz) =
                    if let Some(pooled) = self.pop_pooled_ib_bo(aligned_sz) {
                        self.ib_pool_hits += 1;
                        (
                            pooled.handle,
                            pooled.cpu_token,
                            pooled.cpu_ptr,
                            pooled.iova,
                            pooled.size_bytes,
                        )
                    } else {
                        self.ib_pool_misses += 1;
                        let alloc_sz = ib_pool_bucket_size(aligned_sz);
                        let alloc_req = NativeAdrenoAbiBoAlloc {
                            bytes: alloc_sz,
                            align_log2: 12,
                            contiguous: 0,
                        };
                        let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
                        let alloc_res = self.transport.call_tunnel(
                            method::BO_ALLOC,
                            as_bytes(&alloc_req),
                            as_bytes_mut(&mut alloc_rep),
                        );
                        let alloc_res = if alloc_res.is_err()
                            && (!self.retired_ib_bos.is_empty() || !self.quarantined_ibs.is_empty())
                        {
                            self.purge_ib_pool();
                            self.transport.call_tunnel(
                                method::BO_ALLOC,
                                as_bytes(&alloc_req),
                                as_bytes_mut(&mut alloc_rep),
                            )
                        } else {
                            alloc_res
                        };
                        if let Err(e) = alloc_res {
                            for (h, tok, ptr, va, sz) in uploaded {
                                self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                            }
                            return Err(e);
                        }
                        let handle = alloc_rep.handle;
                        let iova = match self.alloc_iova(alloc_sz, page_sz) {
                            Ok(va) => va,
                            Err(e) => {
                                self.release_or_quarantine_ib(handle, None, None, 0, 0, rollback_gen);
                                for (h, tok, ptr, va, sz) in uploaded {
                                    self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                                }
                                return Err(e);
                            }
                        };
                        let map_req = NativeAdrenoAbiBoMap {
                            handle,
                            iova,
                            permissions: map_perm::READ,
                            writeback: u32::from(coherent),
                            shareability: if coherent {
                                map_perm::SHARE_INNER
                            } else {
                                map_perm::SHARE_OUTER
                            },
                            reserved: 0,
                        };
                        let mut map_rep = NativeAdrenoAbiBoMapReply::default();
                        if let Err(e) = self.transport.call_tunnel(
                            method::BO_MAP,
                            as_bytes(&map_req),
                            as_bytes_mut(&mut map_rep),
                        ) {
                            self.release_or_quarantine_ib(handle, None, None, iova, alloc_sz, rollback_gen);
                            for (h, tok, ptr, va, sz) in uploaded {
                                self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                            }
                            return Err(e);
                        }
                        let cmap_req = NativeAdrenoAbiBoCpuMap { handle };
                        let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
                        if let Err(e) = self.transport.call_tunnel(
                            method::BO_CPU_MAP,
                            as_bytes(&cmap_req),
                            as_bytes_mut(&mut cmap_rep),
                        ) {
                            self.release_or_quarantine_ib(handle, None, None, iova, alloc_sz, rollback_gen);
                            for (h, tok, ptr, va, sz) in uploaded {
                                self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                            }
                            return Err(e);
                        }
                        let (ptr, mapped_len) = match self.transport.map_cpu_view(cmap_rep.token) {
                            Ok(v) => v,
                            Err(e) => {
                                self.release_or_quarantine_ib(
                                    handle,
                                    Some(cmap_rep.token),
                                    None,
                                    iova,
                                    alloc_sz,
                                    rollback_gen,
                                );
                                for (h, tok, ptr, va, sz) in uploaded {
                                    self.release_or_quarantine_ib(h, tok, ptr, va, sz, rollback_gen);
                                }
                                return Err(e);
                            }
                        };
                        if ptr.is_null() || (mapped_len as u64) < alloc_sz {
                            self.release_or_quarantine_ib(
                                handle,
                                Some(cmap_rep.token),
                                if ptr.is_null() { None } else { Some(ptr) },
                                iova,
                                alloc_sz,
                                rollback_gen,
                            );
                            for (h, tok, p, va, sz) in uploaded {
                                self.release_or_quarantine_ib(h, tok, p, va, sz, rollback_gen);
                            }
                            return Err(XnuAdrenoError::InvalidArgument(
                                "map_cpu_view returned mapping smaller than IB alloc_sz",
                            ));
                        }
                        (handle, cmap_rep.token, ptr, map_rep.iova, alloc_sz)
                    };
                if (total_bytes as u64) > bo_sz {
                    self.release_or_quarantine_ib(handle, Some(cpu_token), Some(ptr), iova, bo_sz, rollback_gen);
                    for (h, tok, p, va, sz) in uploaded {
                        self.release_or_quarantine_ib(h, tok, p, va, sz, rollback_gen);
                    }
                    return Err(XnuAdrenoError::InvalidArgument("IB1+IB2 exceeds BO size"));
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(ib1_words.as_ptr().cast::<u8>(), ptr, ib1_byte_len);
                    for &(src_off, word_cnt, bo_off) in placed_ib2 {
                        let src_ptr = seg.ib2_words.as_ptr().add(src_off as usize).cast::<u8>();
                        core::ptr::copy_nonoverlapping(src_ptr, ptr.add(bo_off), (word_cnt as usize) * 4);
                    }
                    for &(dst_bo_off, target_bo_off) in patch_entries {
                        let target_iova = iova.wrapping_add(target_bo_off as u64);
                        let lo = (target_iova as u32).to_le_bytes();
                        let hi = ((target_iova >> 32) as u32).to_le_bytes();
                        let dst = ptr.add(dst_bo_off);
                        core::ptr::copy_nonoverlapping(lo.as_ptr(), dst, 4);
                        core::ptr::copy_nonoverlapping(hi.as_ptr(), dst.add(4), 4);
                    }
                }
                if !coherent {
                    arm64_clean_dcache_range(ptr, total_bytes);
                    self.cpu_clean_count += 1;
                }
                sub.buffers[idx] = NativeAdrenoAbiSubmitBuffer {
                    handle,
                    iova,
                    bytes: ib1_byte_len as u64,
                };
                uploaded.push((handle, Some(cpu_token), Some(ptr), iova, bo_sz));
            }
        }

        placed_ib2_all.clear();
        if placed_ib2_all.capacity() <= 4096 {
            self.submit_placed_ib2 = placed_ib2_all;
        }
        patch_entries_all.clear();
        if patch_entries_all.capacity() <= 4096 {
            self.submit_patch_entries = patch_entries_all;
        }
        prepared_segs.clear();
        if prepared_segs.capacity() <= 256 {
            self.submit_prepared_segs = prepared_segs;
        }

        let manifest_seq = if use_manifest {
            self.manifest_seq = self.manifest_seq.wrapping_add(1);
            self.manifest_seq
        } else {
            0
        };
        Ok(PreparedKernelSubmit {
            owner: Arc::clone(&self.owner),
            sub,
            resolved_imports,
            imports_all_valid,
            use_manifest,
            manifest_flex_active,
            kernel_has_seed,
            manifest_seq,
            scoped_entries,
            ring_commit,
            uploaded,
        })
    }

    /// Step 3 of unlocked kernel submit: unpin `pm4_ring`, record fallback/telemetry flags, and
    /// commit the retired fence span (or release uploaded IBs on error).
    pub fn finish_prepared_submit(
        &mut self,
        mut prep: PreparedKernelSubmit,
        outcome: RawSubmitOutcome,
    ) -> Result<NmFenceToken, XnuAdrenoError> {
        self.check_owner(&prep.owner)?;
        self.pm4_ring_submit_pinned = false;
        prep.resolved_imports.clear();
        if prep.resolved_imports.capacity() <= 256 {
            self.submit_resolved_imports = prep.resolved_imports;
        }
        if outcome.disable_manifest_flex {
            self.manifest_flex_supported = false;
        }
        if outcome.disable_manifest {
            self.manifest_submit_supported = false;
        }
        if outcome.disable_scoped {
            self.scoped_submit_supported = false;
        }
        if outcome.manifest_flex_used {
            self.manifest_flex_submit_count += 1;
        }
        if outcome.manifest_used {
            self.manifest_submit_count += 1;
        }
        let rep = match outcome.res {
            Ok(r) => r,
            Err(e) => {
                let g = self.address_space_generation;
                for (h, tok, ptr, va, sz) in prep.uploaded {
                    self.release_or_quarantine_ib(h, tok, ptr, va, sz, g);
                }
                return Err(e);
            }
        };
        let fence = NmFenceToken::new(
            BackendKind::XnuAdreno as u32,
            self.queue_id as u32,
            self.address_space_generation,
            rep.fence,
        );
        if let Some((slice_start, len, new_tail)) = prep.ring_commit {
            self.pm4_ring_hits += 1;
            if let Some(ref mut ring) = self.pm4_ring {
                ring.tail = new_tail;
                ring.last_used = Instant::now();
                ring.in_flight.push_back(Pm4RingSpan {
                    fence,
                    start: slice_start,
                    _len: len,
                });
            }
        }
        let as_gen = self.address_space_generation;
        for (handle, cpu_token, cpu_ptr, iova, size_bytes) in prep.uploaded {
            self.pending_ibs.push_back(PendingIbBo {
                fence,
                handle,
                iova,
                size_bytes,
                as_generation: as_gen,
                cpu_token,
                cpu_ptr,
            });
        }
        Ok(fence)
    }
}

/// Prepared owned-BO allocation payload handed across the unlocked kernel alloc/map window.
pub struct PreparedOwnedBoAlloc {
    owner: Arc<BackendOwner>,
    req: ResourceAllocRequest,
    iova: u64,
    aligned_sz: u64,
    align: u64,
    as_generation: u64,
    owned_is_coherent: bool,
    is_ubwc: bool,
    no_cpu_map: bool,
    ubwc_flag_bytes: usize,
}

unsafe impl Send for PreparedOwnedBoAlloc {}

/// Mapped kernel BO handles returned on success by `execute_prepared_owned_alloc_tunnel_raw`.
pub struct PreparedOwnedBoAllocMapped {
    handle: u64,
    cpu_ptr: *mut u8,
    cpu_token: u32,
    mapped_iova: u64,
}

unsafe impl Send for PreparedOwnedBoAllocMapped {}

/// Result of Step 2 (`execute_prepared_owned_alloc_tunnel_raw`) returned to `finish_prepared_owned_alloc`.
pub struct PreparedOwnedBoAllocOutcome {
    result: Result<PreparedOwnedBoAllocMapped, XnuAdrenoError>,
    failed_cleanup: Option<(u64, u32, *mut u8)>,
}

impl PreparedOwnedBoAllocOutcome {
    pub fn mapped_cpu_ptr(&self) -> Option<*mut u8> {
        self.result.as_ref().ok().map(|m| m.cpu_ptr).filter(|p| !p.is_null())
    }
}

unsafe impl Send for PreparedOwnedBoAllocOutcome {}

/// Step 2 of unlocked owned-BO allocation (macOS Tunnel mode): executes `BO_ALLOC`, `BO_CPU_MAP`,
/// `IOConnectMapMemory64`, UBWC 4.0 flag-plane init (0xFF), and `BO_MAP` directly on `(connect, selector)`
/// WITHOUT holding `DeviceInner`, preventing 1-14 ms streaming-thread lock stalls on GPU submit threads.
///
/// # Safety
/// Use the originating backend's live tunnel exactly once and return the result
/// with this same preparation. Exclude close and conflicting mapping changes
/// until the backend has consumed the result.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub unsafe fn execute_prepared_owned_alloc_tunnel_raw(
    connect: u32,
    selector: u32,
    prep: &PreparedOwnedBoAlloc,
) -> PreparedOwnedBoAllocOutcome {
    let cleanup_raw = |handle: u64, cpu_token: u32, cpu_ptr: *mut u8| -> Option<(u64, u32, *mut u8)> {
        let mut rem_tok = cpu_token;
        let mut rem_ptr = cpu_ptr;
        if rem_tok != 0 {
            if !rem_ptr.is_null() {
                // SAFETY: this allocation has not yet published its new CPU view.
                if unsafe { crate::transport::iokit::unmap_cpu_view_raw(connect, rem_tok, rem_ptr) }.is_err() {
                    return Some((handle, rem_tok, rem_ptr));
                }
                rem_ptr = core::ptr::null_mut();
            }
            let unmap_req = NativeAdrenoAbiBoCpuUnmap {
                handle,
                token: rem_tok,
                reserved: 0,
            };
            if crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_CPU_UNMAP,
                as_bytes(&unmap_req),
                &mut [],
            )
            .is_err()
            {
                return Some((handle, rem_tok, core::ptr::null_mut()));
            }
            rem_tok = 0;
        }
        let free_req = NativeAdrenoAbiBoFree { handle };
        if crate::transport::iokit::call_tunnel_raw(
            connect,
            selector,
            method::BO_FREE,
            as_bytes(&free_req),
            &mut [],
        )
        .is_err()
        {
            return Some((handle, rem_tok, rem_ptr));
        }
        None
    };

    let align_log2 = prep.align.trailing_zeros().clamp(12, 24);
    let alloc_req = NativeAdrenoAbiBoAlloc {
        bytes: prep.aligned_sz,
        align_log2,
        contiguous: 0,
    };
    let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
    if let Err(e) = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_ALLOC,
        as_bytes(&alloc_req),
        as_bytes_mut(&mut alloc_rep),
    ) {
        return PreparedOwnedBoAllocOutcome {
            result: Err(e),
            failed_cleanup: None,
        };
    }
    let handle = alloc_rep.handle;

    let (cpu_token, cpu_ptr) = if prep.no_cpu_map {
        (0u32, core::ptr::null_mut())
    } else {
        let cmap_req = NativeAdrenoAbiBoCpuMap { handle };
        let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
        if let Err(e) = crate::transport::iokit::call_tunnel_raw(
            connect,
            selector,
            method::BO_CPU_MAP,
            as_bytes(&cmap_req),
            as_bytes_mut(&mut cmap_rep),
        ) {
            let failed_cleanup = cleanup_raw(handle, 0, core::ptr::null_mut());
            return PreparedOwnedBoAllocOutcome {
                result: Err(e),
                failed_cleanup,
            };
        }
        let cpu_token = cmap_rep.token;

        let (cpu_ptr, mapped_len) =
            match crate::transport::iokit::map_cpu_view_raw(connect, cpu_token) {
                Ok(v) => v,
                Err(e) => {
                    let failed_cleanup = cleanup_raw(handle, cpu_token, core::ptr::null_mut());
                    return PreparedOwnedBoAllocOutcome {
                        result: Err(e),
                        failed_cleanup,
                    };
                }
            };
        if cpu_ptr.is_null() || (mapped_len as u64) < prep.aligned_sz {
            let failed_cleanup = cleanup_raw(handle, cpu_token, cpu_ptr);
            return PreparedOwnedBoAllocOutcome {
                result: Err(XnuAdrenoError::InvalidArgument(
                    "map_cpu_view returned mapping smaller than BO size",
                )),
                failed_cleanup,
            };
        }

        if prep.ubwc_flag_bytes > 0 {
            unsafe {
                core::ptr::write_bytes(
                    cpu_ptr,
                    metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE,
                    prep.ubwc_flag_bytes,
                );
            }
        }
        (cpu_token, cpu_ptr)
    };

    let writeback = u32::from(prep.owned_is_coherent);
    let shareability = if writeback != 0 {
        map_perm::SHARE_INNER
    } else {
        map_perm::SHARE_OUTER
    };
    let map_req = NativeAdrenoAbiBoMap {
        handle,
        iova: prep.iova,
        permissions: map_perm::READ | map_perm::WRITE,
        writeback,
        shareability,
        reserved: 0,
    };
    let mut map_rep = NativeAdrenoAbiBoMapReply::default();
    if let Err(e) = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_MAP,
        as_bytes(&map_req),
        as_bytes_mut(&mut map_rep),
    ) {
        let failed_cleanup = cleanup_raw(handle, cpu_token, cpu_ptr);
        return PreparedOwnedBoAllocOutcome {
            result: Err(e),
            failed_cleanup,
        };
    }

    PreparedOwnedBoAllocOutcome {
        result: Ok(PreparedOwnedBoAllocMapped {
            handle,
            cpu_ptr,
            cpu_token,
            mapped_iova: map_rep.iova,
        }),
        failed_cleanup: None,
    }
}

/// Prepared state for Step 2 of unlocked host/IOSurface import (`BO_IMPORT` + `BO_MAP` outside `DeviceInner`).
pub struct PreparedHostImport {
    owner: Arc<BackendOwner>,
    req: ResourceAllocRequest,
    host_addr: u64,
    iova: u64,
    aligned_sz: u64,
    align: u64,
    as_generation: u64,
    want_gpu_ro: bool,
    want_rw_coherent_import: bool,
    import_uncached_probe: bool,
    import_prefer_uncached: bool,
    base_vis_flags: u32,
    import_ubwc_layout: Option<metal_plan::Ubwc4Layout>,
}

unsafe impl Send for PreparedHostImport {}

pub struct PreparedHostImportMapped {
    handle: u64,
    mapped_iova: u64,
    mapped_permissions: u32,
    effective_rw_coherent_import: bool,
    effective_uncached_import: bool,
}

unsafe impl Send for PreparedHostImportMapped {}

pub struct PreparedHostImportOutcome {
    result: Result<PreparedHostImportMapped, XnuAdrenoError>,
    failed_cleanup_handle: Option<u64>,
}

unsafe impl Send for PreparedHostImportOutcome {}

/// Unlocked Phase 2 Video UBWC (`"VIDQ"`, 64 B) query directly on `(connect, selector)` WITHOUT
/// holding `DeviceInner`, preventing WindowServer's per-frame live-video checks from contending
/// with `rt-submit` on `d.inner.lock()`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn query_video_ubwc_tunnel_raw(
    connect: u32,
    selector: u32,
    anchor_handle: u64,
) -> Result<XnuVideoUbwcInfo, XnuAdrenoError> {
    let mut req = NativeAdrenoAbiMetadata {
        handle: anchor_handle,
        bytes: 64,
        reserved: 0,
        text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
    };
    req.text[0..4].copy_from_slice(b"VIDQ");
    let mut reply = NativeAdrenoAbiMetadata {
        handle: 0,
        bytes: 0,
        reserved: 0,
        text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
    };
    crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::GET_METADATA,
        as_bytes(&req),
        as_bytes_mut(&mut reply),
    )?;
    parse_video_ubwc_reply(&reply, b"VIDQ")
        .map(|(info, _)| info)
        .ok_or(XnuAdrenoError::InvalidArgument("malformed VIDQ reply"))
}

/// Unlocked `"ISID"` (8 B) `SET_METADATA` call directly on `(connect, selector)` WITHOUT holding
/// `DeviceInner`, preventing WindowServer IOSurface tagging from blocking `rt-submit` Phase 1a.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn set_iosurface_id_tunnel_raw(
    connect: u32,
    selector: u32,
    ios_handle: u64,
    iosurface_id: u32,
) -> Result<(), XnuAdrenoError> {
    let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
    text[..4].copy_from_slice(b"ISID");
    text[4..8].copy_from_slice(&iosurface_id.to_le_bytes());
    let meta_req = NativeAdrenoAbiMetadata {
        handle: ios_handle,
        bytes: 8,
        reserved: 0,
        text,
    };
    crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::SET_METADATA,
        as_bytes(&meta_req),
        &mut [],
    )
    .map(|_| ())
}

/// Unlocked `"DPUQ"` (4 B) `SET_METADATA` probe directly on `(connect, selector)` WITHOUT holding
/// `DeviceInner`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn is_dpu_scanout_surface_tunnel_raw(
    connect: u32,
    selector: u32,
    ios_handle: u64,
) -> Result<(), XnuAdrenoError> {
    let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
    text[..4].copy_from_slice(b"DPUQ");
    let meta_req = NativeAdrenoAbiMetadata {
        handle: ios_handle,
        bytes: 4,
        reserved: 0,
        text,
    };
    crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::SET_METADATA,
        as_bytes(&meta_req),
        &mut [],
    )
    .map(|_| ())
}

/// Unlocked 1-page `BO_IMPORT` -> `SET_METADATA("UBWQ")` -> `BO_FREE` directly on `(connect, selector)`
/// WITHOUT holding `DeviceInner`. Returns `(result, failed_cleanup_handle)`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn query_ubwc_companion_address_tunnel_raw(
    connect: u32,
    selector: u32,
    address: u64,
    comp_handle: u64,
    layout: [u32; 4],
) -> (Result<(), XnuAdrenoError>, Option<u64>) {
    let bytes = u64::from(ADRENO740_PAGE_BYTES);
    if address == 0 || address % bytes != 0 || address.checked_add(bytes).is_none() {
        return (Err(XnuAdrenoError::InvalidArgument("scanout anchor")), None);
    }
    let mut reply = NativeAdrenoAbiBoAllocReply::default();
    if let Err(e) = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_IMPORT,
        as_bytes(&NativeAdrenoAbiBoImport { address, bytes }),
        as_bytes_mut(&mut reply),
    ) {
        return (Err(e), None);
    }
    let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
    text[..4].copy_from_slice(b"UBWQ");
    text[4..12].copy_from_slice(&comp_handle.to_le_bytes());
    for (word, value) in text[12..28].chunks_exact_mut(4).zip(layout) {
        word.copy_from_slice(&value.to_le_bytes());
    }
    let meta_req = NativeAdrenoAbiMetadata {
        handle: reply.handle,
        bytes: 28,
        reserved: 0,
        text,
    };
    let result = match crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::SET_METADATA,
        as_bytes(&meta_req),
        &mut [],
    ) {
        Ok(_) => Ok(()),
        Err(XnuAdrenoError::IoKitError {
            method: method::SET_METADATA,
            status,
        }) if status == (0xe000_02c7u32 as i32) => {
            Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA))
        }
        Err(e) => Err(e),
    };
    let free_req = NativeAdrenoAbiBoFree {
        handle: reply.handle,
    };
    let failed_cleanup = if crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_FREE,
        as_bytes(&free_req),
        &mut [],
    )
    .is_err()
    {
        Some(reply.handle)
    } else {
        None
    };
    (result, failed_cleanup)
}

/// Unlocked 1-page `BO_IMPORT` -> `SET_METADATA("DPUQ"/"UBWC")` -> `BO_FREE` directly on
/// `(connect, selector)` WITHOUT holding `DeviceInner`. Returns `(result, failed_cleanup_handle)`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn link_scanout_address_tunnel_raw(
    connect: u32,
    selector: u32,
    address: u64,
    comp_handle: Option<u64>,
    layout: [u32; 4],
) -> (Result<(), XnuAdrenoError>, Option<u64>) {
    let bytes = u64::from(ADRENO740_PAGE_BYTES);
    if address == 0 || address % bytes != 0 || address.checked_add(bytes).is_none() {
        return (Err(XnuAdrenoError::InvalidArgument("scanout anchor")), None);
    }
    let mut reply = NativeAdrenoAbiBoAllocReply::default();
    if let Err(e) = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_IMPORT,
        as_bytes(&NativeAdrenoAbiBoImport { address, bytes }),
        as_bytes_mut(&mut reply),
    ) {
        return (Err(e), None);
    }
    let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
    let meta_bytes = if let Some(ch) = comp_handle {
        text[..4].copy_from_slice(b"UBWC");
        text[4..12].copy_from_slice(&ch.to_le_bytes());
        for (word, value) in text[12..28].chunks_exact_mut(4).zip(layout) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        28u32
    } else {
        text[..4].copy_from_slice(b"DPUQ");
        4u32
    };
    let meta_req = NativeAdrenoAbiMetadata {
        handle: reply.handle,
        bytes: meta_bytes,
        reserved: 0,
        text,
    };
    let result = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::SET_METADATA,
        as_bytes(&meta_req),
        &mut [],
    )
    .map(|_| ());
    let free_req = NativeAdrenoAbiBoFree {
        handle: reply.handle,
    };
    let failed_cleanup = if crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_FREE,
        as_bytes(&free_req),
        &mut [],
    )
    .is_err()
    {
        Some(reply.handle)
    } else {
        None
    };
    (result, failed_cleanup)
}

/// Unlocked Step 1 of Video UBWC import: `GET_METADATA("VIDI")` outside `DeviceInner`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn vidi_fetch_tunnel_raw(
    connect: u32,
    selector: u32,
    anchor_handle: u64,
    expected_comp_id: u64,
) -> Result<(XnuVideoUbwcInfo, u64), XnuAdrenoError> {
    let mut req = NativeAdrenoAbiMetadata {
        handle: anchor_handle,
        bytes: 64,
        reserved: 0,
        text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
    };
    req.text[0..4].copy_from_slice(b"VIDI");
    req.text[8..16].copy_from_slice(&expected_comp_id.to_le_bytes());
    let mut reply = NativeAdrenoAbiMetadata {
        handle: 0,
        bytes: 0,
        reserved: 0,
        text: [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
    };
    crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::GET_METADATA,
        as_bytes(&req),
        as_bytes_mut(&mut reply),
    )?;
    let (info, bo_handle) = parse_video_ubwc_reply(&reply, b"VIDI")
        .ok_or(XnuAdrenoError::InvalidArgument("malformed VIDI reply"))?;
    if bo_handle == 0 {
        return Err(XnuAdrenoError::InvalidArgument("zero VIDI bo handle"));
    }
    Ok((info, bo_handle))
}

/// Unlocked Step 2 of Video UBWC import: `BO_MAP` outside `DeviceInner`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn vidi_map_tunnel_raw(
    connect: u32,
    selector: u32,
    bo_handle: u64,
    iova: u64,
) -> Result<u64, XnuAdrenoError> {
    let mut map_reply = NativeAdrenoAbiBoMapReply::default();
    let map_req = NativeAdrenoAbiBoMap {
        handle: bo_handle,
        iova,
        permissions: map_perm::READ,
        writeback: 0,
        shareability: map_perm::SHARE_OUTER,
        reserved: 0,
    };
    crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_MAP,
        as_bytes(&map_req),
        as_bytes_mut(&mut map_reply),
    )?;
    Ok(map_reply.iova & !0xfffu64)
}

/// Unlocked raw `BO_FREE` helper for error rollback outside `DeviceInner`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn bo_free_tunnel_raw(connect: u32, selector: u32, handle: u64) -> bool {
    let free_req = NativeAdrenoAbiBoFree { handle };
    crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_FREE,
        as_bytes(&free_req),
        &mut [],
    )
    .is_ok()
}

/// Step 2 of unlocked host/IOSurface import (macOS Tunnel mode): executes `BO_IMPORT`, `BO_MAP`
/// (with RO->RW and REQUIRE_UNCACHED fallbacks), and `SET_METADATA` (UBW4) directly on
/// `(connect, selector)` WITHOUT holding `DeviceInner`, preventing WindowServer IOSurface imports
/// from blocking `rt-submit` and `nm_v2_resource_alloc_in_heap` on `d.inner.lock()`.
///
/// # Safety
/// Use the originating backend's live tunnel exactly once and return the result
/// with this same preparation. Exclude close and conflicting mapping changes
/// until the backend has consumed the result.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub unsafe fn execute_prepared_host_import_tunnel_raw(
    connect: u32,
    selector: u32,
    prep: &PreparedHostImport,
) -> PreparedHostImportOutcome {
    let cleanup_raw = |handle: u64| -> Option<u64> {
        let free_req = NativeAdrenoAbiBoFree { handle };
        if crate::transport::iokit::call_tunnel_raw(
            connect,
            selector,
            method::BO_FREE,
            as_bytes(&free_req),
            &mut [],
        )
        .is_err()
        {
            return Some(handle);
        }
        None
    };

    let imp_req = NativeAdrenoAbiBoImport {
        address: prep.host_addr,
        bytes: prep.aligned_sz,
    };
    let mut imp_rep = NativeAdrenoAbiBoAllocReply::default();
    if let Err(e) = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_IMPORT,
        as_bytes(&imp_req),
        as_bytes_mut(&mut imp_rep),
    ) {
        return PreparedHostImportOutcome {
            result: Err(e),
            failed_cleanup_handle: None,
        };
    }
    let handle = imp_rep.handle;

    let writeback = u32::from(prep.want_rw_coherent_import);
    let shareability = if writeback != 0 {
        map_perm::SHARE_INNER
    } else {
        map_perm::SHARE_OUTER
    };
    let mut mapped_permissions = if prep.want_gpu_ro {
        map_perm::READ
    } else {
        map_perm::READ | map_perm::WRITE
    };
    let prefer_uncached_first =
        !prep.want_gpu_ro && !prep.want_rw_coherent_import && prep.import_prefer_uncached;
    let probe_uncached_first = !prefer_uncached_first
        && !prep.want_gpu_ro
        && !prep.want_rw_coherent_import
        && prep.import_uncached_probe;
    let mut map_req = NativeAdrenoAbiBoMap {
        handle,
        iova: prep.iova,
        permissions: mapped_permissions,
        writeback,
        shareability,
        reserved: if prefer_uncached_first {
            map_flag::PREFER_UNCACHED
        } else if probe_uncached_first {
            map_flag::REQUIRE_UNCACHED
        } else {
            0
        },
    };
    let mut map_rep = NativeAdrenoAbiBoMapReply::default();
    const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
    const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
    let mut map_res = crate::transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::BO_MAP,
        as_bytes(&map_req),
        as_bytes_mut(&mut map_rep),
    );
    let mut effective_rw_coherent_import = prep.want_rw_coherent_import && map_res.is_ok();
    let mut effective_uncached_import = if prefer_uncached_first {
        map_res.is_ok() && (map_rep.iova & 1) != 0
    } else {
        probe_uncached_first && map_res.is_ok()
    };
    if matches!(
        map_res,
        Err(XnuAdrenoError::IoKitError {
            method: method::BO_MAP,
            status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
        })
    ) && (prefer_uncached_first || probe_uncached_first)
    {
        effective_uncached_import = false;
        map_req.reserved = 0;
        map_res = crate::transport::iokit::call_tunnel_raw(
            connect,
            selector,
            method::BO_MAP,
            as_bytes(&map_req),
            as_bytes_mut(&mut map_rep),
        );
    } else if matches!(
        map_res,
        Err(XnuAdrenoError::IoKitError {
            method: method::BO_MAP,
            status: K_IORETURN_BAD_ARGUMENT,
        })
    ) && prep.want_rw_coherent_import
    {
        effective_rw_coherent_import = false;
        map_req.writeback = 0;
        map_req.shareability = map_perm::SHARE_OUTER;
        if prep.import_prefer_uncached {
            map_req.reserved = map_flag::PREFER_UNCACHED;
            map_res = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            );
            if map_res.is_ok() {
                effective_uncached_import = (map_rep.iova & 1) != 0;
            } else if matches!(
                map_res,
                Err(XnuAdrenoError::IoKitError {
                    method: method::BO_MAP,
                    status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
                })
            ) {
                map_req.reserved = 0;
                map_res = crate::transport::iokit::call_tunnel_raw(
                    connect,
                    selector,
                    method::BO_MAP,
                    as_bytes(&map_req),
                    as_bytes_mut(&mut map_rep),
                );
            }
        } else if prep.import_uncached_probe {
            map_req.reserved = map_flag::REQUIRE_UNCACHED;
            map_res = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            );
            if map_res.is_ok() {
                effective_uncached_import = true;
            } else if matches!(
                map_res,
                Err(XnuAdrenoError::IoKitError {
                    method: method::BO_MAP,
                    status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
                })
            ) {
                map_req.reserved = 0;
                map_res = crate::transport::iokit::call_tunnel_raw(
                    connect,
                    selector,
                    method::BO_MAP,
                    as_bytes(&map_req),
                    as_bytes_mut(&mut map_rep),
                );
            }
        } else {
            map_req.reserved = 0;
            map_res = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            );
        }
    } else if matches!(
        map_res,
        Err(XnuAdrenoError::IoKitError {
            method: method::BO_MAP,
            status: K_IORETURN_BAD_ARGUMENT,
        })
    ) && prep.want_gpu_ro
    {
        mapped_permissions = map_perm::READ | map_perm::WRITE;
        map_req.permissions = mapped_permissions;
        map_req.writeback = 0;
        map_req.shareability = map_perm::SHARE_OUTER;
        if prep.import_prefer_uncached {
            map_req.reserved = map_flag::PREFER_UNCACHED;
            map_res = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            );
            if map_res.is_ok() {
                effective_uncached_import = (map_rep.iova & 1) != 0;
            } else if matches!(
                map_res,
                Err(XnuAdrenoError::IoKitError {
                    method: method::BO_MAP,
                    status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
                })
            ) {
                map_req.reserved = 0;
                map_res = crate::transport::iokit::call_tunnel_raw(
                    connect,
                    selector,
                    method::BO_MAP,
                    as_bytes(&map_req),
                    as_bytes_mut(&mut map_rep),
                );
            }
        } else if prep.import_uncached_probe {
            map_req.reserved = map_flag::REQUIRE_UNCACHED;
            map_res = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            );
            if map_res.is_ok() {
                effective_uncached_import = true;
            } else if matches!(
                map_res,
                Err(XnuAdrenoError::IoKitError {
                    method: method::BO_MAP,
                    status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
                })
            ) {
                map_req.reserved = 0;
                map_res = crate::transport::iokit::call_tunnel_raw(
                    connect,
                    selector,
                    method::BO_MAP,
                    as_bytes(&map_req),
                    as_bytes_mut(&mut map_rep),
                );
            }
        } else {
            map_req.reserved = 0;
            map_res = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::BO_MAP,
                as_bytes(&map_req),
                as_bytes_mut(&mut map_rep),
            );
        }
    }

    if let Err(e) = map_res {
        let failed_cleanup_handle = cleanup_raw(handle);
        return PreparedHostImportOutcome {
            result: Err(e),
            failed_cleanup_handle,
        };
    }

    let effective_gpu_ro = (mapped_permissions & map_perm::WRITE) == 0;
    if let Some(u) = prep.import_ubwc_layout {
        if !effective_gpu_ro {
            let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
            text[0..4].copy_from_slice(b"UBW4");
            text[4..8].copy_from_slice(&(u.pixel_offset as u32).to_le_bytes());
            text[8..12].copy_from_slice(&u.pixel_pitch.to_le_bytes());
            text[12..16].copy_from_slice(&u.flag_pitch.to_le_bytes());
            text[16..20].copy_from_slice(&(u.total_bo_bytes as u32).to_le_bytes());
            let meta_req = NativeAdrenoAbiMetadata {
                handle,
                bytes: 20,
                reserved: 0,
                text,
            };
            if let Err(e) = crate::transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::SET_METADATA,
                as_bytes(&meta_req),
                &mut [],
            ) {
                let failed_cleanup_handle = cleanup_raw(handle);
                return PreparedHostImportOutcome {
                    result: Err(e),
                    failed_cleanup_handle,
                };
            }
        }
    }

    PreparedHostImportOutcome {
        result: Ok(PreparedHostImportMapped {
            handle,
            mapped_iova: map_rep.iova & !0xfffu64,
            mapped_permissions,
            effective_rw_coherent_import,
            effective_uncached_import,
        }),
        failed_cleanup_handle: None,
    }
}

/// Prepared kernel BO free payload handed across the unlocked `BO_CPU_UNMAP`/`BO_FREE` window.
pub struct PreparedBoFree {
    owner: Arc<BackendOwner>,
    token: NmResourceToken,
    handle: u64,
    cpu_token: Option<u32>,
    cpu_ptr: Option<*mut u8>,
    iova_range: Option<(u64, u64)>,
}

unsafe impl Send for PreparedBoFree {}

/// Result of Step 2 (`execute_prepared_free_bo_tunnel_raw`) returned to `finish_free_bo`.
pub struct PreparedBoFreeOutcome {
    prep: PreparedBoFree,
    result: Result<(), XnuAdrenoError>,
}

impl PreparedBoFreeOutcome {
    pub fn token(&self) -> NmResourceToken {
        self.prep.token
    }
}

/// Step 2 of unlocked kernel BO free (macOS Tunnel mode): executes `IOConnectUnmapMemory64`,
/// `BO_CPU_UNMAP`, and `BO_FREE` directly on `(connect, selector)` WITHOUT holding `DeviceInner`.
///
/// # Safety
/// The caller must keep the originating connection open until completion.
/// This operation must exclusively own the detached BO and mapping, with
/// all CPU readers and GPU uses retired.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub unsafe fn execute_prepared_free_bo_tunnel_raw(mut prep: PreparedBoFree) -> PreparedBoFreeOutcome {
    use crate::transport::iokit::{call_tunnel_raw, unmap_cpu_view_raw};

    let result = (|| {
        let (connect, selector) = prep.owner.tunnel.ok_or(XnuAdrenoError::ConnectionClosed)?;
        if let Some(token) = prep.cpu_token.filter(|&t| t != 0) {
            if let Some(ptr) = prep.cpu_ptr.filter(|p| !p.is_null()) {
                // SAFETY: preparation removed this mapping from the owning backend.
                unsafe { unmap_cpu_view_raw(connect, token, ptr)? };
                prep.cpu_ptr = None;
            }
            let req = NativeAdrenoAbiBoCpuUnmap { handle: prep.handle, token, reserved: 0 };
            call_tunnel_raw(connect, selector, method::BO_CPU_UNMAP, as_bytes(&req), &mut [])?;
            prep.cpu_token = None;
        }
        let req = NativeAdrenoAbiBoFree { handle: prep.handle };
        call_tunnel_raw(connect, selector, method::BO_FREE, as_bytes(&req), &mut []).map(|_| ())
    })();
    PreparedBoFreeOutcome { prep, result }
}

/// Prepared kernel submission payload handed across the unlocked `IOKit` submit ioctl window.
pub struct PreparedKernelSubmit {
    owner: Arc<BackendOwner>,
    sub: NativeAdrenoAbiSubmit,
    resolved_imports: Vec<(u64, u32, bool, u64)>,
    imports_all_valid: bool,
    use_manifest: bool,
    manifest_flex_active: bool,
    kernel_has_seed: bool,
    manifest_seq: u64,
    scoped_entries: Option<Vec<(u64, u64)>>,
    ring_commit: Option<(usize, usize, usize)>,
    uploaded: Vec<(u64, Option<u32>, Option<*mut u8>, u64, u64)>,
}

/// Result of Step 2 (`execute_prepared_submit_tunnel_raw`) returned to `finish_prepared_submit`.
pub struct RawSubmitOutcome {
    res: Result<NativeAdrenoAbiSubmitReply, XnuAdrenoError>,
    disable_manifest_flex: bool,
    disable_manifest: bool,
    disable_scoped: bool,
    manifest_flex_used: bool,
    manifest_used: bool,
}

/// Step 2 of unlocked kernel submit (macOS Tunnel mode): executes `SUBMIT_MANIFEST_FLEX` /
/// `SUBMIT_MANIFEST` / `SUBMIT` directly on `(connect, selector)` WITHOUT holding `DeviceInner`.
///
/// # Safety
/// Use the originating backend's live tunnel exactly once and return the result
/// with this same preparation. Exclude close and conflicting mapping changes
/// until the backend has consumed the result.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub unsafe fn execute_prepared_submit_tunnel_raw(
    connect: u32,
    selector: u32,
    prep: &PreparedKernelSubmit,
) -> RawSubmitOutcome {
    const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
    const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
    let mut rep = NativeAdrenoAbiSubmitReply::default();
    let mut out = RawSubmitOutcome {
        res: Err(XnuAdrenoError::EmptySubmission),
        disable_manifest_flex: false,
        disable_manifest: false,
        disable_scoped: false,
        manifest_flex_used: false,
        manifest_used: false,
    };

    if prep.use_manifest && prep.manifest_flex_active {
        let n_ib = prep.sub.buffer_count as usize;
        if n_ib <= NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS {
            let max_accesses = NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES
                .min(NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES - n_ib);
            let mut reasons = 0u32;
            if !prep.imports_all_valid {
                reasons |= manifest_flags::REASON_UNRESOLVED_LEASE;
            }
            let n_acc = if prep.resolved_imports.len() > max_accesses {
                reasons |= manifest_flags::REASON_TOO_MANY_ACCESSES;
                max_accesses
            } else {
                prep.resolved_imports.len()
            };
            let hdr = NativeAdrenoAbiSubmitManifestFlexHdr {
                buffer_count: n_ib as u32,
                access_count: n_acc as u32,
                manifest_flags: manifest_flags::HAS_MANIFEST
                    | if reasons == 0 { manifest_flags::COMPLETE } else { 0 }
                    | manifest_flags::HAS_CPU_TAGS
                    | ((reasons & manifest_flags::REASON_MASK) << manifest_flags::REASON_SHIFT),
                reserved: 0,
                queue: prep.sub.queue,
                wait_fence: prep.sub.wait_fence,
                wait_timeout_ns: prep.sub.wait_timeout_ns,
                manifest_seq: prep.manifest_seq,
            };
            let mut wire = [0u8; NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES];
            let mut len = 0usize;
            let mut put = |bytes: &[u8]| {
                wire[len..len + bytes.len()].copy_from_slice(bytes);
                len += bytes.len();
            };
            put(as_bytes(&hdr));
            for b in &prep.sub.buffers[..n_ib] {
                put(as_bytes(b));
            }
            for &(handle, pages, is_write, cpu_tag) in &prep.resolved_imports[..n_acc] {
                put(as_bytes(&NativeAdrenoAbiSubmitAccess {
                    handle,
                    offset_pages: 0,
                    pages_and_flags: (pages & access_flags::PAGE_COUNT_MASK)
                        | access_flags::READ
                        | if is_write { access_flags::WRITE } else { 0 },
                    cpu_tag,
                }));
            }
            let res = transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::SUBMIT_MANIFEST_FLEX,
                &wire[..len],
                as_bytes_mut(&mut rep),
            );
            if matches!(
                res,
                Err(XnuAdrenoError::UnsupportedMethod(method::SUBMIT_MANIFEST_FLEX))
                    | Err(XnuAdrenoError::IoKitError {
                        method: method::SUBMIT_MANIFEST_FLEX,
                        status: K_IORETURN_BAD_ARGUMENT | K_IORETURN_UNSUPPORTED,
                    })
            ) {
                out.disable_manifest_flex = true;
            } else {
                if res.is_ok() {
                    out.manifest_flex_used = true;
                    out.manifest_used = true;
                }
                out.res = res.map(|_| rep);
                return out;
            }
        }
    }

    if prep.use_manifest {
        let max_entries = if prep.kernel_has_seed {
            NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES
        } else {
            NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES
        };
        let mut complete = prep.imports_all_valid;
        let mut reasons: u32 = 0;
        if !prep.imports_all_valid {
            reasons |= manifest_flags::REASON_UNRESOLVED_LEASE;
        }
        let send_count = if prep.resolved_imports.len() > max_entries {
            complete = false;
            reasons |= manifest_flags::REASON_TOO_MANY_ACCESSES;
            max_entries
        } else {
            prep.resolved_imports.len()
        };
        let mut mreq = NativeAdrenoAbiSubmitManifest {
            base: prep.sub,
            manifest_flags: manifest_flags::HAS_MANIFEST
                | if complete { manifest_flags::COMPLETE } else { 0 }
                | if prep.kernel_has_seed { manifest_flags::HAS_CPU_TAGS } else { 0 }
                | ((reasons & manifest_flags::REASON_MASK) << manifest_flags::REASON_SHIFT),
            access_count: send_count as u32,
            manifest_seq: prep.manifest_seq,
            accesses: [NativeAdrenoAbiSubmitAccess::default();
                NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES],
        };
        if prep.kernel_has_seed {
            for (i, &(handle, pages, is_write, cpu_tag)) in
                prep.resolved_imports.iter().take(send_count).enumerate()
            {
                let paf = (pages & access_flags::PAGE_COUNT_MASK)
                    | access_flags::READ
                    | if is_write { access_flags::WRITE } else { 0 };
                mreq.accesses[i] = NativeAdrenoAbiSubmitAccess {
                    handle,
                    offset_pages: 0,
                    pages_and_flags: paf,
                    cpu_tag,
                };
            }
        } else {
            let raw_dst = unsafe {
                core::slice::from_raw_parts_mut(
                    mreq.accesses.as_mut_ptr().cast::<u8>(),
                    core::mem::size_of::<NativeAdrenoAbiSubmitAccessLegacy>()
                        * NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES,
                )
            };
            for (i, &(handle, pages, is_write, _)) in
                prep.resolved_imports.iter().take(send_count).enumerate()
            {
                let paf = (pages & access_flags::PAGE_COUNT_MASK)
                    | access_flags::READ
                    | if is_write { access_flags::WRITE } else { 0 };
                let leg = NativeAdrenoAbiSubmitAccessLegacy {
                    handle,
                    offset_pages: 0,
                    pages_and_flags: paf,
                };
                let off = i * core::mem::size_of::<NativeAdrenoAbiSubmitAccessLegacy>();
                raw_dst[off..off + core::mem::size_of::<NativeAdrenoAbiSubmitAccessLegacy>()]
                    .copy_from_slice(as_bytes(&leg));
            }
        }
        let res = transport::iokit::call_tunnel_raw(
            connect,
            selector,
            method::SUBMIT_MANIFEST,
            as_bytes(&mreq),
            as_bytes_mut(&mut rep),
        );
        if matches!(
            res,
            Err(XnuAdrenoError::UnsupportedMethod(method::SUBMIT_MANIFEST))
                | Err(XnuAdrenoError::IoKitError {
                    method: method::SUBMIT_MANIFEST,
                    status: K_IORETURN_BAD_ARGUMENT | K_IORETURN_UNSUPPORTED,
                })
        ) {
            out.disable_manifest = true;
            let fb = transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::SUBMIT,
                as_bytes(&prep.sub),
                as_bytes_mut(&mut rep),
            );
            out.res = fb.map(|_| rep);
        } else {
            if res.is_ok() {
                out.manifest_used = true;
            }
            out.res = res.map(|_| rep);
        }
        return out;
    }

    if let Some(ref entries) = prep.scoped_entries {
        let mut sub_scoped = NativeAdrenoAbiSubmitScoped {
            buffer_count: prep.sub.buffer_count,
            reserved: NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS | (entries.len() as u32),
            queue: prep.sub.queue,
            wait_fence: prep.sub.wait_fence,
            wait_timeout_ns: prep.sub.wait_timeout_ns,
            ..NativeAdrenoAbiSubmitScoped::default()
        };
        let n_ib = prep.sub.buffer_count as usize;
        sub_scoped.buffers[..n_ib].copy_from_slice(&prep.sub.buffers[..n_ib]);
        for (i, &(handle, access)) in entries.iter().enumerate() {
            sub_scoped.buffers[n_ib + i] = NativeAdrenoAbiSubmitBuffer {
                handle,
                iova: 0,
                bytes: access,
            };
        }
        let res = transport::iokit::call_tunnel_raw(
            connect,
            selector,
            method::SUBMIT,
            as_bytes(&sub_scoped),
            as_bytes_mut(&mut rep),
        );
        if matches!(
            res,
            Err(XnuAdrenoError::IoKitError {
                method: method::SUBMIT,
                status: K_IORETURN_BAD_ARGUMENT,
            })
        ) {
            out.disable_scoped = true;
            let fb = transport::iokit::call_tunnel_raw(
                connect,
                selector,
                method::SUBMIT,
                as_bytes(&prep.sub),
                as_bytes_mut(&mut rep),
            );
            out.res = fb.map(|_| rep);
        } else {
            out.res = res.map(|_| rep);
        }
        return out;
    }

    let res = transport::iokit::call_tunnel_raw(
        connect,
        selector,
        method::SUBMIT,
        as_bytes(&prep.sub),
        as_bytes_mut(&mut rep),
    );
    out.res = res.map(|_| rep);
    out
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {

    pub fn bo_descriptor(&self, token: NmResourceToken) -> Option<&NmResourceDescriptor> {
        self.ensure_open().ok()?;
        self.bos.get(&token.id).and_then(|b| {
            // C2-P0.3: Never return stale BO descriptors from a lost address-space generation.
            if b.token == token && b.as_generation == self.address_space_generation {
                Some(&b.descriptor)
            } else {
                None
            }
        })
    }
    pub fn map_gpu_va(&mut self, token: NmResourceToken) -> Result<NmGpuAddress, XnuAdrenoError> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        // C2-P0.3: Reject stale BOs mapped before a GPU fault/suspend bumped address_space_generation!
        if bo.as_generation != self.address_space_generation {
            return Err(XnuAdrenoError::InvalidArgument(
                "BO belongs to lost address-space generation; re-allocate/re-map required",
            ));
        }
        Ok(NmGpuAddress {
            va: bo.iova,
            address_space_generation: bo.as_generation,
            size_bytes: bo.size_bytes,
            align_bytes: bo.descriptor.gpu_addr.align_bytes,
            flags: 0,
        })
    }

    #[inline]
    fn refresh_imported_inline(&mut self) {
        if self.imported_ids.len() <= 8 {
            let mut n = 0usize;
            for &id in &self.imported_ids {
                self.imported_inline[n] = id;
                n += 1;
            }
            self.imported_inline_len = n as u8;
            self.imported_inline_valid = true;
        } else {
            self.imported_inline_valid = false;
        }
    }

    pub fn has_imported_bos(&self) -> bool {
        !self.imported_ids.is_empty()
    }

    #[inline(always)]
    pub fn is_imported_id(&self, token_id: u64) -> bool {
        if self.imported_inline_valid {
            let n = self.imported_inline_len as usize;
            let mut i = 0usize;
            while i < n {
                if self.imported_inline[i] == token_id {
                    return true;
                }
                i += 1;
            }
            false
        } else {
            self.imported_ids.contains(&token_id)
        }
    }

    pub fn bo_is_imported(&self, token: NmResourceToken) -> bool {
        self.bos
            .get(&token.id)
            .is_some_and(|b| b.token == token && b.is_imported)
    }

    pub fn pending_ib_count(&self) -> usize {
        self.pending_ibs.len()
            + self
                .pm4_ring
                .as_ref()
                .map_or(0, |r| r.in_flight.len())
    }
}

/// Only mock inputs and observations are mutable outside the backend.
/// The connection, BOs and status-page allocation remain exclusively owned.
pub struct MockControls<'a> {
    pub params_flags: &'a mut u32,
    pub fail_method: &'a mut Option<u32>,
    pub force_submit_status: &'a mut Option<i32>,
    pub enforce_import_alias_class: &'a mut bool,
    pub faults: &'a mut u64,
    pub auto_retire_status_page: &'a mut bool,
    pub mock_dpu_ubwc_ready: &'a mut bool,
    pub ubwc_pair_no_resources_remaining: &'a mut u32,
    pub ubw0_unsupported: &'a mut bool,
    pub ubwc_meta_events: &'a mut Vec<([u8; 4], u64, u64)>,
    pub ubwc_companions: &'a mut BTreeMap<u64, transport::MockUbwcCompanion>,
    pub ubwc_comp_by_anchor: &'a mut BTreeMap<usize, u64>,
}

impl XnuAdrenoBackend<crate::transport::MockXnuTransport> {
    /// Simulate a failed free before the mock transport has consumed the mapping.
    pub fn mock_failed_free(&mut self, prep: PreparedBoFree) -> Result<(), XnuAdrenoError> {
        self.finish_free_bo(PreparedBoFreeOutcome {
            prep,
            result: Err(XnuAdrenoError::IoKitError { method: method::BO_FREE, status: -1 }),
        })
    }

    pub fn mock_controls(&mut self) -> Result<MockControls<'_>, XnuAdrenoError> {
        self.ensure_open()?;
        let tr = &mut self.transport;
        Ok(MockControls {
            params_flags: &mut tr.params_flags,
            fail_method: &mut tr.fail_method,
            force_submit_status: &mut tr.force_submit_status,
            enforce_import_alias_class: &mut tr.enforce_import_alias_class,
            faults: &mut tr.faults,
            auto_retire_status_page: &mut tr.auto_retire_status_page,
            mock_dpu_ubwc_ready: &mut tr.mock_dpu_ubwc_ready,
            ubwc_pair_no_resources_remaining: &mut tr.ubwc_pair_no_resources_remaining,
            ubw0_unsupported: &mut tr.ubw0_unsupported,
            ubwc_meta_events: &mut tr.ubwc_meta_events,
            ubwc_companions: &mut tr.ubwc_companions,
            ubwc_comp_by_anchor: &mut tr.ubwc_comp_by_anchor,
        })
    }

    pub fn publish_mock_status_page(
        &mut self,
        flags: u32,
        submitted: u32,
        global_retired: u32,
        ring_retired: [u32; 2],
        fault_epoch: u32,
        suspends: u32,
    ) {
        if !self.shutdown_started() {
            self.transport.publish_mock_status_page(
                flags, submitted, global_retired, ring_retired, fault_epoch, suspends,
            );
        }
    }

    /// Allow host tests to change only the result of a pending close retry.
    pub fn set_mock_close_failures(&mut self, failures: u32) {
        self.transport.close_failures = failures;
    }

    pub fn set_test_params_flags(&mut self, flags: u32) {
        if self.shutdown_started() {
            return;
        }
        self.params.flags = flags;
        self.transport.params_flags = flags;
        self.note_params_flags(flags);
        self.manifest_submit_supported = (flags & params_flags::SUBMIT_MANIFEST) != 0;
        self.manifest_flex_supported = (flags & params_flags::SUBMIT_MANIFEST_FLEX) != 0;
    }
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    pub fn shutdown_started(&self) -> bool {
        self.shutdown_started || self.transport.is_closed()
    }

    fn ensure_open(&self) -> Result<(), XnuAdrenoError> {
        if self.shutdown_started() {
            return Err(XnuAdrenoError::ConnectionClosed);
        }
        Ok(())
    }

    /// Terminal operation. On failure only another checked close is allowed.
    pub fn close_connection(&mut self) -> Result<(), i32> {
        if !self.shutdown_started {
            self.shutdown_started = true;
            if !self.transport.is_closed() {
                self.shutdown_queue();
            }
            // After failed queue teardown the user client still owns the mappings.
            // Forget every local alias before closing it, including pinned ring windows
            // and partially freed BOs. A close retry needs only the transport.
            self.queue_id = 0;
            self.status_page = None;
            self.status_epoch_valid = false;
            self.bos.clear();
            self.imported_ids.clear();
            self.refresh_imported_inline();
            self.pending_ibs.clear();
            self.retired_ib_bos.clear();
            self.retired_ib_bytes = 0;
            self.quarantined_ibs.clear();
            self.quarantined_raw_bos.clear();
            self.last_failed_rollback_token = None;
            self.pm4_ring = None;
            self.pm4_ring_direct_pinned = false;
            self.pm4_ring_submit_pinned = false;
        }
        // Even a failed queue teardown can be superseded by user-client close.
        self.transport.close_connection()
    }

    fn shutdown_queue(&mut self) {
        // Without a confirmed queue close, leave all backing mappings for
        // user-client teardown, even if no pending IB is tracked locally.
        if self.queue_id != 0 {
            let q = NativeAdrenoAbiQueue {
                queue: self.queue_id,
            };
            if self
                .transport
                .call_tunnel(method::CLOSE_QUEUE, as_bytes(&q), &mut [])
                .is_err()
            {
                if let Some(sp) = self.status_page.take() {
                    self.transport.unmap_status_page(sp.0);
                }
                return;
            }
            self.queue_id = 0;
        }
        let tokens: Vec<NmResourceToken> = self.bos.values().map(|b| b.token).collect();
        for t in tokens {
            let _ = self.free_bo_impl(t);
        }
        while let Some(ib) = self.pending_ibs.pop_front() {
            self.cleanup_raw_bo(ib.handle, ib.cpu_token, ib.cpu_ptr, Some((ib.iova, ib.size_bytes)));
        }
        self.purge_pm4_ring(true);
        self.purge_ib_pool();
        self.retry_quarantined_raw_bos_impl(true);
        if let Some(sp) = self.status_page.take() {
            self.transport.unmap_status_page(sp.0);
        }
    }
}

impl<T: XnuAdrenoTransport> Drop for XnuAdrenoBackend<T> {
    fn drop(&mut self) {
        if !self.shutdown_started {
            let _ = self.close_connection();
        }
    }
}

impl<T: XnuAdrenoTransport> GpuBackendPrimitives for XnuAdrenoBackend<T> {
    type Error = XnuAdrenoError;

    fn backend_kind(&self) -> BackendKind {
        BackendKind::XnuAdreno
    }

    fn address_space_generation(&self) -> u64 {
        self.address_space_generation
    }

    fn allocate_or_import(
        &mut self,
        req: &ResourceAllocRequest,
    ) -> Result<NmResourceDescriptor, Self::Error> {
        self.ensure_open()?;
        self.last_failed_rollback_token = None;
        let page_sz = u64::from(ADRENO740_PAGE_BYTES);
        let align = u64::from(req.align_bytes.max(ADRENO740_PAGE_BYTES));
        if !align.is_power_of_two() {
            return Err(XnuAdrenoError::InvalidArgument("align_bytes not power of two"));
        }
        let aligned_sz = ((req.size_bytes.max(1) + page_sz - 1) / page_sz) * page_sz;

        let mut import_ubwc_layout: Option<metal_plan::Ubwc4Layout> = None;
        let (handle, cpu_ptr, cpu_token, is_imported, coherency, vis_flags) =
            if let Some(host_addr) = req.external_handle {
                if req.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                    let is_bgra8 = req.pixel_format == native_metal_schema::PixelFormat::Bgra8Unorm as u16
                        || req.pixel_format == native_metal_schema::PixelFormat::Bgra8UnormSrgb as u16;
                    let Some(u) = (is_bgra8
                        && req.kind == native_metal_schema::ResourceKind::ExternalIoSurface as u16)
                        .then(|| {
                            metal_plan::compute_ubwc4_layout(
                                req.width,
                                req.height,
                                req.pixel_format,
                                1,
                                1,
                                1,
                            )
                        })
                        .flatten()
                        .filter(|u| u.pixel_pitch == req.stride_bytes && aligned_sz >= u.total_bo_bytes)
                    else {
                        return Err(XnuAdrenoError::InvalidArgument(
                            "UBWC 4.0 external import requires validated BGRA8 IOSurface scanout layout",
                        ));
                    };
                    import_ubwc_layout = Some(u);
                }
                if (self.params.flags & params_flags::HOST_IMPORT) == 0 {
                    return Err(XnuAdrenoError::UnsupportedMethod(method::BO_IMPORT));
                }
                let imp_req = NativeAdrenoAbiBoImport {
                    address: host_addr,
                    bytes: aligned_sz,
                };
                let mut imp_rep = NativeAdrenoAbiBoAllocReply::default();
                self.transport.call_tunnel(
                    method::BO_IMPORT,
                    as_bytes(&imp_req),
                    as_bytes_mut(&mut imp_rep),
                )?;
                // Phase 3 Layer 2: Approve GMEM on imported IOSurfaces ONLY when 64B-stride &
                // 16x4 fast-resolve padding are strictly satisfied (Mesa tu_clear_blit.cc:5765),
                // preventing OOB DMA on tight unpadded surfaces (e.g. 3048x2032 stride=12192)
                // while preserving explicit ARM64 dc cvac / dc civac coherency flags!
                // Block-compressed (BC/ETC2/ASTC) surfaces are never scanout candidates.
                let is_compressed = metal_plan::is_compressed_format(req.pixel_format);
                let mut imp_flags = visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                    | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU
                    | visibility_flags::EXTERNAL_SHARED;
                if !is_compressed {
                    imp_flags |= visibility_flags::SCANOUT_COMPATIBLE;
                }
                if import_ubwc_layout.is_some() {
                    imp_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND
                        | visibility_flags::GMEM_APPROVED_BY_BACKEND;
                }
                let bpp = metal_plan::bytes_per_pixel_gmem(req.pixel_format);
                if req.width > 0
                    && req.height > 0
                    && bpp > 0
                    && req.stride_bytes > 0
                    && (req.stride_bytes & 63) == 0
                {
                    let aligned_w = ((req.width + 15) / 16) * 16;
                    let aligned_h = ((req.height + 3) / 4) * 4;
                    let req_row = u64::from(aligned_w).saturating_mul(u64::from(bpp));
                    let req_bytes = u64::from(req.stride_bytes).saturating_mul(u64::from(aligned_h));
                    if u64::from(req.stride_bytes) >= req_row && aligned_sz >= req_bytes {
                        imp_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
                    }
                }
                (
                    imp_rep.handle,
                    Some(host_addr as *mut u8),
                    None,
                    true,
                    CoherencyMode::HostImportExplicitMaint,
                    imp_flags,
                )
            } else {
                // Phase 3 Layer 3/5: Strictly validate owned UBWC 4.0 (1x/2x/4x MSAA) and TILE6_3 surfaces
                // BEFORE allocating kernel BO (#228.2).
                let ubwc_layout = if req.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                    let Some(u) = [1u32, 2u32, 4u32].into_iter().find_map(|s| {
                        metal_plan::compute_ubwc4_layout(
                            req.width,
                            req.height,
                            req.pixel_format,
                            s,
                            1,
                            1,
                        )
                        .filter(|u| u.pixel_pitch == req.stride_bytes && aligned_sz >= u.total_bo_bytes)
                    }) else {
                        return Err(XnuAdrenoError::InvalidArgument(
                            "UBWC 4.0 surface dimensions/stride/size do not match A740 macrotile layout",
                        ));
                    };
                    Some(u)
                } else {
                    if req.layout == native_metal_schema::ImageLayout::Tiled6_3 as u16
                        && req.width > 0
                        && req.height > 0
                    {
                        let ok = [1u32, 2u32, 4u32].into_iter().any(|s| {
                            metal_plan::compute_tiled63_layout(
                                req.width,
                                req.height,
                                req.pixel_format,
                                s,
                                1,
                            )
                            .is_some_and(|t| {
                                req.stride_bytes >= t.pixel_pitch
                                    && (req.stride_bytes % t.pitch_align_bytes) == 0
                                    && aligned_sz >= t.total_bo_bytes
                            })
                        });
                        if !ok {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "TILE6_3 surface stride_bytes or size_bytes does not match A740 macrotile layout",
                            ));
                        }
                    }
                    None
                };

                let align_log2 = align.trailing_zeros().clamp(12, 24);
                let alloc_req = NativeAdrenoAbiBoAlloc {
                    bytes: aligned_sz,
                    align_log2,
                    contiguous: 0,
                };
                let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
                self.transport.call_tunnel(
                    method::BO_ALLOC,
                    as_bytes(&alloc_req),
                    as_bytes_mut(&mut alloc_rep),
                )?;
                let no_cpu_map = (req.visibility.capability_flags & visibility_flags::NO_CPU_MAP) != 0;
                let (opt_ptr, opt_tok) = if no_cpu_map {
                    (None, None)
                } else {
                    let cmap_req = NativeAdrenoAbiBoCpuMap {
                        handle: alloc_rep.handle,
                    };
                    let mut cmap_rep = NativeAdrenoAbiBoCpuMapReply::default();
                    if let Err(e) = self.transport.call_tunnel(
                        method::BO_CPU_MAP,
                        as_bytes(&cmap_req),
                        as_bytes_mut(&mut cmap_rep),
                    ) {
                        self.cleanup_or_quarantine_alloc_bo(
                            req.kind,
                            alloc_rep.handle,
                            None,
                            None,
                            None,
                        );
                        return Err(e);
                    }
                    let (ptr, mapped_len) = match self.transport.map_cpu_view(cmap_rep.token) {
                        Ok(v) => v,
                        Err(e) => {
                            self.cleanup_or_quarantine_alloc_bo(
                                req.kind,
                                alloc_rep.handle,
                                Some(cmap_rep.token),
                                None,
                                None,
                            );
                            return Err(e);
                        }
                    };
                    if ptr.is_null() || (mapped_len as u64) < aligned_sz {
                        self.cleanup_or_quarantine_alloc_bo(
                            req.kind,
                            alloc_rep.handle,
                            Some(cmap_rep.token),
                            if ptr.is_null() { None } else { Some(ptr) },
                            None,
                        );
                        return Err(XnuAdrenoError::InvalidArgument(
                            "map_cpu_view returned mapping smaller than BO size",
                        ));
                    }
                    if let Some(u) = ubwc_layout {
                        // Initialize UBWC 4.0 flag plane to 0xFF (all uncompressed blocks) so even an
                        // uncleared texture never decodes stale metadata garbage.
                        let flag_len = (u.flag_total_bytes as usize).min(aligned_sz as usize);
                        if !ptr.is_null() && flag_len > 0 {
                            unsafe {
                                core::ptr::write_bytes(
                                    ptr,
                                    metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE,
                                    flag_len,
                                );
                            }
                        }
                    }
                    (Some(ptr), Some(cmap_rep.token))
                };
                static PRIVATE_NONCOH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let private_noncoh = *PRIVATE_NONCOH.get_or_init(|| {
                    matches!(
                        std::env::var("NM_PRIVATE_BO_NONCOHERENT").as_deref(),
                        Ok(v) if !v.is_empty() && v != "0"
                    )
                });
                let coherent = self.owned_is_coherent()
                    && !(private_noncoh && req.visibility.cpu_access_mask == 0 && aligned_sz >= 65536);
                let mode = if coherent {
                    CoherencyMode::OwnedCoherent
                } else {
                    CoherencyMode::NonCoherent
                };
                // Block-compressed (BC/ETC2/ASTC) surfaces are never render targets: no GMEM, no scanout.
                let is_compressed = metal_plan::is_compressed_format(req.pixel_format);
                let mut flags = if is_compressed {
                    0
                } else {
                    visibility_flags::GMEM_APPROVED_BY_BACKEND
                };
                if ubwc_layout.is_some() {
                    // Owned GPU-private UBWC 4.0 surface: approved for UBWC, NOT directly scanout-compatible
                    // (GopFramebuffer scanout is linear BGRA8 and requires A2D UBWC_4 -> LINEAR decompress).
                    flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
                } else if !is_compressed && req.layout == native_metal_schema::ImageLayout::Linear as u16 {
                    flags |= visibility_flags::SCANOUT_COMPATIBLE;
                }
                if !coherent {
                    flags |= visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU;
                }
                (alloc_rep.handle, opt_ptr, opt_tok, false, mode, flags)
            };

        let iova = match self.alloc_iova(aligned_sz, align) {
            Ok(va) => va,
            Err(e) => {
                self.cleanup_or_quarantine_alloc_bo(req.kind, handle, cpu_token, cpu_ptr, None);
                return Err(e);
            }
        };
        let want_gpu_ro =
            is_imported && (req.visibility.gpu_access_mask & map_perm::WRITE) == 0;
        // Opt-in WB inner-shareable IO coherence for non-IOSurface RW host imports
        // (`newBufferWithBytesNoCopy:` on ordinary VM_WIMG_DEFAULT user RAM) AND for
        // non-compositor client `ExternalIoSurface` RW imports when kernel advertises
        // `IMPORT_RW_COHERENT` (eliminating per-frame 6-20 MiB kernel `dc civac` on client
        // drawables while keeping WindowServer / DPU scanout and WC surfaces non-coherent
        // with automatic `K_IORETURN_BAD_ARGUMENT` fallback to `writeback=0, shareability=2`).
        let is_iosurface_import =
            req.kind == native_metal_schema::ResourceKind::ExternalIoSurface as u16;
        let want_rw_coherent_import = is_imported
            && !want_gpu_ro
            && self.owned_is_coherent()
            && (req.kind == native_metal_schema::ResourceKind::Buffer as u16
                || (is_iosurface_import && self.import_rw_coherent_supported()));
        let owned_coherent_req = !is_imported && coherency == CoherencyMode::OwnedCoherent;
        let writeback = u32::from(owned_coherent_req || want_rw_coherent_import);
        let shareability = if writeback != 0 {
            map_perm::SHARE_INNER
        } else {
            map_perm::SHARE_OUTER
        };
        let mut mapped_permissions = if want_gpu_ro {
            map_perm::READ
        } else {
            map_perm::READ | map_perm::WRITE
        };
        let probe_uncached_first = is_iosurface_import
            && !want_gpu_ro
            && !want_rw_coherent_import
            && self.import_uncached_probe_supported();
        let mut map_req = NativeAdrenoAbiBoMap {
            handle,
            iova,
            permissions: mapped_permissions,
            writeback,
            shareability,
            reserved: if probe_uncached_first {
                map_flag::REQUIRE_UNCACHED
            } else {
                0
            },
        };
        let mut map_rep = NativeAdrenoAbiBoMapReply::default();
        const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
        const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
        let mut map_res = self
            .transport
            .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep));
        let mut effective_rw_coherent_import = want_rw_coherent_import && map_res.is_ok();
        let mut effective_uncached_import = probe_uncached_first && map_res.is_ok();
        if matches!(
            map_res,
            Err(XnuAdrenoError::IoKitError {
                method: method::BO_MAP,
                status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
            })
        ) && probe_uncached_first
        {
            // Backing pages are cached (not WC/uncached): fall back to standard non-coherent explicit maint.
            effective_uncached_import = false;
            map_req.reserved = 0;
            map_res = self
                .transport
                .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep));
        } else if matches!(
            map_res,
            Err(XnuAdrenoError::IoKitError {
                method: method::BO_MAP,
                status: K_IORETURN_BAD_ARGUMENT,
            })
        ) && want_rw_coherent_import
        {
            // WB-IS coherent map refused: check if pages are kernel-verified WC/non-cacheable
            // (`ownerUncached`) so userspace skips redundant `dc cvac` over write-combined IOSurfaces;
            // otherwise fall back to explicit non-coherent maintenance.
            effective_rw_coherent_import = false;
            map_req.writeback = 0;
            map_req.shareability = map_perm::SHARE_OUTER;
            if is_iosurface_import && self.import_uncached_probe_supported() {
                map_req.reserved = map_flag::REQUIRE_UNCACHED;
                map_res = self
                    .transport
                    .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep));
                if map_res.is_ok() {
                    effective_uncached_import = true;
                } else if matches!(
                    map_res,
                    Err(XnuAdrenoError::IoKitError {
                        method: method::BO_MAP,
                        status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
                    })
                ) {
                    map_req.reserved = 0;
                    map_res = self.transport.call_tunnel(
                        method::BO_MAP,
                        as_bytes(&map_req),
                        as_bytes_mut(&mut map_rep),
                    );
                }
            } else {
                map_req.reserved = 0;
                map_res = self
                    .transport
                    .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep));
            }
        } else if matches!(
            map_res,
            Err(XnuAdrenoError::IoKitError {
                method: method::BO_MAP,
                status: K_IORETURN_BAD_ARGUMENT,
            })
        ) && want_gpu_ro
        {
            // Same-process `NativeAdrenoVm::preflight` aliasClass conflict (overlapping pages
            // already mapped RW non-coherent in this process's VM): automatically fall back to RW,
            // probing `REQUIRE_UNCACHED` so WC surfaces still skip redundant userspace `dc cvac`.
            mapped_permissions = map_perm::READ | map_perm::WRITE;
            map_req.permissions = mapped_permissions;
            map_req.writeback = 0;
            map_req.shareability = map_perm::SHARE_OUTER;
            if is_iosurface_import && self.import_uncached_probe_supported() {
                map_req.reserved = map_flag::REQUIRE_UNCACHED;
                map_res = self
                    .transport
                    .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep));
                if map_res.is_ok() {
                    effective_uncached_import = true;
                } else if matches!(
                    map_res,
                    Err(XnuAdrenoError::IoKitError {
                        method: method::BO_MAP,
                        status: K_IORETURN_UNSUPPORTED | K_IORETURN_BAD_ARGUMENT,
                    })
                ) {
                    map_req.reserved = 0;
                    map_res = self.transport.call_tunnel(
                        method::BO_MAP,
                        as_bytes(&map_req),
                        as_bytes_mut(&mut map_rep),
                    );
                }
            } else {
                map_req.reserved = 0;
                map_res = self
                    .transport
                    .call_tunnel(method::BO_MAP, as_bytes(&map_req), as_bytes_mut(&mut map_rep));
            }
        }
        if let Err(e) = map_res {
            self.cleanup_or_quarantine_alloc_bo(
                req.kind,
                handle,
                cpu_token,
                cpu_ptr,
                Some((iova, aligned_sz)),
            );
            return Err(e);
        }

        let ro_scanout_flag = if metal_plan::is_compressed_format(req.pixel_format) {
            0
        } else {
            visibility_flags::SCANOUT_COMPATIBLE
        };
        let import_ubwc_flag = if import_ubwc_layout.is_some() {
            visibility_flags::UBWC_APPROVED_BY_BACKEND
        } else {
            0
        };
        let effective_gpu_ro = is_imported && (mapped_permissions & map_perm::WRITE) == 0;
        if let Some(u) = import_ubwc_layout {
            if !effective_gpu_ro {
                let mut text = [0u8; NATIVE_ADRENO_ABI_METADATA_BYTES];
                text[0..4].copy_from_slice(b"UBW4");
                text[4..8].copy_from_slice(&(u.pixel_offset as u32).to_le_bytes());
                text[8..12].copy_from_slice(&u.pixel_pitch.to_le_bytes());
                text[12..16].copy_from_slice(&u.flag_pitch.to_le_bytes());
                text[16..20].copy_from_slice(&(u.total_bo_bytes as u32).to_le_bytes());
                let meta_req = NativeAdrenoAbiMetadata {
                    handle,
                    bytes: 20,
                    reserved: 0,
                    text,
                };
                if let Err(e) = self.transport.call_tunnel(
                    method::SET_METADATA,
                    as_bytes(&meta_req),
                    &mut [],
                ) {
                    self.cleanup_or_quarantine_alloc_bo(
                        req.kind,
                        handle,
                        cpu_token,
                        cpu_ptr,
                        Some((iova, aligned_sz)),
                    );
                    return Err(e);
                }
            }
        }
        let (eff_coherency, eff_vis_flags, eff_gpu_access_mask) = if effective_gpu_ro {
            if self.owned_is_coherent() {
                // UniXNU `NativeAdrenoUserClient::mapBo`: `(imported && native_adreno_io_coherent && !(perms & 2))`
                // upgrades this mapping to WB inner-shareable (`import ro`), eliminating map/unmap/submit/complete
                // ARM64 cache sweeps in both kernel and userspace while forbidding GPU writes at SMMU PTE level.
                (
                    CoherencyMode::OwnedCoherent,
                    visibility_flags::EXTERNAL_SHARED | ro_scanout_flag | import_ubwc_flag,
                    map_perm::READ,
                )
            } else {
                (
                    CoherencyMode::HostImportExplicitMaint,
                    visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::EXTERNAL_SHARED
                        | ro_scanout_flag
                        | import_ubwc_flag,
                    map_perm::READ,
                )
            }
        } else if effective_rw_coherent_import || effective_uncached_import {
            // Either hardware WB-IS coherent import OR kernel-verified WC/non-cacheable (`ownerUncached`)
            // import: CPU data cache holds no dirty/stale lines for these pages (kernel `submit()` already
            // executes `dsb sy` before ring doorbell), so skip redundant userspace `dc cvac` / `dc civac`.
            (
                CoherencyMode::OwnedCoherent,
                (vis_flags
                    & !(visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                        | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU))
                    | visibility_flags::EXTERNAL_SHARED
                    | import_ubwc_flag,
                map_perm::READ | map_perm::WRITE,
            )
        } else if is_imported {
            (coherency, vis_flags | import_ubwc_flag, map_perm::READ | map_perm::WRITE)
        } else {
            (coherency, vis_flags, req.visibility.gpu_access_mask)
        };

        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: req.kind,
            flags: 0,
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va: map_rep.iova,
                address_space_generation: self.address_space_generation,
                size_bytes: aligned_sz,
                align_bytes: align as u32,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: eff_coherency as u32,
                cpu_access_mask: req.visibility.cpu_access_mask,
                gpu_access_mask: eff_gpu_access_mask,
                capability_flags: if eff_coherency == CoherencyMode::OwnedCoherent {
                    (req.visibility.capability_flags | eff_vis_flags)
                        & !(visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                            | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU)
                } else {
                    req.visibility.capability_flags | eff_vis_flags
                },
            },
            layout: req.layout,
            pixel_format: req.pixel_format,
            width: req.width,
            height: req.height,
            stride_bytes: req.stride_bytes,
        };

        if is_imported {
            self.imported_ids.insert(id);
            self.refresh_imported_inline();
        }
        self.bos.insert(
            id,
            XnuBo {
                token,
                handle,
                iova: map_rep.iova,
                size_bytes: aligned_sz,
                as_generation: self.address_space_generation,
                cpu_ptr,
                cpu_token,
                is_imported,
                descriptor,
            },
        );
        Ok(descriptor)
    }

    fn make_gpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error> {
        self.make_gpu_visible_range(token, 0, u64::MAX)
    }

    fn make_cpu_visible(&mut self, token: NmResourceToken) -> Result<(), Self::Error> {
        self.ensure_open()?;
        let bo = self
            .bos
            .get(&token.id)
            .filter(|b| b.token == token)
            .ok_or(XnuAdrenoError::InvalidBoHandle)?;
        if (bo.descriptor.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU)
            != 0
        {
            if let Some(ptr) = bo.cpu_ptr {
                arm64_clean_invalidate_dcache_range(ptr, bo.size_bytes as usize);
                self.cpu_invalidate_count += 1;
            }
        }
        Ok(())
    }

    fn submit(
        &mut self,
        batch_bytes: &[u8],
        wait_fences: &[NmFenceToken],
    ) -> Result<NmFenceToken, Self::Error> {
        if batch_bytes.is_empty() || (batch_bytes.len() % 4) != 0 {
            return Err(XnuAdrenoError::InvalidArgument("batch_bytes must be non-empty 4-byte multiple"));
        }
        let words: Vec<u32> = batch_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // C2-P0.2: Validate every wait fence's backend/queue/generation identity before merging!
        let mut max_wait: Option<NmFenceToken> = None;
        for &wf in wait_fences {
            self.validate_wait_fence(wf)?;
            max_wait = match max_wait {
                Some(prev) if prev.value >= wf.value => Some(prev),
                _ => Some(wf),
            };
        }
        self.submit_ibs(&[&words], max_wait, 5_000_000_000)
    }

    fn wait(&mut self, fence: NmFenceToken, timeout_ns: u64) -> Result<bool, Self::Error> {
        self.ensure_open()?;
        self.validate_wait_fence(fence)?;
        // M4.9 R2-1: 0-trap userspace fast path via RO shared status page.
        if let Some(done) = self.try_fast_wait_fence(fence.value, timeout_ns == 0) {
            return Ok(done);
        }
        let req = NativeAdrenoAbiWaitFence {
            fence: fence.value,
            timeout_ns,
        };
        self.transport
            .call_tunnel(method::WAIT_FENCE, as_bytes(&req), &mut [])?;
        self.poll_status()?;
        Ok(true)
    }

    fn retire(&mut self, completed_fence: NmFenceToken) -> Result<Vec<NmResourceToken>, Self::Error> {
        self.ensure_open()?;
        self.retry_quarantined_ibs();
        let mut free_ring_now = false;
        if let Some(ref mut ring) = self.pm4_ring {
            if ring.as_generation < self.address_space_generation {
                free_ring_now = true;
            } else {
                while let Some(front) = ring.in_flight.front() {
                    if front.fence.is_reached_by(&completed_fence) {
                        ring.in_flight.pop_front();
                    } else {
                        break;
                    }
                }
                if ring.in_flight.is_empty() {
                    ring.tail = 0;
                    if ring.pending_purge {
                        free_ring_now = true;
                    }
                }
            }
        }
        if free_ring_now {
            self.purge_pm4_ring(true);
        }
        let mut remaining = VecDeque::with_capacity(self.pending_ibs.len());
        let pressure = (self.params.flags & params_flags::MEMORY_PRESSURE) != 0;
        while let Some(ib) = self.pending_ibs.pop_front() {
            if ib.as_generation < self.address_space_generation {
                // Stale-generation IB from before a GPU fault/suspend: retire without pooling.
                self.release_or_quarantine_ib(
                    ib.handle,
                    ib.cpu_token,
                    ib.cpu_ptr,
                    ib.iova,
                    ib.size_bytes,
                    ib.as_generation,
                );
            } else if ib.fence.is_reached_by(&completed_fence) {
                self.push_or_free_retired_ib(ib, pressure);
            } else {
                remaining.push_back(ib);
            }
        }
        self.pending_ibs = remaining;
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::MockXnuTransport;
    use native_metal_schema::{ImageLayout, PixelFormat, ResourceKind, ADRENO740_CHIP_ID};

    #[test]
    fn transport_rejects_calls_from_first_close_attempt() {
        let mut tr = MockXnuTransport::default();
        tr.close_failures = 1;
        for failed in [true, false] {
            assert_eq!(tr.close_connection().is_err(), failed);
            assert!(tr.is_closed() && !tr.supports_submit());
            assert_eq!(tr.call_tunnel(method::QUERY, &[], &mut []), Err(XnuAdrenoError::ConnectionClosed));
            assert_eq!(tr.map_cpu_view(1), Err(XnuAdrenoError::ConnectionClosed));
            assert_eq!(tr.unmap_cpu_view(1, core::ptr::null_mut()), Err(XnuAdrenoError::ConnectionClosed));
            assert!(tr.map_status_page().is_none());
        }
    }

    #[test]
    fn prepared_free_cannot_quarantine_another_backends_mapping() {
        let mut a = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let mut b = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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
        let token = a.allocate_or_import(&req).unwrap().token;
        assert_eq!(token, b.allocate_or_import(&req).unwrap().token);
        b.write_bo(token, 0, &[42]).unwrap();
        let prep = a.prepare_free_bo(token).unwrap();
        assert!(a.read_bo(token, 0, 1).is_err());
        assert!(matches!(b.mock_failed_free(prep), Err(XnuAdrenoError::InvalidArgument(_))));
        assert!(!b.has_quarantined_raw_bos());
        assert_eq!(b.read_bo(token, 0, 1).unwrap(), [42]);
    }

    #[test]
    fn failed_queue_teardown_revokes_all_backend_mapping_access() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::STATUS_PAGE;
        tr.fail_method = Some(method::CLOSE_QUEUE);
        tr.close_failures = 1;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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
        let token = backend.allocate_or_import(&req).unwrap().token;
        backend.write_bo(token, 0, &[42]).unwrap();
        assert_eq!(backend.read_bo(token, 0, 1).unwrap(), [42]);
        assert!(backend.bo_cpu_ptr(token).is_some() && backend.status_page_raw_ptr().is_some());
        backend.set_pm4_ring_enabled(true);
        assert!(backend.begin_direct_ring_window().is_some());
        for failed in [true, false] {
            assert_eq!(backend.close_connection().is_err(), failed);
            assert_eq!(backend.transport().live_bo_count() != 0, failed);
            assert!(backend.shutdown_started() && backend.queue_id() == 0);
            assert!(backend.bos.is_empty() && backend.pm4_ring.is_none());
            assert!(matches!(backend.mock_controls(), Err(XnuAdrenoError::ConnectionClosed)));
            assert_eq!(backend.read_bo(token, 0, 1), Err(XnuAdrenoError::ConnectionClosed));
            assert_eq!(backend.write_bo(token, 0, &[1]), Err(XnuAdrenoError::ConnectionClosed));
            assert!(backend.bo_cpu_ptr(token).is_none() && backend.status_page_raw_ptr().is_none());
            assert!(backend.bo_descriptor(token).is_none() && backend.map_gpu_va(token).is_err());
            assert!(backend.make_gpu_visible(token).is_err() && backend.make_cpu_visible(token).is_err());
            assert!(backend.begin_direct_ring_window().is_none() && backend.poll_status().is_err());
            assert!(backend.submit_ibs(&[&[0x7010_0001, 0]], None, 0).is_err());
            assert!(backend.allocate_or_import(&req).is_err() && backend.prepare_owned_alloc(&req).is_err());
        }
    }

    #[test]
    fn dpu_anchor_never_maps_and_releases_failed_queries() {
        let mut b = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let free = b.free_iova_bytes();
        let bos = b.transport().live_bo_count();
        b.transport_mut().unwrap().fail_method = Some(method::BO_MAP);
        b.link_scanout_address(0x4000, None, [0; 4]).unwrap();
        assert_eq!(b.transport().live_bo_count(), bos);
        assert!(b.link_scanout_address(0x4001, None, [0; 4]).is_err());
        b.transport_mut().unwrap().fail_method = Some(method::SET_METADATA);
        assert!(b.link_scanout_address(0x4000, None, [0; 4]).is_err());
        assert_eq!(b.transport().live_bo_count(), bos);
        b.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        b.link_scanout_address(0x4000, None, [0; 4]).unwrap();
        assert_eq!(b.transport().live_bo_count(), bos+1);
        assert!(b.take_last_failed_rollback_token().is_none());
        b.transport_mut().unwrap().fail_method = None;
        b.retry_quarantined_raw_bos();
        assert_eq!(b.transport().live_bo_count(), bos);
        assert_eq!(b.free_iova_bytes(), free);
    }

    #[test]
    fn ubw0_unpair_wire_format_and_re_pair_recovery() {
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

        let mut b = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let anchor_req = ResourceAllocRequest {
            kind: ResourceKind::ExternalIoSurface as u16,
            size_bytes: 16384,
            align_bytes: 4096,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            layout: ImageLayout::Linear as u16,
            width: 64,
            height: 64,
            stride_bytes: 256,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: Some(anchor_addr),
        };
        let comp1_req = ResourceAllocRequest {
            size_bytes: comp_bytes as u64,
            layout: native_metal_schema::ImageLayout::Ubwc4 as u16,
            stride_bytes: u.pixel_pitch,
            external_handle: Some(comp1_addr),
            ..anchor_req
        };
        let comp2_req = ResourceAllocRequest {
            size_bytes: comp_bytes as u64,
            layout: native_metal_schema::ImageLayout::Ubwc4 as u16,
            stride_bytes: u.pixel_pitch,
            external_handle: Some(comp2_addr),
            ..anchor_req
        };
        let anchor = b.allocate_or_import(&anchor_req).unwrap().token;
        let comp1 = b.allocate_or_import(&comp1_req).unwrap().token;
        let comp2 = b.allocate_or_import(&comp2_req).unwrap().token;
        let anchor_handle = b.bo_kernel_handle(anchor.id).unwrap();

        b.pair_ubwc_companion(
            anchor,
            comp1,
            u.pixel_offset as u32,
            u.pixel_pitch,
            u.flag_pitch,
            u.total_bo_bytes as u32,
        )
        .unwrap();
        assert!(b.transport().ubwc_comp_by_anchor.contains_key(&(anchor_addr as usize)));

        // Attempting to pair a second live companion against the still-paired anchor returns kIOReturnNoResources.
        let err = b
            .pair_ubwc_companion(
                anchor,
                comp2,
                u.pixel_offset as u32,
                u.pixel_pitch,
                u.flag_pitch,
                u.total_bo_bytes as u32,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }
                if status == (0xe000_02beu32 as i32)
        ));

        // Sending "UBW0" on the anchor clears the pairing and matches the exact 4-byte wire format.
        b.unpair_ubwc_anchor(anchor).unwrap();
        let req = b.transport().last_metadata_request.expect("UBW0 metadata recorded");
        assert_eq!(req.handle, anchor_handle);
        assert_eq!(req.bytes, 4);
        assert_eq!(req.reserved, 0);
        assert_eq!(&req.text[..4], b"UBW0");
        assert!(req.text[4..].iter().all(|&byte| byte == 0));
        assert_eq!(b.transport().ubwc_unpair_handles, vec![anchor_handle]);
        assert!(!b.transport().ubwc_comp_by_anchor.contains_key(&(anchor_addr as usize)));

        // Pairing comp2 now succeeds cleanly.
        b.pair_ubwc_companion(
            anchor,
            comp2,
            u.pixel_offset as u32,
            u.pixel_pitch,
            u.flag_pitch,
            u.total_bo_bytes as u32,
        )
        .unwrap();
        assert!(b.transport().ubwc_comp_by_anchor.contains_key(&(anchor_addr as usize)));

        // Address-based unpair works without mapping into the GPU VM.
        b.unpair_ubwc_anchor_address(anchor_addr).unwrap();
        assert!(!b.transport().ubwc_comp_by_anchor.contains_key(&(anchor_addr as usize)));

        // Older kernel returning kIOReturnUnsupported surfaces cleanly without panicking.
        b.transport_mut().unwrap().ubw0_unsupported = true;
        let unsup = b.unpair_ubwc_anchor(anchor).unwrap_err();
        assert!(matches!(
            unsup,
            XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }
                if status == (0xe000_02c7u32 as i32)
        ));
    }

    #[test]
    fn xnu_backend_owned_coherent_vs_iosurface_host_import_cache_contract() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        assert_eq!(backend.device_info().chip_id, ADRENO740_CHIP_ID);
        assert!(backend.owned_is_coherent());

        // 1. Owned BO -> OwnedCoherent -> ZERO cache maintenance!
        let owned_req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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
        let owned = backend.allocate_or_import(&owned_req).unwrap();
        assert_eq!(owned.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        backend.write_bo(owned.token, 0, b"HELLO_A740").unwrap();
        backend.make_gpu_visible(owned.token).unwrap();
        backend.make_cpu_visible(owned.token).unwrap();
        assert_eq!(backend.cpu_clean_count, 0, "OwnedCoherent must NOT do CPU clean");
        assert_eq!(backend.cpu_invalidate_count, 0, "OwnedCoherent must NOT do CPU invalidate");
        assert_eq!(&backend.read_bo(owned.token, 0, 10).unwrap(), b"HELLO_A740");

        // 2. Imported IOSurface (host-pinned page-aligned buffer) -> explicit cache maintenance!
        #[repr(align(4096))]
        #[allow(dead_code)]
        struct AlignedPage([u8; 4096]);
        let mut page = Box::new(AlignedPage([0u8; 4096]));
        let imp_req = ResourceAllocRequest {
            external_handle: Some(page.0.as_mut_ptr() as u64),
            kind: ResourceKind::ExternalIoSurface as u16,
            ..owned_req
        };
        let imp = backend.allocate_or_import(&imp_req).unwrap();
        assert_eq!(
            imp.visibility.coherency_mode,
            CoherencyMode::HostImportExplicitMaint as u32
        );
        backend.make_gpu_visible(imp.token).unwrap();
        backend.make_cpu_visible(imp.token).unwrap();
        assert_eq!(backend.cpu_clean_count, 1, "HostImport MUST clean before GPU");
        assert_eq!(backend.cpu_invalidate_count, 1, "HostImport MUST invalidate after GPU");

        // 3. Submit IB + wait + retire reclaims kernel IB BO!
        let nop_ib = [0x7010_0001u32, 0u32];
        let fence = backend.submit_ibs(&[&nop_ib], None, 1_000_000).unwrap();
        assert_eq!(backend.pending_ib_count(), 1);
        assert!(backend.wait(fence, 1_000_000).unwrap());
        let _ = backend.retire(fence).unwrap();
        assert_eq!(backend.pending_ib_count(), 0);
        assert_eq!(backend.transport().submitted_ib_count, 1);

        // 4. GOP scanout mode query & GPU priority
        let mode = backend.query_gop_mode().unwrap();
        assert_eq!(mode.width, 3048);
        assert_eq!(mode.height, 2032);
        backend.set_priority(1, 2).unwrap();
        assert_eq!(backend.transport().last_priority, Some((1, 2)));

        // 5. Fault detection bumps address_space_generation!
        backend.transport_mut().unwrap().faults += 1;
        assert!(matches!(
            backend.poll_status(),
            Err(XnuAdrenoError::GpuFault { faults_before: 0, faults_after: 1 })
        ));
        assert_eq!(backend.address_space_generation(), 2);

        backend.free_bo(owned.token).unwrap();
        backend.free_bo(imp.token).unwrap();
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.iova_alloc.free_interval_count(), 1);
    }

    #[test]
    fn tunnel_selector_discovery_probes_0_to_256() {
        use crate::transport::discover_tunnel_selector;
        // Simulate sandbox admitting only selector 47
        let mut probed = Vec::new();
        let found = discover_tunnel_selector(|s| {
            probed.push(s);
            if s == 47 { 0 } else { -536_870_201 }
        });
        assert_eq!(found, Some(47));
        assert_eq!(probed.len(), 48);

        // Simulate sandbox denying all 0..256 (triggers 0xC0DE mailbox fallback)
        let mut count = 0u32;
        let none = discover_tunnel_selector(|_| {
            count += 1;
            -536_870_201
        });
        assert_eq!(none, None);
        assert_eq!(count, 256);
    }

    #[test]
    fn iova_reclamation_and_coalescing_survive_1000x_loops_in_tiny_va_window() {
        // Tiny 64 KiB VA window: bump allocator would fail at iteration 16,
        // coalescing free-list must survive 1000x BO alloc/free + 1000x IB submit/retire (#179.3).
        let mut transport = MockXnuTransport::default();
        transport.va_size_override = Some(64 * 1024);
        let mut backend = XnuAdrenoBackend::new(transport, 1).unwrap();
        assert_eq!(backend.free_iova_bytes(), 64 * 1024);

        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 8192,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: 8192,
            height: 1,
            stride_bytes: 8192,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        };
        let nop = [0x7010_0001u32, 0u32];
        for _ in 0..1000 {
            let a = backend.allocate_or_import(&req).unwrap();
            let b = backend.allocate_or_import(&req).unwrap();
            let f = backend.submit_ibs(&[&nop], None, 1_000_000).unwrap();
            assert!(backend.wait(f, 1_000_000).unwrap());
            let _ = backend.retire(f).unwrap();
            backend.free_bo(a.token).unwrap();
            backend.free_bo(b.token).unwrap();
        }
        assert_eq!(backend.ib_pool_misses, 1, "1000 submits must reuse 1 pooled IB BO");
        assert_eq!(backend.ib_pool_hits, 999);
        assert_eq!(backend.pooled_ib_count(), 1);
        backend.purge_ib_pool();
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.free_iova_bytes(), 64 * 1024);
        assert_eq!(backend.iova_alloc.free_interval_count(), 1, "free intervals must fully coalesce");
    }

    #[test]
    fn mid_call_error_cleanup_leaks_zero_bos_tokens_or_iova() {
        let mut transport = MockXnuTransport::default();
        transport.va_size_override = Some(64 * 1024);
        let mut backend = XnuAdrenoBackend::new(transport, 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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

        // Fail BO_CPU_MAP inside allocate_or_import
        backend.transport_mut().unwrap().fail_method = Some(method::BO_CPU_MAP);
        assert!(backend.allocate_or_import(&req).is_err());
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.transport().live_cpu_token_count(), 0);
        assert_eq!(backend.free_iova_bytes(), 64 * 1024);

        // Fail map_cpu_view inside allocate_or_import
        backend.transport_mut().unwrap().fail_method = None;
        backend.transport_mut().unwrap().fail_map_cpu_view = true;
        assert!(backend.allocate_or_import(&req).is_err());
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.transport().live_cpu_token_count(), 0);
        assert_eq!(backend.free_iova_bytes(), 64 * 1024);

        // Fail BO_MAP inside allocate_or_import
        backend.transport_mut().unwrap().fail_map_cpu_view = false;
        backend.transport_mut().unwrap().fail_method = Some(method::BO_MAP);
        assert!(backend.allocate_or_import(&req).is_err());
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.transport().live_cpu_token_count(), 0);
        assert_eq!(backend.free_iova_bytes(), 64 * 1024);

        // Fail SUBMIT inside multi-IB submit_ibs -> ALL temporary IB BOs + IOVA must unwind!
        backend.transport_mut().unwrap().fail_method = Some(method::SUBMIT);
        let ib = [0x7010_0001u32, 0u32];
        assert!(backend.submit_ibs(&[&ib, &ib, &ib], None, 1_000_000).is_err());
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.transport().live_cpu_token_count(), 0);
        assert_eq!(backend.free_iova_bytes(), 64 * 1024);
        assert_eq!(backend.iova_alloc.free_interval_count(), 1);
    }

    #[test]
    fn p1_2_quarantines_iova_when_bo_free_fails() {
        let mut transport = MockXnuTransport::default();
        transport.va_size_override = Some(64 * 1024);
        let mut backend = XnuAdrenoBackend::new(transport, 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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
        let a = backend.allocate_or_import(&req).unwrap();
        let free_after_alloc = backend.free_iova_bytes();
        assert_eq!(free_after_alloc, 60 * 1024);

        // Simulate kernel BO_FREE failure: IOVA MUST remain quarantined (never recycled)!
        backend.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        assert!(backend.free_bo(a.token).is_err());
        assert_eq!(backend.free_iova_bytes(), free_after_alloc);

        // Next allocation MUST receive a non-overlapping IOVA, never aliasing `a.gpu_addr.va`!
        backend.transport_mut().unwrap().fail_method = None;
        let b = backend.allocate_or_import(&req).unwrap();
        assert_ne!(b.gpu_addr.va, a.gpu_addr.va);
        assert_eq!(backend.free_iova_bytes(), 56 * 1024);
        backend.free_bo(b.token).unwrap();
        assert_eq!(backend.free_iova_bytes(), 60 * 1024);
    }

    #[test]
    fn audit_v6_pass_c2_backend_regressions() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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
        let bo = backend.allocate_or_import(&req).unwrap();

        // 1. C2-P0.2: wait_fences with wrong backend/ctx/generation MUST be rejected!
        let bad_fence = NmFenceToken {
            backend_kind: BackendKind::LinuxMsm as u32,
            ctx_id: 1,
            generation: 1,
            value: 1,
        };
        assert!(backend.wait(bad_fence, 1_000_000).is_err());
        let nop_ib_bytes: [u8; 8] = [0x01, 0x00, 0x10, 0x70, 0, 0, 0, 0];
        assert!(backend.submit(&nop_ib_bytes, &[bad_fence]).is_err());

        // 2. C2-P0.4: Failing BO_FREE retains BO in map so a subsequent retry succeeds cleanly!
        backend.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        assert!(backend.free_bo(bo.token).is_err());
        backend.transport_mut().unwrap().fail_method = None;
        assert!(backend.free_bo(bo.token).is_ok());

        // 3. C2-P0.3: Context loss bumps address_space_generation and rejects stale-generation BO GPU use!
        let bo2 = backend.allocate_or_import(&req).unwrap();
        backend.transport_mut().unwrap().faults += 1;
        assert!(backend.poll_status().is_err());
        assert!(backend.map_gpu_va(bo2.token).is_err());
        assert!(backend.bo_descriptor(bo2.token).is_none());
        assert!(backend.make_gpu_visible(bo2.token).is_err());
    }

    #[test]
    fn stage_b_run9_ib_bo_pool_bounds_reuses_and_purges_on_fault_and_pressure() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        backend.set_pm4_ring_enabled(false);
        let ib = [0x7010_0001u32, 0u32];

        // 1. Submit MAX_POOLED_IB_BOS + 8 IBs in flight simultaneously -> caps at MAX_POOLED_IB_BOS on retire.
        let mut last_fence = None;
        for _ in 0..(MAX_POOLED_IB_BOS + 8) {
            last_fence = Some(backend.submit_ibs(&[&ib], None, 1_000_000).unwrap());
        }
        let f = last_fence.unwrap();
        assert!(backend.wait(f, 1_000_000).unwrap());
        let _ = backend.retire(f).unwrap();
        assert_eq!(backend.pending_ib_count(), 0);
        assert_eq!(backend.pooled_ib_count(), MAX_POOLED_IB_BOS);
        assert_eq!(backend.transport().live_bo_count(), MAX_POOLED_IB_BOS);

        // 2. Subsequent submits hit the retired IB BO pool with zero fresh kernel allocations!
        let misses_before = backend.ib_pool_misses;
        for _ in 0..8 {
            let f2 = backend.submit_ibs(&[&ib], None, 1_000_000).unwrap();
            assert!(backend.wait(f2, 1_000_000).unwrap());
            let _ = backend.retire(f2).unwrap();
        }
        assert_eq!(backend.ib_pool_misses, misses_before);
        assert_eq!(backend.ib_pool_hits, 8);

        // 3. GPU fault bumps address_space_generation and purges all stale-generation pooled IBs!
        backend.transport_mut().unwrap().faults += 1;
        assert!(backend.poll_status().is_err());
        assert_eq!(backend.pooled_ib_count(), 0);
        assert_eq!(backend.transport().live_bo_count(), 0);

        // 4. Memory pressure purges pool and prevents re-pooling while active!
        let f3 = backend.submit_ibs(&[&ib], None, 1_000_000).unwrap();
        assert!(backend.wait(f3, 1_000_000).unwrap());
        let _ = backend.retire(f3).unwrap();
        assert_eq!(backend.pooled_ib_count(), 1);
        backend.transport_mut().unwrap().params_flags |= params_flags::MEMORY_PRESSURE;
        assert!(backend.has_memory_pressure().unwrap());
        assert_eq!(backend.pooled_ib_count(), 0);
        assert_eq!(backend.transport().live_bo_count(), 0);

        // 5. #412: Failed BO_FREE during non-pooled IB retire quarantines the IB BO and
        //    reclaims it cleanly once BO_FREE succeeds again!
        let f4 = backend.submit_ibs(&[&ib], None, 1_000_000).unwrap();
        assert!(backend.wait(f4, 1_000_000).unwrap());
        backend.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        let _ = backend.retire(f4).unwrap();
        assert_eq!(backend.pooled_ib_count(), 0);
        assert_eq!(backend.quarantined_ibs.len(), 1);
        assert_eq!(backend.transport().live_bo_count(), 1);
        backend.transport_mut().unwrap().fail_method = None;
        let _ = backend.retire(f4).unwrap();
        assert_eq!(backend.quarantined_ibs.len(), 0);
        assert_eq!(backend.transport().live_bo_count(), 0);

        // 6. Phase 5 120Hz IB pool caps: 632 KiB & 1 MiB IBs pool & reuse, while 1 MiB + 4 KiB
        //    does NOT pool, and total pooled bytes cap strictly at 8 MiB!
        backend.transport_mut().unwrap().params_flags &= !params_flags::MEMORY_PRESSURE;
        assert!(!backend.has_memory_pressure().unwrap());
        let ib_632k = vec![0x7010_0001u32; (632 * 1024) / 4];
        let f632_1 = backend.submit_ibs(&[&ib_632k], None, 1_000_000).unwrap();
        assert!(backend.wait(f632_1, 1_000_000).unwrap());
        let _ = backend.retire(f632_1).unwrap();
        assert_eq!(backend.pooled_ib_count(), 1);
        let hits_before = backend.ib_pool_hits;
        let f632_2 = backend.submit_ibs(&[&ib_632k], None, 1_000_000).unwrap();
        assert_eq!(backend.ib_pool_hits, hits_before + 1);
        assert!(backend.wait(f632_2, 1_000_000).unwrap());
        let _ = backend.retire(f632_2).unwrap();
        backend.purge_ib_pool();

        // Exact 1 MiB boundary pools; 10 × 1 MiB in flight caps at 8 MiB on retire.
        let ib_1m = vec![0x7010_0001u32; (1024 * 1024) / 4];
        let mut last_1m = None;
        for _ in 0..10 {
            last_1m = Some(backend.submit_ibs(&[&ib_1m], None, 1_000_000).unwrap());
        }
        let f1m = last_1m.unwrap();
        assert!(backend.wait(f1m, 1_000_000).unwrap());
        let _ = backend.retire(f1m).unwrap();
        assert_eq!(backend.pooled_ib_bytes(), MAX_POOLED_IB_BYTES);
        assert_eq!(backend.pooled_ib_count(), 8);
        backend.purge_ib_pool();

        // MAX_SINGLE_POOLED_IB_BYTES + 4 KiB exceeds cap -> never enters pool.
        let ib_over = vec![0x7010_0001u32; ((MAX_SINGLE_POOLED_IB_BYTES as usize) + 4096) / 4];
        let f_over = backend.submit_ibs(&[&ib_over], None, 1_000_000).unwrap();
        assert!(backend.wait(f_over, 1_000_000).unwrap());
        let _ = backend.retire(f_over).unwrap();
        assert_eq!(backend.pooled_ib_count(), 0);
        assert_eq!(backend.transport().live_bo_count(), 0);

        // 7. Pre-validation rejects malformed 2nd IB BEFORE any kernel allocation (zero BO churn),
        //    and mid-submit rollback quarantine reclaims 1st uploaded IB if 2nd IB exhausts IOVA
        //    while BO_FREE fails!
        assert!(backend.submit_ibs(&[&ib_632k, &[]], None, 1_000_000).is_err());
        assert_eq!(backend.transport().live_bo_count(), 0);
        let mut tiny_tr = MockXnuTransport::default();
        tiny_tr.va_size_override = Some(1024 * 1024); // fits 1× 632K (1 MiB bucket), not 2×
        let mut tiny_be = XnuAdrenoBackend::new(tiny_tr, 1).unwrap();
        tiny_be.set_pm4_ring_enabled(false);
        tiny_be.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        assert!(tiny_be.submit_ibs(&[&ib_632k, &ib_632k], None, 1_000_000).is_err());
        assert_eq!(tiny_be.quarantined_ibs.len(), 2);
        assert_eq!(tiny_be.transport().live_bo_count(), 2);
        tiny_be.transport_mut().unwrap().fail_method = None;
        tiny_be.purge_ib_pool();
        assert_eq!(tiny_be.quarantined_ibs.len(), 0);
        assert_eq!(tiny_be.transport().live_bo_count(), 0);
    }

    #[test]
    fn phase5_import_ro_coherent_and_alias_class_fallback() {
        let mut tr = MockXnuTransport::default();
        tr.enforce_import_alias_class = true;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        assert!(backend.owned_is_coherent());

        #[repr(align(4096))]
        struct AlignedSurf([u8; 8192]);
        let mut surf_a = Box::new(AlignedSurf([0u8; 8192]));
        let mut surf_b = Box::new(AlignedSurf([0u8; 8192]));

        let mk_req = |ptr: *mut u8, gpu_access_mask: u32| ResourceAllocRequest {
            kind: ResourceKind::ExternalIoSurface as u16,
            size_bytes: 8192,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 32,
            height: 32,
            stride_bytes: 256,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask,
                capability_flags: 0,
            },
            external_handle: Some(ptr as u64),
        };

        // 1. Read-only imported IOSurface maps with `permissions = READ` and upgrades to
        //    OwnedCoherent (0 userspace cache cleans/invalidates) when IO coherence is active!
        let ro_a = backend.allocate_or_import(&mk_req(surf_a.0.as_mut_ptr(), map_perm::READ)).unwrap();
        assert_eq!(backend.transport().last_mapped_permissions, Some(map_perm::READ));
        assert_eq!(ro_a.visibility.gpu_access_mask, map_perm::READ);
        assert_eq!(ro_a.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        assert_eq!(
            ro_a.visibility.capability_flags
                & (visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                    | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU),
            0
        );
        backend.make_gpu_visible(ro_a.token).unwrap();
        backend.make_cpu_visible(ro_a.token).unwrap();
        assert_eq!(backend.cpu_clean_count, 0);
        assert_eq!(backend.cpu_invalidate_count, 0);

        // 2. While `ro_a` is live, an overlapping RW import hits aliasClass `kIOReturnBadArgument`
        //    and cleans up cleanly with ZERO leaked kernel BOs or IOVA!
        let live_before = backend.transport().live_bo_count();
        let iova_before = backend.free_iova_bytes();
        let err = backend
            .allocate_or_import(&mk_req(surf_a.0.as_mut_ptr(), map_perm::READ | map_perm::WRITE))
            .unwrap_err();
        assert!(matches!(
            err,
            XnuAdrenoError::IoKitError {
                method: method::BO_MAP,
                status,
            } if status == (0xe000_02c2u32 as i32)
        ));
        assert_eq!(backend.transport().live_bo_count(), live_before);
        assert_eq!(backend.free_iova_bytes(), iova_before);

        // 3. Releasing `ro_a` allows subsequent RW import of `surf_a` to succeed cleanly!
        backend.free_bo(ro_a.token).unwrap();
        let rw_a = backend
            .allocate_or_import(&mk_req(surf_a.0.as_mut_ptr(), map_perm::READ | map_perm::WRITE))
            .unwrap();
        assert_eq!(
            backend.transport().last_mapped_permissions,
            Some(map_perm::READ | map_perm::WRITE)
        );
        assert_eq!(rw_a.visibility.gpu_access_mask, map_perm::READ | map_perm::WRITE);
        assert_eq!(
            rw_a.visibility.coherency_mode,
            CoherencyMode::HostImportExplicitMaint as u32
        );

        // 4. While `rw_a` is live, an overlapping RO import hits aliasClass conflict and
        //    AUTOMATICALLY falls back to `BO_MAP(READ | WRITE)` with coherent RW flags!
        let ro_fallback = backend
            .allocate_or_import(&mk_req(surf_a.0.as_mut_ptr(), map_perm::READ))
            .unwrap();
        assert_eq!(
            backend.transport().last_mapped_permissions,
            Some(map_perm::READ | map_perm::WRITE)
        );
        assert_eq!(
            ro_fallback.visibility.gpu_access_mask,
            map_perm::READ | map_perm::WRITE
        );
        assert_eq!(
            ro_fallback.visibility.coherency_mode,
            CoherencyMode::HostImportExplicitMaint as u32
        );

        // 5. Non-coherent boot (`!OWNED_COHERENT`): RO import still maps `permissions = READ`,
        //    requires CPU clean before GPU read, and skips CPU invalidate after GPU!
        let mut tr_nc = MockXnuTransport::default();
        tr_nc.params_flags = params_flags::HOST_IMPORT;
        let mut backend_nc = XnuAdrenoBackend::new(tr_nc, 1).unwrap();
        let ro_nc = backend_nc
            .allocate_or_import(&mk_req(surf_b.0.as_mut_ptr(), map_perm::READ))
            .unwrap();
        assert_eq!(backend_nc.transport().last_mapped_permissions, Some(map_perm::READ));
        assert_eq!(ro_nc.visibility.gpu_access_mask, map_perm::READ);
        assert_ne!(
            ro_nc.visibility.capability_flags & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU,
            0
        );
        assert_eq!(
            ro_nc.visibility.capability_flags & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU,
            0
        );

        backend.free_bo(ro_fallback.token).unwrap();
        backend.free_bo(rw_a.token).unwrap();
        backend_nc.free_bo(ro_nc.token).unwrap();
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend_nc.transport().live_bo_count(), 0);
    }

    #[test]
    fn xnu_backend_method19_submit_manifest_seed_and_legacy() {
        #[repr(align(4096))]
        struct PageBuf([u8; 8192]);
        let mut surf1 = PageBuf([0u8; 8192]);
        let mut surf2 = PageBuf([0u8; 8192]);

        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_SEED;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        assert!(backend.manifest_submit_active());

        let mk_imp = |ptr: *mut u8| ResourceAllocRequest {
            kind: ResourceKind::ExternalIoSurface as u16,
            size_bytes: 8192,
            align_bytes: 4096,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 32,
            height: 64,
            stride_bytes: 128,
            layout: ImageLayout::Linear as u16,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask: map_perm::READ | map_perm::WRITE,
                capability_flags: 0,
            },
            external_handle: Some(ptr as u64),
        };
        let d1 = backend.allocate_or_import(&mk_imp(surf1.0.as_mut_ptr())).unwrap();
        let d2 = backend.allocate_or_import(&mk_imp(surf2.0.as_mut_ptr())).unwrap();
        let tag1 = (1u64 << 63) | (5u64 << 32) | 42u64;
        let tag2 = (1u64 << 63) | (1u64 << 32) | 99u64;
        let ib = [0x7010_0001u32, 0u32];

        // 1. Complete manifest with 24 B HasCpuTags + duplicate merge (write wins, matching tag kept).
        let f1 = backend
            .submit_ibs_with_manifest(
                &[&ib],
                &[
                    ScopedImportAccess { token: d1.token, is_write: false, cpu_tag: tag1 },
                    ScopedImportAccess { token: d1.token, is_write: true, cpu_tag: tag1 },
                    ScopedImportAccess { token: d2.token, is_write: false, cpu_tag: tag2 },
                ],
                None,
                5_000_000_000,
            )
            .unwrap();
        assert_eq!(f1.value, 1);
        assert_eq!(backend.manifest_submit_count, 1);
        assert_eq!(backend.transport().manifest_submit_calls, 1);
        let flags = backend.transport().last_manifest_flags;
        assert_ne!(flags & manifest_flags::HAS_MANIFEST, 0);
        assert_ne!(flags & manifest_flags::COMPLETE, 0);
        assert_ne!(flags & manifest_flags::HAS_CPU_TAGS, 0);
        assert_eq!(backend.transport().last_manifest_accesses.len(), 2);
        let a0 = backend.transport().last_manifest_accesses[0];
        let a1 = backend.transport().last_manifest_accesses[1];
        assert_eq!(a0.2, 2u32 | access_flags::READ | access_flags::WRITE);
        assert_eq!(a0.3, tag1);
        assert_eq!(a1.2, 2u32 | access_flags::READ);
        assert_eq!(a1.3, tag2);

        // 2. Conflicting cpu_tags on the same BO conservatively collapse to 0 (always clean).
        backend
            .submit_ibs_with_manifest(
                &[&ib],
                &[
                    ScopedImportAccess { token: d1.token, is_write: false, cpu_tag: tag1 },
                    ScopedImportAccess { token: d1.token, is_write: false, cpu_tag: tag1 + 1 },
                ],
                None,
                5_000_000_000,
            )
            .unwrap();
        assert_eq!(backend.transport().last_manifest_accesses[0].3, 0);

        // 3. Legacy M4.7 kernel (SUBMIT_MANIFEST without SUBMIT_MANIFEST_SEED): 16 B layout, HasCpuTags=0.
        let mut tr_leg = MockXnuTransport::default();
        tr_leg.params_flags |= params_flags::SUBMIT_MANIFEST;
        let mut b_leg = XnuAdrenoBackend::new(tr_leg, 1).unwrap();
        let dl = b_leg.allocate_or_import(&mk_imp(surf1.0.as_mut_ptr())).unwrap();
        b_leg
            .submit_ibs_with_manifest(
                &[&ib],
                &[ScopedImportAccess { token: dl.token, is_write: false, cpu_tag: tag1 }],
                None,
                5_000_000_000,
            )
            .unwrap();
        assert_eq!(b_leg.transport().last_manifest_flags & manifest_flags::HAS_CPU_TAGS, 0);
        assert_ne!(b_leg.transport().last_manifest_flags & manifest_flags::COMPLETE, 0);
        assert_eq!(b_leg.transport().last_manifest_accesses.len(), 1);
        assert_eq!(b_leg.transport().last_manifest_accesses[0].2, 2u32 | access_flags::READ);
        assert_eq!(b_leg.transport().last_manifest_accesses[0].3, 0);
    }

    #[test]
    fn xnu_backend_r21_status_page_zero_trap_and_fault_fallback() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::STATUS_PAGE | params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_SEED;
        tr.auto_retire_status_page = false;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        assert!(backend.status_page_active());
        assert_eq!(backend.transport().get_status_calls, 1); // initial GET_STATUS only

        // 1. poll_status() hits 0-trap status page fast path when fault_epoch & suspends unchanged.
        let st = backend.poll_status().unwrap();
        assert_eq!(st.faults, 0);
        assert_eq!(backend.transport().get_status_calls, 1);
        assert_eq!(backend.status_page_poll_hits, 1);

        // 2. Submit fence 1; while in-flight (global_retired=0, ring_retired=[0,0], IRQ_RETIRE set),
        //    non-blocking wait(timeout=0) returns Ok(false) in 0 traps!
        let ib = [0x7010_0001u32, 0u32];
        let f1 = backend.submit_ibs(&[&ib], None, 5_000_000_000).unwrap();
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, 1, 0, [0, 0], 0, 0);
        assert_eq!(backend.wait(f1, 0).unwrap(), false);
        assert_eq!(backend.transport().wait_fence_calls, 0);
        assert_eq!(backend.status_page_wait_hits, 1);

        // 3. Once kernel software-retires fence 1 (global_retired=1), blocking wait returns Ok(true)
        //    with 0 WAIT_FENCE traps and 0 GET_STATUS traps!
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, 1, 1, [1, 0], 0, 0);
        assert_eq!(backend.wait(f1, 5_000_000_000).unwrap(), true);
        assert_eq!(backend.transport().wait_fence_calls, 0);
        assert_eq!(backend.transport().get_status_calls, 1);
        assert_eq!(backend.status_page_wait_hits, 2);

        // 4. Simultaneous fault + suspend epoch bump forces fallback to real GET_STATUS,
        //    increments address_space_generation, AND synchronizes last_suspends so a subsequent
        //    0-trap fast-path poll_status() never returns a stale suspend count!
        backend.transport_mut().unwrap().faults = 1;
        backend.transport_mut().unwrap().suspends = 2;
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, 1, 1, [1, 0], 1, 2);
        assert!(matches!(
            backend.poll_status(),
            Err(XnuAdrenoError::GpuFault { faults_before: 0, faults_after: 1 })
        ));
        assert_eq!(backend.transport().get_status_calls, 2);
        assert_eq!(backend.address_space_generation(), 2);
        let st_after = backend.poll_status().unwrap();
        assert_eq!(st_after.faults, 1);
        assert_eq!(st_after.suspends, 2);
        assert_eq!(backend.transport().get_status_calls, 2);

        // 5. FLAG_POISONED forces fallback to GET_STATUS even when fault_epoch matches.
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_POISONED, 1, 1, [1, 0], 1, 2);
        backend.poll_status().unwrap();
        assert_eq!(backend.transport().get_status_calls, 3);
    }

    #[test]
    fn nm02_coherent_import_ro_manifest_filter_and_trunc_reason() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_SEED;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();

        #[repr(align(4096))]
        struct PageBuf([u8; 4096]);
        let mut pages: Vec<Box<PageBuf>> = (0..50).map(|_| Box::new(PageBuf([0u8; 4096]))).collect();

        // Import 45 strict RO IO-coherent surfaces (coherency_mode = OwnedCoherent, perm = READ)
        // + 2 RW non-coherent surfaces (`impw`). Previously all 47 went into the 40-slot manifest!
        let mut ro_tokens = Vec::new();
        for p in pages.iter_mut().take(45) {
            let req = ResourceAllocRequest {
                kind: native_metal_schema::ResourceKind::Texture2D as u16,
                size_bytes: 4096,
                align_bytes: 4096,
                layout: native_metal_schema::ImageLayout::Linear as u16,
                pixel_format: native_metal_schema::PixelFormat::Bgra8Unorm as u16,
                width: 32,
                height: 32,
                stride_bytes: 128,
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                    cpu_access_mask: 3,
                    gpu_access_mask: map_perm::READ,
                    capability_flags: 0,
                },
                external_handle: Some(p.0.as_mut_ptr() as u64),
            };
            let d = backend.allocate_or_import(&req).unwrap();
            assert_eq!(d.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
            assert_eq!(d.visibility.gpu_access_mask & map_perm::WRITE, 0);
            ro_tokens.push(d.token);
        }
        let mut rw_tokens = Vec::new();
        for p in pages.iter_mut().skip(45).take(2) {
            let req = ResourceAllocRequest {
                kind: native_metal_schema::ResourceKind::Texture2D as u16,
                size_bytes: 4096,
                align_bytes: 4096,
                layout: native_metal_schema::ImageLayout::Linear as u16,
                pixel_format: native_metal_schema::PixelFormat::Bgra8Unorm as u16,
                width: 32,
                height: 32,
                stride_bytes: 128,
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                    cpu_access_mask: 3,
                    gpu_access_mask: map_perm::READ | map_perm::WRITE,
                    capability_flags: 0,
                },
                external_handle: Some(p.0.as_mut_ptr() as u64),
            };
            let d = backend.allocate_or_import(&req).unwrap();
            assert_eq!(d.visibility.coherency_mode, CoherencyMode::HostImportExplicitMaint as u32);
            rw_tokens.push(d.token);
        }

        let ib = [0x7010_0001u32, 0u32];
        let tag_ro = (1u64 << 63) | 11u64;
        let tag_rw = (1u64 << 63) | 22u64;
        let mut accesses: Vec<ScopedImportAccess> = ro_tokens
            .iter()
            .map(|&t| ScopedImportAccess { token: t, is_write: false, cpu_tag: tag_ro })
            .collect();
        // rw_tokens[0] read-only access + rw_tokens[1] write access: BOTH must remain in manifest!
        accesses.push(ScopedImportAccess { token: rw_tokens[0], is_write: false, cpu_tag: tag_rw });
        accesses.push(ScopedImportAccess { token: rw_tokens[1], is_write: true, cpu_tag: tag_rw });

        let f = backend
            .submit_ibs_with_manifest(&[&ib], &accesses, None, 5_000_000_000)
            .unwrap();
        let flags = backend.transport().last_manifest_flags;
        assert_ne!(flags & manifest_flags::COMPLETE, 0, "45 coherent import ro + 2 impw must stay COMPLETE");
        assert_eq!(backend.transport().last_manifest_accesses.len(), 2);
        assert_eq!(backend.transport().last_manifest_accesses[0].2 & access_flags::WRITE, 0);
        assert_ne!(backend.transport().last_manifest_accesses[1].2 & access_flags::WRITE, 0);
        let _ = backend.retire(f).unwrap();

        // Overflowing with 42 real `impw` BOs sets kernel-canonical `REASON_TOO_MANY_ACCESSES` (1 << 4 = trunc)!
        let mut rw42: Vec<Box<PageBuf>> = (0..42).map(|_| Box::new(PageBuf([0u8; 4096]))).collect();
        let mut rw42_acc = Vec::new();
        for p in &mut rw42 {
            let req = ResourceAllocRequest {
                kind: native_metal_schema::ResourceKind::Texture2D as u16,
                size_bytes: 4096,
                align_bytes: 4096,
                layout: native_metal_schema::ImageLayout::Linear as u16,
                pixel_format: native_metal_schema::PixelFormat::Bgra8Unorm as u16,
                width: 32,
                height: 32,
                stride_bytes: 128,
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                    cpu_access_mask: 3,
                    gpu_access_mask: map_perm::READ | map_perm::WRITE,
                    capability_flags: 0,
                },
                external_handle: Some(p.0.as_mut_ptr() as u64),
            };
            let d = backend.allocate_or_import(&req).unwrap();
            rw42_acc.push(ScopedImportAccess { token: d.token, is_write: false, cpu_tag: tag_rw });
        }
        let f2 = backend
            .submit_ibs_with_manifest(&[&ib], &rw42_acc, None, 5_000_000_000)
            .unwrap();
        let flags2 = backend.transport().last_manifest_flags;
        assert_eq!(flags2 & manifest_flags::COMPLETE, 0);
        let reasons2 = (flags2 >> manifest_flags::REASON_SHIFT) & manifest_flags::REASON_MASK;
        assert_eq!(reasons2, manifest_flags::REASON_TOO_MANY_ACCESSES);
        assert_eq!(reasons2, 1 << 4);
        assert_eq!(backend.transport().last_manifest_accesses.len(), NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES);
        let _ = backend.retire(f2).unwrap();
    }

    #[test]
    fn nm02_ib2_intra_bo_packing_patching_and_fail_closed_validation() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_SEED;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();

        // IB1 contains 2 CP_INDIRECT_BUFFER calls to IB2 block A (10 dw) and 1 call to IB2 block B (12 dw).
        let ib1 = [
            0x7010_0001u32, 0u32,
            CP_INDIRECT_BUFFER_PKT7_HDR_3, 0u32, 0u32, 10u32, // patch 0 @ off 3
            CP_INDIRECT_BUFFER_PKT7_HDR_3, 0u32, 0u32, 10u32, // patch 1 @ off 7
            CP_INDIRECT_BUFFER_PKT7_HDR_3, 0u32, 0u32, 12u32, // patch 2 @ off 11
            0x7010_0001u32, 0u32,
        ];
        let mut ib2_words = Vec::new();
        for i in 0..10u32 { ib2_words.push(0xAA00_0000 | i); }
        for i in 0..12u32 { ib2_words.push(0xBB00_0000 | i); }
        let patches = [
            Ib2Patch { ib1_word_offset: 3, ib2_word_offset: 0, ib2_word_count: 10 },
            Ib2Patch { ib1_word_offset: 7, ib2_word_offset: 0, ib2_word_count: 10 },
            Ib2Patch { ib1_word_offset: 11, ib2_word_offset: 10, ib2_word_count: 12 },
        ];
        let seg = IbSubmitSegment {
            ib1_words: &ib1,
            ib2_words: &ib2_words,
            ib2_patches: &patches,
        };
        let f = backend
            .submit_ib_segments_with_manifest(&[seg], &[], None, 5_000_000_000)
            .unwrap();
        assert_eq!(backend.transport().last_submitted_buffers.len(), 1);
        let sb = backend.transport().last_submitted_buffers[0];
        assert_eq!(sb.bytes, (ib1.len() * 4) as u64, "ring submit bytes must be IB1 only");

        let bo = backend.transport().bo_bytes(sb.handle).unwrap();
        let read_u32 = |byte_off: usize| -> u32 {
            u32::from_le_bytes(bo[byte_off..byte_off + 4].try_into().unwrap())
        };
        let ib1_bytes = ib1.len() * 4; // 64 bytes -> block A starts at 64, block B starts at align64(64+40)=128
        let off_a = (ib1_bytes + 63) & !63;
        let off_b = (off_a + 10 * 4 + 63) & !63;
        let va_a = sb.iova + off_a as u64;
        let va_b = sb.iova + off_b as u64;
        // Both calls to block A must patch to exact va_a; call to block B must patch to va_b!
        assert_eq!(read_u32(3 * 4), va_a as u32);
        assert_eq!(read_u32(4 * 4), (va_a >> 32) as u32);
        assert_eq!(read_u32(7 * 4), va_a as u32);
        assert_eq!(read_u32(8 * 4), (va_a >> 32) as u32);
        assert_eq!(read_u32(11 * 4), va_b as u32);
        assert_eq!(read_u32(12 * 4), (va_b >> 32) as u32);
        assert_eq!(read_u32(off_a), 0xAA00_0000);
        assert_eq!(read_u32(off_a + 9 * 4), 0xAA00_0009);
        assert_eq!(read_u32(off_b), 0xBB00_0000);
        assert_eq!(read_u32(off_b + 11 * 4), 0xBB00_000B);
        let _ = backend.retire(f).unwrap();

        // Negative G2-2 tests: bad header, mismatched size, OOB offset must fail closed with zero leaks!
        let bad_size_patch = [Ib2Patch { ib1_word_offset: 3, ib2_word_offset: 0, ib2_word_count: 9 }];
        assert!(backend
            .submit_ib_segments_with_manifest(
                &[IbSubmitSegment { ib1_words: &ib1, ib2_words: &ib2_words, ib2_patches: &bad_size_patch }],
                &[],
                None,
                5_000_000_000,
            )
            .is_err());
        let bad_hdr_patch = [Ib2Patch { ib1_word_offset: 1, ib2_word_offset: 0, ib2_word_count: 10 }];
        assert!(backend
            .submit_ib_segments_with_manifest(
                &[IbSubmitSegment { ib1_words: &ib1, ib2_words: &ib2_words, ib2_patches: &bad_hdr_patch }],
                &[],
                None,
                5_000_000_000,
            )
            .is_err());
        let oob_patch = [Ib2Patch { ib1_word_offset: 14, ib2_word_offset: 0, ib2_word_count: 10 }];
        assert!(backend
            .submit_ib_segments_with_manifest(
                &[IbSubmitSegment { ib1_words: &ib1, ib2_words: &ib2_words, ib2_patches: &oob_patch }],
                &[],
                None,
                5_000_000_000,
            )
            .is_err());

        // Codex P2 #1: duplicate / overlapping IB1 patch destinations MUST be rejected!
        let dup_patches = [
            Ib2Patch { ib1_word_offset: 3, ib2_word_offset: 0, ib2_word_count: 10 },
            Ib2Patch { ib1_word_offset: 3, ib2_word_offset: 0, ib2_word_count: 10 },
        ];
        assert!(backend
            .submit_ib_segments_with_manifest(
                &[IbSubmitSegment { ib1_words: &ib1, ib2_words: &ib2_words, ib2_patches: &dup_patches }],
                &[],
                None,
                5_000_000_000,
            )
            .is_err());

        // OPT-NM1: CP_LOAD_STATE6_FRAG(SB6_FS_TEX, SS6_INDIRECT) + SP_PS_TEXMEMOBJ_BASE sharing
        // one 64B-aligned 16-dword descriptor tail block must patch to the exact same GPU IOVA.
        let state0_1tex: u32 = (1u32 << 22) | CP_LOAD_STATE6_FS_TEX_INDIRECT_VAL;
        let ib1_tex = [
            CP_LOAD_STATE6_FRAG_PKT7_HDR_3, state0_1tex, 0u32, 0u32, // patch @ off 2
            SP_PS_TEXMEMOBJ_BASE_PKT4_HDR_2, 0u32, 0u32,             // patch @ off 5
            0x7010_0001u32, 0u32,
        ];
        let mut tex_desc = vec![0u32; 16];
        for i in 0..16u32 { tex_desc[i as usize] = 0xCC00_0000 | i; }
        let tex_patches = [
            Ib2Patch { ib1_word_offset: 2, ib2_word_offset: 0, ib2_word_count: 16 },
            Ib2Patch { ib1_word_offset: 5, ib2_word_offset: 0, ib2_word_count: 16 },
        ];
        let f2 = backend
            .submit_ib_segments_with_manifest(
                &[IbSubmitSegment { ib1_words: &ib1_tex, ib2_words: &tex_desc, ib2_patches: &tex_patches }],
                &[],
                None,
                5_000_000_000,
            )
            .unwrap();
        let sb2 = backend.transport().last_submitted_buffers[0];
        let bo2 = backend.transport().bo_bytes(sb2.handle).unwrap();
        let read_u32_2 = |byte_off: usize| -> u32 {
            u32::from_le_bytes(bo2[byte_off..byte_off + 4].try_into().unwrap())
        };
        let off_desc = (ib1_tex.len() * 4 + 63) & !63;
        let va_desc = sb2.iova + off_desc as u64;
        assert_eq!(read_u32_2(2 * 4), va_desc as u32);
        assert_eq!(read_u32_2(3 * 4), (va_desc >> 32) as u32);
        assert_eq!(read_u32_2(5 * 4), va_desc as u32);
        assert_eq!(read_u32_2(6 * 4), (va_desc >> 32) as u32);
        assert_eq!(read_u32_2(off_desc), 0xCC00_0000);
        assert_eq!(read_u32_2(off_desc + 15 * 4), 0xCC00_000F);
        let _ = backend.retire(f2).unwrap();
    }

    #[test]
    fn nm02_status_page_proactive_ib_retire_and_pow2_pool_eviction() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::STATUS_PAGE | params_flags::SUBMIT_MANIFEST;
        tr.auto_retire_status_page = false;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        backend.set_pm4_ring_enabled(false);
        let iova_start = backend.free_iova_bytes();

        // 1. Submit an 18 KiB IB -> buckets to 32 KiB. While still in-flight (global_retired=0),
        //    a second 24 KiB IB cannot reuse it yet (miss #2).
        let ib_18k = vec![0x7010_0001u32; (18 * 1024) / 4];
        let ib_24k = vec![0x7010_0001u32; (24 * 1024) / 4];
        let _f1 = backend.submit_ibs(&[&ib_18k], None, 1_000_000).unwrap();
        let _f2 = backend.submit_ibs(&[&ib_24k], None, 1_000_000).unwrap();
        assert_eq!(backend.pending_ib_count(), 2);
        assert_eq!(backend.ib_pool_misses, 2);

        // 2. G4-1: Kernel retires fence 1 on status page -> next 28 KiB submit proactively retires
        //    fence 1 in 0 traps and hits the 32 KiB bucket with ZERO new BO_ALLOC!
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, 2, 1, [1, 0], 0, 0);
        let ib_28k = vec![0x7010_0001u32; (28 * 1024) / 4];
        let _f3 = backend.submit_ibs(&[&ib_28k], None, 1_000_000).unwrap();
        assert_eq!(backend.ib_pool_hits, 1);
        assert_eq!(backend.ib_pool_misses, 2);
        assert_eq!(backend.pending_ib_count(), 2); // f2 & f3 in flight

        // 3. G4-1 safety: poisoned status page MUST NOT retire pending IBs!
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_POISONED, 3, 3, [3, 0], 0, 0);
        let _f4 = backend.submit_ibs(&[&ib_18k], None, 1_000_000).unwrap();
        assert_eq!(backend.pending_ib_count(), 3); // f2, f3, f4 all retained safely

        // 4. Restore healthy status page and test G4-2 oldest-evict + exact IOVA reclamation!
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, 4, 4, [4, 0], 0, 0);
        // Submit a 1 MiB IB (proactively retires f2, f3, f4 -> 3x 32K in pool).
        let ib_1m = vec![0x7010_0001u32; (1024 * 1024) / 4];
        let mut last = None;
        for _ in 0..9 {
            last = Some(backend.submit_ibs(&[&ib_1m], None, 1_000_000).unwrap());
        }
        let fl = last.unwrap();
        let _ = backend.retire(fl).unwrap();
        assert!(backend.pooled_ib_bytes() <= MAX_POOLED_IB_BYTES);
        assert!(backend.pooled_ib_count() <= MAX_POOLED_IB_BOS);
        backend.purge_ib_pool();
        assert_eq!(backend.pooled_ib_count(), 0);
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.free_iova_bytes(), iova_start);
    }

    #[test]
    fn nm04a_pm4_ring_arena_wrap_rollback_status_retire_and_fault_purge() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::STATUS_PAGE | params_flags::SUBMIT_MANIFEST;
        tr.auto_retire_status_page = false;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        let iova_start = backend.free_iova_bytes();

        // 1. Multi-segment IB1 + IB2 submit packs contiguously into the single 4 MiB ring BO
        //    with ZERO per-submit BO_ALLOC/BO_MAP/BO_FREE!
        let ib1_a = [CP_INDIRECT_BUFFER_PKT7_HDR_3, 0u32, 0u32, 16u32];
        let ib2_a = [0xDEAD_BEEFu32; 16];
        let patches_a = [Ib2Patch { ib1_word_offset: 1, ib2_word_offset: 0, ib2_word_count: 16 }];
        let ib1_b = [0x7010_0001u32, 0x1234_5678u32];
        let f1 = backend
            .submit_ib_segments_with_manifest(
                &[
                    IbSubmitSegment { ib1_words: &ib1_a, ib2_words: &ib2_a, ib2_patches: &patches_a },
                    IbSubmitSegment { ib1_words: &ib1_b, ib2_words: &[], ib2_patches: &[] },
                ],
                &[],
                None,
                5_000_000_000,
            )
            .unwrap();
        assert!(backend.pm4_ring_active());
        assert_eq!(backend.pm4_ring_in_flight_count(), 1);
        assert_eq!(backend.ib_pool_misses, 0);
        assert_eq!(backend.transport().live_bo_count(), 1, "only the persistent 4 MiB ring BO");
        assert_eq!(backend.transport().last_submitted_buffers.len(), 2);
        let sb0 = backend.transport().last_submitted_buffers[0];
        let sb1 = backend.transport().last_submitted_buffers[1];
        assert_eq!(sb0.handle, sb1.handle, "all segments share the single ring handle");
        assert_eq!(sb0.iova & 63, 0);
        assert_eq!(sb1.iova & 63, 0);
        assert!(sb1.iova > sb0.iova);
        // Verify IB2 patch VA inside the ring BO matches exact sub-offset!
        let ring_bytes = backend.transport().bo_bytes(sb0.handle).unwrap();
        let ib2_off = (ib1_a.len() * 4 + 63) & !63;
        let expected_ib2_va = sb0.iova + ib2_off as u64;
        let patched_lo = u32::from_le_bytes(ring_bytes[4..8].try_into().unwrap());
        let patched_hi = u32::from_le_bytes(ring_bytes[8..12].try_into().unwrap());
        assert_eq!((u64::from(patched_hi) << 32) | u64::from(patched_lo), expected_ib2_va);
        assert_eq!(
            u32::from_le_bytes(ring_bytes[ib2_off..ib2_off + 4].try_into().unwrap()),
            0xDEAD_BEEF
        );

        // 2. Submit failure rolls back ONLY the unsubmitted tail, preserving f1 in flight!
        let tail_before_fail = backend.pm4_ring.as_ref().unwrap().tail;
        backend.transport_mut().unwrap().fail_method = Some(method::SUBMIT);
        assert!(backend.submit_ibs(&[&ib1_b], None, 1_000_000).is_err());
        backend.transport_mut().unwrap().fail_method = None;
        assert_eq!(backend.pm4_ring.as_ref().unwrap().tail, tail_before_fail);
        assert_eq!(backend.pm4_ring_in_flight_count(), 1);

        // 3. Submit large 768 KiB IBs to exercise strict `< head` wraparound & fallback when full!
        //    f1 (~192B) + 5 × 768 KiB = 3840 KiB <= 4096 KiB; 6th 768 KiB exceeds remaining space!
        let ib_768k = vec![0x7010_0001u32; (768 * 1024) / 4];
        let f2 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        let f3 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        let f4 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        let f5 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        let f6 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        assert_eq!(backend.pm4_ring_in_flight_count(), 6);
        // Next 768 KiB exceeds remaining space (< head) -> gracefully falls back to IB pool!
        let f7 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        assert_eq!(backend.ib_pool_misses, 1, "full ring falls back cleanly to IB pool");

        // 4. Poisoned status page MUST NOT retire ring spans!
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_POISONED, f7.value as u32, f7.value as u32, [f7.value as u32, 0], 0, 0);
        let f8 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        assert_eq!(backend.pm4_ring_in_flight_count(), 6, "poisoned status page must never retire");
        assert_eq!(backend.ib_pool_misses, 2);

        // 5. Healthy status page retires f1..f5 in 0 traps -> wraparound space opens at offset 0!
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, f8.value as u32, f5.value as u32, [f5.value as u32, 0], 0, 0);
        let f9 = backend.submit_ibs(&[&ib_768k], None, 1_000_000).unwrap();
        assert_eq!(backend.ib_pool_misses, 2, "retired ring wraps to offset 0 with 0 pool misses");
        assert_eq!(backend.pm4_ring_in_flight_count(), 2, "f6 + wrapped f9 in flight");
        let _ = (f1, f2, f3, f4, f6, f9);

        // 6. GPU fault purges ring + IB pool cleanly and reclaims 100% IOVA!
        backend.transport_mut().unwrap().faults += 1;
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_POISONED, f9.value as u32, f5.value as u32, [f5.value as u32, 0], 1, 0);
        assert!(backend.poll_status().is_err());
        assert!(!backend.pm4_ring_active());
        let _ = backend.retire(f9).unwrap();
        assert_eq!(backend.pooled_ib_count(), 0);
        assert_eq!(backend.transport().live_bo_count(), 0);
        assert_eq!(backend.free_iova_bytes(), iova_start);
    }

    #[test]
    fn nm04a_reset_ubwc_flag_plane_reinits_flags_to_0xff() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Texture2D as u16,
            size_bytes: 256 * 256 * 4 + 16384,
            align_bytes: 4096,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            layout: native_metal_schema::ImageLayout::Ubwc4 as u16,
            width: 256,
            height: 256,
            stride_bytes: 256 * 4,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        };
        let bo = backend.allocate_or_import(&req).unwrap();
        let (ptr, len) = backend.bo_cpu_ptr(bo.token).unwrap();
        assert!(len >= 4096);
        // Corrupt flag plane bytes to 0x11 to simulate previous GPU UBWC compressed writes.
        unsafe {
            core::ptr::write_bytes(ptr, 0x11, 4096);
        }
        backend
            .reset_ubwc_flag_plane(bo.token, 256, 256, PixelFormat::Bgra8Unorm as u16, 1, 256 * 4)
            .unwrap();
        let first_flag = unsafe { *ptr };
        let last_flag = unsafe { *ptr.add(4095) };
        assert_eq!(
            first_flag,
            metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE,
            "UBWC4 flag plane must reset to 0x1F uncompressed sentinel"
        );
        assert_eq!(last_flag, metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE);
        backend.free_bo(bo.token).unwrap();
    }

    /// A recycled UBWC4 texture must look exactly like a freshly allocated one (flag plane 0xFF,
    /// compressed pixel area zeroed), so the previous owner's compressed stream is never decoded as
    /// raw pixels by the new owner.
    #[test]
    fn reset_ubwc_flag_plane_zeroes_pixel_area_like_fresh_bo() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Texture2D as u16,
            size_bytes: 256 * 256 * 4 + 16384,
            align_bytes: 4096,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            layout: native_metal_schema::ImageLayout::Ubwc4 as u16,
            width: 256,
            height: 256,
            stride_bytes: 256 * 4,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        };
        let bo = backend.allocate_or_import(&req).unwrap();
        let (ptr, len) = backend.bo_cpu_ptr(bo.token).unwrap();
        let u = metal_plan::compute_ubwc4_layout(256, 256, PixelFormat::Bgra8Unorm as u16, 1, 1, 1)
            .unwrap();
        let total = (u.total_bo_bytes as usize).min(len);
        let flag_len = (u.flag_total_bytes as usize).min(total);
        assert!(flag_len > 0 && total > flag_len);
        unsafe {
            core::ptr::write_bytes(ptr, 0x5A, total);
        }
        backend
            .reset_ubwc_flag_plane(bo.token, 256, 256, PixelFormat::Bgra8Unorm as u16, 1, 256 * 4)
            .unwrap();
        let bytes = unsafe { core::slice::from_raw_parts(ptr, total) };
        assert!(
            bytes[..flag_len]
                .iter()
                .all(|&b| b == metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE),
            "flag plane must be 0x1F"
        );
        assert!(
            bytes[flag_len..].iter().all(|&b| b == 0),
            "compressed pixel area must be zeroed like a fresh owned BO"
        );
        backend.free_bo(bo.token).unwrap();
    }

    #[test]
    fn init_ubwc_flag_plane_at_offset_sets_only_subrange_flags() {
        let mut backend = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let u = metal_plan::compute_ubwc4_layout(256, 256, PixelFormat::Bgra8Unorm as u16, 1, 1, 1)
            .unwrap();
        let offset = 64 * 1024u64;
        let heap_size = offset + u.total_bo_bytes + 4096;
        let req = ResourceAllocRequest {
            kind: ResourceKind::Heap as u16,
            size_bytes: heap_size,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: 0,
            width: 0,
            height: 0,
            stride_bytes: 0,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        };
        let bo = backend.allocate_or_import(&req).unwrap();
        let (ptr, len) = backend.bo_cpu_ptr(bo.token).unwrap();
        assert!(len >= heap_size as usize);
        unsafe {
            core::ptr::write_bytes(ptr, 0x3C, heap_size as usize);
        }
        backend
            .init_ubwc_flag_plane_at_offset(
                bo.token,
                offset,
                u.total_bo_bytes,
                256,
                256,
                PixelFormat::Bgra8Unorm as u16,
                1,
                u.pixel_pitch,
            )
            .unwrap();
        let bytes = unsafe { core::slice::from_raw_parts(ptr, heap_size as usize) };
        let off = offset as usize;
        let flag_len = u.flag_total_bytes as usize;
        assert!(bytes[..off].iter().all(|&b| b == 0x3C), "bytes before slice untouched");
        assert!(
            bytes[off..off + flag_len]
                .iter()
                .all(|&b| b == metal_plan::ADRENO740_UBWC_UNCOMPRESSED_BYTE),
            "subrange UBWC flag plane must be 0x1F"
        );
        assert!(
            bytes[off + flag_len..].iter().all(|&b| b == 0x3C),
            "pixel payload and bytes after slice untouched"
        );
        backend.free_bo(bo.token).unwrap();
    }

    /// Imports `n` written (non-coherent) host surfaces and returns their manifest accesses.
    fn import_written_surfaces(
        backend: &mut XnuAdrenoBackend<MockXnuTransport>,
        pages: &mut [Box<[u8; 8192]>],
        n: usize,
    ) -> Vec<ScopedImportAccess> {
        let mut out = Vec::new();
        for p in pages.iter_mut().take(n) {
            let base = (p.as_mut_ptr() as u64 + 4095) & !4095;
            let req = ResourceAllocRequest {
                kind: ResourceKind::Texture2D as u16,
                size_bytes: 4096,
                align_bytes: 4096,
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::Bgra8Unorm as u16,
                width: 32,
                height: 32,
                stride_bytes: 128,
                visibility: NmVisibilityContract {
                    coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                    cpu_access_mask: 3,
                    gpu_access_mask: map_perm::READ | map_perm::WRITE,
                    capability_flags: 0,
                },
                external_handle: Some(base),
            };
            let d = backend.allocate_or_import(&req).unwrap();
            out.push(ScopedImportAccess { token: d.token, is_write: false, cpu_tag: (1u64 << 63) | 9 });
        }
        out
    }

    #[test]
    fn method21_flex_manifest_carries_up_to_160_accesses_and_falls_back_to_method19() {
        let nop = [0x7010_0001u32, 0u32];
        let mut pages: Vec<Box<[u8; 8192]>> = (0..170).map(|_| Box::new([0u8; 8192])).collect();
        let flex_flags =
            params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_SEED | params_flags::SUBMIT_MANIFEST_FLEX;

        // 1. 120 written imports: one Method 21 call carries all of them, complete, in 48 + 24 * 121 bytes.
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= flex_flags;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        let acc = import_written_surfaces(&mut backend, &mut pages, 170);
        backend.submit_ibs_with_manifest(&[&nop], &acc[..120], None, 5_000_000_000).unwrap();
        let t = backend.transport();
        assert_eq!((t.manifest_flex_submit_calls, t.manifest_submit_calls), (1, 0));
        assert_eq!(t.last_manifest_accesses.len(), 120);
        assert_ne!(t.last_manifest_flags & manifest_flags::COMPLETE, 0);
        assert_ne!(t.last_manifest_flags & manifest_flags::HAS_CPU_TAGS, 0);
        assert_eq!(t.last_manifest_accesses[0].3, (1u64 << 63) | 9, "cpu_tag carried");
        assert_eq!(t.last_flex_wire_bytes, 48 + 24 * 121);
        assert_eq!(backend.manifest_flex_submit_count, 1);

        // 2. More than 160: the first 160 go, marked incomplete with the truncation reason.
        backend.submit_ibs_with_manifest(&[&nop], &acc, None, 5_000_000_000).unwrap();
        let t = backend.transport();
        assert_eq!(t.last_manifest_accesses.len(), NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES);
        assert_eq!(t.last_manifest_flags & manifest_flags::COMPLETE, 0);
        assert_eq!(
            (t.last_manifest_flags >> manifest_flags::REASON_SHIFT) & manifest_flags::REASON_MASK,
            manifest_flags::REASON_TOO_MANY_ACCESSES
        );

        // 3. More than 32 IBs do not fit Method 21: Method 19 carries the submission.
        let segs: Vec<&[u32]> = (0..33).map(|_| &nop[..]).collect();
        backend.submit_ibs_with_manifest(&segs, &acc[..8], None, 5_000_000_000).unwrap();
        assert_eq!(backend.transport().manifest_submit_calls, 1);
        assert_eq!(backend.transport().manifest_flex_submit_calls, 2);

        // 4. A kernel without the capability gets Method 19 (40 accesses, truncated).
        let mut tr19 = MockXnuTransport::default();
        tr19.params_flags |= params_flags::SUBMIT_MANIFEST | params_flags::SUBMIT_MANIFEST_SEED;
        let mut b19 = XnuAdrenoBackend::new(tr19, 1).unwrap();
        let mut pages19: Vec<Box<[u8; 8192]>> = (0..120).map(|_| Box::new([0u8; 8192])).collect();
        let acc19 = import_written_surfaces(&mut b19, &mut pages19, 120);
        b19.submit_ibs_with_manifest(&[&nop], &acc19, None, 5_000_000_000).unwrap();
        let t = b19.transport();
        assert_eq!((t.manifest_flex_submit_calls, t.manifest_submit_calls), (0, 1));
        assert_eq!(t.last_manifest_accesses.len(), NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES);
        assert_eq!(t.last_manifest_flags & manifest_flags::COMPLETE, 0);

        // 5. A kernel that advertises Method 21 but refuses it: this and every later submission use
        //    Method 19, and Method 21 is not tried again.
        let mut trr = MockXnuTransport::default();
        trr.params_flags |= flex_flags;
        trr.reject_manifest_flex = true;
        let mut br = XnuAdrenoBackend::new(trr, 1).unwrap();
        let mut pagesr: Vec<Box<[u8; 8192]>> = (0..8).map(|_| Box::new([0u8; 8192])).collect();
        let accr = import_written_surfaces(&mut br, &mut pagesr, 8);
        br.submit_ibs_with_manifest(&[&nop], &accr, None, 5_000_000_000).unwrap();
        br.submit_ibs_with_manifest(&[&nop], &accr, None, 5_000_000_000).unwrap();
        let t = br.transport();
        assert_eq!(t.manifest_flex_attempts, 1, "refused once, then not tried again");
        assert_eq!((t.manifest_flex_submit_calls, t.manifest_submit_calls), (0, 2));
        assert_ne!(t.last_manifest_flags & manifest_flags::COMPLETE, 0);
        assert_eq!(br.manifest_flex_submit_count, 0);
    }

    #[test]
    fn r5_adaptive_pm4_ring_promotes_and_sweeps_idle_pools() {
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::STATUS_PAGE | params_flags::SUBMIT_MANIFEST;
        tr.auto_retire_status_page = false;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        backend.pm4_ring_initial_bytes = PM4_RING_INITIAL_BYTES_CLIENT;
        backend.max_pooled_ib_bytes = 2 * 1024 * 1024;
        backend.is_ws_process = false;

        // 1. Small submit allocates compact 256 KiB ring BO (not 4 MiB).
        let small_ib = [0x7010_0001u32; 64];
        let f1 = backend.submit_ibs(&[&small_ib], None, 1_000_000).unwrap();
        assert!(backend.pm4_ring_active());
        assert_eq!(backend.pm4_ring_size_bytes(), PM4_RING_INITIAL_BYTES_CLIENT);
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, f1.value as u32, f1.value as u32, [f1.value as u32, 0], 0, 0);
        backend.retire_pm4_ring_from_status_page();
        assert_eq!(backend.pm4_ring_in_flight_count(), 0);

        // 2. Large (>128 KiB) submit promotes idle compact ring smoothly to 4 MiB.
        let big_ib = vec![0x7010_0001u32; (192 * 1024) / 4];
        let f2 = backend.submit_ibs(&[&big_ib], None, 1_000_000).unwrap();
        assert_eq!(backend.pm4_ring_size_bytes(), PM4_RING_BYTES);
        backend
            .transport_mut().unwrap()
            .publish_mock_status_page(status_page::FLAG_IRQ_RETIRE, f2.value as u32, f2.value as u32, [f2.value as u32, 0], 0, 0);

        // 3. Idle sweep reclaims non-WS ring and resets promotion back to compact 256 KiB.
        let freed = backend.sweep_idle_pools(Duration::ZERO);
        assert!(freed >= 1);
        assert!(!backend.pm4_ring_active());
        assert_eq!(backend.transport().live_bo_count(), 0);

        let f3 = backend.submit_ibs(&[&small_ib], None, 1_000_000).unwrap();
        assert_eq!(backend.pm4_ring_size_bytes(), PM4_RING_INITIAL_BYTES_CLIENT);
        let _ = f3;
    }
    #[test]
    fn r5_client_iosurface_rw_coherent_and_uncached_fallback() {
        assert!(XnuAdrenoBackend::<MockXnuTransport>::is_compositor_exe_name("WindowServer"));
        assert!(XnuAdrenoBackend::<MockXnuTransport>::is_compositor_exe_name("backboardd"));
        assert!(!XnuAdrenoBackend::<MockXnuTransport>::is_compositor_exe_name("java"));
        assert!(XnuAdrenoBackend::<MockXnuTransport>::parse_coherent_iosurface_env(None));
        assert!(XnuAdrenoBackend::<MockXnuTransport>::parse_coherent_iosurface_env(Some("1")));
        assert!(!XnuAdrenoBackend::<MockXnuTransport>::parse_coherent_iosurface_env(Some("0")));
        assert!(!XnuAdrenoBackend::<MockXnuTransport>::parse_coherent_iosurface_env(Some("false")));

        #[repr(align(4096))]
        struct AlignedSurf([u8; 8192]);
        let mut surf = Box::new(AlignedSurf([0u8; 8192]));
        let mk_req = |ptr: *mut u8| ResourceAllocRequest {
            kind: ResourceKind::ExternalIoSurface as u16,
            size_bytes: 8192,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 32,
            height: 32,
            stride_bytes: 256,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask: map_perm::READ | map_perm::WRITE,
                capability_flags: 0,
            },
            external_handle: Some(ptr as u64),
        };

        // 1. With IMPORT_RW_COHERENT advertised, client ExternalIoSurface RW upgrades to WB-IS OwnedCoherent.
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::IMPORT_RW_COHERENT | params_flags::SUBMIT_MANIFEST;
        let mut backend = XnuAdrenoBackend::new(tr, 1).unwrap();
        assert!(backend.import_rw_coherent_supported());
        let desc = backend.allocate_or_import(&mk_req(surf.0.as_mut_ptr())).unwrap();
        assert_eq!(desc.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        assert_eq!(
            desc.visibility.capability_flags
                & (visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                    | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU),
            0
        );
        assert_ne!(desc.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED, 0);
        assert_ne!(desc.visibility.capability_flags & visibility_flags::GMEM_APPROVED_BY_BACKEND, 0);
        assert_eq!(backend.transport().last_mapped_writeback, Some(1));
        assert_eq!(backend.transport().last_mapped_shareability, Some(map_perm::SHARE_INNER));
        backend.make_gpu_visible(desc.token).unwrap();
        backend.make_cpu_visible(desc.token).unwrap();
        assert_eq!(backend.cpu_clean_count, 0);
        assert_eq!(backend.cpu_invalidate_count, 0);

        // 2. If kernel rejects WB-IS (e.g. owner_uncached_ WC surface / render_server / boot-arg=0),
        //    cleanly falls back to non-coherent writeback=0, shareability=SHARE_OUTER + HostImportExplicitMaint.
        let mut tr2 = MockXnuTransport::default();
        tr2.params_flags |= params_flags::IMPORT_RW_COHERENT;
        tr2.reject_rw_coherent_map = true;
        let mut backend2 = XnuAdrenoBackend::new(tr2, 1).unwrap();
        let desc2 = backend2.allocate_or_import(&mk_req(surf.0.as_mut_ptr())).unwrap();
        assert_eq!(desc2.visibility.coherency_mode, CoherencyMode::HostImportExplicitMaint as u32);
        assert_ne!(desc2.visibility.capability_flags & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU, 0);
        assert_ne!(desc2.visibility.capability_flags & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU, 0);
        assert_eq!(backend2.transport().last_mapped_writeback, Some(0));
        assert_eq!(backend2.transport().last_mapped_shareability, Some(map_perm::SHARE_OUTER));

        // 3. Without IMPORT_RW_COHERENT (WindowServer or older kernel), stays non-coherent without retry.
        let tr3 = MockXnuTransport::default();
        assert_eq!(tr3.params_flags & params_flags::IMPORT_RW_COHERENT, 0);
        let mut backend3 = XnuAdrenoBackend::new(tr3, 1).unwrap();
        assert!(!backend3.import_rw_coherent_supported());
        let desc3 = backend3.allocate_or_import(&mk_req(surf.0.as_mut_ptr())).unwrap();
        assert_eq!(desc3.visibility.coherency_mode, CoherencyMode::HostImportExplicitMaint as u32);
        assert_eq!(backend3.transport().last_mapped_writeback, Some(0));
        assert_eq!(backend3.transport().last_mapped_shareability, Some(map_perm::SHARE_OUTER));
    }

    #[test]
    fn r6_wc_uncached_import_probe_skips_maint_and_cached_fallback_preserves_maint() {
        #[repr(align(4096))]
        struct PageAligned([u8; 8192]);
        let mut surf = PageAligned([0u8; 8192]);
        let mk_req = |ptr: *mut u8| ResourceAllocRequest {
            kind: ResourceKind::ExternalIoSurface as u16,
            size_bytes: 8192,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::Bgra8Unorm as u16,
            width: 32,
            height: 64,
            stride_bytes: 128,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask: map_perm::READ | map_perm::WRITE,
                capability_flags: 0,
            },
            external_handle: Some(ptr as u64),
        };

        let mut tr_wc = MockXnuTransport::default();
        tr_wc.params_flags |= params_flags::IMPORT_RW_COHERENT | params_flags::IMPORT_UNCACHED_PROBE;
        tr_wc.mock_import_is_uncached = true;
        let mut bk_wc = XnuAdrenoBackend::new(tr_wc, 1).unwrap();
        assert!(bk_wc.import_uncached_probe_supported());
        let d_wc = bk_wc.allocate_or_import(&mk_req(surf.0.as_mut_ptr())).unwrap();
        assert_eq!(d_wc.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        assert_eq!(
            d_wc.visibility.capability_flags
                & (visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                    | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU),
            0
        );
        assert_ne!(d_wc.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED, 0);
        assert_eq!(bk_wc.transport().last_mapped_writeback, Some(0));
        assert_eq!(bk_wc.transport().last_mapped_shareability, Some(map_perm::SHARE_OUTER));
        assert_eq!(bk_wc.transport().last_mapped_reserved, Some(map_flag::REQUIRE_UNCACHED));
        bk_wc.make_gpu_visible_range(d_wc.token, 0, 8192).unwrap();
        assert_eq!(bk_wc.cpu_clean_count, 0);

        let mut tr_cached = MockXnuTransport::default();
        tr_cached.params_flags |= params_flags::IMPORT_RW_COHERENT | params_flags::IMPORT_UNCACHED_PROBE;
        tr_cached.reject_rw_coherent_map = true;
        tr_cached.mock_import_is_uncached = false;
        let mut bk_cached = XnuAdrenoBackend::new(tr_cached, 1).unwrap();
        let d_cached = bk_cached.allocate_or_import(&mk_req(surf.0.as_mut_ptr())).unwrap();
        assert_eq!(d_cached.visibility.coherency_mode, CoherencyMode::HostImportExplicitMaint as u32);
        assert_ne!(d_cached.visibility.capability_flags & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU, 0);
        assert_ne!(d_cached.visibility.capability_flags & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU, 0);
        assert_eq!(bk_cached.transport().last_mapped_reserved, Some(0));
        bk_cached.make_gpu_visible_range(d_cached.token, 0, 8192).unwrap();
        assert_eq!(bk_cached.cpu_clean_count, 1);

        let mut tr_ws = MockXnuTransport::default();
        tr_ws.params_flags |= params_flags::IMPORT_UNCACHED_PROBE;
        tr_ws.mock_import_is_uncached = true;
        let mut bk_ws = XnuAdrenoBackend::new(tr_ws, 1).unwrap();
        assert!(!bk_ws.import_rw_coherent_supported());
        let d_ws = bk_ws.allocate_or_import(&mk_req(surf.0.as_mut_ptr())).unwrap();
        assert_eq!(d_ws.visibility.coherency_mode, CoherencyMode::OwnedCoherent as u32);
        assert_eq!(
            d_ws.visibility.capability_flags
                & (visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                    | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU),
            0
        );
        assert_eq!(bk_ws.transport().last_mapped_writeback, Some(0));
        assert_eq!(bk_ws.transport().last_mapped_shareability, Some(map_perm::SHARE_OUTER));
        assert_eq!(bk_ws.transport().last_mapped_reserved, Some(map_flag::REQUIRE_UNCACHED));
    }

    #[test]
    fn iova_allocator_falls_back_from_preferred_alignment_when_fragmented() {
        const PAGE: u64 = 4096;
        const ALIGN_64K: u64 = 64 << 10;
        const ALIGN_2M: u64 = 2 << 20;

        // 1) Fragment a 3 MiB aperture [0x0, 0x30_0000) by pinning 64 KiB at 0x0 so the single
        //    remaining hole is [0x1_0000, 0x30_0000) (3 MiB - 64 KiB): no 2 MiB-aligned 2 MiB slot
        //    fits, so 2 MiB alloc falls back to a 64 KiB-aligned slot at 0x1_0000.
        let mut alloc = IovaAllocator::new(0x0, 3 << 20).unwrap();
        let pin0 = alloc.alloc(ALIGN_64K, PAGE).unwrap();
        assert_eq!(pin0, 0x0);
        let va_2m_64k = alloc.alloc(ALIGN_2M, PAGE).unwrap();
        assert_eq!(va_2m_64k, ALIGN_64K);
        assert_eq!(va_2m_64k % ALIGN_64K, 0);

        // 2) Fragment a 2 MiB + 4 KiB aperture by pinning 4 KiB at 0x0 so only [0x1000, 0x20_1000)
        //    remains (exact 2 MiB hole, only 4 KiB aligned). 2 MiB alloc must fall back to 4 KiB
        //    instead of returning VaSpaceExhausted!
        let mut alloc2 = IovaAllocator::new(0x0, ALIGN_2M + PAGE).unwrap();
        let p = alloc2.alloc(PAGE, PAGE).unwrap();
        assert_eq!(p, 0x0);
        let va_2m_4k = alloc2.alloc(ALIGN_2M, PAGE).unwrap();
        assert_eq!(va_2m_4k, PAGE);
        assert_eq!(va_2m_4k % PAGE, 0);

        // 3) Same for 64 KiB preferred alignment falling back to 4 KiB, while strictly respecting
        //    explicit caller alignment (align = 64 KiB must NOT downgrade to 4 KiB).
        let mut alloc3 = IovaAllocator::new(0x0, ALIGN_64K + PAGE).unwrap();
        assert_eq!(alloc3.alloc(PAGE, PAGE).unwrap(), 0x0);
        assert!(matches!(
            alloc3.alloc(ALIGN_64K, ALIGN_64K),
            Err(XnuAdrenoError::VaSpaceExhausted)
        ));
        let va_64k_4k = alloc3.alloc(ALIGN_64K, PAGE).unwrap();
        assert_eq!(va_64k_4k, PAGE);
    }

    #[test]
    fn p3_scanout_cancel_flag_and_error_classification() {
        let mut tr_on = MockXnuTransport::default();
        tr_on.params_flags |= params_flags::SCANOUT_CANCEL_RETURN;
        let b_on = XnuAdrenoBackend::new(tr_on, 1).unwrap();
        assert!(b_on.scanout_cancel_return_supported());
        assert!(b_on.is_scanout_display_cancel_error(&XnuAdrenoError::IoKitError {
            method: method::SUBMIT_MANIFEST,
            status: K_IORETURN_ABORTED,
        }));
        assert!(b_on.is_scanout_display_cancel_error(&XnuAdrenoError::IoKitError {
            method: method::SUBMIT_MANIFEST_FLEX,
            status: K_IORETURN_ABORTED,
        }));
        // Method 5 (legacy SUBMIT) or non-aborted status must NOT classify as display-cancel.
        assert!(!b_on.is_scanout_display_cancel_error(&XnuAdrenoError::IoKitError {
            method: method::SUBMIT,
            status: K_IORETURN_ABORTED,
        }));
        assert!(!b_on.is_scanout_display_cancel_error(&XnuAdrenoError::IoKitError {
            method: method::SUBMIT_MANIFEST_FLEX,
            status: -536_870_186, // kIOReturnTimeout
        }));

        // Flag 512 absent -> never classify as display-cancel.
        let b_off = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        assert!(!b_off.scanout_cancel_return_supported());
        assert!(!b_off.is_scanout_display_cancel_error(&XnuAdrenoError::IoKitError {
            method: method::SUBMIT_MANIFEST_FLEX,
            status: K_IORETURN_ABORTED,
        }));
    }

    #[test]
    fn p4_ubwc_companion_state_protocol_and_bit_separation() {
        // Bit 12 must not collide with bits 10..11 (DPU_UBWC_MODE).
        assert_eq!(params_flags::SCANOUT_CANCEL_RETURN, 512);
        assert_eq!(params_flags::UBWC_COMPANION_STATE, 4096);
        assert_eq!(
            params_flags::UBWC_COMPANION_STATE
                & (params_flags::DPU_UBWC_MODE_MASK << params_flags::DPU_UBWC_MODE_SHIFT),
            0
        );

        let anchor_pages = vec![0u8; 8192];
        let comp1_pages = vec![0u8; 16384];
        let comp2_pages = vec![0u8; 16384];
        let align4k = |p: *const u8| -> u64 { ((p as u64) + 4095) & !4095 };
        let mk_req = |addr: u64, sz: u64| ResourceAllocRequest {
            kind: native_metal_schema::ResourceKind::ExternalIoSurface as u16,
            size_bytes: sz,
            align_bytes: 4096,
            pixel_format: 0,
            layout: 0,
            width: 64,
            height: 64,
            stride_bytes: 256,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::HostImportExplicitMaint as u32,
                cpu_access_mask: 3,
                gpu_access_mask: map_perm::READ | map_perm::WRITE,
                capability_flags: 0,
            },
            external_handle: Some(addr),
        };

        // Flag 4096 enabled: UBWP -> UBWR / UBWI state machine + stale-gen protection.
        let mut tr = MockXnuTransport::default();
        tr.params_flags |= params_flags::UBWC_COMPANION_STATE;
        let mut b = XnuAdrenoBackend::new(tr, 1).unwrap();
        assert!(b.ubwc_companion_state_supported());
        assert_eq!(b.query_dpu_ubwc_scanout_mode().unwrap(), 0);
        let anchor = b.allocate_or_import(&mk_req(align4k(anchor_pages.as_ptr()), 4096)).unwrap().token;
        let comp1 = b.allocate_or_import(&mk_req(align4k(comp1_pages.as_ptr()), 8192)).unwrap().token;
        let comp2 = b.allocate_or_import(&mk_req(align4k(comp2_pages.as_ptr()), 8192)).unwrap().token;

        // Zero generation rejected locally before wire call.
        assert!(matches!(
            b.pair_ubwc_companion_pending(anchor, comp1, 4096, 256, 64, 8192, 0),
            Err(XnuAdrenoError::InvalidArgument(_))
        ));
        b.pair_ubwc_companion_pending(anchor, comp1, 4096, 256, 64, 8192, 11).unwrap();
        let entry = b.transport().ubwc_companions.values().next().unwrap();
        assert_eq!(entry.comp_gen, 11);
        assert!(!entry.ready);
        // Stale gen commit rejected.
        assert!(b.commit_ubwc_companion(anchor, 99).is_err());
        assert!(!b.transport().ubwc_companions.values().next().unwrap().ready);
        // Matching gen commits to Ready.
        b.commit_ubwc_companion(anchor, 11).unwrap();
        assert!(b.transport().ubwc_companions.values().next().unwrap().ready);
        // Replace with successor gen 22; stale UBWI(11) must leave gen 22 intact!
        b.pair_ubwc_companion_pending(anchor, comp2, 4096, 256, 64, 8192, 22).unwrap();
        assert!(b.invalidate_ubwc_companion(anchor, 11).is_err());
        let entry2 = b.transport().ubwc_companions.values().next().unwrap();
        assert_eq!(entry2.comp_gen, 22);
        assert!(!entry2.ready);
        b.invalidate_ubwc_companion(anchor, 22).unwrap();
        assert!(b.transport().ubwc_companions.is_empty());

        // Shutdown clearing operational readiness (or client flag 4096) after prior advertisement
        // must still allow UBWI cleanup while kernel companion-state protocol remains present,
        // whereas a kernel lacking the protocol returns kIOReturnUnsupported on raw UBWI.
        b.pair_ubwc_companion_pending(anchor, comp1, 4096, 256, 64, 8192, 33).unwrap();
        b.transport_mut().unwrap().mock_dpu_ubwc_ready = false;
        b.transport_mut().unwrap().mock_ubwc_state_ready = Some(true);
        b.set_test_params_flags(params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT);
        assert!(!b.ubwc_companion_state_supported());
        assert!(b.ubwc_companion_invalidate_allowed());
        b.invalidate_ubwc_companion(anchor, 33).unwrap();
        assert!(b.transport().ubwc_companions.is_empty());
        // Raw UBWI with protocol capability disabled returns kIOReturnUnsupported.
        b.transport_mut().unwrap().mock_ubwc_state_ready = None;
        let mut raw_ubwi = crate::abi::NativeAdrenoAbiMetadata {
            handle: b.resolve_imported_handle(anchor).unwrap(),
            bytes: 12,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        raw_ubwi.text[0..4].copy_from_slice(b"UBWI");
        raw_ubwi.text[4..12].copy_from_slice(&33u64.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap()
                .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&raw_ubwi), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));

        // BO_FREE removes companion registrations referencing either endpoint.
        b.set_test_params_flags(params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT | params_flags::UBWC_COMPANION_STATE);
        b.transport_mut().unwrap().mock_dpu_ubwc_ready = true;
        b.pair_ubwc_companion_pending(anchor, comp1, 4096, 256, 64, 8192, 44).unwrap();
        assert_eq!(b.transport().ubwc_companions.len(), 1);
        b.free_bo(comp1).unwrap();
        assert!(b.transport().ubwc_companions.is_empty());
        b.pair_ubwc_companion_pending(anchor, comp2, 4096, 256, 64, 8192, 55).unwrap();
        assert_eq!(b.transport().ubwc_companions.len(), 1);
        b.free_bo(anchor).unwrap();
        assert!(b.transport().ubwc_companions.is_empty());

        // "UBWQ" authoritative read-only companion query verifies (anchor_addr, comp_addr, layout)
        // and Ready state, allows host-RO-imported companion BOs (including distinct VA aliasing
        // the same PA), and rejects Pending/mismatched/freed/legacy.
        let a_addr = align4k(anchor_pages.as_ptr());
        let c1_addr = align4k(comp1_pages.as_ptr());
        let c2_addr = align4k(comp2_pages.as_ptr());
        let c1_ro_alias_pages = vec![0u8; 16384];
        let c1_ro_alias_va = align4k(c1_ro_alias_pages.as_ptr());
        b.transport_mut().unwrap().mock_import_pa_overrides.insert(c1_ro_alias_va, c1_addr);
        b.transport_mut().unwrap().mock_read_only_import_addrs.insert(c1_ro_alias_va);
        let a_q = b.allocate_or_import(&mk_req(a_addr, 4096)).unwrap().token;
        let c1_q = b.allocate_or_import(&mk_req(c1_addr, 8192)).unwrap().token;
        let mut c1_ro_req = mk_req(c1_ro_alias_va, 8192);
        c1_ro_req.visibility.gpu_access_mask = map_perm::READ;
        let c1_ro = b.allocate_or_import(&c1_ro_req).unwrap().token;
        let c2_q = b.allocate_or_import(&mk_req(c2_addr, 8192)).unwrap().token;
        let good_layout = [4096u32, 256, 64, 8192];
        let base_live_bos = b.transport().live_bo_count();
        // Host read-only companion is rejected on UBWP/UBWC with kIOReturnBadArgument.
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c1_ro, 4096, 256, 64, 8192, 60),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        assert!(matches!(
            b.pair_ubwc_companion(a_q, c1_ro, 4096, 256, 64, 8192),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        // Pending must NOT satisfy UBWQ, and temp BO must be freed cleanly on failure.
        b.pair_ubwc_companion_pending(a_q, c1_q, 4096, 256, 64, 8192, 66).unwrap();
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_q, good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02f0u32 as i32)
        ));
        assert_eq!(b.transport().live_bo_count(), base_live_bos);
        // Operational DPUQ respects configured scanout slot membership.
        b.transport_mut().unwrap().mock_scanout_slots = Some(std::collections::BTreeSet::new());
        assert!(matches!(
            b.is_dpu_scanout_surface(a_q),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02f0u32 as i32)
        ));
        b.transport_mut().unwrap().mock_scanout_slots = Some([a_addr].into_iter().collect());
        b.is_dpu_scanout_surface(a_q).unwrap();
        b.transport_mut().unwrap().mock_scanout_slots = None;
        // Ready matches both RW and distinct-VA host-RO-imported companion BOs sharing c1_addr.
        b.commit_ubwc_companion(a_q, 66).unwrap();
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        assert_eq!(b.transport().live_bo_count(), base_live_bos);
        b.query_ubwc_companion_address(a_addr, c1_ro, good_layout).unwrap();
        assert_eq!(b.transport().live_bo_count(), base_live_bos);
        // Exact idempotent same-gen UBWP preserves Ready; incompatible same-gen, older gen,
        // same-descriptor layout-changing higher gen, and reused owned gen return NoResources;
        // anchor alias handle returns Busy; cross-anchor PA alias (distinct VA) returns NoResources.
        b.pair_ubwc_companion_pending(a_q, c1_q, 4096, 256, 64, 8192, 66).unwrap();
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c1_q, 4096, 512, 64, 8192, 66),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c1_q, 4096, 512, 64, 8192, 67),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        assert_eq!(b.transport().ubwc_companions.values().next().unwrap().comp_gen, 66);
        assert!(b.transport().ubwc_companions.values().next().unwrap().ready);
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c2_q, 4096, 256, 64, 8192, 65),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        let a_alias_pages = vec![0u8; 8192];
        let a_alias_va = align4k(a_alias_pages.as_ptr());
        b.transport_mut().unwrap().mock_import_pa_overrides.insert(a_alias_va, a_addr);
        let a_alias = b.allocate_or_import(&mk_req(a_alias_va, 4096)).unwrap().token;
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_alias, c1_q, 4096, 256, 64, 8192, 66),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02d5u32 as i32)
        ));
        b.free_bo(a_alias).unwrap();
        let anchor2_pages = vec![0u8; 8192];
        let a2_q = b.allocate_or_import(&mk_req(align4k(anchor2_pages.as_ptr()), 4096)).unwrap().token;
        assert!(matches!(
            b.pair_ubwc_companion_pending(a2_q, c2_q, 4096, 256, 64, 8192, 66),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        // Distinct RW VA sharing c1_addr PA cannot pair with another anchor (PA collision).
        let c1_rw_alias_pages = vec![0u8; 16384];
        let c1_rw_alias_va = align4k(c1_rw_alias_pages.as_ptr());
        b.transport_mut().unwrap().mock_import_pa_overrides.insert(c1_rw_alias_va, c1_addr);
        let c1_rw_alias = b.allocate_or_import(&mk_req(c1_rw_alias_va, 8192)).unwrap().token;
        assert!(matches!(
            b.pair_ubwc_companion_pending(a2_q, c1_rw_alias, 4096, 256, 64, 8192, 99),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        b.free_bo(c1_rw_alias).unwrap();
        // Companion already bound to a_q returns Busy when paired to a2_q with same handle.
        assert!(matches!(
            b.pair_ubwc_companion_pending(a2_q, c1_q, 4096, 256, 64, 8192, 98),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02d5u32 as i32)
        ));
        b.free_bo(a2_q).unwrap();
        // Legacy UBWC via alias temp handle hits anchorAliasPaired (Busy), while owning handle
        // hits DPU refusal (NoResources); alias UBW0 leaves the owned pair intact, while
        // owning-handle UBW0 invalidates its own pair.
        assert!(matches!(
            b.link_scanout_address(a_addr, Some(c2_q), good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02d5u32 as i32)
        ));
        assert!(matches!(
            b.pair_ubwc_companion(a_q, c2_q, 4096, 256, 64, 8192),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        let a_alias2 = b.allocate_or_import(&mk_req(a_addr, 4096)).unwrap().token;
        let mut ubw0_alias = crate::abi::NativeAdrenoAbiMetadata {
            handle: b.resolve_imported_handle(a_alias2).unwrap(),
            bytes: 4,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        ubw0_alias.text[..4].copy_from_slice(b"UBW0");
        b.transport_mut().unwrap()
            .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&ubw0_alias), &mut [])
            .unwrap();
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        b.free_bo(a_alias2).unwrap();
        let mut ubw0_owner = crate::abi::NativeAdrenoAbiMetadata {
            handle: b.resolve_imported_handle(a_q).unwrap(),
            bytes: 4,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        ubw0_owner.text[..4].copy_from_slice(b"UBW0");
        b.transport_mut().unwrap()
            .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&ubw0_owner), &mut [])
            .unwrap();
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_q, good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02f0u32 as i32)
        ));
        // Re-register & commit gen 66 so subsequent readiness/quarantine checks exercise a Ready pair.
        b.pair_ubwc_companion_pending(a_q, c1_q, 4096, 256, 64, 8192, 66).unwrap();
        b.commit_ubwc_companion(a_q, 66).unwrap();
        // Owned anchor refuses UBW4 with kIOReturnNoResources and preserves Ready state.
        let mut ubw4_meta = crate::abi::NativeAdrenoAbiMetadata {
            handle: b.resolve_imported_handle(a_q).unwrap(),
            bytes: 20,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        ubw4_meta.text[0..4].copy_from_slice(b"UBW4");
        ubw4_meta.text[4..8].copy_from_slice(&4096u32.to_le_bytes());
        ubw4_meta.text[8..12].copy_from_slice(&256u32.to_le_bytes());
        ubw4_meta.text[12..16].copy_from_slice(&64u32.to_le_bytes());
        ubw4_meta.text[16..20].copy_from_slice(&4096u32.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap()
                .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&ubw4_meta), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        // Independent anchors test UBW4 undersized BadArgument, invalid ubwcCovers NoResources,
        // and valid direct-surface registration.
        let indep_pages = vec![0u8; 16384];
        let indep_short_pages = vec![0u8; 8192];
        let indep_short = b.allocate_or_import(&mk_req(align4k(indep_short_pages.as_ptr()), 4096)).unwrap().token;
        let indep_ok = b.allocate_or_import(&mk_req(align4k(indep_pages.as_ptr()), 8192)).unwrap().token;
        ubw4_meta.handle = b.resolve_imported_handle(indep_short).unwrap();
        ubw4_meta.text[16..20].copy_from_slice(&8192u32.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap()
                .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&ubw4_meta), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        ubw4_meta.handle = b.resolve_imported_handle(indep_ok).unwrap();
        ubw4_meta.text[4..8].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap()
                .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&ubw4_meta), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        ubw4_meta.text[4..8].copy_from_slice(&4096u32.to_le_bytes());
        b.transport_mut().unwrap()
            .call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&ubw4_meta), &mut [])
            .unwrap();
        b.free_bo(indep_ok).unwrap();
        b.free_bo(indep_short).unwrap();
        // Undersized companion import (4096 < total_bytes 8192) or same-PA rejected as BadArgument.
        let c1_short = b.allocate_or_import(&mk_req(c1_addr, 4096)).unwrap().token;
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_short, good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, a_q, [0, 256, 64, 4096]),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        b.free_bo(c1_short).unwrap();
        // Wrong layout or wrong companion address rejected with NotFound.
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_q, [4096, 512, 64, 8192]),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02f0u32 as i32)
        ));
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c2_q, good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02f0u32 as i32)
        ));
        // Malformed UBWQ length returns BadArgument before readiness; readiness loss
        // returns kIOReturnUnsupported on DPUQ/UBWC/UBWP/UBWR and UnsupportedMethod on UBWQ.
        b.transport_mut().unwrap().mock_dpu_ubwc_ready = false;
        let mut bad_meta = crate::abi::NativeAdrenoAbiMetadata {
            handle: b.resolve_imported_handle(a_q).unwrap(),
            bytes: 12,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        bad_meta.text[..4].copy_from_slice(b"UBWQ");
        assert!(matches!(
            b.transport_mut().unwrap().call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&bad_meta), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        assert!(matches!(
            b.is_dpu_scanout_surface(a_q),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        assert!(matches!(
            b.pair_ubwc_companion(a_q, c2_q, 4096, 256, 64, 8192),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c2_q, 4096, 256, 64, 8192, 67),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        assert!(matches!(
            b.commit_ubwc_companion(a_q, 66),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        // Operational readiness loss (native kIOReturnUnsupported) normalizes to UnsupportedMethod.
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_q, good_layout),
            Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA))
        ));
        // Combined shutdown (UBWC_COMPANION_STATE cleared + mock_dpu_ubwc_ready == false)
        // still returns native kIOReturnUnsupported for raw UBWP/UBWR/UBWQ while keeping UBWI allowed.
        b.set_test_params_flags(params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT);
        let a_q_handle = b.resolve_imported_handle(a_q).unwrap();
        let c2_q_handle = b.resolve_imported_handle(c2_q).unwrap();
        let mut raw_ubwp = crate::abi::NativeAdrenoAbiMetadata {
            handle: a_q_handle,
            bytes: 36,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        raw_ubwp.text[0..4].copy_from_slice(b"UBWP");
        raw_ubwp.text[4..12].copy_from_slice(&c2_q_handle.to_le_bytes());
        raw_ubwp.text[28..36].copy_from_slice(&67u64.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap().call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&raw_ubwp), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        let mut raw_ubwr = crate::abi::NativeAdrenoAbiMetadata {
            handle: a_q_handle,
            bytes: 12,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        raw_ubwr.text[0..4].copy_from_slice(b"UBWR");
        raw_ubwr.text[4..12].copy_from_slice(&66u64.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap().call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&raw_ubwr), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        let mut raw_ubwq = crate::abi::NativeAdrenoAbiMetadata {
            handle: a_q_handle,
            bytes: 28,
            reserved: 0,
            text: [0u8; crate::abi::NATIVE_ADRENO_ABI_METADATA_BYTES],
        };
        raw_ubwq.text[0..4].copy_from_slice(b"UBWQ");
        raw_ubwq.text[4..12].copy_from_slice(&c2_q_handle.to_le_bytes());
        assert!(matches!(
            b.transport_mut().unwrap().call_tunnel(method::SET_METADATA, crate::abi::as_bytes(&raw_ubwq), &mut []),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c7u32 as i32)
        ));
        b.set_test_params_flags(
            params_flags::HOST_IMPORT
                | params_flags::OWNED_COHERENT
                | params_flags::UBWC_COMPANION_STATE,
        );
        b.transport_mut().unwrap().mock_dpu_ubwc_ready = true;
        // Failed temp-BO free enters quarantined_raw_bos, exposes 500ms retry deadline, and drains cleanly.
        b.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        assert!(b.has_quarantined_raw_bos());
        assert_eq!(b.transport().live_bo_count(), base_live_bos + 1);
        assert_eq!(b.next_idle_sweep_retry_ms(Duration::from_secs(3)), Some(500));
        b.transport_mut().unwrap().fail_method = None;
        b.retry_quarantined_raw_bos();
        assert!(!b.has_quarantined_raw_bos());
        assert_eq!(b.transport().live_bo_count(), base_live_bos);
        assert_eq!(b.next_idle_sweep_retry_ms(Duration::from_secs(3)), None);
        // Invalidated / freed rejected.
        b.invalidate_ubwc_companion(a_q, 66).unwrap();
        assert!(b.query_ubwc_companion_address(a_addr, c1_q, good_layout).is_err());
        // Legacy link_scanout_address survives temp-anchor BO_FREE, accepts only exact
        // (comp_handle, comp_addr, layout) idempotent re-registration, rejects conflicting legacy
        // replacements (different addr, handle, or layout) without mutating the map, blocks owned
        // UBWP overwrite, and clears cleanly once companion BO is freed.
        b.link_scanout_address(a_addr, Some(c1_q), good_layout).unwrap();
        assert_eq!(b.transport().live_bo_count(), base_live_bos);
        b.link_scanout_address(a_addr, Some(c1_q), good_layout).unwrap();
        assert!(matches!(
            b.link_scanout_address(a_addr, Some(c2_q), good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        assert!(matches!(
            b.link_scanout_address(a_addr, Some(c1_ro), good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02c2u32 as i32)
        ));
        assert!(matches!(
            b.link_scanout_address(a_addr, Some(c1_q), [4096, 512, 64, 8192]),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c2_q, 4096, 256, 64, 8192, 68),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        b.query_ubwc_companion_address(a_addr, c1_q, good_layout).unwrap();
        b.free_bo(c1_q).unwrap();
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_ro, good_layout),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02f0u32 as i32)
        ));

        // 64-entry registry exhaustion returns kIOReturnNoResources.
        let mut cap_pages: Vec<Vec<u8>> = Vec::with_capacity(64);
        let mut cap_anchors = Vec::with_capacity(64);
        let mut cap_comps = Vec::with_capacity(64);
        for i in 0..64u64 {
            let ap = vec![0u8; 8192];
            let cp = vec![0u8; 16384];
            let a_tok = b.allocate_or_import(&mk_req(align4k(ap.as_ptr()), 4096)).unwrap().token;
            let c_tok = b.allocate_or_import(&mk_req(align4k(cp.as_ptr()), 8192)).unwrap().token;
            b.pair_ubwc_companion_pending(a_tok, c_tok, 4096, 256, 64, 8192, 1000 + i).unwrap();
            cap_pages.push(ap);
            cap_pages.push(cp);
            cap_anchors.push(a_tok);
            cap_comps.push(c_tok);
        }
        let extra_ap = vec![0u8; 8192];
        let extra_cp = vec![0u8; 16384];
        let extra_a = b.allocate_or_import(&mk_req(align4k(extra_ap.as_ptr()), 4096)).unwrap().token;
        let extra_c = b.allocate_or_import(&mk_req(align4k(extra_cp.as_ptr()), 8192)).unwrap().token;
        assert!(matches!(
            b.pair_ubwc_companion_pending(extra_a, extra_c, 4096, 256, 64, 8192, 2000),
            Err(XnuAdrenoError::IoKitError { method: method::SET_METADATA, status }) if status == (0xe000_02beu32 as i32)
        ));
        b.free_bo(extra_c).unwrap();
        b.free_bo(extra_a).unwrap();
        for (a_tok, c_tok) in cap_anchors.into_iter().zip(cap_comps) {
            b.free_bo(c_tok).unwrap();
            b.free_bo(a_tok).unwrap();
        }

        // Tracked finish_free_bo quarantine entry is NOT stolen by generic retry_quarantined_raw_bos,
        // and frees cleanly through explicit free_bo(tok).
        let prep_c2 = b.prepare_free_bo(c2_q).unwrap();
        assert!(b.mock_failed_free(prep_c2).is_err());
        assert!(b.has_quarantined_raw_bos());
        b.retry_quarantined_raw_bos();
        assert!(b.has_quarantined_raw_bos());
        b.free_bo(c2_q).unwrap();
        assert!(!b.has_quarantined_raw_bos());

        // M1: Fault bumping address_space_generation rejects live metadata ops (UBWP/UBWR/UBWQ/UBWC/DPUQ)
        // while keeping cleanup-only UBWI/UBW0 allowed.
        let c1_fault = b.allocate_or_import(&mk_req(c1_addr, 8192)).unwrap().token;
        let c2_fault = b.allocate_or_import(&mk_req(c2_addr, 8192)).unwrap().token;
        b.pair_ubwc_companion_pending(a_q, c1_fault, 4096, 256, 64, 8192, 3001).unwrap();
        b.transport_mut().unwrap().faults += 1;
        assert!(b.poll_status().is_err());
        assert!(matches!(b.commit_ubwc_companion(a_q, 3001), Err(XnuAdrenoError::InvalidArgument(_))));
        assert!(matches!(
            b.pair_ubwc_companion_pending(a_q, c2_fault, 4096, 256, 64, 8192, 3002),
            Err(XnuAdrenoError::InvalidArgument(_))
        ));
        assert!(matches!(
            b.query_ubwc_companion_address(a_addr, c1_fault, good_layout),
            Err(XnuAdrenoError::InvalidArgument(_))
        ));
        assert!(matches!(b.is_dpu_scanout_surface(a_q), Err(XnuAdrenoError::InvalidArgument(_))));
        assert!(matches!(
            b.pair_ubwc_companion(a_q, c2_fault, 4096, 256, 64, 8192),
            Err(XnuAdrenoError::InvalidArgument(_))
        ));
        b.invalidate_ubwc_companion(a_q, 3001).unwrap();
        assert!(b.transport().ubwc_companions.is_empty());
        b.unpair_ubwc_anchor(a_q).unwrap();
        b.free_bo(c2_fault).unwrap();
        b.free_bo(c1_fault).unwrap();

        // Legacy kernel (flag 4096 absent): new API rejected, legacy UBWC works immediately.
        let mut b_leg = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        assert!(!b_leg.ubwc_companion_state_supported());
        let a_leg = b_leg.allocate_or_import(&mk_req(align4k(anchor_pages.as_ptr()), 4096)).unwrap().token;
        let c_leg = b_leg.allocate_or_import(&mk_req(align4k(comp1_pages.as_ptr()), 8192)).unwrap().token;
        assert!(matches!(
            b_leg.pair_ubwc_companion_pending(a_leg, c_leg, 4096, 256, 64, 8192, 1),
            Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA))
        ));
        assert!(matches!(
            b_leg.query_ubwc_companion_address(a_addr, c_leg, good_layout),
            Err(XnuAdrenoError::UnsupportedMethod(method::SET_METADATA))
        ));
        b_leg.pair_ubwc_companion(a_leg, c_leg, 4096, 256, 64, 8192).unwrap();
        let leg_entry = b_leg.transport().ubwc_companions.values().next().unwrap();
        assert_eq!(leg_entry.comp_gen, 0);
        assert!(leg_entry.ready);
    }

    #[test]
    fn test_free_bo_staged_cpu_unmap_retry() {
        let mut b = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let initial_free = b.iova_alloc.free_bytes();
        let req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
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
        let desc = b.allocate_or_import(&req).unwrap();
        let tok = desc.token;
        assert!(b.iova_alloc.free_bytes() < initial_free);
        assert_eq!(b.transport().live_cpu_token_count(), 1);
        assert_eq!(b.transport().live_bo_count(), 1);

        // Stage 1: unmap_cpu_view failure keeps both cpu_ptr and cpu_token intact, skips BO_CPU_UNMAP and BO_FREE.
        b.transport_mut().unwrap().fail_unmap_cpu_view = true;
        assert!(b.free_bo(tok).is_err());
        assert_eq!(b.transport().unmap_cpu_view_calls, 1);
        assert_eq!(b.transport().live_cpu_token_count(), 1, "BO_CPU_UNMAP must not run when unmap_cpu_view fails");
        assert_eq!(b.transport().live_bo_count(), 1, "BO_FREE must not run when unmap_cpu_view fails");
        assert!(b.bos.get(&tok.id).unwrap().cpu_ptr.is_some());
        assert!(b.bos.get(&tok.id).unwrap().cpu_token.is_some());
        assert!(b.iova_alloc.free_bytes() < initial_free, "IOVA must stay quarantined");

        // Stage 2: unmap_cpu_view succeeds (clears cpu_ptr), then BO_CPU_UNMAP fails (keeps cpu_token, skips BO_FREE).
        b.transport_mut().unwrap().fail_unmap_cpu_view = false;
        b.transport_mut().unwrap().fail_method = Some(method::BO_CPU_UNMAP);
        assert!(b.free_bo(tok).is_err());
        assert_eq!(b.transport().unmap_cpu_view_calls, 2);
        assert_eq!(b.transport().live_cpu_token_count(), 1, "CPU token must remain registered until BO_CPU_UNMAP succeeds");
        assert_eq!(b.transport().live_bo_count(), 1, "BO_FREE must not run when BO_CPU_UNMAP fails");
        assert!(b.bos.get(&tok.id).unwrap().cpu_ptr.is_none(), "cpu_ptr must be cleared after unmap_cpu_view succeeds");
        assert!(b.bos.get(&tok.id).unwrap().cpu_token.is_some(), "cpu_token must remain for BO_CPU_UNMAP retry");

        // Stage 3: BO_CPU_UNMAP retry succeeds (does NOT re-call unmap_cpu_view), then BO_FREE fails.
        b.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        assert!(b.free_bo(tok).is_err());
        assert_eq!(b.transport().unmap_cpu_view_calls, 2, "must not double-call unmap_cpu_view");
        assert_eq!(b.transport().live_cpu_token_count(), 0, "BO_CPU_UNMAP retry must release kernel CPU token");
        assert_eq!(b.transport().live_bo_count(), 1, "BO_FREE failure must retain BO handle");
        assert!(b.bos.get(&tok.id).unwrap().cpu_token.is_none(), "cpu_token must be cleared after BO_CPU_UNMAP succeeds");
        assert!(b.iova_alloc.free_bytes() < initial_free, "IOVA must remain quarantined until BO_FREE succeeds");

        // Stage 4: Final retry runs only BO_FREE and reclaims IOVA.
        b.transport_mut().unwrap().fail_method = None;
        b.free_bo(tok).unwrap();
        assert_eq!(b.transport().unmap_cpu_view_calls, 2);
        assert_eq!(b.transport().live_bo_count(), 0);
        assert!(b.bos.is_empty());
        assert_eq!(b.iova_alloc.free_bytes(), initial_free);
        assert_eq!(b.iova_alloc.free_interval_count(), 1);
    }

    #[test]
    fn test_p1_06_iova_reclaimed_across_address_space_generation_bump() {
        let mut b = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let initial_free = b.iova_alloc.free_bytes();
        let owned_req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 8192,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: 8192,
            height: 1,
            stride_bytes: 8192,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: None,
        };

        // Case 1: Owned alloc Err (no failed_cleanup) after generation bump -> IOVA immediately freed.
        let prep1 = b.prepare_owned_alloc(&owned_req).unwrap();
        assert!(b.iova_alloc.free_bytes() < initial_free);
        b.transport_mut().unwrap().faults += 1;
        assert!(b.poll_status().is_err());
        assert!(b
            .finish_prepared_owned_alloc(
                prep1,
                PreparedOwnedBoAllocOutcome {
                    result: Err(XnuAdrenoError::IoKitError { method: method::BO_ALLOC, status: -1 }),
                    failed_cleanup: None,
                },
            )
            .is_err());
        assert_eq!(b.iova_alloc.free_bytes(), initial_free);
        assert_eq!(b.iova_alloc.free_interval_count(), 1);

        // Case 2: Owned alloc Ok(mapped) after generation bump, with BO_FREE failing then succeeding on retry.
        let prep2 = b.prepare_owned_alloc(&owned_req).unwrap();
        let mut alloc_rep = NativeAdrenoAbiBoAllocReply::default();
        let alloc_req = NativeAdrenoAbiBoAlloc { bytes: prep2.aligned_sz, align_log2: 12, contiguous: 0 };
        b.transport_mut()
            .unwrap()
            .call_tunnel(method::BO_ALLOC, as_bytes(&alloc_req), as_bytes_mut(&mut alloc_rep))
            .unwrap();
        let handle2 = alloc_rep.handle;
        b.transport_mut().unwrap().faults += 1;
        assert!(b.poll_status().is_err());
        b.transport_mut().unwrap().fail_method = Some(method::BO_FREE);
        assert!(b
            .finish_prepared_owned_alloc(
                prep2,
                PreparedOwnedBoAllocOutcome {
                    result: Ok(PreparedOwnedBoAllocMapped {
                        handle: handle2,
                        cpu_ptr: core::ptr::null_mut(),
                        cpu_token: 0,
                        mapped_iova: 0,
                    }),
                    failed_cleanup: None,
                },
            )
            .is_err());
        let q_tok = b.take_last_failed_rollback_token().expect("failed rollback must mint quarantine token");
        assert!(b.iova_alloc.free_bytes() < initial_free, "IOVA must stay quarantined while BO_FREE fails");
        b.transport_mut().unwrap().fail_method = None;
        b.free_bo(q_tok).unwrap();
        assert_eq!(b.iova_alloc.free_bytes(), initial_free);
        assert_eq!(b.iova_alloc.free_interval_count(), 1);

        // Case 3: Owned alloc Err with failed_cleanup after generation bump -> cleans handle and frees IOVA.
        let prep3 = b.prepare_owned_alloc(&owned_req).unwrap();
        let mut alloc_rep3 = NativeAdrenoAbiBoAllocReply::default();
        b.transport_mut()
            .unwrap()
            .call_tunnel(method::BO_ALLOC, as_bytes(&alloc_req), as_bytes_mut(&mut alloc_rep3))
            .unwrap();
        b.transport_mut().unwrap().faults += 1;
        assert!(b.poll_status().is_err());
        assert!(b
            .finish_prepared_owned_alloc(
                prep3,
                PreparedOwnedBoAllocOutcome {
                    result: Err(XnuAdrenoError::IoKitError { method: method::BO_MAP, status: -1 }),
                    failed_cleanup: Some((alloc_rep3.handle, 0, core::ptr::null_mut())),
                },
            )
            .is_err());
        assert_eq!(b.iova_alloc.free_bytes(), initial_free);
        assert_eq!(b.iova_alloc.free_interval_count(), 1);

        // Case 4: Host import Err & Ok(mapped) after generation bump -> IOVA always reclaimed.
        let host_pages = vec![0u8; 8192];
        let host_addr = ((host_pages.as_ptr() as usize + 4095) & !4095) as u64;
        let import_req = ResourceAllocRequest {
            kind: ResourceKind::Buffer as u16,
            size_bytes: 4096,
            align_bytes: 4096,
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: 4096,
            height: 1,
            stride_bytes: 4096,
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::NonCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            external_handle: Some(host_addr),
        };
        let prep_i1 = b.prepare_host_import(&import_req).unwrap();
        b.transport_mut().unwrap().faults += 1;
        assert!(b.poll_status().is_err());
        assert!(b
            .finish_prepared_host_import(
                prep_i1,
                PreparedHostImportOutcome {
                    result: Err(XnuAdrenoError::IoKitError { method: method::BO_IMPORT, status: -1 }),
                    failed_cleanup_handle: None,
                },
            )
            .is_err());
        assert_eq!(b.iova_alloc.free_bytes(), initial_free);
        assert_eq!(b.iova_alloc.free_interval_count(), 1);

        let prep_i2 = b.prepare_host_import(&import_req).unwrap();
        let mut alloc_rep4 = NativeAdrenoAbiBoAllocReply::default();
        b.transport_mut()
            .unwrap()
            .call_tunnel(method::BO_ALLOC, as_bytes(&alloc_req), as_bytes_mut(&mut alloc_rep4))
            .unwrap();
        b.transport_mut().unwrap().faults += 1;
        assert!(b.poll_status().is_err());
        assert!(b
            .finish_prepared_host_import(
                prep_i2,
                PreparedHostImportOutcome {
                    result: Ok(PreparedHostImportMapped {
                        handle: alloc_rep4.handle,
                        mapped_iova: 0,
                        mapped_permissions: 3,
                        effective_rw_coherent_import: false,
                        effective_uncached_import: false,
                    }),
                    failed_cleanup_handle: None,
                },
            )
            .is_err());
        assert_eq!(b.iova_alloc.free_bytes(), initial_free);
        assert_eq!(b.iova_alloc.free_interval_count(), 1);
    }
}
