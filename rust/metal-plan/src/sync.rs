// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Rule 5: Queue ordering, Event/Fence dependencies, RAW/WAR/WAW + Heap-Aliasing hazard tracking,
//! and backend-contract-driven CPU/GPU cache ownership (planner NEVER guesses cache flush rules).

use std::sync::{Arc, RwLock};

use crate::{AtomicBloom128K, FxHashMap, FxHashSet};

use native_metal_schema::{
    visibility_flags, CoherencyMode, FenceOpKind, NmFenceDependency, NmResourceDescriptor,
    NmResourceToken,
};

use crate::resource::{AliasDomain, RegistryView, ResourceRegistry};

pub const ACCESS_READ: u32 = 1 << 0;
pub const ACCESS_WRITE: u32 = 1 << 1;
pub const ACCESS_EXEC: u32 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOwner {
    Clean,
    CpuDirty,
    GpuDirty,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheAction {
    None,
    MakeGpuVisible(NmResourceToken),
    MakeCpuVisible(NmResourceToken),
}

/// Obeys `NmVisibilityContract` supplied by the platform backend — never guesses coherence rules.
#[derive(Debug, Default)]
pub struct CacheOwnershipTracker {
    owners: FxHashMap<u64, CacheOwner>,
    /// Optional monotonic Bloom filter recording every `token.id` ever marked `GpuDirty`.
    gpu_dirty_filter: Option<Arc<AtomicBloom128K>>,
    /// Optional exact leaf mirror of currently-`GpuDirty` `token.id`s (updated only on
    /// transitions into/out of `GpuDirty` while holding `d.inner`). Lets `is_[self_]gpu_dirty`
    /// skip `d.inner.lock()` even for tokens that were previously `GpuDirty` and later cleaned.
    gpu_dirty_mirror: Option<Arc<RwLock<FxHashSet<u64>>>>,
}

impl CacheOwnershipTracker {
    pub fn with_gpu_dirty_tracking(
        filter: Arc<AtomicBloom128K>,
        mirror: Arc<RwLock<FxHashSet<u64>>>,
    ) -> Self {
        Self {
            owners: FxHashMap::default(),
            gpu_dirty_filter: Some(filter),
            gpu_dirty_mirror: Some(mirror),
        }
    }

    #[inline]
    fn mirror_insert_dirty(&self, id: u64) {
        if let Some(ref m) = self.gpu_dirty_mirror {
            if let Ok(mut g) = m.write() {
                g.insert(id);
            }
        }
    }

    #[inline]
    fn mirror_remove_dirty(&self, id: u64) {
        if let Some(ref m) = self.gpu_dirty_mirror {
            if let Ok(mut g) = m.write() {
                g.remove(&id);
            }
        }
    }

    pub fn mark_cpu_written(&mut self, token: NmResourceToken) {
        if self.owners.insert(token.id, CacheOwner::CpuDirty) == Some(CacheOwner::GpuDirty) {
            self.mirror_remove_dirty(token.id);
        }
    }

    pub fn mark_gpu_written(&mut self, token: NmResourceToken) {
        if self.owners.get(&token.id) == Some(&CacheOwner::GpuDirty) {
            return;
        }
        if let Some(ref f) = self.gpu_dirty_filter {
            f.insert(token.id);
        }
        self.owners.insert(token.id, CacheOwner::GpuDirty);
        self.mirror_insert_dirty(token.id);
    }

    pub fn remove(&mut self, token: NmResourceToken) {
        if self.owners.remove(&token.id) == Some(CacheOwner::GpuDirty) {
            self.mirror_remove_dirty(token.id);
        }
    }

    pub fn owner(&self, token: NmResourceToken) -> CacheOwner {
        self.owners.get(&token.id).copied().unwrap_or(CacheOwner::Clean)
    }

    pub fn prepare_for_gpu(&mut self, desc: &NmResourceDescriptor, gpu_access: u32) -> CacheAction {
        self.prepare_for_gpu_with_managed(desc, gpu_access, false)
    }

    pub fn prepare_for_gpu_with_managed(
        &mut self,
        desc: &NmResourceDescriptor,
        gpu_access: u32,
        is_verified_managed_nocopy: bool,
    ) -> CacheAction {
        // Check cheap descriptor/flag early-outs BEFORE probing `self.owners` HashMap.
        if is_verified_managed_nocopy {
            return CacheAction::None;
        }
        let needs_clean = (desc.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
            != 0
            || desc.visibility.coherency_mode == CoherencyMode::HostImportExplicitMaint as u32;
        if !needs_clean && (gpu_access & ACCESS_WRITE) == 0 {
            return CacheAction::None;
        }
        let owner = self.owners.get(&desc.token.id).copied().unwrap_or(CacheOwner::Clean);

        // Non-IOSurface host-imported buffers (`newBufferWithBytesNoCopy:` & buffer-backed
        // textures) are CPU write-back cached and GPU non-cacheable on Adreno 740/750. Metal
        // `StorageModeShared` callers (WebKit/CoreGraphics/CoreAnimation) can write directly to
        // their host pointer across submits without calling `didModifyRange:`, so they clean CPU
        // dcache (`dc cvac`) before GPU read/exec unless the GPU is the latest dirty owner.
        // R15-1: Verified `StorageModeManaged`-only NoCopy roots (`is_verified_managed_nocopy`)
        // are initialized `CpuDirty` on import and explicitly marked `CpuDirty` on every
        // `didModifyRange:`, so clean/unmodified frames skip redundant 16 MiB userspace `dc cvac`.
        // External IOSurfaces already use kernel `IOSurfaceGetSeed` tracking.
        // For verified Managed NoCopy roots/views, defer BOTH `MakeGpuVisible` and `GpuDirty`
        // strictly to Phase 3 (under `d.inner` lock: `root_cleaned_cpu_gen` updates ONLY AFTER
        // `backend.make_gpu_visible` returns `Ok(())`, and `GpuDirty` updates ONLY AFTER
        // `backend.submit` returns `Ok(fence)`), so aborted/failed commits never corrupt state.
        let is_non_iosurface_host_import = needs_clean
            && desc.token.kind != native_metal_schema::ResourceKind::ExternalIoSurface as u16;
        let action = if needs_clean
            && (owner == CacheOwner::CpuDirty
                || (is_non_iosurface_host_import
                    && owner != CacheOwner::GpuDirty
                    && (gpu_access & (ACCESS_READ | ACCESS_EXEC)) != 0))
        {
            CacheAction::MakeGpuVisible(desc.token)
        } else {
            CacheAction::None
        };

        if (gpu_access & ACCESS_WRITE) != 0 {
            if owner != CacheOwner::GpuDirty {
                if let Some(ref f) = self.gpu_dirty_filter {
                    f.insert(desc.token.id);
                }
                self.mirror_insert_dirty(desc.token.id);
                self.owners.insert(desc.token.id, CacheOwner::GpuDirty);
            }
        } else if matches!(action, CacheAction::MakeGpuVisible(_)) {
            if owner == CacheOwner::GpuDirty {
                self.mirror_remove_dirty(desc.token.id);
            }
            self.owners.insert(desc.token.id, CacheOwner::Clean);
        }
        action
    }

    pub fn prepare_for_cpu_read(&mut self, desc: &NmResourceDescriptor) -> CacheAction {
        let owner = self.owners.get(&desc.token.id).copied().unwrap_or(CacheOwner::Clean);
        let needs_inv = (desc.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU)
            != 0
            || desc.visibility.coherency_mode == CoherencyMode::HostImportExplicitMaint as u32;

        if owner == CacheOwner::GpuDirty && needs_inv {
            self.owners.insert(desc.token.id, CacheOwner::Clean);
            self.mirror_remove_dirty(desc.token.id);
            CacheAction::MakeCpuVisible(desc.token)
        } else {
            if owner == CacheOwner::GpuDirty {
                self.owners.insert(desc.token.id, CacheOwner::Clean);
                self.mirror_remove_dirty(desc.token.id);
            }
            CacheAction::None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierRequirement {
    pub src_stages: u32,
    pub dst_stages: u32,
    pub flush_gpu_writes: bool,
    pub invalidate_gpu_reads: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct AccessSummary {
    read_stages: u32,
    write_stages: u32,
    has_read: bool,
    has_write: bool,
}

impl AccessSummary {
    #[inline]
    fn check_hazard(
        &self,
        cur_reads: bool,
        cur_writes: bool,
        src_stages: &mut u32,
        flush_gpu_writes: &mut bool,
        invalidate_gpu_reads: &mut bool,
    ) {
        // RAW (prev write -> cur read), WAW (prev write -> cur write)
        if self.has_write && (cur_reads || cur_writes) {
            *src_stages |= self.write_stages;
            *flush_gpu_writes = true;
            *invalidate_gpu_reads = true;
        }
        // WAR (prev read -> cur write)
        if self.has_read && cur_writes {
            *src_stages |= self.read_stages;
            if cur_reads {
                *invalidate_gpu_reads = true;
            }
        }
    }

    #[inline]
    fn clear_synced(&mut self, cur_writes: bool) -> bool {
        if cur_writes {
            *self = Self::default();
            false
        } else {
            self.write_stages = 0;
            self.has_write = false;
            self.has_read
        }
    }

    #[inline]
    fn record(&mut self, stage_mask: u32, cur_reads: bool, cur_writes: bool) {
        if cur_reads {
            self.read_stages |= stage_mask;
            self.has_read = true;
        }
        if cur_writes {
            self.write_stages |= stage_mask;
            self.has_write = true;
        }
    }
}

#[inline]
fn heap_ranges_overlap(a_off: u64, a_sz: u64, b_off: u64, b_sz: u64) -> bool {
    let Some(a_end) = a_off.checked_add(a_sz) else {
        return true;
    };
    let Some(b_end) = b_off.checked_add(b_sz) else {
        return true;
    };
    a_off < b_end && b_off < a_end
}

#[inline]
fn extend_range_bounds(min_off: &mut u64, max_end: &mut u64, max_len: &mut u64, off: u64, sz: u64) {
    if let Some(end) = off.checked_add(sz) {
        if off < *min_off {
            *min_off = off;
        }
        if end > *max_end {
            *max_end = end;
        }
        if sz > *max_len {
            *max_len = sz;
        }
    } else {
        // Under `heap_ranges_overlap`, an overflowing range overlaps every query:
        // disable both bbox skips and BTree range narrowing conservatively.
        *min_off = 0;
        *max_end = u64::MAX;
        *max_len = u64::MAX;
    }
}

#[inline]
fn range_disjoint_from_bounds(min_off: u64, max_end: u64, off: u64, sz: u64) -> bool {
    if max_end == 0 {
        return true;
    }
    if sz == 0 {
        return false;
    }
    let Some(end) = off.checked_add(sz) else {
        return false;
    };
    end <= min_off || (max_end < u64::MAX && off >= max_end)
}

#[derive(Debug)]
struct SortedRangeVec {
    entries: Vec<(u64, u64, AccessSummary)>,
    min_off: u64,
    max_end: u64,
    max_len: u64,
}

impl Default for SortedRangeVec {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            min_off: u64::MAX,
            max_end: 0,
            max_len: 0,
        }
    }
}

impl SortedRangeVec {
    #[inline]
    fn reset_bounds(&mut self) {
        self.min_off = u64::MAX;
        self.max_end = 0;
        self.max_len = 0;
    }

    #[inline]
    fn clear(&mut self) {
        self.entries.clear();
        self.reset_bounds();
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    #[inline]
    fn record(&mut self, off: u64, sz: u64, stage_mask: u32, cur_reads: bool, cur_writes: bool) {
        if let Some(last) = self.entries.last_mut() {
            if (off, sz) > (last.0, last.1) {
                let mut s = AccessSummary::default();
                s.record(stage_mask, cur_reads, cur_writes);
                self.entries.push((off, sz, s));
            } else if (off, sz) == (last.0, last.1) {
                last.2.record(stage_mask, cur_reads, cur_writes);
            } else {
                match self.entries.binary_search_by_key(&(off, sz), |&(o, s, _)| (o, s)) {
                    Ok(idx) => {
                        self.entries[idx].2.record(stage_mask, cur_reads, cur_writes);
                    }
                    Err(idx) => {
                        let mut s = AccessSummary::default();
                        s.record(stage_mask, cur_reads, cur_writes);
                        self.entries.insert(idx, (off, sz, s));
                    }
                }
            }
        } else {
            let mut s = AccessSummary::default();
            s.record(stage_mask, cur_reads, cur_writes);
            self.entries.push((off, sz, s));
        }
        extend_range_bounds(&mut self.min_off, &mut self.max_end, &mut self.max_len, off, sz);
    }

    #[inline]
    fn check_all(
        &self,
        cur_reads: bool,
        cur_writes: bool,
        src_stages: &mut u32,
        flush_gpu_writes: &mut bool,
        invalidate_gpu_reads: &mut bool,
    ) {
        for &(_, _, ref summary) in &self.entries {
            summary.check_hazard(
                cur_reads,
                cur_writes,
                src_stages,
                flush_gpu_writes,
                invalidate_gpu_reads,
            );
        }
    }

    #[inline]
    fn clear_all_synced(&mut self, cur_writes: bool) {
        if cur_writes {
            self.clear();
        } else {
            self.entries.retain_mut(|(_, _, s)| s.clear_synced(false));
            if self.entries.is_empty() {
                self.reset_bounds();
            }
        }
    }

    #[inline]
    fn check_overlapping(
        &self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        heap_token: NmResourceToken,
        hr_offset: u64,
        hr_size: u64,
        cur_reads: bool,
        cur_writes: bool,
        src_stages: &mut u32,
        flush_gpu_writes: &mut bool,
        invalidate_gpu_reads: &mut bool,
    ) {
        if range_disjoint_from_bounds(self.min_off, self.max_end, hr_offset, hr_size) {
            return;
        }
        if self.entries.len() == 1 && hr_size > 0 {
            let (off, sz, ref summary) = self.entries[0];
            if heap_ranges_overlap(off, sz, hr_offset, hr_size) {
                summary.check_hazard(
                    cur_reads,
                    cur_writes,
                    src_stages,
                    flush_gpu_writes,
                    invalidate_gpu_reads,
                );
            }
            return;
        }
        if hr_size > 0 && self.max_len < u64::MAX {
            if let Some(hr_end) = hr_offset.checked_add(hr_size) {
                let lo = hr_offset.saturating_sub(self.max_len);
                let start = self.entries.partition_point(|&(o, _, _)| o < lo);
                for &(off, sz, ref summary) in &self.entries[start..] {
                    if off >= hr_end {
                        break;
                    }
                    if heap_ranges_overlap(off, sz, hr_offset, hr_size) {
                        summary.check_hazard(
                            cur_reads,
                            cur_writes,
                            src_stages,
                            flush_gpu_writes,
                            invalidate_gpu_reads,
                        );
                    }
                }
                return;
            }
        }
        for &(off, sz, ref summary) in &self.entries {
            let overlaps = if hr_size > 0 {
                heap_ranges_overlap(off, sz, hr_offset, hr_size)
            } else {
                heap_ranges_overlap(off, sz, hr_offset, 0)
                    || registry.has_ancestor_with_heap_range(token, heap_token, off, sz)
            };
            if overlaps {
                summary.check_hazard(
                    cur_reads,
                    cur_writes,
                    src_stages,
                    flush_gpu_writes,
                    invalidate_gpu_reads,
                );
            }
        }
    }

    #[inline]
    fn clear_overlapping(
        &mut self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        heap_token: NmResourceToken,
        hr_offset: u64,
        hr_size: u64,
        cur_writes: bool,
        drop_overlapping: bool,
        record_same_range: bool,
    ) {
        if range_disjoint_from_bounds(self.min_off, self.max_end, hr_offset, hr_size) {
            return;
        }
        if hr_size > 0 && self.max_len < u64::MAX {
            if let Some(hr_end) = hr_offset.checked_add(hr_size) {
                let lo = hr_offset.saturating_sub(self.max_len);
                let start = self.entries.partition_point(|&(o, _, _)| o < lo);
                let len = self.entries.len();
                let mut write_idx = start;
                let mut i = start;
                while i < len {
                    let (off, sz, _) = self.entries[i];
                    if off >= hr_end {
                        break;
                    }
                    let keep = if heap_ranges_overlap(off, sz, hr_offset, hr_size) {
                        // The caller records this exact range immediately after
                        // clearing. Keep its slot to avoid shifting the tail
                        // out and back in on repeated writes.
                        if record_same_range && (off, sz) == (hr_offset, hr_size) {
                            self.entries[i].2 = AccessSummary::default();
                            true
                        } else if drop_overlapping {
                            false
                        } else {
                            self.entries[i].2.clear_synced(cur_writes)
                        }
                    } else {
                        true
                    };
                    if keep {
                        if write_idx != i {
                            self.entries[write_idx] = self.entries[i];
                        }
                        write_idx += 1;
                    }
                    i += 1;
                }
                if write_idx != i {
                    let tail = len - i;
                    self.entries.copy_within(i..len, write_idx);
                    self.entries.truncate(write_idx + tail);
                }
                if self.entries.is_empty() {
                    self.reset_bounds();
                }
                return;
            }
        }
        self.entries.retain_mut(|&mut (off, sz, ref mut s)| {
            let overlaps = if hr_size > 0 {
                heap_ranges_overlap(off, sz, hr_offset, hr_size)
            } else {
                heap_ranges_overlap(off, sz, hr_offset, 0)
                    || registry.has_ancestor_with_heap_range(token, heap_token, off, sz)
            };
            if overlaps {
                if drop_overlapping {
                    false
                } else {
                    s.clear_synced(cur_writes)
                }
            } else {
                true
            }
        });
        if self.entries.is_empty() {
            self.reset_bounds();
        }
    }
}

#[derive(Debug, Default)]
struct HeapHazardState {
    whole: AccessSummary,
    /// R5: Pooled sorted Vec per-`(offset, size)` summaries for non-zero sub-ranges (`size > 0`) within a single `MTLHeap`,
    /// keeping backing memory across `clear()` -> zero per-CB alloc/free, O(1) monotonic push & disjoint bbox skips.
    ranges: SortedRangeVec,
    /// R5: Pooled sorted Vec subset of `ranges` holding unsynced writes (`has_write == true`).
    written_ranges: SortedRangeVec,
    /// Rare zero-size sub-ranges keyed by `(token, offset)` so distinct siblings at the same offset never collide.
    zero_ranges: FxHashMap<((u64, u32, u16, u16), u64), (NmResourceToken, AccessSummary)>,
    /// Rare unranged children/views of a heap keyed by token so sibling unranged views never alias sub-ranges.
    unranged_children: FxHashMap<(u64, u32, u16, u16), (NmResourceToken, AccessSummary)>,
    /// R16-2: Conservative flags tracking whether any entry in `ranges`/`zero_ranges`/`unranged_children`
    /// has an unsynced write. When `false` and the current access is read-only (`!cur_writes`),
    /// read-after-read can never trigger a hazard -> skips sub-range scans completely!
    any_range_write: bool,
    any_zero_write: bool,
    any_unranged_write: bool,
}

impl HeapHazardState {
    #[inline]
    fn check_subrange_hazards(
        &self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        heap_token: NmResourceToken,
        hr_offset: u64,
        hr_size: u64,
        cur_reads: bool,
        cur_writes: bool,
        src_stages: &mut u32,
        flush_gpu_writes: &mut bool,
        invalidate_gpu_reads: &mut bool,
    ) {
        if !(cur_writes || self.any_range_write) {
            return;
        }
        let target = if cur_writes {
            &self.ranges
        } else {
            &self.written_ranges
        };
        target.check_overlapping(
            registry,
            token,
            heap_token,
            hr_offset,
            hr_size,
            cur_reads,
            cur_writes,
            src_stages,
            flush_gpu_writes,
            invalidate_gpu_reads,
        );
    }
}

/// Tracks RAW, WAR, WAW, and aliased-heap hazards inside a command buffer and emits minimal barriers.
///
/// Uses O(1) root-token hash maps for standalone resources and views (eliminating O(N^2) linear
/// history scans and heap allocations on high-draw WindowServer/desktop frames) and per-heap
/// pooled sorted sub-range vectors with O(1) disjoint bounding boxes for `MTLHeap`-aliased sub-resources.
#[derive(Debug)]
pub struct HazardTracker {
    root_states: FxHashMap<(u64, u32, u16, u16), AccessSummary>,
    heap_states: FxHashMap<(u64, u32), HeapHazardState>,
    heap_state_pool: Vec<HeapHazardState>,
    /// R7: Split domain generation counters (`whole_gen` for standalone roots, `heap_gen` for heaps)
    /// guarding a 256-slot direct-mapped exact RO dedup cache hashed by `(token.id, stage_mask)` so
    /// Vertex and Fragment reads of the same UBO/texture never self-evict each other.
    whole_gen: u64,
    heap_gen: u64,
    ro_cache: [(u64, u32, u16, u16, u32, u32, u64, u8); 256],
    /// R7/v410: 512-slot direct-mapped `(registry_id, domain_epoch, root_key -> AliasDomain)` cache
    /// (O(1) single-slot probe; retained across `clear()`, seeded in `prepare_batch_impl`, invalidated on epoch bump).
    domain_cache: [Option<(u64, u64, (u64, u32, u16, u16), AliasDomain)>; 512],
    cached_reg_id: u64,
    cached_domain_epoch: u64,
}

impl Default for HazardTracker {
    fn default() -> Self {
        Self {
            root_states: FxHashMap::default(),
            heap_states: FxHashMap::default(),
            heap_state_pool: Vec::new(),
            whole_gen: 1,
            heap_gen: 1,
            ro_cache: [(0, 0, 0, 0, 0, 0, 0, 0); 256],
            domain_cache: [None; 512],
            cached_reg_id: 0,
            cached_domain_epoch: 0,
        }
    }
}

impl HazardTracker {
    #[inline]
    fn root_key(tok: NmResourceToken) -> (u64, u32, u16, u16) {
        (tok.id, tok.generation, tok.kind, tok.flags)
    }

    #[inline]
    fn heap_key(tok: NmResourceToken) -> (u64, u32) {
        (tok.id, tok.generation)
    }

    #[inline]
    fn ro_slot(token_id: u64, stage_mask: u32) -> usize {
        let h = token_id
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (stage_mask as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        (h >> 56) as usize
    }

    #[inline]
    fn domain_slot(token_id: u64) -> usize {
        (token_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize
    }

    #[inline]
    pub fn seed_alias_domain(&mut self, reg_id: u64, epoch: u64, token: NmResourceToken, dom: AliasDomain) {
        self.domain_cache[Self::domain_slot(token.id)] = Some((reg_id, epoch, Self::root_key(token), dom));
    }

    #[inline]
    fn lookup_alias_domain(&mut self, registry: RegistryView<'_>, token: NmResourceToken) -> AliasDomain {
        let reg_id = registry.registry_id();
        let epoch = registry.domain_epoch();
        let rkey = Self::root_key(token);
        let idx = Self::domain_slot(token.id);
        if let Some((rid, ep, k, dom)) = self.domain_cache[idx] {
            if rid == reg_id && ep == epoch && k == rkey {
                return dom;
            }
        }
        if let Some(dom) = registry.alias_domain_if_registered(token) {
            self.domain_cache[idx] = Some((reg_id, epoch, rkey, dom));
            dom
        } else {
            AliasDomain::WholeRoot(token)
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.root_states.is_empty() && self.heap_states.is_empty()
    }

    pub fn record_access(
        &mut self,
        registry: &ResourceRegistry,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        self.record_access_inner(RegistryView::Live(registry), token, stage_mask, access_mask, true, true)
    }

    #[inline]
    pub fn record_access_view(
        &mut self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        self.record_access_inner(registry, token, stage_mask, access_mask, true, true)
    }

    /// Inspect prior conflicting accesses (RAW/WAR/WAW) without clearing or mutating history.
    /// Used in pass 1 of pre-pass hazard hoisting so multiple ops/stages referencing the same
    /// resource or overlapping heap sub-ranges all contribute their `dst_stages` to the
    /// coalesced pre-pass barrier.
    pub fn peek_prior_access(
        &mut self,
        registry: &ResourceRegistry,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        self.record_access_inner(RegistryView::Live(registry), token, stage_mask, access_mask, false, false)
    }

    #[inline]
    pub fn peek_prior_access_view(
        &mut self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        self.record_access_inner(registry, token, stage_mask, access_mask, false, false)
    }

    /// Synchronize against prior conflicting accesses (RAW/WAR/WAW) without recording the new access
    /// in history — used in pass 2 of pre-pass hazard hoisting to clear pre-pass history already
    /// satisfied by the coalesced barrier ahead of `NM_CMD_BEGIN_PASS`.
    pub fn sync_prior_access(
        &mut self,
        registry: &ResourceRegistry,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        self.record_access_inner(RegistryView::Live(registry), token, stage_mask, access_mask, true, false)
    }

    #[inline]
    pub fn sync_prior_access_view(
        &mut self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        self.record_access_inner(registry, token, stage_mask, access_mask, true, false)
    }

    /// Record an access into hazard history without emitting or clearing any barrier — used when
    /// committing deferred `MTLDispatchTypeConcurrent` compute encoder accesses into history at
    /// encoder end so subsequent encoders synchronize against all concurrent compute writes.
    pub fn push_access_only(
        &mut self,
        registry: &ResourceRegistry,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) {
        let _ = self.record_access_inner(RegistryView::Live(registry), token, stage_mask, access_mask, false, true);
    }

    #[inline]
    pub fn push_access_only_view(
        &mut self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) {
        let _ = self.record_access_inner(registry, token, stage_mask, access_mask, false, true);
    }

    fn record_access_inner(
        &mut self,
        registry: RegistryView<'_>,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
        clear_history: bool,
        push_access: bool,
    ) -> Option<BarrierRequirement> {
        let mut src_stages = 0u32;
        let mut flush_gpu_writes = false;
        let mut invalidate_gpu_reads = false;

        // R5: Invalidate both `ro_cache` (via whole_gen + heap_gen) and `domain_cache` BEFORE the
        // `ro_cache` fast-path whenever the registry instance or its membership/epoch changed.
        let reg_id = registry.registry_id();
        let dom_epoch = registry.domain_epoch();
        if self.cached_reg_id != reg_id || self.cached_domain_epoch != dom_epoch {
            self.cached_reg_id = reg_id;
            self.cached_domain_epoch = dom_epoch;
            if dom_epoch == 0 {
                self.domain_cache = [None; 512];
            }
            self.whole_gen = self.whole_gen.wrapping_add(1);
            self.heap_gen = self.heap_gen.wrapping_add(1);
            if self.whole_gen == 0 || self.heap_gen == 0 {
                if self.whole_gen == 0 {
                    self.whole_gen = 1;
                }
                if self.heap_gen == 0 {
                    self.heap_gen = 1;
                }
                self.ro_cache = [(0, 0, 0, 0, 0, 0, 0, 0); 256];
            }
        }

        let cur_writes = (access_mask & ACCESS_WRITE) != 0;
        let cur_reads = (access_mask & (ACCESS_READ | ACCESS_EXEC)) != 0;

        // R5 direct-mapped 32-slot RO dedup fast-path (split whole_gen vs heap_gen): O(1) single-slot
        // check instead of linear scan.
        if !cur_writes && (push_access || !clear_history) {
            let (id, g, k, fl, sm, am, cg, dom) = self.ro_cache[Self::ro_slot(token.id, stage_mask)];
            let expected_gen = if dom == 0 { self.whole_gen } else { self.heap_gen };
            if id == token.id
                && g == token.generation
                && k == token.kind
                && fl == token.flags
                && sm == stage_mask
                && am == access_mask
                && cg == expected_gen
            {
                return None;
            }
        }

        let mut domain_is_heap = false;
        let mut touches_cross_domain = false;

        match self.lookup_alias_domain(registry, token) {
            AliasDomain::WholeRoot(root) => {
                let rkey = Self::root_key(root);
                if !push_access && !clear_history {
                    if let Some(entry) = self.root_states.get(&rkey) {
                        entry.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
                    if !self.heap_states.is_empty() {
                        if let Some(state) = self.heap_states.get(&Self::heap_key(root)) {
                            state.whole.check_hazard(
                                cur_reads,
                                cur_writes,
                                &mut src_stages,
                                &mut flush_gpu_writes,
                                &mut invalidate_gpu_reads,
                            );
                            if cur_writes {
                                state.ranges.check_all(
                                    cur_reads,
                                    cur_writes,
                                    &mut src_stages,
                                    &mut flush_gpu_writes,
                                    &mut invalidate_gpu_reads,
                                );
                            } else if state.any_range_write {
                                state.written_ranges.check_all(
                                    cur_reads,
                                    cur_writes,
                                    &mut src_stages,
                                    &mut flush_gpu_writes,
                                    &mut invalidate_gpu_reads,
                                );
                            }
                            if !state.zero_ranges.is_empty() && (cur_writes || state.any_zero_write) {
                                for (_, summary) in state.zero_ranges.values() {
                                    summary.check_hazard(
                                        cur_reads,
                                        cur_writes,
                                        &mut src_stages,
                                        &mut flush_gpu_writes,
                                        &mut invalidate_gpu_reads,
                                    );
                                }
                            }
                        }
                    }
                    return if src_stages != 0 {
                        Some(BarrierRequirement {
                            src_stages,
                            dst_stages: stage_mask,
                            flush_gpu_writes,
                            invalidate_gpu_reads,
                        })
                    } else {
                        None
                    };
                }
                let entry = self.root_states.entry(rkey).or_default();
                entry.check_hazard(
                    cur_reads,
                    cur_writes,
                    &mut src_stages,
                    &mut flush_gpu_writes,
                    &mut invalidate_gpu_reads,
                );
                let has_subranges = if !self.heap_states.is_empty() {
                    if let Some(state) = self.heap_states.get(&Self::heap_key(root)) {
                    state.whole.check_hazard(
                        cur_reads,
                        cur_writes,
                        &mut src_stages,
                        &mut flush_gpu_writes,
                        &mut invalidate_gpu_reads,
                    );
                    if cur_writes {
                        state.ranges.check_all(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    } else if state.any_range_write {
                        state.written_ranges.check_all(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
                    if !state.zero_ranges.is_empty() && (cur_writes || state.any_zero_write) {
                        for (_, summary) in state.zero_ranges.values() {
                            summary.check_hazard(
                                cur_reads,
                                cur_writes,
                                &mut src_stages,
                                &mut flush_gpu_writes,
                                &mut invalidate_gpu_reads,
                            );
                        }
                    }
                    true
                    } else {
                        false
                    }
                } else {
                    false
                };
                touches_cross_domain = has_subranges;
                if clear_history && src_stages != 0 {
                    entry.clear_synced(cur_writes);
                    if has_subranges {
                        if let Some(state) = self.heap_states.get_mut(&Self::heap_key(root)) {
                            state.whole.clear_synced(cur_writes);
                            state.ranges.clear_all_synced(cur_writes);
                            state.written_ranges.clear();
                            state.zero_ranges.retain(|_, (_, s)| s.clear_synced(cur_writes));
                            state.any_range_write = false;
                            state.any_zero_write = false;
                        }
                    }
                }
                if push_access {
                    entry.record(stage_mask, cur_reads, cur_writes);
                }
            }
            AliasDomain::WholeHeap(heap_tok) => {
                domain_is_heap = true;
                touches_cross_domain = self.root_states.contains_key(&Self::root_key(heap_tok));
                let hkey = Self::heap_key(heap_tok);
                let pool = &mut self.heap_state_pool;
                let state = self
                    .heap_states
                    .entry(hkey)
                    .or_insert_with(|| pool.pop().unwrap_or_default());
                state.whole.check_hazard(
                    cur_reads,
                    cur_writes,
                    &mut src_stages,
                    &mut flush_gpu_writes,
                    &mut invalidate_gpu_reads,
                );
                if cur_writes {
                    state.ranges.check_all(
                        cur_reads,
                        cur_writes,
                        &mut src_stages,
                        &mut flush_gpu_writes,
                        &mut invalidate_gpu_reads,
                    );
                } else if state.any_range_write {
                    state.written_ranges.check_all(
                        cur_reads,
                        cur_writes,
                        &mut src_stages,
                        &mut flush_gpu_writes,
                        &mut invalidate_gpu_reads,
                    );
                }
                if !state.zero_ranges.is_empty() && (cur_writes || state.any_zero_write) {
                    for (_, summary) in state.zero_ranges.values() {
                        summary.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
                }
                if !state.unranged_children.is_empty() && (cur_writes || state.any_unranged_write) {
                    for (_, summary) in state.unranged_children.values() {
                        summary.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
                }
                if clear_history && src_stages != 0 {
                    state.whole.clear_synced(cur_writes);
                    state.ranges.clear_all_synced(cur_writes);
                    state.written_ranges.clear();
                    state.zero_ranges.retain(|_, (_, s)| s.clear_synced(cur_writes));
                    state
                        .unranged_children
                        .retain(|_, (_, s)| s.clear_synced(cur_writes));
                    state.any_range_write = false;
                    state.any_zero_write = false;
                    state.any_unranged_write = false;
                }
                if push_access {
                    state.whole.record(stage_mask, cur_reads, cur_writes);
                }
            }
            AliasDomain::HeapUnrangedChild { heap_token, .. } => {
                domain_is_heap = true;
                touches_cross_domain = self.root_states.contains_key(&Self::root_key(heap_token));
                let hkey = Self::heap_key(heap_token);
                let pool = &mut self.heap_state_pool;
                let state = self
                    .heap_states
                    .entry(hkey)
                    .or_insert_with(|| pool.pop().unwrap_or_default());
                state.whole.check_hazard(
                    cur_reads,
                    cur_writes,
                    &mut src_stages,
                    &mut flush_gpu_writes,
                    &mut invalidate_gpu_reads,
                );
                for &(prev_tok, summary) in state.unranged_children.values() {
                    if prev_tok == token || registry.resources_alias(prev_tok, token) {
                        summary.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
                }
                if clear_history && src_stages != 0 {
                    state.whole.clear_synced(cur_writes);
                    state.unranged_children.retain(|_, &mut (pt, ref mut s)| {
                        if pt == token || registry.resources_alias(pt, token) {
                            s.clear_synced(cur_writes)
                        } else {
                            true
                        }
                    });
                }
                if push_access {
                    state
                        .unranged_children
                        .entry(Self::root_key(token))
                        .or_insert((token, AccessSummary::default()))
                        .1
                        .record(stage_mask, cur_reads, cur_writes);
                    if cur_writes {
                        state.any_unranged_write = true;
                    }
                }
            }
            AliasDomain::HeapRange(hr) => {
                domain_is_heap = true;
                if let Some(whole_root_entry) = self.root_states.get(&Self::root_key(hr.heap_token)) {
                    touches_cross_domain = true;
                    whole_root_entry.check_hazard(
                        cur_reads,
                        cur_writes,
                        &mut src_stages,
                        &mut flush_gpu_writes,
                        &mut invalidate_gpu_reads,
                    );
                }
                let hkey = Self::heap_key(hr.heap_token);
                if !push_access && !clear_history {
                    if let Some(state) = self.heap_states.get(&hkey) {
                        state.whole.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                        state.check_subrange_hazards(
                            registry,
                            token,
                            hr.heap_token,
                            hr.offset,
                            hr.size,
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                        if !state.zero_ranges.is_empty() && (cur_writes || state.any_zero_write) {
                            for (&(_, z_off), &(prev_tok, summary)) in &state.zero_ranges {
                                let aliases = if hr.size > 0 {
                                    heap_ranges_overlap(hr.offset, hr.size, z_off, 0)
                                        || registry.resources_alias(prev_tok, token)
                                } else {
                                    prev_tok == token || registry.resources_alias(prev_tok, token)
                                };
                                if aliases {
                                    summary.check_hazard(
                                        cur_reads,
                                        cur_writes,
                                        &mut src_stages,
                                        &mut flush_gpu_writes,
                                        &mut invalidate_gpu_reads,
                                    );
                                }
                            }
                        }
                        if !state.unranged_children.is_empty() && (cur_writes || state.any_unranged_write) {
                            for &(prev_tok, summary) in state.unranged_children.values() {
                                if registry.resources_alias(prev_tok, token) {
                                    summary.check_hazard(
                                        cur_reads,
                                        cur_writes,
                                        &mut src_stages,
                                        &mut flush_gpu_writes,
                                        &mut invalidate_gpu_reads,
                                    );
                                }
                            }
                        }
                    }
                    return if src_stages != 0 {
                        Some(BarrierRequirement {
                            src_stages,
                            dst_stages: stage_mask,
                            flush_gpu_writes,
                            invalidate_gpu_reads,
                        })
                    } else {
                        None
                    };
                }
                let state_opt = if push_access {
                    let pool = &mut self.heap_state_pool;
                    Some(
                        self.heap_states
                            .entry(hkey)
                            .or_insert_with(|| pool.pop().unwrap_or_default()),
                    )
                } else {
                    self.heap_states.get_mut(&hkey)
                };
                if let Some(state) = state_opt {
                state.whole.check_hazard(
                    cur_reads,
                    cur_writes,
                    &mut src_stages,
                    &mut flush_gpu_writes,
                    &mut invalidate_gpu_reads,
                );
                state.check_subrange_hazards(
                    registry,
                    token,
                    hr.heap_token,
                    hr.offset,
                    hr.size,
                    cur_reads,
                    cur_writes,
                    &mut src_stages,
                    &mut flush_gpu_writes,
                    &mut invalidate_gpu_reads,
                );
                if !state.zero_ranges.is_empty() && (cur_writes || state.any_zero_write) {
                    for (&(_, z_off), &(prev_tok, summary)) in &state.zero_ranges {
                        let aliases = if hr.size > 0 {
                            heap_ranges_overlap(hr.offset, hr.size, z_off, 0)
                                || registry.resources_alias(prev_tok, token)
                        } else {
                            prev_tok == token || registry.resources_alias(prev_tok, token)
                        };
                        if aliases {
                            summary.check_hazard(
                                cur_reads,
                                cur_writes,
                                &mut src_stages,
                                &mut flush_gpu_writes,
                                &mut invalidate_gpu_reads,
                            );
                        }
                    }
                }
                if !state.unranged_children.is_empty() && (cur_writes || state.any_unranged_write) {
                    for &(prev_tok, summary) in state.unranged_children.values() {
                        if registry.resources_alias(prev_tok, token) {
                            summary.check_hazard(
                                cur_reads,
                                cur_writes,
                                &mut src_stages,
                                &mut flush_gpu_writes,
                                &mut invalidate_gpu_reads,
                            );
                        }
                    }
                }
                if clear_history && src_stages != 0 {
                    if let Some(whole_root_entry) =
                        self.root_states.get_mut(&Self::root_key(hr.heap_token))
                    {
                        whole_root_entry.clear_synced(cur_writes);
                    }
                    state.whole.clear_synced(cur_writes);
                    if !state.unranged_children.is_empty() {
                        state.unranged_children.retain(|_, &mut (prev_tok, ref mut s)| {
                            if registry.resources_alias(prev_tok, token) {
                                s.clear_synced(cur_writes)
                            } else {
                                true
                            }
                        });
                    }
                    state.ranges.clear_overlapping(
                        registry,
                        token,
                        hr.heap_token,
                        hr.offset,
                        hr.size,
                        cur_writes,
                        false,
                        push_access && cur_writes,
                    );
                    if !state.written_ranges.is_empty() {
                        state.written_ranges.clear_overlapping(
                            registry,
                            token,
                            hr.heap_token,
                            hr.offset,
                            hr.size,
                            cur_writes,
                            true,
                            push_access && cur_writes,
                        );
                        state.any_range_write = !state.written_ranges.is_empty();
                    }
                    if !state.zero_ranges.is_empty() {
                        state.zero_ranges.retain(|&(_, z_off), &mut (prev_tok, ref mut s)| {
                            let aliases = if hr.size > 0 {
                                heap_ranges_overlap(hr.offset, hr.size, z_off, 0)
                                    || registry.resources_alias(prev_tok, token)
                            } else {
                                prev_tok == token || registry.resources_alias(prev_tok, token)
                            };
                            if aliases {
                                s.clear_synced(cur_writes)
                            } else {
                                true
                            }
                        });
                    }
                }
                if push_access {
                    if hr.size > 0 {
                        state
                            .ranges
                            .record(hr.offset, hr.size, stage_mask, cur_reads, cur_writes);
                        if cur_writes {
                            state
                                .written_ranges
                                .record(hr.offset, hr.size, stage_mask, cur_reads, cur_writes);
                            state.any_range_write = true;
                        }
                    } else {
                        state
                            .zero_ranges
                            .entry((Self::root_key(token), hr.offset))
                            .or_insert((token, AccessSummary::default()))
                            .1
                            .record(stage_mask, cur_reads, cur_writes);
                        if cur_writes {
                            state.any_zero_write = true;
                        }
                    }
                }
                } else if clear_history && src_stages != 0 {
                    // `whole_root_entry` hit even when no subrange state existed yet: clear synced root history.
                    if let Some(whole_root_entry) =
                        self.root_states.get_mut(&Self::root_key(hr.heap_token))
                    {
                        whole_root_entry.clear_synced(cur_writes);
                    }
                }
            }
        }

        if cur_writes || (clear_history && src_stages != 0) {
            let bump_whole = !domain_is_heap || touches_cross_domain;
            let bump_heap = domain_is_heap || touches_cross_domain;
            if bump_whole {
                self.whole_gen = self.whole_gen.wrapping_add(1);
                if self.whole_gen == 0 {
                    self.whole_gen = 1;
                    for slot in &mut self.ro_cache {
                        if slot.7 == 0 {
                            *slot = (0, 0, 0, 0, 0, 0, 0, 0);
                        }
                    }
                }
            }
            if bump_heap {
                self.heap_gen = self.heap_gen.wrapping_add(1);
                if self.heap_gen == 0 {
                    self.heap_gen = 1;
                    for slot in &mut self.ro_cache {
                        if slot.7 != 0 {
                            *slot = (0, 0, 0, 0, 0, 0, 0, 0);
                        }
                    }
                }
            }
        } else if push_access && src_stages == 0 {
            let dom: u8 = if domain_is_heap || touches_cross_domain { 1 } else { 0 };
            let mgen = if dom == 0 { self.whole_gen } else { self.heap_gen };
            let idx = Self::ro_slot(token.id, stage_mask);
            self.ro_cache[idx] = (
                token.id,
                token.generation,
                token.kind,
                token.flags,
                stage_mask,
                access_mask,
                mgen,
                dom,
            );
        }

        if src_stages != 0 {
            Some(BarrierRequirement {
                src_stages,
                dst_stages: stage_mask,
                flush_gpu_writes,
                invalidate_gpu_reads,
            })
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        if !self.root_states.is_empty() {
            self.root_states.clear();
        }
        // `domain_cache` entries are tagged with `(registry_id, domain_epoch)` and invalidated in
        // `record_access_inner` whenever either changes, so skipping zero-fill here preserves warm
        // alias-domain hits across submits.
        self.whole_gen = self.whole_gen.wrapping_add(1);
        self.heap_gen = self.heap_gen.wrapping_add(1);
        if self.whole_gen == 0 || self.heap_gen == 0 {
            if self.whole_gen == 0 {
                self.whole_gen = 1;
            }
            if self.heap_gen == 0 {
                self.heap_gen = 1;
            }
            self.ro_cache = [(0, 0, 0, 0, 0, 0, 0, 0); 256];
        }
        for (_, mut st) in self.heap_states.drain() {
            if self.heap_state_pool.len() < 128
                && st.ranges.capacity() <= 8192
                && st.written_ranges.capacity() <= 1024
                && st.zero_ranges.capacity() <= 256
                && st.unranged_children.capacity() <= 256
            {
                st.whole = AccessSummary::default();
                st.ranges.clear();
                st.written_ranges.clear();
                st.zero_ranges.clear();
                st.unranged_children.clear();
                st.any_range_write = false;
                st.any_zero_write = false;
                st.any_unranged_write = false;
                self.heap_state_pool.push(st);
            }
        }
    }
}

/// Validates a fence dependency against expected backend domain and active context generation.
pub fn validate_fence_dependency(
    dep: &NmFenceDependency,
    expected_backend: u32,
    min_generation: u64,
) -> Result<(), &'static str> {
    if dep.token.backend_kind != expected_backend {
        return Err("fence backend_kind mismatch");
    }
    if dep.token.generation < min_generation {
        return Err("stale pre-reset fence generation");
    }
    if dep.op_kind == FenceOpKind::Invalid as u32 || dep.op_kind > FenceOpKind::EventWait as u32 {
        return Err("invalid fence op_kind");
    }
    Ok(())
}

#[cfg(test)]
impl HazardTracker {
    pub(crate) fn debug_heap_state_count(&self) -> usize {
        self.heap_states.len()
    }
    pub(crate) fn debug_heap_pool_len(&self) -> usize {
        self.heap_state_pool.len()
    }
    pub(crate) fn debug_total_written_ranges(&self) -> usize {
        self.heap_states.values().map(|s| s.written_ranges.len()).sum()
    }
}

#[cfg(test)]
mod sorted_range_tests {
    use super::*;

    #[test]
    fn overwriting_an_exact_range_matches_removal_then_insertion() {
        let registry = ResourceRegistry::new(1, crate::MemoryLimits::default());
        let registry = RegistryView::Live(&registry);
        let token = NmResourceToken { id: 1, generation: 1, kind: 0, flags: 0 };
        for drop_overlapping in [false, true] {
            let run = |reuse_slot| {
                let mut vec = SortedRangeVec::default();
                vec.record(0, 32, 1, false, true); // Adjacent on the left.
                vec.record(32, 32, 2, true, true); // Exact match with stale stages.
                vec.record(32, 16, 4, false, true); // Same start, different length.
                vec.record(48, 32, 8, true, true); // Partial overlap.
                vec.record(80, 32, 16, false, true); // Disjoint on the right.
                vec.clear_overlapping(registry, token, token, 32, 32, true, drop_overlapping, reuse_slot);
                vec.record(32, 32, 32, false, true);
                vec
            };
            let baseline = run(false);
            let reused = run(true);
            assert_eq!(reused.entries.len(), 3);
            assert_eq!(format!("{:?}", reused.entries), format!("{:?}", baseline.entries));
        }
    }
}
