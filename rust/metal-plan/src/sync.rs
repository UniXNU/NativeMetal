//! Rule 5: Queue ordering, Event/Fence dependencies, RAW/WAR/WAW + Heap-Aliasing hazard tracking,
//! and backend-contract-driven CPU/GPU cache ownership (planner NEVER guesses cache flush rules).

use crate::FxHashMap;

use native_metal_schema::{
    visibility_flags, CoherencyMode, FenceOpKind, NmFenceDependency, NmResourceDescriptor,
    NmResourceToken,
};

use crate::resource::{AliasDomain, ResourceRegistry};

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
}

impl CacheOwnershipTracker {
    pub fn mark_cpu_written(&mut self, token: NmResourceToken) {
        self.owners.insert(token.id, CacheOwner::CpuDirty);
    }

    pub fn mark_gpu_written(&mut self, token: NmResourceToken) {
        self.owners.insert(token.id, CacheOwner::GpuDirty);
    }

    pub fn remove(&mut self, token: NmResourceToken) {
        self.owners.remove(&token.id);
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
        let owner = self.owners.get(&desc.token.id).copied().unwrap_or(CacheOwner::Clean);
        let needs_clean = (desc.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
            != 0
            || desc.visibility.coherency_mode == CoherencyMode::HostImportExplicitMaint as u32;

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
        if is_verified_managed_nocopy {
            return CacheAction::None;
        }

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
            self.owners.insert(desc.token.id, CacheOwner::GpuDirty);
        } else if matches!(action, CacheAction::MakeGpuVisible(_)) {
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
            CacheAction::MakeCpuVisible(desc.token)
        } else {
            if owner == CacheOwner::GpuDirty {
                self.owners.insert(desc.token.id, CacheOwner::Clean);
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

#[derive(Debug, Default)]
struct HeapHazardState {
    whole: AccessSummary,
    /// Deduplicated per-`(offset, size)` summaries for non-zero sub-ranges (`size > 0`) within a single `MTLHeap`.
    ranges: FxHashMap<(u64, u64), AccessSummary>,
    /// R3: Subset of `ranges` that currently hold an unsynced write (`has_write == true`), so
    /// read-only sub-range checks (`!cur_writes`) scan O(written) instead of all read slices.
    written_ranges: FxHashMap<(u64, u64), AccessSummary>,
    /// Rare zero-size sub-ranges keyed by `(token, offset)` so distinct siblings at the same offset never collide.
    zero_ranges: FxHashMap<((u64, u32, u16, u16), u64), (NmResourceToken, AccessSummary)>,
    /// Rare unranged children/views of a heap keyed by token so sibling unranged views never alias sub-ranges.
    unranged_children: FxHashMap<(u64, u32, u16, u16), (NmResourceToken, AccessSummary)>,
    /// R16-2: Conservative flags tracking whether any entry in `ranges`/`zero_ranges`/`unranged_children`
    /// has an unsynced write. When `false` and the current access is read-only (`!cur_writes`),
    /// read-after-read can never trigger a hazard -> skips O(K) hash-map scan completely!
    any_range_write: bool,
    any_zero_write: bool,
    any_unranged_write: bool,
}

/// Tracks RAW, WAR, WAW, and aliased-heap hazards inside a command buffer and emits minimal barriers.
///
/// Uses O(1) root-token hash maps for standalone resources and views (eliminating O(N^2) linear
/// history scans and heap allocations on high-draw WindowServer/desktop frames) and per-heap
/// deduplicated sub-range maps for `MTLHeap`-aliased sub-resources.
#[derive(Debug)]
pub struct HazardTracker {
    root_states: FxHashMap<(u64, u32, u16, u16), AccessSummary>,
    heap_states: FxHashMap<(u64, u32), HeapHazardState>,
    heap_state_pool: Vec<HeapHazardState>,
    /// R3: Bumped on every write, barrier clear, or reset; guards the 8-slot exact RO dedup cache.
    mutation_gen: u64,
    ro_cache: [(u64, u32, u16, u16, u32, u32, u64); 8],
    ro_next: usize,
}

impl Default for HazardTracker {
    fn default() -> Self {
        Self {
            root_states: FxHashMap::default(),
            heap_states: FxHashMap::default(),
            heap_state_pool: Vec::new(),
            mutation_gen: 1,
            ro_cache: [(0, 0, 0, 0, 0, 0, 0); 8],
            ro_next: 0,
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

    pub fn record_access(
        &mut self,
        registry: &ResourceRegistry,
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
        self.record_access_inner(registry, token, stage_mask, access_mask, true, false)
    }

    fn record_access_inner(
        &mut self,
        registry: &ResourceRegistry,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
        clear_history: bool,
        push_access: bool,
    ) -> Option<BarrierRequirement> {
        let mut src_stages = 0u32;
        let mut flush_gpu_writes = false;
        let mut invalidate_gpu_reads = false;

        let cur_writes = (access_mask & ACCESS_WRITE) != 0;
        let cur_reads = (access_mask & (ACCESS_READ | ACCESS_EXEC)) != 0;

        // R3 exact RO dedup fast-path: if an identical read-only `(token, stage_mask, access_mask)`
        // was already recorded cleanly (`src_stages == 0`) since the last write/clear, re-checking or
        // re-recording is guaranteed to produce `None` and leave all summaries bitwise identical.
        if !cur_writes && (push_access || !clear_history) {
            let mgen = self.mutation_gen;
            let key = (
                token.id,
                token.generation,
                token.kind,
                token.flags,
                stage_mask,
                access_mask,
                mgen,
            );
            for slot in &self.ro_cache {
                if *slot == key {
                    return None;
                }
            }
        }

        match registry.alias_domain(token) {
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
                                for summary in state.ranges.values() {
                                    summary.check_hazard(
                                        cur_reads,
                                        cur_writes,
                                        &mut src_stages,
                                        &mut flush_gpu_writes,
                                        &mut invalidate_gpu_reads,
                                    );
                                }
                            } else if state.any_range_write {
                                for summary in state.written_ranges.values() {
                                    summary.check_hazard(
                                        cur_reads,
                                        cur_writes,
                                        &mut src_stages,
                                        &mut flush_gpu_writes,
                                        &mut invalidate_gpu_reads,
                                    );
                                }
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
                    if cur_writes || state.any_range_write {
                        for summary in state.ranges.values() {
                            summary.check_hazard(
                                cur_reads,
                                cur_writes,
                                &mut src_stages,
                                &mut flush_gpu_writes,
                                &mut invalidate_gpu_reads,
                            );
                        }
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
                if clear_history && src_stages != 0 {
                    entry.clear_synced(cur_writes);
                    if has_subranges {
                        if let Some(state) = self.heap_states.get_mut(&Self::heap_key(root)) {
                            state.whole.clear_synced(cur_writes);
                            state.ranges.retain(|_, s| s.clear_synced(cur_writes));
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
                    for summary in state.ranges.values() {
                        summary.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
                } else if state.any_range_write {
                    for summary in state.written_ranges.values() {
                        summary.check_hazard(
                            cur_reads,
                            cur_writes,
                            &mut src_stages,
                            &mut flush_gpu_writes,
                            &mut invalidate_gpu_reads,
                        );
                    }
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
                    state.ranges.retain(|_, s| s.clear_synced(cur_writes));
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
                if let Some(whole_root_entry) = self.root_states.get(&Self::root_key(hr.heap_token)) {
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
                        if cur_writes || state.any_range_write {
                            let iter_map = if cur_writes {
                                &state.ranges
                            } else {
                                &state.written_ranges
                            };
                            for (&(off, sz), summary) in iter_map {
                                let overlaps = if hr.size > 0 {
                                    heap_ranges_overlap(off, sz, hr.offset, hr.size)
                                } else {
                                    heap_ranges_overlap(off, sz, hr.offset, 0)
                                        || registry.has_ancestor_with_heap_range(token, hr.heap_token, off, sz)
                                };
                                if overlaps {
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
                if cur_writes || state.any_range_write {
                    let iter_map = if cur_writes {
                        &state.ranges
                    } else {
                        &state.written_ranges
                    };
                    for (&(off, sz), summary) in iter_map {
                        let overlaps = if hr.size > 0 {
                            heap_ranges_overlap(off, sz, hr.offset, hr.size)
                        } else {
                            heap_ranges_overlap(off, sz, hr.offset, 0)
                                || registry.has_ancestor_with_heap_range(token, hr.heap_token, off, sz)
                        };
                        if overlaps {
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
                    state.ranges.retain(|&(off, sz), s| {
                        let overlaps = if hr.size > 0 {
                            heap_ranges_overlap(off, sz, hr.offset, hr.size)
                        } else {
                            heap_ranges_overlap(off, sz, hr.offset, 0)
                                || registry.has_ancestor_with_heap_range(
                                    token,
                                    hr.heap_token,
                                    off,
                                    sz,
                                )
                        };
                        if overlaps {
                            s.clear_synced(cur_writes)
                        } else {
                            true
                        }
                    });
                    if !state.written_ranges.is_empty() {
                        state.written_ranges.retain(|&(off, sz), _| {
                            let overlaps = if hr.size > 0 {
                                heap_ranges_overlap(off, sz, hr.offset, hr.size)
                            } else {
                                heap_ranges_overlap(off, sz, hr.offset, 0)
                                    || registry.has_ancestor_with_heap_range(
                                        token,
                                        hr.heap_token,
                                        off,
                                        sz,
                                    )
                            };
                            !overlaps
                        });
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
                            .entry((hr.offset, hr.size))
                            .or_default()
                            .record(stage_mask, cur_reads, cur_writes);
                        if cur_writes {
                            state
                                .written_ranges
                                .entry((hr.offset, hr.size))
                                .or_default()
                                .record(stage_mask, cur_reads, cur_writes);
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
            self.mutation_gen = self.mutation_gen.wrapping_add(1);
            if self.mutation_gen == 0 {
                self.mutation_gen = 1;
                self.ro_cache = [(0, 0, 0, 0, 0, 0, 0); 8];
            }
        } else if push_access && src_stages == 0 {
            let idx = self.ro_next;
            self.ro_cache[idx] = (
                token.id,
                token.generation,
                token.kind,
                token.flags,
                stage_mask,
                access_mask,
                self.mutation_gen,
            );
            self.ro_next = (idx + 1) & 7;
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
        self.root_states.clear();
        self.mutation_gen = self.mutation_gen.wrapping_add(1);
        if self.mutation_gen == 0 {
            self.mutation_gen = 1;
            self.ro_cache = [(0, 0, 0, 0, 0, 0, 0); 8];
        }
        for (_, mut st) in self.heap_states.drain() {
            if self.heap_state_pool.len() < 16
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
