// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Rules 1, 2, 3, 4, 7, 8: Resource lifecycle, Heap aliasing, Bindless descriptor pool,
//! `useResource`/`useHeap` residency leases, completion-gated retirement, and bounded memory pools.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::{bloom512_insert, bloom512_may_contain, AtomicBloom128K, FxHashMap};

use native_metal_schema::{
    visibility_flags, CoherencyMode, ImageLayout, NmFenceToken, NmGpuAddress,
    NmResourceDescriptor, NmResourceToken, NmRetireRecord, NmVisibilityContract, ResourceKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryLimits {
    pub max_resident_bytes: u64,
    pub max_inflight_batches: usize,
    pub max_reclaimable_pool_bytes: u64,
    pub max_bindless_descriptors: u32,
}

impl Default for MemoryLimits {
    fn default() -> Self {
        Self {
            max_resident_bytes: 512 * 1024 * 1024,         // 512 MiB default cap
            max_inflight_batches: 64,
            max_reclaimable_pool_bytes: 128 * 1024 * 1024, // 128 MiB bounded reclaim pool
            max_bindless_descriptors: 16_384,
        }
    }
}

/// Memory breakdown matching `06_FINAL_ACCEPTANCE_MATRIX.md` Section 7.2.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MemoryAccounting {
    pub allocated_bytes: u64,
    pub resident_bytes: u64,
    pub inflight_bytes: u64,
    pub reclaimable_bytes: u64,
    pub retired_count: u64,
    pub active_resource_count: usize,
    pub external_iosurface_count: usize,
    pub external_iosurface_bytes: u64,
    pub bindless_slots_live: u32,
    pub bindless_slots_pending_retire: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceLifecycleState {
    Live,
    PendingDestroy,
    Destroyed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapSubRange {
    pub heap_token: NmResourceToken,
    pub offset: u64,
    pub size: u64,
}

impl HeapSubRange {
    pub const fn overlaps(&self, other: &Self) -> bool {
        if self.heap_token.id != other.heap_token.id
            || self.heap_token.generation != other.heap_token.generation
        {
            return false;
        }
        let Some(a_end) = self.offset.checked_add(self.size) else {
            return true;
        };
        let Some(b_end) = other.offset.checked_add(other.size) else {
            return true;
        };
        self.offset < b_end && other.offset < a_end
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasDomain {
    /// Standalone resource or view tree rooted at a non-heap backing resource.
    WholeRoot(NmResourceToken),
    /// An `MTLHeap` itself (aliases every sub-resource and direct view rooted at this heap).
    WholeHeap(NmResourceToken),
    /// A non-range child/view rooted at a heap (aliases only `WholeHeap(heap_token)` and its own subtree).
    HeapUnrangedChild {
        heap_token: NmResourceToken,
        subtree_root: NmResourceToken,
    },
    /// Specific sub-range (or view thereof) within `range.heap_token`.
    HeapRange(HeapSubRange),
}

/// Inline-first per-domain fence tracker (R14-1A): 99.9% of resources are only touched on
/// one fence domain (`first`), avoiding a heap-allocated `BTreeMap` per resource on every commit
/// and completion retirement. Multi-domain resources spill cleanly into `extra`.
#[derive(Debug, Default, Clone)]
pub struct LastUseFences {
    first: Option<(u64, NmFenceToken)>,
    extra: Option<Box<FxHashMap<u64, NmFenceToken>>>,
}

impl LastUseFences {
    #[inline(always)]
    pub fn record(&mut self, domain_key: u64, fence: NmFenceToken) {
        if let Some((dk, ref mut existing)) = self.first {
            if dk == domain_key {
                if fence.value > existing.value {
                    *existing = fence;
                }
                return;
            }
        } else if self.extra.is_none() {
            self.first = Some((domain_key, fence));
            return;
        }
        let map = self.extra.get_or_insert_with(|| Box::new(FxHashMap::default()));
        map.entry(domain_key)
            .and_modify(|existing| {
                if fence.value > existing.value {
                    *existing = fence;
                }
            })
            .or_insert(fence);
    }

    #[inline(always)]
    pub fn retain_unreached(&mut self, completed_fence: &NmFenceToken) {
        if let Some((_, f)) = self.first {
            if f.is_reached_by(completed_fence) {
                self.first = None;
            }
        }
        if let Some(ref mut map) = self.extra {
            map.retain(|_, f| !f.is_reached_by(completed_fence));
            if self.first.is_none() && map.len() == 1 {
                if let Some((k, v)) = map.drain().next() {
                    self.first = Some((k, v));
                }
            }
            if map.is_empty() {
                self.extra = None;
            }
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.first.is_none() && self.extra.as_ref().map_or(true, |m| m.is_empty())
    }

    #[inline]
    pub fn clear(&mut self) {
        self.first = None;
        self.extra = None;
    }

    #[inline]
    pub fn for_each_fence(&self, mut f: impl FnMut(NmFenceToken)) {
        if let Some((_, fence)) = self.first {
            f(fence);
        }
        if let Some(ref map) = self.extra {
            for &fence in map.values() {
                f(fence);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplicitUbwcMeta {
    pub pixel_va: u64,
    pub flag_va: u64,
    pub flag_pitch: u32,
    pub flag_layer_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UbwcFlagInitTarget {
    pub owner_token: NmResourceToken,
    pub flag_va: u64,
    pub flag_bytes: u64,
    /// True for single-mip, single-slice non-depth color UBWC_4 surfaces eligible for A2D clear(0).
    pub can_clear_color: bool,
    /// Pixel/data VA to zero-fill via hardware A2D `BlitFillBuffer(0)` when `!can_clear_color`
    /// (multi-mip/multi-slice `UBWC_4` pixel planes, or non-UBWC `NO_CPU_MAP`/`Private` pooled textures).
    pub zero_va: u64,
    /// Byte length of the pixel/data region to zero-fill (`0` if none).
    pub zero_bytes: u64,
    /// True when a full-surface `LoadAction::Clear` or full-surface blit overwrite on `owner_token`
    /// covers 100% of `[zero_va..zero_va+zero_bytes)` (0-command fast path for single-mip/single-slice RTs).
    pub full_write_skips_zero: bool,
}

#[derive(Debug, Clone)]
pub struct ManagedResource {
    pub descriptor: NmResourceDescriptor,
    pub state: ResourceLifecycleState,
    pub active_leases: u32,
    /// Per-domain max in-flight fence (`(domain_kind << 32) | domain_id -> NmFenceToken`),
    /// preventing cross-queue fence ordering confusion during out-of-order retirement.
    pub last_use_fences: LastUseFences,
    pub parent_token: Option<NmResourceToken>,
    pub heap_range: Option<HeapSubRange>,
    /// Precomputed root ancestor along the immutable `parent_token` chain (zero hot-path walk).
    pub root_token: NmResourceToken,
    /// Precomputed `root_token.kind == ResourceKind::Heap`.
    pub root_is_heap: bool,
    /// Precomputed innermost `HeapSubRange` normalized to the root heap (zero hot-path walk).
    pub effective_heap_range: Option<HeapSubRange>,
    /// Precomputed alias domain for O(1) hazard and aliasing queries.
    pub alias_domain: AliasDomain,
    pub aliasable: bool,
    /// Explicit per-mip / per-slice UBWC 4.0 addresses for multi-mip (`TILE_ALL`) textures & views.
    pub explicit_ubwc: Option<ExplicitUbwcMeta>,
    /// Logical byte size requested by the latest `redescribe_live_for_reuse()` call (0 = full BO).
    /// Allows size-bucketed `NO_CPU_MAP` UBWC 4.0 BOs (larger physical BOs reused for smaller
    /// transient resize targets) to keep exact single-slice `ubwc_flag_init_target` geometry.
    pub logical_size_bytes: u64,
    /// True for newly sub-allocated `MTLHeap` UBWC_4 textures or recycled `NO_CPU_MAP`/`Private`
    /// pooled textures whose flag/pixel planes need lazy GPU initialization on first use.
    pub needs_ubwc_flag_init: bool,
    /// True when a non-UBWC pooled texture marked `needs_ubwc_flag_init` is single-mip/single-slice
    /// so a full-surface `LoadAction::Clear` or full-surface blit overwrite safely skips GPU zero-fill.
    pub zero_init_single_surface: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceError {
    InvalidToken,
    DuplicateToken(NmResourceToken),
    StaleGeneration { expected: u64, got: u64 },
    ResourceNotLive(NmResourceToken),
    ParentNotLive(NmResourceToken),
    QuotaExceeded(&'static str),
    AlignmentInvalid { align: u32 },
    RangeOutOfBounds,
    DescriptorPoolExhausted,
    DoubleDestroy(NmResourceToken),
    UseBeforeRetire,
}

/// Rule 2: Bindless descriptor slot pool with strict completion-gated recycling.
/// A freed slot cannot be reallocated until GPU completion reaches its retirement `NmFenceToken`.
#[derive(Debug)]
pub struct BindlessDescriptorPool {
    capacity: u32,
    next_fresh: u32,
    free_list: VecDeque<u32>,
    pending_retire: VecDeque<(u32, NmFenceToken)>,
    live_slots: BTreeSet<u32>,
}

impl BindlessDescriptorPool {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next_fresh: 0,
            free_list: VecDeque::new(),
            pending_retire: VecDeque::new(),
            live_slots: BTreeSet::new(),
        }
    }

    pub fn allocate(&mut self) -> Result<u32, ResourceError> {
        let slot = if let Some(reused) = self.free_list.pop_front() {
            reused
        } else if self.next_fresh < self.capacity {
            let s = self.next_fresh;
            self.next_fresh += 1;
            s
        } else {
            return Err(ResourceError::DescriptorPoolExhausted);
        };
        self.live_slots.insert(slot);
        Ok(slot)
    }

    /// Schedule descriptor slot for recycling ONLY once `fence` is completed by the GPU.
    pub fn release_after_fence(&mut self, slot: u32, fence: NmFenceToken) -> Result<(), ResourceError> {
        if !self.live_slots.remove(&slot) {
            return Err(ResourceError::InvalidToken);
        }
        self.pending_retire.push_back((slot, fence));
        Ok(())
    }

    /// Reclaim slots whose retirement fence has been reached (zero-alloc in-place).
    pub fn retire(&mut self, completed_fence: NmFenceToken) -> usize {
        if self.pending_retire.is_empty() {
            return 0;
        }
        let mut reclaimed = 0usize;
        let free_list = &mut self.free_list;
        self.pending_retire.retain(|&(slot, fence)| {
            if fence.is_reached_by(&completed_fence) {
                free_list.push_back(slot);
                reclaimed += 1;
                false
            } else {
                true
            }
        });
        reclaimed
    }

    /// After GPU reset, all pre-reset pending slots can be safely recycled immediately.
    pub fn reset_on_device_lost(&mut self) -> usize {
        let mut reclaimed = 0usize;
        while let Some((slot, _)) = self.pending_retire.pop_front() {
            self.free_list.push_back(slot);
            reclaimed += 1;
        }
        reclaimed
    }

    pub fn live_count(&self) -> u32 {
        self.live_slots.len() as u32
    }

    pub fn pending_retire_count(&self) -> u32 {
        self.pending_retire.len() as u32
    }
}

/// Rule 3: Explicit residency lease set (`useResource`, `useHeap`, indirect bindings)
/// owned by an in-flight command batch until GPU completion retires it.
///
/// Stores live `(token, access_mask)` pairs in a dense `Vec` paired with a `(id, gen) -> idx`
/// `FxHashMap` so `iter()` is always O(live_len) contiguous L1-cached memory instead of scanning
/// sparse/pooled hashbrown control buckets across every commit/retire loop.
#[derive(Debug, Clone)]
pub struct ResourceLeaseSet {
    entries: Vec<(NmResourceToken, u32)>,
    index: FxHashMap<(u64, u32), u32>,
    tx_active: bool,
    tx_entry_start: usize,
    tx_undo: Vec<(u32, u32)>,
    /// Direct-mapped 1024-slot `(token_id, token_gen, (epoch << 8) | mask)` fast cache avoiding
    /// `FxHashMap` probes on repeated vertex/constant/texture buffer bindings across draws (16 KiB
    /// fits in Cortex-X4 64 KiB L1D and handles WindowServer's 250-400+ active Spotlight leases with
    /// minimal collisions). Lazily allocated, recycled via `lease_set_pool`, and invalidated in O(1)
    /// via `recent_epoch` bump (zero 4 KiB memset on `clear()` / `rollback_tx()` / `merge_from()`).
    recent: Vec<(u64, u32, u32)>,
    recent_epoch: u32,
    /// True once any lease with `ACCESS_WRITE` was inserted since the last `clear()`.
    has_any_write: bool,
    /// 512-bit Bloom summary of written `token.id`s in this lease set (cleared on `clear()`).
    write_bloom: [u64; 8],
    /// Optional monotonic device-wide Bloom filter recording every `token.id` ever given an
    /// `ACCESS_WRITE` lease, allowing lock-free negative checks on never-written uniform buffers.
    global_write_filter: Option<Arc<AtomicBloom128K>>,
    /// True once any inserted lease hit `global_import_filter` since the last `clear()`.
    may_contain_imported: bool,
    /// Optional monotonic device-wide Bloom filter recording every imported root BO and view
    /// `token.id`, allowing 0-lock fast return in `nm_v2_batch_import_roots` for non-imported batches.
    global_import_filter: Option<Arc<AtomicBloom128K>>,
}

impl Default for ResourceLeaseSet {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            index: FxHashMap::default(),
            tx_active: false,
            tx_entry_start: 0,
            tx_undo: Vec::new(),
            recent: Vec::new(),
            recent_epoch: 1,
            has_any_write: false,
            write_bloom: [0u64; 8],
            global_write_filter: None,
            may_contain_imported: false,
            global_import_filter: None,
        }
    }
}

impl ResourceLeaseSet {
    pub fn with_capacity(lease_cap: usize, undo_cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(lease_cap),
            index: FxHashMap::with_capacity_and_hasher(lease_cap, Default::default()),
            tx_active: false,
            tx_entry_start: 0,
            tx_undo: Vec::with_capacity(undo_cap),
            recent: Vec::new(),
            recent_epoch: 1,
            has_any_write: false,
            write_bloom: [0u64; 8],
            global_write_filter: None,
            may_contain_imported: false,
            global_import_filter: None,
        }
    }

    #[inline]
    pub fn set_global_write_filter(&mut self, filter: Option<Arc<AtomicBloom128K>>) {
        self.global_write_filter = filter;
    }

    #[inline]
    pub fn take_global_write_filter(&mut self) -> Option<Arc<AtomicBloom128K>> {
        self.global_write_filter.take()
    }

    #[inline]
    pub fn clone_global_write_filter(&self) -> Option<Arc<AtomicBloom128K>> {
        self.global_write_filter.clone()
    }

    #[inline]
    pub fn set_global_import_filter(&mut self, filter: Option<Arc<AtomicBloom128K>>) {
        self.global_import_filter = filter;
    }

    #[inline]
    pub fn take_global_import_filter(&mut self) -> Option<Arc<AtomicBloom128K>> {
        self.global_import_filter.take()
    }

    #[inline]
    pub fn clone_global_import_filter(&self) -> Option<Arc<AtomicBloom128K>> {
        self.global_import_filter.clone()
    }

    #[inline(always)]
    pub fn may_have_imported(&self) -> bool {
        self.may_contain_imported || (self.global_import_filter.is_none() && !self.entries.is_empty())
    }

    #[inline(always)]
    fn note_import_token(&mut self, token_id: u64) {
        if !self.may_contain_imported {
            if let Some(ref f) = self.global_import_filter {
                if f.may_contain(token_id) {
                    self.may_contain_imported = true;
                }
            }
        }
    }

    #[inline(always)]
    pub fn has_any_write(&self) -> bool {
        self.has_any_write
    }

    #[inline(always)]
    pub fn write_bloom_may_contain(&self, token_id: u64) -> bool {
        self.has_any_write && bloom512_may_contain(&self.write_bloom, token_id)
    }

    #[inline(always)]
    fn note_write_token(&mut self, token_id: u64) {
        self.has_any_write = true;
        bloom512_insert(&mut self.write_bloom, token_id);
        if let Some(ref f) = self.global_write_filter {
            f.insert(token_id);
        }
    }

    const RECENT_LEN: usize = 1024;

    #[inline(always)]
    fn recent_slot(key: (u64, u32)) -> usize {
        (key.0.wrapping_mul(0x9E37_79B9_7F4A_7C15u64) >> 54) as usize
    }

    #[inline(always)]
    fn invalidate_recent(&mut self) {
        if !self.recent.is_empty() {
            self.recent_epoch += 1;
            if self.recent_epoch > 0x00FF_FFFFu32 {
                self.recent.fill((0, 0, 0));
                self.recent_epoch = 1;
            }
        }
    }

    #[inline(always)]
    fn recent_hit(&self, key: (u64, u32), access_mask: u32) -> bool {
        if key.0 == 0 || self.recent.is_empty() || (access_mask & !0xFFu32) != 0 {
            return false;
        }
        let (rid, rgen, rpack) = self.recent[Self::recent_slot(key)];
        rid == key.0
            && rgen == key.1
            && (rpack >> 8) == self.recent_epoch
            && ((rpack & 0xFFu32) & access_mask) == access_mask
    }

    #[inline(always)]
    fn record_recent(&mut self, key: (u64, u32), mask: u32) {
        if key.0 != 0 && (mask & !0xFFu32) == 0 {
            if self.recent.is_empty() {
                self.recent = vec![(0, 0, 0); Self::RECENT_LEN];
                self.recent_epoch = 1;
            }
            let slot = Self::recent_slot(key);
            self.recent[slot] = (key.0, key.1, (self.recent_epoch << 8) | (mask & 0xFFu32));
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.index.capacity().min(self.entries.capacity())
    }

    /// Reclaim the `recent` lookup slab from a moved-out lease set so a pooled plan keeps
    /// its warm slab across freeze/reuse without allocating (and the frozen batch does not
    /// carry a dead 16 KiB slab while in flight).
    #[inline]
    pub fn reclaim_recent_from(&mut self, other: &mut Self) {
        if !other.recent.is_empty() {
            self.recent = core::mem::take(&mut other.recent);
            self.recent_epoch = other.recent_epoch;
            other.recent_epoch = 0;
            self.invalidate_recent();
        }
    }

    #[inline]
    pub fn reserve(&mut self, lease_cap: usize, undo_cap: usize) {
        if self.entries.capacity() < lease_cap {
            self.entries.reserve(lease_cap - self.entries.len());
        }
        if self.index.capacity() < lease_cap {
            self.index.reserve(lease_cap - self.index.len());
        }
        if self.tx_undo.capacity() < undo_cap {
            self.tx_undo.reserve(undo_cap - self.tx_undo.len());
        }
    }

    #[inline]
    pub fn insert_no_tx(&mut self, token: NmResourceToken, access_mask: u32) {
        let _ = self.insert_no_tx_is_new(token, access_mask);
    }

    /// Inserts `(token, access_mask)` without transaction tracking and returns `true` iff a brand
    /// new entry was appended to `self.entries`.
    #[inline]
    pub fn insert_no_tx_is_new(&mut self, token: NmResourceToken, access_mask: u32) -> bool {
        debug_assert!(!self.tx_active);
        let key = (token.id, token.generation);
        if self.recent_hit(key, access_mask) {
            return false;
        }
        let (final_mask, is_new) = match self.index.entry(key) {
            std::collections::hash_map::Entry::Occupied(occ) => {
                let idx = *occ.get() as usize;
                let entry = &mut self.entries[idx];
                entry.1 |= access_mask;
                (entry.1, false)
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                let idx = self.entries.len() as u32;
                self.entries.push((token, access_mask));
                vac.insert(idx);
                (access_mask, true)
            }
        };
        if is_new {
            self.note_import_token(token.id);
        }
        if (access_mask & crate::sync::ACCESS_WRITE) != 0 {
            self.note_write_token(token.id);
        }
        self.record_recent(key, final_mask);
        is_new
    }

    /// Merge all leases from `other` into `self` and clear `other`.
    /// Swaps `self` and `other` when `self` is smaller so we always hash the smaller set into
    /// the larger one, bypassing `recent` and `tx_active` checks.
    pub fn merge_from(&mut self, other: &mut Self) {
        debug_assert!(!self.tx_active && !other.tx_active);
        if other.entries.is_empty() {
            return;
        }
        if other.has_any_write && other.global_write_filter.is_none() {
            if let Some(ref gf) = self.global_write_filter {
                for &(tok, acc) in &other.entries {
                    if (acc & crate::sync::ACCESS_WRITE) != 0 {
                        gf.insert(tok.id);
                    }
                }
            }
        }
        let mut other_may_imp = other.may_contain_imported;
        if !other_may_imp && other.global_import_filter.is_none() {
            if let Some(ref gif) = self.global_import_filter {
                other_may_imp = other.entries.iter().any(|&(tok, _)| gif.may_contain(tok.id));
            }
        }
        if self.entries.is_empty() {
            core::mem::swap(&mut self.entries, &mut other.entries);
            core::mem::swap(&mut self.index, &mut other.index);
            self.has_any_write = other.has_any_write;
            self.write_bloom = other.write_bloom;
            self.may_contain_imported = other_may_imp;
            other.has_any_write = false;
            other.write_bloom = [0u64; 8];
            other.may_contain_imported = false;
            self.invalidate_recent();
            other.invalidate_recent();
            return;
        }
        if self.entries.len() < other.entries.len() {
            core::mem::swap(&mut self.entries, &mut other.entries);
            core::mem::swap(&mut self.index, &mut other.index);
            core::mem::swap(&mut self.has_any_write, &mut other.has_any_write);
            core::mem::swap(&mut self.write_bloom, &mut other.write_bloom);
        }
        let needed = self.entries.len() + other.entries.len();
        self.reserve(needed, 0);
        for &(token, access_mask) in &other.entries {
            let key = (token.id, token.generation);
            match self.index.entry(key) {
                std::collections::hash_map::Entry::Occupied(occ) => {
                    self.entries[*occ.get() as usize].1 |= access_mask;
                }
                std::collections::hash_map::Entry::Vacant(vac) => {
                    let idx = self.entries.len() as u32;
                    self.entries.push((token, access_mask));
                    vac.insert(idx);
                }
            }
        }
        if other.has_any_write {
            self.has_any_write = true;
            for i in 0..8 {
                self.write_bloom[i] |= other.write_bloom[i];
            }
        }
        if other_may_imp {
            self.may_contain_imported = true;
        }
        self.invalidate_recent();
        other.clear();
    }

    pub fn add(&mut self, token: NmResourceToken, access_mask: u32) {
        let key = (token.id, token.generation);
        if self.recent_hit(key, access_mask) {
            return;
        }
        use std::collections::hash_map::Entry;
        let final_mask = match self.index.entry(key) {
            Entry::Occupied(occ) => {
                let idx = *occ.get();
                let entry = &mut self.entries[idx as usize];
                let next = entry.1 | access_mask;
                if next != entry.1 {
                    if self.tx_active && (idx as usize) < self.tx_entry_start {
                        self.tx_undo.push((idx, entry.1));
                    }
                    entry.1 = next;
                }
                next
            }
            Entry::Vacant(vac) => {
                let idx = self.entries.len() as u32;
                self.entries.push((token, access_mask));
                vac.insert(idx);
                if !self.may_contain_imported {
                    if let Some(ref f) = self.global_import_filter {
                        if f.may_contain(token.id) {
                            self.may_contain_imported = true;
                        }
                    }
                }
                access_mask
            }
        };
        if (access_mask & crate::sync::ACCESS_WRITE) != 0 {
            self.note_write_token(token.id);
        }
        self.record_recent(key, final_mask);
    }

    /// Drops every lease and any open transaction, keeping reasonable pooled capacity while
    /// capping oversized hash tables from giant coalesced submits.
    pub fn clear(&mut self) {
        let prev_len = self.entries.len();
        self.entries.clear();
        if self.index.capacity() > 4096 && prev_len < 512 {
            self.index = FxHashMap::with_capacity_and_hasher(512, Default::default());
        } else if !self.index.is_empty() {
            self.index.clear();
        }
        if self.entries.capacity() > 8192 && prev_len < 1024 {
            self.entries.shrink_to(1024);
        }
        self.tx_active = false;
        self.tx_entry_start = 0;
        self.tx_undo.clear();
        self.invalidate_recent();
        self.has_any_write = false;
        self.write_bloom = [0u64; 8];
        self.may_contain_imported = false;
    }

    pub fn begin_tx(&mut self) {
        self.tx_undo.clear();
        self.tx_entry_start = self.entries.len();
        self.tx_active = true;
    }

    pub fn commit_tx(&mut self) {
        self.tx_active = false;
        self.tx_entry_start = 0;
        self.tx_undo.clear();
    }

    pub fn rollback_tx(&mut self) {
        self.tx_active = false;
        self.invalidate_recent();
        while self.entries.len() > self.tx_entry_start {
            if let Some((tok, _)) = self.entries.pop() {
                self.index.remove(&(tok.id, tok.generation));
            }
        }
        for (idx, prev_mask) in self.tx_undo.drain(..).rev() {
            if let Some(slot) = self.entries.get_mut(idx as usize) {
                slot.1 = prev_mask;
            }
        }
        self.tx_entry_start = 0;
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (NmResourceToken, u32)> + '_ {
        self.entries.iter().copied()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn contains_token(&self, token_id: u64, generation: u32) -> bool {
        self.index.contains_key(&(token_id, generation))
    }

    #[inline]
    pub fn contains_id_any_gen(&self, token_id: u64) -> bool {
        self.entries.iter().any(|&(t, _)| t.id == token_id)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Central resource lifecycle registry enforcing Rules 1, 2, 3, 4, 7, 8.
static NEXT_REGISTRY_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct ResourceRegistry {
    registry_id: u64,
    domain_epoch: u64,
    address_space_generation: u64,
    limits: MemoryLimits,
    resources: FxHashMap<u64, ManagedResource>,
    pending_retire_records: VecDeque<NmRetireRecord>,
    descriptors: BindlessDescriptorPool,
    retired_total: u64,
    owned_resident_bytes: u64,
    pending_ubwc_flag_inits: crate::FxHashSet<u64>,
    heap_subresources: FxHashMap<u64, Vec<u64>>,
}

impl ResourceRegistry {
    pub fn new(address_space_generation: u64, limits: MemoryLimits) -> Self {
        let desc_cap = limits.max_bindless_descriptors;
        let registry_id = NEXT_REGISTRY_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            registry_id,
            domain_epoch: 0,
            address_space_generation,
            limits,
            resources: FxHashMap::default(),
            pending_retire_records: VecDeque::new(),
            descriptors: BindlessDescriptorPool::new(desc_cap),
            retired_total: 0,
            owned_resident_bytes: 0,
            pending_ubwc_flag_inits: crate::FxHashSet::default(),
            heap_subresources: FxHashMap::default(),
        }
    }

    #[inline]
    fn untrack_removed_resource(&mut self, removed: &ManagedResource) {
        let id = removed.descriptor.token.id;
        if let Some(hr) = removed.effective_heap_range {
            if let Some(list) = self.heap_subresources.get_mut(&hr.heap_token.id) {
                if let Some(pos) = list.iter().position(|&x| x == id) {
                    list.swap_remove(pos);
                }
                if list.is_empty() {
                    self.heap_subresources.remove(&hr.heap_token.id);
                }
            }
        }
        self.heap_subresources.remove(&id);
    }

    #[inline]
    pub const fn registry_id(&self) -> u64 {
        self.registry_id
    }

    #[inline]
    pub const fn domain_epoch(&self) -> u64 {
        self.domain_epoch
    }

    pub const fn address_space_generation(&self) -> u64 {
        self.address_space_generation
    }

    pub fn descriptors_mut(&mut self) -> &mut BindlessDescriptorPool {
        &mut self.descriptors
    }

    #[inline]
    fn charges_owned_quota(
        descriptor: &NmResourceDescriptor,
        parent_token: Option<NmResourceToken>,
        heap_range: Option<HeapSubRange>,
    ) -> bool {
        // Only driver-allocated kernel BOs consume wired GPU VRAM quota; sub-allocations
        // (heap/slab views) and host-imported memory (`EXTERNAL_SHARED`: IOSurface / bytesNoCopy)
        // are already backed by their parent or host VM and must not double-charge owned VRAM.
        heap_range.is_none()
            && parent_token.is_none()
            && (descriptor.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) == 0
    }

    pub fn register_resource(
        &mut self,
        descriptor: NmResourceDescriptor,
        parent_token: Option<NmResourceToken>,
        heap_range: Option<HeapSubRange>,
    ) -> Result<NmResourceToken, ResourceError> {
        if descriptor.token.id == 0 {
            return Err(ResourceError::InvalidToken);
        }
        if self.resources.contains_key(&descriptor.token.id) {
            return Err(ResourceError::DuplicateToken(descriptor.token));
        }
        if descriptor.gpu_addr.address_space_generation != self.address_space_generation {
            return Err(ResourceError::StaleGeneration {
                expected: self.address_space_generation,
                got: descriptor.gpu_addr.address_space_generation,
            });
        }
        if descriptor.gpu_addr.align_bytes == 0
            || !descriptor.gpu_addr.align_bytes.is_power_of_two()
            || descriptor.gpu_addr.va % u64::from(descriptor.gpu_addr.align_bytes) != 0
        {
            return Err(ResourceError::AlignmentInvalid {
                align: descriptor.gpu_addr.align_bytes,
            });
        }
        if descriptor
            .gpu_addr
            .va
            .checked_add(descriptor.gpu_addr.size_bytes)
            .is_none()
        {
            return Err(ResourceError::RangeOutOfBounds);
        }

        // Validate parent liveness for views and heap sub-allocations, and precompute
        // immutable alias-domain metadata once at registration time (zero hot-path walks).
        let (root_token, root_is_heap, effective_heap_range, alias_domain) =
            if let Some(parent) = parent_token {
                let p = self
                    .resources
                    .get(&parent.id)
                    .ok_or(ResourceError::ParentNotLive(parent))?;
                if p.descriptor.token != parent || p.state != ResourceLifecycleState::Live {
                    return Err(ResourceError::ParentNotLive(parent));
                }
                if let Some(range) = heap_range {
                    let end = range
                        .offset
                        .checked_add(range.size)
                        .ok_or(ResourceError::RangeOutOfBounds)?;
                    if end > p.descriptor.gpu_addr.size_bytes {
                        return Err(ResourceError::RangeOutOfBounds);
                    }
                }
                let eff_hr = match (p.effective_heap_range, heap_range) {
                    // Nested sub-allocation (`Heap -> SubA [-> offset View] -> SubB`): normalize
                    // offset into the root heap using the parent's live VA offset when available.
                    (Some(parent_hr), Some(child_hr)) => {
                        let base_off = self
                            .get_any(parent_hr.heap_token)
                            .and_then(|h| p.descriptor.gpu_addr.va.checked_sub(h.descriptor.gpu_addr.va))
                            .unwrap_or(parent_hr.offset);
                        let abs_off = base_off
                            .checked_add(child_hr.offset)
                            .ok_or(ResourceError::RangeOutOfBounds)?;
                        Some(HeapSubRange {
                            heap_token: parent_hr.heap_token,
                            offset: abs_off,
                            size: child_hr.size,
                        })
                    }
                    (Some(parent_hr), None) => Some(parent_hr),
                    (None, Some(child_hr)) => {
                        let base_off = self
                            .get_any(p.root_token)
                            .and_then(|h| p.descriptor.gpu_addr.va.checked_sub(h.descriptor.gpu_addr.va))
                            .unwrap_or(0);
                        let abs_off = base_off
                            .checked_add(child_hr.offset)
                            .ok_or(ResourceError::RangeOutOfBounds)?;
                        Some(HeapSubRange {
                            heap_token: p.root_token,
                            offset: abs_off,
                            size: child_hr.size,
                        })
                    }
                    (None, None) => None,
                };
                let domain = if let Some(hr) = eff_hr {
                    AliasDomain::HeapRange(hr)
                } else if p.root_is_heap {
                    match p.alias_domain {
                        AliasDomain::HeapUnrangedChild {
                            heap_token,
                            subtree_root,
                        } => AliasDomain::HeapUnrangedChild {
                            heap_token,
                            subtree_root,
                        },
                        _ => AliasDomain::HeapUnrangedChild {
                            heap_token: p.root_token,
                            subtree_root: descriptor.token,
                        },
                    }
                } else {
                    AliasDomain::WholeRoot(p.root_token)
                };
                (p.root_token, p.root_is_heap, eff_hr, domain)
            } else {
                let is_heap = descriptor.token.kind == ResourceKind::Heap as u16;
                let domain = if let Some(hr) = heap_range {
                    AliasDomain::HeapRange(hr)
                } else if is_heap {
                    AliasDomain::WholeHeap(descriptor.token)
                } else {
                    AliasDomain::WholeRoot(descriptor.token)
                };
                (descriptor.token, is_heap, heap_range, domain)
            };

        // Enforce bounded resident memory quota for driver-owned (non-suballocated, non-imported) BOs in O(1).
        if Self::charges_owned_quota(&descriptor, parent_token, heap_range) {
            let current = self.owned_resident_bytes;
            let next = current
                .checked_add(descriptor.gpu_addr.size_bytes)
                .ok_or(ResourceError::QuotaExceeded("resident_bytes overflow"))?;
            if next > self.limits.max_resident_bytes {
                return Err(ResourceError::QuotaExceeded("max_resident_bytes"));
            }
            self.owned_resident_bytes = next;
        }

        let token = descriptor.token;
        self.domain_epoch = self.domain_epoch.wrapping_add(1);
        self.resources.insert(
            token.id,
            ManagedResource {
                descriptor,
                state: ResourceLifecycleState::Live,
                active_leases: 0,
                last_use_fences: LastUseFences::default(),
                parent_token,
                heap_range,
                root_token,
                root_is_heap,
                effective_heap_range,
                alias_domain,
                aliasable: false,
                explicit_ubwc: None,
                logical_size_bytes: 0,
                needs_ubwc_flag_init: false,
                zero_init_single_surface: false,
            },
        );
        if let Some(hr) = effective_heap_range {
            self.heap_subresources
                .entry(hr.heap_token.id)
                .or_default()
                .push(token.id);
        }
        Ok(token)
    }

    /// Upgrade a zero-BO virtual memoryless resource (`va == 0`, `size_bytes == 0`) in-place
    /// to a backed GPU BO (`va != 0`, `size_bytes > 0`) when a pass requires `RenderMode::Sysmem`
    /// (e.g. Chrome Dawn/Graphite `real_self_feedback_loop`). Idempotent if already backed (`va != 0`).
    pub fn materialize_memoryless(
        &mut self,
        token: NmResourceToken,
        gpu_addr: NmGpuAddress,
        stride_bytes: u32,
        visibility: NmVisibilityContract,
    ) -> Result<bool, ResourceError> {
        let entry = self
            .resources
            .get_mut(&token.id)
            .ok_or(ResourceError::InvalidToken)?;
        if entry.descriptor.token != token || entry.state != ResourceLifecycleState::Live {
            return Err(ResourceError::InvalidToken);
        }
        if entry.descriptor.gpu_addr.va != 0 {
            return Ok(false);
        }
        if gpu_addr.va == 0 || gpu_addr.size_bytes == 0 {
            return Err(ResourceError::InvalidToken);
        }
        if gpu_addr.address_space_generation != self.address_space_generation {
            return Err(ResourceError::StaleGeneration {
                expected: self.address_space_generation,
                got: gpu_addr.address_space_generation,
            });
        }
        if Self::charges_owned_quota(&entry.descriptor, entry.parent_token, entry.heap_range) {
            let next = self
                .owned_resident_bytes
                .checked_add(gpu_addr.size_bytes)
                .ok_or(ResourceError::QuotaExceeded("resident_bytes overflow"))?;
            if next > self.limits.max_resident_bytes {
                return Err(ResourceError::QuotaExceeded("max_resident_bytes"));
            }
            self.owned_resident_bytes = next;
        }
        entry.descriptor.gpu_addr = gpu_addr;
        entry.descriptor.stride_bytes = stride_bytes;
        entry.descriptor.visibility = visibility;
        self.domain_epoch = self.domain_epoch.wrapping_add(1);
        Ok(true)
    }

    pub fn set_needs_ubwc_flag_init(&mut self, token_id: u64, needed: bool) {
        if let Some(r) = self.resources.get_mut(&token_id) {
            r.needs_ubwc_flag_init = needed;
            if needed {
                self.pending_ubwc_flag_inits.insert(token_id);
            } else {
                r.zero_init_single_surface = false;
                self.pending_ubwc_flag_inits.remove(&token_id);
            }
        } else if !needed {
            self.pending_ubwc_flag_inits.remove(&token_id);
        }
    }

    /// Arm lazy GPU zero-init for a recycled `NO_CPU_MAP`/`Private` non-UBWC pooled texture BO.
    /// `single_surface == true` (1 mip, 1 slice) enables the 0-command fast path when first GPU
    /// access is a full-surface `LoadAction::Clear` or full-surface blit overwrite.
    pub fn set_needs_zero_init(&mut self, token_id: u64, single_surface: bool) {
        if let Some(r) = self.resources.get_mut(&token_id) {
            r.needs_ubwc_flag_init = true;
            r.zero_init_single_surface = single_surface;
            self.pending_ubwc_flag_inits.insert(token_id);
        }
    }

    pub fn clear_needs_ubwc_flag_init(&mut self, token_id: u64) {
        self.set_needs_ubwc_flag_init(token_id, false);
    }

    #[inline]
    pub fn has_pending_ubwc_flag_inits(&self) -> bool {
        !self.pending_ubwc_flag_inits.is_empty()
    }

    pub fn ubwc_flag_init_target(&self, token_id: u64) -> Option<UbwcFlagInitTarget> {
        if self.pending_ubwc_flag_inits.is_empty() {
            return None;
        }
        let mut cur_id = token_id;
        let mut owner: Option<&ManagedResource> = None;
        for _ in 0..8 {
            let res = self.resources.get(&cur_id)?;
            if res.needs_ubwc_flag_init {
                owner = Some(res);
                break;
            }
            match res.parent_token {
                Some(p) if p.id != cur_id => cur_id = p.id,
                _ => break,
            }
        }
        let res = owner?;
        let desc = res.descriptor;
        let eff_size = if res.logical_size_bytes > 0
            && res.logical_size_bytes <= desc.gpu_addr.size_bytes
        {
            res.logical_size_bytes
        } else {
            desc.gpu_addr.size_bytes
        };
        if desc.layout != ImageLayout::Ubwc4 as u16 {
            if desc.gpu_addr.va == 0 || eff_size == 0 {
                return None;
            }
            return Some(UbwcFlagInitTarget {
                owner_token: desc.token,
                flag_va: 0,
                flag_bytes: 0,
                can_clear_color: false,
                zero_va: desc.gpu_addr.va,
                zero_bytes: eff_size,
                full_write_skips_zero: res.zero_init_single_surface,
            });
        }
        let (flag_va, flag_bytes, can_clear_color, zero_va, zero_bytes, full_write_skips_zero) =
            if let Some(meta) = res.explicit_ubwc {
                let fb = meta.pixel_va.saturating_sub(meta.flag_va);
                if meta.flag_va == 0 || fb == 0 || fb > desc.gpu_addr.size_bytes {
                    return None;
                }
                let px_off = meta.pixel_va.saturating_sub(desc.gpu_addr.va);
                let zbytes = eff_size.saturating_sub(px_off);
                let (zva, zlen) = if meta.pixel_va != 0 && zbytes > 0 && px_off <= eff_size {
                    (meta.pixel_va, zbytes)
                } else {
                    (0, 0)
                };
                (meta.flag_va, fb, false, zva, zlen, false)
            } else {
                let mut matched: Option<(u32, crate::layout::Ubwc4Layout)> = None;
                for s in [1u32, 2u32, 4u32] {
                    if let Some(u) = crate::layout::compute_ubwc4_layout(
                        desc.width,
                        desc.height,
                        desc.pixel_format,
                        s,
                        1,
                        1,
                    ) {
                        if desc.stride_bytes == u.pixel_pitch {
                            matched = Some((s, u));
                            break;
                        }
                        if s == 1 && matched.is_none() {
                            matched = Some((1, u));
                        }
                    }
                }
                let (samples, u) = matched?;
                let nlayers = if samples == 1
                    && u.total_bo_bytes > 0
                    && eff_size > u.total_bo_bytes
                    && eff_size % u.total_bo_bytes == 0
                {
                    (eff_size / u.total_bo_bytes).min(2048)
                } else {
                    1u64
                };
                let flag_bytes = u64::from(u.flag_layer_size).saturating_mul(nlayers);
                if desc.gpu_addr.va == 0
                    || flag_bytes == 0
                    || flag_bytes > eff_size
                {
                    return None;
                }
                let is_depth = matches!(
                    desc.pixel_format,
                    x if x == native_metal_schema::PixelFormat::Depth16Unorm as u16
                        || x == native_metal_schema::PixelFormat::Depth32Float as u16
                        || x == native_metal_schema::PixelFormat::Stencil8 as u16
                        || x == native_metal_schema::PixelFormat::Depth32FloatStencil8 as u16
                );
                let is_single_slice = samples == 1 && eff_size == u.total_bo_bytes;
                let can_clear = is_single_slice
                    && !is_depth
                    && desc.pixel_format != native_metal_schema::PixelFormat::Rgb9E5Float as u16
                    && crate::layout::validate_ubwc4_surface(&desc, 1).is_some();
                let (zva, zlen) = if !can_clear && !is_depth && eff_size > flag_bytes {
                    (desc.gpu_addr.va.wrapping_add(flag_bytes), eff_size - flag_bytes)
                } else {
                    (0, 0)
                };
                (desc.gpu_addr.va, flag_bytes, can_clear, zva, zlen, is_single_slice)
            };
        Some(UbwcFlagInitTarget {
            owner_token: desc.token,
            flag_va,
            flag_bytes,
            can_clear_color,
            zero_va,
            zero_bytes,
            full_write_skips_zero,
        })
    }

    pub fn set_explicit_ubwc(
        &mut self,
        token_id: u64,
        meta: Option<ExplicitUbwcMeta>,
    ) -> Result<(), ResourceError> {
        let Some(r) = self.resources.get_mut(&token_id) else {
            return Err(ResourceError::InvalidToken);
        };
        if r.state != ResourceLifecycleState::Live {
            return Err(ResourceError::ResourceNotLive(r.descriptor.token));
        }
        r.explicit_ubwc = meta;
        Ok(())
    }

    #[inline]
    pub fn explicit_ubwc(&self, token_id: u64) -> Option<ExplicitUbwcMeta> {
        self.resources.get(&token_id).and_then(|r| r.explicit_ubwc)
    }

    /// Marks a heap-backed sub-resource as aliasable (`-[MTLResource makeAliasable]`).
    /// For standalone (non-heap) resources this is a Metal-compliant no-op returning `Ok(false)`.
    pub fn mark_aliasable(&mut self, token: NmResourceToken) -> Result<bool, ResourceError> {
        let entry = self
            .resources
            .get_mut(&token.id)
            .ok_or(ResourceError::InvalidToken)?;
        if entry.descriptor.token != token || entry.state != ResourceLifecycleState::Live {
            return Err(ResourceError::ResourceNotLive(token));
        }
        if entry.heap_range.is_some() {
            entry.aliasable = true;
            entry.descriptor.visibility.capability_flags |= visibility_flags::ALIASED_IN_HEAP;
        }
        Ok(entry.aliasable)
    }

    pub fn is_aliasable(&self, token: NmResourceToken) -> Result<bool, ResourceError> {
        Ok(self.get_live(token)?.aliasable)
    }

    /// Update texture metadata of an idle (`active_leases == 0`, `Live`) owned BO for
    /// size-bucketed pool reuse, keeping its underlying GPU VA and allocated byte capacity intact.
    /// Returns `(gpu_va, allocated_size_bytes)` so the caller can invalidate stale LRZ entries.
    pub fn redescribe_live_for_reuse(
        &mut self,
        token: NmResourceToken,
        min_size_bytes: u64,
        layout: ImageLayout,
        pixel_format: u16,
        width: u32,
        height: u32,
        stride_bytes: u32,
    ) -> Result<(u64, u64), ResourceError> {
        let entry = self
            .resources
            .get_mut(&token.id)
            .ok_or(ResourceError::InvalidToken)?;
        if entry.descriptor.token != token || entry.state != ResourceLifecycleState::Live {
            return Err(ResourceError::ResourceNotLive(token));
        }
        if entry.descriptor.gpu_addr.address_space_generation != self.address_space_generation {
            return Err(ResourceError::StaleGeneration {
                expected: self.address_space_generation,
                got: entry.descriptor.gpu_addr.address_space_generation,
            });
        }
        if entry.active_leases != 0 || entry.parent_token.is_some() || entry.heap_range.is_some() {
            return Err(ResourceError::UseBeforeRetire);
        }
        if (entry.descriptor.visibility.capability_flags & visibility_flags::EXTERNAL_SHARED) != 0 {
            return Err(ResourceError::InvalidToken);
        }
        if entry.descriptor.gpu_addr.size_bytes < min_size_bytes {
            return Err(ResourceError::RangeOutOfBounds);
        }
        entry.descriptor.layout = layout as u16;
        entry.descriptor.pixel_format = pixel_format;
        entry.descriptor.width = width;
        entry.descriptor.height = height;
        entry.descriptor.stride_bytes = stride_bytes;
        entry.logical_size_bytes = min_size_bytes;
        entry.explicit_ubwc = None;
        if layout == ImageLayout::Ubwc4 {
            entry.descriptor.visibility.capability_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
            entry.descriptor.visibility.capability_flags &= !visibility_flags::SCANOUT_COMPATIBLE;
        } else {
            entry.descriptor.visibility.capability_flags &= !visibility_flags::UBWC_APPROVED_BY_BACKEND;
        }
        let va = entry.descriptor.gpu_addr.va;
        let phys_size = entry.descriptor.gpu_addr.size_bytes;
        self.set_needs_ubwc_flag_init(token.id, false);
        Ok((va, phys_size))
    }

    pub fn create_heap_subresource(
        &mut self,
        heap_token: NmResourceToken,
        sub_token: NmResourceToken,
        offset: u64,
        size_bytes: u64,
        align_bytes: u32,
        layout: ImageLayout,
        pixel_format: u16,
        width: u32,
        height: u32,
        stride_bytes: u32,
    ) -> Result<NmResourceToken, ResourceError> {
        let heap = self
            .resources
            .get(&heap_token.id)
            .ok_or(ResourceError::ParentNotLive(heap_token))?
            .clone();
        if heap.descriptor.token != heap_token || heap.state != ResourceLifecycleState::Live {
            return Err(ResourceError::ParentNotLive(heap_token));
        }
        if align_bytes == 0 || !align_bytes.is_power_of_two() || offset % u64::from(align_bytes) != 0 {
            return Err(ResourceError::AlignmentInvalid { align: align_bytes });
        }
        let va = heap
            .descriptor
            .gpu_addr
            .va
            .checked_add(offset)
            .ok_or(ResourceError::RangeOutOfBounds)?;
        let end = offset
            .checked_add(size_bytes)
            .ok_or(ResourceError::RangeOutOfBounds)?;
        if end > heap.descriptor.gpu_addr.size_bytes {
            return Err(ResourceError::RangeOutOfBounds);
        }

        let mut vis = heap.descriptor.visibility;
        vis.capability_flags |= visibility_flags::ALIASED_IN_HEAP;
        if layout == ImageLayout::Ubwc4 {
            if (vis.capability_flags & visibility_flags::EXTERNAL_SHARED) != 0 {
                return Err(ResourceError::RangeOutOfBounds);
            }
            let Some(ubwc) = crate::layout::compute_ubwc4_layout(
                width,
                height,
                pixel_format,
                1,
                1,
                1,
            ) else {
                return Err(ResourceError::RangeOutOfBounds);
            };
            if ubwc.pixel_pitch != stride_bytes || size_bytes < ubwc.total_bo_bytes {
                return Err(ResourceError::RangeOutOfBounds);
            }
            vis.capability_flags |= visibility_flags::UBWC_APPROVED_BY_BACKEND;
            vis.capability_flags &= !visibility_flags::SCANOUT_COMPATIBLE;
        }

        let desc = NmResourceDescriptor {
            token: sub_token,
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: self.address_space_generation,
                size_bytes,
                align_bytes,
                flags: heap.descriptor.gpu_addr.flags,
            },
            visibility: vis,
            layout: layout as u16,
            pixel_format,
            width,
            height,
            stride_bytes,
        };
        let range = HeapSubRange {
            heap_token,
            offset,
            size: size_bytes,
        };
        let tok = self.register_resource(desc, Some(heap_token), Some(range))?;
        if layout == ImageLayout::Ubwc4 {
            self.set_needs_ubwc_flag_init(tok.id, true);
        }
        Ok(tok)
    }

    /// Returns true if any live or pending-destroy subresource on `heap_token` overlaps
    /// `[offset, offset + size)`. Used before CPU-initializing a newly sub-allocated UBWC 4.0
    /// heap range's flag plane so aliased/in-flight heap ranges are never clobbered.
    pub fn heap_range_has_overlap(
        &self,
        heap_token: NmResourceToken,
        offset: u64,
        size: u64,
    ) -> bool {
        let Some(sub_ids) = self.heap_subresources.get(&heap_token.id) else {
            return false;
        };
        let query = HeapSubRange {
            heap_token,
            offset,
            size,
        };
        sub_ids.iter().any(|id| {
            self.resources.get(id).is_some_and(|r| {
                r.effective_heap_range
                    .is_some_and(|hr| hr.heap_token == heap_token && hr.overlaps(&query))
            })
        })
    }

    /// Iterate the current address space without allocating a snapshot of the registry.
    pub fn live_tokens(&self) -> impl Iterator<Item = NmResourceToken> + '_ {
        self.resources.values().filter_map(|res| {
            (res.state == ResourceLifecycleState::Live
                && res.descriptor.gpu_addr.address_space_generation == self.address_space_generation)
                .then_some(res.descriptor.token)
        })
    }

    #[inline]
    pub fn get_live(&self, token: NmResourceToken) -> Result<&ManagedResource, ResourceError> {
        let res = self
            .resources
            .get(&token.id)
            .ok_or(ResourceError::InvalidToken)?;
        if res.descriptor.token != token || res.state != ResourceLifecycleState::Live {
            return Err(ResourceError::ResourceNotLive(token));
        }
        if res.descriptor.gpu_addr.address_space_generation != self.address_space_generation {
            return Err(ResourceError::StaleGeneration {
                expected: self.address_space_generation,
                got: res.descriptor.gpu_addr.address_space_generation,
            });
        }
        Ok(res)
    }

    #[inline]
    pub fn get_any(&self, token: NmResourceToken) -> Option<&ManagedResource> {
        self.resources
            .get(&token.id)
            .filter(|r| r.descriptor.token == token)
    }

    fn fence_domain_key(f: &NmFenceToken) -> u64 {
        (u64::from(f.backend_kind) << 32) | u64::from(f.ctx_id)
    }

    /// Return the precomputed physical aliasing domain for `token` in O(1) with zero heap allocation.
    #[inline]
    pub fn alias_domain_if_registered(&self, token: NmResourceToken) -> Option<AliasDomain> {
        self.get_any(token).map(|res| res.alias_domain)
    }

    #[inline]
    pub fn alias_domain(&self, token: NmResourceToken) -> AliasDomain {
        self.alias_domain_if_registered(token)
            .unwrap_or(AliasDomain::WholeRoot(token))
    }

    /// True if any strict ancestor of `token` has effective heap sub-range `(offset, size)` on `heap_token`.
    pub fn has_ancestor_with_heap_range(
        &self,
        token: NmResourceToken,
        heap_token: NmResourceToken,
        offset: u64,
        size: u64,
    ) -> bool {
        let mut slow = self.get_any(token).and_then(|r| r.parent_token);
        let mut fast = slow.and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
        let matches = |tok: NmResourceToken| -> bool {
            self.get_any(tok)
                .and_then(|r| r.effective_heap_range)
                .is_some_and(|hr| {
                    hr.heap_token.id == heap_token.id
                        && hr.heap_token.generation == heap_token.generation
                        && hr.offset == offset
                        && hr.size == size
                })
        };
        while let Some(tok) = slow {
            if matches(tok) {
                return true;
            }
            if fast.is_some_and(matches) {
                return true;
            }
            if fast == Some(tok) {
                break;
            }
            slow = self.get_any(tok).and_then(|r| r.parent_token);
            fast = fast
                .and_then(|t| self.get_any(t).and_then(|r| r.parent_token))
                .and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
        }
        false
    }

    fn is_ancestor_of(&self, potential_ancestor: NmResourceToken, token: NmResourceToken) -> bool {
        let mut slow = self.get_any(token).and_then(|r| r.parent_token);
        let mut fast = slow.and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
        while let Some(tok) = slow {
            if tok == potential_ancestor {
                return true;
            }
            if fast == Some(potential_ancestor) {
                return true;
            }
            if fast == Some(tok) {
                break;
            }
            slow = self.get_any(tok).and_then(|r| r.parent_token);
            fast = fast
                .and_then(|t| self.get_any(t).and_then(|r| r.parent_token))
                .and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
        }
        false
    }

    /// Acquire leases for a batch, automatically retaining the full ancestor chain
    /// (`View -> Texture -> Heap`) (Rule 3) without temporary heap allocations, while
    /// guarding against token-reuse cycles via Floyd's tortoise-and-hare detection.
    pub fn prepare_leases(
        &self,
        requested: &ResourceLeaseSet,
    ) -> Result<ResourceLeaseSet, ResourceError> {
        let mut expanded = ResourceLeaseSet::with_capacity(requested.len(), 0);
        for (token, access) in requested.iter() {
            let first = self.get_live(token)?;
            first
                .active_leases
                .checked_add(1)
                .ok_or(ResourceError::QuotaExceeded("active_leases overflow"))?;
            expanded.add(token, access);
            let mut slow = first.parent_token;
            let mut fast = slow.and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
            while let Some(anc) = slow {
                if anc == token {
                    break;
                }
                let anc_res = self.get_live(anc)?;
                anc_res
                    .active_leases
                    .checked_add(1)
                    .ok_or(ResourceError::QuotaExceeded("active_leases overflow"))?;
                expanded.add(anc, access);
                if fast == Some(anc) {
                    break;
                }
                slow = anc_res.parent_token;
                fast = fast
                    .and_then(|t| self.get_any(t).and_then(|r| r.parent_token))
                    .and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
            }
        }
        Ok(expanded)
    }

    /// R15-3 zero-alloc variant: validates live liveness & active_leases overflow and expands
    /// any ancestor `parent_token` chain IN PLACE on `leases` (zero `FxHashMap` alloc/copy in
    /// the 99.9% no-parent case!).
    pub fn prepare_leases_in_place(
        &self,
        leases: &mut ResourceLeaseSet,
    ) -> Result<(), ResourceError> {
        let mut ancestors = Vec::new();
        self.prepare_leases_in_place_with_scratch(leases, &mut ancestors)
    }

    pub fn prepare_leases_in_place_with_scratch(
        &self,
        leases: &mut ResourceLeaseSet,
        ancestors: &mut Vec<(NmResourceToken, u32)>,
    ) -> Result<(), ResourceError> {
        ancestors.clear();
        for (token, access) in leases.iter() {
            let first = self.get_live(token)?;
            first
                .active_leases
                .checked_add(1)
                .ok_or(ResourceError::QuotaExceeded("active_leases overflow"))?;
            let mut cur = first.parent_token;
            let mut hops = 0u32;
            while let Some(anc) = cur {
                if anc == token || hops >= 16 {
                    break;
                }
                hops += 1;
                let anc_res = self.get_live(anc)?;
                anc_res
                    .active_leases
                    .checked_add(1)
                    .ok_or(ResourceError::QuotaExceeded("active_leases overflow"))?;
                ancestors.push((anc, access));
                cur = anc_res.parent_token;
            }
        }
        for (anc, access) in ancestors.drain(..) {
            leases.insert_no_tx(anc, access);
        }
        Ok(())
    }

    /// Fused single-pass prepare + pin: validates liveness & `active_leases` overflow, expands
    /// ancestor `parent_token` chains in place, and increments `active_leases` in ONE pass over
    /// `self.resources` (eliminating the separate `pin_prepared_leases` HashMap pass). On any
    /// error mid-way, rolls back every incremented `active_leases` cleanly before returning `Err`.
    /// Fused Phase-1 resolve + pin: validates liveness, `ACCESS_WRITE` permission, and
    /// `active_leases` overflow, pins `active_leases += 1`, populates `resources`,
    /// `res_index_by_id`, `pending_cache_prep`, and seeds `hazards` alias-domain cache in ONE
    /// pass over the 336-byte `self.resources` table (eliminating the separate Phase-3
    /// `prepare_and_pin_leases_in_place_with_scratch` DRAM-miss pass). Then expands and pins any
    /// missing ancestor `parent_token`s. Returns `Ok(false)` (after full rollback) on an illegal
    /// GPU write to a read-only resource.
    pub fn resolve_and_pin_leases_with_scratch(
        &mut self,
        leases: &mut ResourceLeaseSet,
        resources: &mut Vec<NmResourceDescriptor>,
        res_index_by_id: &mut FxHashMap<(u64, u32), u32>,
        pending_cache_prep: &mut Vec<(NmResourceDescriptor, u32)>,
        hazards: &mut crate::sync::HazardTracker,
        ancestors: &mut Vec<(NmResourceToken, u32)>,
        mut meta: Option<&mut ResolvedBatchMeta>,
    ) -> Result<bool, ResourceError> {
        ancestors.clear();
        let as_gen = self.address_space_generation;
        let reg_id = self.registry_id;
        let epoch = self.domain_epoch;
        let orig_len = leases.entries.len();
        if let Some(m) = meta.as_deref_mut() {
            m.prepare(as_gen, reg_id, epoch, orig_len);
        } else {
            res_index_by_id.reserve(orig_len);
        }
        let mut pinned_orig = 0usize;
        let mut ro_write_err = false;
        let mut res_err: Option<ResourceError> = None;

        for i in 0..orig_len {
            let (token, access) = leases.entries[i];
            match self.resources.get_mut(&token.id) {
                None => res_err = Some(ResourceError::InvalidToken),
                Some(res) => {
                    if res.descriptor.token != token || res.state != ResourceLifecycleState::Live {
                        res_err = Some(ResourceError::ResourceNotLive(token));
                    } else if res.descriptor.gpu_addr.address_space_generation != as_gen {
                        res_err = Some(ResourceError::StaleGeneration {
                            expected: as_gen,
                            got: res.descriptor.gpu_addr.address_space_generation,
                        });
                    } else if (access & crate::sync::ACCESS_WRITE) != 0
                        && (res.descriptor.visibility.gpu_access_mask & crate::sync::ACCESS_WRITE) == 0
                    {
                        ro_write_err = true;
                    } else if let Some(next_leases) = res.active_leases.checked_add(1) {
                        res.active_leases = next_leases;
                        let desc = res.descriptor;
                        let idx = resources.len() as u32;
                        resources.push(desc);
                        let dom = res.alias_domain;
                        if let Some(m) = meta.as_deref_mut() {
                            if matches!(dom, AliasDomain::HeapUnrangedChild { .. })
                                || matches!(dom, AliasDomain::HeapRange(r) if r.size == 0)
                            {
                                m.can_unlock = false;
                            }
                            let fh = res.barrier_hints()
                                | if res.can_alias_buf() { 0x80u8 } else { 0u8 };
                            m.alias_domains.push(dom);
                            m.flags_hints.push(fh);
                            m.index_by_tok.insert((token.id, token.generation), idx);
                            if let Some(ubwc) = res.explicit_ubwc {
                                m.explicit_ubwc.insert(token.id, ubwc);
                            }
                            if res.parent_token.is_some()
                                && (access & crate::sync::ACCESS_WRITE) != 0
                                && res.root_token != token
                            {
                                m.written_view_roots.push((token.id, res.root_token));
                            }
                        } else {
                            hazards.seed_alias_domain(reg_id, epoch, token, dom);
                            res_index_by_id.insert((token.id, token.generation), idx);
                        }
                        let needs_clean = (desc.visibility.capability_flags
                            & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
                            != 0
                            || desc.visibility.coherency_mode
                                == native_metal_schema::CoherencyMode::HostImportExplicitMaint as u32;
                        if needs_clean || (access & crate::sync::ACCESS_WRITE) != 0 {
                            pending_cache_prep.push((desc, access));
                        }
                        if let Some(parent) = res.parent_token {
                            if parent != token {
                                ancestors.push((parent, access));
                            }
                        }
                    } else {
                        res_err = Some(ResourceError::QuotaExceeded("active_leases overflow"));
                    }
                }
            }
            if ro_write_err || res_err.is_some() {
                for &(tok, _) in &leases.entries[..pinned_orig] {
                    if let Some(r) = self.resources.get_mut(&tok.id) {
                        r.active_leases = r.active_leases.saturating_sub(1);
                    }
                }
                return if let Some(e) = res_err { Err(e) } else { Ok(false) };
            }
            pinned_orig = i + 1;
        }

        let mut pinned_new_end = orig_len;
        let mut anc_idx = 0usize;
        let max_anc_visits = orig_len.saturating_mul(16).saturating_add(64);
        while anc_idx < ancestors.len() && anc_idx < max_anc_visits {
            let (anc, access) = ancestors[anc_idx];
            anc_idx += 1;
            if !leases.insert_no_tx_is_new(anc, access) {
                continue;
            }
            let err = match self.resources.get_mut(&anc.id) {
                None => Some(ResourceError::InvalidToken),
                Some(res) => {
                    if res.descriptor.token != anc || res.state != ResourceLifecycleState::Live {
                        Some(ResourceError::ResourceNotLive(anc))
                    } else if res.descriptor.gpu_addr.address_space_generation != as_gen {
                        Some(ResourceError::StaleGeneration {
                            expected: as_gen,
                            got: res.descriptor.gpu_addr.address_space_generation,
                        })
                    } else if let Some(next_leases) = res.active_leases.checked_add(1) {
                        res.active_leases = next_leases;
                        if let Some(parent) = res.parent_token {
                            if parent != anc {
                                ancestors.push((parent, access));
                            }
                        }
                        None
                    } else {
                        Some(ResourceError::QuotaExceeded("active_leases overflow"))
                    }
                }
            };
            if let Some(e) = err {
                for &(tok, _) in &leases.entries[..pinned_orig] {
                    if let Some(r) = self.resources.get_mut(&tok.id) {
                        r.active_leases = r.active_leases.saturating_sub(1);
                    }
                }
                for &(tok, _) in &leases.entries[orig_len..pinned_new_end] {
                    if let Some(r) = self.resources.get_mut(&tok.id) {
                        r.active_leases = r.active_leases.saturating_sub(1);
                    }
                }
                return Err(e);
            }
            pinned_new_end = leases.entries.len();
        }
        ancestors.clear();
        if !self.pending_ubwc_flag_inits.is_empty() {
            if let Some(m) = meta.as_deref_mut() {
                for &(tok, _) in &leases.entries[..orig_len] {
                    if let Some(tgt) = self.ubwc_flag_init_target(tok.id) {
                        m.ubwc_flag_init.insert(tok.id, tgt);
                        if m.lookup_idx(tgt.owner_token).is_none() {
                            if let Some(owner_res) = self.resources.get(&tgt.owner_token.id) {
                                let odesc = owner_res.descriptor;
                                let odom = owner_res.alias_domain;
                                let ofh = owner_res.barrier_hints()
                                    | if owner_res.can_alias_buf() { 0x80u8 } else { 0u8 };
                                let oidx = resources.len() as u32;
                                resources.push(odesc);
                                m.alias_domains.push(odom);
                                m.flags_hints.push(ofh);
                                m.index_by_tok
                                    .insert((tgt.owner_token.id, tgt.owner_token.generation), oidx);
                                if let Some(ubwc) = owner_res.explicit_ubwc {
                                    m.explicit_ubwc.insert(tgt.owner_token.id, ubwc);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    pub fn prepare_and_pin_leases_in_place_with_scratch(
        &mut self,
        leases: &mut ResourceLeaseSet,
        ancestors: &mut Vec<(NmResourceToken, u32)>,
    ) -> Result<(), ResourceError> {
        ancestors.clear();
        let as_gen = self.address_space_generation;
        let orig_len = leases.entries.len();
        let mut pinned_orig = 0usize;

        for i in 0..orig_len {
            let (token, access) = leases.entries[i];
            let err = match self.resources.get_mut(&token.id) {
                None => Some(ResourceError::InvalidToken),
                Some(res) => {
                    if res.descriptor.token != token || res.state != ResourceLifecycleState::Live {
                        Some(ResourceError::ResourceNotLive(token))
                    } else if res.descriptor.gpu_addr.address_space_generation != as_gen {
                        Some(ResourceError::StaleGeneration {
                            expected: as_gen,
                            got: res.descriptor.gpu_addr.address_space_generation,
                        })
                    } else if let Some(next_leases) = res.active_leases.checked_add(1) {
                        res.active_leases = next_leases;
                        if let Some(parent) = res.parent_token {
                            if parent != token {
                                ancestors.push((parent, access));
                            }
                        }
                        None
                    } else {
                        Some(ResourceError::QuotaExceeded("active_leases overflow"))
                    }
                }
            };
            if let Some(e) = err {
                for &(tok, _) in &leases.entries[..pinned_orig] {
                    if let Some(r) = self.resources.get_mut(&tok.id) {
                        r.active_leases = r.active_leases.saturating_sub(1);
                    }
                }
                return Err(e);
            }
            pinned_orig = i + 1;
        }

        let mut pinned_new_end = orig_len;
        let mut anc_idx = 0usize;
        let max_anc_visits = orig_len.saturating_mul(16).saturating_add(64);
        while anc_idx < ancestors.len() && anc_idx < max_anc_visits {
            let (anc, access) = ancestors[anc_idx];
            anc_idx += 1;
            if !leases.insert_no_tx_is_new(anc, access) {
                // Already in `leases` (either in `[0..orig_len)` or an earlier newly-pinned
                // ancestor), so already validated, pinned, and had its own parent enqueued.
                continue;
            }
            let err = match self.resources.get_mut(&anc.id) {
                None => Some(ResourceError::InvalidToken),
                Some(res) => {
                    if res.descriptor.token != anc || res.state != ResourceLifecycleState::Live {
                        Some(ResourceError::ResourceNotLive(anc))
                    } else if res.descriptor.gpu_addr.address_space_generation != as_gen {
                        Some(ResourceError::StaleGeneration {
                            expected: as_gen,
                            got: res.descriptor.gpu_addr.address_space_generation,
                        })
                    } else if let Some(next_leases) = res.active_leases.checked_add(1) {
                        res.active_leases = next_leases;
                        if let Some(parent) = res.parent_token {
                            if parent != anc {
                                ancestors.push((parent, access));
                            }
                        }
                        None
                    } else {
                        Some(ResourceError::QuotaExceeded("active_leases overflow"))
                    }
                }
            };
            if let Some(e) = err {
                for &(tok, _) in &leases.entries[..pinned_orig] {
                    if let Some(r) = self.resources.get_mut(&tok.id) {
                        r.active_leases = r.active_leases.saturating_sub(1);
                    }
                }
                for &(tok, _) in &leases.entries[orig_len..pinned_new_end] {
                    if let Some(r) = self.resources.get_mut(&tok.id) {
                        r.active_leases = r.active_leases.saturating_sub(1);
                    }
                }
                return Err(e);
            }
            pinned_new_end = leases.entries.len();
        }
        ancestors.clear();
        Ok(())
    }

    pub fn commit_prepared_leases(
        &mut self,
        expanded: &ResourceLeaseSet,
        submit_fence: NmFenceToken,
    ) {
        let dkey = Self::fence_domain_key(&submit_fence);
        for (token, _) in expanded.iter() {
            if let Some(entry) = self.resources.get_mut(&token.id) {
                entry.active_leases = entry.active_leases.saturating_add(1);
                entry.last_use_fences.record(dkey, submit_fence);
            }
        }
    }

    /// Increment `active_leases` on all validated leases BEFORE unlocking `DeviceInner` around the
    /// blocking kernel submit ioctl, guaranteeing no concurrent destroy or pool-reuse call can
    /// unmap or recycle a BO while the kernel submit is in flight.
    pub fn pin_prepared_leases(&mut self, expanded: &ResourceLeaseSet) {
        for (token, _) in expanded.iter() {
            if let Some(entry) = self.resources.get_mut(&token.id) {
                entry.active_leases = entry.active_leases.saturating_add(1);
            }
        }
    }

    /// Stamp `submit_fence` onto leases previously pinned by `pin_prepared_leases` after the
    /// kernel submit ioctl succeeds.
    pub fn finalize_pinned_leases(
        &mut self,
        expanded: &ResourceLeaseSet,
        submit_fence: NmFenceToken,
    ) {
        let dkey = Self::fence_domain_key(&submit_fence);
        for (token, _) in expanded.iter() {
            if let Some(entry) = self.resources.get_mut(&token.id) {
                entry.last_use_fences.record(dkey, submit_fence);
            }
        }
    }

    /// Roll back `pin_prepared_leases` if the unlocked kernel submit ioctl fails, freeing any
    /// resources that transitioned to `PendingDestroy` while pinned and now have zero leases.
    pub fn unpin_prepared_leases(&mut self, expanded: &ResourceLeaseSet) -> Vec<NmResourceToken> {
        let mut freed = Vec::new();
        for (token, _) in expanded.iter() {
            let mut should_remove = false;
            if let Some(entry) = self.resources.get_mut(&token.id) {
                if entry.descriptor.token == token {
                    entry.active_leases = entry.active_leases.saturating_sub(1);
                    if entry.state == ResourceLifecycleState::PendingDestroy
                        && entry.active_leases == 0
                        && entry.last_use_fences.is_empty()
                    {
                        entry.state = ResourceLifecycleState::Destroyed;
                        should_remove = true;
                    }
                }
            }
            if should_remove {
                self.pending_ubwc_flag_inits.remove(&token.id);
                if let Some(removed) = self.resources.remove(&token.id) {
                    self.untrack_removed_resource(&removed);
                    self.domain_epoch = self.domain_epoch.wrapping_add(1);
                    if Self::charges_owned_quota(
                        &removed.descriptor,
                        removed.parent_token,
                        removed.heap_range,
                    ) {
                        self.owned_resident_bytes = self
                            .owned_resident_bytes
                            .saturating_sub(removed.descriptor.gpu_addr.size_bytes);
                    }
                }
                self.retired_total += 1;
                freed.push(token);
            }
        }
        freed
    }

    pub fn acquire_leases(
        &mut self,
        requested: &ResourceLeaseSet,
        submit_fence: NmFenceToken,
    ) -> Result<ResourceLeaseSet, ResourceError> {
        let expanded = self.prepare_leases(requested)?;
        self.commit_prepared_leases(&expanded, submit_fence);
        Ok(expanded)
    }

    /// Mark resource for destruction. If in-flight (Rule 4), transitions to `PendingDestroy`
    /// and is NOT freed until GPU completion retires all leases.
    pub fn request_destroy(&mut self, token: NmResourceToken) -> Result<bool, ResourceError> {
        let entry = self
            .resources
            .get_mut(&token.id)
            .ok_or(ResourceError::InvalidToken)?;
        if entry.descriptor.token != token {
            return Err(ResourceError::InvalidToken);
        }
        match entry.state {
            ResourceLifecycleState::Destroyed => return Err(ResourceError::DoubleDestroy(token)),
            ResourceLifecycleState::PendingDestroy => return Ok(false),
            ResourceLifecycleState::Live => {}
        }

        if entry.active_leases == 0 {
            entry.state = ResourceLifecycleState::Destroyed;
            self.pending_ubwc_flag_inits.remove(&token.id);
            if let Some(removed) = self.resources.remove(&token.id) {
                self.untrack_removed_resource(&removed);
                self.domain_epoch = self.domain_epoch.wrapping_add(1);
                if Self::charges_owned_quota(&removed.descriptor, removed.parent_token, removed.heap_range) {
                    self.owned_resident_bytes = self
                        .owned_resident_bytes
                        .saturating_sub(removed.descriptor.gpu_addr.size_bytes);
                }
            }
            self.retired_total += 1;
            Ok(true) // Immediately freed because zero GPU leases exist
        } else {
            entry.state = ResourceLifecycleState::PendingDestroy;
            entry.last_use_fences.for_each_fence(|fence| {
                self.pending_retire_records.push_back(NmRetireRecord {
                    fence,
                    resource_token: token,
                });
            });
            Ok(false) // Deferred until GPU completion
        }
    }

    /// Release batch leases upon GPU completion (Rule 4). Returns tokens physically retired.
    /// Correctly handles multi-queue out-of-order completion by tracking per-domain fences
    /// AND retiring once `active_leases == 0` with all domain fences reached.
    pub fn release_leases_on_completion(
        &mut self,
        leases: &ResourceLeaseSet,
        completed_fence: NmFenceToken,
    ) -> Vec<NmResourceToken> {
        let mut freed = Vec::new();
        for (token, _) in leases.iter() {
            let mut should_remove = false;
            if let Some(entry) = self.resources.get_mut(&token.id) {
                if entry.descriptor.token == token {
                    let next = entry.active_leases.saturating_sub(1);
                    entry.active_leases = next;
                    entry.last_use_fences.retain_unreached(&completed_fence);
                    if next == 0
                        && entry.state == ResourceLifecycleState::PendingDestroy
                        && entry.last_use_fences.is_empty()
                    {
                        entry.state = ResourceLifecycleState::Destroyed;
                        should_remove = true;
                    }
                }
            }
            if should_remove {
                self.pending_ubwc_flag_inits.remove(&token.id);
                if let Some(removed) = self.resources.remove(&token.id) {
                    self.untrack_removed_resource(&removed);
                    self.domain_epoch = self.domain_epoch.wrapping_add(1);
                    if Self::charges_owned_quota(&removed.descriptor, removed.parent_token, removed.heap_range) {
                        self.owned_resident_bytes = self
                            .owned_resident_bytes
                            .saturating_sub(removed.descriptor.gpu_addr.size_bytes);
                    }
                }
                self.retired_total += 1;
                freed.push(token);
            }
        }
        self.descriptors.retire(completed_fence);
        self.sweep_pending_retire_records(completed_fence);
        freed
    }

    fn sweep_pending_retire_records(&mut self, completed_fence: NmFenceToken) {
        if self.pending_retire_records.is_empty() {
            return;
        }
        self.pending_retire_records
            .retain(|rec| !rec.fence.is_reached_by(&completed_fence));
    }

    /// Handle GPU reset / WindowServer restart: increment `address_space_generation`,
    /// discard pre-reset leases, and cleanly retire any `PendingDestroy` objects.
    pub fn on_device_reset(&mut self, new_as_generation: u64) -> Vec<NmResourceToken> {
        debug_assert!(new_as_generation > self.address_space_generation);
        self.address_space_generation = new_as_generation;
        self.domain_epoch = self.domain_epoch.wrapping_add(1);
        self.pending_retire_records.clear();
        self.descriptors.reset_on_device_lost();

        let mut freed = Vec::new();
        let mut to_remove = Vec::new();
        for (&id, entry) in &mut self.resources {
            entry.active_leases = 0;
            entry.last_use_fences.clear();
            if entry.state == ResourceLifecycleState::PendingDestroy {
                entry.state = ResourceLifecycleState::Destroyed;
                to_remove.push(id);
                freed.push(entry.descriptor.token);
            }
        }
        for id in to_remove {
            self.pending_ubwc_flag_inits.remove(&id);
            if let Some(removed) = self.resources.remove(&id) {
                self.untrack_removed_resource(&removed);
                self.domain_epoch = self.domain_epoch.wrapping_add(1);
                if Self::charges_owned_quota(&removed.descriptor, removed.parent_token, removed.heap_range) {
                    self.owned_resident_bytes = self
                        .owned_resident_bytes
                        .saturating_sub(removed.descriptor.gpu_addr.size_bytes);
                }
            }
            self.retired_total += 1;
        }
        freed
    }

    /// Check if two resources alias physically (Rule 1 aliasing) in O(1) with zero heap allocations:
    /// - Identical token
    /// - Ancestor/descendant relationship (`View -> Texture -> Heap`)
    /// - Views sharing the same non-heap backing resource
    /// - Overlapping `HeapSubRange` anywhere along their ancestor chains
    #[inline]
    pub fn resources_alias(&self, a: NmResourceToken, b: NmResourceToken) -> bool {
        if a == b {
            return true;
        }
        self.alias_domains_overlap(a, self.alias_domain(a), b, self.alias_domain(b))
    }

    /// Upstream PR #70 alias for `alias_domains_overlap`.
    #[inline]
    pub fn domains_alias(
        &self,
        a: NmResourceToken,
        da: AliasDomain,
        b: NmResourceToken,
        db: AliasDomain,
    ) -> bool {
        self.alias_domains_overlap(a, da, b, db)
    }

    /// Compare two precomputed `AliasDomain`s for physical aliasing (same semantics as
    /// `resources_alias`, avoiding redundant `alias_domain` map lookups in hot loops).
    #[inline]
    pub fn alias_domains_overlap(
        &self,
        a: NmResourceToken,
        da: AliasDomain,
        b: NmResourceToken,
        db: AliasDomain,
    ) -> bool {
        if a == b {
            return true;
        }
        match (da, db) {
            (AliasDomain::WholeRoot(ra), AliasDomain::WholeRoot(rb)) => ra == rb,
            (AliasDomain::WholeHeap(ha), AliasDomain::WholeHeap(hb)) => ha == hb,
            (AliasDomain::WholeHeap(h), AliasDomain::HeapRange(r))
            | (AliasDomain::HeapRange(r), AliasDomain::WholeHeap(h)) => h == r.heap_token,
            (AliasDomain::WholeRoot(root), AliasDomain::HeapRange(r))
            | (AliasDomain::HeapRange(r), AliasDomain::WholeRoot(root)) => root == r.heap_token,
            (
                AliasDomain::WholeHeap(h),
                AliasDomain::HeapUnrangedChild { heap_token, .. },
            )
            | (
                AliasDomain::HeapUnrangedChild { heap_token, .. },
                AliasDomain::WholeHeap(h),
            ) => h == heap_token,
            (
                AliasDomain::HeapUnrangedChild {
                    heap_token: ha,
                    subtree_root: sa,
                },
                AliasDomain::HeapUnrangedChild {
                    heap_token: hb,
                    subtree_root: sb,
                },
            ) => ha == hb && sa == sb && (self.is_ancestor_of(a, b) || self.is_ancestor_of(b, a)),
            (
                AliasDomain::HeapUnrangedChild { .. },
                AliasDomain::HeapRange(_),
            )
            | (
                AliasDomain::HeapRange(_),
                AliasDomain::HeapUnrangedChild { .. },
            ) => self.is_ancestor_of(a, b) || self.is_ancestor_of(b, a),
            (AliasDomain::HeapRange(ra), AliasDomain::HeapRange(rb)) => {
                if ra.overlaps(&rb) {
                    true
                } else if ra.size == 0 || rb.size == 0 {
                    self.is_ancestor_of(a, b) || self.is_ancestor_of(b, a)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    pub fn has_pending_destroy(&self) -> bool {
        self.resources
            .values()
            .any(|res| res.state == ResourceLifecycleState::PendingDestroy)
    }

    pub fn accounting(&self) -> MemoryAccounting {
        let mut acc = MemoryAccounting {
            retired_count: self.retired_total,
            active_resource_count: self.resources.len(),
            bindless_slots_live: self.descriptors.live_count(),
            bindless_slots_pending_retire: self.descriptors.pending_retire_count(),
            ..MemoryAccounting::default()
        };
        for res in self.resources.values() {
            // Avoid double-counting sub-allocated heap resources in resident bytes.
            let owns_backing = res.heap_range.is_none() && res.parent_token.is_none();
            let sz = res.descriptor.gpu_addr.size_bytes;
            if owns_backing {
                acc.allocated_bytes += sz;
                acc.resident_bytes += sz;
                if res.active_leases > 0 {
                    acc.inflight_bytes += sz;
                }
                if res.state == ResourceLifecycleState::PendingDestroy {
                    acc.reclaimable_bytes += sz;
                }
                if res.descriptor.token.kind == ResourceKind::ExternalIoSurface as u16 {
                    acc.external_iosurface_count += 1;
                    acc.external_iosurface_bytes += sz;
                }
            }
        }
        acc
    }

    pub fn default_visibility_for(coherency: CoherencyMode, external: bool) -> NmVisibilityContract {
        let mut flags = 0u32;
        if coherency == CoherencyMode::HostImportExplicitMaint {
            flags |= visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU
                | visibility_flags::REQUIRES_CPU_INVALIDATE_AFTER_GPU;
        }
        if external {
            flags |= visibility_flags::EXTERNAL_SHARED;
        }
        NmVisibilityContract {
            coherency_mode: coherency as u32,
            cpu_access_mask: 3,
            gpu_access_mask: 3,
            capability_flags: flags,
        }
    }
}

impl ManagedResource {
    #[inline]
    pub fn can_alias_buf(&self) -> bool {
        self.root_is_heap
            || self.aliasable
            || self.root_token.kind == ResourceKind::Buffer as u16
            || self.descriptor.token.kind == ResourceKind::Buffer as u16
    }

    #[inline]
    pub fn barrier_hints(&self) -> u8 {
        let tok = self.descriptor.token;
        let is_buf = tok.kind == ResourceKind::Buffer as u16
            && self.root_token.kind == ResourceKind::Buffer as u16
            && !self.root_is_heap
            && !self.aliasable;
        if is_buf {
            4u8
        } else {
            let is_pure_tex = matches!(
                tok.kind,
                k if k == ResourceKind::Texture2D as u16
                    || k == ResourceKind::TextureView as u16
                    || k == ResourceKind::ExternalIoSurface as u16
            ) && matches!(
                self.root_token.kind,
                k if k == ResourceKind::Texture2D as u16
                    || k == ResourceKind::ExternalIoSurface as u16
            ) && !self.root_is_heap
                && !self.aliasable;
            let mut h = 1u8;
            if is_pure_tex {
                h |= 32u8;
            }
            if self.descriptor.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                h |= 2u8;
            }
            h
        }
    }
}

/// Compact SoA L1-resident snapshot of pinned leases captured under `d.inner` so
/// `prepare_batch_impl` can run unlocked without touching the large `ResourceRegistry`.
/// Keeping `alias_domains` and `flags_hints` separate from 104-byte `descriptors` cuts the hot
/// alias/barrier-hint working set by ~3.5x (~8.4 KiB instead of ~45 KiB).
#[derive(Debug, Default)]
pub struct ResolvedBatchMeta {
    pub as_gen: u64,
    pub registry_id: u64,
    pub domain_epoch: u64,
    pub can_unlock: bool,
    pub alias_domains: Vec<AliasDomain>,
    /// Bits 0..=5: `barrier_hints`; bit 7 (`0x80`): `can_alias_buf`.
    pub flags_hints: Vec<u8>,
    pub index_by_tok: FxHashMap<(u64, u32), u32>,
    pub explicit_ubwc: FxHashMap<u64, ExplicitUbwcMeta>,
    pub ubwc_flag_init: FxHashMap<u64, UbwcFlagInitTarget>,
    pub written_view_roots: Vec<(u64, NmResourceToken)>,
}

impl ResolvedBatchMeta {
    #[inline]
    pub fn clear(&mut self) {
        self.can_unlock = false;
        self.alias_domains.clear();
        self.flags_hints.clear();
        if !self.index_by_tok.is_empty() {
            self.index_by_tok.clear();
        }
        if !self.explicit_ubwc.is_empty() {
            self.explicit_ubwc.clear();
        }
        if !self.ubwc_flag_init.is_empty() {
            self.ubwc_flag_init.clear();
        }
        self.written_view_roots.clear();
        if self.alias_domains.capacity() > 8192 {
            self.alias_domains.shrink_to(2048);
            self.flags_hints.shrink_to(2048);
        }
        if self.written_view_roots.capacity() > 2048 {
            self.written_view_roots.shrink_to(256);
        }
    }

    #[inline]
    pub fn prepare(&mut self, as_gen: u64, registry_id: u64, domain_epoch: u64, est_res: usize) {
        self.as_gen = as_gen;
        self.registry_id = registry_id;
        self.domain_epoch = domain_epoch;
        self.can_unlock = true;
        self.alias_domains.clear();
        self.flags_hints.clear();
        if self.alias_domains.capacity() < est_res {
            self.alias_domains.reserve(est_res);
            self.flags_hints.reserve(est_res);
        }
        if !self.index_by_tok.is_empty() {
            self.index_by_tok.clear();
        }
        if self.index_by_tok.capacity() < est_res {
            self.index_by_tok.reserve(est_res);
        }
        if !self.explicit_ubwc.is_empty() {
            self.explicit_ubwc.clear();
        }
        if !self.ubwc_flag_init.is_empty() {
            self.ubwc_flag_init.clear();
        }
        self.written_view_roots.clear();
    }

    #[inline(always)]
    pub fn lookup_idx(&self, tok: NmResourceToken) -> Option<u32> {
        self.index_by_tok.get(&(tok.id, tok.generation)).copied()
    }
}

/// Read-only view over either the live `ResourceRegistry` (locked) or a pinned per-batch
/// `ResolvedBatchMeta` snapshot + borrowed `vecs.resources` slice (unlocked, zero descriptor copy).
/// `Snap` is only used when `meta.can_unlock == true` (no `HeapUnrangedChild` and no zero-size
/// `HeapRange`), so ancestor walks are unreachable.
#[derive(Clone, Copy)]
pub enum RegistryView<'a> {
    Live(&'a ResourceRegistry),
    Snap(&'a ResolvedBatchMeta, &'a [NmResourceDescriptor]),
}

impl<'a> RegistryView<'a> {
    #[inline]
    pub fn address_space_generation(self) -> u64 {
        match self {
            Self::Live(r) => r.address_space_generation(),
            Self::Snap(m, _) => m.as_gen,
        }
    }

    #[inline]
    pub fn registry_id(self) -> u64 {
        match self {
            Self::Live(r) => r.registry_id(),
            Self::Snap(m, _) => m.registry_id,
        }
    }

    #[inline]
    pub fn domain_epoch(self) -> u64 {
        match self {
            Self::Live(r) => r.domain_epoch(),
            Self::Snap(m, _) => m.domain_epoch,
        }
    }

    #[inline]
    pub fn get_descriptor(self, tok: NmResourceToken) -> Result<NmResourceDescriptor, ResourceError> {
        match self {
            Self::Live(r) => r.get_live(tok).map(|m| m.descriptor),
            Self::Snap(m, descs) => m
                .lookup_idx(tok)
                .map(|idx| descs[idx as usize])
                .ok_or(ResourceError::InvalidToken),
        }
    }

    #[inline]
    pub fn explicit_ubwc(self, token_id: u64) -> Option<ExplicitUbwcMeta> {
        match self {
            Self::Live(r) => r.explicit_ubwc(token_id),
            Self::Snap(m, _) => {
                if m.explicit_ubwc.is_empty() {
                    None
                } else {
                    m.explicit_ubwc.get(&token_id).copied()
                }
            }
        }
    }

    #[inline]
    pub fn has_pending_ubwc_flag_inits(self) -> bool {
        match self {
            Self::Live(r) => r.has_pending_ubwc_flag_inits(),
            Self::Snap(m, _) => !m.ubwc_flag_init.is_empty(),
        }
    }

    #[inline]
    pub fn ubwc_flag_init_target(self, token_id: u64) -> Option<UbwcFlagInitTarget> {
        match self {
            Self::Live(r) => r.ubwc_flag_init_target(token_id),
            Self::Snap(m, _) => {
                if m.ubwc_flag_init.is_empty() {
                    None
                } else {
                    m.ubwc_flag_init.get(&token_id).copied()
                }
            }
        }
    }

    #[inline]
    pub fn va_and_alias(self, tok: NmResourceToken) -> (u64, u64, bool) {
        match self {
            Self::Live(r) => r.get_live(tok).map_or((0, 0, true), |m| {
                let va = m.descriptor.gpu_addr.va;
                let sz = m.descriptor.gpu_addr.size_bytes;
                (va, va.saturating_add(sz), m.can_alias_buf())
            }),
            Self::Snap(m, descs) => m.lookup_idx(tok).map_or((0, 0, true), |idx| {
                let d = &descs[idx as usize];
                let va = d.gpu_addr.va;
                let sz = d.gpu_addr.size_bytes;
                (va, va.saturating_add(sz), (m.flags_hints[idx as usize] & 0x80) != 0)
            }),
        }
    }

    #[inline(always)]
    pub fn barrier_hints(self, tok: NmResourceToken) -> u64 {
        match self {
            Self::Live(r) => r.get_live(tok).map_or(1u64, |m| m.barrier_hints() as u64),
            Self::Snap(m, _) => m
                .lookup_idx(tok)
                .map_or(1u64, |idx| (m.flags_hints[idx as usize] & 0x7F) as u64),
        }
    }

    #[inline(always)]
    pub fn alias_domain_if_registered(self, tok: NmResourceToken) -> Option<AliasDomain> {
        match self {
            Self::Live(r) => r.alias_domain_if_registered(tok),
            Self::Snap(m, _) => m.lookup_idx(tok).map(|idx| m.alias_domains[idx as usize]),
        }
    }

    #[inline]
    pub fn alias_domain(self, tok: NmResourceToken) -> AliasDomain {
        self.alias_domain_if_registered(tok)
            .unwrap_or(AliasDomain::WholeRoot(tok))
    }

    #[inline]
    pub fn alias_domains_overlap(
        self,
        a: NmResourceToken,
        da: AliasDomain,
        b: NmResourceToken,
        db: AliasDomain,
    ) -> bool {
        match self {
            Self::Live(r) => r.alias_domains_overlap(a, da, b, db),
            Self::Snap(_, _) => {
                if a == b {
                    return true;
                }
                match (da, db) {
                    (AliasDomain::WholeRoot(ra), AliasDomain::WholeRoot(rb)) => ra == rb,
                    (AliasDomain::WholeHeap(ha), AliasDomain::WholeHeap(hb)) => ha == hb,
                    (AliasDomain::WholeHeap(h), AliasDomain::HeapRange(r))
                    | (AliasDomain::HeapRange(r), AliasDomain::WholeHeap(h)) => h == r.heap_token,
                    (AliasDomain::WholeRoot(root), AliasDomain::HeapRange(r))
                    | (AliasDomain::HeapRange(r), AliasDomain::WholeRoot(root)) => {
                        root == r.heap_token
                    }
                    (AliasDomain::HeapRange(ra), AliasDomain::HeapRange(rb)) => ra.overlaps(&rb),
                    _ => false,
                }
            }
        }
    }

    #[inline]
    pub fn resources_alias(self, a: NmResourceToken, b: NmResourceToken) -> bool {
        match self {
            Self::Live(r) => r.resources_alias(a, b),
            Self::Snap(_, _) => {
                if a == b {
                    return true;
                }
                self.alias_domains_overlap(a, self.alias_domain(a), b, self.alias_domain(b))
            }
        }
    }

    #[inline]
    pub fn has_ancestor_with_heap_range(
        self,
        token: NmResourceToken,
        heap_token: NmResourceToken,
        offset: u64,
        size: u64,
    ) -> bool {
        match self {
            Self::Live(r) => r.has_ancestor_with_heap_range(token, heap_token, offset, size),
            Self::Snap(_, _) => false,
        }
    }
}
