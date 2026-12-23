//! Rules 1, 2, 3, 4, 7, 8: Resource lifecycle, Heap aliasing, Bindless descriptor pool,
//! `useResource`/`useHeap` residency leases, completion-gated retirement, and bounded memory pools.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::FxHashMap;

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
    #[inline]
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

    #[inline]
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
    /// Optional logical backing size for best-fit pooled UBWC_4 textures (physical BO capacity stays
    /// in `descriptor.gpu_addr.size_bytes` for quota and cache-maintenance invariants).
    pub logical_size_bytes: Option<u64>,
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

    /// Reclaim slots whose retirement fence has been reached.
    pub fn retire(&mut self, completed_fence: NmFenceToken) -> usize {
        let mut reclaimed = 0usize;
        let mut remaining = VecDeque::with_capacity(self.pending_retire.len());
        while let Some((slot, fence)) = self.pending_retire.pop_front() {
            if fence.is_reached_by(&completed_fence) {
                self.free_list.push_back(slot);
                reclaimed += 1;
            } else {
                remaining.push_back((slot, fence));
            }
        }
        self.pending_retire = remaining;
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
#[derive(Debug, Clone)]
pub struct ResourceLeaseSet {
    leases: FxHashMap<(u64, u32), (NmResourceToken, u32)>, // (token.id, token.generation) -> (token, access_mask)
    tx_active: bool,
    tx_undo: Vec<((u64, u32), Option<(NmResourceToken, u32)>)>,
    /// Direct-mapped 256-slot `(key, mask)` fast cache avoiding FxHashMap lookups on repeated
    /// compute/draw buffers (fits in 4 KiB L1D and handles WindowServer's 400+ active leases with minimal collisions).
    /// Cleared on `clear()` and `rollback_tx()` so rolled-back entries can never hit.
    recent: [((u64, u32), u32); 256],
}

impl Default for ResourceLeaseSet {
    fn default() -> Self {
        Self {
            leases: FxHashMap::default(),
            tx_active: false,
            tx_undo: Vec::new(),
            recent: [((0, 0), 0); 256],
        }
    }
}

impl ResourceLeaseSet {
    pub fn with_capacity(lease_cap: usize, undo_cap: usize) -> Self {
        Self {
            leases: FxHashMap::with_capacity_and_hasher(lease_cap, Default::default()),
            tx_active: false,
            tx_undo: Vec::with_capacity(undo_cap),
            recent: [((0, 0), 0); 256],
        }
    }

    #[inline(always)]
    fn recent_slot(key: (u64, u32)) -> usize {
        ((key.0 ^ (key.0 >> 8)) as usize) & 255
    }

    #[inline(always)]
    fn record_recent(&mut self, key: (u64, u32), mask: u32) {
        if key.0 == 0 {
            return;
        }
        self.recent[Self::recent_slot(key)] = (key, mask);
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.leases.capacity()
    }

    #[inline]
    pub fn reserve(&mut self, lease_cap: usize, undo_cap: usize) {
        if self.leases.capacity() < lease_cap {
            self.leases.reserve(lease_cap - self.leases.len());
        }
        if self.tx_undo.capacity() < undo_cap {
            self.tx_undo.reserve(undo_cap - self.tx_undo.len());
        }
    }

    #[inline]
    pub fn insert_no_tx(&mut self, token: NmResourceToken, access_mask: u32) {
        debug_assert!(!self.tx_active);
        let key = (token.id, token.generation);
        if key.0 != 0 {
            let (rk, rmask) = self.recent[Self::recent_slot(key)];
            if rk == key && (rmask & access_mask) == access_mask {
                return;
            }
        }
        let final_mask = match self.leases.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                let entry = occ.get_mut();
                entry.1 |= access_mask;
                entry.1
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert((token, access_mask));
                access_mask
            }
        };
        self.record_recent(key, final_mask);
    }

    pub fn add(&mut self, token: NmResourceToken, access_mask: u32) {
        let key = (token.id, token.generation);
        if key.0 != 0 {
            let (rk, rmask) = self.recent[Self::recent_slot(key)];
            if rk == key && (rmask & access_mask) == access_mask {
                return;
            }
        }
        use std::collections::hash_map::Entry;
        let final_mask = match self.leases.entry(key) {
            Entry::Occupied(mut occ) => {
                let entry = occ.get_mut();
                let next = entry.1 | access_mask;
                if next != entry.1 {
                    if self.tx_active {
                        self.tx_undo.push((key, Some(*entry)));
                    }
                    entry.1 = next;
                }
                next
            }
            Entry::Vacant(vac) => {
                if self.tx_active {
                    self.tx_undo.push((key, None));
                }
                vac.insert((token, access_mask));
                access_mask
            }
        };
        self.record_recent(key, final_mask);
    }

    /// Drops every lease and any open transaction, keeping the undo log's capacity.
    pub fn clear(&mut self) {
        self.leases.clear();
        self.tx_active = false;
        self.tx_undo.clear();
        self.recent = [((0, 0), 0); 256];
    }

    pub fn begin_tx(&mut self) {
        self.tx_undo.clear();
        self.tx_active = true;
    }

    pub fn commit_tx(&mut self) {
        self.tx_active = false;
        self.tx_undo.clear();
    }

    pub fn rollback_tx(&mut self) {
        self.tx_active = false;
        self.recent = [((0, 0), 0); 256];
        for (key, prev) in self.tx_undo.drain(..).rev() {
            match prev {
                Some(v) => {
                    self.leases.insert(key, v);
                }
                None => {
                    self.leases.remove(&key);
                }
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (NmResourceToken, u32)> + '_ {
        self.leases.values().copied()
    }

    pub fn len(&self) -> usize {
        self.leases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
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
        }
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
                logical_size_bytes: None,
            },
        );
        Ok(token)
    }

    /// Rebinds logical image metadata when an idle owned UBWC_4 BO is reused via best-fit pooling.
    /// Keeps `descriptor.gpu_addr.size_bytes` unchanged so `owned_resident_bytes` and cache
    /// maintenance continue to track the full physical BO allocation.
    pub fn rebind_ubwc4_metadata(
        &mut self,
        token: NmResourceToken,
        width: u32,
        height: u32,
        pixel_format: u16,
        stride_bytes: u32,
        logical_size_bytes: u64,
    ) -> Result<(), ResourceError> {
        let entry = self
            .resources
            .get_mut(&token.id)
            .ok_or(ResourceError::InvalidToken)?;
        if entry.descriptor.token != token || entry.state != ResourceLifecycleState::Live {
            return Err(ResourceError::ResourceNotLive(token));
        }
        if entry.parent_token.is_some() || logical_size_bytes == 0 || logical_size_bytes > entry.descriptor.gpu_addr.size_bytes {
            return Err(ResourceError::RangeOutOfBounds);
        }
        entry.descriptor.width = width;
        entry.descriptor.height = height;
        entry.descriptor.pixel_format = pixel_format;
        entry.descriptor.stride_bytes = stride_bytes;
        entry.logical_size_bytes = Some(logical_size_bytes);
        Ok(())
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
        self.register_resource(desc, Some(heap_token), Some(range))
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
            let mut slow = first.parent_token;
            if slow.is_some() {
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
                    ancestors.push((anc, access));
                    if fast == Some(anc) {
                        break;
                    }
                    slow = anc_res.parent_token;
                    fast = fast
                        .and_then(|t| self.get_any(t).and_then(|r| r.parent_token))
                        .and_then(|t| self.get_any(t).and_then(|r| r.parent_token));
                }
            }
        }
        for (anc, access) in ancestors.drain(..) {
            leases.insert_no_tx(anc, access);
        }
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
            if let Some(removed) = self.resources.remove(&token.id) {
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
                    entry.active_leases = entry.active_leases.saturating_sub(1);
                    entry.last_use_fences.retain_unreached(&completed_fence);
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
                if let Some(removed) = self.resources.remove(&token.id) {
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
        let mut remaining = VecDeque::with_capacity(self.pending_retire_records.len());
        while let Some(rec) = self.pending_retire_records.pop_front() {
            if !rec.fence.is_reached_by(&completed_fence) {
                remaining.push_back(rec);
            }
        }
        self.pending_retire_records = remaining;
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
            if let Some(removed) = self.resources.remove(&id) {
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
