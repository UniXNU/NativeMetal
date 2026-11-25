//! Rules 1, 2, 3, 4, 7, 8: Resource lifecycle, Heap aliasing, Bindless descriptor pool,
//! `useResource`/`useHeap` residency leases, completion-gated retirement, and bounded memory pools.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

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

#[derive(Debug, Clone)]
pub struct ManagedResource {
    pub descriptor: NmResourceDescriptor,
    pub state: ResourceLifecycleState,
    pub active_leases: u32,
    pub last_use_fence: Option<NmFenceToken>,
    pub parent_token: Option<NmResourceToken>,
    pub heap_range: Option<HeapSubRange>,
    pub aliasable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceError {
    InvalidToken,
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
#[derive(Debug, Default, Clone)]
pub struct ResourceLeaseSet {
    leases: BTreeMap<u64, (NmResourceToken, u32)>, // token.id -> (token, access_mask)
}

impl ResourceLeaseSet {
    pub fn add(&mut self, token: NmResourceToken, access_mask: u32) {
        self.leases
            .entry(token.id)
            .and_modify(|(_, mask)| *mask |= access_mask)
            .or_insert((token, access_mask));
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
#[derive(Debug)]
pub struct ResourceRegistry {
    address_space_generation: u64,
    limits: MemoryLimits,
    resources: BTreeMap<u64, ManagedResource>,
    pending_retire_records: VecDeque<NmRetireRecord>,
    descriptors: BindlessDescriptorPool,
    retired_total: u64,
}

impl ResourceRegistry {
    pub fn new(address_space_generation: u64, limits: MemoryLimits) -> Self {
        let desc_cap = limits.max_bindless_descriptors;
        Self {
            address_space_generation,
            limits,
            resources: BTreeMap::new(),
            pending_retire_records: VecDeque::new(),
            descriptors: BindlessDescriptorPool::new(desc_cap),
            retired_total: 0,
        }
    }

    pub const fn address_space_generation(&self) -> u64 {
        self.address_space_generation
    }

    pub fn descriptors_mut(&mut self) -> &mut BindlessDescriptorPool {
        &mut self.descriptors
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

        // Validate parent liveness for views and heap sub-allocations.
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
        }

        // Enforce bounded resident memory quota for owned (non-suballocated) allocations.
        if heap_range.is_none() && parent_token.is_none() {
            let current = self.accounting().resident_bytes;
            let next = current
                .checked_add(descriptor.gpu_addr.size_bytes)
                .ok_or(ResourceError::QuotaExceeded("resident_bytes overflow"))?;
            if next > self.limits.max_resident_bytes {
                return Err(ResourceError::QuotaExceeded("max_resident_bytes"));
            }
        }

        let token = descriptor.token;
        let aliasable = (descriptor.visibility.capability_flags & visibility_flags::ALIASED_IN_HEAP) != 0;
        self.resources.insert(
            token.id,
            ManagedResource {
                descriptor,
                state: ResourceLifecycleState::Live,
                active_leases: 0,
                last_use_fence: None,
                parent_token,
                heap_range,
                aliasable,
            },
        );
        Ok(token)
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

    pub fn get_any(&self, token: NmResourceToken) -> Option<&ManagedResource> {
        self.resources
            .get(&token.id)
            .filter(|r| r.descriptor.token == token)
    }

    /// Acquire leases for a batch, automatically retaining parent heaps/textures (Rule 3).
    pub fn acquire_leases(
        &mut self,
        requested: &ResourceLeaseSet,
        submit_fence: NmFenceToken,
    ) -> Result<ResourceLeaseSet, ResourceError> {
        let mut expanded = ResourceLeaseSet::default();
        for (token, access) in requested.iter() {
            let res = self.get_live(token)?;
            let parent = res.parent_token;
            expanded.add(token, access);
            if let Some(p_tok) = parent {
                self.get_live(p_tok)?;
                expanded.add(p_tok, access);
            }
        }
        for (token, _) in expanded.iter() {
            let entry = self
                .resources
                .get_mut(&token.id)
                .ok_or(ResourceError::InvalidToken)?;
            entry.active_leases = entry
                .active_leases
                .checked_add(1)
                .ok_or(ResourceError::QuotaExceeded("active_leases overflow"))?;
            entry.last_use_fence = Some(submit_fence);
        }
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
            self.resources.remove(&token.id);
            self.retired_total += 1;
            Ok(true) // Immediately freed because zero GPU leases exist
        } else {
            entry.state = ResourceLifecycleState::PendingDestroy;
            if let Some(fence) = entry.last_use_fence {
                self.pending_retire_records.push_back(NmRetireRecord {
                    fence,
                    resource_token: token,
                });
            }
            Ok(false) // Deferred until GPU completion
        }
    }

    /// Release batch leases upon GPU completion (Rule 4). Returns tokens physically retired.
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
                    if entry.state == ResourceLifecycleState::PendingDestroy
                        && entry.active_leases == 0
                    {
                        let fence_ok = entry
                            .last_use_fence
                            .is_none_or(|f| f.is_reached_by(&completed_fence));
                        if fence_ok {
                            entry.state = ResourceLifecycleState::Destroyed;
                            should_remove = true;
                        }
                    }
                }
            }
            if should_remove {
                self.resources.remove(&token.id);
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
        self.pending_retire_records.clear();
        self.descriptors.reset_on_device_lost();

        let mut freed = Vec::new();
        let mut to_remove = Vec::new();
        for (&id, entry) in &mut self.resources {
            entry.active_leases = 0;
            entry.last_use_fence = None;
            if entry.state == ResourceLifecycleState::PendingDestroy {
                entry.state = ResourceLifecycleState::Destroyed;
                to_remove.push(id);
                freed.push(entry.descriptor.token);
            }
        }
        for id in to_remove {
            self.resources.remove(&id);
            self.retired_total += 1;
        }
        freed
    }

    /// Check if two resources overlap inside the same `MTLHeap` (Rule 1 aliasing).
    pub fn resources_alias(&self, a: NmResourceToken, b: NmResourceToken) -> bool {
        if a == b {
            return true;
        }
        let (Some(ra), Some(rb)) = (self.get_any(a), self.get_any(b)) else {
            return false;
        };
        match (ra.heap_range, rb.heap_range) {
            (Some(ha), Some(hb)) => ha.overlaps(&hb),
            _ => false,
        }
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
