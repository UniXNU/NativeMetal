//! Rule 5: Queue ordering, Event/Fence dependencies, RAW/WAR/WAW + Heap-Aliasing hazard tracking,
//! and backend-contract-driven CPU/GPU cache ownership (planner NEVER guesses cache flush rules).

use std::collections::BTreeMap;

use native_metal_schema::{
    visibility_flags, CoherencyMode, FenceOpKind, NmFenceDependency, NmResourceDescriptor,
    NmResourceToken,
};

use crate::resource::ResourceRegistry;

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
    owners: BTreeMap<u64, CacheOwner>,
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
        let owner = self.owners.get(&desc.token.id).copied().unwrap_or(CacheOwner::Clean);
        let needs_clean = (desc.visibility.capability_flags
            & visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
            != 0
            || desc.visibility.coherency_mode == CoherencyMode::HostImportExplicitMaint as u32;

        let action = if owner == CacheOwner::CpuDirty && needs_clean {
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

#[derive(Debug, Clone, Copy)]
struct LastGpuAccess {
    token: NmResourceToken,
    stage_mask: u32,
    access_mask: u32,
}

/// Tracks RAW, WAR, WAW, and aliased-heap hazards inside a command buffer and emits minimal barriers.
#[derive(Debug, Default)]
pub struct HazardTracker {
    history: Vec<LastGpuAccess>,
}

impl HazardTracker {
    pub fn record_access(
        &mut self,
        registry: &ResourceRegistry,
        token: NmResourceToken,
        stage_mask: u32,
        access_mask: u32,
    ) -> Option<BarrierRequirement> {
        let mut src_stages = 0u32;
        let mut flush_gpu_writes = false;
        let mut invalidate_gpu_reads = false;

        let cur_writes = (access_mask & ACCESS_WRITE) != 0;
        let cur_reads = (access_mask & (ACCESS_READ | ACCESS_EXEC)) != 0;

        for prev in &self.history {
            if !registry.resources_alias(prev.token, token) {
                continue;
            }
            let prev_writes = (prev.access_mask & ACCESS_WRITE) != 0;
            let prev_reads = (prev.access_mask & (ACCESS_READ | ACCESS_EXEC)) != 0;

            // RAW (prev write -> cur read), WAW (prev write -> cur write), WAR (prev read -> cur write)
            if (prev_writes && (cur_reads || cur_writes)) || (prev_reads && cur_writes) {
                src_stages |= prev.stage_mask;
                if prev_writes {
                    flush_gpu_writes = true;
                }
                if cur_reads || (prev_writes && cur_writes) {
                    invalidate_gpu_reads = true;
                }
            }
        }

        let barrier = if src_stages != 0 {
            // Once synchronized across this barrier, clear prior conflicting entries for aliased tokens.
            self.history
                .retain(|prev| !registry.resources_alias(prev.token, token));
            Some(BarrierRequirement {
                src_stages,
                dst_stages: stage_mask,
                flush_gpu_writes,
                invalidate_gpu_reads,
            })
        } else {
            None
        };

        self.history.push(LastGpuAccess {
            token,
            stage_mask,
            access_mask,
        });
        barrier
    }

    pub fn clear(&mut self) {
        self.history.clear();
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
