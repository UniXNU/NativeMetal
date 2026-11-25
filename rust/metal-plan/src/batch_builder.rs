//! Contracts 2 & 4: Arena-buffered `CommandPlan` encoding (zero per-draw FFI),
//! frozen `CommandBatch` serialization, and completion-driven `BatchLifecycleManager`.

use std::collections::{BTreeMap, VecDeque};

use native_metal_schema::{
    command_flags, serialize_command_batch, stage_mask, BackendKind, CommandOpcode, EmitStatus,
    NmCommandRecord, NmFenceDependency, NmFenceToken, NmRelocEntry, NmResourceDescriptor,
    NmResourceToken,
};

use crate::resource::{ResourceError, ResourceLeaseSet, ResourceRegistry};
use crate::sync::{
    validate_fence_dependency, CacheAction, CacheOwnershipTracker, HazardTracker, ACCESS_EXEC,
    ACCESS_READ, ACCESS_WRITE,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    Resource(ResourceError),
    Emit(EmitStatus),
    PassNotOpen,
    PassAlreadyOpen(u32),
    InvalidFence(&'static str),
    InflightLimitExceeded(usize),
    BatchAlreadyCommitted,
}

impl From<ResourceError> for PlanError {
    fn from(e: ResourceError) -> Self {
        Self::Resource(e)
    }
}

impl From<EmitStatus> for PlanError {
    fn from(e: EmitStatus) -> Self {
        Self::Emit(e)
    }
}

#[derive(Debug, Clone)]
enum PlannedOp {
    BeginPass {
        pass_id: u32,
        unsplittable: bool,
    },
    EndPass {
        pass_id: u32,
    },
    BindComputePipeline {
        shader_token: NmResourceToken,
        shader_offset: u64,
        constlen_vec4s: u32,
        full_regs: u32,
        half_regs: u32,
        branchstack: u32,
    },
    DispatchCompute {
        groups: [u32; 3],
        local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: Vec<(NmResourceToken, u32)>,
        push_constants: Vec<u8>,
    },
    BlitFillBuffer {
        dst: NmResourceToken,
        dst_offset: u64,
        size_bytes: u64,
        fill_dword: u32,
    },
    BlitCopyBuffer {
        src: NmResourceToken,
        src_offset: u64,
        dst: NmResourceToken,
        dst_offset: u64,
        size_bytes: u64,
    },
    BlitClearTexture {
        dst: NmResourceToken,
        clear_rgba_u32: [u32; 4],
    },
    BlitCopyTexture {
        src: NmResourceToken,
        dst: NmResourceToken,
        width: u32,
        height: u32,
    },
    WriteTimestamp {
        dst: NmResourceToken,
        dst_offset: u64,
    },
    FenceDep(NmFenceDependency),
    PresentScanout {
        target: NmResourceToken,
    },
}

/// Per-command-buffer arena plan built on the encoding thread with ZERO per-draw FFI (Contract 4).
#[derive(Debug)]
pub struct CommandPlan {
    batch_id: u64,
    backend_kind: BackendKind,
    feature_bits: u64,
    batch_flags: u32,
    active_pass_id: u32,
    next_pass_id: u32,
    ops: Vec<PlannedOp>,
    explicit_leases: ResourceLeaseSet,
    committed: bool,
}

impl CommandPlan {
    pub fn new(batch_id: u64, backend_kind: BackendKind, feature_bits: u64, batch_flags: u32) -> Self {
        Self {
            batch_id,
            backend_kind,
            feature_bits,
            batch_flags,
            active_pass_id: 0,
            next_pass_id: 1,
            ops: Vec::new(),
            explicit_leases: ResourceLeaseSet::default(),
            committed: false,
        }
    }

    /// Rule 3: Explicit `useResource` / `useHeap` residency declaration.
    pub fn use_resource(&mut self, token: NmResourceToken, access_mask: u32) {
        self.explicit_leases.add(token, access_mask);
    }

    pub fn begin_render_pass(&mut self, unsplittable: bool) -> Result<u32, PlanError> {
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        let pid = self.next_pass_id;
        self.next_pass_id += 1;
        self.active_pass_id = pid;
        self.ops.push(PlannedOp::BeginPass {
            pass_id: pid,
            unsplittable,
        });
        Ok(pid)
    }

    pub fn end_render_pass(&mut self) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        let pid = self.active_pass_id;
        self.active_pass_id = 0;
        self.ops.push(PlannedOp::EndPass { pass_id: pid });
        Ok(())
    }

    pub fn bind_compute_pipeline(
        &mut self,
        shader_token: NmResourceToken,
        shader_offset: u64,
        constlen_vec4s: u32,
        full_regs: u32,
        half_regs: u32,
        branchstack: u32,
    ) {
        self.explicit_leases.add(shader_token, ACCESS_EXEC);
        self.ops.push(PlannedOp::BindComputePipeline {
            shader_token,
            shader_offset,
            constlen_vec4s,
            full_regs,
            half_regs,
            branchstack,
        });
    }

    pub fn dispatch_compute(
        &mut self,
        groups: [u32; 3],
        local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: Vec<(NmResourceToken, u32)>,
        push_constants: Vec<u8>,
    ) {
        if let Some(pool) = bindless_pool {
            self.explicit_leases.add(pool, ACCESS_READ);
        }
        for &(tok, mask) in &bound_resources {
            self.explicit_leases.add(tok, mask);
        }
        self.ops.push(PlannedOp::DispatchCompute {
            groups,
            local_size,
            bindless_pool,
            bound_resources,
            push_constants,
        });
    }

    pub fn blit_fill_buffer(
        &mut self,
        dst: NmResourceToken,
        dst_offset: u64,
        size_bytes: u64,
        fill_dword: u32,
    ) {
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitFillBuffer {
            dst,
            dst_offset,
            size_bytes,
            fill_dword,
        });
    }

    pub fn blit_copy_buffer(
        &mut self,
        src: NmResourceToken,
        src_offset: u64,
        dst: NmResourceToken,
        dst_offset: u64,
        size_bytes: u64,
    ) {
        self.explicit_leases.add(src, ACCESS_READ);
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitCopyBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size_bytes,
        });
    }

    pub fn blit_clear_texture(&mut self, dst: NmResourceToken, clear_rgba_u32: [u32; 4]) {
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitClearTexture {
            dst,
            clear_rgba_u32,
        });
    }

    pub fn blit_copy_texture(
        &mut self,
        src: NmResourceToken,
        dst: NmResourceToken,
        width: u32,
        height: u32,
    ) {
        self.explicit_leases.add(src, ACCESS_READ);
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitCopyTexture {
            src,
            dst,
            width,
            height,
        });
    }

    pub fn write_timestamp(&mut self, dst: NmResourceToken, dst_offset: u64) {
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::WriteTimestamp { dst, dst_offset });
    }

    pub fn add_fence_dependency(&mut self, dep: NmFenceDependency) {
        self.ops.push(PlannedOp::FenceDep(dep));
    }

    pub fn present_scanout(&mut self, target: NmResourceToken) {
        self.explicit_leases.add(target, ACCESS_READ);
        self.ops.push(PlannedOp::PresentScanout { target });
    }

    /// Freeze plan, resolve resources/hazards/cache actions, and build a validated binary `CommandBatch`.
    pub fn freeze_to_batch(
        mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
    ) -> Result<FrozenBatch, PlanError> {
        if self.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        self.committed = true;

        let as_gen = registry.address_space_generation();
        let mut resources: Vec<NmResourceDescriptor> = Vec::new();
        let mut res_index_by_id: BTreeMap<u64, u32> = BTreeMap::new();
        let mut cache_actions: Vec<CacheAction> = Vec::new();
        let mut commands: Vec<NmCommandRecord> = Vec::new();
        let mut relocs: Vec<NmRelocEntry> = Vec::new();
        let mut fences: Vec<NmFenceDependency> = Vec::new();
        let mut payload: Vec<u8> = Vec::new();
        let mut hazards = HazardTracker::default();

        // Register all explicitly leased resources first (Rule 3).
        for (tok, access) in self.explicit_leases.iter() {
            let managed = registry.get_live(tok)?;
            if !res_index_by_id.contains_key(&tok.id) {
                let idx = resources.len() as u32;
                resources.push(managed.descriptor);
                res_index_by_id.insert(tok.id, idx);
            }
            let act = cache_tracker.prepare_for_gpu(&managed.descriptor, access);
            if !matches!(act, CacheAction::None) {
                cache_actions.push(act);
            }
        }

        let mut cur_pass_id = 0u32;
        let mut cur_pass_unsplittable = false;

        let ensure_res = |tok: NmResourceToken,
                          resources: &mut Vec<NmResourceDescriptor>,
                          map: &mut BTreeMap<u64, u32>|
         -> Result<u32, PlanError> {
            if let Some(&idx) = map.get(&tok.id) {
                return Ok(idx);
            }
            let managed = registry.get_live(tok)?;
            let idx = resources.len() as u32;
            resources.push(managed.descriptor);
            map.insert(tok.id, idx);
            Ok(idx)
        };

        let emit_barrier_if_needed = |hazards: &mut HazardTracker,
                                      commands: &mut Vec<NmCommandRecord>,
                                      pass_id: u32,
                                      unsplittable: bool,
                                      tok: NmResourceToken,
                                      stg: u32,
                                      acc: u32| {
            if let Some(req) = hazards.record_access(registry, tok, stg, acc) {
                let mut flg = if unsplittable {
                    command_flags::IN_UNSPLITTABLE_PASS
                } else {
                    command_flags::SAFE_SPLIT_POINT
                };
                if req.flush_gpu_writes {
                    flg |= command_flags::REQUIRES_CACHE_FLUSH;
                }
                if req.invalidate_gpu_reads {
                    flg |= command_flags::REQUIRES_CACHE_INVALIDATE;
                }
                commands.push(NmCommandRecord {
                    opcode: CommandOpcode::Barrier as u16,
                    flags: flg,
                    pass_id,
                    resource_start: 0,
                    resource_count: 0,
                    payload_offset: 0,
                    payload_bytes: 0,
                    inline_args: [u64::from(req.src_stages), u64::from(req.dst_stages), 0, 0, 0],
                });
            }
        };

        for op in self.ops {
            let base_flags = if cur_pass_unsplittable {
                command_flags::IN_UNSPLITTABLE_PASS
            } else {
                command_flags::SAFE_SPLIT_POINT
            };

            match op {
                PlannedOp::BeginPass {
                    pass_id,
                    unsplittable,
                } => {
                    cur_pass_id = pass_id;
                    cur_pass_unsplittable = unsplittable;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BeginPass as u16,
                        flags: if unsplittable {
                            command_flags::IN_UNSPLITTABLE_PASS
                        } else {
                            command_flags::SAFE_SPLIT_POINT
                        },
                        pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [u64::from(pass_id), u64::from(unsplittable), 0, 0, 0],
                    });
                }
                PlannedOp::EndPass { pass_id } => {
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::EndPass as u16,
                        flags: command_flags::SAFE_SPLIT_POINT,
                        pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [u64::from(pass_id), 0, 0, 0, 0],
                    });
                    cur_pass_id = 0;
                    cur_pass_unsplittable = false;
                }
                PlannedOp::BindComputePipeline {
                    shader_token,
                    shader_offset,
                    constlen_vec4s,
                    full_regs,
                    half_regs,
                    branchstack,
                } => {
                    let r_idx = ensure_res(shader_token, &mut resources, &mut res_index_by_id)?;
                    let desc = resources[r_idx as usize];
                    let va = desc
                        .gpu_addr
                        .va
                        .checked_add(shader_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if shader_offset > desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        shader_token,
                        stage_mask::COMPUTE,
                        ACCESS_EXEC,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BindComputePipeline as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: r_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            va,
                            u64::from(constlen_vec4s),
                            u64::from(full_regs),
                            u64::from(half_regs),
                            u64::from(branchstack),
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: r_idx,
                        offset_in_resource: shader_offset,
                        expected_va: va,
                        access_flags: ACCESS_EXEC,
                        reserved: 0,
                    });
                }
                PlannedOp::DispatchCompute {
                    groups,
                    local_size,
                    bindless_pool,
                    bound_resources,
                    push_constants,
                } => {
                    let mut bindless_va = 0u64;
                    let mut bindless_ridx = None;
                    if let Some(pool) = bindless_pool {
                        let idx = ensure_res(pool, &mut resources, &mut res_index_by_id)?;
                        bindless_va = resources[idx as usize].gpu_addr.va;
                        bindless_ridx = Some(idx);
                        emit_barrier_if_needed(
                            &mut hazards,
                            &mut commands,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            pool,
                            stage_mask::COMPUTE,
                            ACCESS_READ,
                        );
                    }
                    let mut bound_indices: Vec<(u32, u32)> = Vec::with_capacity(bound_resources.len());
                    for &(tok, mask) in &bound_resources {
                        let ridx = ensure_res(tok, &mut resources, &mut res_index_by_id)?;
                        bound_indices.push((ridx, mask));
                        emit_barrier_if_needed(
                            &mut hazards,
                            &mut commands,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            tok,
                            stage_mask::COMPUTE,
                            mask,
                        );
                    }
                    let pay_off = payload.len() as u32;
                    let pay_len = push_constants.len() as u32;
                    payload.extend_from_slice(&push_constants);
                    // Pad payload to 4-byte boundary for clean dword loading.
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }

                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::DispatchCompute as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: bindless_ridx.unwrap_or(0),
                        resource_count: u32::from(bindless_ridx.is_some()),
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [
                            u64::from(groups[0]) | (u64::from(groups[1]) << 32),
                            u64::from(groups[2]),
                            u64::from(local_size[0]) | (u64::from(local_size[1]) << 32),
                            u64::from(local_size[2]),
                            bindless_va,
                        ],
                    });
                    if let Some(idx) = bindless_ridx {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: idx,
                            offset_in_resource: 0,
                            expected_va: bindless_va,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                    }
                    for (ridx, mask) in bound_indices {
                        let va = resources[ridx as usize].gpu_addr.va;
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: 0,
                            expected_va: va,
                            access_flags: mask,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::BlitFillBuffer {
                    dst,
                    dst_offset,
                    size_bytes,
                    fill_dword,
                } => {
                    let dst_idx = ensure_res(dst, &mut resources, &mut res_index_by_id)?;
                    let desc = resources[dst_idx as usize];
                    let end = dst_offset
                        .checked_add(size_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let dst_va = desc
                        .gpu_addr
                        .va
                        .checked_add(dst_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitFillBuffer as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: dst_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [dst_va, size_bytes, u64::from(fill_dword), 0, 0],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: dst_offset,
                        expected_va: dst_va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::BlitCopyBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size_bytes,
                } => {
                    let src_idx = ensure_res(src, &mut resources, &mut res_index_by_id)?;
                    let dst_idx = ensure_res(dst, &mut resources, &mut res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    let src_end = src_offset
                        .checked_add(size_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let dst_end = dst_offset
                        .checked_add(size_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if src_end > src_desc.gpu_addr.size_bytes || dst_end > dst_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let src_va = src_desc
                        .gpu_addr
                        .va
                        .checked_add(src_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let dst_va = dst_desc
                        .gpu_addr
                        .va
                        .checked_add(dst_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitCopyBuffer as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [src_va, dst_va, size_bytes, u64::from(src_idx), u64::from(dst_idx)],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: src_idx,
                        offset_in_resource: src_offset,
                        expected_va: src_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: dst_offset,
                        expected_va: dst_va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::BlitClearTexture {
                    dst,
                    clear_rgba_u32,
                } => {
                    let dst_idx = ensure_res(dst, &mut resources, &mut res_index_by_id)?;
                    let desc = resources[dst_idx as usize];
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitClearTexture as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: dst_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            desc.gpu_addr.va,
                            u64::from(desc.width) | (u64::from(desc.height) << 32),
                            u64::from(desc.stride_bytes)
                                | (u64::from(desc.pixel_format) << 32)
                                | (u64::from(desc.layout) << 48),
                            u64::from(clear_rgba_u32[0]) | (u64::from(clear_rgba_u32[1]) << 32),
                            u64::from(clear_rgba_u32[2]) | (u64::from(clear_rgba_u32[3]) << 32),
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: 0,
                        expected_va: desc.gpu_addr.va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::BlitCopyTexture {
                    src,
                    dst,
                    width,
                    height,
                } => {
                    let src_idx = ensure_res(src, &mut resources, &mut res_index_by_id)?;
                    let dst_idx = ensure_res(dst, &mut resources, &mut res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitCopyTexture as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            src_desc.gpu_addr.va,
                            dst_desc.gpu_addr.va,
                            u64::from(width) | (u64::from(height) << 32),
                            u64::from(src_desc.stride_bytes)
                                | (u64::from(dst_desc.stride_bytes) << 32),
                            u64::from(src_desc.pixel_format)
                                | (u64::from(dst_desc.pixel_format) << 16)
                                | (u64::from(src_desc.layout) << 32)
                                | (u64::from(dst_desc.layout) << 48),
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: src_idx,
                        offset_in_resource: 0,
                        expected_va: src_desc.gpu_addr.va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: 0,
                        expected_va: dst_desc.gpu_addr.va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::WriteTimestamp { dst, dst_offset } => {
                    let dst_idx = ensure_res(dst, &mut resources, &mut res_index_by_id)?;
                    let desc = resources[dst_idx as usize];
                    let end = dst_offset
                        .checked_add(8)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let va = desc
                        .gpu_addr
                        .va
                        .checked_add(dst_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::WriteTimestamp as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: dst_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [va, 0, 0, 0, 0],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: dst_offset,
                        expected_va: va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::FenceDep(dep) => {
                    validate_fence_dependency(&dep, self.backend_kind as u32, min_fence_generation)
                        .map_err(PlanError::InvalidFence)?;
                    let fence_idx = fences.len() as u32;
                    fences.push(dep);
                    let opcode = if dep.op_kind == native_metal_schema::FenceOpKind::Wait as u32
                        || dep.op_kind == native_metal_schema::FenceOpKind::EventWait as u32
                    {
                        CommandOpcode::WaitFence
                    } else {
                        CommandOpcode::SignalFence
                    };
                    commands.push(NmCommandRecord {
                        opcode: opcode as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            u64::from(fence_idx),
                            dep.token.value,
                            u64::from(dep.stage_mask),
                            0,
                            0,
                        ],
                    });
                }
                PlannedOp::PresentScanout { target } => {
                    let idx = ensure_res(target, &mut resources, &mut res_index_by_id)?;
                    let desc = resources[idx as usize];
                    crate::layout::validate_gop_scanout_target(&desc)
                        .map_err(PlanError::InvalidFence)?;
                    emit_barrier_if_needed(
                        &mut hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        target,
                        stage_mask::ALL_COMMANDS,
                        ACCESS_READ,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::PresentScanout as u16,
                        flags: command_flags::SAFE_SPLIT_POINT,
                        pass_id: 0,
                        resource_start: idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            desc.gpu_addr.va,
                            u64::from(desc.width),
                            u64::from(desc.height),
                            u64::from(desc.stride_bytes),
                            u64::from(desc.pixel_format),
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: idx,
                        offset_in_resource: 0,
                        expected_va: desc.gpu_addr.va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                }
            }
        }

        let batch_bytes = serialize_command_batch(
            self.backend_kind,
            self.feature_bits,
            self.batch_flags,
            as_gen,
            self.batch_id,
            &commands,
            &resources,
            &relocs,
            &fences,
            &payload,
        )?;

        Ok(FrozenBatch {
            batch_id: self.batch_id,
            address_space_generation: as_gen,
            batch_bytes,
            leases: self.explicit_leases,
            required_cache_actions: cache_actions,
            command_count: commands.len(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct FrozenBatch {
    pub batch_id: u64,
    pub address_space_generation: u64,
    pub batch_bytes: Vec<u8>,
    pub leases: ResourceLeaseSet,
    pub required_cache_actions: Vec<CacheAction>,
    pub command_count: usize,
}

#[derive(Debug)]
struct InflightBatch {
    batch_id: u64,
    fence: NmFenceToken,
    leases: ResourceLeaseSet,
}

/// Contract 4: Tracks in-flight batches and drives retirement strictly from GPU completion events
/// (plus safe abandonment on command-buffer failure, GPU reset, or WindowServer restart).
#[derive(Debug)]
pub struct BatchLifecycleManager {
    max_inflight: usize,
    inflight: VecDeque<InflightBatch>,
    discarded_on_reset: u64,
}

impl BatchLifecycleManager {
    pub fn new(max_inflight: usize) -> Self {
        Self {
            max_inflight,
            inflight: VecDeque::new(),
            discarded_on_reset: 0,
        }
    }

    pub fn track_submitted(
        &mut self,
        registry: &mut ResourceRegistry,
        frozen: &FrozenBatch,
        fence: NmFenceToken,
    ) -> Result<(), PlanError> {
        if self.inflight.len() >= self.max_inflight {
            return Err(PlanError::InflightLimitExceeded(self.max_inflight));
        }
        let expanded = registry.acquire_leases(&frozen.leases, fence)?;
        self.inflight.push_back(InflightBatch {
            batch_id: frozen.batch_id,
            fence,
            leases: expanded,
        });
        Ok(())
    }

    /// Completion-driven retirement: releases leases & frees `PendingDestroy` resources.
    pub fn on_gpu_completion(
        &mut self,
        registry: &mut ResourceRegistry,
        completed_fence: NmFenceToken,
    ) -> Vec<NmResourceToken> {
        let mut retired = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.inflight.len());
        while let Some(batch) = self.inflight.pop_front() {
            if batch.fence.is_reached_by(&completed_fence) {
                let mut freed = registry.release_leases_on_completion(&batch.leases, completed_fence);
                retired.append(&mut freed);
            } else {
                remaining.push_back(batch);
            }
        }
        self.inflight = remaining;
        retired
    }

    /// Safely abandon all in-flight batches on GPU reset or WindowServer restart (Contract 4).
    pub fn on_device_reset(
        &mut self,
        registry: &mut ResourceRegistry,
        new_as_generation: u64,
    ) -> Vec<NmResourceToken> {
        self.discarded_on_reset += self.inflight.len() as u64;
        self.inflight.clear();
        registry.on_device_reset(new_as_generation)
    }

    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    pub fn inflight_batch_ids(&self) -> Vec<u64> {
        self.inflight.iter().map(|b| b.batch_id).collect()
    }

    pub const fn discarded_on_reset_count(&self) -> u64 {
        self.discarded_on_reset
    }
}
