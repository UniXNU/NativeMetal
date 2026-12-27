// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Contracts 2 & 4: Arena-buffered `CommandPlan` encoding (zero per-draw FFI),
//! frozen `CommandBatch` serialization, and completion-driven `BatchLifecycleManager`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, OnceLock};

#[inline]
fn disable_indirect_clean_only() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var_os("NATIVE_METAL_DISABLE_INDIRECT_CLEAN_ONLY")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

#[inline]
fn disable_cs_tex_membarrier() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var_os("NATIVE_METAL_DISABLE_CS_TEX_MEMBARRIER")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

#[inline]
fn disable_useresource_sp_stages() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var_os("NATIVE_METAL_DISABLE_USERESOURCE_SP_STAGES")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

std::thread_local! {
    static LAST_REJECT_DETAIL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Records why the current freeze refused a command (read back with `take_last_reject_detail`).
fn note_reject_detail(detail: String) {
    LAST_REJECT_DETAIL.with(|d| *d.borrow_mut() = Some(detail));
}

/// Detail of the last planning refusal on this thread, if one was recorded; clears it.
pub fn take_last_reject_detail() -> Option<String> {
    LAST_REJECT_DETAIL.with(|d| d.borrow_mut().take())
}

use native_metal_schema::{
    batch_flags, begin_pass_flags, command_flags, serialize_command_batch,
    serialize_command_batch_inprocess_into, stage_mask, BackendKind, CommandOpcode, EmitStatus,
    ImageLayout, IndexType, LoadAction, NmBufferTextureCopyPayload, NmCommandRecord,
    NmFenceDependency, NmFenceToken, NmFsPrefetchPayload, NmMipmapGenPayload, NmRelocEntry,
    NmRenderPassAttachmentDesc, NmRenderPassBeginPayload, NmRenderPipelineBinningExtPayload,
    NmRenderPipelineExt2Payload, NmRenderPipelineLinkageExtPayload, NmRenderPipelineMrtExtPayload,
    NmResourceDescriptor,
    NmResourceToken, NmVertexAttributeDesc, NmVertexBufferBinding, NmVertexInputPayload,
    PixelFormat, PrimitiveType, RenderMode, ResourceKind, StoreAction, VisibilityResultMode,
    VisibilityResultType,
};

use crate::layout::{
    bytes_per_pixel, compute_linear_mip_layout_with_pitch0,
    compute_tiled63_mip_layout_with_pitch0,
    decide_render_mode_for_pass_mrt_checked_for_chip,
    validate_tiled63_surface, GmemAttachmentCheck, RenderModeDecision,
};
use crate::render_pass::{
    DepthStencilState, RenderPassAttachment, RenderPassDescriptor, RenderPipelineMrtExt,
    RenderPipelineState, ScissorRect, VertexAttributeSpec, VertexBufferBindingSpec, ViewportRect,
};
use crate::resource::{
    RegistryView, ResolvedBatchMeta, ResourceError, ResourceLeaseSet, ResourceRegistry,
};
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
    /// Internal sentinel returned by unlocked `prepare_inprocess_unlocked_with_scratch` when a
    /// command references a token absent from the pre-resolved explicit lease snapshot.
    NeedsLiveRegistry,
    /// Returned when a render pass containing one or more virtual zero-BO `MTLStorageModeMemoryless`
    /// attachments (`va == 0`) must execute in `RenderMode::Sysmem` (e.g. `real_self_feedback_loop`,
    /// multi-tile UAV writes, or GMEM budget overflow) and requires lazy backing BO materialization.
    NeedsMemorylessBacking(Vec<NmResourceToken>),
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

/// 72-byte POD compute shader reflection matching `nm::pm4::NmComputePipelineReflection`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputePipelineReflectionPayload {
    pub instrlen: u32,
    pub shared_size_bytes: u32,
    pub threadsize_mode: u32,
    pub flags: u32,
    pub local_id_regid: u32,
    pub linear_local_id_regid: u32,
    pub wgid_constid: u32,
    pub wgsize_constid: u32,
    pub wgoffset_constid: u32,
    pub wg_tile_width: u32,
    pub wg_tile_height: u32,
    pub ntex_nsamp_nuav: u32,
    pub pvtmem_va: u64,
    pub pvtmem_size_per_item: u32,
    pub pvtmem_hw_stack_size: u32,
    pub pvtmem_total_size: u32,
    pub pvtmem_stack_offset: u32,
}

const _: () = assert!(core::mem::size_of::<ComputePipelineReflectionPayload>() == 72);

impl Default for ComputePipelineReflectionPayload {
    fn default() -> Self {
        Self {
            instrlen: 1,
            shared_size_bytes: 0,
            threadsize_mode: 1,
            flags: 0x1E, // bindless tex/samp/uav/ubo enabled
            local_id_regid: 0xFC,
            linear_local_id_regid: 0xFC,
            wgid_constid: 0xFC,
            wgsize_constid: 0xFC,
            wgoffset_constid: 0xFC,
            wg_tile_width: 4,
            wg_tile_height: 4,
            ntex_nsamp_nuav: 0,
            pvtmem_va: 0,
            pvtmem_size_per_item: 0,
            pvtmem_hw_stack_size: 0,
            pvtmem_total_size: 0,
            pvtmem_stack_offset: 0,
        }
    }
}

/// Index range into one of a `CommandPlan`'s side arenas (`PlanArenas`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ArenaRange {
    start: u32,
    len: u32,
}

impl ArenaRange {
    #[inline]
    fn of<T>(self, arena: &[T]) -> &[T] {
        let s = self.start as usize;
        &arena[s..s + self.len as usize]
    }

    #[inline]
    fn len(self) -> usize {
        self.len as usize
    }
}

/// Appends `items` to `arena` and returns the range they occupy.
#[inline]
fn push_range<T: Copy>(arena: &mut Vec<T>, items: &[T]) -> ArenaRange {
    let start = arena.len() as u32;
    arena.extend_from_slice(items);
    ArenaRange { start, len: items.len() as u32 }
}

/// Validates an explicit bindless table slice: slot `0..8`, at least one 64 B descriptor,
/// 64 B-aligned offset and size (Adreno 740 `SP_*_BINDLESS_BASE` 64B descriptor alignment,
/// matching Mesa Turnip `FDL6_TEX_CONST_DWORDS = 16 dwords`).
fn check_bindless_slice(slot: u32, offset: u64, slice_bytes: u64) -> Result<(), PlanError> {
    const MIN_BINDLESS_SLICE_BYTES: u64 = 64;
    if slot >= 8 || slice_bytes < MIN_BINDLESS_SLICE_BYTES {
        return Err(EmitStatus::InvalidArgument.into());
    }
    if ((offset | slice_bytes) & 0x3Fu64) != 0 {
        return Err(EmitStatus::InvalidAlignment.into());
    }
    Ok(())
}

/// Immutable pre-built render pipeline shared via `Arc` across draws and command buffers.
/// Eliminates per-draw pipeline descriptor validation and ~720-byte struct copies on PSO binds.
#[derive(Debug)]
pub struct PrebuiltRenderPipeline {
    pub pso: RenderPipelineState,
    pub mrt_ext: Option<RenderPipelineMrtExt>,
    pub linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
    pub ext2: Option<NmRenderPipelineExt2Payload>,
    pub binning_ext: Option<NmRenderPipelineBinningExtPayload>,
    pub ext2_bos: Vec<NmResourceToken>,
    pub sds_va: u64,
    pub sds_dwords: u32,
    pub bin_sds_dwords: u32,
    pub sds_bo: Option<NmResourceToken>,
}

/// Render-pipeline bind payload, kept out of line so `PlannedOp` stays small and `Copy`.
#[derive(Debug, Clone, Copy)]
struct PlannedRenderPipeline {
    pso: RenderPipelineState,
    mrt_ext: Option<RenderPipelineMrtExt>,
    linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
    ext2: Option<NmRenderPipelineExt2Payload>,
    binning_ext: Option<NmRenderPipelineBinningExtPayload>,
    ext2_bos: ArenaRange,
    fill_mode: u32,
    sds_va: u64,
    sds_dwords: u32,
    bin_sds_dwords: u32,
    sds_bo: Option<NmResourceToken>,
}

/// Compact 24-byte arena entry: fast `Cached` path clones only an `Arc` + 3 dynamic scalars,
/// and `Inline` indexes `PlanArenas::inline_render_pipelines` with zero heap allocations.
#[derive(Debug)]
enum PlannedRenderPipelineEntry {
    Inline(u32),
    Cached {
        prebuilt: Arc<PrebuiltRenderPipeline>,
        cull_mode: u32,
        front_facing_cw: bool,
        fill_mode: u32,
    },
}

/// Compute-pipeline bind payload, kept out of line for the same reason.
#[derive(Debug, Clone, Copy)]
struct PlannedComputePipeline {
    shader_token: NmResourceToken,
    shader_offset: u64,
    constlen_vec4s: u32,
    full_regs: u32,
    half_regs: u32,
    branchstack: u32,
    reflection: Option<ComputePipelineReflectionPayload>,
    pvtmem_bo: Option<NmResourceToken>,
}

/// Variable-length and large op payloads of one `CommandPlan`. `PlannedOp`s refer to them by
/// index or `ArenaRange`, so recording an op never allocates once a pooled plan is warm, and
/// `reset_for_reuse` keeps every capacity for the next command buffer.
#[derive(Debug, Default)]
struct PlanArenas {
    pass_descs: Vec<RenderPassDescriptor>,
    /// Color-attachment vectors of reset pass descriptors, reused by `begin_render_pass_from_parts`.
    spare_color_vecs: Vec<Vec<RenderPassAttachment>>,
    render_pipelines: Vec<PlannedRenderPipelineEntry>,
    inline_render_pipelines: Vec<PlannedRenderPipeline>,
    compute_pipelines: Vec<PlannedComputePipeline>,
    viewports: Vec<(ViewportRect, ScissorRect, u32, u32)>,
    vb_bindings: Vec<VertexBufferBindingSpec>,
    vb_sizes: Vec<u64>,
    vb_attrs: Vec<VertexAttributeSpec>,
    bytes: Vec<u8>,
    resource_refs: Vec<(NmResourceToken, u32)>,
    tokens: Vec<NmResourceToken>,
    /// Scratch for GMEM pass fusion, which rebuilds the op list into it.
    spare_ops: Vec<PlannedOp>,
    spare_pass_ids: Vec<u32>,
}

/// Arena lengths captured at the start of `run_transactional`, restored on rollback.
#[derive(Debug, Clone, Copy)]
struct ArenaMark {
    pass_descs: usize,
    render_pipelines: usize,
    inline_render_pipelines: usize,
    compute_pipelines: usize,
    viewports: usize,
    vb_bindings: usize,
    vb_sizes: usize,
    vb_attrs: usize,
    bytes: usize,
    resource_refs: usize,
    tokens: usize,
}

/// A pooled plan keeps at most this many bytes per arena across `reset_for_reuse`; a larger one
/// (left by an unusually big command buffer) is shrunk so one spike does not pin memory forever.
const MAX_RETAINED_ARENA_BYTES: usize = 2 * 1024 * 1024;
const MAX_SPARE_COLOR_VECS: usize = 8;

#[inline]
fn clear_and_cap<T>(v: &mut Vec<T>) {
    v.clear();
    let elem = core::mem::size_of::<T>().max(1);
    if v.capacity().saturating_mul(elem) > MAX_RETAINED_ARENA_BYTES {
        v.shrink_to(MAX_RETAINED_ARENA_BYTES / elem / 2);
    }
}

impl PlanArenas {
    fn mark(&self) -> ArenaMark {
        ArenaMark {
            pass_descs: self.pass_descs.len(),
            render_pipelines: self.render_pipelines.len(),
            inline_render_pipelines: self.inline_render_pipelines.len(),
            compute_pipelines: self.compute_pipelines.len(),
            viewports: self.viewports.len(),
            vb_bindings: self.vb_bindings.len(),
            vb_sizes: self.vb_sizes.len(),
            vb_attrs: self.vb_attrs.len(),
            bytes: self.bytes.len(),
            resource_refs: self.resource_refs.len(),
            tokens: self.tokens.len(),
        }
    }

    fn truncate_to(&mut self, m: ArenaMark) {
        self.pass_descs.truncate(m.pass_descs);
        self.render_pipelines.truncate(m.render_pipelines);
        self.inline_render_pipelines.truncate(m.inline_render_pipelines);
        self.compute_pipelines.truncate(m.compute_pipelines);
        self.viewports.truncate(m.viewports);
        self.vb_bindings.truncate(m.vb_bindings);
        self.vb_sizes.truncate(m.vb_sizes);
        self.vb_attrs.truncate(m.vb_attrs);
        self.bytes.truncate(m.bytes);
        self.resource_refs.truncate(m.resource_refs);
        self.tokens.truncate(m.tokens);
    }

    fn clear(&mut self) {
        for mut pd in self.pass_descs.drain(..) {
            if self.spare_color_vecs.len() < MAX_SPARE_COLOR_VECS && pd.color_attachments.capacity() <= 8 {
                pd.color_attachments.clear();
                self.spare_color_vecs.push(pd.color_attachments);
            }
        }
        clear_and_cap(&mut self.pass_descs);
        clear_and_cap(&mut self.render_pipelines);
        clear_and_cap(&mut self.inline_render_pipelines);
        clear_and_cap(&mut self.compute_pipelines);
        clear_and_cap(&mut self.viewports);
        clear_and_cap(&mut self.vb_bindings);
        clear_and_cap(&mut self.vb_sizes);
        clear_and_cap(&mut self.vb_attrs);
        clear_and_cap(&mut self.bytes);
        clear_and_cap(&mut self.resource_refs);
        clear_and_cap(&mut self.tokens);
        clear_and_cap(&mut self.spare_ops);
        clear_and_cap(&mut self.spare_pass_ids);
    }
}

/// One recorded encoder command. `Copy` and small: variable-length or large payloads live in the
/// owning plan's `PlanArenas` and are referenced by index / `ArenaRange`.
#[derive(Debug, Clone, Copy)]
enum PlannedOp {
    BeginPass {
        pass_id: u32,
        unsplittable: bool,
        /// Index into `PlanArenas::pass_descs`.
        desc: Option<u32>,
        array_len: u32,
    },
    EndPass {
        pass_id: u32,
    },
    BindRenderPipeline {
        /// Index into `PlanArenas::render_pipelines`.
        pipeline: u32,
    },
    SetViewportScissor {
        viewport: ViewportRect,
        scissor: ScissorRect,
        viewport_index: u32,
        flags: u32,
    },
    SetViewportsScissors {
        entries: ArenaRange,
    },
    SetVertexBuffers {
        bindings: ArenaRange,
        /// Empty when the caller gave no binding sizes.
        binding_sizes: ArenaRange,
        attrs: ArenaRange,
    },
    SetDepthStencilState {
        ds: DepthStencilState,
    },
    SetDepthBias {
        depth_bias: f32,
        slope_scale: f32,
        clamp: f32,
        depth_clip_clamp: bool,
        flags: u32,
    },
    SetVisibilityResult {
        mode: VisibilityResultMode,
        offset: u64,
    },
    SetBlendColor {
        rgba: [f32; 4],
    },
    SetGraphicsConstants {
        stage: u32,
        dst_off_vec4s: u32,
        bytes: ArenaRange,
    },
    SetGraphicsConstantsIndirect {
        stage: u32,
        dst_off_vec4s: u32,
        buffer: NmResourceToken,
        offset: u64,
        num_vec4s: u32,
    },
    SetGraphicsBindless {
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: ArenaRange,
    },
    SetComputeBindless {
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: ArenaRange,
    },
    SetShaderUbo {
        stage: u32,
        ubo_idx: u32,
        buffer: NmResourceToken,
        offset: u64,
        size_bytes: u64,
    },
    SetFsPrefetch {
        payload: NmFsPrefetchPayload,
    },
    DrawPrimitives {
        prim_type: PrimitiveType,
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    },
    DrawIndexedPrimitives {
        prim_type: PrimitiveType,
        index_buffer: NmResourceToken,
        index_offset: u64,
        index_type: IndexType,
        index_count: u32,
        instance_count: u32,
        vertex_offset: i32,
        base_instance: u32,
        prim_restart_flags: u32,
        prim_restart_index: u32,
    },
    DrawPrimitivesIndirect {
        prim_type: PrimitiveType,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndexedPrimitivesIndirect {
        prim_type: PrimitiveType,
        index_buffer: NmResourceToken,
        index_offset: u64,
        index_type: IndexType,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        draw_count: u32,
        stride: u32,
        prim_restart_flags: u32,
        prim_restart_index: u32,
    },
    BindComputePipeline {
        /// Index into `PlanArenas::compute_pipelines`.
        pipeline: u32,
    },
    DispatchCompute {
        groups: [u32; 3],
        local_size: [u32; 3],
        last_local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: ArenaRange,
        push_constants: ArenaRange,
    },
    DispatchComputeIndirect {
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        local_size: [u32; 3],
        num_workgroups_constid: u32,
        bindless_pool: Option<NmResourceToken>,
        bound_resources: ArenaRange,
        push_constants: ArenaRange,
        scratch_buffer: Option<(NmResourceToken, u64)>,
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
        rot_mode: u8,
    },
    BlitCopyTextureRect {
        src: NmResourceToken,
        src_byte_offset: u64,
        src_width: u32,
        src_height: u32,
        src_stride: u32,
        src_x: u32,
        src_y: u32,
        dst: NmResourceToken,
        dst_byte_offset: u64,
        dst_width: u32,
        dst_height: u32,
        dst_stride: u32,
        dst_x: u32,
        dst_y: u32,
        copy_width: u32,
        copy_height: u32,
    },
    BlitCopyBufferToTexture {
        src_buf: NmResourceToken,
        src_offset: u64,
        src_bytes_per_row: u32,
        dst_tex: NmResourceToken,
        dst_tex_byte_offset: u64,
        dst_tex_width: u32,
        dst_tex_height: u32,
        dst_tex_stride: u32,
        origin_x: u32,
        origin_y: u32,
        copy_width: u32,
        copy_height: u32,
    },
    BlitCopyTextureToBuffer {
        src_tex: NmResourceToken,
        src_tex_byte_offset: u64,
        src_tex_width: u32,
        src_tex_height: u32,
        src_tex_stride: u32,
        origin_x: u32,
        origin_y: u32,
        copy_width: u32,
        copy_height: u32,
        dst_buf: NmResourceToken,
        dst_offset: u64,
        dst_bytes_per_row: u32,
    },
    BlitGenerateMipmaps {
        texture: NmResourceToken,
        mip_levels: u32,
        array_layers: u32,
    },
    SignalEvent {
        event_buffer: Option<NmResourceToken>,
        event_offset: u64,
        value: u64,
    },
    WaitEvent {
        event_buffer: Option<NmResourceToken>,
        event_offset: u64,
        value: u64,
        gpu_poll: bool,
    },
    FenceSync {
        is_signal: bool,
        src_stages: u32,
        dst_stages: u32,
        res_hints: u32,
    },
    ExplicitBarrier {
        flush_cache: bool,
        invalidate_cache: bool,
        fb_fetch_only: bool,
        cs_scope_hint: u8,
        cs_tex_scope: bool,
        src_stages: u32,
        dst_stages: u32,
        res_hints: u32,
    },
    WriteTimestamp {
        dst: NmResourceToken,
        dst_offset: u64,
    },
    FenceDep(NmFenceDependency),
    PresentScanout {
        target: NmResourceToken,
    },
    PresentDrawable {
        target: NmResourceToken,
    },
    UseResource {
        token: NmResourceToken,
        access_mask: u32,
    },
    SetComputeConcurrent {
        concurrent: bool,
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
    /// `PlanArenas::pass_descs` index of the open pass's descriptor, if it has one.
    active_pass_desc: Option<u32>,
    ops: Vec<PlannedOp>,
    arenas: PlanArenas,
    explicit_leases: ResourceLeaseSet,
    /// Per-render-pass `useResource:` / `useHeap:` declarations (#250.2) for exact self-feedback,
    /// UAV-write, and resolve-WAR hazard tracking across GMEM pass fusion.
    pass_use_resources: BTreeMap<u32, Vec<(NmResourceToken, u32)>>,
    /// Pass-scoped hardware occlusion query targets (`(pass_id, buffer, result_type)`).
    /// Empty on batches without `visibilityResultBuffer` (zero overhead on the fast path).
    pass_visibility: Vec<(u32, NmResourceToken, VisibilityResultType)>,
    /// Pass-scoped separate stencil attachments (`(pass_id, attachment)`) when a render pass
    /// pairs distinct depth and stencil textures. Empty on combined/depth-only/stencil-only passes.
    pass_separate_stencil: Vec<(u32, RenderPassAttachment)>,
    /// Pass-scoped 1x MSAA stencil resolve targets (`(pass_id, resolve_token)`) when a render pass
    /// resolves MSAA stencil (combined `D32F_S8`, standalone `Stencil8`, or separate stencil).
    pass_stencil_resolve: Vec<(u32, NmResourceToken)>,
    /// Batch-scoped 32B-aligned OQ scratch buffer `(token, gpu_va, size_bytes)` for `NmPm4OqConfig`.
    oq_scratch: Option<(NmResourceToken, u64, u32)>,
    /// Commit-time patchable direct ST6_UBO entries: `(patch_id, ops_index)`.
    ubo_patch_entries: Vec<(u32, usize)>,
    /// Conservative emitter IB budget limits used to ensure planner GMEM fusion never exceeds
    /// `pm4-a740` `IbLimits` (#250.1). Defaults match `IbLimits::default()` (`16384 / 256 / 1024`).
    max_ib_dwords: u32,
    max_ib_bo_refs: u32,
    max_ib_relocs: u32,
    chip_id: u32,
    committed: bool,
}

/// Optional stage-hint bits packed into high bits of `pass_use_resources` / `UseResource` access masks.
/// Bits 0..15 hold `ACCESS_READ` / `ACCESS_WRITE`; bits 16..19 refine stage visibility:
/// - `USE_RESOURCE_STAGE_VERTEX` / `USE_RESOURCE_STAGE_FRAGMENT`: render-pass hoisted barrier stages.
/// - `USE_RESOURCE_STAGE_COMPUTE`: compute-encoder `useResource:` / `useHeap:` strictly uses `COMPUTE`
///   stage (not `ALL_COMMANDS`, avoiding false-positive full UCHE L2 wipes between SP stages).
/// - `USE_RESOURCE_LEASE_ONLY`: BO residency/lease pinning only (e.g. commit-time Tier-2 argbuf targets),
///   no synthetic tail barrier.
pub const USE_RESOURCE_STAGE_VERTEX: u32 = 1 << 16;
pub const USE_RESOURCE_STAGE_FRAGMENT: u32 = 1 << 17;
pub const USE_RESOURCE_STAGE_COMPUTE: u32 = 1 << 18;
pub const USE_RESOURCE_LEASE_ONLY: u32 = 1 << 19;

#[inline]
fn decode_use_resource_stages(uacc: u32) -> (u32, u32) {
    let acc = uacc & 0xFFFF;
    let stg_bits = uacc & (USE_RESOURCE_STAGE_VERTEX | USE_RESOURCE_STAGE_FRAGMENT);
    let stages = if stg_bits == 0 {
        stage_mask::VERTEX | stage_mask::FRAGMENT
    } else {
        (if (stg_bits & USE_RESOURCE_STAGE_VERTEX) != 0 {
            stage_mask::VERTEX
        } else {
            0
        }) | (if (stg_bits & USE_RESOURCE_STAGE_FRAGMENT) != 0 {
            stage_mask::FRAGMENT
        } else {
            0
        })
    };
    (acc, stages)
}

#[inline]
fn compute_barrier_res_hints(registry: RegistryView<'_>, tok: NmResourceToken) -> u64 {
    registry.barrier_hints(tok)
}

#[inline]
fn merge_barrier_res_hints(prev_hints: u64, new_hints: u64) -> u64 {
    let prev_pure_tex = (prev_hints & 32u64) != 0;
    let new_pure_tex = (new_hints & 32u64) != 0;
    let prev_indirect = (prev_hints & 64u64) != 0;
    let new_indirect = (new_hints & 64u64) != 0;
    let mut merged = prev_hints | new_hints;
    if (merged & 3u64) != 0 {
        merged &= !4u64;
    }
    if !(prev_pure_tex && new_pure_tex) || (merged & 128u64) != 0 {
        merged &= !32u64;
    }
    // Bit 6 (64u = INDIRECT_READ) skips CACHE_INVALIDATE7 / CCU_INVALIDATE; keep it only when
    // every merged barrier is strictly an indirect-read barrier. Bit 7 (128u = is_explicit_untracked)
    // is conservatively preserved via OR above.
    if !(prev_indirect && new_indirect) {
        merged &= !64u64;
    }
    merged
}

#[inline]
fn can_merge_barrier_stages(prev_src: u64, prev_dst: u64, new_src: u64, new_dst: u64) -> bool {
    const CCU_STAGES: u64 = (stage_mask::COLOR_OUTPUT | stage_mask::DEPTH_STENCIL) as u64;
    let prev_ccu_only = (prev_src & !CCU_STAGES) == 0 && (prev_dst & !CCU_STAGES) == 0;
    let new_ccu_only = (new_src & !CCU_STAGES) == 0 && (new_dst & !CCU_STAGES) == 0;
    if prev_ccu_only && new_ccu_only && (prev_src != new_src || prev_dst != new_dst) {
        return false;
    }
    true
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
            active_pass_desc: None,
            ops: Vec::with_capacity(256),
            arenas: PlanArenas::default(),
            explicit_leases: ResourceLeaseSet::with_capacity(64, 16),
            pass_use_resources: BTreeMap::new(),
            pass_visibility: Vec::new(),
            pass_separate_stencil: Vec::new(),
            pass_stencil_resolve: Vec::new(),
            oq_scratch: None,
            ubo_patch_entries: Vec::new(),
            max_ib_dwords: 16384,
            max_ib_bo_refs: 256,
            max_ib_relocs: 1024,
            chip_id: native_metal_schema::ADRENO740_CHIP_ID,
            committed: false,
        }
    }

    /// Zero-allocation placeholder plan installed into a committed `NmV2CommandBatch` when its
    /// populated plan is moved out for submission (avoids per-commit 256-op/64-lease `malloc`/`free`).
    pub fn empty_for_retired(
        batch_id: u64,
        backend_kind: BackendKind,
        feature_bits: u64,
        batch_flags: u32,
    ) -> Self {
        Self {
            batch_id,
            backend_kind,
            feature_bits,
            batch_flags,
            active_pass_id: 0,
            next_pass_id: 1,
            active_pass_desc: None,
            ops: Vec::new(),
            arenas: PlanArenas::default(),
            explicit_leases: ResourceLeaseSet::default(),
            pass_use_resources: BTreeMap::new(),
            pass_visibility: Vec::new(),
            pass_separate_stencil: Vec::new(),
            pass_stencil_resolve: Vec::new(),
            oq_scratch: None,
            ubo_patch_entries: Vec::new(),
            max_ib_dwords: 16384,
            max_ib_bo_refs: 256,
            max_ib_relocs: 1024,
            chip_id: native_metal_schema::ADRENO740_CHIP_ID,
            committed: false,
        }
    }

    /// Zero-allocation placeholder plan alias matching upstream `new_empty_shell`.
    #[inline]
    pub fn new_empty_shell(
        batch_id: u64,
        backend_kind: BackendKind,
        feature_bits: u64,
        batch_flags: u32,
    ) -> Self {
        Self::empty_for_retired(batch_id, backend_kind, feature_bits, batch_flags)
    }

    #[inline]
    pub fn ops_capacity(&self) -> usize {
        self.ops.capacity()
    }

    #[inline]
    pub fn active_pass_id(&self) -> u32 {
        self.active_pass_id
    }

    /// Readies a used (frozen or abandoned) plan for the next command buffer, keeping the
    /// capacity of its op list and side arenas so a pooled plan records without allocating.
    /// Chip ID and IB limits are kept; everything recorded is dropped.
    pub fn reset_for_reuse(
        &mut self,
        batch_id: u64,
        backend_kind: BackendKind,
        feature_bits: u64,
        batch_flags: u32,
    ) {
        self.batch_id = batch_id;
        self.backend_kind = backend_kind;
        self.feature_bits = feature_bits;
        self.batch_flags = batch_flags;
        self.active_pass_id = 0;
        self.next_pass_id = 1;
        self.active_pass_desc = None;
        clear_and_cap(&mut self.ops);
        self.arenas.clear();
        self.explicit_leases.clear();
        self.pass_use_resources.clear();
        self.pass_visibility.clear();
        self.pass_separate_stencil.clear();
        self.pass_stencil_resolve.clear();
        self.oq_scratch = None;
        self.ubo_patch_entries.clear();
        self.committed = false;
    }

    #[inline]
    pub fn has_large_render_pass(&self) -> bool {
        self.arenas
            .pass_descs
            .iter()
            .any(|rp| u64::from(rp.render_width).saturating_mul(u64::from(rp.render_height)) >= 1_000_000)
    }

    /// Configure target GPU chip ID (e.g. `ADRENO750_CHIP_ID = 0x43051401`) so GMEM tile
    /// budgeting matches hardware VPC attr-buf + CCU carveouts.
    pub fn set_chip_id(&mut self, chip_id: u32) {
        if chip_id != 0 {
            self.chip_id = chip_id;
        }
    }

    /// Update only `batch_id` on a freshly reset pooled plan (avoids resetting twice).
    #[inline]
    pub fn set_batch_id_only(&mut self, batch_id: u64) {
        self.batch_id = batch_id;
    }

    #[inline]
    pub fn explicit_lease_count(&self) -> usize {
        self.explicit_leases.len()
    }

    #[inline]
    pub fn explicit_leases(&self) -> &ResourceLeaseSet {
        &self.explicit_leases
    }

    #[inline]
    pub fn pass_count(&self) -> usize {
        self.next_pass_id.saturating_sub(1) as usize
    }

    #[inline]
    pub fn has_depth_pass(&self) -> bool {
        self.arenas
            .pass_descs
            .iter()
            .any(|d| d.depth_stencil_attachment.is_some())
    }

    /// Collect unique `SetGraphicsBindless` descriptor-pool BO tokens referenced by this plan
    /// that are present in `self.explicit_leases` (typically 1..4 arena BOs).
    pub fn collect_pinned_bindless_tokens(&self, out: &mut Vec<NmResourceToken>) {
        out.clear();
        let mut last: Option<(u64, u32)> = None;
        for op in &self.ops {
            let PlannedOp::SetGraphicsBindless { pool, .. } = *op else {
                continue;
            };
            let key = (pool.id, pool.generation);
            if last == Some(key) {
                continue;
            }
            last = Some(key);
            if !out.iter().any(|t| t.id == pool.id && t.generation == pool.generation)
                && self.explicit_leases.contains_token(pool.id, pool.generation)
            {
                out.push(pool);
            }
        }
    }

    #[inline]
    pub fn reserve_explicit_leases(&mut self, lease_cap: usize, undo_cap: usize) {
        self.explicit_leases.reserve(lease_cap, undo_cap);
    }

    #[inline]
    pub fn set_explicit_leases(&mut self, mut leases: ResourceLeaseSet) {
        leases.clear();
        let gf = self.explicit_leases.take_global_write_filter();
        if gf.is_some() {
            leases.set_global_write_filter(gf);
        }
        let gif = self.explicit_leases.take_global_import_filter();
        if gif.is_some() {
            leases.set_global_import_filter(gif);
        }
        self.explicit_leases = leases;
    }

    #[inline]
    pub fn set_global_write_filter(&mut self, filter: Option<std::sync::Arc<crate::AtomicBloom128K>>) {
        self.explicit_leases.set_global_write_filter(filter);
    }

    #[inline]
    pub fn set_global_import_filter(&mut self, filter: Option<std::sync::Arc<crate::AtomicBloom128K>>) {
        self.explicit_leases.set_global_import_filter(filter);
    }

    #[inline(always)]
    pub fn may_have_imported(&self) -> bool {
        self.explicit_leases.may_have_imported()
    }

    /// Configure target emitter IB budget limits so planner-level GMEM pass fusion matches
    /// the exact downstream `NmPm4EmitConfig` (`#250.1`).
    pub fn set_ib_limits(&mut self, max_dwords: u32, max_bo_refs: u32, max_relocs: u32) {
        self.max_ib_dwords = max_dwords;
        self.max_ib_bo_refs = max_bo_refs;
        self.max_ib_relocs = max_relocs;
    }

    /// Number of planned ops currently recorded in this batch (used for CB coalescing budgets).
    #[inline]
    pub fn op_count(&self) -> usize {
        self.ops.len()
    }

    /// Coalesce all recorded commands, arenas, leases, and pass metadata from `other` onto the
    /// end of `self` in strict program order, inserting one cross-CB memory visibility barrier
    /// whenever both plans contain ops so untracked bindless/device-pointer writes remain strictly
    /// ordered across original command buffer boundaries.
    pub fn append_from(&mut self, other: &mut Self) -> Result<(), PlanError> {
        if self.committed || other.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        if other.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(other.active_pass_id));
        }
        if self.backend_kind != other.backend_kind
            || self.chip_id != other.chip_id
            || self.oq_scratch.is_some()
            || other.oq_scratch.is_some()
        {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if other.ops.is_empty() && other.explicit_leases.is_empty() {
            return Ok(());
        }
        if self.ops.is_empty()
            && self.explicit_leases.is_empty()
            && self.next_pass_id == 1
            && self.pass_use_resources.is_empty()
            && self.pass_visibility.is_empty()
            && self.pass_separate_stencil.is_empty()
            && self.pass_stencil_resolve.is_empty()
            && self.ubo_patch_entries.is_empty()
            && self.arenas.pass_descs.is_empty()
        {
            let keep_id = self.batch_id;
            let keep_flags = self.batch_flags | other.batch_flags;
            let keep_feat = self.feature_bits | other.feature_bits;
            core::mem::swap(self, other);
            self.batch_id = keep_id;
            self.batch_flags = keep_flags;
            self.feature_bits = keep_feat;
            other.active_pass_id = 0;
            other.next_pass_id = 1;
            other.active_pass_desc = None;
            other.explicit_leases.clear();
            other.arenas.clear();
            return Ok(());
        }

        let mark = self.arenas.mark();
        let pass_bias = self.next_pass_id.saturating_sub(1);
        let added_passes = other.next_pass_id.saturating_sub(1);
        let new_next_pass = self
            .next_pass_id
            .checked_add(added_passes)
            .ok_or(EmitStatus::InvalidArgument)?;

        // Check arena u32 bounds up front before mutating `self`.
        let check_u32 = |a: usize, b: usize| -> Result<(), PlanError> {
            let sum = a.checked_add(b).ok_or(EmitStatus::InvalidArgument)?;
            if sum > u32::MAX as usize {
                return Err(EmitStatus::InvalidArgument.into());
            }
            Ok(())
        };
        check_u32(mark.pass_descs, other.arenas.pass_descs.len())?;
        check_u32(mark.render_pipelines, other.arenas.render_pipelines.len())?;
        check_u32(mark.inline_render_pipelines, other.arenas.inline_render_pipelines.len())?;
        check_u32(mark.compute_pipelines, other.arenas.compute_pipelines.len())?;
        check_u32(mark.viewports, other.arenas.viewports.len())?;
        check_u32(mark.vb_bindings, other.arenas.vb_bindings.len())?;
        check_u32(mark.vb_sizes, other.arenas.vb_sizes.len())?;
        check_u32(mark.vb_attrs, other.arenas.vb_attrs.len())?;
        check_u32(mark.bytes, other.arenas.bytes.len())?;
        check_u32(mark.resource_refs, other.arenas.resource_refs.len())?;
        check_u32(mark.tokens, other.arenas.tokens.len())?;

        #[inline]
        fn shift_range(r: ArenaRange, base: usize) -> ArenaRange {
            if r.len == 0 {
                ArenaRange { start: 0, len: 0 }
            } else {
                ArenaRange {
                    start: r.start + base as u32,
                    len: r.len,
                }
            }
        }

        // Preserve exact cross-CB memory visibility semantics when both plans contain GPU work.
        if !self.ops.is_empty() && !other.ops.is_empty() {
            self.set_compute_concurrent(false);
            self.ops.push(PlannedOp::ExplicitBarrier {
                flush_cache: true,
                invalidate_cache: true,
                fb_fetch_only: false,
                cs_scope_hint: 0,
                cs_tex_scope: false,
                src_stages: 0,
                dst_stages: 0,
                res_hints: 0,
            });
        }

        // Merge side arenas using bulk slice copies (`memcpy`) for all `Copy` arenas.
        self.arenas.pass_descs.extend(other.arenas.pass_descs.drain(..));
        self.arenas.inline_render_pipelines.reserve(other.arenas.inline_render_pipelines.len());
        for mut inner in other.arenas.inline_render_pipelines.drain(..) {
            inner.ext2_bos = shift_range(inner.ext2_bos, mark.tokens);
            self.arenas.inline_render_pipelines.push(inner);
        }
        self.arenas.render_pipelines.reserve(other.arenas.render_pipelines.len());
        for mut rp in other.arenas.render_pipelines.drain(..) {
            if let PlannedRenderPipelineEntry::Inline(ref mut idx) = rp {
                *idx += mark.inline_render_pipelines as u32;
            }
            self.arenas.render_pipelines.push(rp);
        }
        self.arenas
            .compute_pipelines
            .extend_from_slice(&other.arenas.compute_pipelines);
        self.arenas.viewports.extend_from_slice(&other.arenas.viewports);
        self.arenas
            .vb_bindings
            .extend_from_slice(&other.arenas.vb_bindings);
        self.arenas.vb_sizes.extend_from_slice(&other.arenas.vb_sizes);
        self.arenas.vb_attrs.extend_from_slice(&other.arenas.vb_attrs);
        self.arenas.bytes.extend_from_slice(&other.arenas.bytes);
        self.arenas
            .resource_refs
            .extend_from_slice(&other.arenas.resource_refs);
        self.arenas.tokens.extend_from_slice(&other.arenas.tokens);

        // Merge ops with exhaustive arena/pass_id relocation.
        let ops_bias = self.ops.len();
        self.ops.reserve(other.ops.len());
        for op in other.ops.drain(..) {
            let shifted = match op {
                PlannedOp::BeginPass {
                    pass_id,
                    unsplittable,
                    desc,
                    array_len,
                } => PlannedOp::BeginPass {
                    pass_id: pass_id + pass_bias,
                    unsplittable,
                    desc: desc.map(|idx| idx + mark.pass_descs as u32),
                    array_len,
                },
                PlannedOp::EndPass { pass_id } => PlannedOp::EndPass {
                    pass_id: pass_id + pass_bias,
                },
                PlannedOp::BindRenderPipeline { pipeline } => PlannedOp::BindRenderPipeline {
                    pipeline: pipeline + mark.render_pipelines as u32,
                },
                PlannedOp::SetViewportsScissors { entries } => PlannedOp::SetViewportsScissors {
                    entries: shift_range(entries, mark.viewports),
                },
                PlannedOp::SetVertexBuffers {
                    bindings,
                    binding_sizes,
                    attrs,
                } => PlannedOp::SetVertexBuffers {
                    bindings: shift_range(bindings, mark.vb_bindings),
                    binding_sizes: shift_range(binding_sizes, mark.vb_sizes),
                    attrs: shift_range(attrs, mark.vb_attrs),
                },
                PlannedOp::SetGraphicsConstants {
                    stage,
                    dst_off_vec4s,
                    bytes,
                } => PlannedOp::SetGraphicsConstants {
                    stage,
                    dst_off_vec4s,
                    bytes: shift_range(bytes, mark.bytes),
                },
                PlannedOp::SetGraphicsBindless {
                    slot,
                    pool,
                    offset,
                    slice_bytes,
                    referenced_resources,
                } => PlannedOp::SetGraphicsBindless {
                    slot,
                    pool,
                    offset,
                    slice_bytes,
                    referenced_resources: shift_range(referenced_resources, mark.resource_refs),
                },
                PlannedOp::SetComputeBindless {
                    slot,
                    pool,
                    offset,
                    slice_bytes,
                    referenced_resources,
                } => PlannedOp::SetComputeBindless {
                    slot,
                    pool,
                    offset,
                    slice_bytes,
                    referenced_resources: shift_range(referenced_resources, mark.resource_refs),
                },
                PlannedOp::BindComputePipeline { pipeline } => PlannedOp::BindComputePipeline {
                    pipeline: pipeline + mark.compute_pipelines as u32,
                },
                PlannedOp::DispatchCompute {
                    groups,
                    local_size,
                    last_local_size,
                    bindless_pool,
                    bound_resources,
                    push_constants,
                } => PlannedOp::DispatchCompute {
                    groups,
                    local_size,
                    last_local_size,
                    bindless_pool,
                    bound_resources: shift_range(bound_resources, mark.resource_refs),
                    push_constants: shift_range(push_constants, mark.bytes),
                },
                PlannedOp::DispatchComputeIndirect {
                    indirect_buffer,
                    indirect_offset,
                    local_size,
                    num_workgroups_constid,
                    bindless_pool,
                    bound_resources,
                    push_constants,
                    scratch_buffer,
                } => PlannedOp::DispatchComputeIndirect {
                    indirect_buffer,
                    indirect_offset,
                    local_size,
                    num_workgroups_constid,
                    bindless_pool,
                    bound_resources: shift_range(bound_resources, mark.resource_refs),
                    push_constants: shift_range(push_constants, mark.bytes),
                    scratch_buffer,
                },
                // Ops with no arena references and no pass_id:
                op @ (PlannedOp::SetViewportScissor { .. }
                | PlannedOp::SetDepthStencilState { .. }
                | PlannedOp::SetDepthBias { .. }
                | PlannedOp::SetVisibilityResult { .. }
                | PlannedOp::SetBlendColor { .. }
                | PlannedOp::SetGraphicsConstantsIndirect { .. }
                | PlannedOp::SetShaderUbo { .. }
                | PlannedOp::SetFsPrefetch { .. }
                | PlannedOp::DrawPrimitives { .. }
                | PlannedOp::DrawIndexedPrimitives { .. }
                | PlannedOp::DrawPrimitivesIndirect { .. }
                | PlannedOp::DrawIndexedPrimitivesIndirect { .. }
                | PlannedOp::BlitFillBuffer { .. }
                | PlannedOp::BlitCopyBuffer { .. }
                | PlannedOp::BlitClearTexture { .. }
                | PlannedOp::BlitCopyTexture { .. }
                | PlannedOp::BlitCopyTextureRect { .. }
                | PlannedOp::BlitCopyBufferToTexture { .. }
                | PlannedOp::BlitCopyTextureToBuffer { .. }
                | PlannedOp::BlitGenerateMipmaps { .. }
                | PlannedOp::SignalEvent { .. }
                | PlannedOp::WaitEvent { .. }
                | PlannedOp::FenceSync { .. }
                | PlannedOp::ExplicitBarrier { .. }
                | PlannedOp::WriteTimestamp { .. }
                | PlannedOp::FenceDep(_)
                | PlannedOp::PresentScanout { .. }
                | PlannedOp::PresentDrawable { .. }
                | PlannedOp::UseResource { .. }
                | PlannedOp::SetComputeConcurrent { .. }) => op,
            };
            self.ops.push(shifted);
        }

        // Merge leases and pass-scoped metadata.
        self.explicit_leases.merge_from(&mut other.explicit_leases);
        for (pid, vec) in core::mem::take(&mut other.pass_use_resources) {
            // `pid >= 1` and `pass_bias = self.next_pass_id - 1`, so keys are strictly disjoint.
            let target_pid = pid + pass_bias;
            match self.pass_use_resources.entry(target_pid) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(vec);
                }
                std::collections::btree_map::Entry::Occupied(mut o) => {
                    o.get_mut().extend(vec);
                }
            }
        }
        if !other.pass_visibility.is_empty() {
            self.pass_visibility.reserve(other.pass_visibility.len());
            for (pid, tok, ty) in other.pass_visibility.drain(..) {
                self.pass_visibility.push((pid + pass_bias, tok, ty));
            }
        }
        if !other.pass_separate_stencil.is_empty() {
            self.pass_separate_stencil.reserve(other.pass_separate_stencil.len());
            for (pid, att) in other.pass_separate_stencil.drain(..) {
                self.pass_separate_stencil.push((pid + pass_bias, att));
            }
        }
        if !other.pass_stencil_resolve.is_empty() {
            self.pass_stencil_resolve.reserve(other.pass_stencil_resolve.len());
            for (pid, tok) in other.pass_stencil_resolve.drain(..) {
                self.pass_stencil_resolve.push((pid + pass_bias, tok));
            }
        }
        if !other.ubo_patch_entries.is_empty() {
            self.ubo_patch_entries.reserve(other.ubo_patch_entries.len());
            for (patch_id, op_idx) in other.ubo_patch_entries.drain(..) {
                self.ubo_patch_entries.push((patch_id, op_idx + ops_bias));
            }
        }

        self.next_pass_id = new_next_pass;
        self.batch_flags |= other.batch_flags;
        self.feature_bits |= other.feature_bits;

        other.active_pass_id = 0;
        other.next_pass_id = 1;
        other.active_pass_desc = None;
        other.explicit_leases.clear();
        other.arenas.clear();
        Ok(())
    }

    /// Execute a multi-op draw-bundle update atomically (`#912` P1-5): if any sub-op returns
    /// `Err`, both `ops` and `explicit_leases` roll back completely with zero hot-path allocations.
    pub fn run_transactional<R, E, F>(&mut self, f: F) -> Result<R, E>
    where
        F: FnOnce(&mut Self) -> Result<R, E>,
    {
        let ops_len = self.ops.len();
        let patch_len = self.ubo_patch_entries.len();
        let arena_mark = self.arenas.mark();
        self.explicit_leases.begin_tx();
        match f(self) {
            Ok(v) => {
                self.explicit_leases.commit_tx();
                Ok(v)
            }
            Err(e) => {
                self.ops.truncate(ops_len);
                self.ubo_patch_entries.truncate(patch_len);
                self.arenas.truncate_to(arena_mark);
                self.explicit_leases.rollback_tx();
                Err(e)
            }
        }
    }

    /// Returns true when the plan carries no recorded ops, explicit leases, pending UBO patches,
    /// or open render pass.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
            && self.explicit_leases.is_empty()
            && self.ubo_patch_entries.is_empty()
            && self.active_pass_id == 0
            && self.active_pass_desc.is_none()
    }

    /// Rule 3: Explicit `useResource` / `useHeap` residency declaration.
    pub fn use_resource(&mut self, token: NmResourceToken, access_mask: u32) {
        self.explicit_leases.add(token, access_mask & 0xFFFF);
        if (access_mask & USE_RESOURCE_LEASE_ONLY) != 0 {
            return;
        }
        if self.active_pass_id != 0 {
            self.pass_use_resources
                .entry(self.active_pass_id)
                .or_default()
                .push((token, access_mask));
        } else {
            self.ops.push(PlannedOp::UseResource {
                token,
                access_mask: access_mask & (0xFFFF | USE_RESOURCE_STAGE_COMPUTE),
            });
        }
    }

    /// Enter a concurrent compute encoder or end a compute encoder of either type.
    /// Inside a concurrent scope, dispatches still synchronize against accesses from *prior*
    /// encoders/passes, while intra-encoder dependencies rely on explicit Metal barriers
    /// (`memoryBarrierWithScope:` / `memoryBarrierWithResources:`).
    pub fn set_compute_concurrent(&mut self, concurrent: bool) {
        self.ops.push(PlannedOp::SetComputeConcurrent { concurrent });
    }

    pub fn begin_render_pass(&mut self, unsplittable: bool) -> Result<u32, PlanError> {
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        let pid = self.next_pass_id;
        self.next_pass_id += 1;
        self.active_pass_id = pid;
        self.active_pass_desc = None;
        self.ops.push(PlannedOp::BeginPass {
            pass_id: pid,
            unsplittable,
            desc: None,
            array_len: 0,
        });
        Ok(pid)
    }

    pub fn begin_render_pass_with_desc(
        &mut self,
        desc: RenderPassDescriptor,
        unsplittable: bool,
    ) -> Result<u32, PlanError> {
        self.begin_render_pass_with_desc_array_len(desc, unsplittable, 0)
    }

    pub fn begin_render_pass_with_desc_array_len(
        &mut self,
        desc: RenderPassDescriptor,
        unsplittable: bool,
        array_len: u32,
    ) -> Result<u32, PlanError> {
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        if desc.color_attachments.len() > 8 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        for att in &desc.color_attachments {
            if att.texture.id == 0 {
                continue;
            }
            self.explicit_leases.add(att.texture, ACCESS_READ | ACCESS_WRITE);
            if let Some(res_tex) = att.resolve_texture {
                self.explicit_leases.add(res_tex, ACCESS_WRITE);
            }
        }
        if let Some(ds) = desc.depth_stencil_attachment {
            self.explicit_leases.add(ds.texture, ACCESS_READ | ACCESS_WRITE);
            if let Some(res_tex) = ds.resolve_texture {
                if res_tex.id != 0 {
                    self.explicit_leases.add(res_tex, ACCESS_WRITE);
                }
            }
        }
        let pid = self.next_pass_id;
        self.next_pass_id += 1;
        self.active_pass_id = pid;
        let desc_idx = self.arenas.pass_descs.len() as u32;
        self.arenas.pass_descs.push(desc);
        self.active_pass_desc = Some(desc_idx);
        self.ops.push(PlannedOp::BeginPass {
            pass_id: pid,
            unsplittable,
            desc: Some(desc_idx),
            array_len,
        });
        Ok(pid)
    }

    /// `begin_render_pass_with_desc_array_len` from attachment parts: the descriptor's color
    /// list reuses a vector kept by `reset_for_reuse`, so a pooled plan opens a pass without
    /// allocating.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_render_pass_from_parts(
        &mut self,
        colors: &[RenderPassAttachment],
        depth_stencil_attachment: Option<RenderPassAttachment>,
        render_width: u32,
        render_height: u32,
        sample_count: u32,
        render_mode: RenderMode,
        stencil_clear_value: u32,
        stencil_flags: u32,
        unsplittable: bool,
        array_len: u32,
    ) -> Result<u32, PlanError> {
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        if colors.len() > 8 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        let mut color_attachments = self.arenas.spare_color_vecs.pop().unwrap_or_default();
        color_attachments.clear();
        color_attachments.extend_from_slice(colors);
        let desc = RenderPassDescriptor {
            color_attachments,
            depth_stencil_attachment,
            render_width,
            render_height,
            sample_count,
            render_mode,
            stencil_clear_value,
            stencil_flags,
        };
        self.begin_render_pass_with_desc_array_len(desc, unsplittable, array_len)
    }

    /// Open a render pass from borrowed attachment parts with an optional hardware occlusion query
    /// `visibilityResultBuffer` and `Reset`/`Accumulate` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_render_pass_from_parts_with_visibility(
        &mut self,
        colors: &[RenderPassAttachment],
        depth_stencil_attachment: Option<RenderPassAttachment>,
        render_width: u32,
        render_height: u32,
        sample_count: u32,
        render_mode: RenderMode,
        stencil_clear_value: u32,
        stencil_flags: u32,
        unsplittable: bool,
        array_len: u32,
        visibility: Option<(NmResourceToken, VisibilityResultType)>,
    ) -> Result<u32, PlanError> {
        if let Some((vis_tok, _)) = visibility {
            if vis_tok.id == 0 {
                return Err(EmitStatus::InvalidArgument.into());
            }
        }
        let pid = self.begin_render_pass_from_parts(
            colors,
            depth_stencil_attachment,
            render_width,
            render_height,
            sample_count,
            render_mode,
            stencil_clear_value,
            stencil_flags,
            unsplittable,
            array_len,
        )?;
        if let Some((vis_tok, vis_type)) = visibility {
            let vis_acc = match vis_type {
                VisibilityResultType::Reset => ACCESS_WRITE,
                VisibilityResultType::Accumulate => ACCESS_READ | ACCESS_WRITE,
            };
            self.explicit_leases.add(vis_tok, vis_acc);
            self.pass_visibility.push((pid, vis_tok, vis_type));
        }
        Ok(pid)
    }

    /// Open a render pass from borrowed attachment parts with optional separate stencil
    /// attachment and optional hardware occlusion query `visibilityResultBuffer`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_render_pass_from_parts_full(
        &mut self,
        colors: &[RenderPassAttachment],
        depth_stencil_attachment: Option<RenderPassAttachment>,
        separate_stencil_attachment: Option<RenderPassAttachment>,
        render_width: u32,
        render_height: u32,
        sample_count: u32,
        render_mode: RenderMode,
        stencil_clear_value: u32,
        stencil_flags: u32,
        unsplittable: bool,
        array_len: u32,
        visibility: Option<(NmResourceToken, VisibilityResultType)>,
    ) -> Result<u32, PlanError> {
        self.begin_render_pass_from_parts_full_v2(
            colors,
            depth_stencil_attachment,
            separate_stencil_attachment,
            None,
            render_width,
            render_height,
            sample_count,
            render_mode,
            stencil_clear_value,
            stencil_flags,
            unsplittable,
            array_len,
            visibility,
        )
    }

    /// Extended render pass open supporting optional 1x MSAA stencil resolve target (depth resolve
    /// target is carried in `depth_stencil_attachment.resolve_texture`).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_render_pass_from_parts_full_v2(
        &mut self,
        colors: &[RenderPassAttachment],
        depth_stencil_attachment: Option<RenderPassAttachment>,
        separate_stencil_attachment: Option<RenderPassAttachment>,
        stencil_resolve_texture: Option<NmResourceToken>,
        render_width: u32,
        render_height: u32,
        sample_count: u32,
        render_mode: RenderMode,
        stencil_clear_value: u32,
        stencil_flags: u32,
        unsplittable: bool,
        array_len: u32,
        visibility: Option<(NmResourceToken, VisibilityResultType)>,
    ) -> Result<u32, PlanError> {
        let eff_samples = sample_count.max(1);
        let eff_stencil_resolve = stencil_resolve_texture.filter(|t| t.id != 0);
        if let Some(st) = separate_stencil_attachment {
            let st_wants_resolve = matches!(
                st.store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            );
            if depth_stencil_attachment.is_none()
                || st.texture.id == 0
                || st.resolve_texture.is_some()
                || (st_wants_resolve && (eff_samples <= 1 || eff_stencil_resolve.is_none()))
            {
                return Err(EmitStatus::UnsupportedFeature.into());
            }
        }
        if eff_stencil_resolve.is_some() && (depth_stencil_attachment.is_none() || eff_samples <= 1) {
            return Err(EmitStatus::UnsupportedFeature.into());
        }
        let pid = self.begin_render_pass_from_parts_with_visibility(
            colors,
            depth_stencil_attachment,
            render_width,
            render_height,
            sample_count,
            render_mode,
            stencil_clear_value & native_metal_schema::rp_stencil_flags::STENCIL_CLEAR_VALUE_MASK,
            if separate_stencil_attachment.is_some() {
                stencil_flags | native_metal_schema::attachment_flags::HAS_SEPARATE_STENCIL
            } else {
                stencil_flags
            },
            unsplittable,
            array_len,
            visibility,
        )?;
        if let Some(st) = separate_stencil_attachment {
            self.explicit_leases.add(st.texture, ACCESS_READ | ACCESS_WRITE);
            self.pass_separate_stencil.push((pid, st));
        }
        if let Some(sr) = eff_stencil_resolve {
            self.explicit_leases.add(sr, ACCESS_WRITE);
            self.pass_stencil_resolve.push((pid, sr));
        }
        Ok(pid)
    }

    /// Attach a `visibilityResultBuffer` to the currently open render pass (only before draws).
    pub fn set_active_pass_visibility_result(
        &mut self,
        buffer: NmResourceToken,
        result_type: VisibilityResultType,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if buffer.id == 0 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        let pid = self.active_pass_id;
        if self.pass_visibility.iter().any(|&(p, _, _)| p == pid) {
            return Err(EmitStatus::InvalidArgument.into());
        }
        let vis_acc = match result_type {
            VisibilityResultType::Reset => ACCESS_WRITE,
            VisibilityResultType::Accumulate => ACCESS_READ | ACCESS_WRITE,
        };
        self.explicit_leases.add(buffer, vis_acc);
        self.pass_visibility.push((pid, buffer, result_type));
        Ok(())
    }

    /// Configure the batch-wide 32B-aligned hardware occlusion query scratch BO/VA.
    pub fn set_oq_scratch(
        &mut self,
        scratch_token: NmResourceToken,
        scratch_va: u64,
        scratch_bytes: u32,
    ) -> Result<(), PlanError> {
        if scratch_va == 0
            || (scratch_va & 31) != 0
            || scratch_bytes < 32
            || (scratch_bytes & 31) != 0
        {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if let Some((prev_tok, prev_va, prev_bytes)) = self.oq_scratch {
            if prev_va != scratch_va || prev_bytes != scratch_bytes {
                return Err(EmitStatus::InvalidArgument.into());
            }
            if prev_tok.id == 0 && scratch_token.id != 0 {
                self.explicit_leases
                    .add(scratch_token, ACCESS_READ | ACCESS_WRITE);
                self.oq_scratch = Some((scratch_token, scratch_va, scratch_bytes));
            }
            return Ok(());
        }
        if scratch_token.id != 0 {
            self.explicit_leases
                .add(scratch_token, ACCESS_READ | ACCESS_WRITE);
        }
        self.oq_scratch = Some((scratch_token, scratch_va, scratch_bytes));
        Ok(())
    }

    /// Returns the batch-wide OQ scratch tuple if any OQ pass registered one.
    #[inline]
    pub fn oq_scratch(&self) -> Option<(NmResourceToken, u64, u32)> {
        self.oq_scratch
    }

    fn active_pass_desc_mut(&mut self) -> Result<&mut RenderPassDescriptor, PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        let idx = self
            .active_pass_desc
            .ok_or(PlanError::Emit(EmitStatus::InvalidArgument))?;
        self.arenas
            .pass_descs
            .get_mut(idx as usize)
            .ok_or(PlanError::PassNotOpen)
    }

    /// Deferred `MTLRenderCommandEncoder::setColorStoreAction:atIndex:` before `endEncoding`.
    /// Updates the open pass's color attachment store action and optional MSAA resolve target.
    pub fn set_color_store_action(
        &mut self,
        index: usize,
        store_action: StoreAction,
        resolve_texture: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        let mut lease_resolve: Option<NmResourceToken> = None;
        {
            let rp = self.active_pass_desc_mut()?;
            if index >= rp.color_attachments.len() {
                return Err(EmitStatus::InvalidArgument.into());
            }
            let samples = rp.sample_count.max(1);
            let att = &mut rp.color_attachments[index];
            if att.texture.id == 0 {
                return Err(EmitStatus::InvalidArgument.into());
            }
            let wants_resolve = matches!(
                store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            );
            if wants_resolve {
                if samples <= 1 {
                    return Err(EmitStatus::UnsupportedFeature.into());
                }
                let eff_resolve = resolve_texture
                    .filter(|t| t.id != 0)
                    .or_else(|| att.resolve_texture.filter(|t| t.id != 0));
                let Some(rtok) = eff_resolve else {
                    return Err(EmitStatus::UnsupportedFeature.into());
                };
                if rtok == att.texture {
                    return Err(EmitStatus::InvalidArgument.into());
                }
                att.store_action = store_action;
                att.resolve_texture = Some(rtok);
                lease_resolve = Some(rtok);
            } else {
                att.store_action = store_action;
                att.resolve_texture = None;
            }
        }
        if let Some(rtok) = lease_resolve {
            self.explicit_leases.add(rtok, ACCESS_WRITE);
        }
        Ok(())
    }

    /// Deferred `MTLRenderCommandEncoder::setDepthStoreAction:` before `endEncoding`.
    pub fn set_depth_store_action(&mut self, store_action: StoreAction) -> Result<(), PlanError> {
        self.set_depth_store_action_with_resolve(store_action, None)
    }

    /// Deferred `MTLRenderCommandEncoder::setDepthStoreAction:` with optional MSAA depth resolve target.
    pub fn set_depth_store_action_with_resolve(
        &mut self,
        store_action: StoreAction,
        resolve_texture: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        let mut lease_resolve: Option<NmResourceToken> = None;
        {
            let rp = self.active_pass_desc_mut()?;
            let samples = rp.sample_count.max(1);
            let wants_resolve = matches!(
                store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            );
            if let Some(ref mut ds) = rp.depth_stencil_attachment {
                if wants_resolve {
                    if samples <= 1 {
                        return Err(EmitStatus::UnsupportedFeature.into());
                    }
                    let eff_resolve = resolve_texture
                        .filter(|t| t.id != 0)
                        .or_else(|| ds.resolve_texture.filter(|t| t.id != 0));
                    let Some(rtok) = eff_resolve else {
                        return Err(EmitStatus::UnsupportedFeature.into());
                    };
                    if rtok == ds.texture {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    ds.store_action = store_action;
                    ds.resolve_texture = Some(rtok);
                    lease_resolve = Some(rtok);
                } else {
                    ds.store_action = store_action;
                    ds.resolve_texture = None;
                }
            } else if wants_resolve {
                return Err(EmitStatus::UnsupportedFeature.into());
            }
        }
        if let Some(rtok) = lease_resolve {
            self.explicit_leases.add(rtok, ACCESS_WRITE);
        }
        Ok(())
    }

    /// Deferred `MTLRenderCommandEncoder::setStencilStoreAction:` before `endEncoding`.
    pub fn set_stencil_store_action(&mut self, store_action: StoreAction) -> Result<(), PlanError> {
        self.set_stencil_store_action_with_resolve(store_action, None)
    }

    /// Deferred `MTLRenderCommandEncoder::setStencilStoreAction:` with optional MSAA stencil resolve target.
    pub fn set_stencil_store_action_with_resolve(
        &mut self,
        store_action: StoreAction,
        resolve_texture: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        use native_metal_schema::attachment_flags;
        let wants_resolve = matches!(
            store_action,
            StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
        );
        let active_pid = self.active_pass_id;
        let sep_st_opt = pass_separate_stencil_for(&self.pass_separate_stencil, active_pid);
        let has_sep_stencil = sep_st_opt.is_some();
        let existing_sr = pass_stencil_resolve_for(&self.pass_stencil_resolve, active_pid);
        let mut lease_resolve: Option<NmResourceToken> = None;
        {
            let rp = self.active_pass_desc_mut()?;
            let samples = rp.sample_count.max(1);
            if wants_resolve {
                if samples <= 1 || rp.depth_stencil_attachment.is_none() {
                    return Err(EmitStatus::UnsupportedFeature.into());
                }
                let eff_resolve = resolve_texture
                    .filter(|t| t.id != 0)
                    .or_else(|| existing_sr.filter(|t| t.id != 0));
                let Some(rtok) = eff_resolve else {
                    return Err(EmitStatus::UnsupportedFeature.into());
                };
                let src_tex = sep_st_opt
                    .map(|s| s.texture)
                    .unwrap_or_else(|| rp.depth_stencil_attachment.unwrap().texture);
                if rtok == src_tex {
                    return Err(EmitStatus::InvalidArgument.into());
                }
                lease_resolve = Some(rtok);
            }
            if let Some(ds) = rp.depth_stencil_attachment {
                let s_load = if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                    (rp.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                        & attachment_flags::STENCIL_LOAD_MASK
                } else {
                    (ds.load_action as u32) & attachment_flags::STENCIL_LOAD_MASK
                };
                let preserved_hi = rp.stencil_flags & !0x7Fu32;
                rp.stencil_flags = preserved_hi
                    | attachment_flags::HAS_STENCIL_ACTIONS
                    | ((s_load & attachment_flags::STENCIL_LOAD_MASK)
                        << attachment_flags::STENCIL_LOAD_SHIFT)
                    | (((store_action as u32) & attachment_flags::STENCIL_STORE_MASK)
                        << attachment_flags::STENCIL_STORE_SHIFT)
                    | if has_sep_stencil {
                        attachment_flags::HAS_SEPARATE_STENCIL
                    } else {
                        0
                    };
            }
        }
        if has_sep_stencil {
            for &mut (pid, ref mut st) in &mut self.pass_separate_stencil {
                if pid == active_pid {
                    st.store_action = store_action;
                    break;
                }
            }
        }
        if let Some(rtok) = lease_resolve {
            if let Some(slot) = self.pass_stencil_resolve.iter_mut().find(|(pid, _)| *pid == active_pid) {
                slot.1 = rtok;
            } else {
                self.pass_stencil_resolve.push((active_pid, rtok));
            }
            self.explicit_leases.add(rtok, ACCESS_WRITE);
        } else if !wants_resolve {
            self.pass_stencil_resolve.retain(|&(pid, _)| pid != active_pid);
        }
        Ok(())
    }

    pub fn bind_render_pipeline(&mut self, pso: RenderPipelineState) -> Result<(), PlanError> {
        self.bind_render_pipeline_full(pso, None, None)
    }

    /// Phase 3 Layer 7: Bind render pipeline with optional Multi-MRT (`1..8`) attachment/blend state.
    pub fn bind_render_pipeline_mrt(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_full(pso, mrt_ext, None)
    }

    /// P0-1 Full 3D Linkage & FS Sysvals: Bind render pipeline with optional Multi-MRT (`1..8`)
    /// and full 32-output VS->VPC->FS linkage + A740 FS sysval register state.
    pub fn bind_render_pipeline_full(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_sds_slice(pso, mrt_ext, linkage_ext, None, &[], 0, 0, 0, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_render_pipeline_full_ext2(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
        ext2: Option<NmRenderPipelineExt2Payload>,
        ext2_bos: Vec<NmResourceToken>,
        fill_mode: u32,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_sds_slice(
            pso, mrt_ext, linkage_ext, ext2, &ext2_bos, fill_mode, 0, 0, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_render_pipeline_full_ext2_sds(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
        ext2: Option<NmRenderPipelineExt2Payload>,
        ext2_bos: Vec<NmResourceToken>,
        fill_mode: u32,
        sds_va: u64,
        sds_dwords: u32,
        sds_bo: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_sds_slice(
            pso, mrt_ext, linkage_ext, ext2, &ext2_bos, fill_mode, sds_va, sds_dwords, sds_bo,
        )
    }

    /// `bind_render_pipeline_full_ext2_sds` taking the private-memory BOs as a slice (no
    /// allocation on a warm plan).
    #[allow(clippy::too_many_arguments)]
    pub fn bind_render_pipeline_sds_slice(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
        ext2: Option<NmRenderPipelineExt2Payload>,
        ext2_bos: &[NmResourceToken],
        fill_mode: u32,
        sds_va: u64,
        sds_dwords: u32,
        sds_bo: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_sds_binning_slice(
            pso, mrt_ext, linkage_ext, ext2, None, ext2_bos, fill_mode, sds_va, sds_dwords, sds_bo,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_render_pipeline_sds_slice_with_bin(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
        ext2: Option<NmRenderPipelineExt2Payload>,
        ext2_bos: &[NmResourceToken],
        fill_mode: u32,
        sds_va: u64,
        sds_dwords: u32,
        bin_sds_dwords: u32,
        sds_bo: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_sds_binning_slice_with_bin(
            pso,
            mrt_ext,
            linkage_ext,
            ext2,
            None,
            ext2_bos,
            fill_mode,
            sds_va,
            sds_dwords,
            bin_sds_dwords,
            sds_bo,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_render_pipeline_sds_binning_slice(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
        ext2: Option<NmRenderPipelineExt2Payload>,
        binning_ext: Option<NmRenderPipelineBinningExtPayload>,
        ext2_bos: &[NmResourceToken],
        fill_mode: u32,
        sds_va: u64,
        sds_dwords: u32,
        sds_bo: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        self.bind_render_pipeline_sds_binning_slice_with_bin(
            pso,
            mrt_ext,
            linkage_ext,
            ext2,
            binning_ext,
            ext2_bos,
            fill_mode,
            sds_va,
            sds_dwords,
            0,
            sds_bo,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_render_pipeline_sds_binning_slice_with_bin(
        &mut self,
        pso: RenderPipelineState,
        mrt_ext: Option<RenderPipelineMrtExt>,
        linkage_ext: Option<NmRenderPipelineLinkageExtPayload>,
        ext2: Option<NmRenderPipelineExt2Payload>,
        binning_ext: Option<NmRenderPipelineBinningExtPayload>,
        ext2_bos: &[NmResourceToken],
        fill_mode: u32,
        sds_va: u64,
        sds_dwords: u32,
        bin_sds_dwords: u32,
        sds_bo: Option<NmResourceToken>,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if (sds_va != 0 || sds_dwords != 0)
            && (sds_va == 0 || (sds_va & 0xF) != 0 || sds_dwords == 0 || sds_dwords > 0xFFFF)
        {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if bin_sds_dwords > 0xFFFF || (bin_sds_dwords != 0 && sds_va == 0) {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.explicit_leases.add(pso.vs_shader, ACCESS_EXEC);
        self.explicit_leases.add(pso.fs_shader, ACCESS_EXEC);
        for &tok in ext2_bos {
            if tok.id != 0 {
                self.explicit_leases.add(tok, ACCESS_READ | ACCESS_WRITE);
            }
        }
        if let Some(tok) = sds_bo {
            if tok.id != 0 {
                self.explicit_leases.add(tok, ACCESS_READ);
            }
        }
        let ext2_bos = push_range(&mut self.arenas.tokens, ext2_bos);
        let inline_idx = self.arenas.inline_render_pipelines.len() as u32;
        self.arenas.inline_render_pipelines.push(PlannedRenderPipeline {
            pso,
            mrt_ext,
            linkage_ext,
            ext2,
            binning_ext,
            ext2_bos,
            fill_mode,
            sds_va,
            sds_dwords,
            bin_sds_dwords,
            sds_bo,
        });
        let pipeline = self.arenas.render_pipelines.len() as u32;
        self.arenas.render_pipelines.push(PlannedRenderPipelineEntry::Inline(inline_idx));
        self.ops.push(PlannedOp::BindRenderPipeline { pipeline });
        Ok(())
    }

    /// Fast-path bind of a pre-validated immutable `PrebuiltRenderPipeline` (`Arc` clone, 24 B entry).
    #[inline]
    pub fn bind_cached_render_pipeline(
        &mut self,
        prebuilt: &Arc<PrebuiltRenderPipeline>,
        cull_mode: u32,
        front_facing_cw: bool,
        fill_mode: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.explicit_leases.add(prebuilt.pso.vs_shader, ACCESS_EXEC);
        self.explicit_leases.add(prebuilt.pso.fs_shader, ACCESS_EXEC);
        for &tok in &prebuilt.ext2_bos {
            if tok.id != 0 {
                self.explicit_leases.add(tok, ACCESS_READ | ACCESS_WRITE);
            }
        }
        if let Some(tok) = prebuilt.sds_bo {
            if tok.id != 0 {
                self.explicit_leases.add(tok, ACCESS_READ);
            }
        }
        let pipeline = self.arenas.render_pipelines.len() as u32;
        self.arenas.render_pipelines.push(PlannedRenderPipelineEntry::Cached {
            prebuilt: Arc::clone(prebuilt),
            cull_mode,
            front_facing_cw,
            fill_mode,
        });
        self.ops.push(PlannedOp::BindRenderPipeline { pipeline });
        Ok(())
    }

    pub fn set_viewport_and_scissor(
        &mut self,
        viewport: ViewportRect,
        scissor: ScissorRect,
        viewport_index: u32,
    ) -> Result<(), PlanError> {
        self.set_viewport_and_scissor_with_flags(viewport, scissor, viewport_index, 0)
    }

    pub fn set_viewport_and_scissor_with_flags(
        &mut self,
        viewport: ViewportRect,
        scissor: ScissorRect,
        viewport_index: u32,
        flags: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.ops.push(PlannedOp::SetViewportScissor {
            viewport,
            scissor,
            viewport_index,
            flags,
        });
        Ok(())
    }

    pub fn set_viewports_and_scissors(
        &mut self,
        entries: Vec<(ViewportRect, ScissorRect, u32)>,
    ) -> Result<(), PlanError> {
        self.set_viewports_and_scissors_slice(&entries)
    }

    pub fn set_viewports_and_scissors_slice(
        &mut self,
        entries: &[(ViewportRect, ScissorRect, u32)],
    ) -> Result<(), PlanError> {
        if entries.is_empty() || entries.len() > 16 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        let mut with_flags = [(
            ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 0.0, height: 0.0, znear: 0.0, zfar: 0.0 },
            ScissorRect { x: 0, y: 0, width: 0, height: 0 },
            0u32,
            0u32,
        ); 16];
        for (dst, &(vp, sc, idx)) in with_flags.iter_mut().zip(entries) {
            *dst = (vp, sc, idx, 0);
        }
        self.set_viewports_and_scissors_with_flags_slice(&with_flags[..entries.len()])
    }

    pub fn set_viewports_and_scissors_with_flags(
        &mut self,
        entries: Vec<(ViewportRect, ScissorRect, u32, u32)>,
    ) -> Result<(), PlanError> {
        self.set_viewports_and_scissors_with_flags_slice(&entries)
    }

    pub fn set_viewports_and_scissors_with_flags_slice(
        &mut self,
        entries: &[(ViewportRect, ScissorRect, u32, u32)],
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if entries.is_empty() || entries.len() > 16 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        let entries = push_range(&mut self.arenas.viewports, entries);
        self.ops.push(PlannedOp::SetViewportsScissors { entries });
        Ok(())
    }

    pub fn set_vertex_buffers(
        &mut self,
        bindings: Vec<VertexBufferBindingSpec>,
        attrs: Vec<VertexAttributeSpec>,
    ) -> Result<(), PlanError> {
        self.set_vertex_buffers_slice(&bindings, &[], &attrs)
    }

    pub fn set_vertex_buffers_with_sizes(
        &mut self,
        bindings: Vec<VertexBufferBindingSpec>,
        binding_sizes: Vec<u64>,
        attrs: Vec<VertexAttributeSpec>,
    ) -> Result<(), PlanError> {
        self.set_vertex_buffers_slice(&bindings, &binding_sizes, &attrs)
    }

    /// `set_vertex_buffers_with_sizes` taking slices (no allocation on a warm plan); an empty
    /// `binding_sizes` means the sizes are unknown.
    pub fn set_vertex_buffers_slice(
        &mut self,
        bindings: &[VertexBufferBindingSpec],
        binding_sizes: &[u64],
        attrs: &[VertexAttributeSpec],
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if bindings.len() > 16 || attrs.len() > 16 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if !binding_sizes.is_empty() && binding_sizes.len() != bindings.len() {
            return Err(EmitStatus::InvalidArgument.into());
        }
        for b in bindings {
            self.explicit_leases.add(b.buffer, ACCESS_READ);
        }
        let bindings = push_range(&mut self.arenas.vb_bindings, bindings);
        let binding_sizes = push_range(&mut self.arenas.vb_sizes, binding_sizes);
        let attrs = push_range(&mut self.arenas.vb_attrs, attrs);
        self.ops.push(PlannedOp::SetVertexBuffers {
            bindings,
            binding_sizes,
            attrs,
        });
        Ok(())
    }

    pub fn set_depth_stencil_state(&mut self, ds: DepthStencilState) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.ops.push(PlannedOp::SetDepthStencilState { ds });
        Ok(())
    }

    pub fn set_blend_color(&mut self, rgba: [f32; 4]) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.ops.push(PlannedOp::SetBlendColor { rgba });
        Ok(())
    }

    pub fn set_graphics_constants(
        &mut self,
        stage: u32,
        dst_off_vec4s: u32,
        bytes: Vec<u8>,
    ) -> Result<(), PlanError> {
        self.set_graphics_constants_slice(stage, dst_off_vec4s, &bytes)
    }

    /// `set_graphics_constants` taking a slice (no allocation on a warm plan).
    pub fn set_graphics_constants_slice(
        &mut self,
        stage: u32,
        dst_off_vec4s: u32,
        bytes: &[u8],
    ) -> Result<(), PlanError> {
        // stage == 5 (SB6_CS_SHADER) is valid outside a render pass for CS imm_words (#203.2).
        if stage != 5 && self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        let bytes = push_range(&mut self.arenas.bytes, bytes);
        self.ops.push(PlannedOp::SetGraphicsConstants {
            stage,
            dst_off_vec4s,
            bytes,
        });
        Ok(())
    }

    /// `SS6_INDIRECT` `ST6_CONSTANTS` upload referencing a 16-byte-aligned persistent GPU BO
    /// (typically the immutable `_immWords` tail of a shader binary BO).
    pub fn set_graphics_constants_indirect(
        &mut self,
        stage: u32,
        dst_off_vec4s: u32,
        buffer: NmResourceToken,
        offset: u64,
        num_vec4s: u32,
    ) -> Result<(), PlanError> {
        if stage != 5 && self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if (stage != 0 && stage != 4 && stage != 5)
            || num_vec4s == 0
            || dst_off_vec4s >= 512
            || num_vec4s > 512
            || dst_off_vec4s.saturating_add(num_vec4s) > 512
        {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if (offset & 63) != 0 || (dst_off_vec4s & 3) != 0 || (num_vec4s & 3) != 0 {
            return Err(EmitStatus::InvalidAlignment.into());
        }
        self.explicit_leases.add(buffer, ACCESS_READ);
        self.ops.push(PlannedOp::SetGraphicsConstantsIndirect {
            stage,
            dst_off_vec4s,
            buffer,
            offset,
            num_vec4s,
        });
        Ok(())
    }

    pub fn set_graphics_bindless(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
    ) -> Result<(), PlanError> {
        self.set_graphics_bindless_with_refs_iter(slot, pool, core::iter::empty())
    }

    /// Contract 4 Rules 3 & 5 (#203.4): register all buffers/textures reachable through the
    /// bindless descriptor table for lease retention, hazards, cache maintenance, and BO submit list.
    pub fn set_graphics_bindless_with_refs(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        referenced_resources: Vec<(NmResourceToken, u32)>,
    ) -> Result<(), PlanError> {
        self.set_graphics_bindless_with_refs_iter(slot, pool, referenced_resources)
    }

    /// `set_graphics_bindless_with_refs` taking the references as an iterator (no allocation
    /// on a warm plan).
    pub fn set_graphics_bindless_with_refs_iter<I>(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        referenced_resources: I,
    ) -> Result<(), PlanError>
    where
        I: IntoIterator<Item = (NmResourceToken, u32)>,
    {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if slot >= 8 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.push_bindless(true, slot, pool, 0, 0, referenced_resources);
        Ok(())
    }

    pub fn set_graphics_bindless_at(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: Vec<(NmResourceToken, u32)>,
    ) -> Result<(), PlanError> {
        self.set_graphics_bindless_at_iter(slot, pool, offset, slice_bytes, referenced_resources)
    }

    /// `set_graphics_bindless_at` taking the references as an iterator (no allocation on a
    /// warm plan).
    pub fn set_graphics_bindless_at_iter<I>(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: I,
    ) -> Result<(), PlanError>
    where
        I: IntoIterator<Item = (NmResourceToken, u32)>,
    {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        check_bindless_slice(slot, offset, slice_bytes)?;
        self.push_bindless(true, slot, pool, offset, slice_bytes, referenced_resources);
        Ok(())
    }

    pub fn set_compute_bindless(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
    ) -> Result<(), PlanError> {
        self.set_compute_bindless_with_refs_iter(slot, pool, core::iter::empty())
    }

    /// Contract 4 Rules 3 & 5 (#203.4): register all compute bindless buffers & storage textures
    /// for lease retention, hazards, cache maintenance, and BO submit list.
    pub fn set_compute_bindless_with_refs(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        referenced_resources: Vec<(NmResourceToken, u32)>,
    ) -> Result<(), PlanError> {
        self.set_compute_bindless_with_refs_iter(slot, pool, referenced_resources)
    }

    /// `set_compute_bindless_with_refs` taking the references as an iterator.
    pub fn set_compute_bindless_with_refs_iter<I>(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        referenced_resources: I,
    ) -> Result<(), PlanError>
    where
        I: IntoIterator<Item = (NmResourceToken, u32)>,
    {
        if slot >= 8 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.push_bindless(false, slot, pool, 0, 0, referenced_resources);
        Ok(())
    }

    pub fn set_compute_bindless_at(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: Vec<(NmResourceToken, u32)>,
    ) -> Result<(), PlanError> {
        self.set_compute_bindless_at_iter(slot, pool, offset, slice_bytes, referenced_resources)
    }

    /// `set_compute_bindless_at` taking the references as an iterator.
    pub fn set_compute_bindless_at_iter<I>(
        &mut self,
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: I,
    ) -> Result<(), PlanError>
    where
        I: IntoIterator<Item = (NmResourceToken, u32)>,
    {
        check_bindless_slice(slot, offset, slice_bytes)?;
        self.push_bindless(false, slot, pool, offset, slice_bytes, referenced_resources);
        Ok(())
    }

    /// Records a validated bindless table bind: leases the pool and every referenced resource
    /// and stores the references in the plan's arena.
    fn push_bindless<I>(
        &mut self,
        graphics: bool,
        slot: u32,
        pool: NmResourceToken,
        offset: u64,
        slice_bytes: u64,
        referenced_resources: I,
    ) where
        I: IntoIterator<Item = (NmResourceToken, u32)>,
    {
        self.explicit_leases.add(pool, ACCESS_READ);
        let start = self.arenas.resource_refs.len() as u32;
        for (tok, access) in referenced_resources {
            self.explicit_leases.add(tok, access);
            self.arenas.resource_refs.push((tok, access));
        }
        let referenced_resources = ArenaRange {
            start,
            len: self.arenas.resource_refs.len() as u32 - start,
        };
        self.ops.push(if graphics {
            PlannedOp::SetGraphicsBindless {
                slot,
                pool,
                offset,
                slice_bytes,
                referenced_resources,
            }
        } else {
            PlannedOp::SetComputeBindless {
                slot,
                pool,
                offset,
                slice_bytes,
                referenced_resources,
            }
        });
    }

    /// Returns true if any lease recorded in this plan carries `ACCESS_WRITE`.
    #[inline(always)]
    pub fn has_any_write(&self) -> bool {
        self.explicit_leases.has_any_write()
    }

    /// 512-bit Bloom pre-check for `token_id` in this plan's write leases (zero false negatives).
    #[inline(always)]
    pub fn write_bloom_may_contain(&self, token_id: u64) -> bool {
        self.explicit_leases.write_bloom_may_contain(token_id)
    }

    /// Returns true if any previously recorded op in this plan has declared a GPU write lease
    /// matching `predicate` (allowing callers to resolve aliased view tokens to root BOs).
    pub fn has_write_matching<F>(&self, mut predicate: F) -> bool
    where
        F: FnMut(NmResourceToken) -> bool,
    {
        if !self.explicit_leases.has_any_write() {
            return false;
        }
        self.explicit_leases
            .iter()
            .any(|(tok, acc)| (acc & ACCESS_WRITE) != 0 && predicate(tok))
    }

    /// Stable plan leases include implicit attachment, shader and useResource bindings.
    pub fn lease_tokens(&self) -> impl Iterator<Item = NmResourceToken> + '_ {
        self.explicit_leases.iter().map(|(tok, _)| tok)
    }

    pub fn set_shader_ubo(
        &mut self,
        stage: u32,
        ubo_idx: u32,
        buffer: NmResourceToken,
        offset: u64,
        size_bytes: u64,
    ) -> Result<(), PlanError> {
        self.set_shader_ubo_maybe_patch(stage, ubo_idx, buffer, offset, size_bytes, 0)
    }

    pub fn set_shader_ubo_maybe_patch(
        &mut self,
        stage: u32,
        ubo_idx: u32,
        buffer: NmResourceToken,
        offset: u64,
        size_bytes: u64,
        patch_id: u32,
    ) -> Result<(), PlanError> {
        if stage != 5 && self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if ubo_idx >= 16 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if buffer.id != 0 && size_bytes > 0 {
            self.explicit_leases.add(buffer, ACCESS_READ);
        }
        let zero_tok = NmResourceToken {
            id: 0,
            generation: 0,
            kind: 0,
            flags: 0,
        };
        let op_idx = self.ops.len();
        self.ops.push(PlannedOp::SetShaderUbo {
            stage,
            ubo_idx,
            buffer: if size_bytes > 0 { buffer } else { zero_tok },
            offset: if buffer.id != 0 && size_bytes > 0 { offset } else { 0 },
            size_bytes: if buffer.id != 0 { size_bytes } else { 0 },
        });
        if patch_id != 0 {
            self.ubo_patch_entries.push((patch_id, op_idx));
        }
        Ok(())
    }

    pub fn patch_shader_ubos(
        &mut self,
        patches: &[(u32, NmResourceToken, u64, u64)],
    ) -> u32 {
        if self.ubo_patch_entries.is_empty() || patches.is_empty() {
            return 0;
        }
        let zero_tok = NmResourceToken {
            id: 0,
            generation: 0,
            kind: 0,
            flags: 0,
        };
        let mut patched = 0u32;
        let mut cursor = 0usize;
        let mut fallback_map: Option<BTreeMap<u32, usize>> = None;
        for &(pid, tok, off, sz) in patches {
            let mut found_idx: Option<usize> = None;
            if fallback_map.is_none() {
                while cursor < self.ubo_patch_entries.len()
                    && self.ubo_patch_entries[cursor].0 < pid
                {
                    cursor += 1;
                }
                if cursor < self.ubo_patch_entries.len()
                    && self.ubo_patch_entries[cursor].0 == pid
                {
                    found_idx = Some(self.ubo_patch_entries[cursor].1);
                    cursor += 1;
                } else {
                    let mut m = BTreeMap::new();
                    for &(ep, eo) in &self.ubo_patch_entries {
                        m.insert(ep, eo);
                    }
                    found_idx = m.get(&pid).copied();
                    fallback_map = Some(m);
                }
            } else if let Some(ref m) = fallback_map {
                found_idx = m.get(&pid).copied();
            }
            if let Some(op_idx) = found_idx {
                if let Some(PlannedOp::SetShaderUbo {
                    buffer,
                    offset,
                    size_bytes,
                    ..
                }) = self.ops.get_mut(op_idx)
                {
                    if tok.id != 0 && sz > 0 {
                        self.explicit_leases.add(tok, ACCESS_READ);
                        *buffer = tok;
                        *offset = off;
                        *size_bytes = sz;
                    } else {
                        *buffer = zero_tok;
                        *offset = 0;
                        *size_bytes = 0;
                    }
                    patched += 1;
                }
            }
        }
        patched
    }

    pub fn set_fs_prefetch(&mut self, payload: NmFsPrefetchPayload) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if payload.count > 4 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.ops.push(PlannedOp::SetFsPrefetch { payload });
        Ok(())
    }

    /// Phase 3 Layer 8A: Dynamic polygon depth bias (`GRAS_SU_POLY_OFFSET_*`) and depth clip/clamp mode.
    pub fn set_depth_bias(
        &mut self,
        depth_bias: f32,
        slope_scale: f32,
        clamp: f32,
        depth_clip_clamp: bool,
        flags: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.ops.push(PlannedOp::SetDepthBias {
            depth_bias,
            slope_scale,
            clamp,
            depth_clip_clamp,
            flags,
        });
        Ok(())
    }

    /// Hardware occlusion query state update (`-[MTLRenderCommandEncoder setVisibilityResultMode:offset:]`).
    pub fn set_visibility_result(
        &mut self,
        mode: VisibilityResultMode,
        offset: u64,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if mode != VisibilityResultMode::Disabled && (offset & 7) != 0 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.ops
            .push(PlannedOp::SetVisibilityResult { mode, offset });
        Ok(())
    }

    pub fn draw_primitives(
        &mut self,
        prim_type: PrimitiveType,
        vertex_start: u32,
        vertex_count: u32,
        instance_count: u32,
        base_instance: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.ops.push(PlannedOp::DrawPrimitives {
            prim_type,
            vertex_start,
            vertex_count,
            instance_count,
            base_instance,
        });
        Ok(())
    }

    pub fn draw_indexed_primitives(
        &mut self,
        prim_type: PrimitiveType,
        index_buffer: NmResourceToken,
        index_offset: u64,
        index_type: IndexType,
        index_count: u32,
        instance_count: u32,
        vertex_offset: i32,
        base_instance: u32,
    ) -> Result<(), PlanError> {
        self.draw_indexed_primitives_ex(
            prim_type,
            index_buffer,
            index_offset,
            index_type,
            index_count,
            instance_count,
            vertex_offset,
            base_instance,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives_ex(
        &mut self,
        prim_type: PrimitiveType,
        index_buffer: NmResourceToken,
        index_offset: u64,
        index_type: IndexType,
        index_count: u32,
        instance_count: u32,
        vertex_offset: i32,
        base_instance: u32,
        prim_restart_flags: u32,
        prim_restart_index: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.explicit_leases.add(index_buffer, ACCESS_READ);
        self.ops.push(PlannedOp::DrawIndexedPrimitives {
            prim_type,
            index_buffer,
            index_offset,
            index_type,
            index_count,
            instance_count,
            vertex_offset,
            base_instance,
            prim_restart_flags,
            prim_restart_index,
        });
        Ok(())
    }

    /// R14-2 fast-path: record a contiguous batch of pure indexed draws in one lock acquisition
    /// with deduplicated index-buffer lease insertion and zero transactional undo overhead.
    pub fn draw_indexed_primitives_multi<I>(&mut self, count_hint: usize, items: I) -> Result<(), PlanError>
    where
        I: IntoIterator<Item = (PrimitiveType, NmResourceToken, u64, IndexType, u32, u32, i32, u32, u32, u32)>,
    {
        self.draw_indexed_multi_inner(count_hint, items, None)
    }

    /// Record each changed direct VS uniform immediately before its indexed draw.
    /// Validate the entire run before adding a lease or mutating the plan.
    pub fn draw_indexed_multi_with_ubo<I>(
        &mut self,
        items: I,
        buffer: NmResourceToken,
        slot: u32,
        length: u64,
        offsets: &[u64],
    ) -> Result<(), PlanError>
    where
        I: ExactSizeIterator<Item = (PrimitiveType, NmResourceToken, u64, IndexType, u32, u32, i32, u32, u32, u32)>,
    {
        if items.len() != offsets.len() || offsets.is_empty() || slot >= 14 || buffer.id == 0 ||
            offsets.iter().any(|&off| off >= length || off & 15 != 0)
        {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.draw_indexed_multi_inner(items.len(), items, Some((buffer, slot, length, offsets)))
    }

    fn draw_indexed_multi_inner<I>(
        &mut self,
        count_hint: usize,
        items: I,
        uniform: Option<(NmResourceToken, u32, u64, &[u64])>,
    ) -> Result<(), PlanError>
    where
        I: IntoIterator<Item = (PrimitiveType, NmResourceToken, u64, IndexType, u32, u32, i32, u32, u32, u32)>,
    {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if let Some((token, _, _, offsets)) = uniform {
            self.ops.reserve(offsets.len() * 2);
            self.explicit_leases.insert_no_tx(token, ACCESS_READ);
        } else {
            self.ops.reserve(count_hint);
        }
        let mut last_ib: Option<(u64, u32)> = None;
        for (n, (
            prim_type,
            index_buffer,
            index_offset,
            index_type,
            index_count,
            instance_count,
            vertex_offset,
            base_instance,
            prim_restart_flags,
            prim_restart_index,
        )) in items.into_iter().enumerate()
        {
            if let Some((buffer, ubo_idx, length, offsets)) = uniform {
                let offset = offsets[n];
                self.ops.push(PlannedOp::SetShaderUbo {
                    stage: 0,
                    ubo_idx,
                    buffer,
                    offset,
                    size_bytes: (length - offset).min(524_272),
                });
            }
            let key = (index_buffer.id, index_buffer.generation);
            if last_ib != Some(key) {
                self.explicit_leases.insert_no_tx(index_buffer, ACCESS_READ);
                last_ib = Some(key);
            }
            self.ops.push(PlannedOp::DrawIndexedPrimitives {
                prim_type,
                index_buffer,
                index_offset,
                index_type,
                index_count,
                instance_count,
                vertex_offset,
                base_instance,
                prim_restart_flags,
                prim_restart_index,
            });
        }
        Ok(())
    }

    /// Phase 3 Layer 6: Indirect non-indexed draw (`CP_DRAW_INDIRECT_MULTI` `INDIRECT_OP_NORMAL`).
    pub fn draw_primitives_indirect(
        &mut self,
        prim_type: PrimitiveType,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if (indirect_offset & 3) != 0 || draw_count == 0 || stride < 16 || (stride & 3) != 0 {
            return Err(EmitStatus::InvalidAlignment.into());
        }
        self.explicit_leases.add(indirect_buffer, ACCESS_READ);
        self.ops.push(PlannedOp::DrawPrimitivesIndirect {
            prim_type,
            indirect_buffer,
            indirect_offset,
            draw_count,
            stride,
        });
        Ok(())
    }

    /// Phase 3 Layer 6: Indirect indexed draw (`CP_DRAW_INDIRECT_MULTI` `INDIRECT_OP_INDEXED`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives_indirect(
        &mut self,
        prim_type: PrimitiveType,
        index_buffer: NmResourceToken,
        index_offset: u64,
        index_type: IndexType,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> Result<(), PlanError> {
        self.draw_indexed_primitives_indirect_ex(
            prim_type,
            index_buffer,
            index_offset,
            index_type,
            indirect_buffer,
            indirect_offset,
            draw_count,
            stride,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives_indirect_ex(
        &mut self,
        prim_type: PrimitiveType,
        index_buffer: NmResourceToken,
        index_offset: u64,
        index_type: IndexType,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        draw_count: u32,
        stride: u32,
        prim_restart_flags: u32,
        prim_restart_index: u32,
    ) -> Result<(), PlanError> {
        if self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        if (indirect_offset & 3) != 0 || draw_count == 0 || stride < 20 || (stride & 3) != 0 {
            return Err(EmitStatus::InvalidAlignment.into());
        }
        self.explicit_leases.add(index_buffer, ACCESS_READ);
        self.explicit_leases.add(indirect_buffer, ACCESS_READ);
        self.ops.push(PlannedOp::DrawIndexedPrimitivesIndirect {
            prim_type,
            index_buffer,
            index_offset,
            index_type,
            indirect_buffer,
            indirect_offset,
            draw_count,
            stride,
            prim_restart_flags,
            prim_restart_index,
        });
        Ok(())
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
        self.bind_compute_pipeline_with_reflection(
            shader_token,
            shader_offset,
            constlen_vec4s,
            full_regs,
            half_regs,
            branchstack,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_compute_pipeline_with_reflection(
        &mut self,
        shader_token: NmResourceToken,
        shader_offset: u64,
        constlen_vec4s: u32,
        full_regs: u32,
        half_regs: u32,
        branchstack: u32,
        reflection: Option<ComputePipelineReflectionPayload>,
    ) {
        self.bind_compute_pipeline_with_reflection_pvtmem(
            shader_token,
            shader_offset,
            constlen_vec4s,
            full_regs,
            half_regs,
            branchstack,
            reflection,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_compute_pipeline_with_reflection_pvtmem(
        &mut self,
        shader_token: NmResourceToken,
        shader_offset: u64,
        constlen_vec4s: u32,
        full_regs: u32,
        half_regs: u32,
        branchstack: u32,
        reflection: Option<ComputePipelineReflectionPayload>,
        pvtmem_bo: Option<NmResourceToken>,
    ) {
        self.explicit_leases.add(shader_token, ACCESS_EXEC);
        if let Some(pbo) = pvtmem_bo {
            if pbo.id != 0 {
                self.explicit_leases.add(pbo, ACCESS_READ | ACCESS_WRITE);
            }
        }
        let pipeline = self.arenas.compute_pipelines.len() as u32;
        self.arenas.compute_pipelines.push(PlannedComputePipeline {
            shader_token,
            shader_offset,
            constlen_vec4s,
            full_regs,
            half_regs,
            branchstack,
            reflection,
            pvtmem_bo,
        });
        self.ops.push(PlannedOp::BindComputePipeline { pipeline });
    }

    pub fn dispatch_compute(
        &mut self,
        groups: [u32; 3],
        local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: Vec<(NmResourceToken, u32)>,
        push_constants: Vec<u8>,
    ) {
        self.dispatch_compute_unaligned(
            groups,
            local_size,
            [0, 0, 0],
            bindless_pool,
            bound_resources,
            push_constants,
        );
    }

    /// Non-uniform `dispatch_compute`. Zero entries in `last_local_size` select uniform `local_size` on that axis.
    pub fn dispatch_compute_unaligned(
        &mut self,
        groups: [u32; 3],
        local_size: [u32; 3],
        last_local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: Vec<(NmResourceToken, u32)>,
        push_constants: Vec<u8>,
    ) {
        self.dispatch_compute_unaligned_slice(
            groups,
            local_size,
            last_local_size,
            bindless_pool,
            &bound_resources,
            &push_constants,
        );
    }

    /// `dispatch_compute` taking slices (no allocation on a warm plan).
    pub fn dispatch_compute_slice(
        &mut self,
        groups: [u32; 3],
        local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: &[(NmResourceToken, u32)],
        push_constants: &[u8],
    ) {
        self.dispatch_compute_unaligned_slice(
            groups,
            local_size,
            [0, 0, 0],
            bindless_pool,
            bound_resources,
            push_constants,
        );
    }

    /// Non-uniform `dispatch_compute` taking slices (no allocation on a warm plan).
    pub fn dispatch_compute_unaligned_slice(
        &mut self,
        groups: [u32; 3],
        local_size: [u32; 3],
        last_local_size: [u32; 3],
        bindless_pool: Option<NmResourceToken>,
        bound_resources: &[(NmResourceToken, u32)],
        push_constants: &[u8],
    ) {
        if let Some(pool) = bindless_pool {
            self.explicit_leases.add(pool, ACCESS_READ);
        }
        for &(tok, mask) in bound_resources {
            self.explicit_leases.add(tok, mask);
        }
        let bound_resources = push_range(&mut self.arenas.resource_refs, bound_resources);
        let push_constants = push_range(&mut self.arenas.bytes, push_constants);
        self.ops.push(PlannedOp::DispatchCompute {
            groups,
            local_size,
            last_local_size,
            bindless_pool,
            bound_resources,
            push_constants,
        });
    }

    /// Phase 3 Layer 6: Indirect compute dispatch (`CP_EXEC_CS_INDIRECT` + optional `SS6_INDIRECT` num_workgroups).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compute_indirect(
        &mut self,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        local_size: [u32; 3],
        num_workgroups_constid: u32,
        bindless_pool: Option<NmResourceToken>,
        bound_resources: Vec<(NmResourceToken, u32)>,
        push_constants: Vec<u8>,
    ) -> Result<(), PlanError> {
        self.dispatch_compute_indirect_with_scratch(
            indirect_buffer,
            indirect_offset,
            local_size,
            num_workgroups_constid,
            bindless_pool,
            bound_resources,
            push_constants,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compute_indirect_with_scratch(
        &mut self,
        indirect_buffer: NmResourceToken,
        indirect_offset: u64,
        local_size: [u32; 3],
        num_workgroups_constid: u32,
        bindless_pool: Option<NmResourceToken>,
        bound_resources: Vec<(NmResourceToken, u32)>,
        push_constants: Vec<u8>,
        scratch_buffer: Option<(NmResourceToken, u64)>,
    ) -> Result<(), PlanError> {
        if (indirect_offset & 3) != 0 {
            return Err(EmitStatus::InvalidAlignment.into());
        }
        self.explicit_leases.add(indirect_buffer, ACCESS_READ);
        if let Some(pool) = bindless_pool {
            self.explicit_leases.add(pool, ACCESS_READ);
        }
        if let Some((sbo, soff)) = scratch_buffer {
            if (soff & 15) != 0 {
                return Err(EmitStatus::InvalidAlignment.into());
            }
            if sbo.id != 0 {
                self.explicit_leases.add(sbo, ACCESS_READ | ACCESS_WRITE);
            }
        }
        for &(tok, mask) in &bound_resources {
            self.explicit_leases.add(tok, mask);
        }
        let bound_resources = push_range(&mut self.arenas.resource_refs, &bound_resources);
        let push_constants = push_range(&mut self.arenas.bytes, &push_constants);
        self.ops.push(PlannedOp::DispatchComputeIndirect {
            indirect_buffer,
            indirect_offset,
            local_size,
            num_workgroups_constid,
            bindless_pool,
            bound_resources,
            push_constants,
            scratch_buffer,
        });
        Ok(())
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

    /// Insert a `BlitCopyBuffer` immediately before the currently open `BeginPass`
    /// (or append at tail when no render pass is active). Used to stage unaligned
    /// 4B/8B dynamic UBO slices from Private or same-batch GPU-written buffers without
    /// disrupting active 3D/GMEM pass state or dependency ordering.
    pub fn blit_copy_buffer_before_active_pass(
        &mut self,
        src: NmResourceToken,
        src_offset: u64,
        dst: NmResourceToken,
        dst_offset: u64,
        size_bytes: u64,
    ) {
        self.explicit_leases.add(src, ACCESS_READ);
        self.explicit_leases.add(dst, ACCESS_WRITE);
        let op = PlannedOp::BlitCopyBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size_bytes,
        };
        if self.active_pass_id != 0 {
            if let Some(pos) = self.ops.iter().rposition(|o| {
                matches!(o, PlannedOp::BeginPass { pass_id, .. } if *pass_id == self.active_pass_id)
            }) {
                self.ops.insert(pos, op);
                for &mut (_, ref mut op_idx) in &mut self.ubo_patch_entries {
                    if *op_idx >= pos {
                        *op_idx += 1;
                    }
                }
                return;
            }
        }
        self.ops.push(op);
    }

    /// Prepend a `BlitCopyBuffer` at the very start of this batch (before command 0).
    /// Used by commit-time ArgBuf UBO staging to copy 4B-aligned GPU-dirty UBOs into
    /// 64B-aligned transient slices on GPU (`CP_MEMCPY`) without calling `wait_idle` on CPU!
    pub fn prepend_blit_copy_buffer(
        &mut self,
        src: NmResourceToken,
        src_offset: u64,
        dst: NmResourceToken,
        dst_offset: u64,
        size_bytes: u64,
    ) {
        self.explicit_leases.add(src, ACCESS_READ);
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.insert(
            0,
            PlannedOp::BlitCopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size_bytes,
            },
        );
        for &mut (_, ref mut op_idx) in &mut self.ubo_patch_entries {
            *op_idx += 1;
        }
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
        self.blit_copy_texture_rotated(src, dst, width, height, 0);
    }

    pub fn blit_copy_texture_rotated(
        &mut self,
        src: NmResourceToken,
        dst: NmResourceToken,
        width: u32,
        height: u32,
        rot_mode: u8,
    ) {
        self.explicit_leases.add(src, ACCESS_READ);
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitCopyTexture {
            src,
            dst,
            width,
            height,
            rot_mode: rot_mode & 3,
        });
    }

    /// Hardware A2D sub-rect / mip / slice Texture -> Texture copy (`NM_CMD_BLIT_COPY_TEXTURE` + 80B payload).
    #[allow(clippy::too_many_arguments)]
    pub fn blit_copy_texture_rect(
        &mut self,
        src: NmResourceToken,
        src_byte_offset: u64,
        src_width: u32,
        src_height: u32,
        src_stride: u32,
        src_x: u32,
        src_y: u32,
        dst: NmResourceToken,
        dst_byte_offset: u64,
        dst_width: u32,
        dst_height: u32,
        dst_stride: u32,
        dst_x: u32,
        dst_y: u32,
        copy_width: u32,
        copy_height: u32,
    ) -> Result<(), PlanError> {
        if copy_width == 0 || copy_height == 0 || src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.explicit_leases.add(src, ACCESS_READ);
        self.explicit_leases.add(dst, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitCopyTextureRect {
            src,
            src_byte_offset,
            src_width,
            src_height,
            src_stride,
            src_x,
            src_y,
            dst,
            dst_byte_offset,
            dst_width,
            dst_height,
            dst_stride,
            dst_x,
            dst_y,
            copy_width,
            copy_height,
        });
        Ok(())
    }

    /// Phase 3 Layer 8A: Hardware A2D / M2M Buffer -> Texture region copy (`NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE`).
    #[allow(clippy::too_many_arguments)]
    pub fn blit_copy_buffer_to_texture(
        &mut self,
        src_buf: NmResourceToken,
        src_offset: u64,
        src_bytes_per_row: u32,
        dst_tex: NmResourceToken,
        dst_tex_byte_offset: u64,
        dst_tex_width: u32,
        dst_tex_height: u32,
        dst_tex_stride: u32,
        origin_x: u32,
        origin_y: u32,
        copy_width: u32,
        copy_height: u32,
    ) -> Result<(), PlanError> {
        if copy_width == 0 || copy_height == 0 || src_bytes_per_row == 0 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.explicit_leases.add(src_buf, ACCESS_READ);
        self.explicit_leases.add(dst_tex, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitCopyBufferToTexture {
            src_buf,
            src_offset,
            src_bytes_per_row,
            dst_tex,
            dst_tex_byte_offset,
            dst_tex_width,
            dst_tex_height,
            dst_tex_stride,
            origin_x,
            origin_y,
            copy_width,
            copy_height,
        });
        Ok(())
    }

    /// Phase 3 Layer 8A: Hardware A2D / M2M Texture -> Buffer region copy (`NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER`).
    #[allow(clippy::too_many_arguments)]
    pub fn blit_copy_texture_to_buffer(
        &mut self,
        src_tex: NmResourceToken,
        src_tex_byte_offset: u64,
        src_tex_width: u32,
        src_tex_height: u32,
        src_tex_stride: u32,
        origin_x: u32,
        origin_y: u32,
        copy_width: u32,
        copy_height: u32,
        dst_buf: NmResourceToken,
        dst_offset: u64,
        dst_bytes_per_row: u32,
    ) -> Result<(), PlanError> {
        if copy_width == 0 || copy_height == 0 || dst_bytes_per_row == 0 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.explicit_leases.add(src_tex, ACCESS_READ);
        self.explicit_leases.add(dst_buf, ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitCopyTextureToBuffer {
            src_tex,
            src_tex_byte_offset,
            src_tex_width,
            src_tex_height,
            src_tex_stride,
            origin_x,
            origin_y,
            copy_width,
            copy_height,
            dst_buf,
            dst_offset,
            dst_bytes_per_row,
        });
        Ok(())
    }

    /// Phase 3 Layer 6: Hardware A2D bilinear mipmap generation chain (`generateMipmapsForTexture:`).
    pub fn blit_generate_mipmaps(
        &mut self,
        texture: NmResourceToken,
        mip_levels: u32,
        array_layers: u32,
    ) -> Result<(), PlanError> {
        if !(2..=15).contains(&mip_levels) || array_layers == 0 || array_layers > 2048 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        self.explicit_leases.add(texture, ACCESS_READ | ACCESS_WRITE);
        self.ops.push(PlannedOp::BlitGenerateMipmaps {
            texture,
            mip_levels,
            array_layers,
        });
        Ok(())
    }

    /// Phase 3 Layer 7: Encode `MTLEvent` / `MTLSharedEvent` signal (barrier + optional GPU 64-bit `CP_MEM_WRITE`).
    pub fn signal_event(
        &mut self,
        event_buffer: Option<NmResourceToken>,
        event_offset: u64,
        value: u64,
    ) -> Result<(), PlanError> {
        if let Some(buf) = event_buffer {
            if (event_offset & 7) != 0 {
                return Err(EmitStatus::InvalidAlignment.into());
            }
            self.explicit_leases.add(buf, ACCESS_WRITE);
        }
        self.ops.push(PlannedOp::SignalEvent {
            event_buffer,
            event_offset,
            value,
        });
        Ok(())
    }

    /// Phase 3 Layer 7: Encode `MTLEvent` / `MTLSharedEvent` wait (barrier + optional same-submit `CP_WAIT_REG_MEM`).
    pub fn wait_event(
        &mut self,
        event_buffer: Option<NmResourceToken>,
        event_offset: u64,
        value: u64,
        gpu_poll: bool,
    ) -> Result<(), PlanError> {
        if let Some(buf) = event_buffer {
            if (event_offset & 7) != 0 {
                return Err(EmitStatus::InvalidAlignment.into());
            }
            self.explicit_leases.add(buf, ACCESS_READ);
        }
        self.ops.push(PlannedOp::WaitEvent {
            event_buffer,
            event_offset,
            value,
            gpu_poll,
        });
        Ok(())
    }

    /// Phase 3 Layer 7: Encode `MTLFence` `updateFence:` (`is_signal=true`) or `waitForFence:` (`is_signal=false`),
    /// legal both inside and outside a render pass.
    pub fn fence_sync(&mut self, is_signal: bool) {
        self.fence_sync_scoped(is_signal, 0, 0, 0);
    }

    pub fn fence_sync_scoped(
        &mut self,
        is_signal: bool,
        src_stages: u32,
        dst_stages: u32,
        res_hints: u32,
    ) {
        self.ops.push(PlannedOp::FenceSync {
            is_signal,
            src_stages,
            dst_stages,
            res_hints,
        });
    }

    pub fn explicit_barrier(&mut self, flush_cache: bool, invalidate_cache: bool) {
        self.explicit_barrier_ex(flush_cache, invalidate_cache, false);
    }

    pub fn explicit_barrier_ex(
        &mut self,
        flush_cache: bool,
        invalidate_cache: bool,
        fb_fetch_only: bool,
    ) {
        self.explicit_barrier_scoped_hint(flush_cache, invalidate_cache, fb_fetch_only, 0);
    }

    pub fn explicit_barrier_scoped(
        &mut self,
        flush_cache: bool,
        invalidate_cache: bool,
        fb_fetch_only: bool,
        cs_buf_only: bool,
    ) {
        self.explicit_barrier_scoped_hint(
            flush_cache,
            invalidate_cache,
            fb_fetch_only,
            if cs_buf_only { 1 } else { 0 },
        );
    }

    pub fn explicit_barrier_scoped_ex(
        &mut self,
        flush_cache: bool,
        invalidate_cache: bool,
        fb_fetch_only: bool,
        cs_buf_only: bool,
        cs_tex_scope: bool,
    ) {
        self.ops.push(PlannedOp::ExplicitBarrier {
            flush_cache,
            invalidate_cache,
            fb_fetch_only,
            cs_scope_hint: if cs_buf_only { 1 } else { 0 },
            cs_tex_scope,
            src_stages: 0,
            dst_stages: 0,
            res_hints: 0,
        });
    }

    pub fn explicit_barrier_stages(
        &mut self,
        flush_cache: bool,
        invalidate_cache: bool,
        src_stages: u32,
        dst_stages: u32,
        res_hints: u32,
    ) {
        self.ops.push(PlannedOp::ExplicitBarrier {
            flush_cache,
            invalidate_cache,
            fb_fetch_only: false,
            cs_scope_hint: 0,
            cs_tex_scope: false,
            src_stages,
            dst_stages,
            res_hints,
        });
    }

    pub fn explicit_barrier_scoped_hint(
        &mut self,
        flush_cache: bool,
        invalidate_cache: bool,
        fb_fetch_only: bool,
        cs_scope_hint: u8,
    ) {
        self.ops.push(PlannedOp::ExplicitBarrier {
            flush_cache,
            invalidate_cache,
            fb_fetch_only,
            cs_scope_hint,
            cs_tex_scope: false,
            src_stages: 0,
            dst_stages: 0,
            res_hints: 0,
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

    pub fn present_drawable(&mut self, target: NmResourceToken) {
        self.explicit_leases.add(target, ACCESS_READ);
        self.ops.push(PlannedOp::PresentDrawable { target });
    }

    /// Freeze plan, resolve resources/hazards/cache actions, and build a strictly validated
    /// binary `CommandBatch` (including CRC32 re-verification).
    pub fn freeze_to_batch(
        mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
    ) -> Result<FrozenBatch, PlanError> {
        self.freeze_to_batch_opts(registry, cache_tracker, min_fence_generation, false)
    }

    /// Freeze plan for immediate synchronous in-process emission: writes the real wire CRC32 and
    /// runs all structural/bounds/generation/reloc/fence validations before mutating cache state,
    /// skipping only the redundant second CRC32 re-scan.
    pub fn freeze_to_batch_inprocess(
        mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
    ) -> Result<FrozenBatch, PlanError> {
        self.freeze_to_batch_opts(registry, cache_tracker, min_fence_generation, true)
    }

    /// `freeze_to_batch_inprocess` without consuming the plan, so a pool can keep the plan's
    /// op list and arenas: the plan is left committed (its leases move into the `FrozenBatch`)
    /// until `reset_for_reuse`.
    pub fn freeze_to_batch_inprocess_in_place(
        &mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
    ) -> Result<FrozenBatch, PlanError> {
        self.prepare_inprocess_in_place(registry, cache_tracker, min_fence_generation)?
            .serialize_inprocess()
    }

    /// Phase 1 (locked): resolve registry descriptors, run hazard tracking, validate bounds, and
    /// update cache ownership WITHOUT paying for the wire `Vec<u8>` serialization copies inside
    /// `d.inner.lock()`. Call `PreparedInProcessBatch::serialize_inprocess()` unlocked in Phase 2.
    pub fn prepare_inprocess(
        mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
    ) -> Result<PreparedInProcessBatch, PlanError> {
        self.prepare_inprocess_in_place(registry, cache_tracker, min_fence_generation)
    }

    /// `prepare_inprocess` without consuming the plan, so a pool can keep the plan's op list and
    /// arenas until `reset_for_reuse`.
    pub fn prepare_inprocess_in_place(
        &mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
    ) -> Result<PreparedInProcessBatch, PlanError> {
        let mut scratch = PrepareScratch::default();
        self.prepare_batch_impl(
            Some(registry),
            Some(cache_tracker),
            min_fence_generation,
            false,
            &mut scratch,
            PreparedVecs::default(),
        )
    }

    pub fn prepare_inprocess_in_place_with_scratch(
        &mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
        scratch: &mut PrepareScratch,
        vecs: PreparedVecs,
    ) -> Result<PreparedInProcessBatch, PlanError> {
        self.prepare_batch_impl(Some(registry), Some(cache_tracker), min_fence_generation, false, scratch, vecs)
    }

    /// v411 Phase 1 (locked): validate, pin `active_leases += 1`, expand ancestors, and capture a
    /// compact L1/L2-resident `ResolvedBatchMeta` snapshot inside `scratch` in ONE pass over
    /// `registry.resources`. Caller must have already called `scratch.reset(...)` and
    /// `vecs.prepare_for_batch(...)` BEFORE locking `d.inner`.
    pub fn pin_and_snapshot_with_scratch(
        &mut self,
        registry: &mut ResourceRegistry,
        scratch: &mut PrepareScratch,
        vecs: &mut PreparedVecs,
        ancestors_scratch: &mut Vec<(NmResourceToken, u32)>,
    ) -> Result<(), PlanError> {
        if self.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        match registry.resolve_and_pin_leases_with_scratch(
            &mut self.explicit_leases,
            &mut vecs.resources,
            &mut scratch.res_index_by_id,
            &mut vecs.pending_cache_prep,
            &mut scratch.hazards,
            ancestors_scratch,
            Some(&mut scratch.resolved_meta),
        ) {
            Ok(true) => Ok(()),
            Ok(false) => Err(PlanError::Emit(EmitStatus::InvalidArgument)),
            Err(e) => Err(PlanError::Resource(e)),
        }
    }

    /// v411 Phase 1b (UNLOCKED): run `prepare_batch_impl` purely against `scratch.resolved_meta`
    /// without holding `d.inner`. Defers `CacheOwnershipTracker::prepare_for_gpu` to Phase 3a via
    /// `PreparedInProcessBatch::pending_cache_prep`. Returns `Err(PlanError::NeedsLiveRegistry)`
    /// (with `self.committed` reset to `false`) if an un-leased token is encountered.
    pub fn prepare_inprocess_unlocked_with_scratch(
        &mut self,
        min_fence_generation: u64,
        scratch: &mut PrepareScratch,
        vecs: PreparedVecs,
    ) -> Result<PreparedInProcessBatch, PlanError> {
        let res = self.prepare_batch_impl(None, None, min_fence_generation, true, scratch, vecs);
        if matches!(res, Err(PlanError::NeedsLiveRegistry)) {
            self.committed = false;
        }
        res
    }

    /// v411 fallback (locked): complete `prepare_batch_impl` against the live `ResourceRegistry`
    /// after `pin_and_snapshot_with_scratch` already pinned `self.explicit_leases`.
    pub fn prepare_inprocess_after_pin_locked_with_scratch(
        &mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
        scratch: &mut PrepareScratch,
        mut vecs: PreparedVecs,
        rebuild_vecs: bool,
    ) -> Result<PreparedInProcessBatch, PlanError> {
        let orig_n = self.explicit_leases.len();
        let est_res = orig_n.max(16);
        let est_ops = self.ops.len().max(16);
        let skip_relocs = (self.batch_flags & batch_flags::SKIP_RELOC_TABLES) != 0;
        if rebuild_vecs {
            scratch.reset_keeping_meta(est_res, self.next_pass_id as usize);
            vecs.prepare_for_batch_ex(est_res, est_ops, skip_relocs);
            vecs.resources.reserve(orig_n);
            let reg_id = registry.registry_id();
            let epoch = registry.domain_epoch();
            scratch.res_index_by_id.reserve(orig_n);
            for (tok, access) in self.explicit_leases.iter() {
                let managed = registry.get_live(tok)?;
                let desc = managed.descriptor;
                let idx = vecs.resources.len() as u32;
                vecs.resources.push(desc);
                scratch.res_index_by_id.insert((tok.id, tok.generation), idx);
                scratch.hazards.seed_alias_domain(reg_id, epoch, tok, managed.alias_domain);
                let needs_clean = (desc.visibility.capability_flags
                    & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
                    != 0
                    || desc.visibility.coherency_mode
                        == native_metal_schema::CoherencyMode::HostImportExplicitMaint as u32;
                if needs_clean || (access & ACCESS_WRITE) != 0 {
                    vecs.pending_cache_prep.push((desc, access));
                }
            }
        }
        if scratch.res_index_by_id.is_empty() && !scratch.resolved_meta.index_by_tok.is_empty() {
            scratch.res_index_by_id.reserve(scratch.resolved_meta.index_by_tok.len());
            for (&k, &v) in &scratch.resolved_meta.index_by_tok {
                scratch.res_index_by_id.insert(k, v);
            }
        }
        self.prepare_batch_impl(
            Some(registry),
            Some(cache_tracker),
            min_fence_generation,
            true,
            scratch,
            vecs,
        )
    }

    /// Fused Phase-1 resolve + pin variant (v410): validates, expands ancestors, pins
    /// `active_leases += 1`, populates `resources` / `res_index_by_id` / `pending_cache_prep`,
    /// and seeds `HazardTracker::domain_cache` in ONE pass over `registry.resources`.
    /// On error, any pinned leases are rolled back cleanly before returning `(PlanError, freed)`.
    pub fn prepare_inprocess_and_pin_with_scratch(
        &mut self,
        registry: &mut ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
        scratch: &mut PrepareScratch,
        mut vecs: PreparedVecs,
        ancestors_scratch: &mut Vec<(NmResourceToken, u32)>,
    ) -> Result<PreparedInProcessBatch, (PlanError, Vec<NmResourceToken>)> {
        if self.committed {
            return Err((PlanError::BatchAlreadyCommitted, Vec::new()));
        }
        if self.active_pass_id != 0 {
            return Err((PlanError::PassAlreadyOpen(self.active_pass_id), Vec::new()));
        }
        let est_res = self.explicit_leases.len().max(16);
        let est_ops = self.ops.len().max(16);
        scratch.reset(est_res, self.next_pass_id as usize);
        vecs.prepare_for_batch(est_res, est_ops);
        match registry.resolve_and_pin_leases_with_scratch(
            &mut self.explicit_leases,
            &mut vecs.resources,
            &mut scratch.res_index_by_id,
            &mut vecs.pending_cache_prep,
            &mut scratch.hazards,
            ancestors_scratch,
            None,
        ) {
            Ok(true) => {}
            Ok(false) => {
                return Err((PlanError::Emit(EmitStatus::InvalidArgument), Vec::new()));
            }
            Err(e) => {
                return Err((PlanError::Resource(e), Vec::new()));
            }
        }
        match self.prepare_batch_impl(
            Some(registry),
            Some(cache_tracker),
            min_fence_generation,
            true,
            scratch,
            vecs,
        ) {
            Ok(prep) => Ok(prep),
            Err(e) => {
                let freed = registry.unpin_prepared_leases(&self.explicit_leases);
                Err((e, freed))
            }
        }
    }

    fn freeze_to_batch_opts(
        &mut self,
        registry: &ResourceRegistry,
        cache_tracker: &mut CacheOwnershipTracker,
        min_fence_generation: u64,
        inprocess: bool,
    ) -> Result<FrozenBatch, PlanError> {
        if inprocess {
            self.prepare_inprocess_in_place(registry, cache_tracker, min_fence_generation)?
                .serialize_inprocess()
        } else {
            let mut scratch = PrepareScratch::default();
            let mut prep = self.prepare_batch_impl(
                Some(registry),
                None,
                min_fence_generation,
                false,
                &mut scratch,
                PreparedVecs::default(),
            )?;
            let batch_bytes = serialize_command_batch(
                prep.backend_kind,
                prep.feature_bits,
                prep.batch_flags,
                prep.address_space_generation,
                prep.batch_id,
                &prep.commands,
                &prep.resources,
                &prep.relocs,
                &prep.fences,
                &prep.payload,
            )?;
            // C1-P1.2: Mutate cache ownership ONLY after batch validation & serialization succeed!
            for (desc, access) in prep.pending_cache_prep.drain(..) {
                let act = cache_tracker.prepare_for_gpu(&desc, access);
                match act {
                    CacheAction::MakeGpuVisible(_) => {
                        prep.telemetry.cache_clean_calls += 1;
                        prep.telemetry.cache_clean_bytes =
                            prep.telemetry.cache_clean_bytes.saturating_add(desc.gpu_addr.size_bytes);
                        prep.required_cache_actions.push(act);
                    }
                    CacheAction::MakeCpuVisible(_) => {
                        prep.telemetry.cache_invalidate_calls += 1;
                        prep.telemetry.cache_invalidate_bytes =
                            prep.telemetry.cache_invalidate_bytes.saturating_add(desc.gpu_addr.size_bytes);
                        prep.required_cache_actions.push(act);
                    }
                    CacheAction::None => {}
                }
            }
            Ok(FrozenBatch {
                batch_id: prep.batch_id,
                address_space_generation: prep.address_space_generation,
                batch_bytes,
                leases: prep.leases,
                required_cache_actions: prep.required_cache_actions,
                command_count: prep.commands.len(),
                telemetry: prep.telemetry,
                ubwc_flags_initialized: prep.ubwc_flags_initialized,
            })
        }
    }

    fn prepare_batch_impl(
        &mut self,
        registry_opt: Option<&ResourceRegistry>,
        cache_tracker: Option<&mut CacheOwnershipTracker>,
        min_fence_generation: u64,
        pre_resolved: bool,
        scratch: &mut PrepareScratch,
        mut vecs: PreparedVecs,
    ) -> Result<PreparedInProcessBatch, PlanError> {
        if self.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        if self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        self.committed = true;

        let skip_relocs = (self.batch_flags & batch_flags::SKIP_RELOC_TABLES) != 0;
        if !pre_resolved {
            let est_res = self.explicit_leases.len().max(16);
            let est_ops = self.ops.len().max(16);
            scratch.reset_keeping_meta(est_res, self.next_pass_id as usize);
            vecs.prepare_for_batch_ex(est_res, est_ops, skip_relocs);
        }
        // C1-P0.4: Key by (token.id, token.generation) so stale-generation tokens never alias live BOs.
        let res_index_by_id = &mut scratch.res_index_by_id;
        let mut cache_actions: Vec<CacheAction> = Vec::new();
        let mut pending_cache_prep = vecs.pending_cache_prep;
        let mut commands = vecs.commands;
        let mut fences = vecs.fences;
        let mut payload = vecs.payload;
        let hazards = &mut scratch.hazards;
        let mut telemetry = BatchTelemetryStats::default();

        // Register all explicitly leased resources first (Rule 3).
        // C1-P1.2: Defer cache_tracker.prepare_for_gpu until AFTER serialize_command_batch succeeds
        // so a mid-freeze validation error never clears CpuDirty state!
        // Phase 5 120 Hz (`import ro`): reject any GPU write lease targeting a GPU-read-only resource
        // BEFORE emission so an RO SMMU mapping can NEVER suffer a hardware write fault.
        // `res_index_by_id` is freshly cleared and `self.explicit_leases` keys are unique, so we
        // can reserve once and insert directly without a redundant `contains_key` probe.
        if !pre_resolved {
            let live_reg = registry_opt.ok_or(PlanError::NeedsLiveRegistry)?;
            let reg_id = live_reg.registry_id();
            let reg_epoch = live_reg.domain_epoch();
            res_index_by_id.reserve(self.explicit_leases.len());
            for (tok, access) in self.explicit_leases.iter() {
                let managed = live_reg.get_live(tok)?;
                if (access & ACCESS_WRITE) != 0
                    && (managed.descriptor.visibility.gpu_access_mask & ACCESS_WRITE) == 0
                {
                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                }
                let idx = vecs.resources.len() as u32;
                vecs.resources.push(managed.descriptor);
                res_index_by_id.insert((tok.id, tok.generation), idx);
                hazards.seed_alias_domain(reg_id, reg_epoch, tok, managed.alias_domain);
                let needs_clean = (managed.descriptor.visibility.capability_flags
                    & native_metal_schema::visibility_flags::REQUIRES_CPU_CLEAN_BEFORE_GPU)
                    != 0
                    || managed.descriptor.visibility.coherency_mode
                        == native_metal_schema::CoherencyMode::HostImportExplicitMaint as u32;
                if needs_clean || (access & ACCESS_WRITE) != 0 {
                    pending_cache_prep.push((managed.descriptor, access));
                }
            }
        }

        enum ResourceTable<'a> {
            Live(&'a mut Vec<NmResourceDescriptor>),
            Snap(&'a [NmResourceDescriptor]),
        }
        impl<'a> ResourceTable<'a> {
            #[inline(always)]
            fn len(&self) -> usize {
                match self {
                    Self::Live(v) => v.len(),
                    Self::Snap(s) => s.len(),
                }
            }
            #[inline(always)]
            fn push_live(&mut self, desc: NmResourceDescriptor) -> Result<u32, PlanError> {
                match self {
                    Self::Live(v) => {
                        let idx = v.len() as u32;
                        v.push(desc);
                        Ok(idx)
                    }
                    Self::Snap(_) => Err(PlanError::NeedsLiveRegistry),
                }
            }
        }
        impl<'a> core::ops::Index<usize> for ResourceTable<'a> {
            type Output = NmResourceDescriptor;
            #[inline(always)]
            fn index(&self, idx: usize) -> &Self::Output {
                match self {
                    Self::Live(v) => &v[idx],
                    Self::Snap(s) => &s[idx],
                }
            }
        }
        struct RelocSink<'a> {
            vec: &'a mut Vec<NmRelocEntry>,
            skip: bool,
        }
        impl<'a> RelocSink<'a> {
            #[inline(always)]
            fn push(&mut self, entry: NmRelocEntry) {
                if !self.skip {
                    self.vec.push(entry);
                }
            }
            #[inline(always)]
            fn len(&self) -> usize {
                self.vec.len()
            }
        }

        let (registry, mut resources): (RegistryView<'_>, ResourceTable<'_>) = match registry_opt {
            Some(r) => (RegistryView::Live(r), ResourceTable::Live(&mut vecs.resources)),
            None => (
                RegistryView::Snap(&scratch.resolved_meta, vecs.resources.as_slice()),
                ResourceTable::Snap(vecs.resources.as_slice()),
            ),
        };
        let as_gen = registry.address_space_generation();
        let mut relocs = RelocSink {
            vec: &mut vecs.relocs,
            skip: skip_relocs,
        };

        let mut cur_pass_id = 0u32;
        let mut cur_pass_unsplittable = false;
        let mut cur_pass_desc = None;
        let mut cur_pass_first_cmd = 0usize;

        // R16-2 / v504: 256-slot direct-mapped generation-stamped L1 cache (4 KiB) in
        // `PrepareScratch` so multi-resource draws (10-25 bound textures/UBOs per draw)
        // hit in ~2 cycles instead of missing a 2-slot MRU and probing `FxHashMap` 15k+/submit.
        #[cold]
        #[inline(never)]
        fn ensure_res_miss(
            registry_opt: Option<&ResourceRegistry>,
            tok: NmResourceToken,
            key: (u64, u32),
            resources: &mut ResourceTable<'_>,
            map: &mut crate::FxHashMap<(u64, u32), u32>,
        ) -> Result<u32, PlanError> {
            let live_reg = registry_opt.ok_or(PlanError::NeedsLiveRegistry)?;
            let managed = live_reg.get_live(tok)?;
            let idx = resources.push_live(managed.descriptor)?;
            map.insert(key, idx);
            Ok(idx)
        }
        if scratch.ensure_res_dm.len() != 256 {
            scratch.ensure_res_dm.resize(256, (0, 0, 0, 0));
            scratch.ensure_res_gen = 0;
        }
        scratch.ensure_res_gen = scratch.ensure_res_gen.wrapping_add(1);
        if scratch.ensure_res_gen == 0 {
            scratch.ensure_res_dm.fill((0, 0, 0, 0));
            scratch.ensure_res_gen = 1;
        }
        let ensure_res_dm = &mut scratch.ensure_res_dm;
        let ensure_res_cur_gen = scratch.ensure_res_gen;
        let snap_index_opt = match registry {
            RegistryView::Snap(meta, _) => Some(&meta.index_by_tok),
            RegistryView::Live(_) => None,
        };
        let mut ensure_res = |tok: NmResourceToken,
                              resources: &mut ResourceTable<'_>,
                              map: &mut crate::FxHashMap<(u64, u32), u32>|
         -> Result<u32, PlanError> {
            let key = (tok.id, tok.generation);
            let slot = ((key.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize;
            let ent = &mut ensure_res_dm[slot];
            if key.0 != 0 && ent.3 == ensure_res_cur_gen && ent.0 == key.0 && ent.1 == key.1 {
                return Ok(ent.2);
            }
            let lookup_map: &crate::FxHashMap<(u64, u32), u32> = snap_index_opt.unwrap_or(map);
            let idx = if let Some(&i) = lookup_map.get(&key) {
                i
            } else {
                ensure_res_miss(registry_opt, tok, key, resources, map)?
            };
            if key.0 != 0 {
                *ent = (key.0, key.1, idx, ensure_res_cur_gen);
            }
            Ok(idx)
        };

        let emit_barrier_if_needed = |hazards: &mut HazardTracker,
                                      commands: &mut Vec<NmCommandRecord>,
                                      pass_id: u32,
                                      unsplittable: bool,
                                      tok: NmResourceToken,
                                      stg: u32,
                                      acc: u32| {
            if let Some(req) = hazards.record_access_view(registry, tok, stg, acc) {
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
                // Tag resource domain hints for PM4 fast-sync barrier slimming:
                // bit 0 = texture/image/heap (may use TPL1/CCU/UBWC), bit 1 = UBWC4 layout,
                // bit 2 = standalone buffer-only (coherent inside Adreno 7xx L2 UCHE for CS->CS),
                // bit 5 = strictly standalone non-heap Texture (never read via CCHE -> skip CP_CCHE_INVALIDATE).
                let res_hints: u64 = compute_barrier_res_hints(registry, tok);
                let new_src = u64::from(req.src_stages);
                let new_dst = u64::from(req.dst_stages);
                if let Some(prev) = commands.last_mut() {
                    if prev.opcode == CommandOpcode::Barrier as u16
                        && prev.pass_id == pass_id
                        && prev.inline_args[0] != 0
                        && prev.inline_args[1] != 0
                        && new_src != 0
                        && new_dst != 0
                        && can_merge_barrier_stages(prev.inline_args[0], prev.inline_args[1], new_src, new_dst)
                    {
                        prev.flags |= flg;
                        prev.inline_args[0] |= new_src;
                        prev.inline_args[1] |= new_dst;
                        prev.inline_args[2] = merge_barrier_res_hints(prev.inline_args[2], res_hints);
                        return;
                    }
                }
                commands.push(NmCommandRecord {
                    opcode: CommandOpcode::Barrier as u16,
                    flags: flg,
                    pass_id,
                    resource_start: 0,
                    resource_count: 0,
                    payload_offset: 0,
                    payload_bytes: 0,
                    inline_args: [new_src, new_dst, res_hints, 0, 0],
                });
            }
        };

        // Pre-scan passes for read-only depth / separate-stencil attachments (never cleared,
        // never written via depth/stencil test, and never shader-written). Sampling a read-only
        // depth texture while depth-testing against it is read-after-read (NOT a self-feedback
        // loop!) — tracking depth and separate stencil independently avoids false-positive
        // `PASS_FLAG_SELF_FEEDBACK` SYSMEM demotions and Adreno 750 `FLUSH_PER_OVERLAP_AND_OVERWRITE`
        // serialization stalls on separate-DS transparent / decal / lighting passes!
        let pass_ds_read_only = &mut scratch.pass_ds_read_only;
        let pass_depth_read_only = &mut scratch.pass_depth_read_only;
        let pass_stencil_read_only = &mut scratch.pass_stencil_read_only;
        let set_pass_bool = |v: &mut Vec<bool>, pid: u32| {
            let idx = pid as usize;
            if idx >= v.len() {
                v.resize(idx + 1, false);
            }
            v[idx] = true;
        };
        {
            static DISABLE_RO_DS_NO_FB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let disable_ro_ds = *DISABLE_RO_DS_NO_FB.get_or_init(|| {
                matches!(std::env::var("NATIVE_METAL_DISABLE_RO_DS_NO_FB").as_deref(), Ok(v) if !v.is_empty() && v != "0")
            });
            let has_any_ds = !self.pass_separate_stencil.is_empty()
                || self.arenas.pass_descs.iter().any(|rp| rp.depth_stencil_attachment.is_some());
            if !disable_ro_ds && has_any_ds {
                let stencil_word_writes = |word: u32, wrmask: u8| -> bool {
                    if wrmask == 0 || (word & (1u32 << 16)) == 0 {
                        return false;
                    }
                    let fail = (word >> 4) & 0x7;
                    let zpass = (word >> 8) & 0x7;
                    let zfail = (word >> 12) & 0x7;
                    fail != 0 || zpass != 0 || zfail != 0
                };
                let mut pid: u32 = 0;
                let mut ds_target: Option<(u64, u64, u64)> = None;
                let mut st_target: Option<(u64, u64, u64)> = None;
                let mut ds_st_overlap = false;
                let mut ds_has_combined_stencil = false;
                let mut depth_ro = false;
                let mut stencil_ro = false;
                let tok_va = |tok: NmResourceToken| -> (u64, u64) {
                    if let Some(&idx) = res_index_by_id.get(&(tok.id, tok.generation)) {
                        let d = &resources[idx as usize];
                        let va = d.gpu_addr.va;
                        return (va, va.saturating_add(d.gpu_addr.size_bytes));
                    }
                    registry
                        .get_descriptor(tok)
                        .map(|d| {
                            let va = d.gpu_addr.va;
                            let sz = d.gpu_addr.size_bytes;
                            (va, va.saturating_add(sz))
                        })
                        .unwrap_or((0, 0))
                };
                let ranges_overlap = |a: (u64, u64, u64), b: (u64, u64, u64)| -> bool {
                    a.0 == b.0
                        || (a.1 != 0 && a.2 > a.1 && b.1 != 0 && b.2 > b.1 && a.1 < b.2 && b.1 < a.2)
                };
                let overlaps_target = |tok: NmResourceToken, t: (u64, u64, u64)| -> bool {
                    if tok.id == t.0 {
                        return true;
                    }
                    let (va, end) = tok_va(tok);
                    va != 0 && end > va && t.1 != 0 && t.2 > t.1 && va < t.2 && t.1 < end
                };
                for op in &self.ops {
                    match op {
                        PlannedOp::BeginPass { pass_id, desc, .. } => {
                            pid = *pass_id;
                            ds_target = None;
                            st_target = None;
                            ds_st_overlap = false;
                            ds_has_combined_stencil = false;
                            depth_ro = false;
                            stencil_ro = false;
                            if let Some(rp) = desc.map(|i| &self.arenas.pass_descs[i as usize]) {
                                let sep_st = pass_separate_stencil_for(&self.pass_separate_stencil, *pass_id);
                                if let Some(st) = sep_st {
                                    let (sva, send) = tok_va(st.texture);
                                    let st_t = (st.texture.id, sva, send);
                                    st_target = Some(st_t);
                                    stencil_ro = !matches!(st.load_action, LoadAction::Clear);
                                }
                                let mut ds_has_stencil = false;
                                if let Some(ds) = rp.depth_stencil_attachment {
                                    use native_metal_schema::attachment_flags;
                                    let ds_fmt = registry
                                        .get_descriptor(ds.texture)
                                        .map(|d| d.pixel_format)
                                        .unwrap_or(0);
                                    ds_has_stencil = ds_fmt == PixelFormat::Depth32FloatStencil8 as u16
                                        || ds_fmt == PixelFormat::Stencil8 as u16;
                                    ds_has_combined_stencil = ds_has_stencil;
                                    let stencil_clears = ds_has_stencil
                                        && if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                                            ((rp.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                                                & attachment_flags::STENCIL_LOAD_MASK)
                                                == LoadAction::Clear as u32
                                        } else {
                                            matches!(ds.load_action, LoadAction::Clear)
                                        };
                                    let (va, end) = tok_va(ds.texture);
                                    let ds_t = (ds.texture.id, va, end);
                                    ds_target = Some(ds_t);
                                    if let Some(st_t) = st_target {
                                        ds_st_overlap = ranges_overlap(ds_t, st_t);
                                        depth_ro = !matches!(ds.load_action, LoadAction::Clear)
                                            && (!ds_st_overlap || stencil_ro);
                                        if ds_st_overlap && matches!(ds.load_action, LoadAction::Clear) {
                                            stencil_ro = false;
                                        }
                                    } else {
                                        depth_ro = !matches!(ds.load_action, LoadAction::Clear) && !stencil_clears;
                                    }
                                }
                                let _ = ds_has_stencil;
                                if (depth_ro || stencil_ro)
                                    && let Some(used) = self.pass_use_resources.get(pass_id)
                                {
                                    for &(utok, acc) in used {
                                        if utok.kind != native_metal_schema::ResourceKind::Heap as u16
                                            && (acc & ACCESS_WRITE) != 0
                                        {
                                            if depth_ro && ds_target.is_some_and(|t| overlaps_target(utok, t)) {
                                                depth_ro = false;
                                            }
                                            if stencil_ro && st_target.is_some_and(|t| overlaps_target(utok, t)) {
                                                stencil_ro = false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        PlannedOp::EndPass { .. } => {
                            if pid != 0 {
                                if depth_ro {
                                    set_pass_bool(pass_depth_read_only, pid);
                                }
                                if stencil_ro {
                                    set_pass_bool(pass_stencil_read_only, pid);
                                }
                                if depth_ro && (st_target.is_none() || stencil_ro) {
                                    set_pass_bool(pass_ds_read_only, pid);
                                }
                            }
                            pid = 0;
                            ds_target = None;
                            st_target = None;
                            ds_st_overlap = false;
                            ds_has_combined_stencil = false;
                            depth_ro = false;
                            stencil_ro = false;
                        }
                        PlannedOp::SetDepthStencilState { ds } if pid != 0 && (depth_ro || stencil_ro) => {
                            if ds.depth_write_enable {
                                depth_ro = false;
                                if ds_st_overlap {
                                    stencil_ro = false;
                                }
                            }
                            if ds.stencil_enable
                                && (stencil_word_writes(ds.stencil_front_word, ds.stencil_write_mask)
                                    || stencil_word_writes(ds.stencil_back_word, ds.stencil_back_write_mask))
                            {
                                if st_target.is_some() {
                                    stencil_ro = false;
                                    if ds_st_overlap {
                                        depth_ro = false;
                                    }
                                } else if ds_has_combined_stencil {
                                    depth_ro = false;
                                }
                            }
                        }
                        PlannedOp::SetGraphicsBindless { referenced_resources, .. }
                            if pid != 0 && (depth_ro || stencil_ro) =>
                        {
                            let refs = referenced_resources.of(&self.arenas.resource_refs);
                            for &(rtok, acc) in refs {
                                if (acc & ACCESS_WRITE) != 0 {
                                    if depth_ro && ds_target.is_some_and(|t| overlaps_target(rtok, t)) {
                                        depth_ro = false;
                                    }
                                    if stencil_ro && st_target.is_some_and(|t| overlaps_target(rtok, t)) {
                                        stencil_ro = false;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Pre-scan passes for real self-feedback loops (same pass binds an active color/depth
        // attachment for shader/UBO/vertex read — matching both token ID AND backing GPU VA
        // range so aliased texture views/heaps are caught too, #214). Never blanket-force SYSMEM!
        let pass_flags = &mut scratch.pass_flags;
        let pass_draw_counts = &mut scratch.pass_draw_counts;
        let mut render_pass_count: u32 = 0;
        {
            let mut scan_pid: u32 = 0;
            let mut scan_self_fb = false;
            let mut scan_color_fb = false;
            let mut scan_uav_w = false;
            let mut scan_color_count: usize = 0;
            let mut scan_targets_alias_buf = false;
            // Each entry: (token_id, backing_va_start, backing_va_end)
            let scan_targets = &mut scratch.scan_targets;
            if scratch.scan_seen_dm.len() != 256 {
                scratch.scan_seen_dm.resize(256, (0, 0, 0));
                scratch.scan_seen_gen = 0;
            }
            let scan_seen_dm = &mut scratch.scan_seen_dm;
            let scan_seen_gen = &mut scratch.scan_seen_gen;
            let bump_scan_gen = |dm: &mut Vec<(u64, u32, u32)>, sgen: &mut u32| {
                *sgen = sgen.wrapping_add(1);
                if *sgen == 0 {
                    dm.fill((0, 0, 0));
                    *sgen = 1;
                }
            };
            bump_scan_gen(scan_seen_dm, scan_seen_gen);
            let token_va_and_alias = |tok: NmResourceToken| -> (u64, u64, bool) {
                registry.va_and_alias(tok)
            };
            let token_va_range = |tok: NmResourceToken| -> (u64, u64) {
                match registry {
                    RegistryView::Snap(meta, descs) => meta.lookup_idx(tok).map_or((0, 0), |idx| {
                        let d = &descs[idx as usize];
                        let va = d.gpu_addr.va;
                        (va, va.saturating_add(d.gpu_addr.size_bytes))
                    }),
                    RegistryView::Live(r) => {
                        if let Some(&idx) = res_index_by_id.get(&(tok.id, tok.generation)) {
                            let d = &resources[idx as usize];
                            let va = d.gpu_addr.va;
                            return (va, va.saturating_add(d.gpu_addr.size_bytes));
                        }
                        r.get_live(tok)
                            .map(|m| {
                                let va = m.descriptor.gpu_addr.va;
                                let sz = m.descriptor.gpu_addr.size_bytes;
                                (va, va.saturating_add(sz))
                            })
                            .unwrap_or((0, 0))
                    }
                }
            };
            // Returns (matched_any, matched_color). Direct-mapped 256-slot generation-stamped
            // dedup avoids per-draw FxHashSet insert/clear (evictions simply re-check safely).
            let matches_target_kind = |tok: NmResourceToken,
                                       targets: &[(u64, u64, u64)],
                                       color_count: usize,
                                       dm: &mut [(u64, u32, u32)],
                                       cur_gen: u32|
             -> (bool, bool) {
                if targets.is_empty() {
                    return (false, false);
                }
                let slot = ((tok.id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize;
                let entry = &mut dm[slot];
                if entry.2 == cur_gen && entry.0 == tok.id && entry.1 == tok.generation {
                    return (false, false);
                }
                *entry = (tok.id, tok.generation, cur_gen);
                let (va, end) = token_va_range(tok);
                let mut hit_any = false;
                let mut hit_color = false;
                for (ti, &(tid, tva, tend)) in targets.iter().enumerate() {
                    if tok.id == tid
                        || (va != 0 && end > va && tva != 0 && tend > tva && va < tend && tva < end)
                    {
                        hit_any = true;
                        if ti < color_count {
                            hit_color = true;
                        }
                    }
                }
                (hit_any, hit_color)
            };
            let arenas = &self.arenas;
            for op in &self.ops {
                // Count in the hazard pre-pass, then combine counts only
                // at a successful fusion seam. Keep maximum indirect counts.
                if scan_pid != 0 {
                    let draws = match op {
                        PlannedOp::DrawPrimitivesIndirect { draw_count, .. }
                        | PlannedOp::DrawIndexedPrimitivesIndirect { draw_count, .. } => *draw_count,
                        op if is_draw_op(op) => 1,
                        _ => 0,
                    };
                    if draws != 0 {
                        let idx = scan_pid as usize;
                        if idx >= pass_draw_counts.len() { pass_draw_counts.resize(idx + 1, 0); }
                        pass_draw_counts[idx] = pass_draw_counts[idx].saturating_add(draws);
                    }
                }
                match op {
                    PlannedOp::BeginPass { pass_id, desc, .. } => {
                        render_pass_count = render_pass_count.saturating_add(1);
                        scan_pid = *pass_id;
                        scan_self_fb = false;
                        scan_color_fb = false;
                        scan_uav_w = false;
                        scan_color_count = 0;
                        scan_targets_alias_buf = false;
                        scan_targets.clear();
                        bump_scan_gen(scan_seen_dm, scan_seen_gen);
                        if let Some(rp) = desc.map(|i| &arenas.pass_descs[i as usize]) {
                            for a in &rp.color_attachments {
                                if a.texture.id == 0 {
                                    continue;
                                }
                                let (va, end, alias_b) = token_va_and_alias(a.texture);
                                scan_targets.push((a.texture.id, va, end));
                                if alias_b {
                                    scan_targets_alias_buf = true;
                                }
                                if let Some(rt) = a.resolve_texture {
                                    let (rva, rend, ralias) = token_va_and_alias(rt);
                                    scan_targets.push((rt.id, rva, rend));
                                    if ralias {
                                        scan_targets_alias_buf = true;
                                    }
                                }
                            }
                            scan_color_count = scan_targets.len();
                            if let Some(ds) = rp.depth_stencil_attachment {
                                if !pass_depth_read_only.get(*pass_id as usize).copied().unwrap_or(false) {
                                    let (va, end, alias_b) = token_va_and_alias(ds.texture);
                                    scan_targets.push((ds.texture.id, va, end));
                                    if alias_b {
                                        scan_targets_alias_buf = true;
                                    }
                                }
                                if let Some(rt) = ds.resolve_texture {
                                    let (rva, rend, ralias) = token_va_and_alias(rt);
                                    scan_targets.push((rt.id, rva, rend));
                                    if ralias {
                                        scan_targets_alias_buf = true;
                                    }
                                }
                            }
                            if let Some(st) = pass_separate_stencil_for(&self.pass_separate_stencil, *pass_id) {
                                if !pass_stencil_read_only.get(*pass_id as usize).copied().unwrap_or(false) {
                                    let (va, end, alias_b) = token_va_and_alias(st.texture);
                                    scan_targets.push((st.texture.id, va, end));
                                    if alias_b {
                                        scan_targets_alias_buf = true;
                                    }
                                }
                            }
                            if let Some(srt) = pass_stencil_resolve_for(&self.pass_stencil_resolve, *pass_id) {
                                let (rva, rend, ralias) = token_va_and_alias(srt);
                                scan_targets.push((srt.id, rva, rend));
                                if ralias {
                                    scan_targets_alias_buf = true;
                                }
                            }
                            if let Some(used) = self.pass_use_resources.get(pass_id) {
                                for &(tok, _) in used {
                                    if tok.kind == native_metal_schema::ResourceKind::Heap as u16 {
                                        continue;
                                    }
                                    let (hit_any, hit_color) = matches_target_kind(
                                        tok,
                                        &scan_targets,
                                        scan_color_count,
                                        scan_seen_dm,
                                        *scan_seen_gen,
                                    );
                                    if hit_any {
                                        scan_self_fb = true;
                                        set_pass_flag(pass_flags, *pass_id, PASS_FLAG_SELF_FEEDBACK);
                                    }
                                    if hit_color {
                                        scan_color_fb = true;
                                        set_pass_flag(pass_flags, *pass_id, PASS_FLAG_COLOR_FEEDBACK);
                                    }
                                }
                                if used.iter().any(|&(tok, acc)| {
                                    tok.kind != native_metal_schema::ResourceKind::Heap as u16
                                        && (acc & ACCESS_WRITE) != 0
                                }) {
                                    scan_uav_w = true;
                                    set_pass_flag(pass_flags, *pass_id, PASS_FLAG_UAV_WRITES);
                                }
                            }
                        }
                    }
                    PlannedOp::EndPass { .. } => {
                        scan_pid = 0;
                        scan_self_fb = false;
                        scan_color_fb = false;
                        scan_uav_w = false;
                        scan_color_count = 0;
                        scan_targets_alias_buf = false;
                        scan_targets.clear();
                        bump_scan_gen(scan_seen_dm, scan_seen_gen);
                    }
                    PlannedOp::SetGraphicsBindless {
                        referenced_resources,
                        ..
                    } if scan_pid != 0 => {
                        let referenced_resources = referenced_resources.of(&arenas.resource_refs);
                        if (!scan_self_fb || !scan_color_fb) && !scan_targets.is_empty() {
                            for &(tok, _) in referenced_resources {
                                if !scan_targets_alias_buf
                                    && tok.kind == native_metal_schema::ResourceKind::Buffer as u16
                                {
                                    continue;
                                }
                                let (hit_any, hit_color) = matches_target_kind(
                                    tok,
                                    &scan_targets,
                                    scan_color_count,
                                    scan_seen_dm,
                                    *scan_seen_gen,
                                );
                                if hit_any {
                                    scan_self_fb = true;
                                    set_pass_flag(pass_flags, scan_pid, PASS_FLAG_SELF_FEEDBACK);
                                }
                                if hit_color {
                                    scan_color_fb = true;
                                    set_pass_flag(pass_flags, scan_pid, PASS_FLAG_COLOR_FEEDBACK);
                                }
                                if scan_self_fb && scan_color_fb {
                                    break;
                                }
                            }
                        }
                        if !scan_uav_w
                            && referenced_resources
                                .iter()
                                .any(|&(_, acc)| (acc & ACCESS_WRITE) != 0)
                        {
                            scan_uav_w = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_UAV_WRITES);
                        }
                    }
                    PlannedOp::SetShaderUbo { buffer, .. }
                    | PlannedOp::SetGraphicsConstantsIndirect { buffer, .. }
                        if scan_pid != 0 && scan_targets_alias_buf && (!scan_self_fb || !scan_color_fb) =>
                    {
                        let (hit_any, hit_color) = matches_target_kind(*buffer, &scan_targets, scan_color_count, scan_seen_dm, *scan_seen_gen);
                        if hit_any {
                            scan_self_fb = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_SELF_FEEDBACK);
                        }
                        if hit_color {
                            scan_color_fb = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_COLOR_FEEDBACK);
                        }
                    }
                    PlannedOp::SetVertexBuffers { bindings, .. } if scan_pid != 0 && scan_targets_alias_buf && (!scan_self_fb || !scan_color_fb) => {
                        for b in bindings.of(&arenas.vb_bindings) {
                            let (hit_any, hit_color) = matches_target_kind(b.buffer, &scan_targets, scan_color_count, scan_seen_dm, *scan_seen_gen);
                            if hit_any {
                                scan_self_fb = true;
                                set_pass_flag(pass_flags, scan_pid, PASS_FLAG_SELF_FEEDBACK);
                            }
                            if hit_color {
                                scan_color_fb = true;
                                set_pass_flag(pass_flags, scan_pid, PASS_FLAG_COLOR_FEEDBACK);
                            }
                        }
                    }
                    PlannedOp::DrawIndexedPrimitives { index_buffer, .. } if scan_pid != 0 && scan_targets_alias_buf && (!scan_self_fb || !scan_color_fb) => {
                        let (hit_any, hit_color) = matches_target_kind(*index_buffer, &scan_targets, scan_color_count, scan_seen_dm, *scan_seen_gen);
                        if hit_any {
                            scan_self_fb = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_SELF_FEEDBACK);
                        }
                        if hit_color {
                            scan_color_fb = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_COLOR_FEEDBACK);
                        }
                    }
                    PlannedOp::DrawPrimitivesIndirect {
                        indirect_buffer, ..
                    } if scan_pid != 0 && scan_targets_alias_buf && (!scan_self_fb || !scan_color_fb) => {
                        let (hit_any, hit_color) = matches_target_kind(*indirect_buffer, &scan_targets, scan_color_count, scan_seen_dm, *scan_seen_gen);
                        if hit_any {
                            scan_self_fb = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_SELF_FEEDBACK);
                        }
                        if hit_color {
                            scan_color_fb = true;
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_COLOR_FEEDBACK);
                        }
                    }
                    PlannedOp::DrawIndexedPrimitivesIndirect {
                        index_buffer,
                        indirect_buffer,
                        ..
                    } if scan_pid != 0 && scan_targets_alias_buf && (!scan_self_fb || !scan_color_fb) => {
                        for tok in [*index_buffer, *indirect_buffer] {
                            let (hit_any, hit_color) = matches_target_kind(tok, &scan_targets, scan_color_count, scan_seen_dm, *scan_seen_gen);
                            if hit_any {
                                scan_self_fb = true;
                                set_pass_flag(pass_flags, scan_pid, PASS_FLAG_SELF_FEEDBACK);
                            }
                            if hit_color {
                                scan_color_fb = true;
                                set_pass_flag(pass_flags, scan_pid, PASS_FLAG_COLOR_FEEDBACK);
                            }
                        }
                    }
                    PlannedOp::BindRenderPipeline { pipeline } if scan_pid != 0 => {
                        let fs_flags = match &arenas.render_pipelines[*pipeline as usize] {
                            PlannedRenderPipelineEntry::Inline(idx) => {
                                arenas.inline_render_pipelines[*idx as usize].pso.fs_flags
                            }
                            PlannedRenderPipelineEntry::Cached { prebuilt, .. } => prebuilt.pso.fs_flags,
                        };
                        if ((fs_flags >> 8) & 0xFF) != 0 {
                            set_pass_flag(
                                pass_flags,
                                scan_pid,
                                PASS_FLAG_FB_FETCH_BARRIER | PASS_FLAG_SHADER_FB_FETCH,
                            );
                        }
                    }
                    PlannedOp::ExplicitBarrier { fb_fetch_only, .. } if scan_pid != 0 => {
                        // OPT-NM1: General mid-pass barriers (memoryBarrierWithScope: /
                        // textureBarrier) require SYSMEM CCU flush; FB-fetch-only barriers
                        // ([[color(0..7)]]) can remain in GMEM + IB2 on 1x color passes!
                        if *fb_fetch_only {
                            set_pass_flag(
                                pass_flags,
                                scan_pid,
                                PASS_FLAG_FB_FETCH_BARRIER | PASS_FLAG_EXPLICIT_TEX_BARRIER,
                            );
                        } else {
                            set_pass_flag(pass_flags, scan_pid, PASS_FLAG_MIDPASS_BARRIER);
                        }
                    }
                    _ => {}
                }
            }
        }
        let allow_gmem_batch = (self.batch_flags & batch_flags::ALLOW_GMEM_BINNING) != 0;
        let allow_ubwc_batch = (self.batch_flags & batch_flags::ALLOW_UBWC) != 0;

        // Phase 5A: Legal Intra-CB GMEM Pass Fusion!
        // Fuse immediately consecutive GMEM render passes targeting the identical attachment set,
        // dimensions, and sampleCount when P1 STOREs and P2 LOADs with zero intervening hazards,
        // shader/blit/external reads, or cross-queue events. Inserts exact Metal default state
        // resets at every fusion seam so zero dynamic state leaks from P1 into P2.
        if allow_gmem_batch && render_pass_count >= 2 {
            telemetry.gmem_fused_pass_count = fuse_legal_intra_cb_gmem_passes(
                &mut self.ops,
                &mut self.arenas,
                registry,
                self.chip_id,
                allow_gmem_batch,
                allow_ubwc_batch,
                pass_flags.as_slice(),
                pass_ds_read_only.as_slice(),
                &mut self.pass_use_resources,
                pass_draw_counts,
                &self.pass_visibility,
                &self.pass_separate_stencil,
                &self.pass_stencil_resolve,
                self.max_ib_dwords,
                self.max_ib_bo_refs,
                self.max_ib_relocs,
            );
        }
        let validate_ubwc_usage = |desc: &NmResourceDescriptor, samples: u32| -> Result<(), PlanError> {
            if desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                if let Some(meta) = registry.explicit_ubwc(desc.token.id) {
                    if !allow_ubwc_batch
                        || (desc.visibility.capability_flags
                            & native_metal_schema::visibility_flags::UBWC_APPROVED_BY_BACKEND)
                            == 0
                        || !crate::layout::ubwc_external_scanout_ok(desc)
                        || crate::layout::validate_explicit_ubwc4_surface(desc, samples, meta)
                            .is_none()
                    {
                        note_reject_detail(format!(
                            "ubwc_explicit tok={} allow={} cap=0x{:x} fmt={} {}x{} stride={} sz={} samp={} px={:#x} fl={:#x} fp={} fls={}",
                            desc.token.id,
                            allow_ubwc_batch as u8,
                            desc.visibility.capability_flags,
                            desc.pixel_format,
                            desc.width,
                            desc.height,
                            desc.stride_bytes,
                            desc.gpu_addr.size_bytes,
                            samples,
                            meta.pixel_va,
                            meta.flag_va,
                            meta.flag_pitch,
                            meta.flag_layer_size
                        ));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                } else if !crate::layout::ubwc_eligible(desc, allow_ubwc_batch)
                    || crate::layout::validate_ubwc4_surface(desc, samples).is_none()
                {
                    note_reject_detail(format!(
                        "ubwc_implicit tok={} allow={} cap=0x{:x} fmt={} {}x{} stride={} sz={} va={:#x} samp={}",
                        desc.token.id,
                        allow_ubwc_batch as u8,
                        desc.visibility.capability_flags,
                        desc.pixel_format,
                        desc.width,
                        desc.height,
                        desc.stride_bytes,
                        desc.gpu_addr.size_bytes,
                        desc.gpu_addr.va,
                        samples
                    ));
                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                }
            }
            Ok(())
        };

        let arenas = &self.arenas;
        let pass_visibility = &self.pass_visibility;
        let pass_separate_stencil = &self.pass_separate_stencil;
        let pass_stencil_resolve = &self.pass_stencil_resolve;
        let mut cur_pass_vis_buf_size: u64 = 0;
        let mut large_2m_color_pass_count: u32 = 0;
        // Per-op & per-pass scratch borrowed from `PrepareScratch` (zero per-batch Vec allocs).
        let ext2_relocs = &mut scratch.ext2_relocs;
        let vb_relocs = &mut scratch.vb_relocs;
        let ref_indices = &mut scratch.ref_indices;
        let bound_indices = &mut scratch.bound_indices;
        let att_relocs = &mut scratch.att_relocs;
        let gmem_checks = &mut scratch.gmem_checks;
        let resolve_descs = &mut scratch.resolve_descs;
        let resolve_atts = &mut scratch.resolve_atts;
        let mut last_ib_read: Option<(NmResourceToken, u32)> = None;
        let hoist_att_domains = &mut scratch.hoist_att_domains;
        let hoist_seen = &mut scratch.hoist_seen;
        let hoist_targets = &mut scratch.hoist_targets;
        let pass_read_synced_gen = &mut scratch.pass_read_synced_gen;
        let pass_read_synced_cur_gen = &mut scratch.pass_read_synced_cur_gen;
        let bump_pass_read_synced = |v: &mut Vec<u32>, cur: &mut u32| {
            *cur = cur.wrapping_add(1);
            if *cur == 0 {
                v.fill(0);
                *cur = 1;
            }
        };
        let mark_pass_read_synced = |v: &mut Vec<u32>, cur: u32, ridx: u32| -> bool {
            let i = ridx as usize;
            if i >= v.len() {
                v.resize(i + 1, 0);
            }
            if v[i] == cur {
                false
            } else {
                v[i] = cur;
                true
            }
        };
        bump_pass_read_synced(pass_read_synced_gen, pass_read_synced_cur_gen);
        let mut in_concurrent_compute = false;
        // Indirectly referenced resources can outlive one dispatch. Keep writable
        // image/heap declarations conservatively until the end of the batch.
        let mut declared_cs_writes = 0;
        // The bind owns hazards and relocations. Only carry its image bits to dispatches,
        // independently per table (e.g. Tier-2 binds in slots 2/3 leave slot 0 intact).
        let mut bindless_cs_writes = [0u16; 8];
        let cs_write_flags = |tok: NmResourceToken, mask: u32| {
            // Even a heap-backed or aliasable Buffer carries barrier_hints() bit 0;
            // never misclassify buffer writes as storage-image writes (which would poison
            // NM_DIRTY_IMAGE_WRITE and disable A750 cs_to_cs_buf FastSync on heap/explicit barriers).
            if mask & ACCESS_WRITE == 0 || tok.kind == ResourceKind::Buffer as u16 {
                return 0;
            }
            let hints = registry.barrier_hints(tok);
            if hints & 2 != 0 {
                command_flags::CS_WRITES_IMAGE | command_flags::CS_WRITES_UBWC
            } else if hints & 1 != 0 {
                command_flags::CS_WRITES_IMAGE
            } else {
                0
            }
        };
        let pending_concurrent_compute = &mut scratch.pending_concurrent_compute;
        pending_concurrent_compute.clear();
        let flush_concurrent_compute =
            |hazards: &mut HazardTracker, pending: &mut Vec<(NmResourceToken, u32)>| {
                for (tok, acc) in pending.drain(..) {
                    hazards.push_access_only_view(registry, tok, stage_mask::COMPUTE, acc);
                }
            };
        let emit_compute_barrier_or_defer = |hazards: &mut HazardTracker,
                                             commands: &mut Vec<NmCommandRecord>,
                                             pending: &mut Vec<(NmResourceToken, u32)>,
                                             concurrent: bool,
                                             pass_id: u32,
                                             unsplittable: bool,
                                             tok: NmResourceToken,
                                             stg: u32,
                                             acc: u32| {
            if !concurrent {
                emit_barrier_if_needed(hazards, commands, pass_id, unsplittable, tok, stg, acc);
                return;
            }
            if let Some(req) = hazards.sync_prior_access_view(registry, tok, stg, acc) {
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
                let res_hints = compute_barrier_res_hints(registry, tok);
                let new_src = u64::from(req.src_stages);
                let new_dst = u64::from(req.dst_stages);
                let mut merged_prev = false;
                if let Some(prev) = commands.last_mut() {
                    if prev.opcode == CommandOpcode::Barrier as u16
                        && prev.pass_id == pass_id
                        && prev.inline_args[0] != 0
                        && prev.inline_args[1] != 0
                        && new_src != 0
                        && new_dst != 0
                        && can_merge_barrier_stages(prev.inline_args[0], prev.inline_args[1], new_src, new_dst)
                    {
                        prev.flags |= flg;
                        prev.inline_args[0] |= new_src;
                        prev.inline_args[1] |= new_dst;
                        prev.inline_args[2] = merge_barrier_res_hints(prev.inline_args[2], res_hints);
                        merged_prev = true;
                    }
                }
                if !merged_prev {
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::Barrier as u16,
                        flags: flg,
                        pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [new_src, new_dst, res_hints, 0, 0],
                    });
                }
            }
            if let Some(existing) = pending.iter_mut().find(|(t, _)| *t == tok) {
                existing.1 |= acc;
            } else {
                pending.push((tok, acc));
            }
        };
        let mut ubwc_flags_initialized: Vec<u64> = Vec::new();
        let ensure_ubwc_flag_init =
            |tok: NmResourceToken,
             full_surface_clear_covers: bool,
             full_surface_write_covers: bool,
             hazards: &mut HazardTracker,
             commands: &mut Vec<NmCommandRecord>,
             resources: &mut ResourceTable<'_>,
             res_index_by_id: &mut crate::FxHashMap<(u64, u32), u32>,
             relocs: &mut RelocSink<'_>,
             ubwc_inited: &mut Vec<u64>|
             -> Result<bool, PlanError> {
                if tok.id == 0 || !registry.has_pending_ubwc_flag_inits() {
                    return Ok(false);
                }
                let Some(tgt) = registry.ubwc_flag_init_target(tok.id) else {
                    return Ok(false);
                };
                if ubwc_inited.contains(&tgt.owner_token.id) {
                    return Ok(false);
                }
                ubwc_inited.push(tgt.owner_token.id);
                if tgt.flag_va == 0 {
                    // Non-UBWC lazy GPU zero-init (TILE6_3 / LINEAR pooled Private/NO_CPU_MAP BOs):
                    // 0-command fast path when a single-mip/single-slice surface starts with a
                    // full-surface RenderPass LoadAction::Clear or full-surface blit overwrite.
                    if tgt.full_write_skips_zero
                        && (full_surface_clear_covers || full_surface_write_covers)
                        && tgt.owner_token == tok
                    {
                        return Ok(false);
                    }
                } else if full_surface_clear_covers && tgt.owner_token == tok {
                    // Fast path (0 extra GPU commands): a full-surface, UBWC-block-aligned RenderPass
                    // LoadAction::Clear on the owner itself overwrites every UBWC flag byte & pixel.
                    return Ok(false);
                }
                let owner_key = (tgt.owner_token.id, tgt.owner_token.generation);
                let owner_idx = if let Some(&i) =
                    snap_index_opt.unwrap_or(res_index_by_id).get(&owner_key)
                {
                    i
                } else {
                    ensure_res_miss(
                        registry_opt,
                        tgt.owner_token,
                        owner_key,
                        resources,
                        res_index_by_id,
                    )?
                };
                let owner_desc = resources[owner_idx as usize];
                let mut emitted_any = false;
                if tgt.flag_va != 0 && tgt.flag_bytes > 0 {
                    let flag_off = tgt.flag_va.saturating_sub(owner_desc.gpu_addr.va);
                    if flag_off
                        .checked_add(tgt.flag_bytes)
                        .is_none_or(|end| end > owner_desc.gpu_addr.size_bytes)
                    {
                        return Ok(false);
                    }
                    emit_barrier_if_needed(
                        hazards,
                        commands,
                        0,
                        false,
                        tgt.owner_token,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let fill_cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitFillBuffer as u16,
                        flags: command_flags::SAFE_SPLIT_POINT,
                        pass_id: 0,
                        resource_start: owner_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            tgt.flag_va,
                            tgt.flag_bytes,
                            u64::from(crate::layout::ADRENO740_UBWC_UNCOMPRESSED_U32),
                            0,
                            0,
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: fill_cmd_idx,
                        resource_index: owner_idx,
                        offset_in_resource: flag_off,
                        expected_va: tgt.flag_va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                    emitted_any = true;
                }
                if tgt.can_clear_color && !full_surface_write_covers {
                    emit_barrier_if_needed(
                        hazards,
                        commands,
                        0,
                        false,
                        tgt.owner_token,
                        stage_mask::BLIT,
                        ACCESS_READ | ACCESS_WRITE,
                    );
                    let clr_cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitClearTexture as u16,
                        flags: command_flags::SAFE_SPLIT_POINT,
                        pass_id: 0,
                        resource_start: owner_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            owner_desc.gpu_addr.va,
                            u64::from(owner_desc.width) | (u64::from(owner_desc.height) << 32),
                            u64::from(owner_desc.stride_bytes)
                                | (u64::from(owner_desc.pixel_format) << 32)
                                | (u64::from(owner_desc.layout) << 48),
                            0,
                            0,
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: clr_cmd_idx,
                        resource_index: owner_idx,
                        offset_in_resource: 0,
                        expected_va: owner_desc.gpu_addr.va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                    emitted_any = true;
                } else if tgt.zero_va != 0
                    && tgt.zero_bytes > 0
                    && !(tgt.full_write_skips_zero
                        && full_surface_write_covers
                        && tgt.owner_token == tok)
                {
                    let zero_off = tgt.zero_va.saturating_sub(owner_desc.gpu_addr.va);
                    if zero_off
                        .checked_add(tgt.zero_bytes)
                        .is_some_and(|end| end <= owner_desc.gpu_addr.size_bytes)
                    {
                        // When flag_va == 0, record BLIT WRITE so subsequent draws/compute/blits
                        // emit a BLIT -> dst barrier; when flag_va != 0, hazards already recorded
                        // BLIT WRITE and [flag_va..pixel_va) vs [zero_va..end) are disjoint so
                        // emitter.cpp `next_is_pure_a2d_fill` coalesces both A2D fills cleanly.
                        if !emitted_any {
                            emit_barrier_if_needed(
                                hazards,
                                commands,
                                0,
                                false,
                                tgt.owner_token,
                                stage_mask::BLIT,
                                ACCESS_WRITE,
                            );
                        }
                        let zcmd_idx = commands.len() as u32;
                        commands.push(NmCommandRecord {
                            opcode: CommandOpcode::BlitFillBuffer as u16,
                            flags: command_flags::SAFE_SPLIT_POINT,
                            pass_id: 0,
                            resource_start: owner_idx,
                            resource_count: 1,
                            payload_offset: 0,
                            payload_bytes: 0,
                            inline_args: [tgt.zero_va, tgt.zero_bytes, 0, 0, 0],
                        });
                        relocs.push(NmRelocEntry {
                            command_index: zcmd_idx,
                            resource_index: owner_idx,
                            offset_in_resource: zero_off,
                            expected_va: tgt.zero_va,
                            access_flags: ACCESS_WRITE,
                            reserved: 0,
                        });
                        emitted_any = true;
                    }
                }
                Ok(emitted_any)
            };

        for (op_idx, &op) in self.ops.iter().enumerate() {
            if in_concurrent_compute
                && !matches!(
                    op,
                    PlannedOp::SetComputeConcurrent { .. }
                        | PlannedOp::BindComputePipeline { .. }
                        | PlannedOp::SetComputeBindless { .. }
                        | PlannedOp::DispatchCompute { .. }
                        | PlannedOp::DispatchComputeIndirect { .. }
                        | PlannedOp::UseResource { .. }
                        | PlannedOp::ExplicitBarrier { .. }
                        | PlannedOp::FenceSync { .. }
                        | PlannedOp::SetShaderUbo { .. }
                        | PlannedOp::WriteTimestamp { .. }
                )
            {
                flush_concurrent_compute(hazards, pending_concurrent_compute);
                in_concurrent_compute = false;
            }
            if !matches!(op, PlannedOp::DrawIndexedPrimitives { .. }) {
                last_ib_read = None;
            }
            let base_flags = if cur_pass_unsplittable {
                command_flags::IN_UNSPLITTABLE_PASS
            } else {
                command_flags::SAFE_SPLIT_POINT
            };

            match op {
                PlannedOp::BeginPass {
                    pass_id,
                    unsplittable,
                    desc,
                    array_len,
                } => {
                    bindless_cs_writes.fill(0);
                    cur_pass_id = pass_id;
                    cur_pass_unsplittable = unsplittable;
                    cur_pass_desc = desc;
                    cur_pass_first_cmd = commands.len();
                    cur_pass_vis_buf_size = 0;
                    bump_pass_read_synced(pass_read_synced_gen, pass_read_synced_cur_gen);
                    let vis_entry = pass_visibility_for(pass_visibility, pass_id);
                    let sep_stencil_entry = pass_separate_stencil_for(pass_separate_stencil, pass_id);
                    let stencil_resolve_entry = pass_stencil_resolve_for(pass_stencil_resolve, pass_id);
                    let mut pay_off = 0u32;
                    let mut pay_len = 0u32;
                    att_relocs.clear();
                    let mut vis_buf_va = 0u64;
                    let mut vis_buf_size = 0u64;
                    let mut vis_flag_bit = 0u64;
                    let mut vis_reloc: Option<(u32, u64, u32)> = None;
                    if let Some(rp) = desc.map(|i| &arenas.pass_descs[i as usize]) {
                        let mut pl = NmRenderPassBeginPayload {
                            color_count: rp.color_attachments.len() as u32,
                            has_depth_stencil: u32::from(rp.depth_stencil_attachment.is_some()),
                            render_width: rp.render_width,
                            render_height: rp.render_height,
                            sample_count: rp.sample_count.max(1),
                            render_mode: rp.render_mode as u32,
                            stencil_clear_value: rp.stencil_clear_value
                                & native_metal_schema::rp_stencil_flags::STENCIL_CLEAR_VALUE_MASK,
                            reserved: array_len,
                            ..NmRenderPassBeginPayload::default()
                        };
                        gmem_checks.clear();
                        resolve_descs.clear();
                        resolve_atts.clear();
                        let samples = rp.sample_count.max(1);
                        if !matches!(samples, 1 | 2 | 4) {
                            note_reject_detail(format!("pass {}: unsupported samples={}", pass_id, samples));
                            return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                        }
                        // Determine whether depth/separate-stencil attachments are strictly read-only
                        // in this pass (never cleared, never depth/stencil-written, never stored back
                        // to memory, never shader-written). When strictly read-only, record ACCESS_READ
                        // (not ACCESS_WRITE) and include them in pre-pass hoisting so shader reads of
                        // a read-only depth/stencil attachment never trigger false-positive mid-pass
                        // barriers or disable cross-pass HW LRZ.
                        let ds_read_only_for_hazards = rp.depth_stencil_attachment.is_some_and(|ds| {
                            if !pass_depth_read_only.get(pass_id as usize).copied().unwrap_or(false) {
                                return false;
                            }
                            if matches!(ds.store_action, StoreAction::Store) {
                                return false;
                            }
                            if sep_stencil_entry.is_none()
                                && registry.get_descriptor(ds.texture).is_ok_and(|d| {
                                    d.pixel_format == PixelFormat::Stencil8 as u16
                                        || d.pixel_format
                                            == PixelFormat::Depth32FloatStencil8 as u16
                                })
                            {
                                use native_metal_schema::attachment_flags;
                                let s_store = if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                                    (rp.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                                        & attachment_flags::STENCIL_STORE_MASK
                                } else {
                                    ds.store_action as u32
                                };
                                if s_store == StoreAction::Store as u32 {
                                    return false;
                                }
                            }
                            true
                        });
                        let st_read_only_for_hazards = sep_stencil_entry.is_some_and(|st| {
                            if !pass_stencil_read_only.get(pass_id as usize).copied().unwrap_or(false) {
                                return false;
                            }
                            use native_metal_schema::attachment_flags;
                            let s_store = if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                                (rp.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                                    & attachment_flags::STENCIL_STORE_MASK
                            } else {
                                st.store_action as u32
                            };
                            s_store != StoreAction::Store as u32
                        });
                        // v417: Lazy GPU-timeline UBWC flag-plane (+ optional color) initialization
                        // for newly allocated aliased MTLHeap UBWC_4 textures before BeginRenderPass.
                        // Runs before `if !hazards.is_empty()` so any emitted pre-pass blit seeds
                        // `hazards` and automatically triggers the pre-pass hoist barrier below.
                        if registry.has_pending_ubwc_flag_inits() {
                            for att in &rp.color_attachments {
                                if att.texture.id != 0 {
                                    let (full_clear_fast, full_write_covers) =
                                        if let Ok(rdesc) = registry.get_descriptor(att.texture) {
                                            let rw = if rp.render_width != 0 {
                                                rp.render_width
                                            } else {
                                                rdesc.width
                                            };
                                            let rh = if rp.render_height != 0 {
                                                rp.render_height
                                            } else {
                                                rdesc.height
                                            };
                                            let is_aliased_ubwc = rdesc.layout
                                                == native_metal_schema::ImageLayout::Ubwc4 as u16
                                                && (rdesc.visibility.capability_flags
                                                    & native_metal_schema::visibility_flags::ALIASED_IN_HEAP)
                                                    != 0;
                                            let will_clear = att.load_action == LoadAction::Clear
                                                || (samples == 1
                                                    && is_aliased_ubwc
                                                    && att.load_action == LoadAction::DontCare);
                                            let full_rect = rw == rdesc.width && rh == rdesc.height;
                                            let block_aligned = full_rect
                                                && crate::layout::compute_ubwc4_layout(
                                                    rdesc.width,
                                                    rdesc.height,
                                                    rdesc.pixel_format,
                                                    samples,
                                                    1,
                                                    1,
                                                )
                                                .is_some_and(|u| {
                                                    u.block_width > 0
                                                        && u.block_height > 0
                                                        && (rdesc.width % u.block_width) == 0
                                                        && (rdesc.height % u.block_height) == 0
                                                });
                                            (
                                                samples == 1
                                                    && will_clear
                                                    && block_aligned
                                                    && registry.explicit_ubwc(rdesc.token.id).is_none(),
                                                samples == 1 && will_clear && full_rect,
                                            )
                                        } else {
                                            (false, false)
                                        };
                                    ensure_ubwc_flag_init(
                                        att.texture,
                                        full_clear_fast,
                                        full_write_covers,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                                if let Some(res_tok) = att.resolve_texture {
                                    if res_tok.id != 0 {
                                        ensure_ubwc_flag_init(
                                            res_tok,
                                            false,
                                            false,
                                            hazards,
                                            &mut commands,
                                            &mut resources,
                                            res_index_by_id,
                                            &mut relocs,
                                            &mut ubwc_flags_initialized,
                                        )?;
                                    }
                                }
                            }
                            if let Some(ds) = rp.depth_stencil_attachment {
                                if ds.texture.id != 0 {
                                    let (full_clear_fast, full_write_covers) =
                                        if let Ok(rdesc) = registry.get_descriptor(ds.texture) {
                                            let is_s8_only = rdesc.pixel_format
                                                == native_metal_schema::PixelFormat::Stencil8 as u16;
                                            let rw = if rp.render_width != 0 {
                                                rp.render_width
                                            } else {
                                                rdesc.width
                                            };
                                            let rh = if rp.render_height != 0 {
                                                rp.render_height
                                            } else {
                                                rdesc.height
                                            };
                                            let is_aliased_ubwc = rdesc.layout
                                                == native_metal_schema::ImageLayout::Ubwc4 as u16
                                                && (rdesc.visibility.capability_flags
                                                    & native_metal_schema::visibility_flags::ALIASED_IN_HEAP)
                                                    != 0;
                                            let is_d32s8_combined = rdesc.pixel_format
                                                == native_metal_schema::PixelFormat::Depth32FloatStencil8 as u16
                                                && sep_stencil_entry.is_none();
                                            let s_load = if (rp.stencil_flags & native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                                                (rp.stencil_flags >> native_metal_schema::attachment_flags::STENCIL_LOAD_SHIFT)
                                                    & native_metal_schema::attachment_flags::STENCIL_LOAD_MASK
                                            } else {
                                                (ds.load_action as u32) & native_metal_schema::attachment_flags::STENCIL_LOAD_MASK
                                            };
                                            let stencil_will_clear = !is_d32s8_combined
                                                || s_load == LoadAction::Clear as u32
                                                || (samples == 1
                                                    && is_aliased_ubwc
                                                    && s_load == LoadAction::DontCare as u32);
                                            let will_clear = !is_s8_only
                                                && stencil_will_clear
                                                && (ds.load_action == LoadAction::Clear
                                                    || (samples == 1
                                                        && is_aliased_ubwc
                                                        && ds.load_action == LoadAction::DontCare));
                                            let full_rect = rw == rdesc.width && rh == rdesc.height;
                                            let block_aligned = full_rect
                                                && crate::layout::compute_ubwc4_layout(
                                                    rdesc.width,
                                                    rdesc.height,
                                                    rdesc.pixel_format,
                                                    samples,
                                                    1,
                                                    1,
                                                )
                                                .is_some_and(|u| {
                                                    u.block_width > 0
                                                        && u.block_height > 0
                                                        && (rdesc.width % u.block_width) == 0
                                                        && (rdesc.height % u.block_height) == 0
                                                });
                                            let ds_has_ubwc_slice = (rp.stencil_flags
                                                & native_metal_schema::attachment_flags::HAS_UBWC_SLICE)
                                                != 0;
                                            (
                                                samples == 1
                                                    && will_clear
                                                    && block_aligned
                                                    && !ds_has_ubwc_slice
                                                    && registry.explicit_ubwc(rdesc.token.id).is_none(),
                                                samples == 1 && will_clear && full_rect,
                                            )
                                        } else {
                                            (false, false)
                                        };
                                    ensure_ubwc_flag_init(
                                        ds.texture,
                                        full_clear_fast,
                                        full_write_covers,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                                if let Some(res_tok) = ds.resolve_texture {
                                    if res_tok.id != 0 {
                                        ensure_ubwc_flag_init(
                                            res_tok,
                                            false,
                                            false,
                                            hazards,
                                            &mut commands,
                                            &mut resources,
                                            res_index_by_id,
                                            &mut relocs,
                                            &mut ubwc_flags_initialized,
                                        )?;
                                    }
                                }
                            }
                            if let Some(st) = sep_stencil_entry {
                                if st.texture.id != 0 {
                                    ensure_ubwc_flag_init(
                                        st.texture,
                                        false,
                                        false,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                            }
                            if let Some(sr_tok) = stencil_resolve_entry {
                                if sr_tok.id != 0 {
                                    ensure_ubwc_flag_init(
                                        sr_tok,
                                        false,
                                        false,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                            }
                            if let Some(used) = self.pass_use_resources.get(&pass_id) {
                                for &(utok, _) in used {
                                    ensure_ubwc_flag_init(
                                        utok,
                                        false,
                                        false,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                            }
                            for inner in &self.ops[op_idx + 1..] {
                                match inner {
                                    PlannedOp::EndPass { .. } | PlannedOp::BeginPass { .. } => {
                                        break;
                                    }
                                    PlannedOp::SetGraphicsBindless {
                                        referenced_resources,
                                        ..
                                    } => {
                                        for &(tok, _) in
                                            referenced_resources.of(&arenas.resource_refs)
                                        {
                                            ensure_ubwc_flag_init(
                                                tok,
                                                false,
                                                false,
                                                hazards,
                                                &mut commands,
                                                &mut resources,
                                                res_index_by_id,
                                                &mut relocs,
                                                &mut ubwc_flags_initialized,
                                            )?;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        // Deduplicated 2-pass pre-pass hazard hoisting:
                        // Scan `pass_use_resources` + this pass's ops ONCE, deduplicating by
                        // token (accumulating read_stages and write_stages separately so
                        // coalesced_dst is bit-for-bit identical to the un-deduplicated scan),
                        // then filter against precomputed pass-attachment AliasDomains ONCE,
                        // and run `peek_prior_access` + optional `sync_prior_access` only over
                        // the compact unique token list. When `hazards` has no prior accesses
                        // (first pass or immediately after an explicit barrier), skip completely!
                        if !hazards.is_empty() {
                            hoist_att_domains.clear();
                            for att in &rp.color_attachments {
                                if att.texture.id != 0 {
                                    hoist_att_domains.push((att.texture, registry.alias_domain(att.texture)));
                                }
                                if let Some(res_tok) = att.resolve_texture {
                                    if res_tok.id != 0 {
                                        hoist_att_domains.push((res_tok, registry.alias_domain(res_tok)));
                                    }
                                }
                            }
                            if let Some(ds) = &rp.depth_stencil_attachment {
                                if ds.texture.id != 0 && !ds_read_only_for_hazards {
                                    hoist_att_domains.push((ds.texture, registry.alias_domain(ds.texture)));
                                }
                                if let Some(res_tok) = ds.resolve_texture {
                                    if res_tok.id != 0 {
                                        hoist_att_domains.push((res_tok, registry.alias_domain(res_tok)));
                                    }
                                }
                            }
                            if let Some(st) = sep_stencil_entry {
                                if st.texture.id != 0 && !st_read_only_for_hazards {
                                    hoist_att_domains.push((st.texture, registry.alias_domain(st.texture)));
                                }
                            }
                            if let Some(sr_tok) = stencil_resolve_entry {
                                if sr_tok.id != 0 {
                                    hoist_att_domains.push((sr_tok, registry.alias_domain(sr_tok)));
                                }
                            }
                            if let Some((vis_tok, _)) = vis_entry {
                                if vis_tok.id != 0 {
                                    hoist_att_domains.push((vis_tok, registry.alias_domain(vis_tok)));
                                }
                            }
                            if !hoist_seen.is_empty() {
                                hoist_seen.clear();
                            }
                            hoist_targets.clear();
                            let mut last_hoist: ((u64, u32, u16, u16), usize) = ((0, 0, 0, 0), 0);
                            let mut add_hoist = |tok: NmResourceToken, stg: u32, acc: u32| {
                                let r_stg = if (acc & (ACCESS_READ | ACCESS_EXEC)) != 0 { stg } else { 0 };
                                let w_stg = if (acc & ACCESS_WRITE) != 0 { stg } else { 0 };
                                if r_stg == 0 && w_stg == 0 {
                                    return;
                                }
                                let key = (tok.id, tok.generation, tok.kind, tok.flags);
                                if key.0 != 0 && last_hoist.0 == key {
                                    let entry = &mut hoist_targets[last_hoist.1];
                                    entry.1 |= r_stg;
                                    entry.2 |= w_stg;
                                    return;
                                }
                                let idx = if let Some(&i) = hoist_seen.get(&key) {
                                    let entry = &mut hoist_targets[i];
                                    entry.1 |= r_stg;
                                    entry.2 |= w_stg;
                                    i
                                } else {
                                    let i = hoist_targets.len();
                                    hoist_seen.insert(key, i);
                                    hoist_targets.push((tok, r_stg, w_stg));
                                    i
                                };
                                last_hoist = (key, idx);
                            };
                            if ds_read_only_for_hazards {
                                if let Some(ds) = &rp.depth_stencil_attachment {
                                    if ds.texture.id != 0 {
                                        add_hoist(ds.texture, stage_mask::DEPTH_STENCIL, ACCESS_READ);
                                    }
                                }
                            }
                            if st_read_only_for_hazards {
                                if let Some(st) = sep_stencil_entry {
                                    if st.texture.id != 0 {
                                        add_hoist(st.texture, stage_mask::DEPTH_STENCIL, ACCESS_READ);
                                    }
                                }
                            }
                            if let Some(used) = self.pass_use_resources.get(&pass_id) {
                                for &(utok, uacc) in used {
                                    let (acc, stg) = decode_use_resource_stages(uacc);
                                    add_hoist(utok, stg, acc);
                                }
                            }
                            let mut last_hoist_ib: Option<NmResourceToken> = None;
                            for inner in &self.ops[op_idx + 1..] {
                                match inner {
                                    PlannedOp::EndPass { .. }
                                    | PlannedOp::BeginPass { .. } => {
                                        break;
                                    }
                                    PlannedOp::SetVertexBuffers { bindings, .. } => {
                                        for b in bindings.of(&arenas.vb_bindings) {
                                            add_hoist(b.buffer, stage_mask::VERTEX, ACCESS_READ);
                                        }
                                    }
                                    PlannedOp::SetGraphicsBindless {
                                        slot,
                                        pool,
                                        referenced_resources,
                                        ..
                                    } => {
                                        let bl_stage = if *slot == 1 {
                                            stage_mask::FRAGMENT
                                        } else {
                                            stage_mask::VERTEX | stage_mask::FRAGMENT
                                        };
                                        add_hoist(*pool, bl_stage, ACCESS_READ);
                                        for &(tok, acc) in referenced_resources.of(&arenas.resource_refs) {
                                            add_hoist(tok, bl_stage, acc);
                                        }
                                    }
                                    PlannedOp::SetShaderUbo { stage, buffer, .. } => {
                                        let ubo_stage = match *stage {
                                            0 => stage_mask::VERTEX,
                                            4 => stage_mask::FRAGMENT,
                                            5 => stage_mask::COMPUTE,
                                            _ => stage_mask::ALL_COMMANDS,
                                        };
                                        add_hoist(*buffer, ubo_stage, ACCESS_READ);
                                    }
                                    PlannedOp::SetGraphicsConstantsIndirect { buffer, .. } => {
                                        // CP_LOAD_STATE6 SS6_INDIRECT reads constants via CP/HLSQ
                                        // from DDR (bypassing dirty L2 UCHE writes).
                                        add_hoist(*buffer, stage_mask::ALL_COMMANDS, ACCESS_READ);
                                    }
                                    PlannedOp::DrawIndexedPrimitives { index_buffer, .. } => {
                                        if last_hoist_ib != Some(*index_buffer) {
                                            last_hoist_ib = Some(*index_buffer);
                                            add_hoist(*index_buffer, stage_mask::VERTEX, ACCESS_READ);
                                        }
                                    }
                                    PlannedOp::DrawPrimitivesIndirect { indirect_buffer, .. } => {
                                        // CP_DRAW_INDIRECT_MULTI reads indirect_buffer via CP PFP/ME
                                        // directly from DDR (bypassing L2 UCHE), matching Mesa
                                        // TU_ACCESS_SYSMEM_READ and DispatchComputeIndirect!
                                        add_hoist(*indirect_buffer, stage_mask::ALL_COMMANDS, ACCESS_READ);
                                    }
                                    PlannedOp::DrawIndexedPrimitivesIndirect {
                                        index_buffer,
                                        indirect_buffer,
                                        ..
                                    } => {
                                        add_hoist(*index_buffer, stage_mask::VERTEX, ACCESS_READ);
                                        add_hoist(*indirect_buffer, stage_mask::ALL_COMMANDS, ACCESS_READ);
                                    }
                                    _ => {}
                                }
                            }
                            if !hoist_att_domains.is_empty() {
                                hoist_targets.retain(|&(tok, _, _)| {
                                    let tok_dom = registry.alias_domain(tok);
                                    !hoist_att_domains.iter().any(|&(att_tok, att_dom)| {
                                        registry.alias_domains_overlap(att_tok, att_dom, tok, tok_dom)
                                    })
                                });
                            }
                            let mut coalesced_src = 0u32;
                            let mut coalesced_dst = 0u32;
                            let mut coalesced_flush = false;
                            let mut coalesced_inv = false;
                            let mut coalesced_hints: Option<u64> = None;
                            // Compact in-place so `sync_prior_access` ONLY runs on targets that
                            // actually returned a prior hazard in `peek_prior_access`.
                            let mut matched_len = 0usize;
                            for i in 0..hoist_targets.len() {
                                let (tok, r_stg, w_stg) = hoist_targets[i];
                                let mut hit = false;
                                if r_stg != 0 && r_stg == w_stg {
                                    if let Some(req) = hazards.peek_prior_access_view(
                                        registry,
                                        tok,
                                        r_stg,
                                        ACCESS_READ | ACCESS_WRITE,
                                    ) {
                                        coalesced_src |= req.src_stages;
                                        coalesced_dst |= req.dst_stages;
                                        coalesced_flush |= req.flush_gpu_writes;
                                        coalesced_inv |= req.invalidate_gpu_reads;
                                        hit = true;
                                    }
                                } else {
                                    if r_stg != 0 {
                                        if let Some(req) = hazards.peek_prior_access_view(
                                            registry,
                                            tok,
                                            r_stg,
                                            ACCESS_READ,
                                        ) {
                                            coalesced_src |= req.src_stages;
                                            coalesced_dst |= req.dst_stages;
                                            coalesced_flush |= req.flush_gpu_writes;
                                            coalesced_inv |= req.invalidate_gpu_reads;
                                            hit = true;
                                        }
                                    }
                                    if w_stg != 0 {
                                        if let Some(req) = hazards.peek_prior_access_view(
                                            registry,
                                            tok,
                                            w_stg,
                                            ACCESS_WRITE,
                                        ) {
                                            coalesced_src |= req.src_stages;
                                            coalesced_dst |= req.dst_stages;
                                            coalesced_flush |= req.flush_gpu_writes;
                                            coalesced_inv |= req.invalidate_gpu_reads;
                                            hit = true;
                                        }
                                    }
                                }
                                if hit {
                                    let rh = compute_barrier_res_hints(registry, tok);
                                    coalesced_hints = Some(match coalesced_hints {
                                        Some(prev) => merge_barrier_res_hints(prev, rh),
                                        None => rh,
                                    });
                                    hoist_targets[matched_len] = (tok, r_stg, w_stg);
                                    matched_len += 1;
                                }
                            }
                            if coalesced_src != 0 {
                                for &(tok, r_stg, w_stg) in &hoist_targets[..matched_len] {
                                    if r_stg != 0 && r_stg == w_stg {
                                        let _ = hazards.sync_prior_access_view(
                                            registry,
                                            tok,
                                            r_stg,
                                            ACCESS_READ | ACCESS_WRITE,
                                        );
                                    } else {
                                        if r_stg != 0 {
                                            let _ = hazards.sync_prior_access_view(
                                                registry,
                                                tok,
                                                r_stg,
                                                ACCESS_READ,
                                            );
                                        }
                                        if w_stg != 0 {
                                            let _ = hazards.sync_prior_access_view(
                                                registry,
                                                tok,
                                                w_stg,
                                                ACCESS_WRITE,
                                            );
                                        }
                                    }
                                }
                                let mut flg = command_flags::SAFE_SPLIT_POINT;
                                if coalesced_flush {
                                    flg |= command_flags::REQUIRES_CACHE_FLUSH;
                                }
                                if coalesced_inv {
                                    flg |= command_flags::REQUIRES_CACHE_INVALIDATE;
                                }
                                commands.push(NmCommandRecord {
                                    opcode: CommandOpcode::Barrier as u16,
                                    flags: flg,
                                    pass_id: 0,
                                    resource_start: 0,
                                    resource_count: 0,
                                    payload_offset: 0,
                                    payload_bytes: 0,
                                    inline_args: [
                                        u64::from(coalesced_src),
                                        u64::from(coalesced_dst),
                                        coalesced_hints.unwrap_or(0),
                                        0,
                                        0,
                                    ],
                                });
                            }
                        }
                        if let Some(used) = self.pass_use_resources.get(&pass_id) {
                            for &(utok, uacc) in used {
                                let (acc, stg) = decode_use_resource_stages(uacc);
                                emit_barrier_if_needed(
                                    hazards,
                                    &mut commands,
                                    0,
                                    false,
                                    utok,
                                    stg,
                                    acc,
                                );
                            }
                        }
                        for (i, att) in rp.color_attachments.iter().enumerate() {
                            if att.texture.id == 0 {
                                // Sparse unused MRT slot (e.g. MRT0 unused, MRT1 active).
                                pl.colors[i] = NmRenderPassAttachmentDesc::default();
                                continue;
                            }
                            let ridx = ensure_res(att.texture, &mut resources, res_index_by_id)?;
                            let rdesc = resources[ridx as usize];
                            validate_ubwc_usage(&rdesc, samples)?;
                            emit_barrier_if_needed(
                                hazards,
                                &mut commands,
                                0,
                                false,
                                att.texture,
                                stage_mask::COLOR_OUTPUT,
                                ACCESS_READ | ACCESS_WRITE,
                            );
                            let mut att_eff = *att;
                            let is_small_aliased_t63 = rdesc.layout
                                == native_metal_schema::ImageLayout::Tiled6_3 as u16
                                && (u64::from(rdesc.width) * u64::from(rdesc.height)) < 32768;
                            if samples == 1
                                && (rdesc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                                    || is_small_aliased_t63)
                                && (rdesc.visibility.capability_flags
                                    & native_metal_schema::visibility_flags::ALIASED_IN_HEAP)
                                    != 0
                                && att_eff.load_action == LoadAction::DontCare
                            {
                                // v134/v456: Promote DontCare -> fast-clear(0) on aliased MTLHeap
                                // UBWC_4 and small (<32K px) TILE6_3 RTs so GPU A2D/GMEM fast-clear
                                // resets UBWC flags and prevents stale aliased UI pill pixels.
                                att_eff.load_action = LoadAction::Clear;
                                att_eff.clear_value = [0; 4];
                            }
                            let wants_resolve = matches!(
                                att_eff.store_action,
                                StoreAction::MultisampleResolve
                                    | StoreAction::StoreAndMultisampleResolve
                            );
                            let color_explicit_ubwc = if rdesc.layout
                                == native_metal_schema::ImageLayout::Ubwc4 as u16
                            {
                                registry.explicit_ubwc(rdesc.token.id)
                            } else {
                                None
                            };
                            gmem_checks.push(PassGmemAttachment::color(
                                &rdesc,
                                &att_eff,
                                color_explicit_ubwc,
                            ));
                            let mut att_flags = 0u32;
                            if wants_resolve {
                                if samples <= 1 {
                                    note_reject_detail(format!("pass {}: color resolve with samples={}", pass_id, samples));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                let Some(res_tok) = att.resolve_texture else {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                };
                                if res_tok == att.texture {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                }
                                let res_idx =
                                    ensure_res(res_tok, &mut resources, res_index_by_id)?;
                                let res_desc = resources[res_idx as usize];
                                // C1-P2: verify resolve target pixel format matches MSAA source.
                                if res_desc.pixel_format != rdesc.pixel_format {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                }
                                validate_ubwc_usage(&res_desc, 1)?;
                                emit_barrier_if_needed(
                                    hazards,
                                    &mut commands,
                                    0,
                                    false,
                                    res_tok,
                                    stage_mask::COLOR_OUTPUT,
                                    ACCESS_WRITE,
                                );
                                att_flags |= native_metal_schema::attachment_flags::HAS_RESOLVE_TARGET;
                                let res_explicit_ubwc = if res_desc.layout
                                    == native_metal_schema::ImageLayout::Ubwc4 as u16
                                {
                                    registry.explicit_ubwc(res_desc.token.id)
                                } else {
                                    None
                                };
                                // C1-P0.2: Tiled6_3 and UBWC_4 resolve attachments must use hardware layer_size,
                                // NOT stride_bytes * logical height!
                                let (res_va, res_array_pitch, res_flags) =
                                    if let Some(meta) = res_explicit_ubwc {
                                        crate::layout::validate_explicit_ubwc4_surface(
                                            &res_desc, 1, meta,
                                        )
                                        .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                        let delta = (meta.pixel_va - meta.flag_va) as u32;
                                        let ef = native_metal_schema::attachment_flags::HAS_EXPLICIT_UBWC
                                            | (((meta.flag_pitch >> 6)
                                                & native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_MASK)
                                                << native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_SHIFT)
                                            | (((meta.flag_layer_size >> 12)
                                                & native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_MASK)
                                                << native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_SHIFT);
                                        (meta.pixel_va, delta, ef)
                                    } else if res_desc.layout
                                        == native_metal_schema::ImageLayout::Tiled6_3 as u16
                                    {
                                        let ap = validate_tiled63_surface(&res_desc, 1)
                                            .map(|t| t.layer_size)
                                            .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                        (res_desc.gpu_addr.va, ap, 0u32)
                                    } else if res_desc.layout
                                        == native_metal_schema::ImageLayout::Ubwc4 as u16
                                    {
                                        let ap = crate::layout::validate_ubwc4_surface(&res_desc, 1)
                                            .map(|u| u.pixel_layer_size)
                                            .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                        (res_desc.gpu_addr.va, ap, 0u32)
                                    } else {
                                        (
                                            res_desc.gpu_addr.va,
                                            res_desc.stride_bytes.saturating_mul(res_desc.height),
                                            0u32,
                                        )
                                    };
                                resolve_descs.push(res_desc);
                                resolve_atts.push(NmRenderPassAttachmentDesc {
                                    va: res_va,
                                    size_bytes: res_desc.gpu_addr.size_bytes,
                                    width: res_desc.width,
                                    height: res_desc.height,
                                    stride_bytes: res_desc.stride_bytes,
                                    array_pitch_bytes: res_array_pitch,
                                    pixel_format: res_desc.pixel_format,
                                    layout: res_desc.layout,
                                    load_action: LoadAction::DontCare as u16,
                                    store_action: StoreAction::Store as u16,
                                    clear_value: [0; 4],
                                    sample_count: 1,
                                    flags: res_flags,
                                });
                                att_relocs.push((res_idx, res_desc.gpu_addr.va));
                            }
                            // C1-P0.2: Tiled6_3 and UBWC_4 color attachments must use hardware layer_size!
                            let (color_va, color_array_pitch) = if let Some(meta) = color_explicit_ubwc {
                                crate::layout::validate_explicit_ubwc4_surface(
                                    &rdesc, samples, meta,
                                )
                                .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                att_flags |= native_metal_schema::attachment_flags::HAS_EXPLICIT_UBWC
                                    | (((meta.flag_pitch >> 6)
                                        & native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_MASK)
                                        << native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_SHIFT)
                                    | (((meta.flag_layer_size >> 12)
                                        & native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_MASK)
                                        << native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_SHIFT);
                                (meta.pixel_va, (meta.pixel_va - meta.flag_va) as u32)
                            } else if rdesc.layout
                                == native_metal_schema::ImageLayout::Tiled6_3 as u16
                            {
                                let ap = validate_tiled63_surface(&rdesc, samples)
                                    .map(|t| t.layer_size)
                                    .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                (rdesc.gpu_addr.va, ap)
                            } else if rdesc.layout
                                == native_metal_schema::ImageLayout::Ubwc4 as u16
                            {
                                let ap = crate::layout::validate_ubwc4_surface(&rdesc, samples)
                                    .map(|u| u.pixel_layer_size)
                                    .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                (rdesc.gpu_addr.va, ap)
                            } else {
                                (
                                    rdesc.gpu_addr.va,
                                    rdesc.stride_bytes.saturating_mul(rdesc.height),
                                )
                            };
                            pl.colors[i] = NmRenderPassAttachmentDesc {
                                va: color_va,
                                size_bytes: rdesc.gpu_addr.size_bytes,
                                width: rdesc.width,
                                height: rdesc.height,
                                stride_bytes: rdesc.stride_bytes,
                                array_pitch_bytes: color_array_pitch,
                                pixel_format: rdesc.pixel_format,
                                layout: rdesc.layout,
                                load_action: att_eff.load_action as u16,
                                store_action: att_eff.store_action as u16,
                                clear_value: att_eff.clear_value,
                                sample_count: samples,
                                flags: att_flags,
                            };
                            att_relocs.push((ridx, rdesc.gpu_addr.va));
                        }
                        let mut ds_rdesc_opt: Option<NmResourceDescriptor> = None;
                        let mut sep_stencil_rdesc_opt: Option<NmResourceDescriptor> = None;
                        let mut sep_stencil_att_pl: Option<NmRenderPassAttachmentDesc> = None;
                        let mut depth_resolve_att_pl: Option<NmRenderPassAttachmentDesc> = None;
                        let mut stencil_resolve_att_pl: Option<NmRenderPassAttachmentDesc> = None;
                        if let Some(ds) = rp.depth_stencil_attachment {
                            let ridx = ensure_res(ds.texture, &mut resources, res_index_by_id)?;
                            let rdesc = resources[ridx as usize];
                            ds_rdesc_opt = Some(rdesc);
                            validate_ubwc_usage(&rdesc, samples)?;
                            emit_barrier_if_needed(
                                hazards,
                                &mut commands,
                                0,
                                false,
                                ds.texture,
                                stage_mask::DEPTH_STENCIL,
                                if ds_read_only_for_hazards {
                                    ACCESS_READ
                                } else {
                                    ACCESS_READ | ACCESS_WRITE
                                },
                            );
                            let mut ds_eff = ds;
                            if samples == 1
                                && rdesc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                                && (rdesc.visibility.capability_flags
                                    & native_metal_schema::visibility_flags::ALIASED_IN_HEAP)
                                    != 0
                                && ds_eff.load_action == LoadAction::DontCare
                            {
                                // Promote DontCare -> fast-clear on aliased MTLHeap UBWC_4 depth
                                // attachments so GPU fast-clear resets UBWC flag bytes cleanly.
                                ds_eff.load_action = LoadAction::Clear;
                                ds_eff.clear_value = [0; 4];
                            }
                            let is_s8_only = rdesc.pixel_format
                                == native_metal_schema::PixelFormat::Stencil8 as u16;
                            let has_sep_stencil = sep_stencil_entry.is_some();
                            if has_sep_stencil && is_s8_only {
                                note_reject_detail(format!("pass {}: sep_stencil with s8_only ds", pass_id));
                                return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                            }
                            let has_embedded_stencil = !has_sep_stencil
                                && (is_s8_only
                                    || rdesc.pixel_format
                                        == native_metal_schema::PixelFormat::Depth32FloatStencil8
                                            as u16);
                            let depth_wants_resolve = !is_s8_only
                                && matches!(
                                    ds_eff.store_action,
                                    StoreAction::MultisampleResolve
                                        | StoreAction::StoreAndMultisampleResolve
                                );
                            let depth_stores = !is_s8_only
                                && matches!(
                                    ds_eff.store_action,
                                    StoreAction::Store | StoreAction::StoreAndMultisampleResolve
                                );
                            // Guardrail #3: MultisampleResolve-only keeps depth_needs_io = false
                            // so memoryless MSAA depth stays zero-BO in GMEM!
                            let depth_needs_io = !is_s8_only
                                && (matches!(ds_eff.load_action, LoadAction::Load) || depth_stores);
                            let (emb_stencil_needs_io, emb_stencil_clears, emb_stencil_wants_resolve) =
                                if has_embedded_stencil {
                                    use native_metal_schema::attachment_flags;
                                    let (s_load, s_store) = if (rp.stencil_flags
                                        & attachment_flags::HAS_STENCIL_ACTIONS)
                                        != 0
                                    {
                                        (
                                            (rp.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                                                & attachment_flags::STENCIL_LOAD_MASK,
                                            (rp.stencil_flags
                                                >> attachment_flags::STENCIL_STORE_SHIFT)
                                                & attachment_flags::STENCIL_STORE_MASK,
                                        )
                                    } else {
                                        (ds_eff.load_action as u32, ds_eff.store_action as u32)
                                    };
                                    let s_stores = s_store == StoreAction::Store as u32
                                        || s_store
                                            == StoreAction::StoreAndMultisampleResolve as u32;
                                    let s_resolves = s_store
                                        == StoreAction::MultisampleResolve as u32
                                        || s_store
                                            == StoreAction::StoreAndMultisampleResolve as u32;
                                    (
                                        s_load == LoadAction::Load as u32 || s_stores,
                                        s_load == LoadAction::Clear as u32,
                                        s_resolves,
                                    )
                                } else {
                                    (false, false, false)
                                };
                            let needs_io = depth_needs_io || emb_stencil_needs_io;
                            let ds_is_cleared = (!is_s8_only
                                && matches!(ds_eff.load_action, LoadAction::Clear))
                                || emb_stencil_clears;
                            if (has_embedded_stencil
                                || rdesc.pixel_format
                                    == native_metal_schema::PixelFormat::Depth32FloatStencil8 as u16)
                                && needs_io
                            {
                                let d32s8_ubwc_ok = rdesc.pixel_format
                                    == native_metal_schema::PixelFormat::Depth32FloatStencil8 as u16
                                    && rdesc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                                    && crate::layout::validate_ubwc4_surface(&rdesc, samples)
                                        .is_some();
                                let tiled63_ok = rdesc.layout
                                    == native_metal_schema::ImageLayout::Tiled6_3 as u16
                                    && crate::layout::validate_tiled63_surface(&rdesc, samples)
                                        .is_some();
                                if !d32s8_ubwc_ok && !tiled63_ok {
                                    note_reject_detail(format!(
                                        "pass {}: emb_stencil ds fmt={} lay={} {}x{} stride={} sz={} samp={}",
                                        pass_id, rdesc.pixel_format, rdesc.layout, rdesc.width, rdesc.height,
                                        rdesc.stride_bytes, rdesc.gpu_addr.size_bytes, samples
                                    ));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                            }
                            let ds_has_ubwc_slice = (rp.stencil_flags
                                & native_metal_schema::attachment_flags::HAS_UBWC_SLICE)
                                != 0;
                            let ds_explicit_ubwc = if !ds_has_ubwc_slice
                                && rdesc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                            {
                                registry.explicit_ubwc(rdesc.token.id)
                            } else {
                                None
                            };
                            let mut ds_flags = if has_sep_stencil {
                                rp.stencil_flags | native_metal_schema::attachment_flags::HAS_SEPARATE_STENCIL
                            } else {
                                rp.stencil_flags & !native_metal_schema::attachment_flags::HAS_SEPARATE_STENCIL
                            };
                            ds_flags &= !native_metal_schema::attachment_flags::HAS_RESOLVE_TARGET;
                            if depth_wants_resolve {
                                if samples <= 1 {
                                    note_reject_detail(format!("pass {}: depth resolve with samples={}", pass_id, samples));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                let Some(dr_tok) = ds.resolve_texture else {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                };
                                if dr_tok == ds.texture {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                }
                                let dr_idx = ensure_res(dr_tok, &mut resources, res_index_by_id)?;
                                let dr_desc = resources[dr_idx as usize];
                                let dr_fmt_ok = match rdesc.pixel_format {
                                    x if x == PixelFormat::Depth16Unorm as u16 => {
                                        dr_desc.pixel_format == PixelFormat::Depth16Unorm as u16
                                    }
                                    x if x == PixelFormat::Depth32Float as u16
                                        || x == PixelFormat::Depth32FloatStencil8 as u16 =>
                                    {
                                        dr_desc.pixel_format == PixelFormat::Depth32Float as u16
                                            || dr_desc.pixel_format
                                                == PixelFormat::Depth32FloatStencil8 as u16
                                    }
                                    _ => false,
                                };
                                if !dr_fmt_ok
                                    || dr_desc.gpu_addr.va == 0
                                    || (dr_desc.layout != ImageLayout::Tiled6_3 as u16
                                        && dr_desc.layout != ImageLayout::Ubwc4 as u16)
                                {
                                    note_reject_detail(format!(
                                        "pass {}: invalid depth resolve fmt={} lay={} va={:#x}",
                                        pass_id, dr_desc.pixel_format, dr_desc.layout, dr_desc.gpu_addr.va
                                    ));
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                }
                                validate_ubwc_usage(&dr_desc, 1)?;
                                emit_barrier_if_needed(
                                    hazards,
                                    &mut commands,
                                    0,
                                    false,
                                    dr_tok,
                                    stage_mask::DEPTH_STENCIL,
                                    ACCESS_WRITE,
                                );
                                let dr_explicit_ubwc = if dr_desc.layout == ImageLayout::Ubwc4 as u16 {
                                    registry.explicit_ubwc(dr_desc.token.id)
                                } else {
                                    None
                                };
                                let (dr_va, dr_array_pitch, dr_flags) = if let Some(meta) = dr_explicit_ubwc {
                                    crate::layout::validate_explicit_ubwc4_surface(&dr_desc, 1, meta)
                                        .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                    let delta = (meta.pixel_va - meta.flag_va) as u32;
                                    let ef = native_metal_schema::attachment_flags::HAS_EXPLICIT_UBWC
                                        | (((meta.flag_pitch >> 6)
                                            & native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_MASK)
                                            << native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_SHIFT)
                                        | (((meta.flag_layer_size >> 12)
                                            & native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_MASK)
                                            << native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_SHIFT);
                                    (meta.pixel_va, delta, ef)
                                } else if dr_desc.layout == ImageLayout::Tiled6_3 as u16 {
                                    let ap = validate_tiled63_surface(&dr_desc, 1)
                                        .map(|t| t.layer_size)
                                        .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                    (dr_desc.gpu_addr.va, ap, 0u32)
                                } else {
                                    let ap = crate::layout::validate_ubwc4_surface(&dr_desc, 1)
                                        .map(|u| u.pixel_layer_size)
                                        .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                    (dr_desc.gpu_addr.va, ap, 0u32)
                                };
                                resolve_descs.push(dr_desc);
                                depth_resolve_att_pl = Some(NmRenderPassAttachmentDesc {
                                    va: dr_va,
                                    size_bytes: dr_desc.gpu_addr.size_bytes,
                                    width: dr_desc.width,
                                    height: dr_desc.height,
                                    stride_bytes: dr_desc.stride_bytes,
                                    array_pitch_bytes: dr_array_pitch,
                                    pixel_format: dr_desc.pixel_format,
                                    layout: dr_desc.layout,
                                    load_action: LoadAction::DontCare as u16,
                                    store_action: StoreAction::Store as u16,
                                    clear_value: [0; 4],
                                    sample_count: 1,
                                    flags: dr_flags,
                                });
                                att_relocs.push((dr_idx, dr_desc.gpu_addr.va));
                                ds_flags |= native_metal_schema::attachment_flags::HAS_RESOLVE_TARGET;
                                pl.stencil_clear_value |=
                                    native_metal_schema::rp_stencil_flags::HAS_DEPTH_RESOLVE;
                            }
                            let (ds_va, ds_array_pitch) = if let Some(meta) = ds_explicit_ubwc {
                                crate::layout::validate_explicit_ubwc4_surface(
                                    &rdesc, samples, meta,
                                )
                                .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                ds_flags |= native_metal_schema::attachment_flags::HAS_EXPLICIT_UBWC
                                    | (((meta.flag_pitch >> 6)
                                        & native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_MASK)
                                        << native_metal_schema::attachment_flags::EXPLICIT_UBWC_PITCH_SHIFT)
                                    | (((meta.flag_layer_size >> 12)
                                        & native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_MASK)
                                        << native_metal_schema::attachment_flags::EXPLICIT_UBWC_LAYSZ_SHIFT);
                                (meta.pixel_va, (meta.pixel_va - meta.flag_va) as u32)
                            } else if rdesc.layout
                                == native_metal_schema::ImageLayout::Tiled6_3 as u16
                            {
                                let ap = crate::layout::validate_tiled63_surface(&rdesc, samples)
                                    .map(|t| t.layer_size)
                                    .unwrap_or_else(|| rdesc.stride_bytes.saturating_mul(rdesc.height));
                                (rdesc.gpu_addr.va, ap)
                            } else if rdesc.layout
                                == native_metal_schema::ImageLayout::Ubwc4 as u16
                            {
                                let ap = crate::layout::validate_ubwc4_surface(&rdesc, samples)
                                    .map(|u| u.pixel_layer_size)
                                    .unwrap_or_else(|| rdesc.stride_bytes.saturating_mul(rdesc.height));
                                (rdesc.gpu_addr.va, ap)
                            } else {
                                (
                                    rdesc.gpu_addr.va,
                                    rdesc.stride_bytes.saturating_mul(rdesc.height),
                                )
                            };
                            gmem_checks.push(PassGmemAttachment {
                                desc: rdesc,
                                needs_load: needs_io,
                                needs_store: needs_io,
                                is_cleared: ds_is_cleared,
                                is_color: false,
                                skip_stencil_plane: has_sep_stencil,
                                stencil_plane_only: false,
                                explicit_ubwc: ds_explicit_ubwc,
                            });
                            pl.depth_stencil = NmRenderPassAttachmentDesc {
                                va: ds_va,
                                size_bytes: rdesc.gpu_addr.size_bytes,
                                width: rdesc.width,
                                height: rdesc.height,
                                stride_bytes: rdesc.stride_bytes,
                                array_pitch_bytes: ds_array_pitch,
                                pixel_format: rdesc.pixel_format,
                                layout: rdesc.layout,
                                load_action: ds_eff.load_action as u16,
                                store_action: ds_eff.store_action as u16,
                                clear_value: ds_eff.clear_value,
                                sample_count: samples,
                                flags: ds_flags,
                            };
                            att_relocs.push((ridx, rdesc.gpu_addr.va));

                            let mut sep_stencil_wants_resolve = false;
                            if let Some(st) = sep_stencil_entry {
                                let st_ridx = ensure_res(st.texture, &mut resources, res_index_by_id)?;
                                let st_rdesc = resources[st_ridx as usize];
                                if st_rdesc.pixel_format != PixelFormat::Stencil8 as u16
                                    && st_rdesc.pixel_format != PixelFormat::Depth32FloatStencil8 as u16
                                {
                                    note_reject_detail(format!("pass {}: sep_stencil bad fmt={}", pass_id, st_rdesc.pixel_format));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                sep_stencil_rdesc_opt = Some(st_rdesc);
                                emit_barrier_if_needed(
                                    hazards,
                                    &mut commands,
                                    0,
                                    false,
                                    st.texture,
                                    stage_mask::DEPTH_STENCIL,
                                    if st_read_only_for_hazards {
                                        ACCESS_READ
                                    } else {
                                        ACCESS_READ | ACCESS_WRITE
                                    },
                                );
                                use native_metal_schema::attachment_flags;
                                let (s_load, s_store) =
                                    if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                                        (
                                            (rp.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                                                & attachment_flags::STENCIL_LOAD_MASK,
                                            (rp.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                                                & attachment_flags::STENCIL_STORE_MASK,
                                        )
                                    } else {
                                        (st.load_action as u32, st.store_action as u32)
                                    };
                                let st_stores = s_store == StoreAction::Store as u32
                                    || s_store == StoreAction::StoreAndMultisampleResolve as u32;
                                sep_stencil_wants_resolve =
                                    s_store == StoreAction::MultisampleResolve as u32
                                        || s_store == StoreAction::StoreAndMultisampleResolve as u32;
                                // Guardrail #3: MultisampleResolve-only keeps st_needs_io = false
                                // so memoryless MSAA stencil stays zero-BO in GMEM!
                                let st_needs_io = s_load == LoadAction::Load as u32 || st_stores;
                                let st_is_cleared = s_load == LoadAction::Clear as u32;
                                let st_d32s8_ubwc_ok = st_rdesc.pixel_format
                                    == PixelFormat::Depth32FloatStencil8 as u16
                                    && st_rdesc.layout == ImageLayout::Ubwc4 as u16
                                    && crate::layout::validate_ubwc4_surface(&st_rdesc, samples)
                                        .is_some();
                                let st_tiled63_ok = st_rdesc.layout == ImageLayout::Tiled6_3 as u16
                                    && crate::layout::validate_tiled63_surface(&st_rdesc, samples)
                                        .is_some();
                                if st_needs_io && !st_d32s8_ubwc_ok && !st_tiled63_ok {
                                    note_reject_detail(format!(
                                        "pass {}: sep_stencil io fmt={} lay={} {}x{} stride={} sz={} samp={}",
                                        pass_id, st_rdesc.pixel_format, st_rdesc.layout, st_rdesc.width, st_rdesc.height,
                                        st_rdesc.stride_bytes, st_rdesc.gpu_addr.size_bytes, samples
                                    ));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                let st_array_pitch = if st_rdesc.layout == ImageLayout::Tiled6_3 as u16 {
                                    crate::layout::validate_tiled63_surface(&st_rdesc, samples)
                                        .map(|t| t.layer_size)
                                        .unwrap_or_else(|| st_rdesc.stride_bytes.saturating_mul(st_rdesc.height))
                                } else if st_d32s8_ubwc_ok {
                                    crate::layout::compute_tiled63_layout(
                                        st_rdesc.width,
                                        st_rdesc.height,
                                        PixelFormat::Stencil8 as u16,
                                        samples,
                                        1,
                                    )
                                    .map(|t| t.layer_size)
                                    .unwrap_or_else(|| st_rdesc.stride_bytes.saturating_mul(st_rdesc.height))
                                } else {
                                    st_rdesc.stride_bytes.saturating_mul(st_rdesc.height)
                                };
                                gmem_checks.push(PassGmemAttachment {
                                    desc: st_rdesc,
                                    needs_load: st_needs_io,
                                    needs_store: st_needs_io,
                                    is_cleared: st_is_cleared,
                                    is_color: false,
                                    skip_stencil_plane: false,
                                    stencil_plane_only: true,
                                    explicit_ubwc: None,
                                });
                                sep_stencil_att_pl = Some(NmRenderPassAttachmentDesc {
                                    va: st_rdesc.gpu_addr.va,
                                    size_bytes: st_rdesc.gpu_addr.size_bytes,
                                    width: st_rdesc.width,
                                    height: st_rdesc.height,
                                    stride_bytes: st_rdesc.stride_bytes,
                                    array_pitch_bytes: st_array_pitch,
                                    pixel_format: st_rdesc.pixel_format,
                                    layout: st_rdesc.layout,
                                    load_action: s_load as u16,
                                    store_action: s_store as u16,
                                    clear_value: [rp.stencil_clear_value & 0xFF, 0, 0, 0],
                                    sample_count: samples,
                                    flags: 0,
                                });
                                att_relocs.push((st_ridx, st_rdesc.gpu_addr.va));
                            }
                            let stencil_wants_resolve =
                                emb_stencil_wants_resolve || sep_stencil_wants_resolve;
                            if stencil_wants_resolve {
                                if samples <= 1 {
                                    note_reject_detail(format!("pass {}: stencil resolve with samples={}", pass_id, samples));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                let Some(sr_tok) = stencil_resolve_entry else {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                };
                                let src_st_tok = sep_stencil_entry
                                    .map(|s| s.texture)
                                    .unwrap_or(ds.texture);
                                if sr_tok == src_st_tok {
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                }
                                let sr_idx = ensure_res(sr_tok, &mut resources, res_index_by_id)?;
                                let sr_desc = resources[sr_idx as usize];
                                let sr_d32s8_ubwc_ok = sr_desc.pixel_format
                                    == PixelFormat::Depth32FloatStencil8 as u16
                                    && sr_desc.layout == ImageLayout::Ubwc4 as u16;
                                let sr_t63_ok = (sr_desc.pixel_format == PixelFormat::Stencil8 as u16
                                    || sr_desc.pixel_format
                                        == PixelFormat::Depth32FloatStencil8 as u16)
                                    && sr_desc.layout == ImageLayout::Tiled6_3 as u16;
                                if sr_desc.gpu_addr.va == 0 || (!sr_d32s8_ubwc_ok && !sr_t63_ok) {
                                    note_reject_detail(format!(
                                        "pass {}: invalid stencil resolve fmt={} lay={} va={:#x}",
                                        pass_id, sr_desc.pixel_format, sr_desc.layout, sr_desc.gpu_addr.va
                                    ));
                                    return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                                }
                                validate_ubwc_usage(&sr_desc, 1)?;
                                emit_barrier_if_needed(
                                    hazards,
                                    &mut commands,
                                    0,
                                    false,
                                    sr_tok,
                                    stage_mask::DEPTH_STENCIL,
                                    ACCESS_WRITE,
                                );
                                // Guardrail #2: validate 1x stencil resolve target at samples = 1.
                                let sr_array_pitch = if sr_t63_ok {
                                    validate_tiled63_surface(&sr_desc, 1)
                                        .map(|t| t.layer_size)
                                        .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?
                                } else {
                                    crate::layout::validate_ubwc4_surface(&sr_desc, 1)
                                        .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?;
                                    crate::layout::compute_tiled63_layout(
                                        sr_desc.width,
                                        sr_desc.height,
                                        PixelFormat::Stencil8 as u16,
                                        1,
                                        1,
                                    )
                                    .map(|t| t.layer_size)
                                    .ok_or(PlanError::Emit(EmitStatus::InvalidAlignment))?
                                };
                                resolve_descs.push(sr_desc);
                                stencil_resolve_att_pl = Some(NmRenderPassAttachmentDesc {
                                    va: sr_desc.gpu_addr.va,
                                    size_bytes: sr_desc.gpu_addr.size_bytes,
                                    width: sr_desc.width,
                                    height: sr_desc.height,
                                    stride_bytes: sr_desc.stride_bytes,
                                    array_pitch_bytes: sr_array_pitch,
                                    pixel_format: sr_desc.pixel_format,
                                    layout: sr_desc.layout,
                                    load_action: LoadAction::DontCare as u16,
                                    store_action: StoreAction::Store as u16,
                                    clear_value: [0; 4],
                                    sample_count: 1,
                                    flags: 0,
                                });
                                att_relocs.push((sr_idx, sr_desc.gpu_addr.va));
                                pl.depth_stencil.flags |=
                                    native_metal_schema::attachment_flags::HAS_RESOLVE_TARGET;
                                pl.stencil_clear_value |=
                                    native_metal_schema::rp_stencil_flags::HAS_STENCIL_RESOLVE;
                            }
                        }
                        if let Some((vis_tok, vis_type)) = vis_entry {
                            let vidx = ensure_res(vis_tok, &mut resources, res_index_by_id)?;
                            let vdesc = resources[vidx as usize];
                            if vdesc.token.kind != ResourceKind::Buffer as u16
                                || vdesc.gpu_addr.va == 0
                                || (vdesc.gpu_addr.va & 7) != 0
                                || vdesc.gpu_addr.size_bytes < 8
                            {
                                return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                            }
                            let vis_acc = match vis_type {
                                VisibilityResultType::Reset => ACCESS_WRITE,
                                VisibilityResultType::Accumulate => ACCESS_READ | ACCESS_WRITE,
                            };
                            emit_barrier_if_needed(
                                hazards,
                                &mut commands,
                                0,
                                false,
                                vis_tok,
                                stage_mask::COLOR_OUTPUT,
                                vis_acc,
                            );
                            vis_buf_va = vdesc.gpu_addr.va;
                            vis_buf_size = vdesc.gpu_addr.size_bytes;
                            cur_pass_vis_buf_size = vis_buf_size;
                            if vis_type == VisibilityResultType::Accumulate {
                                vis_flag_bit = begin_pass_flags::VISIBILITY_ACCUMULATE;
                            }
                            vis_reloc = Some((vidx, vis_buf_va, vis_acc));
                        }
                        let has_fb_fetch_barrier =
                            has_pass_flag(pass_flags, pass_id, PASS_FLAG_FB_FETCH_BARRIER);
                        if has_fb_fetch_barrier && array_len > 1 {
                            note_reject_detail(format!(
                                "pass {}: layered framebuffer fetch (array_len={}) is unsupported",
                                pass_id, array_len
                            ));
                            return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                        }
                        // Layer 2/5/7 GMEM policy: validate Multi-MRT (1..=8), backend approval,
                        // 16x4 fast-resolve padding safety, optional per-MRT MSAA resolve targets
                        // (BLIT_EVENT_STORE or Mesa store_cp_blit), and absence of real self-feedback;
                        // cleanly auto-downgrade to SYSMEM when GMEM budget overflows.
                        let has_memoryless_att = pl.colors[..(pl.color_count as usize).min(8)]
                            .iter()
                            .any(|c| c.pixel_format != PixelFormat::None as u16 && c.va == 0)
                            || (pl.has_depth_stencil != 0 && pl.depth_stencil.va == 0)
                            || sep_stencil_att_pl.is_some_and(|s| s.va == 0);
                        // Why this pass ends up in SYSMEM, for refusal messages further down.
                        let mut sysmem_reason: &'static str = "sysmem requested by the encoder";
                        if rp.render_mode == RenderMode::Gmem {
                            let has_feedback =
                                has_pass_flag(pass_flags, pass_id, PASS_FLAG_SELF_FEEDBACK);
                            let check_refs: Vec<GmemAttachmentCheck<'_>> =
                                gmem_checks.iter().map(PassGmemAttachment::check).collect();
                            let res_refs: Vec<&NmResourceDescriptor> =
                                resolve_descs.iter().collect();
                            let decision = decide_render_mode_for_pass_mrt_checked_for_chip(
                                self.chip_id,
                                &check_refs,
                                &res_refs,
                                rp.render_width,
                                rp.render_height,
                                samples,
                                allow_gmem_batch,
                                has_feedback,
                            );
                            let has_uav_write =
                                has_pass_flag(pass_flags, pass_id, PASS_FLAG_UAV_WRITES);
                            let has_midpass_barrier =
                                has_pass_flag(pass_flags, pass_id, PASS_FLAG_MIDPASS_BARRIER);
                            let fb_fetch_gmem_unsupported = has_fb_fetch_barrier
                                && (samples > 1
                                    || !rp.color_attachments.iter().any(|a| a.texture.id != 0));
                            let sysmem_illegal_ds = has_memoryless_att
                                || rp.depth_stencil_attachment.is_some_and(|ds| {
                                    registry.get_descriptor(ds.texture).map_or(true, |d| {
                                        let fmt = d.pixel_format;
                                        let is_s8 = fmt == PixelFormat::Stencil8 as u16;
                                        let has_st =
                                            is_s8 || fmt == PixelFormat::Depth32FloatStencil8 as u16;
                                        let fmt_ok = fmt == PixelFormat::Depth32Float as u16
                                            || fmt == PixelFormat::Depth16Unorm as u16
                                            || has_st;
                                        !fmt_ok
                                            || d.layout == ImageLayout::Linear as u16
                                            || (is_s8 && d.layout == ImageLayout::Ubwc4 as u16)
                                    })
                                })
                                || sep_stencil_rdesc_opt.is_some_and(|st_d| {
                                    let sep_ubwc_ok = st_d.pixel_format
                                        == PixelFormat::Depth32FloatStencil8 as u16
                                        && st_d.layout == ImageLayout::Ubwc4 as u16
                                        && crate::layout::validate_ubwc4_surface(&st_d, samples).is_some();
                                    let sep_t63_ok = st_d.layout == ImageLayout::Tiled6_3 as u16
                                        && crate::layout::validate_tiled63_surface(&st_d, samples).is_some();
                                    st_d.gpu_addr.va == 0 || (!sep_ubwc_ok && !sep_t63_ok)
                                });
                            if fb_fetch_gmem_unsupported && sysmem_illegal_ds {
                                note_reject_detail(format!(
                                    "pass {}: unsupported GMEM framebuffer fetch without legal SYSMEM fallback (samples={}, color_count={})",
                                    pass_id, samples, pl.color_count
                                ));
                                return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                            }
                            pl.render_mode = match decision {
                                RenderModeDecision::Gmem {
                                    bin_width,
                                    bin_height,
                                    ..
                                } => {
                                    let tiles = rp.render_width.div_ceil(bin_width.max(1))
                                        * rp.render_height.div_ceil(bin_height.max(1));
                                    let pass_draws = pass_draw_counts
                                        .get(pass_id as usize)
                                        .copied()
                                        .unwrap_or(0);
                                    // A zero-draw pass can still load/store the
                                    // independent stencil plane. Preserve its GMEM
                                    // decision instead of a color-only A2D fast path.
                                    let zero_draw_clear_sysmem = pass_draws == 0
                                        && (rp.stencil_flags & native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS) == 0
                                        && samples == 1
                                        && array_len <= 1
                                        && !sysmem_illegal_ds
                                        && sep_stencil_att_pl.is_none()
                                        && depth_resolve_att_pl.is_none()
                                        && stencil_resolve_att_pl.is_none()
                                        && !has_fb_fetch_barrier
                                        && rp.color_attachments.iter().all(|a| a.resolve_texture.is_none())
                                        && pl.colors[..pl.color_count as usize].iter().all(|c| {
                                            if c.pixel_format == PixelFormat::None as u16
                                                || c.layout != ImageLayout::Linear as u16
                                            {
                                                return true;
                                            }
                                            let bpp = bytes_per_pixel(c.pixel_format);
                                            if bpp == 0
                                                || c.va == 0
                                                || (c.va & 63) != 0
                                                || c.width == 0
                                                || c.height == 0
                                                || c.stride_bytes == 0
                                                || (c.stride_bytes & 63) != 0
                                            {
                                                return false;
                                            }
                                            let min_row = u64::from(c.width).saturating_mul(u64::from(bpp));
                                            let req = u64::from(c.height - 1)
                                                .saturating_mul(u64::from(c.stride_bytes))
                                                .saturating_add(min_row);
                                            u64::from(c.stride_bytes) >= min_row && c.size_bytes >= req
                                        });
                                    let single_draw_load_store = array_len <= 1
                                        && !sysmem_illegal_ds
                                        && sep_stencil_att_pl.is_none()
                                        && depth_resolve_att_pl.is_none()
                                        && stencil_resolve_att_pl.is_none()
                                        && single_draw_load_store_prefers_sysmem(
                                            self.chip_id,
                                            &rp,
                                            &pl.colors[..(pl.color_count as usize)],
                                            &pl.depth_stencil,
                                            pl.colors[0].layout,
                                            tiles,
                                            samples,
                                            pass_draws,
                                            has_fb_fetch_barrier,
                                        );
                                    if (tiles > 1 && has_uav_write)
                                        || ((has_midpass_barrier || fb_fetch_gmem_unsupported)
                                            && !sysmem_illegal_ds)
                                        || zero_draw_clear_sysmem
                                        || single_draw_load_store
                                    {
                                        sysmem_reason = if tiles > 1 && has_uav_write {
                                            "gmem downgraded: several bins with storage writes"
                                        } else if fb_fetch_gmem_unsupported {
                                            "gmem downgraded: msaa or depth-only fb-fetch"
                                        } else if has_midpass_barrier && !sysmem_illegal_ds {
                                            "gmem downgraded: mid-pass barrier"
                                        } else if zero_draw_clear_sysmem {
                                            "gmem downgraded: zero-draw A2D clear pass"
                                        } else {
                                            "gmem downgraded: single-draw load+store pass"
                                        };
                                        RenderMode::Sysmem as u32
                                    } else {
                                        RenderMode::Gmem as u32
                                    }
                                }
                                RenderModeDecision::Sysmem { reason } => {
                                    sysmem_reason = reason;
                                    RenderMode::Sysmem as u32
                                }
                            };
                            if pl.render_mode == RenderMode::Sysmem as u32 {
                                static LOG_VSC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                                static SYSMEM_CNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                let log_vsc = *LOG_VSC.get_or_init(|| {
                                    matches!(std::env::var("NATIVE_METAL_LOG_VSC").as_deref(), Ok(v) if !v.is_empty() && v != "0")
                                });
                                if log_vsc {
                                    let n = SYSMEM_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                                    if n <= 15 || (n % 500) == 0 {
                                        eprintln!(
                                            "[NM-V2-PLAN] sysmem #{} rp={}x{} mrt={} draws={} reason={}",
                                            n,
                                            rp.render_width,
                                            rp.render_height,
                                            pl.color_count,
                                            pass_draw_counts.get(pass_id as usize).copied().unwrap_or(0),
                                            sysmem_reason
                                        );
                                    }
                                }
                            }
                        }
                        // Contract 7 (#228.1 & #228.2 & C1-P0.1) strict Adreno 740 HW guards:
                        if pl.render_mode == RenderMode::Sysmem as u32 {
                            if has_memoryless_att {
                                let mut need_backing: Vec<NmResourceToken> = Vec::new();
                                for a in &rp.color_attachments {
                                    if a.texture.id == 0 {
                                        continue;
                                    }
                                    if let Ok(d) = registry.get_descriptor(a.texture) {
                                        if d.gpu_addr.va == 0 && !need_backing.contains(&a.texture) {
                                            need_backing.push(a.texture);
                                        }
                                    }
                                }
                                if let Some(ds) = rp.depth_stencil_attachment {
                                    if let Ok(d) = registry.get_descriptor(ds.texture) {
                                        if d.gpu_addr.va == 0 && !need_backing.contains(&ds.texture) {
                                            need_backing.push(ds.texture);
                                        }
                                    }
                                }
                                if let Some(st) = sep_stencil_entry {
                                    if let Ok(d) = registry.get_descriptor(st.texture) {
                                        if d.gpu_addr.va == 0 && !need_backing.contains(&st.texture) {
                                            need_backing.push(st.texture);
                                        }
                                    }
                                }
                                if !need_backing.is_empty() {
                                    self.committed = false;
                                    return Err(PlanError::NeedsMemorylessBacking(need_backing));
                                }
                            }
                            // C1-P0.1: Validate backing BO size & alignment on ALL Sysmem linear
                            // color attachments and resolve targets (prevents OOB GPU writes after
                            // GMEM rejects an undersized BO and falls back to Sysmem).
                            let validate_linear_att = |att: &NmRenderPassAttachmentDesc, att_samples: u32| -> Result<(), PlanError> {
                                if att.pixel_format == PixelFormat::None as u16
                                    || att.layout != ImageLayout::Linear as u16
                                {
                                    return Ok(());
                                }
                                let bpp = bytes_per_pixel(att.pixel_format);
                                if bpp == 0 {
                                    note_reject_detail(format!("pass {}: sysmem linear att bpp=0 fmt={}", pass_id, att.pixel_format));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                if att.va == 0
                                    || (att.va & 63) != 0
                                    || att.width == 0
                                    || att.height == 0
                                    || att.stride_bytes == 0
                                    || (att.stride_bytes & 63) != 0
                                {
                                    return Err(PlanError::Emit(EmitStatus::InvalidAlignment));
                                }
                                let min_row = u64::from(att.width)
                                    .saturating_mul(u64::from(bpp))
                                    .saturating_mul(u64::from(att_samples.max(1)));
                                if u64::from(att.stride_bytes) < min_row {
                                    return Err(PlanError::Emit(EmitStatus::InvalidAlignment));
                                }
                                let req = u64::from(att.height - 1)
                                    .saturating_mul(u64::from(att.stride_bytes))
                                    .saturating_add(min_row);
                                if att.size_bytes < req {
                                    return Err(PlanError::Emit(EmitStatus::BoundsOverflow));
                                }
                                Ok(())
                            };
                            for i in 0..(pl.color_count as usize) {
                                validate_linear_att(&pl.colors[i], samples)?;
                            }
                            for ratt in resolve_atts.iter() {
                                validate_linear_att(ratt, 1)?;
                            }
                            let ds_stencil_clears = if pl.has_depth_stencil != 0
                                && (pl.depth_stencil.pixel_format
                                    == native_metal_schema::PixelFormat::Stencil8 as u16
                                    || pl.depth_stencil.pixel_format
                                        == native_metal_schema::PixelFormat::Depth32FloatStencil8
                                            as u16
                                    || sep_stencil_att_pl.is_some())
                            {
                                use native_metal_schema::attachment_flags;
                                let s_load = if (pl.depth_stencil.flags
                                    & attachment_flags::HAS_STENCIL_ACTIONS)
                                    != 0
                                {
                                    (pl.depth_stencil.flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                                        & attachment_flags::STENCIL_LOAD_MASK
                                } else {
                                    u32::from(pl.depth_stencil.load_action)
                                };
                                s_load == LoadAction::Clear as u32
                            } else {
                                false
                            };
                            let has_clear = rp
                                .color_attachments
                                .iter()
                                .any(|a| a.texture.id != 0 && matches!(a.load_action, LoadAction::Clear))
                                || (pl.has_depth_stencil != 0
                                    && pl.depth_stencil.pixel_format
                                        != native_metal_schema::PixelFormat::Stencil8 as u16
                                    && pl.depth_stencil.load_action == LoadAction::Clear as u16)
                                || ds_stencil_clears;
                            if samples > 1 && has_clear {
                                // A740/A750 A2D cannot clear MSAA directly, so pm4-a740 runs an
                                // empty-body GMEM Clear+Store pre-pass before Sysmem draws whenever
                                // the MSAA attachments satisfy GMEM tiling rules.
                                let clear_checks: Vec<GmemAttachmentCheck<'_>> = gmem_checks
                                    .iter()
                                    .map(|c| GmemAttachmentCheck {
                                        desc: &c.desc,
                                        needs_load: c.is_cleared,
                                        needs_store: c.is_cleared,
                                        is_color: false,
                                        skip_stencil_plane: c.skip_stencil_plane,
                                        stencil_plane_only: c.stencil_plane_only,
                                        explicit_ubwc: c.explicit_ubwc,
                                    })
                                    .collect();
                                let clear_dec = decide_render_mode_for_pass_mrt_checked_for_chip(
                                    self.chip_id,
                                    &clear_checks,
                                    &[],
                                    rp.render_width,
                                    rp.render_height,
                                    samples,
                                    true,
                                    false,
                                );
                                if let RenderModeDecision::Sysmem {
                                    reason: prepass_reason,
                                } = clear_dec
                                {
                                    note_reject_detail(format!(
                                        "pass {}: {}x MSAA attachment cleared in a sysmem pass ({}; clear pre-pass: {}); {}x{}, colour {:?}, depth/stencil fmt {} layout {}",
                                        pass_id,
                                        samples,
                                        sysmem_reason,
                                        prepass_reason,
                                        rp.render_width,
                                        rp.render_height,
                                        pl.colors[..(pl.color_count as usize).min(8)]
                                            .iter()
                                            .map(|c| (c.pixel_format, c.layout, c.load_action))
                                            .collect::<Vec<_>>(),
                                        if pl.has_depth_stencil != 0 { pl.depth_stencil.pixel_format } else { 0 },
                                        if pl.has_depth_stencil != 0 { pl.depth_stencil.layout } else { 0 },
                                    ));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                            }
                            if pl.has_depth_stencil != 0 {
                                let ds_fmt = pl.depth_stencil.pixel_format;
                                let ds_is_s8 = ds_fmt
                                    == native_metal_schema::PixelFormat::Stencil8 as u16;
                                let ds_is_d32s8 = ds_fmt
                                    == native_metal_schema::PixelFormat::Depth32FloatStencil8
                                        as u16;
                                let ds_has_s = ds_is_s8 || ds_is_d32s8;
                                let ds_fmt_ok = ds_fmt
                                    == native_metal_schema::PixelFormat::Depth32Float as u16
                                    || ds_fmt
                                        == native_metal_schema::PixelFormat::Depth16Unorm as u16
                                    || ds_has_s;
                                let ds_layout = pl.depth_stencil.layout;
                                let ds_layout_ok = ds_layout
                                    == native_metal_schema::ImageLayout::Tiled6_3 as u16
                                    || (!ds_is_s8
                                        && ds_layout
                                            == native_metal_schema::ImageLayout::Ubwc4 as u16);
                                if !ds_fmt_ok || !ds_layout_ok || pl.depth_stencil.va == 0 {
                                    note_reject_detail(format!(
                                        "pass {}: sysmem ds fmt={} lay={} fmt_ok={} lay_ok={} va={:#x}",
                                        pass_id, ds_fmt, ds_layout, ds_fmt_ok as u8, ds_layout_ok as u8,
                                        pl.depth_stencil.va
                                    ));
                                    return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                }
                                if ds_has_s {
                                    let Some(ds_desc) = ds_rdesc_opt.as_ref() else {
                                        note_reject_detail(format!("pass {}: sysmem ds_has_s missing desc", pass_id));
                                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                    };
                                    let ds_valid = if ds_is_d32s8
                                        && ds_layout
                                            == native_metal_schema::ImageLayout::Ubwc4 as u16
                                    {
                                        crate::layout::validate_ubwc4_surface(ds_desc, samples)
                                            .is_some()
                                    } else {
                                        crate::layout::validate_tiled63_surface(ds_desc, samples)
                                            .is_some()
                                    };
                                    if !ds_valid {
                                        note_reject_detail(format!(
                                            "pass {}: sysmem ds_has_s invalid fmt={} lay={} {}x{} stride={} sz={} samp={}",
                                            pass_id, ds_desc.pixel_format, ds_desc.layout, ds_desc.width, ds_desc.height,
                                            ds_desc.stride_bytes, ds_desc.gpu_addr.size_bytes, samples
                                        ));
                                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                    }
                                }
                                if let Some(st_desc) = sep_stencil_rdesc_opt.as_ref() {
                                    let sep_ubwc_ok = st_desc.pixel_format
                                        == native_metal_schema::PixelFormat::Depth32FloatStencil8
                                            as u16
                                        && st_desc.layout
                                            == native_metal_schema::ImageLayout::Ubwc4 as u16
                                        && crate::layout::validate_ubwc4_surface(st_desc, samples)
                                            .is_some();
                                    let sep_t63_ok = st_desc.layout
                                        == native_metal_schema::ImageLayout::Tiled6_3 as u16
                                        && crate::layout::validate_tiled63_surface(st_desc, samples)
                                            .is_some();
                                    if st_desc.gpu_addr.va == 0 || (!sep_ubwc_ok && !sep_t63_ok) {
                                        note_reject_detail(format!(
                                            "pass {}: sysmem sep_stencil invalid fmt={} lay={} {}x{} stride={} sz={} va={:#x}",
                                            pass_id, st_desc.pixel_format, st_desc.layout, st_desc.width, st_desc.height,
                                            st_desc.stride_bytes, st_desc.gpu_addr.size_bytes, st_desc.gpu_addr.va
                                        ));
                                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                                    }
                                }
                            }
                        } else if pl.has_depth_stencil != 0 {
                            let is_s8_only = pl.depth_stencil.pixel_format
                                == native_metal_schema::PixelFormat::Stencil8 as u16;
                            let has_s = sep_stencil_att_pl.is_none()
                                && (is_s8_only
                                    || pl.depth_stencil.pixel_format
                                        == native_metal_schema::PixelFormat::Depth32FloatStencil8
                                            as u16);
                            let s_io = if has_s {
                                use native_metal_schema::attachment_flags;
                                let (s_load, s_store) = if (pl.depth_stencil.flags
                                    & attachment_flags::HAS_STENCIL_ACTIONS)
                                    != 0
                                {
                                    (
                                        (pl.depth_stencil.flags
                                            >> attachment_flags::STENCIL_LOAD_SHIFT)
                                            & attachment_flags::STENCIL_LOAD_MASK,
                                        (pl.depth_stencil.flags
                                            >> attachment_flags::STENCIL_STORE_SHIFT)
                                            & attachment_flags::STENCIL_STORE_MASK,
                                    )
                                } else {
                                    (
                                        u32::from(pl.depth_stencil.load_action),
                                        u32::from(pl.depth_stencil.store_action),
                                    )
                                };
                                s_load == LoadAction::Load as u32
                                    || s_store == StoreAction::Store as u32
                                    || s_store == StoreAction::StoreAndMultisampleResolve as u32
                            } else {
                                false
                            };
                            let ds_io = (!is_s8_only
                                && (pl.depth_stencil.load_action == LoadAction::Load as u16
                                    || pl.depth_stencil.store_action == StoreAction::Store as u16
                                    || pl.depth_stencil.store_action
                                        == StoreAction::StoreAndMultisampleResolve as u16))
                                || s_io;
                            if ds_io
                                && pl.depth_stencil.layout
                                    == native_metal_schema::ImageLayout::Linear as u16
                            {
                                note_reject_detail(format!("pass {}: gmem linear ds io fmt={}", pass_id, pl.depth_stencil.pixel_format));
                                return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                            }
                        }
                        if pl.render_mode == RenderMode::Gmem as u32 {
                            telemetry.gmem_pass_count += 1;
                        } else {
                            telemetry.sysmem_pass_count += 1;
                        }
                        let pass_uses_ubwc = gmem_checks
                            .iter()
                            .any(|c| c.desc.layout == ImageLayout::Ubwc4 as u16)
                            || resolve_descs
                                .iter()
                                .any(|d| d.layout == ImageLayout::Ubwc4 as u16);
                        if pass_uses_ubwc {
                            telemetry.ubwc_pass_count += 1;
                        }
                        if pl.has_depth_stencil != 0
                            && pl.depth_stencil.pixel_format != PixelFormat::Stencil8 as u16
                        {
                            telemetry.depth_pass_count += 1;
                        }
                        if pl.color_count > 0
                            && u64::from(pl.render_width)
                                .saturating_mul(u64::from(pl.render_height))
                                >= 2_000_000
                        {
                            large_2m_color_pass_count =
                                large_2m_color_pass_count.saturating_add(1);
                        }
                        while payload.len() % 8 != 0 {
                            payload.push(0);
                        }
                        pay_off = payload.len() as u32;
                        let raw = unsafe {
                            core::slice::from_raw_parts(
                                (&pl as *const NmRenderPassBeginPayload).cast::<u8>(),
                                core::mem::size_of::<NmRenderPassBeginPayload>(),
                            )
                        };
                        payload.extend_from_slice(raw);
                        pay_len = raw.len() as u32;
                        for res_att in resolve_atts.iter() {
                            let res_raw = unsafe {
                                core::slice::from_raw_parts(
                                    (res_att as *const NmRenderPassAttachmentDesc).cast::<u8>(),
                                    core::mem::size_of::<NmRenderPassAttachmentDesc>(),
                                )
                            };
                            payload.extend_from_slice(res_raw);
                            pay_len += res_raw.len() as u32;
                        }
                        if let Some(st_att) = sep_stencil_att_pl.as_ref() {
                            let st_raw = unsafe {
                                core::slice::from_raw_parts(
                                    (st_att as *const NmRenderPassAttachmentDesc).cast::<u8>(),
                                    core::mem::size_of::<NmRenderPassAttachmentDesc>(),
                                )
                            };
                            payload.extend_from_slice(st_raw);
                            pay_len += st_raw.len() as u32;
                        }
                        if let Some(dr_att) = depth_resolve_att_pl.as_ref() {
                            let dr_raw = unsafe {
                                core::slice::from_raw_parts(
                                    (dr_att as *const NmRenderPassAttachmentDesc).cast::<u8>(),
                                    core::mem::size_of::<NmRenderPassAttachmentDesc>(),
                                )
                            };
                            payload.extend_from_slice(dr_raw);
                            pay_len += dr_raw.len() as u32;
                        }
                        if let Some(sr_att) = stencil_resolve_att_pl.as_ref() {
                            let sr_raw = unsafe {
                                core::slice::from_raw_parts(
                                    (sr_att as *const NmRenderPassAttachmentDesc).cast::<u8>(),
                                    core::mem::size_of::<NmRenderPassAttachmentDesc>(),
                                )
                            };
                            payload.extend_from_slice(sr_raw);
                            pay_len += sr_raw.len() as u32;
                        }
                    }
                    let cmd_idx = commands.len() as u32;
                    // Only engage Adreno 750 SYSMEM FLUSH_PER_OVERLAP_AND_OVERWRITE when a fragment
                    // shader actually uses [[color(0..7)]] framebuffer fetch (PASS_FLAG_SHADER_FB_FETCH,
                    // which emitter.cpp also tracks per-PSO) or when explicitly forced for debugging.
                    // For texture2d/view self-reads of a color attachment without [[color(0..7)]]
                    // (e.g. Chrome/Dawn/Skia Graphite dstRead passes), Metal does not guarantee
                    // intra-draw overlapping self-coherence and our hazard tracker / app barriers
                    // already emit full COLOR_OUTPUT -> FRAGMENT_SHADER barriers between draws;
                    // pass-wide FLUSH_PER_OVERLAP_AND_OVERWRITE stalls ~83% of SP cycles (`nonx`)
                    // for 10x-25x slowdown with zero correctness benefit.
                    static FORCE_DS_RO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let force_ds_ro = *FORCE_DS_RO.get_or_init(|| {
                        matches!(std::env::var("NATIVE_METAL_FORCE_DS_RASTER_ORDER").as_deref(), Ok(v) if !v.is_empty() && v != "0")
                    });
                    static FORCE_EXPLICIT_BARRIER_ROF: std::sync::OnceLock<bool> =
                        std::sync::OnceLock::new();
                    let force_explicit_barrier_rof = *FORCE_EXPLICIT_BARRIER_ROF.get_or_init(|| {
                        matches!(
                            std::env::var("NATIVE_METAL_FORCE_EXPLICIT_BARRIER_ROF").as_deref(),
                            Ok(v) if !v.is_empty() && v != "0"
                        )
                    });
                    let non_fb_fetch_color_tex_read =
                        !has_pass_flag(pass_flags, pass_id, PASS_FLAG_SHADER_FB_FETCH)
                            && !force_explicit_barrier_rof;
                    let need_raster_order =
                        (has_pass_flag(pass_flags, pass_id, PASS_FLAG_COLOR_FEEDBACK)
                            && !non_fb_fetch_color_tex_read)
                            || (force_ds_ro && has_pass_flag(pass_flags, pass_id, PASS_FLAG_SELF_FEEDBACK));
                    let uav_flag_bit = if has_pass_flag(pass_flags, pass_id, PASS_FLAG_UAV_WRITES) {
                        begin_pass_flags::HAS_UAV_WRITES
                    } else {
                        0
                    };
                    let begin_pass_flag_bits = if need_raster_order {
                        begin_pass_flags::RASTER_ORDER_FEEDBACK
                    } else {
                        0
                    } | vis_flag_bit | uav_flag_bit;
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
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        // inline_args[2]: bit 0 = raster-ordered feedback, bit 1 = visibility accumulate.
                        // inline_args[3..4]: visibilityResultBuffer GPU VA and size (0 when unused).
                        inline_args: [
                            u64::from(pass_id),
                            u64::from(unsplittable),
                            begin_pass_flag_bits,
                            vis_buf_va,
                            vis_buf_size,
                        ],
                    });
                    for &(ridx, va) in att_relocs.iter() {
                        if va == 0 {
                            continue;
                        }
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: 0,
                            expected_va: va,
                            access_flags: ACCESS_READ | ACCESS_WRITE,
                            reserved: 0,
                        });
                    }
                    if let Some((vidx, vis_va, vis_acc)) = vis_reloc {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: vidx,
                            offset_in_resource: 0,
                            expected_va: vis_va,
                            access_flags: vis_acc,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::EndPass { pass_id } => {
                    bindless_cs_writes.fill(0);
                    // A barrier inside the pass clears the history of the attachments although the
                    // draws after it write them again: the next reader has to wait for those.
                    if commands[cur_pass_first_cmd..]
                        .iter()
                        .any(|c| c.opcode == CommandOpcode::Barrier as u16 && c.pass_id == pass_id)
                    {
                        if let Some(rp) = cur_pass_desc.map(|i| &arenas.pass_descs[i as usize]) {
                            for att in rp.color_attachments.iter().filter(|a| a.texture.id != 0) {
                                hazards.push_access_only_view(registry, att.texture, stage_mask::COLOR_OUTPUT, ACCESS_WRITE);
                                if let Some(tok) = att.resolve_texture {
                                    hazards.push_access_only_view(registry, tok, stage_mask::COLOR_OUTPUT, ACCESS_WRITE);
                                }
                            }
                            if let Some(ds) = &rp.depth_stencil_attachment {
                                hazards.push_access_only_view(registry, ds.texture, stage_mask::DEPTH_STENCIL, ACCESS_WRITE);
                                if let Some(tok) = ds.resolve_texture {
                                    hazards.push_access_only_view(registry, tok, stage_mask::DEPTH_STENCIL, ACCESS_WRITE);
                                }
                            }
                            if let Some(st) = pass_separate_stencil_for(pass_separate_stencil, pass_id) {
                                hazards.push_access_only_view(registry, st.texture, stage_mask::DEPTH_STENCIL, ACCESS_WRITE);
                            }
                            if let Some(sr_tok) = pass_stencil_resolve_for(pass_stencil_resolve, pass_id) {
                                hazards.push_access_only_view(registry, sr_tok, stage_mask::DEPTH_STENCIL, ACCESS_WRITE);
                            }
                        }
                    }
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
                    cur_pass_vis_buf_size = 0;
                    bump_pass_read_synced(pass_read_synced_gen, pass_read_synced_cur_gen);
                }
                PlannedOp::BindRenderPipeline { pipeline } => {
                    let (
                        pso,
                        mrt_ext,
                        linkage_ext,
                        ext2,
                        binning_ext,
                        ext2_bos,
                        fill_mode,
                        dyn_cull_override,
                        sds_va,
                        sds_dwords,
                        bin_sds_dwords,
                        sds_bo,
                    ) = match &arenas.render_pipelines[pipeline as usize] {
                        PlannedRenderPipelineEntry::Inline(idx) => {
                            let rp = &arenas.inline_render_pipelines[*idx as usize];
                            (
                                &rp.pso,
                                rp.mrt_ext.as_ref(),
                                rp.linkage_ext.as_ref(),
                                rp.ext2.as_ref(),
                                rp.binning_ext.as_ref(),
                                rp.ext2_bos.of(&arenas.tokens),
                                rp.fill_mode,
                                None,
                                rp.sds_va,
                                rp.sds_dwords,
                                rp.bin_sds_dwords,
                                rp.sds_bo,
                            )
                        }
                        PlannedRenderPipelineEntry::Cached {
                            prebuilt,
                            cull_mode,
                            front_facing_cw,
                            fill_mode,
                        } => (
                            &prebuilt.pso,
                            prebuilt.mrt_ext.as_ref(),
                            prebuilt.linkage_ext.as_ref(),
                            prebuilt.ext2.as_ref(),
                            prebuilt.binning_ext.as_ref(),
                            prebuilt.ext2_bos.as_slice(),
                            *fill_mode,
                            Some((*cull_mode, *front_facing_cw)),
                            prebuilt.sds_va,
                            prebuilt.sds_dwords,
                            prebuilt.bin_sds_dwords,
                            prebuilt.sds_bo,
                        ),
                    };
                    let vs_idx = ensure_res(pso.vs_shader, &mut resources, res_index_by_id)?;
                    let fs_idx = ensure_res(pso.fs_shader, &mut resources, res_index_by_id)?;
                    let vs_desc = resources[vs_idx as usize];
                    let fs_desc = resources[fs_idx as usize];
                    let vs_va = vs_desc.gpu_addr.va.checked_add(pso.vs_offset).ok_or(EmitStatus::BoundsOverflow)?;
                    let fs_va = fs_desc.gpu_addr.va.checked_add(pso.fs_offset).ok_or(EmitStatus::BoundsOverflow)?;
                    if pso.vs_offset > vs_desc.gpu_addr.size_bytes || pso.fs_offset > fs_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let mut sds_reloc: Option<(u32, u64, u64)> = None;
                    if sds_va != 0 {
                        let sds_bytes = if bin_sds_dwords > 0 {
                            u64::from((sds_dwords + 3) & !3) * 4 + u64::from(bin_sds_dwords) * 4
                        } else {
                            u64::from(sds_dwords) * 4
                        };
                        let Some(tok) = sds_bo.filter(|t| t.id != 0) else {
                            return Err(EmitStatus::InvalidArgument.into());
                        };
                        let sidx = ensure_res(tok, &mut resources, res_index_by_id)?;
                        let sdesc = resources[sidx as usize];
                        let Some(off) = sds_va.checked_sub(sdesc.gpu_addr.va) else {
                            return Err(EmitStatus::BoundsOverflow.into());
                        };
                        if off.checked_add(sds_bytes).is_none_or(|end| end > sdesc.gpu_addr.size_bytes) {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                        sds_reloc = Some((sidx, off, sds_va));
                    }
                    ext2_relocs.clear();
                    for &tok in ext2_bos {
                        if tok.id != 0 {
                            let ridx = ensure_res(tok, &mut resources, res_index_by_id)?;
                            let rva = resources[ridx as usize].gpu_addr.va;
                            ext2_relocs.push((ridx, rva));
                        }
                    }
                    let mut pl = pso.to_payload(vs_va, fs_va);
                    if let Some((cm, ffcw)) = dyn_cull_override {
                        pl.cull_mode = cm;
                        pl.front_facing_cw = u32::from(ffcw);
                    }
                    pl.fill_mode = fill_mode;
                    while payload.len() % 8 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&pl as *const native_metal_schema::NmRenderPipelinePayload).cast::<u8>(),
                            core::mem::size_of::<native_metal_schema::NmRenderPipelinePayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    let mut pay_len = raw.len() as u32;
                    if mrt_ext.is_some() || linkage_ext.is_some() || ext2.is_some() || binning_ext.is_some() {
                        let ext_pl = if let Some(ext) = mrt_ext {
                            ext.to_payload()
                        } else {
                            let mut mrts = [native_metal_schema::NmRenderPipelineMrtState::default(); 8];
                            for m in &mut mrts {
                                m.ps_output_regid = 0xFC;
                            }
                            let mrt_count = if pso.mrt0_format != 0 { 1 } else { 0 };
                            mrts[0] = native_metal_schema::NmRenderPipelineMrtState {
                                pixel_format: pso.mrt0_format,
                                color_write_mask: (pso.color_write_mask & 0xF) as u8,
                                blend_enable: u8::from(pso.blend_enable),
                                src_rgb_factor: pso.src_rgb_factor as u8,
                                dst_rgb_factor: pso.dst_rgb_factor as u8,
                                rgb_blend_op: pso.rgb_blend_op as u8,
                                src_alpha_factor: pso.src_alpha_factor as u8,
                                dst_alpha_factor: pso.dst_alpha_factor as u8,
                                alpha_blend_op: pso.alpha_blend_op as u8,
                                ps_output_regid: (pso.ps_output_regid & 0xFF) as u8,
                                ps_output_half: u8::from((pso.fs_flags & (1 << 2)) != 0),
                                reserved: 0,
                            };
                            NmRenderPipelineMrtExtPayload {
                                mrt_count,
                                fs_depth_regid: 0xFC,
                                fs_smask_regid: 0xFC,
                                flags: 0,
                                mrts,
                            }
                        };
                        let ext_raw = unsafe {
                            core::slice::from_raw_parts(
                                (&ext_pl as *const NmRenderPipelineMrtExtPayload).cast::<u8>(),
                                core::mem::size_of::<NmRenderPipelineMrtExtPayload>(),
                            )
                        };
                        payload.extend_from_slice(ext_raw);
                        pay_len += ext_raw.len() as u32;
                    }
                    if linkage_ext.is_some() || ext2.is_some() || binning_ext.is_some() {
                        let link_default;
                        let link_ptr: *const NmRenderPipelineLinkageExtPayload = match linkage_ext {
                            Some(lp) => lp as *const _,
                            None => {
                                link_default = NmRenderPipelineLinkageExtPayload::default();
                                &link_default as *const _
                            }
                        };
                        let link_raw = unsafe {
                            core::slice::from_raw_parts(
                                link_ptr.cast::<u8>(),
                                core::mem::size_of::<NmRenderPipelineLinkageExtPayload>(),
                            )
                        };
                        payload.extend_from_slice(link_raw);
                        pay_len += link_raw.len() as u32;
                    }
                    if ext2.is_some() || binning_ext.is_some() {
                        let ext2_default;
                        let ext2_ptr: *const NmRenderPipelineExt2Payload = match ext2 {
                            Some(ep) => ep as *const _,
                            None => {
                                ext2_default = NmRenderPipelineExt2Payload::default();
                                &ext2_default as *const _
                            }
                        };
                        let ext2_raw = unsafe {
                            core::slice::from_raw_parts(
                                ext2_ptr.cast::<u8>(),
                                core::mem::size_of::<NmRenderPipelineExt2Payload>(),
                            )
                        };
                        payload.extend_from_slice(ext2_raw);
                        pay_len += ext2_raw.len() as u32;
                    }
                    if let Some(bin_pl) = binning_ext {
                        let bin_raw = unsafe {
                            core::slice::from_raw_parts(
                                (bin_pl as *const NmRenderPipelineBinningExtPayload).cast::<u8>(),
                                core::mem::size_of::<NmRenderPipelineBinningExtPayload>(),
                            )
                        };
                        payload.extend_from_slice(bin_raw);
                        pay_len += bin_raw.len() as u32;
                    }
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BindRenderPipeline as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [vs_va, fs_va, sds_va, u64::from(sds_dwords), u64::from(bin_sds_dwords)],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: vs_idx,
                        offset_in_resource: pso.vs_offset,
                        expected_va: vs_va,
                        access_flags: ACCESS_EXEC,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: fs_idx,
                        offset_in_resource: pso.fs_offset,
                        expected_va: fs_va,
                        access_flags: ACCESS_EXEC,
                        reserved: 0,
                    });
                    if let Some((sidx, soff, sva)) = sds_reloc {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: sidx,
                            offset_in_resource: soff,
                            expected_va: sva,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                    }
                    for &(ridx, rva) in ext2_relocs.iter() {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: 0,
                            expected_va: rva,
                            access_flags: ACCESS_READ | ACCESS_WRITE,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::SetViewportScissor {
                    viewport,
                    scissor,
                    viewport_index,
                    flags,
                } => {
                    let pl = viewport.to_payload_with_flags(scissor, viewport_index, flags);
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&pl as *const native_metal_schema::NmViewportScissorPayload).cast::<u8>(),
                            core::mem::size_of::<native_metal_schema::NmViewportScissorPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetViewportScissor as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: [u64::from(viewport_index), 1, 0, 0, 0],
                    });
                }
                PlannedOp::SetViewportsScissors { entries } => {
                    let entries = entries.of(&arenas.viewports);
                    if entries.is_empty() || entries.len() > 16 {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let count = entries.len() as u32;
                    for &(vp, sc, idx, vp_flags) in entries {
                        let mut pl = vp.to_payload_with_flags(sc, idx, vp_flags);
                        pl.viewport_count = count;
                        let raw = unsafe {
                            core::slice::from_raw_parts(
                                (&pl as *const native_metal_schema::NmViewportScissorPayload).cast::<u8>(),
                                core::mem::size_of::<native_metal_schema::NmViewportScissorPayload>(),
                            )
                        };
                        payload.extend_from_slice(raw);
                    }
                    let pay_len = (payload.len() as u32) - pay_off;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetViewportScissor as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [0, u64::from(count), 0, 0, 0],
                    });
                }
                PlannedOp::SetVertexBuffers {
                    bindings,
                    binding_sizes,
                    attrs,
                } => {
                    let bindings = bindings.of(&arenas.vb_bindings);
                    let binding_sizes = binding_sizes.of(&arenas.vb_sizes);
                    let attrs = attrs.of(&arenas.vb_attrs);
                    let mut pl = NmVertexInputPayload {
                        binding_count: bindings.len() as u32,
                        attr_count: attrs.len() as u32,
                        reserved0: 0,
                        reserved1: 0,
                        ..NmVertexInputPayload::default()
                    };
                    vb_relocs.clear();
                    for (i, b) in bindings.iter().enumerate() {
                        let ridx = ensure_res(b.buffer, &mut resources, res_index_by_id)?;
                        let rdesc = resources[ridx as usize];
                        // C1-P2: require non-zero remaining VBO size.
                        if b.offset >= rdesc.gpu_addr.size_bytes {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                        // C1-P1.1: register VBO read hazard so prior compute/blit writes emit barrier.
                        emit_barrier_if_needed(
                            hazards,
                            &mut commands,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            b.buffer,
                            stage_mask::VERTEX,
                            ACCESS_READ,
                        );
                        let va = rdesc.gpu_addr.va.checked_add(b.offset).ok_or(EmitStatus::BoundsOverflow)?;
                        let rem = rdesc.gpu_addr.size_bytes - b.offset;
                        let clamped_sz = if !binding_sizes.is_empty() {
                            let explicit_sz = binding_sizes.get(i).copied().unwrap_or(0);
                            if explicit_sz == 0 || explicit_sz > rem {
                                return Err(EmitStatus::BoundsOverflow.into());
                            }
                            explicit_sz
                        } else {
                            rem
                        };
                        pl.bindings[i] = NmVertexBufferBinding {
                            va,
                            size_bytes: clamped_sz,
                            stride: b.stride,
                            step_function: u32::from(b.per_instance),
                        };
                        vb_relocs.push((ridx, b.offset, va));
                    }
                    for (i, a) in attrs.iter().enumerate() {
                        pl.attrs[i] = NmVertexAttributeDesc {
                            buffer_index: a.buffer_index,
                            offset: a.offset,
                            vertex_format: a.format as u32,
                            dst_regid: a.dst_regid,
                        };
                    }
                    while payload.len() % 8 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&pl as *const NmVertexInputPayload).cast::<u8>(),
                            core::mem::size_of::<NmVertexInputPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetVertexBuffers as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: [bindings.len() as u64, attrs.len() as u64, 0, 0, 0],
                    });
                    for &(ridx, off, va) in vb_relocs.iter() {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: off,
                            expected_va: va,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::SetDepthStencilState { ds } => {
                    let pl = ds.to_payload();
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&pl as *const native_metal_schema::NmDepthStencilPayload).cast::<u8>(),
                            core::mem::size_of::<native_metal_schema::NmDepthStencilPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetDepthStencilState as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: [0; 5],
                    });
                }
                PlannedOp::SetDepthBias {
                    depth_bias,
                    slope_scale,
                    clamp,
                    depth_clip_clamp,
                    flags,
                } => {
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetDepthBias as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            u64::from(depth_bias.to_bits()) | (u64::from(slope_scale.to_bits()) << 32),
                            u64::from(clamp.to_bits()) | (u64::from(u32::from(depth_clip_clamp)) << 32),
                            u64::from(flags),
                            0,
                            0,
                        ],
                    });
                }
                PlannedOp::SetVisibilityResult { mode, offset } => {
                    if cur_pass_id == 0 {
                        return Err(PlanError::PassNotOpen);
                    }
                    if mode != VisibilityResultMode::Disabled
                        && (cur_pass_vis_buf_size < 8
                            || (offset & 7) != 0
                            || offset.checked_add(8).is_none_or(|end| end > cur_pass_vis_buf_size))
                    {
                        return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                    }
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetVisibilityResult as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [u64::from(mode as u32), offset, 0, 0, 0],
                    });
                }
                PlannedOp::SetBlendColor { rgba } => {
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetBlendColor as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            u64::from(rgba[0].to_bits()) | (u64::from(rgba[1].to_bits()) << 32),
                            u64::from(rgba[2].to_bits()) | (u64::from(rgba[3].to_bits()) << 32),
                            0,
                            0,
                            0,
                        ],
                    });
                }
                PlannedOp::SetGraphicsConstants {
                    stage,
                    dst_off_vec4s,
                    bytes,
                } => {
                    let bytes = bytes.of(&arenas.bytes);
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let pay_len = bytes.len() as u32;
                    payload.extend_from_slice(&bytes);
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetGraphicsConstants as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [u64::from(stage), u64::from(dst_off_vec4s), 0, 0, 0],
                    });
                }
                PlannedOp::SetGraphicsConstantsIndirect {
                    stage,
                    dst_off_vec4s,
                    buffer,
                    offset,
                    num_vec4s,
                } => {
                    let ridx = ensure_res(buffer, &mut resources, &mut *res_index_by_id)?;
                    let rdesc = resources[ridx as usize];
                    let byte_len = u64::from(num_vec4s) * 16;
                    let end = offset
                        .checked_add(byte_len)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > rdesc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let va = rdesc
                        .gpu_addr
                        .va
                        .checked_add(offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if (va & 63) != 0 || (dst_off_vec4s & 3) != 0 || (num_vec4s & 3) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    // CP_LOAD_STATE6 SS6_INDIRECT reads constants via CP/HLSQ from DDR
                    // (bypassing dirty L2 UCHE writes), so require ALL_COMMANDS.
                    let _ = stage;
                    emit_barrier_if_needed(
                        &mut *hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        buffer,
                        stage_mask::ALL_COMMANDS,
                        ACCESS_READ,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetGraphicsConstants as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: ridx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            u64::from(stage),
                            u64::from(dst_off_vec4s),
                            va,
                            u64::from(num_vec4s),
                            0,
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: ridx,
                        offset_in_resource: offset,
                        expected_va: va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                }
                PlannedOp::SetGraphicsBindless {
                    slot,
                    pool,
                    offset,
                    slice_bytes,
                    referenced_resources,
                } => {
                    let referenced_resources = referenced_resources.of(&arenas.resource_refs);
                    if (offset & 0x3Fu64) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    let ridx = ensure_res(pool, &mut resources, res_index_by_id)?;
                    let rdesc = resources[ridx as usize];
                    let req_bytes = if slice_bytes > 0 { slice_bytes } else { 64 };
                    let slice_end = offset
                        .checked_add(req_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if offset >= rdesc.gpu_addr.size_bytes || slice_end > rdesc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let va = rdesc
                        .gpu_addr
                        .va
                        .checked_add(offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if (va & 0x3Fu64) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    let bl_stage = if slot == 1 {
                        stage_mask::FRAGMENT
                    } else {
                        stage_mask::VERTEX | stage_mask::FRAGMENT
                    };
                    if cur_pass_id == 0
                        || mark_pass_read_synced(pass_read_synced_gen, *pass_read_synced_cur_gen, ridx)
                    {
                        emit_barrier_if_needed(
                            hazards,
                            &mut commands,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            pool,
                            bl_stage,
                            ACCESS_READ,
                        );
                    }
                    ref_indices.clear();
                    let mut bl_has_write = false;
                    for &(tok, access) in referenced_resources {
                        let idx = ensure_res(tok, &mut resources, res_index_by_id)?;
                        if !skip_relocs {
                            ref_indices.push((idx, access));
                        }
                        if (access & ACCESS_WRITE) != 0 {
                            bl_has_write = true;
                            bump_pass_read_synced(pass_read_synced_gen, pass_read_synced_cur_gen);
                            emit_barrier_if_needed(
                                hazards,
                                &mut commands,
                                cur_pass_id,
                                cur_pass_unsplittable,
                                tok,
                                bl_stage,
                                access,
                            );
                        } else if cur_pass_id == 0
                            || mark_pass_read_synced(
                                pass_read_synced_gen,
                                *pass_read_synced_cur_gen,
                                idx,
                            )
                        {
                            emit_barrier_if_needed(
                                hazards,
                                &mut commands,
                                cur_pass_id,
                                cur_pass_unsplittable,
                                tok,
                                bl_stage,
                                access,
                            );
                        }
                    }
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetGraphicsBindless as u16,
                        flags: if bl_has_write {
                            base_flags | command_flags::HAS_UAV_WRITE
                        } else {
                            base_flags
                        },
                        pass_id: cur_pass_id,
                        resource_start: ridx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [u64::from(slot), va, req_bytes, 0, 0],
                    });
                    if !skip_relocs {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: offset,
                            expected_va: va,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                        for &(idx, access) in ref_indices.iter() {
                            relocs.push(NmRelocEntry {
                                command_index: cmd_idx,
                                resource_index: idx,
                                offset_in_resource: 0,
                                expected_va: resources[idx as usize].gpu_addr.va,
                                access_flags: access,
                                reserved: 0,
                            });
                        }
                    }
                }
                PlannedOp::SetComputeBindless {
                    slot,
                    pool,
                    offset,
                    slice_bytes,
                    referenced_resources,
                } => {
                    let referenced_resources = referenced_resources.of(&arenas.resource_refs);
                    if registry.has_pending_ubwc_flag_inits() {
                        for &(tok, _) in referenced_resources {
                            if let Some(tgt) = registry.ubwc_flag_init_target(tok.id) {
                                if !ubwc_flags_initialized.contains(&tgt.owner_token.id) {
                                    if in_concurrent_compute {
                                        flush_concurrent_compute(
                                            hazards,
                                            pending_concurrent_compute,
                                        );
                                    }
                                    ensure_ubwc_flag_init(
                                        tok,
                                        false,
                                        false,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                            }
                        }
                    }
                    if (offset & 0x3Fu64) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    let ridx = ensure_res(pool, &mut resources, res_index_by_id)?;
                    let rdesc = resources[ridx as usize];
                    let req_bytes = if slice_bytes > 0 { slice_bytes } else { 64 };
                    let slice_end = offset
                        .checked_add(req_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if offset >= rdesc.gpu_addr.size_bytes || slice_end > rdesc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let va = rdesc
                        .gpu_addr
                        .va
                        .checked_add(offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if (va & 0x3Fu64) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    emit_compute_barrier_or_defer(
                        hazards,
                        &mut commands,
                        pending_concurrent_compute,
                        in_concurrent_compute,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        pool,
                        stage_mask::COMPUTE,
                        ACCESS_READ,
                    );
                    ref_indices.clear();
                    let slot_writes = &mut bindless_cs_writes[slot as usize];
                    *slot_writes = 0;
                    for &(tok, access) in referenced_resources {
                        let idx = ensure_res(tok, &mut resources, res_index_by_id)?;
                        // bl_ref_writes also marks SSBOs. Even a heap buffer can have
                        // texture barrier hints, so classify the view, not its backing.
                        if matches!(tok.kind, k if k == ResourceKind::Texture2D as u16
                            || k == ResourceKind::TextureView as u16
                            || k == ResourceKind::ExternalIoSurface as u16
                            || k == ResourceKind::ExternalDmaBuf as u16)
                        {
                            *slot_writes |= cs_write_flags(tok, access);
                        }
                        ref_indices.push((idx, access));
                        emit_compute_barrier_or_defer(
                            hazards,
                            &mut commands,
                            pending_concurrent_compute,
                            in_concurrent_compute,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            tok,
                            stage_mask::COMPUTE,
                            access,
                        );
                    }
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetComputeBindless as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: ridx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [u64::from(slot), va, 0, 0, 0],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: ridx,
                        offset_in_resource: offset,
                        expected_va: va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    for &(idx, access) in ref_indices.iter() {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: idx,
                            offset_in_resource: 0,
                            expected_va: resources[idx as usize].gpu_addr.va,
                            access_flags: access,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::SetShaderUbo {
                    stage,
                    ubo_idx,
                    buffer,
                    offset,
                    size_bytes,
                } => {
                    if buffer.id == 0 || size_bytes == 0 {
                        commands.push(NmCommandRecord {
                            opcode: CommandOpcode::SetShaderUbo as u16,
                            flags: base_flags,
                            pass_id: cur_pass_id,
                            resource_start: 0,
                            resource_count: 0,
                            payload_offset: 0,
                            payload_bytes: 0,
                            inline_args: [u64::from(stage), u64::from(ubo_idx), 0, 0, 0],
                        });
                    } else {
                        let ridx = ensure_res(buffer, &mut resources, res_index_by_id)?;
                        let rdesc = resources[ridx as usize];
                        let end = offset.checked_add(size_bytes).ok_or(EmitStatus::BoundsOverflow)?;
                        if end > rdesc.gpu_addr.size_bytes {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                        // C1-P1.1: register UBO read hazard for compute->draw/dispatch visibility.
                        // Inside a render pass (stage 0/4), ST6_UBO reads go through SP/TP L2 UCHE
                        // just like SetGraphicsBindless, so deduplicate per pass in O(1).
                        let ubo_stage = match stage {
                            0 => stage_mask::VERTEX,
                            4 => stage_mask::FRAGMENT,
                            5 => stage_mask::COMPUTE,
                            _ => stage_mask::ALL_COMMANDS,
                        };
                        if cur_pass_id == 0
                            || (stage != 0 && stage != 4)
                            || mark_pass_read_synced(
                                pass_read_synced_gen,
                                *pass_read_synced_cur_gen,
                                ridx,
                            )
                        {
                            emit_barrier_if_needed(
                                hazards,
                                &mut commands,
                                cur_pass_id,
                                cur_pass_unsplittable,
                                buffer,
                                ubo_stage,
                                ACCESS_READ,
                            );
                        }
                        let va = rdesc.gpu_addr.va.checked_add(offset).ok_or(EmitStatus::BoundsOverflow)?;
                        let cmd_idx = commands.len() as u32;
                        commands.push(NmCommandRecord {
                            opcode: CommandOpcode::SetShaderUbo as u16,
                            flags: base_flags,
                            pass_id: cur_pass_id,
                            resource_start: ridx,
                            resource_count: 1,
                            payload_offset: 0,
                            payload_bytes: 0,
                            inline_args: [u64::from(stage), u64::from(ubo_idx), va, size_bytes, 0],
                        });
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: offset,
                            expected_va: va,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::SetFsPrefetch { payload: pf } => {
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&pf as *const NmFsPrefetchPayload).cast::<u8>(),
                            core::mem::size_of::<NmFsPrefetchPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SetFsPrefetch as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: [u64::from(pf.count), 0, 0, 0, 0],
                    });
                }
                PlannedOp::DrawPrimitives {
                    prim_type,
                    vertex_start,
                    vertex_count,
                    instance_count,
                    base_instance,
                } => {
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::DrawPrimitives as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            u64::from(prim_type as u32),
                            u64::from(vertex_start) | (u64::from(vertex_count) << 32),
                            u64::from(instance_count) | (u64::from(base_instance) << 32),
                            0,
                            0,
                        ],
                    });
                }
                PlannedOp::DrawIndexedPrimitives {
                    prim_type,
                    index_buffer,
                    index_offset,
                    index_type,
                    index_count,
                    instance_count,
                    vertex_offset,
                    base_instance,
                    prim_restart_flags,
                    prim_restart_index,
                } => {
                    let same_ib = matches!(last_ib_read, Some((tok, _)) if tok == index_buffer);
                    let ridx = if let Some((tok, cached_ridx)) = last_ib_read {
                        if tok == index_buffer {
                            cached_ridx
                        } else {
                            ensure_res(index_buffer, &mut resources, res_index_by_id)?
                        }
                    } else {
                        ensure_res(index_buffer, &mut resources, res_index_by_id)?
                    };
                    let rdesc = resources[ridx as usize];
                    let elem_bytes = match index_type {
                        IndexType::UInt16 => 2u64,
                        IndexType::UInt32 => 4u64,
                    };
                    let idx_bytes = u64::from(index_count)
                        .checked_mul(elem_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let end = index_offset
                        .checked_add(idx_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > rdesc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let idx_va = rdesc
                        .gpu_addr
                        .va
                        .checked_add(index_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    // C1-P2: validate final index buffer VA element alignment.
                    if (idx_va % elem_bytes) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    // C1-P1.1 / R15-3: consecutive DrawIndexedPrimitives reading the exact same
                    // index buffer with zero intervening ops cannot introduce a new hazard.
                    if !same_ib {
                        emit_barrier_if_needed(
                            hazards,
                            &mut commands,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            index_buffer,
                            stage_mask::VERTEX,
                            ACCESS_READ,
                        );
                        last_ib_read = Some((index_buffer, ridx));
                    }
                    let (pay_off, pay_len) = if prim_restart_flags != 0 {
                        while payload.len() % 4 != 0 {
                            payload.push(0);
                        }
                        let off = payload.len() as u32;
                        payload.extend_from_slice(&prim_restart_flags.to_le_bytes());
                        payload.extend_from_slice(&prim_restart_index.to_le_bytes());
                        (off, 8u32)
                    } else {
                        (0u32, 0u32)
                    };
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::DrawIndexedPrimitives as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: ridx,
                        resource_count: 1,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [
                            idx_va,
                            u64::from(prim_type as u32) | (u64::from(index_type as u32) << 32),
                            u64::from(index_count) | (u64::from(instance_count) << 32),
                            u64::from(vertex_offset as u32) | (u64::from(base_instance) << 32),
                            idx_bytes,
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: ridx,
                        offset_in_resource: index_offset,
                        expected_va: idx_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                }
                PlannedOp::DrawPrimitivesIndirect {
                    prim_type,
                    indirect_buffer,
                    indirect_offset,
                    draw_count,
                    stride,
                } => {
                    let ind_idx = ensure_res(indirect_buffer, &mut resources, res_index_by_id)?;
                    let ind_desc = resources[ind_idx as usize];
                    if draw_count == 0 {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    if (indirect_offset & 3) != 0 || stride < 16 || (stride & 3) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    // C1-P1.3: exact indirect span is (draw_count - 1) * stride + 16B record.
                    let total_bytes = u64::from(draw_count - 1)
                        .checked_mul(u64::from(stride))
                        .and_then(|v| v.checked_add(16))
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let end = indirect_offset
                        .checked_add(total_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > ind_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let ind_va = ind_desc
                        .gpu_addr
                        .va
                        .checked_add(indirect_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    // CP_DRAW_INDIRECT_MULTI reads indirect_buffer via CP PFP/ME directly from DDR
                    // (bypassing L2 UCHE), so require ALL_COMMANDS to flush UCHE + CP_WAIT_FOR_ME!
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        indirect_buffer,
                        stage_mask::ALL_COMMANDS,
                        ACCESS_READ,
                    );
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::DrawPrimitivesIndirect as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: ind_idx,
                        resource_count: 1,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [
                            ind_va,
                            u64::from(prim_type as u32) | (u64::from(draw_count) << 32),
                            u64::from(stride),
                            0,
                            0,
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: ind_idx,
                        offset_in_resource: indirect_offset,
                        expected_va: ind_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                }
                PlannedOp::DrawIndexedPrimitivesIndirect {
                    prim_type,
                    index_buffer,
                    index_offset,
                    index_type,
                    indirect_buffer,
                    indirect_offset,
                    draw_count,
                    stride,
                    prim_restart_flags,
                    prim_restart_index,
                } => {
                    let ib_idx = ensure_res(index_buffer, &mut resources, res_index_by_id)?;
                    let ind_idx = ensure_res(indirect_buffer, &mut resources, res_index_by_id)?;
                    let ib_desc = resources[ib_idx as usize];
                    let ind_desc = resources[ind_idx as usize];
                    let elem_bytes = match index_type {
                        IndexType::UInt16 => 2u64,
                        IndexType::UInt32 => 4u64,
                    };
                    if draw_count == 0 {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    if (index_offset % elem_bytes) != 0 || (indirect_offset & 3) != 0 || stride < 20 || (stride & 3) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    if index_offset >= ib_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    // C1-P1.3: exact indexed indirect span is (draw_count - 1) * stride + 20B record.
                    let total_ind_bytes = u64::from(draw_count - 1)
                        .checked_mul(u64::from(stride))
                        .and_then(|v| v.checked_add(20))
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let ind_end = indirect_offset
                        .checked_add(total_ind_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if ind_end > ind_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let idx_va = ib_desc
                        .gpu_addr
                        .va
                        .checked_add(index_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if (idx_va % elem_bytes) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    let ind_va = ind_desc
                        .gpu_addr
                        .va
                        .checked_add(indirect_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let max_indices = ((ib_desc.gpu_addr.size_bytes - index_offset) / elem_bytes)
                        .min(u64::from(u32::MAX)) as u32;
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        index_buffer,
                        stage_mask::VERTEX,
                        ACCESS_READ,
                    );
                    // CP_DRAW_INDIRECT_MULTI reads indirect_buffer via CP PFP/ME directly from DDR
                    // (bypassing L2 UCHE), so require ALL_COMMANDS to flush UCHE + CP_WAIT_FOR_ME!
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        indirect_buffer,
                        stage_mask::ALL_COMMANDS,
                        ACCESS_READ,
                    );
                    let (pay_off, pay_len) = if prim_restart_flags != 0 {
                        while payload.len() % 4 != 0 {
                            payload.push(0);
                        }
                        let off = payload.len() as u32;
                        payload.extend_from_slice(&prim_restart_flags.to_le_bytes());
                        payload.extend_from_slice(&prim_restart_index.to_le_bytes());
                        (off, 8u32)
                    } else {
                        (0u32, 0u32)
                    };
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::DrawIndexedPrimitivesIndirect as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [
                            idx_va,
                            ind_va,
                            u64::from(prim_type as u32) | (u64::from(index_type as u32) << 32),
                            u64::from(max_indices) | (u64::from(draw_count) << 32),
                            u64::from(stride),
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: ib_idx,
                        offset_in_resource: index_offset,
                        expected_va: idx_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: ind_idx,
                        offset_in_resource: indirect_offset,
                        expected_va: ind_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                }
                PlannedOp::BindComputePipeline { pipeline } => {
                    let PlannedComputePipeline {
                        shader_token,
                        shader_offset,
                        constlen_vec4s,
                        full_regs,
                        half_regs,
                        branchstack,
                        reflection,
                        pvtmem_bo,
                    } = arenas.compute_pipelines[pipeline as usize];
                    let r_idx = ensure_res(shader_token, &mut resources, res_index_by_id)?;
                    let desc = resources[r_idx as usize];
                    let va = desc
                        .gpu_addr
                        .va
                        .checked_add(shader_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if shader_offset > desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let mut pvt_reloc: Option<(u32, u64)> = None;
                    let mut refl_eff = reflection;
                    if let Some(pbo) = pvtmem_bo {
                        if pbo.id != 0 {
                            let pidx = ensure_res(pbo, &mut resources, res_index_by_id)?;
                            let pva = resources[pidx as usize].gpu_addr.va;
                            if let Some(ref mut r) = refl_eff {
                                if r.pvtmem_va == 0 {
                                    r.pvtmem_va = pva;
                                }
                            }
                            pvt_reloc = Some((pidx, pva));
                        }
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        shader_token,
                        stage_mask::COMPUTE,
                        ACCESS_EXEC,
                    );
                    let (pay_off, pay_len) = if let Some(refl) = refl_eff {
                        while payload.len() % 8 != 0 {
                            payload.push(0);
                        }
                        let off = payload.len() as u32;
                        let raw = unsafe {
                            core::slice::from_raw_parts(
                                (&refl as *const ComputePipelineReflectionPayload).cast::<u8>(),
                                core::mem::size_of::<ComputePipelineReflectionPayload>(),
                            )
                        };
                        payload.extend_from_slice(raw);
                        (off, raw.len() as u32)
                    } else {
                        (0u32, 0u32)
                    };
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BindComputePipeline as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: r_idx,
                        resource_count: 1,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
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
                    if let Some((pidx, pva)) = pvt_reloc {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: pidx,
                            offset_in_resource: 0,
                            expected_va: pva,
                            access_flags: ACCESS_READ | ACCESS_WRITE,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::DispatchCompute {
                    groups,
                    local_size,
                    last_local_size,
                    bindless_pool,
                    bound_resources,
                    push_constants,
                } => {
                    let bound_resources = bound_resources.of(&arenas.resource_refs);
                    let push_constants = push_constants.of(&arenas.bytes);
                    if registry.has_pending_ubwc_flag_inits() {
                        for &(tok, _) in bound_resources {
                            if let Some(tgt) = registry.ubwc_flag_init_target(tok.id) {
                                if !ubwc_flags_initialized.contains(&tgt.owner_token.id) {
                                    if in_concurrent_compute {
                                        flush_concurrent_compute(
                                            hazards,
                                            pending_concurrent_compute,
                                        );
                                    }
                                    ensure_ubwc_flag_init(
                                        tok,
                                        false,
                                        false,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                            }
                        }
                    }
                    let mut bindless_va = 0u64;
                    let mut bindless_ridx = None;
                    if let Some(pool) = bindless_pool {
                        bindless_cs_writes[0] = 0; // Inline pool replaces descriptor slot 0.
                        let idx = ensure_res(pool, &mut resources, res_index_by_id)?;
                        bindless_va = resources[idx as usize].gpu_addr.va;
                        bindless_ridx = Some(idx);
                        emit_compute_barrier_or_defer(
                            hazards,
                            &mut commands,
                            pending_concurrent_compute,
                            in_concurrent_compute,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            pool,
                            stage_mask::COMPUTE,
                            ACCESS_READ,
                        );
                    }
                    bound_indices.clear();
                    let mut write_flags = bindless_cs_writes.iter()
                        .fold(declared_cs_writes, |a, b| a | b);
                    for &(tok, mask) in bound_resources {
                        let ridx = ensure_res(tok, &mut resources, res_index_by_id)?;
                        write_flags |= cs_write_flags(tok, mask);
                        if !skip_relocs {
                            bound_indices.push((ridx, mask));
                        }
                        emit_compute_barrier_or_defer(
                            hazards,
                            &mut commands,
                            pending_concurrent_compute,
                            in_concurrent_compute,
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
                        flags: base_flags | write_flags,
                        pass_id: cur_pass_id,
                        resource_start: bindless_ridx.unwrap_or(0),
                        resource_count: u32::from(bindless_ridx.is_some()),
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [
                            u64::from(groups[0]) | (u64::from(groups[1]) << 32),
                            u64::from(groups[2])
                                | (u64::from(last_local_size[0] & 0xFFFF) << 32)
                                | (u64::from(last_local_size[1] & 0xFFFF) << 48),
                            u64::from(local_size[0]) | (u64::from(local_size[1]) << 32),
                            u64::from(local_size[2])
                                | (u64::from(last_local_size[2] & 0xFFFF) << 32),
                            bindless_va,
                        ],
                    });
                    if !skip_relocs {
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
                        for &(ridx, mask) in bound_indices.iter() {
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
                }
                PlannedOp::DispatchComputeIndirect {
                    indirect_buffer,
                    indirect_offset,
                    local_size,
                    num_workgroups_constid,
                    bindless_pool,
                    bound_resources,
                    push_constants,
                    scratch_buffer,
                } => {
                    let bound_resources = bound_resources.of(&arenas.resource_refs);
                    let push_constants = push_constants.of(&arenas.bytes);
                    if registry.has_pending_ubwc_flag_inits() {
                        for &(tok, _) in bound_resources {
                            if let Some(tgt) = registry.ubwc_flag_init_target(tok.id) {
                                if !ubwc_flags_initialized.contains(&tgt.owner_token.id) {
                                    if in_concurrent_compute {
                                        flush_concurrent_compute(
                                            hazards,
                                            pending_concurrent_compute,
                                        );
                                    }
                                    ensure_ubwc_flag_init(
                                        tok,
                                        false,
                                        false,
                                        hazards,
                                        &mut commands,
                                        &mut resources,
                                        res_index_by_id,
                                        &mut relocs,
                                        &mut ubwc_flags_initialized,
                                    )?;
                                }
                            }
                        }
                    }
                    let ind_idx = ensure_res(indirect_buffer, &mut resources, res_index_by_id)?;
                    let ind_desc = resources[ind_idx as usize];
                    if (indirect_offset & 3) != 0 {
                        return Err(EmitStatus::InvalidAlignment.into());
                    }
                    let mut scratch_va = 0u64;
                    let mut scratch_reloc: Option<(u32, u64, u64)> = None;
                    if let Some((sbo, soff)) = scratch_buffer {
                        if sbo.id != 0 {
                            let sidx = ensure_res(sbo, &mut resources, res_index_by_id)?;
                            let sdesc = resources[sidx as usize];
                            let send = soff.checked_add(16).ok_or(EmitStatus::BoundsOverflow)?;
                            if send > sdesc.gpu_addr.size_bytes {
                                return Err(EmitStatus::BoundsOverflow.into());
                            }
                            let sva = sdesc.gpu_addr.va.checked_add(soff).ok_or(EmitStatus::BoundsOverflow)?;
                            if (sva & 15) != 0 {
                                return Err(EmitStatus::InvalidAlignment.into());
                            }
                            scratch_va = sva;
                            scratch_reloc = Some((sidx, soff, sva));
                        }
                    }
                    // #237.1 & A-P0.5: CP_EXEC_CS_INDIRECT reads 12 bytes; when num_workgroups_constid
                    // is active without a 16B scratch buffer, SS6_INDIRECT reads 16 bytes directly.
                    let min_ind_bytes = if num_workgroups_constid != 0xFC
                        && num_workgroups_constid < 512
                        && scratch_va == 0
                    {
                        16u64
                    } else {
                        12u64
                    };
                    let ind_end = indirect_offset
                        .checked_add(min_ind_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if ind_end > ind_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let ind_va = ind_desc
                        .gpu_addr
                        .va
                        .checked_add(indirect_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    // CP_EXEC_CS_INDIRECT reads indirect_buffer via CP PFP/ME directly from DDR
                    // (Mesa TU_ACCESS_SYSMEM_READ: tu_cmd_buffer.cc:6097,6225). Tag TOP_OF_PIPE +
                    // res_hints bit 6 (64u = INDIRECT_READ) so pm4-a740 emits CACHE_CLEAN (0x31)
                    // + WFI without CACHE_INVALIDATE7 (keeping L2 UCHE hot across CS_IND).
                    // Only tag when a brand-new barrier was emitted (not merged into a prior
                    // non-indirect barrier); subsequent merges with non-indirect barriers clear
                    // bit 6 inside `merge_barrier_res_hints`.
                    let disable_ind_clean = disable_indirect_clean_only();
                    let before_ind_bar = commands.len();
                    emit_compute_barrier_or_defer(
                        hazards,
                        &mut commands,
                        pending_concurrent_compute,
                        in_concurrent_compute,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        indirect_buffer,
                        if disable_ind_clean {
                            stage_mask::ALL_COMMANDS
                        } else {
                            stage_mask::TOP_OF_PIPE
                        },
                        ACCESS_READ,
                    );
                    if !disable_ind_clean && commands.len() > before_ind_bar {
                        commands[before_ind_bar].inline_args[2] |= 64u64;
                    }
                    let mut bindless_va = 0u64;
                    let mut bindless_ridx = None;
                    if let Some(pool) = bindless_pool {
                        bindless_cs_writes[0] = 0; // Inline pool replaces descriptor slot 0.
                        let idx = ensure_res(pool, &mut resources, res_index_by_id)?;
                        bindless_va = resources[idx as usize].gpu_addr.va;
                        bindless_ridx = Some(idx);
                        emit_compute_barrier_or_defer(
                            hazards,
                            &mut commands,
                            pending_concurrent_compute,
                            in_concurrent_compute,
                            cur_pass_id,
                            cur_pass_unsplittable,
                            pool,
                            stage_mask::COMPUTE,
                            ACCESS_READ,
                        );
                    }
                    bound_indices.clear();
                    let mut write_flags = bindless_cs_writes.iter()
                        .fold(declared_cs_writes, |a, b| a | b);
                    for &(tok, mask) in bound_resources {
                        let ridx = ensure_res(tok, &mut resources, res_index_by_id)?;
                        write_flags |= cs_write_flags(tok, mask);
                        if !skip_relocs {
                            bound_indices.push((ridx, mask));
                        }
                        emit_compute_barrier_or_defer(
                            hazards,
                            &mut commands,
                            pending_concurrent_compute,
                            in_concurrent_compute,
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
                    while payload.len() % 4 != 0 {
                        payload.push(0);
                    }
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::DispatchComputeIndirect as u16,
                        flags: base_flags | write_flags,
                        pass_id: cur_pass_id,
                        resource_start: ind_idx,
                        resource_count: 1,
                        payload_offset: pay_off,
                        payload_bytes: pay_len,
                        inline_args: [
                            ind_va,
                            u64::from(local_size[0]) | (u64::from(local_size[1]) << 32),
                            u64::from(local_size[2]) | (u64::from(num_workgroups_constid) << 32),
                            bindless_va,
                            scratch_va,
                        ],
                    });
                    if !skip_relocs {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ind_idx,
                            offset_in_resource: indirect_offset,
                            expected_va: ind_va,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                        if let Some((sidx, soff, sva)) = scratch_reloc {
                            relocs.push(NmRelocEntry {
                                command_index: cmd_idx,
                                resource_index: sidx,
                                offset_in_resource: soff,
                                expected_va: sva,
                                access_flags: ACCESS_READ | ACCESS_WRITE,
                                reserved: 0,
                            });
                        }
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
                        for &(ridx, mask) in bound_indices.iter() {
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
                }
                PlannedOp::BlitFillBuffer {
                    dst,
                    dst_offset,
                    size_bytes,
                    fill_dword,
                } => {
                    let dst_idx = ensure_res(dst, &mut resources, res_index_by_id)?;
                    let desc = resources[dst_idx as usize];
                    let end = dst_offset
                        .checked_add(size_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > desc.gpu_addr.size_bytes {
                        eprintln!(
                            "[NM-V2-BOUNDS] BlitFillBuffer dst_off={} sz={} end={} bo_sz={}",
                            dst_offset, size_bytes, end, desc.gpu_addr.size_bytes
                        );
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let dst_va = desc
                        .gpu_addr
                        .va
                        .checked_add(dst_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    emit_barrier_if_needed(
                        hazards,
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
                    let src_idx = ensure_res(src, &mut resources, res_index_by_id)?;
                    let dst_idx = ensure_res(dst, &mut resources, res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    let src_end = src_offset
                        .checked_add(size_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let dst_end = dst_offset
                        .checked_add(size_bytes)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if src_end > src_desc.gpu_addr.size_bytes || dst_end > dst_desc.gpu_addr.size_bytes {
                        eprintln!(
                            "[NM-V2-BOUNDS] BlitCopyBuffer src_off={} src_sz={} dst_off={} dst_sz={} cp_sz={}",
                            src_offset, src_desc.gpu_addr.size_bytes, dst_offset, dst_desc.gpu_addr.size_bytes, size_bytes
                        );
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
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            src,
                            false,
                            false,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                        let dst_full_copy = dst_offset == 0 && size_bytes == dst_desc.gpu_addr.size_bytes;
                        ensure_ubwc_flag_init(
                            dst,
                            false,
                            dst_full_copy,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        hazards,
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
                    let dst_idx = ensure_res(dst, &mut resources, res_index_by_id)?;
                    let desc = resources[dst_idx as usize];
                    validate_ubwc_usage(&desc, 1)?;
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            dst,
                            false,
                            true,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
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
                    rot_mode,
                } => {
                    let src_idx = ensure_res(src, &mut resources, res_index_by_id)?;
                    let dst_idx = ensure_res(dst, &mut resources, res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    validate_ubwc_usage(&src_desc, 1)?;
                    validate_ubwc_usage(&dst_desc, 1)?;
                    let (dst_w, dst_h) = if rot_mode == 1 || rot_mode == 3 {
                        (height, width)
                    } else {
                        (width, height)
                    };
                    // Contract 7: A2D UBWC layout transitions derive flag-plane geometry from
                    // full surface dims; reject partial sub-rect copies on UBWC surfaces honestly.
                    if (src_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                        && (width != src_desc.width || height != src_desc.height))
                        || (dst_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                            && (dst_w != dst_desc.width || dst_h != dst_desc.height))
                    {
                        note_reject_detail(format!(
                            "BlitCopyTexture ubwc subrect copy={}x{} src=(lay={} {}x{} fmt={}) dst=(lay={} {}x{} fmt={})",
                            width, height, src_desc.layout, src_desc.width, src_desc.height, src_desc.pixel_format,
                            dst_desc.layout, dst_desc.width, dst_desc.height, dst_desc.pixel_format
                        ));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            src,
                            false,
                            false,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                        ensure_ubwc_flag_init(
                            dst,
                            false,
                            dst_w == dst_desc.width && dst_h == dst_desc.height,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let src_explicit_ubwc =
                        if src_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                            registry.explicit_ubwc(src_desc.token.id)
                        } else {
                            None
                        };
                    let dst_explicit_ubwc =
                        if dst_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                            registry.explicit_ubwc(dst_desc.token.id)
                        } else {
                            None
                        };
                    let (ct_pay_off, ct_pay_bytes) =
                        if src_explicit_ubwc.is_some() || dst_explicit_ubwc.is_some() {
                            while payload.len() % 8 != 0 {
                                payload.push(0);
                            }
                            let off = payload.len() as u32;
                            let sp = src_explicit_ubwc.map(|m| m.pixel_va).unwrap_or(0);
                            let sf = src_explicit_ubwc.map(|m| m.flag_va).unwrap_or(0);
                            let dp = dst_explicit_ubwc.map(|m| m.pixel_va).unwrap_or(0);
                            let df = dst_explicit_ubwc.map(|m| m.flag_va).unwrap_or(0);
                            let sfp = src_explicit_ubwc.map(|m| m.flag_pitch).unwrap_or(0);
                            let sfl = src_explicit_ubwc.map(|m| m.flag_layer_size).unwrap_or(0);
                            let dfp = dst_explicit_ubwc.map(|m| m.flag_pitch).unwrap_or(0);
                            let dfl = dst_explicit_ubwc.map(|m| m.flag_layer_size).unwrap_or(0);
                            payload.extend_from_slice(&sp.to_le_bytes());
                            payload.extend_from_slice(&sf.to_le_bytes());
                            payload.extend_from_slice(&dp.to_le_bytes());
                            payload.extend_from_slice(&df.to_le_bytes());
                            payload.extend_from_slice(&sfp.to_le_bytes());
                            payload.extend_from_slice(&sfl.to_le_bytes());
                            payload.extend_from_slice(&dfp.to_le_bytes());
                            payload.extend_from_slice(&dfl.to_le_bytes());
                            (off, 48u32)
                        } else {
                            (0u32, 0u32)
                        };
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitCopyTexture as u16,
                        flags: base_flags
                            | (u16::from(rot_mode & 3)
                                << native_metal_schema::command_flags::BLIT_ROTATE_SHIFT),
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: ct_pay_off,
                        payload_bytes: ct_pay_bytes,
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
                PlannedOp::BlitCopyTextureRect {
                    src,
                    src_byte_offset,
                    src_width,
                    src_height,
                    src_stride,
                    src_x,
                    src_y,
                    dst,
                    dst_byte_offset,
                    dst_width,
                    dst_height,
                    dst_stride,
                    dst_x,
                    dst_y,
                    copy_width,
                    copy_height,
                } => {
                    let src_idx = ensure_res(src, &mut resources, res_index_by_id)?;
                    let dst_idx = ensure_res(dst, &mut resources, res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    validate_ubwc_usage(&src_desc, 1)?;
                    validate_ubwc_usage(&dst_desc, 1)?;
                    let eff_src_w = if src_width != 0 { src_width } else { src_desc.width };
                    let eff_src_h = if src_height != 0 { src_height } else { src_desc.height };
                    let eff_src_stride = if src_stride != 0 { src_stride } else { src_desc.stride_bytes };
                    let eff_dst_w = if dst_width != 0 { dst_width } else { dst_desc.width };
                    let eff_dst_h = if dst_height != 0 { dst_height } else { dst_desc.height };
                    let eff_dst_stride = if dst_stride != 0 { dst_stride } else { dst_desc.stride_bytes };
                    if copy_width == 0
                        || copy_height == 0
                        || eff_src_w == 0
                        || eff_src_h == 0
                        || eff_dst_w == 0
                        || eff_dst_h == 0
                        || eff_src_stride == 0
                        || eff_dst_stride == 0
                    {
                        return Err(PlanError::Emit(EmitStatus::InvalidArgument));
                    }
                    if u64::from(src_x) + u64::from(copy_width) > u64::from(eff_src_w)
                        || u64::from(src_y) + u64::from(copy_height) > u64::from(eff_src_h)
                        || u64::from(dst_x) + u64::from(copy_width) > u64::from(eff_dst_w)
                        || u64::from(dst_y) + u64::from(copy_height) > u64::from(eff_dst_h)
                    {
                        return Err(PlanError::Emit(EmitStatus::BoundsOverflow));
                    }
                    if src_byte_offset >= src_desc.gpu_addr.size_bytes
                        || dst_byte_offset >= dst_desc.gpu_addr.size_bytes
                    {
                        return Err(PlanError::Emit(EmitStatus::BoundsOverflow));
                    }
                    if (src_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                        && (src_byte_offset != 0
                            || eff_src_w != src_desc.width
                            || eff_src_h != src_desc.height))
                        || (dst_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16
                            && (dst_byte_offset != 0
                                || eff_dst_w != dst_desc.width
                                || eff_dst_h != dst_desc.height))
                    {
                        note_reject_detail(format!(
                            "BlitCopyTextureRect ubwc geom mismatch src=(off={} lay={} {}x{} desc={}x{}) dst=(off={} lay={} {}x{} desc={}x{})",
                            src_byte_offset, src_desc.layout, eff_src_w, eff_src_h, src_desc.width, src_desc.height,
                            dst_byte_offset, dst_desc.layout, eff_dst_w, eff_dst_h, dst_desc.width, dst_desc.height
                        ));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    let src_va = src_desc
                        .gpu_addr
                        .va
                        .checked_add(src_byte_offset)
                        .ok_or(PlanError::Emit(EmitStatus::BoundsOverflow))?;
                    let dst_va = dst_desc
                        .gpu_addr
                        .va
                        .checked_add(dst_byte_offset)
                        .ok_or(PlanError::Emit(EmitStatus::BoundsOverflow))?;
                    let dst_full_overwrite = dst_byte_offset == 0
                        && dst_x == 0
                        && dst_y == 0
                        && eff_dst_w == dst_desc.width
                        && eff_dst_h == dst_desc.height
                        && copy_width == dst_desc.width
                        && copy_height == dst_desc.height;
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            src,
                            false,
                            false,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                        ensure_ubwc_flag_init(
                            dst,
                            false,
                            dst_full_overwrite,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let src_explicit_ubwc =
                        if src_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                            registry.explicit_ubwc(src_desc.token.id)
                        } else {
                            None
                        };
                    let dst_explicit_ubwc =
                        if dst_desc.layout == native_metal_schema::ImageLayout::Ubwc4 as u16 {
                            registry.explicit_ubwc(dst_desc.token.id)
                        } else {
                            None
                        };
                    while payload.len() % 8 != 0 {
                        payload.push(0);
                    }
                    let ct_pay_off = payload.len() as u32;
                    let sp = src_explicit_ubwc.map(|m| m.pixel_va).unwrap_or(0);
                    let sf = src_explicit_ubwc.map(|m| m.flag_va).unwrap_or(0);
                    let dp = dst_explicit_ubwc.map(|m| m.pixel_va).unwrap_or(0);
                    let df = dst_explicit_ubwc.map(|m| m.flag_va).unwrap_or(0);
                    let sfp = src_explicit_ubwc.map(|m| m.flag_pitch).unwrap_or(0);
                    let sfl = src_explicit_ubwc.map(|m| m.flag_layer_size).unwrap_or(0);
                    let dfp = dst_explicit_ubwc.map(|m| m.flag_pitch).unwrap_or(0);
                    let dfl = dst_explicit_ubwc.map(|m| m.flag_layer_size).unwrap_or(0);
                    payload.extend_from_slice(&sp.to_le_bytes());
                    payload.extend_from_slice(&sf.to_le_bytes());
                    payload.extend_from_slice(&dp.to_le_bytes());
                    payload.extend_from_slice(&df.to_le_bytes());
                    payload.extend_from_slice(&sfp.to_le_bytes());
                    payload.extend_from_slice(&sfl.to_le_bytes());
                    payload.extend_from_slice(&dfp.to_le_bytes());
                    payload.extend_from_slice(&dfl.to_le_bytes());
                    payload.extend_from_slice(&eff_src_w.to_le_bytes());
                    payload.extend_from_slice(&eff_src_h.to_le_bytes());
                    payload.extend_from_slice(&src_x.to_le_bytes());
                    payload.extend_from_slice(&src_y.to_le_bytes());
                    payload.extend_from_slice(&eff_dst_w.to_le_bytes());
                    payload.extend_from_slice(&eff_dst_h.to_le_bytes());
                    payload.extend_from_slice(&dst_x.to_le_bytes());
                    payload.extend_from_slice(&dst_y.to_le_bytes());
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitCopyTexture as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: ct_pay_off,
                        payload_bytes: 80u32,
                        inline_args: [
                            src_va,
                            dst_va,
                            u64::from(copy_width) | (u64::from(copy_height) << 32),
                            u64::from(eff_src_stride) | (u64::from(eff_dst_stride) << 32),
                            u64::from(src_desc.pixel_format)
                                | (u64::from(dst_desc.pixel_format) << 16)
                                | (u64::from(src_desc.layout) << 32)
                                | (u64::from(dst_desc.layout) << 48),
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: src_idx,
                        offset_in_resource: src_byte_offset,
                        expected_va: src_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: dst_byte_offset,
                        expected_va: dst_va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::BlitCopyBufferToTexture {
                    src_buf,
                    src_offset,
                    src_bytes_per_row,
                    dst_tex,
                    dst_tex_byte_offset,
                    dst_tex_width,
                    dst_tex_height,
                    dst_tex_stride,
                    origin_x,
                    origin_y,
                    copy_width,
                    copy_height,
                } => {
                    let src_idx = ensure_res(src_buf, &mut resources, res_index_by_id)?;
                    let dst_idx = ensure_res(dst_tex, &mut resources, res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    validate_ubwc_usage(&dst_desc, 1)?;
                    let bw = crate::layout::block_width(dst_desc.pixel_format);
                    let bh = crate::layout::block_height(dst_desc.pixel_format);
                    let bpp = crate::layout::block_size_bytes(dst_desc.pixel_format);
                    if bpp == 0 {
                        note_reject_detail(format!("BlitCopyBufferToTexture bpp=0 fmt={}", dst_desc.pixel_format));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    let eff_w = if dst_tex_width > 0 { dst_tex_width } else { dst_desc.width };
                    let eff_h = if dst_tex_height > 0 { dst_tex_height } else { dst_desc.height };
                    let eff_stride = if dst_tex_stride > 0 { dst_tex_stride } else { dst_desc.stride_bytes };
                    if u64::from(origin_x).saturating_add(u64::from(copy_width)) > u64::from(eff_w)
                        || u64::from(origin_y).saturating_add(u64::from(copy_height)) > u64::from(eff_h)
                    {
                        eprintln!(
                            "[NM-V2-BOUNDS] B2T rect orig=({},{}) copy=({}x{}) eff=({}x{}) fmt={} bw={} bh={}",
                            origin_x, origin_y, copy_width, copy_height, eff_w, eff_h, dst_desc.pixel_format, bw, bh
                        );
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let is_bc = bw > 1 || bh > 1;
                    // Origin on a block edge; a size that is not whole blocks covers the blocks it
                    // touches (Apple driver behaviour), which stay inside the texture's block grid.
                    if is_bc && ((origin_x % bw) != 0 || (origin_y % bh) != 0) {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    let copy_bx = (copy_width + bw - 1) / bw;
                    let copy_by = (copy_height + bh - 1) / bh;
                    let row_bytes = u64::from(copy_bx).saturating_mul(u64::from(bpp));
                    let end_x_blocks = (u64::from(origin_x)
                        + u64::from(copy_width)
                        + u64::from(bw - 1))
                        / u64::from(bw);
                    let min_tex_row = end_x_blocks.saturating_mul(u64::from(bpp));
                    if u64::from(src_bytes_per_row) < row_bytes
                        || eff_stride == 0
                        || u64::from(eff_stride) < min_tex_row
                    {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    let buf_span = u64::from(copy_by.saturating_sub(1))
                        .checked_mul(u64::from(src_bytes_per_row))
                        .and_then(|v| v.checked_add(row_bytes))
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if src_offset
                        .checked_add(buf_span)
                        .is_none_or(|e| e > src_desc.gpu_addr.size_bytes)
                    {
                        eprintln!(
                            "[NM-V2-BOUNDS] B2T src_buf off={} span={} bpr={} copy=({}x{}) bx={} by={} bpp={} bo_sz={} fmt={}",
                            src_offset, buf_span, src_bytes_per_row, copy_width, copy_height, copy_bx, copy_by, bpp, src_desc.gpu_addr.size_bytes, dst_desc.pixel_format
                        );
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    if dst_tex_byte_offset > dst_desc.gpu_addr.size_bytes {
                        eprintln!(
                            "[NM-V2-BOUNDS] B2T dst_tex_off={} bo_sz={}",
                            dst_tex_byte_offset, dst_desc.gpu_addr.size_bytes
                        );
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    if is_bc && dst_desc.layout == ImageLayout::Linear as u16 {
                        let end_y_blocks = (u64::from(origin_y)
                            + u64::from(copy_height)
                            + u64::from(bh - 1))
                            / u64::from(bh);
                        let tex_span = end_y_blocks
                            .saturating_sub(1)
                            .checked_mul(u64::from(eff_stride))
                            .and_then(|v| v.checked_add(min_tex_row))
                            .ok_or(EmitStatus::BoundsOverflow)?;
                        if dst_tex_byte_offset
                            .checked_add(tex_span)
                            .is_none_or(|e| e > dst_desc.gpu_addr.size_bytes)
                        {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                    }
                    if dst_desc.layout == ImageLayout::Ubwc4 as u16 && dst_tex_byte_offset != 0 {
                        note_reject_detail(format!(
                            "BlitCopyBufferToTexture ubwc off={} fmt={} {}x{} eff={}x{} copy={}x{}",
                            dst_tex_byte_offset, dst_desc.pixel_format, dst_desc.width, dst_desc.height,
                            eff_w, eff_h, copy_width, copy_height
                        ));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    let buf_va = src_desc
                        .gpu_addr
                        .va
                        .checked_add(src_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let tex_va = dst_desc
                        .gpu_addr
                        .va
                        .checked_add(dst_tex_byte_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if registry.has_pending_ubwc_flag_inits() {
                        let full_b2t = dst_tex_byte_offset == 0
                            && origin_x == 0
                            && origin_y == 0
                            && eff_w == dst_desc.width
                            && eff_h == dst_desc.height
                            && copy_width == dst_desc.width
                            && copy_height == dst_desc.height;
                        ensure_ubwc_flag_init(
                            dst_tex,
                            false,
                            full_b2t,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src_buf,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst_tex,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let dst_explicit_ubwc = if dst_desc.layout == ImageLayout::Ubwc4 as u16 {
                        registry.explicit_ubwc(dst_desc.token.id)
                    } else {
                        None
                    };
                    let (b2t_flags, b2t_inline) = if let Some(meta) = dst_explicit_ubwc {
                        (
                            1u32,
                            [
                                buf_va,
                                tex_va,
                                meta.pixel_va,
                                meta.flag_va,
                                u64::from(meta.flag_pitch) | (u64::from(meta.flag_layer_size) << 32),
                            ],
                        )
                    } else {
                        (0u32, [buf_va, tex_va, 0, 0, 0])
                    };
                    let cp = NmBufferTextureCopyPayload {
                        buf_va,
                        tex_va,
                        tex_size_bytes: dst_desc.gpu_addr.size_bytes - dst_tex_byte_offset,
                        buf_bytes_per_row: src_bytes_per_row,
                        tex_bytes_per_row: eff_stride,
                        tex_width: eff_w,
                        tex_height: eff_h,
                        origin_x,
                        origin_y,
                        copy_width,
                        copy_height,
                        pixel_format: dst_desc.pixel_format,
                        tex_layout: dst_desc.layout,
                        flags: b2t_flags,
                    };
                    while payload.len() % 8 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&cp as *const NmBufferTextureCopyPayload).cast::<u8>(),
                            core::mem::size_of::<NmBufferTextureCopyPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitCopyBufferToTexture as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: b2t_inline,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: src_idx,
                        offset_in_resource: src_offset,
                        expected_va: buf_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: dst_tex_byte_offset,
                        expected_va: tex_va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::BlitCopyTextureToBuffer {
                    src_tex,
                    src_tex_byte_offset,
                    src_tex_width,
                    src_tex_height,
                    src_tex_stride,
                    origin_x,
                    origin_y,
                    copy_width,
                    copy_height,
                    dst_buf,
                    dst_offset,
                    dst_bytes_per_row,
                } => {
                    let src_idx = ensure_res(src_tex, &mut resources, res_index_by_id)?;
                    let dst_idx = ensure_res(dst_buf, &mut resources, res_index_by_id)?;
                    let src_desc = resources[src_idx as usize];
                    let dst_desc = resources[dst_idx as usize];
                    validate_ubwc_usage(&src_desc, 1)?;
                    let bw = crate::layout::block_width(src_desc.pixel_format);
                    let bh = crate::layout::block_height(src_desc.pixel_format);
                    let bpp = crate::layout::block_size_bytes(src_desc.pixel_format);
                    if bpp == 0 {
                        note_reject_detail(format!("BlitCopyTextureToBuffer bpp=0 fmt={}", src_desc.pixel_format));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    let eff_w = if src_tex_width > 0 { src_tex_width } else { src_desc.width };
                    let eff_h = if src_tex_height > 0 { src_tex_height } else { src_desc.height };
                    let eff_stride = if src_tex_stride > 0 { src_tex_stride } else { src_desc.stride_bytes };
                    if u64::from(origin_x).saturating_add(u64::from(copy_width)) > u64::from(eff_w)
                        || u64::from(origin_y).saturating_add(u64::from(copy_height)) > u64::from(eff_h)
                    {
                        eprintln!(
                            "[NM-V2-BOUNDS] T2B rect orig=({},{}) copy=({}x{}) eff=({}x{}) fmt={}",
                            origin_x, origin_y, copy_width, copy_height, eff_w, eff_h, src_desc.pixel_format
                        );
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    let is_bc = bw > 1 || bh > 1;
                    // Origin on a block edge; a size that is not whole blocks covers the blocks it
                    // touches (Apple driver behaviour), which stay inside the texture's block grid.
                    if is_bc && ((origin_x % bw) != 0 || (origin_y % bh) != 0) {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    let copy_bx = (copy_width + bw - 1) / bw;
                    let copy_by = (copy_height + bh - 1) / bh;
                    let row_bytes = u64::from(copy_bx).saturating_mul(u64::from(bpp));
                    let end_x_blocks = (u64::from(origin_x)
                        + u64::from(copy_width)
                        + u64::from(bw - 1))
                        / u64::from(bw);
                    let min_tex_row = end_x_blocks.saturating_mul(u64::from(bpp));
                    if u64::from(dst_bytes_per_row) < row_bytes
                        || eff_stride == 0
                        || u64::from(eff_stride) < min_tex_row
                    {
                        return Err(EmitStatus::InvalidArgument.into());
                    }
                    let buf_span = u64::from(copy_by.saturating_sub(1))
                        .checked_mul(u64::from(dst_bytes_per_row))
                        .and_then(|v| v.checked_add(row_bytes))
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if dst_offset
                        .checked_add(buf_span)
                        .is_none_or(|e| e > dst_desc.gpu_addr.size_bytes)
                    {
                        eprintln!(
                            "[NM-V2-BOUNDS] T2B dst_buf off={} span={} bpr={} bo_sz={} fmt={}",
                            dst_offset, buf_span, dst_bytes_per_row, dst_desc.gpu_addr.size_bytes, src_desc.pixel_format
                        );
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    if src_tex_byte_offset > src_desc.gpu_addr.size_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    if is_bc && src_desc.layout == ImageLayout::Linear as u16 {
                        let end_y_blocks = (u64::from(origin_y)
                            + u64::from(copy_height)
                            + u64::from(bh - 1))
                            / u64::from(bh);
                        let tex_span = end_y_blocks
                            .saturating_sub(1)
                            .checked_mul(u64::from(eff_stride))
                            .and_then(|v| v.checked_add(min_tex_row))
                            .ok_or(EmitStatus::BoundsOverflow)?;
                        if src_tex_byte_offset
                            .checked_add(tex_span)
                            .is_none_or(|e| e > src_desc.gpu_addr.size_bytes)
                        {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                    }
                    if src_desc.layout == ImageLayout::Ubwc4 as u16 && src_tex_byte_offset != 0 {
                        note_reject_detail(format!(
                            "BlitCopyTextureToBuffer ubwc off={} fmt={} {}x{} eff={}x{} copy={}x{}",
                            src_tex_byte_offset, src_desc.pixel_format, src_desc.width, src_desc.height,
                            eff_w, eff_h, copy_width, copy_height
                        ));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    let tex_va = src_desc
                        .gpu_addr
                        .va
                        .checked_add(src_tex_byte_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    let buf_va = dst_desc
                        .gpu_addr
                        .va
                        .checked_add(dst_offset)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            src_tex,
                            false,
                            false,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        src_tex,
                        stage_mask::BLIT,
                        ACCESS_READ,
                    );
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        dst_buf,
                        stage_mask::BLIT,
                        ACCESS_WRITE,
                    );
                    let src_explicit_ubwc = if src_desc.layout == ImageLayout::Ubwc4 as u16 {
                        registry.explicit_ubwc(src_desc.token.id)
                    } else {
                        None
                    };
                    let (t2b_flags, t2b_inline) = if let Some(meta) = src_explicit_ubwc {
                        (
                            1u32,
                            [
                                buf_va,
                                tex_va,
                                meta.pixel_va,
                                meta.flag_va,
                                u64::from(meta.flag_pitch) | (u64::from(meta.flag_layer_size) << 32),
                            ],
                        )
                    } else {
                        (0u32, [buf_va, tex_va, 0, 0, 0])
                    };
                    let cp = NmBufferTextureCopyPayload {
                        buf_va,
                        tex_va,
                        tex_size_bytes: src_desc.gpu_addr.size_bytes - src_tex_byte_offset,
                        buf_bytes_per_row: dst_bytes_per_row,
                        tex_bytes_per_row: eff_stride,
                        tex_width: eff_w,
                        tex_height: eff_h,
                        origin_x,
                        origin_y,
                        copy_width,
                        copy_height,
                        pixel_format: src_desc.pixel_format,
                        tex_layout: src_desc.layout,
                        flags: t2b_flags,
                    };
                    while payload.len() % 8 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&cp as *const NmBufferTextureCopyPayload).cast::<u8>(),
                            core::mem::size_of::<NmBufferTextureCopyPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitCopyTextureToBuffer as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: t2b_inline,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: src_idx,
                        offset_in_resource: src_tex_byte_offset,
                        expected_va: tex_va,
                        access_flags: ACCESS_READ,
                        reserved: 0,
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: dst_idx,
                        offset_in_resource: dst_offset,
                        expected_va: buf_va,
                        access_flags: ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::BlitGenerateMipmaps {
                    texture,
                    mip_levels,
                    array_layers,
                } => {
                    let tex_idx = ensure_res(texture, &mut resources, res_index_by_id)?;
                    let desc = resources[tex_idx as usize];
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            texture,
                            false,
                            false,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    let is_tiled63 = desc.layout == ImageLayout::Tiled6_3 as u16;
                    let is_ubwc = desc.layout == ImageLayout::Ubwc4 as u16;
                    if (desc.layout != ImageLayout::Linear as u16 && !is_tiled63 && !is_ubwc)
                        || crate::layout::is_compressed_format(desc.pixel_format)
                        || desc.pixel_format == PixelFormat::Depth16Unorm as u16
                        || desc.pixel_format == PixelFormat::Depth32Float as u16
                        || desc.pixel_format == PixelFormat::Stencil8 as u16
                        || desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16
                    {
                        note_reject_detail(format!(
                            "BlitGenerateMipmaps bad lay={} fmt={} {}x{} mips={} arr={}",
                            desc.layout, desc.pixel_format, desc.width, desc.height, mip_levels, array_layers
                        ));
                        return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                    }
                    let (req_total_bo_bytes, mp_pitch0, mp_layer_sz, mp_pitchalign_shift) =
                        if is_ubwc {
                            let Some(u) = crate::layout::compute_ubwc4_layout(
                                desc.width,
                                desc.height,
                                desc.pixel_format,
                                1,
                                mip_levels,
                                array_layers,
                            ) else {
                                note_reject_detail(format!(
                                    "BlitGenerateMipmaps ubwc layout fail fmt={} {}x{} mips={} arr={}",
                                    desc.pixel_format, desc.width, desc.height, mip_levels, array_layers
                                ));
                                return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                            };
                            if desc.stride_bytes != u.pixel_pitch {
                                return Err(PlanError::Emit(EmitStatus::InvalidAlignment));
                            }
                            (
                                u.total_bo_bytes,
                                u.pixel_pitch,
                                u.pixel_layer_size,
                                u.pitchalign_rel + 6,
                            )
                        } else if is_tiled63 {
                            let Some(ml) = compute_tiled63_mip_layout_with_pitch0(
                                desc.width,
                                desc.height,
                                desc.pixel_format,
                                mip_levels,
                                array_layers,
                                desc.stride_bytes,
                            ) else {
                                note_reject_detail(format!(
                                    "BlitGenerateMipmaps tiled63 layout fail fmt={} {}x{} mips={} arr={} stride={}",
                                    desc.pixel_format, desc.width, desc.height, mip_levels, array_layers, desc.stride_bytes
                                ));
                                return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                            };
                            (
                                ml.total_bo_bytes,
                                ml.level_pitch[0],
                                ml.layer_size_bytes,
                                ml.pitchalign_shift,
                            )
                        } else {
                            let Some(ml) = compute_linear_mip_layout_with_pitch0(
                                desc.width,
                                desc.height,
                                desc.pixel_format,
                                mip_levels,
                                array_layers,
                                desc.stride_bytes,
                            ) else {
                                note_reject_detail(format!(
                                    "BlitGenerateMipmaps linear layout fail fmt={} {}x{} mips={} arr={} stride={}",
                                    desc.pixel_format, desc.width, desc.height, mip_levels, array_layers, desc.stride_bytes
                                ));
                                return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                            };
                            (
                                ml.total_bo_bytes,
                                ml.level_pitch[0],
                                ml.layer_size_bytes,
                                ml.pitchalign_shift,
                            )
                        };
                    if desc.gpu_addr.size_bytes < req_total_bo_bytes {
                        return Err(EmitStatus::BoundsOverflow.into());
                    }
                    if registry.has_pending_ubwc_flag_inits() {
                        ensure_ubwc_flag_init(
                            texture,
                            false,
                            false,
                            hazards,
                            &mut commands,
                            &mut resources,
                            res_index_by_id,
                            &mut relocs,
                            &mut ubwc_flags_initialized,
                        )?;
                    }
                    emit_barrier_if_needed(
                        hazards,
                        &mut commands,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        texture,
                        stage_mask::BLIT,
                        ACCESS_READ | ACCESS_WRITE,
                    );
                    let mp = NmMipmapGenPayload {
                        base_va: desc.gpu_addr.va,
                        total_size_bytes: desc.gpu_addr.size_bytes,
                        width0: desc.width,
                        height0: desc.height,
                        pitch0: mp_pitch0,
                        layer_size_bytes: mp_layer_sz,
                        pixel_format: desc.pixel_format,
                        layout: desc.layout,
                        mip_levels: mip_levels as u16,
                        array_layers: array_layers as u16,
                        pitchalign_shift: mp_pitchalign_shift,
                        flags: 0,
                    };
                    while payload.len() % 8 != 0 {
                        payload.push(0);
                    }
                    let pay_off = payload.len() as u32;
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (&mp as *const NmMipmapGenPayload).cast::<u8>(),
                            core::mem::size_of::<NmMipmapGenPayload>(),
                        )
                    };
                    payload.extend_from_slice(raw);
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::BlitGenerateMipmaps as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: tex_idx,
                        resource_count: 1,
                        payload_offset: pay_off,
                        payload_bytes: raw.len() as u32,
                        inline_args: [
                            desc.gpu_addr.va,
                            u64::from(mip_levels) | (u64::from(array_layers) << 32),
                            0,
                            0,
                            0,
                        ],
                    });
                    relocs.push(NmRelocEntry {
                        command_index: cmd_idx,
                        resource_index: tex_idx,
                        offset_in_resource: 0,
                        expected_va: desc.gpu_addr.va,
                        access_flags: ACCESS_READ | ACCESS_WRITE,
                        reserved: 0,
                    });
                }
                PlannedOp::SignalEvent {
                    event_buffer,
                    event_offset,
                    value,
                } => {
                    let mut event_va = 0u64;
                    let mut ev_ridx = None;
                    if let Some(buf) = event_buffer {
                        let ridx = ensure_res(buf, &mut resources, res_index_by_id)?;
                        let desc = resources[ridx as usize];
                        if (event_offset & 7) != 0 {
                            return Err(EmitStatus::InvalidAlignment.into());
                        }
                        if event_offset
                            .checked_add(8)
                            .is_none_or(|e| e > desc.gpu_addr.size_bytes)
                        {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                        event_va = desc
                            .gpu_addr
                            .va
                            .checked_add(event_offset)
                            .ok_or(EmitStatus::BoundsOverflow)?;
                        ev_ridx = Some(ridx);
                    }
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::SignalFence as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: ev_ridx.unwrap_or(0),
                        resource_count: u32::from(ev_ridx.is_some()),
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [event_va, value, 0, 0, 0],
                    });
                    if let Some(ridx) = ev_ridx {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: event_offset,
                            expected_va: event_va,
                            access_flags: ACCESS_WRITE,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::WaitEvent {
                    event_buffer,
                    event_offset,
                    value,
                    gpu_poll,
                } => {
                    let mut event_va = 0u64;
                    let mut ev_ridx = None;
                    if let Some(buf) = event_buffer {
                        if gpu_poll && value > u64::from(u32::MAX) {
                            note_reject_detail(format!("WaitEvent gpu_poll value={} > u32::MAX", value));
                            return Err(PlanError::Emit(EmitStatus::UnsupportedFeature));
                        }
                        let ridx = ensure_res(buf, &mut resources, res_index_by_id)?;
                        let desc = resources[ridx as usize];
                        if (event_offset & 7) != 0 {
                            return Err(EmitStatus::InvalidAlignment.into());
                        }
                        if event_offset
                            .checked_add(8)
                            .is_none_or(|e| e > desc.gpu_addr.size_bytes)
                        {
                            return Err(EmitStatus::BoundsOverflow.into());
                        }
                        event_va = desc
                            .gpu_addr
                            .va
                            .checked_add(event_offset)
                            .ok_or(EmitStatus::BoundsOverflow)?;
                        ev_ridx = Some(ridx);
                    }
                    let cmd_idx = commands.len() as u32;
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::WaitFence as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: ev_ridx.unwrap_or(0),
                        resource_count: u32::from(ev_ridx.is_some()),
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [event_va, value, u64::from(gpu_poll), 0, 0],
                    });
                    if let Some(ridx) = ev_ridx {
                        relocs.push(NmRelocEntry {
                            command_index: cmd_idx,
                            resource_index: ridx,
                            offset_in_resource: event_offset,
                            expected_va: event_va,
                            access_flags: ACCESS_READ,
                            reserved: 0,
                        });
                    }
                }
                PlannedOp::FenceSync {
                    is_signal,
                    src_stages,
                    dst_stages,
                    res_hints,
                } => {
                    let opcode = if is_signal {
                        CommandOpcode::SignalFence
                    } else {
                        CommandOpcode::WaitFence
                    };
                    let packed_stages = u64::from(src_stages) | (u64::from(dst_stages) << 32);
                    commands.push(NmCommandRecord {
                        opcode: opcode as u16,
                        flags: base_flags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args: [0, packed_stages, u64::from(res_hints), 0, 0],
                    });
                }
                PlannedOp::ExplicitBarrier {
                    flush_cache,
                    invalidate_cache,
                    fb_fetch_only,
                    cs_scope_hint,
                    cs_tex_scope,
                    src_stages,
                    dst_stages,
                    res_hints,
                } => {
                    bump_pass_read_synced(pass_read_synced_gen, pass_read_synced_cur_gen);
                    let mut bflags = base_flags;
                    if flush_cache {
                        bflags |= command_flags::REQUIRES_CACHE_FLUSH;
                    }
                    if invalidate_cache {
                        bflags |= command_flags::REQUIRES_CACHE_INVALIDATE;
                    }
                    let disable_cs_tex_mb = disable_cs_tex_membarrier();
                    let inline_args = if cs_scope_hint == 1 && cur_pass_id == 0 {
                        [
                            u64::from(stage_mask::COMPUTE),
                            u64::from(stage_mask::COMPUTE),
                            4u64,
                            0,
                            0,
                        ]
                    } else if cs_scope_hint == 2 && cur_pass_id == 0 {
                        [
                            u64::from(stage_mask::COMPUTE),
                            u64::from(stage_mask::COMPUTE),
                            16u64,
                            0,
                            0,
                        ]
                    } else if cs_tex_scope && cur_pass_id == 0 && !disable_cs_tex_mb {
                        // Compute encoder memoryBarrierWithScope/Resources including textures/heaps:
                        // tag [COMPUTE, COMPUTE, 1|2|128] (bit 7 = untracked explicit scope so dirty
                        // CCU still flushes conservatively, while clean-CCU A740 takes Fast Path A).
                        [
                            u64::from(stage_mask::COMPUTE),
                            u64::from(stage_mask::COMPUTE),
                            1u64 | 2u64 | 128u64,
                            0,
                            0,
                        ]
                    } else if !fb_fetch_only && src_stages != 0 && dst_stages != 0 {
                        [
                            u64::from(src_stages),
                            u64::from(dst_stages),
                            u64::from(res_hints),
                            0,
                            0,
                        ]
                    } else {
                        [u64::from(fb_fetch_only), 0, 0, 0, 0]
                    };
                    commands.push(NmCommandRecord {
                        opcode: CommandOpcode::Barrier as u16,
                        flags: bflags,
                        pass_id: cur_pass_id,
                        resource_start: 0,
                        resource_count: 0,
                        payload_offset: 0,
                        payload_bytes: 0,
                        inline_args,
                    });
                }
                PlannedOp::WriteTimestamp { dst, dst_offset } => {
                    let dst_idx = ensure_res(dst, &mut resources, res_index_by_id)?;
                    let desc = resources[dst_idx as usize];
                    let end = dst_offset
                        .checked_add(8)
                        .ok_or(EmitStatus::BoundsOverflow)?;
                    if end > desc.gpu_addr.size_bytes {
                        eprintln!(
                            "[NM-V2-BOUNDS] WriteTimestamp dst_off={} end={} bo_sz={}",
                            dst_offset, end, desc.gpu_addr.size_bytes
                        );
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
                            0, // no GPU event BO VA (FenceDep uses hdr.fences table)
                            dep.token.value,
                            0,
                            u64::from(fence_idx),
                            u64::from(dep.stage_mask),
                        ],
                    });
                }
                PlannedOp::PresentScanout { target } => {
                    let idx = ensure_res(target, &mut resources, res_index_by_id)?;
                    let desc = resources[idx as usize];
                    crate::layout::validate_gop_scanout_target(&desc)
                        .map_err(PlanError::InvalidFence)?;
                    emit_barrier_if_needed(
                        hazards,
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
                PlannedOp::PresentDrawable { target } => {
                    let idx = ensure_res(target, &mut resources, res_index_by_id)?;
                    let desc = resources[idx as usize];
                    crate::layout::validate_present_drawable_target(&desc)
                        .map_err(PlanError::InvalidFence)?;
                    emit_barrier_if_needed(
                        hazards,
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
                PlannedOp::UseResource { token, access_mask } => {
                    if cur_pass_id == 0 && registry.has_pending_ubwc_flag_inits() {
                        if let Some(tgt) = registry.ubwc_flag_init_target(token.id) {
                            if !ubwc_flags_initialized.contains(&tgt.owner_token.id) {
                                if in_concurrent_compute {
                                    flush_concurrent_compute(hazards, pending_concurrent_compute);
                                }
                                ensure_ubwc_flag_init(
                                    token,
                                    false,
                                    false,
                                    hazards,
                                    &mut commands,
                                    &mut resources,
                                    res_index_by_id,
                                    &mut relocs,
                                    &mut ubwc_flags_initialized,
                                )?;
                            }
                        }
                    }
                    // Bindless/heap residency declarations outside render passes represent shader
                    // accesses (COMPUTE|VERTEX|FRAGMENT); CCU/Blit/Indirect/Present ops emit their
                    // own non-shader stage barriers explicitly. Avoid poisoning hazards with
                    // ALL_COMMANDS (0xFF) which breaks L2 UCHE FastSync on shader-to-shader work.
                    let acc = access_mask & 0xFFFF;
                    declared_cs_writes |= cs_write_flags(token, acc);
                    let stg = if (access_mask & USE_RESOURCE_STAGE_COMPUTE) != 0 {
                        stage_mask::COMPUTE
                    } else if disable_useresource_sp_stages() {
                        stage_mask::ALL_COMMANDS
                    } else {
                        stage_mask::COMPUTE | stage_mask::VERTEX | stage_mask::FRAGMENT
                    };
                    emit_compute_barrier_or_defer(
                        hazards,
                        &mut commands,
                        pending_concurrent_compute,
                        in_concurrent_compute,
                        cur_pass_id,
                        cur_pass_unsplittable,
                        token,
                        stg,
                        acc,
                    );
                }
                PlannedOp::SetComputeConcurrent { concurrent } => {
                    bindless_cs_writes.fill(0);
                    if !concurrent {
                        declared_cs_writes = 0;
                        if in_concurrent_compute {
                            flush_concurrent_compute(hazards, pending_concurrent_compute);
                        }
                    }
                    in_concurrent_compute = concurrent;
                }
            }
        }
        if !pending_concurrent_compute.is_empty() {
            flush_concurrent_compute(hazards, pending_concurrent_compute);
        }

        if u32::try_from(commands.len()).is_err()
            || u32::try_from(resources.len()).is_err()
            || u32::try_from(relocs.len()).is_err()
            || u32::try_from(fences.len()).is_err()
            || u32::try_from(payload.len()).is_err()
        {
            return Err(PlanError::Emit(EmitStatus::OutOfCapacity));
        }
        drop(relocs);
        drop(resources);
        let resources = vecs.resources;
        let relocs = vecs.relocs;
        if let Some(cache_tracker) = cache_tracker {
            let live_reg = registry_opt.ok_or(PlanError::NeedsLiveRegistry)?;
            for (desc, access) in pending_cache_prep.drain(..) {
                let is_managed_nocopy = if scratch.managed_root_ids.is_empty() {
                    false
                } else if scratch.managed_root_ids.contains(&desc.token.id) {
                    true
                } else {
                    let mut cur = desc.token;
                    let mut found = false;
                    for _ in 0..8 {
                        if let Ok(meta) = live_reg.get_live(cur) {
                            if let Some(p) = meta.parent_token {
                                if scratch.managed_root_ids.contains(&p.id) {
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
                let act = cache_tracker.prepare_for_gpu_with_managed(&desc, access, is_managed_nocopy);
                match act {
                    CacheAction::MakeGpuVisible(_) => {
                        telemetry.cache_clean_calls += 1;
                        telemetry.cache_clean_bytes =
                            telemetry.cache_clean_bytes.saturating_add(desc.gpu_addr.size_bytes);
                        cache_actions.push(act);
                    }
                    CacheAction::MakeCpuVisible(_) => {
                        telemetry.cache_invalidate_calls += 1;
                        telemetry.cache_invalidate_bytes =
                            telemetry.cache_invalidate_bytes.saturating_add(desc.gpu_addr.size_bytes);
                        cache_actions.push(act);
                    }
                    CacheAction::None => {}
                }
            }
        }

        let saved_gf = self.explicit_leases.clone_global_write_filter();
        let saved_gif = self.explicit_leases.clone_global_import_filter();
        let mut taken_leases = core::mem::take(&mut self.explicit_leases);
        self.explicit_leases.reclaim_recent_from(&mut taken_leases);
        if saved_gf.is_some() {
            self.explicit_leases.set_global_write_filter(saved_gf);
        }
        if saved_gif.is_some() {
            self.explicit_leases.set_global_import_filter(saved_gif);
        }

        Ok(PreparedInProcessBatch {
            batch_id: self.batch_id,
            backend_kind: self.backend_kind,
            feature_bits: self.feature_bits,
            batch_flags: if large_2m_color_pass_count >= 2 {
                self.batch_flags | batch_flags::HAS_LARGE_PASS
            } else {
                self.batch_flags & !batch_flags::HAS_LARGE_PASS
            },
            address_space_generation: as_gen,
            commands,
            resources,
            relocs,
            fences,
            payload,
            leases: taken_leases,
            required_cache_actions: cache_actions,
            pending_cache_prep,
            telemetry,
            ubwc_flags_initialized,
        })
    }
}

/// Unserialized in-process batch produced in Phase 1 (locked) and serialized unlocked in Phase 2.
#[derive(Debug)]
pub struct PreparedInProcessBatch {
    pub batch_id: u64,
    backend_kind: BackendKind,
    feature_bits: u64,
    batch_flags: u32,
    pub address_space_generation: u64,
    commands: Vec<NmCommandRecord>,
    resources: Vec<NmResourceDescriptor>,
    relocs: Vec<NmRelocEntry>,
    fences: Vec<NmFenceDependency>,
    payload: Vec<u8>,
    pub leases: ResourceLeaseSet,
    pub required_cache_actions: Vec<CacheAction>,
    pub pending_cache_prep: Vec<(NmResourceDescriptor, u32)>,
    pub telemetry: BatchTelemetryStats,
    pub ubwc_flags_initialized: Vec<u64>,
}

const PASS_FLAG_SELF_FEEDBACK: u8 = 1 << 0;
const PASS_FLAG_UAV_WRITES: u8 = 1 << 1;
const PASS_FLAG_MIDPASS_BARRIER: u8 = 1 << 2;
const PASS_FLAG_FB_FETCH_BARRIER: u8 = 1 << 3;
const PASS_FLAG_COLOR_FEEDBACK: u8 = 1 << 4;
const PASS_FLAG_SHADER_FB_FETCH: u8 = 1 << 5;
const PASS_FLAG_EXPLICIT_TEX_BARRIER: u8 = 1 << 6;

#[inline]
fn set_pass_flag(flags: &mut Vec<u8>, pass_id: u32, bit: u8) {
    let idx = pass_id as usize;
    if idx >= flags.len() {
        flags.resize(idx + 1, 0);
    }
    flags[idx] |= bit;
}

#[inline]
fn has_pass_flag(flags: &[u8], pass_id: u32, bit: u8) -> bool {
    (flags.get(pass_id as usize).copied().unwrap_or(0) & bit) != 0
}

/// Reusable scratch storage for `CommandPlan::prepare_inprocess_in_place_with_scratch` (R14-1A).
/// Eliminates per-commit HashMap/BTreeMap/HazardTracker allocations across all processes.
#[derive(Debug, Default)]
pub struct PrepareScratch {
    res_index_by_id: crate::FxHashMap<(u64, u32), u32>,
    hazards: HazardTracker,
    pass_flags: Vec<u8>,
    pass_draw_counts: Vec<u32>,
    pass_ds_read_only: Vec<bool>,
    pass_depth_read_only: Vec<bool>,
    pass_stencil_read_only: Vec<bool>,
    scan_targets: Vec<(u64, u64, u64)>,
    scan_seen_dm: Vec<(u64, u32, u32)>,
    scan_seen_gen: u32,
    pending_concurrent_compute: Vec<(NmResourceToken, u32)>,
    pub resolved_meta: ResolvedBatchMeta,
    hoist_att_domains: Vec<(NmResourceToken, crate::resource::AliasDomain)>,
    hoist_seen: crate::FxHashMap<(u64, u32, u16, u16), usize>,
    hoist_targets: Vec<(NmResourceToken, u32, u32)>,
    ensure_res_dm: Vec<(u64, u32, u32, u32)>,
    ensure_res_gen: u32,
    pass_read_synced_gen: Vec<u32>,
    pass_read_synced_cur_gen: u32,
    ext2_relocs: Vec<(u32, u64)>,
    vb_relocs: Vec<(u32, u64, u64)>,
    ref_indices: Vec<(u32, u32)>,
    bound_indices: Vec<(u32, u32)>,
    att_relocs: Vec<(u32, u64)>,
    gmem_checks: Vec<PassGmemAttachment>,
    resolve_descs: Vec<NmResourceDescriptor>,
    resolve_atts: Vec<NmRenderPassAttachmentDesc>,
    /// R15-1: Verified `StorageModeManaged`-only NoCopy root BO token IDs for this commit.
    /// Populated under device lock by the FFI caller right before `prepare_inprocess_in_place_with_scratch`.
    pub managed_root_ids: crate::FxHashSet<u64>,
}

impl PrepareScratch {
    pub fn reset(&mut self, est_res: usize, pass_cap: usize) {
        self.resolved_meta.clear();
        self.reset_keeping_meta(est_res, pass_cap);
    }

    pub fn reset_keeping_meta(&mut self, est_res: usize, pass_cap: usize) {
        if !self.res_index_by_id.is_empty() {
            self.res_index_by_id.clear();
        }
        if self.res_index_by_id.capacity() < est_res {
            self.res_index_by_id.reserve(est_res);
        }
        self.hazards.clear();
        self.pass_flags.clear();
        let need_passes = pass_cap.max(8);
        self.pass_flags.resize(need_passes, 0);
        self.pass_draw_counts.clear();
        self.pass_draw_counts.resize(need_passes, 0);
        self.pass_ds_read_only.clear();
        self.pass_ds_read_only.resize(need_passes, false);
        self.pass_depth_read_only.clear();
        self.pass_depth_read_only.resize(need_passes, false);
        self.pass_stencil_read_only.clear();
        self.pass_stencil_read_only.resize(need_passes, false);
        clear_and_cap(&mut self.scan_targets);
        clear_and_cap(&mut self.pending_concurrent_compute);
        clear_and_cap(&mut self.hoist_att_domains);
        if !self.hoist_seen.is_empty() {
            self.hoist_seen.clear();
        }
        clear_and_cap(&mut self.hoist_targets);
        if self.pass_read_synced_gen.capacity() > 4096 {
            self.pass_read_synced_gen = Vec::new();
            self.pass_read_synced_cur_gen = 0;
        }
        clear_and_cap(&mut self.ext2_relocs);
        clear_and_cap(&mut self.vb_relocs);
        clear_and_cap(&mut self.ref_indices);
        clear_and_cap(&mut self.bound_indices);
        clear_and_cap(&mut self.att_relocs);
        clear_and_cap(&mut self.gmem_checks);
        clear_and_cap(&mut self.resolve_descs);
        clear_and_cap(&mut self.resolve_atts);
    }
}

/// Pooled output `Vec`s carried from Phase 1 (`prepare_batch_impl`) through Phase 2
/// (`serialize_inprocess_into_with_recycle`) and returned to `DeviceInner::prepared_vecs_pool`
/// so steady-state commits perform zero per-batch `Vec` allocations.
#[derive(Debug, Default)]
pub struct PreparedVecs {
    pub resources: Vec<NmResourceDescriptor>,
    pub pending_cache_prep: Vec<(NmResourceDescriptor, u32)>,
    pub commands: Vec<NmCommandRecord>,
    pub relocs: Vec<NmRelocEntry>,
    pub fences: Vec<NmFenceDependency>,
    pub payload: Vec<u8>,
}

impl PreparedVecs {
    pub fn prepare_for_batch(&mut self, est_res: usize, est_ops: usize) {
        self.prepare_for_batch_ex(est_res, est_ops, false);
    }

    pub fn prepare_for_batch_ex(&mut self, est_res: usize, est_ops: usize, skip_relocs: bool) {
        self.resources.clear();
        if self.resources.capacity() < est_res {
            self.resources.reserve(est_res);
        }
        self.pending_cache_prep.clear();
        if self.pending_cache_prep.capacity() < est_res {
            self.pending_cache_prep.reserve(est_res);
        }
        self.commands.clear();
        if self.commands.capacity() < est_ops {
            self.commands.reserve(est_ops);
        }
        self.relocs.clear();
        if !skip_relocs {
            let est_relocs = est_ops.saturating_mul(2);
            if self.relocs.capacity() < est_relocs {
                self.relocs.reserve(est_relocs);
            }
        }
        self.fences.clear();
        self.payload.clear();
        let est_payload = est_ops.saturating_mul(64);
        if self.payload.capacity() < est_payload {
            self.payload.reserve(est_payload);
        }
    }

    pub fn clear_for_pool(&mut self) {
        self.resources.clear();
        self.pending_cache_prep.clear();
        self.commands.clear();
        self.relocs.clear();
        self.fences.clear();
        self.payload.clear();
    }

    pub fn fits_pool_budget(&self) -> bool {
        self.resources.capacity() <= 8192
            && self.pending_cache_prep.capacity() <= 8192
            && self.commands.capacity() <= 32768
            && self.relocs.capacity() <= 65536
            && self.fences.capacity() <= 256
            && self.payload.capacity() <= 4 * 1024 * 1024
    }
}

impl PreparedInProcessBatch {
    /// Collect unique `SetGraphicsBindless` descriptor-pool BO tokens referenced by this batch
    /// (typically 1..4 arena BOs) that are also present in `self.leases` (so their CPU mappings
    /// remain safely pinned if `dedup_graphics_bindless_by_content` runs unlocked in Phase 2).
    pub fn collect_pinned_bindless_tokens(&self, out: &mut Vec<NmResourceToken>) {
        out.clear();
        let mut last: Option<(u64, u32)> = None;
        for cmd in &self.commands {
            if cmd.opcode != CommandOpcode::SetGraphicsBindless as u16 {
                continue;
            }
            let Some(rdesc) = self.resources.get(cmd.resource_start as usize) else {
                continue;
            };
            let tok = rdesc.token;
            let key = (tok.id, tok.generation);
            if last == Some(key) {
                continue;
            }
            last = Some(key);
            if !out.iter().any(|t| t.id == tok.id && t.generation == tok.generation)
                && self.leases.contains_token(tok.id, tok.generation)
            {
                out.push(tok);
            }
        }
    }

    /// Commit-time content deduplication for `SetGraphicsBindless` slices:
    /// after `_runCommitTimeUboCopies` has finalized all Tier-2 argbuf TP pointer descriptors,
    /// consecutive binds on the same `(pass_id, slot)` with identical slice contents (`<= 8192 B`)
    /// reuse the prior slice's GPU VA so `pm4-a740` skips redundant `SP_GFX_BINDLESS_BASE[slot]`
    /// + `SP_UPDATE_CNTL` flushes.
    pub fn dedup_graphics_bindless_by_content<F>(&mut self, mut get_cpu: F) -> usize
    where
        F: FnMut(NmResourceToken) -> Option<(*const u8, usize)>,
    {
        #[derive(Clone, Copy)]
        struct PrevSlice {
            va: u64,
            ridx: u32,
            off: usize,
            ptr: *const u8,
            len: usize,
        }
        let mut cur_pass: u32 = 0;
        let mut last_slot: [Option<PrevSlice>; 8] = [None; 8];
        let mut cached_bo: Option<(u64, u32, *const u8, usize)> = None;
        let mut deduped: usize = 0;
        let mut reloc_cursor: usize = 0;

        for cmd_idx in 0..self.commands.len() {
            let op = self.commands[cmd_idx].opcode;
            if op == CommandOpcode::BeginPass as u16 || op == CommandOpcode::EndPass as u16 {
                cur_pass = if op == CommandOpcode::BeginPass as u16 {
                    self.commands[cmd_idx].pass_id
                } else {
                    0
                };
                last_slot = [None; 8];
                continue;
            }
            if op != CommandOpcode::SetGraphicsBindless as u16 || cur_pass == 0 {
                continue;
            }
            let slot = self.commands[cmd_idx].inline_args[0] as usize;
            let va = self.commands[cmd_idx].inline_args[1];
            let slice_len = self.commands[cmd_idx].inline_args[2] as usize;
            if slot >= 8 || slice_len == 0 || slice_len > 8192 {
                if slot < 8 {
                    last_slot[slot] = None;
                }
                continue;
            }
            let ridx = self.commands[cmd_idx].resource_start;
            let Some(rdesc) = self.resources.get(ridx as usize) else {
                last_slot[slot] = None;
                continue;
            };
            if va < rdesc.gpu_addr.va {
                last_slot[slot] = None;
                continue;
            }
            let off = (va - rdesc.gpu_addr.va) as usize;
            let bo_ptr = match cached_bo {
                Some((id, tgen, p, l))
                    if id == rdesc.token.id && tgen == rdesc.token.generation =>
                {
                    Some((p, l))
                }
                _ => {
                    let res = get_cpu(rdesc.token);
                    if let Some((p, l)) = res {
                        cached_bo = Some((rdesc.token.id, rdesc.token.generation, p, l));
                    }
                    res
                }
            };
            let Some((base_ptr, bo_len)) = bo_ptr else {
                last_slot[slot] = None;
                continue;
            };
            if base_ptr.is_null() || off.checked_add(slice_len).is_none_or(|e| e > bo_len) {
                last_slot[slot] = None;
                continue;
            }
            let cur_ptr = unsafe { base_ptr.add(off) };
            if let Some(prev) = last_slot[slot] {
                if prev.va == va {
                    continue;
                }
                if prev.len == slice_len {
                    let same = unsafe {
                        core::slice::from_raw_parts(prev.ptr, slice_len)
                            == core::slice::from_raw_parts(cur_ptr, slice_len)
                    };
                    if same {
                        self.commands[cmd_idx].inline_args[1] = prev.va;
                        self.commands[cmd_idx].resource_start = prev.ridx;
                        while reloc_cursor < self.relocs.len()
                            && self.relocs[reloc_cursor].command_index < cmd_idx as u32
                        {
                            reloc_cursor += 1;
                        }
                        if reloc_cursor < self.relocs.len()
                            && self.relocs[reloc_cursor].command_index == cmd_idx as u32
                            && self.relocs[reloc_cursor].resource_index == ridx
                            && self.relocs[reloc_cursor].expected_va == va
                        {
                            self.relocs[reloc_cursor].resource_index = prev.ridx;
                            self.relocs[reloc_cursor].offset_in_resource = prev.off as u64;
                            self.relocs[reloc_cursor].expected_va = prev.va;
                        }
                        deduped += 1;
                        continue;
                    }
                }
            }
            last_slot[slot] = Some(PrevSlice {
                va,
                ridx,
                off,
                ptr: cur_ptr,
                len: slice_len,
            });
        }
        deduped
    }

    #[inline]
    pub fn backend_kind(&self) -> BackendKind {
        self.backend_kind
    }

    #[inline]
    pub fn feature_bits(&self) -> u64 {
        self.feature_bits
    }

    #[inline]
    pub fn batch_flags(&self) -> u32 {
        self.batch_flags
    }

    #[inline]
    pub fn commands(&self) -> &[NmCommandRecord] {
        &self.commands
    }

    #[inline]
    pub fn resources(&self) -> &[NmResourceDescriptor] {
        &self.resources
    }

    #[inline]
    pub fn relocs(&self) -> &[NmRelocEntry] {
        &self.relocs
    }

    #[inline]
    pub fn fences(&self) -> &[NmFenceDependency] {
        &self.fences
    }

    #[inline]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// P1: Zero-copy finish for in-process emission via `NmCommandBatchView` (skips `wire_buf`
    /// allocation & 5-table memcpy completely while returning `PreparedVecs` to the pool).
    pub fn into_frozen_zero_copy(self) -> (FrozenBatch, PreparedVecs) {
        let command_count = self.commands.len();
        let vecs = PreparedVecs {
            resources: self.resources,
            pending_cache_prep: self.pending_cache_prep,
            commands: self.commands,
            relocs: self.relocs,
            fences: self.fences,
            payload: self.payload,
        };
        (
            FrozenBatch {
                batch_id: self.batch_id,
                address_space_generation: self.address_space_generation,
                batch_bytes: Vec::new(),
                leases: self.leases,
                required_cache_actions: self.required_cache_actions,
                command_count,
                telemetry: self.telemetry,
                ubwc_flags_initialized: self.ubwc_flags_initialized,
            },
            vecs,
        )
    }

    pub fn serialize_inprocess(self) -> Result<FrozenBatch, PlanError> {
        let (frozen, _) = self.serialize_inprocess_into(Vec::new())?;
        Ok(frozen)
    }

    pub fn serialize_inprocess_into(
        self,
        mut batch_bytes: Vec<u8>,
    ) -> Result<(FrozenBatch, PreparedVecs), PlanError> {
        let command_count = self.commands.len();
        serialize_command_batch_inprocess_into(
            self.backend_kind,
            self.feature_bits,
            self.batch_flags,
            self.address_space_generation,
            self.batch_id,
            &self.commands,
            &self.resources,
            &self.relocs,
            &self.fences,
            &self.payload,
            &mut batch_bytes,
        )?;
        let vecs = PreparedVecs {
            resources: self.resources,
            pending_cache_prep: self.pending_cache_prep,
            commands: self.commands,
            relocs: self.relocs,
            fences: self.fences,
            payload: self.payload,
        };
        Ok((
            FrozenBatch {
                batch_id: self.batch_id,
                address_space_generation: self.address_space_generation,
                batch_bytes,
                leases: self.leases,
                required_cache_actions: self.required_cache_actions,
                command_count,
                telemetry: self.telemetry,
                ubwc_flags_initialized: self.ubwc_flags_initialized,
            },
            vecs,
        ))
    }
}

/// Phase 5 lightweight per-batch telemetry counters (zero-overhead integer tallies).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BatchTelemetryStats {
    pub gmem_pass_count: u64,
    pub gmem_fused_pass_count: u64,
    pub sysmem_pass_count: u64,
    pub ubwc_pass_count: u64,
    pub depth_pass_count: u64,
    pub cache_clean_calls: u64,
    pub cache_clean_bytes: u64,
    pub cache_invalidate_calls: u64,
    pub cache_invalidate_bytes: u64,
}

fn single_draw_load_store_prefers_sysmem(
    chip_id: u32,
    rp: &RenderPassDescriptor,
    pl_colors: &[NmRenderPassAttachmentDesc],
    ds_desc: &NmRenderPassAttachmentDesc,
    c0_layout: u16,
    tiles: u32,
    samples: u32,
    draw_count: u32,
    has_fb_fetch_barrier: bool,
) -> bool {
    use native_metal_schema::{attachment_flags, ImageLayout, PixelFormat, ADRENO750_CHIP_ID};
    if samples != 1 {
        return false;
    }
    // Mesa Turnip tu_autotune (BANDWIDTH): on Adreno 750 (3 MiB Color CCU), a 1-draw
    // multi-tile color-only pass (no DS, no MSAA, no resolve, no FB-fetch, MRT 1..=4,
    // StoreAction::Store, LoadAction::DontCare/Load) writes each pixel at most once.
    // Direct SYSMEM avoids N tile loops, the full-screen GMEM->DRAM resolve pass, and
    // CCU SYSMEM<->GMEM mode-switch flushes between post-processing & compute passes.
    if draw_count == 1
        && tiles > 1
        && !has_fb_fetch_barrier
        && rp.depth_stencil_attachment.is_none()
        && !pl_colors.is_empty()
        && pl_colors.len() <= 4
    {
        let mut active_cnt = 0usize;
        let mut all_ok = true;
        for (idx, att) in rp.color_attachments.iter().enumerate() {
            if att.texture.id == 0 {
                continue;
            }
            active_cnt += 1;
            static ALLOW_1DRAW_CLEAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_1draw_clear = *ALLOW_1DRAW_CLEAR.get_or_init(|| {
                !matches!(std::env::var("NM_ALLOW_1DRAW_CLEAR_SYSMEM").as_deref(), Ok("0"))
            });
            if att.resolve_texture.is_some()
                || att.store_action != StoreAction::Store
                || (!allow_1draw_clear && matches!(att.load_action, LoadAction::Clear))
            {
                all_ok = false;
                break;
            }
            let Some(pl_c) = pl_colors.get(idx) else {
                all_ok = false;
                break;
            };
            if pl_c.pixel_format == PixelFormat::None as u16 || pl_c.va == 0 {
                all_ok = false;
                break;
            }
            if pl_c.layout == ImageLayout::Linear as u16 {
                let bpp = bytes_per_pixel(pl_c.pixel_format);
                if bpp == 0
                    || (pl_c.va & 63) != 0
                    || pl_c.width == 0
                    || pl_c.height == 0
                    || pl_c.stride_bytes == 0
                    || (pl_c.stride_bytes & 63) != 0
                {
                    all_ok = false;
                    break;
                }
                let min_row = u64::from(pl_c.width).saturating_mul(u64::from(bpp));
                let req = u64::from(pl_c.height - 1)
                    .saturating_mul(u64::from(pl_c.stride_bytes))
                    .saturating_add(min_row);
                if u64::from(pl_c.stride_bytes) < min_row || pl_c.size_bytes < req {
                    all_ok = false;
                    break;
                }
            }
        }
        if all_ok && active_cnt >= 1 && active_cnt <= 4 {
            return true;
        }
    }
    let mut colors = rp.color_attachments.iter().filter(|a| a.texture.id != 0);
    let (Some(c0), None) = (colors.next(), colors.next()) else {
        return false;
    };
    if c0.resolve_texture.is_some() || c0.store_action != StoreAction::Store {
        return false;
    }
    // Small color-only single-RT UI passes (no DS):
    // - Without FB-fetch: on Adreno 750 (3 MiB SYSMEM Color CCU), <= 262,144 px (or single-tile
    //   <= 393,216 px / <= 1.5 MiB at 4 Bpp, e.g. Mission Control 500x694) with 1..=8 draws fits
    //   completely inside the 3 MiB Color CCU; running in SYSMEM avoids two full-CCU
    //   SYSMEM<->GMEM mode-switch flushes per pass inside WindowServer's compositing stream.
    //   On Adreno 740 (1.5 MiB CCU), keep <= 12,288 px / 1..=2 draws.
    // - With FB-fetch on Adreno 750: small single-tile passes (tiles == 1, <= 393,216 px /
    //   <= 1.5 MiB at 4 Bpp, 1..=6 draws — e.g. WindowServer glass/shadow masks 239x159,
    //   490x148, 1760x64, 696x530) also fit comfortably in the 3 MiB Color CCU and avoid
    //   mid-batch SYSMEM<->GMEM double CCU flushes while pm4-a740 handles 1x single-RT
    //   SYSMEM FB-fetch via SB6_FS_TEX + warm-CCU single-WFI barrier.
    let pass_pixels = (rp.render_width as u64).saturating_mul(rp.render_height as u64);
    let ccu_small_multi_px: u64 = if chip_id == ADRENO750_CHIP_ID { 262_144 } else { 131_072 };
    let ccu_small_single_px: u64 = if chip_id == ADRENO750_CHIP_ID { 393_216 } else { 196_608 };
    let c0_bpp = pl_colors
        .iter()
        .find(|c| c.pixel_format != PixelFormat::None as u16)
        .map(|c| bytes_per_pixel(c.pixel_format).max(1))
        .unwrap_or(4);
    let pass_bytes = pass_pixels.saturating_mul(u64::from(c0_bpp));
    if rp.depth_stencil_attachment.is_none() {
        if !has_fb_fetch_barrier {
            if chip_id != 0x4303_0b00
                && (pass_pixels <= ccu_small_multi_px || (tiles == 1 && pass_pixels <= ccu_small_single_px))
                && draw_count >= 1
                && draw_count <= 8
            {
                return true;
            }
            // Adreno 732 has 768 KiB SYSMEM Color CCU (1/4 of A750's 3 MiB): budget by actual
            // attachment bytes (<=256 KiB multi-tile, <=384 KiB single-tile) so BGRA8 single-tile
            // UI passes up to 98,304 px stay in SYSMEM while RGBA32F passes never overflow CCU.
            if chip_id == 0x4303_0b00
                && (pass_bytes <= 262_144 || (tiles == 1 && pass_bytes <= 393_216))
                && draw_count >= 1
                && draw_count <= 4
            {
                return true;
            }
            if rp.render_width <= 256
                && rp.render_height <= 128
                && pass_pixels <= 12_288
                && draw_count >= 1
                && draw_count <= 2
            {
                return true;
            }
        } else if chip_id != 0x4303_0b00
            && tiles == 1
            && pass_pixels <= ccu_small_single_px
            && draw_count >= 1
            && draw_count <= 6
        {
            return true;
        } else if chip_id == 0x4303_0b00
            && tiles == 1
            && pass_bytes <= 393_216
            && draw_count >= 1
            && draw_count <= 4
        {
            return true;
        }
    }
    // Multi-tile Linear Load+Store single-RT passes on Adreno 750 (e.g. WindowServer's 3000x2120
    // scanout composite with 1..96 quads, with or without [[color(0)]] framebuffer
    // fetch) pay full-screen uncompressed GMEM load + store DDR traffic plus VSC
    // binning (~1.5-1.8 ms + 51 MiB/pass) with no UBWC compression. Direct SYSMEM
    // writes through UCHE/L2 without touching unmodified pixels, and pm4-a740
    // emitter already supports 1x single-RT SYSMEM framebuffer fetch (SB6_FS_TEX
    // + raster-order coherence + emit_a740_fb_fetch_barrier).
    // On Adreno 740 (1.5 MiB SYSMEM Color CCU), pass #00's full-screen wallpaper/blur/scrim
    // layers stay in GMEM via pm4-a740's `is_first_heavy_large_rt` path.
    // Keep large (>=2M px) Adreno 750 linear single-RT FB-fetch passes (2..=32 draws, <=12 tiles)
    // in RenderMode::Gmem so pm4-a740 can inspect the exact scissor-clipped draw area: small UI
    // overlays demote back to SYSMEM there, while large frosted-glass composites (>=1.5M px) stay
    // in on-chip 3 MiB GMEM instead of overflowing 3 MiB CCU + 8 MiB LLCC on every FB-fetch barrier.
    let is_linear_heavy_fb_candidate = chip_id == ADRENO750_CHIP_ID
        && c0_layout == ImageLayout::Linear as u16
        && rp.depth_stencil_attachment.is_none()
        && has_fb_fetch_barrier
        && pass_pixels >= 2_000_000
        && tiles > 1
        && tiles <= 12
        && draw_count >= 2
        && draw_count <= 32;
    let is_linear_multi_tile_ui = c0_layout == ImageLayout::Linear as u16
        && tiles > 1
        && draw_count >= 1
        && if chip_id == ADRENO750_CHIP_ID {
            draw_count <= 96 && !is_linear_heavy_fb_candidate
        } else {
            draw_count <= 16 && !has_fb_fetch_barrier
        };
    if !is_linear_multi_tile_ui && (draw_count != 1 || has_fb_fetch_barrier) {
        return false;
    }
    if c0.load_action != LoadAction::Load {
        return false;
    }
    if let Some(ds) = rp.depth_stencil_attachment {
        if ds.load_action != LoadAction::DontCare || ds.store_action != StoreAction::DontCare {
            return false;
        }
        if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
            let s_load = (rp.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                & attachment_flags::STENCIL_LOAD_MASK;
            let s_store = (rp.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                & attachment_flags::STENCIL_STORE_MASK;
            if s_load != LoadAction::DontCare as u32 || s_store != StoreAction::DontCare as u32 {
                return false;
            }
        }
        if ds_desc.va == 0
            || (ds_desc.va & 63) != 0
            || ds_desc.stride_bytes == 0
            || (ds_desc.stride_bytes & 63) != 0
        {
            return false;
        }
    }
    true
}

fn is_draw_op(op: &PlannedOp) -> bool {
    matches!(
        op,
        PlannedOp::DrawPrimitives { .. }
            | PlannedOp::DrawIndexedPrimitives { .. }
            | PlannedOp::DrawPrimitivesIndirect { .. }
            | PlannedOp::DrawIndexedPrimitivesIndirect { .. }
    )
}

/// A render-pass attachment as seen by the GMEM decision.
#[derive(Debug)]
struct PassGmemAttachment {
    desc: NmResourceDescriptor,
    needs_load: bool,
    needs_store: bool,
    is_cleared: bool,
    is_color: bool,
    skip_stencil_plane: bool,
    stencil_plane_only: bool,
    explicit_ubwc: Option<crate::resource::ExplicitUbwcMeta>,
}

impl PassGmemAttachment {
    fn color(
        desc: &NmResourceDescriptor,
        att: &RenderPassAttachment,
        explicit_ubwc: Option<crate::resource::ExplicitUbwcMeta>,
    ) -> Self {
        Self {
            desc: *desc,
            needs_load: matches!(att.load_action, LoadAction::Load),
            needs_store: matches!(
                att.store_action,
                StoreAction::Store | StoreAction::StoreAndMultisampleResolve
            ),
            is_cleared: matches!(att.load_action, LoadAction::Clear),
            is_color: true,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc,
        }
    }

    fn check(&self) -> GmemAttachmentCheck<'_> {
        GmemAttachmentCheck {
            desc: &self.desc,
            needs_load: self.needs_load,
            needs_store: self.needs_store,
            is_color: self.is_color,
            skip_stencil_plane: self.skip_stencil_plane,
            stencil_plane_only: self.stencil_plane_only,
            explicit_ubwc: self.explicit_ubwc,
        }
    }
}

fn eval_gmem_eligible_for_fusion(
    rp: &RenderPassDescriptor,
    registry: RegistryView<'_>,
    chip_id: u32,
    allow_gmem_batch: bool,
    allow_ubwc_batch: bool,
    has_feedback: bool,
) -> Option<(u32, u32)> {
    if !allow_gmem_batch || rp.render_mode != RenderMode::Gmem || has_feedback {
        return None;
    }
    let samples = rp.sample_count.max(1);
    if !matches!(samples, 1 | 2 | 4) {
        return None;
    }
    let mut gmem_checks: Vec<PassGmemAttachment> = Vec::new();
    let mut resolve_descs: Vec<NmResourceDescriptor> = Vec::new();
    for att in &rp.color_attachments {
        if att.texture.id == 0 {
            continue;
        }
        let Ok(rdesc) = registry.get_descriptor(att.texture) else {
            return None;
        };
        let color_explicit_ubwc = if rdesc.layout == ImageLayout::Ubwc4 as u16 {
            registry.explicit_ubwc(rdesc.token.id)
        } else {
            None
        };
        if rdesc.layout == ImageLayout::Ubwc4 as u16 {
            if let Some(meta) = color_explicit_ubwc {
                if !allow_ubwc_batch
                    || crate::layout::validate_explicit_ubwc4_surface(&rdesc, samples, meta).is_none()
                {
                    return None;
                }
            } else if !crate::layout::ubwc_eligible(&rdesc, allow_ubwc_batch)
                || crate::layout::validate_ubwc4_surface(&rdesc, samples).is_none()
            {
                return None;
            }
        }
        let wants_resolve = matches!(
            att.store_action,
            StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
        );
        if wants_resolve {
            if samples <= 1 {
                return None;
            }
            let Some(res_tok) = att.resolve_texture else {
                return None;
            };
            if res_tok == att.texture {
                return None;
            }
            let Ok(rd) = registry.get_descriptor(res_tok) else {
                return None;
            };
            if rd.layout == ImageLayout::Ubwc4 as u16 {
                if let Some(meta) = registry.explicit_ubwc(rd.token.id) {
                    if !allow_ubwc_batch
                        || crate::layout::validate_explicit_ubwc4_surface(&rd, 1, meta).is_none()
                    {
                        return None;
                    }
                } else if !crate::layout::ubwc_eligible(&rd, allow_ubwc_batch)
                    || crate::layout::validate_ubwc4_surface(&rd, 1).is_none()
                {
                    return None;
                }
            }
            resolve_descs.push(rd);
        }
        gmem_checks.push(PassGmemAttachment::color(&rdesc, att, color_explicit_ubwc));
    }
    if let Some(ds) = rp.depth_stencil_attachment {
        if ds.resolve_texture.is_some()
            || matches!(
                ds.store_action,
                StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
            )
        {
            return None;
        }
        let Ok(rdesc) = registry.get_descriptor(ds.texture) else {
            return None;
        };
        let ds_has_ubwc_slice =
            (rp.stencil_flags & native_metal_schema::attachment_flags::HAS_UBWC_SLICE) != 0;
        let ds_explicit_ubwc = if !ds_has_ubwc_slice && rdesc.layout == ImageLayout::Ubwc4 as u16 {
            registry.explicit_ubwc(rdesc.token.id)
        } else {
            None
        };
        if rdesc.layout == ImageLayout::Ubwc4 as u16 {
            if let Some(meta) = ds_explicit_ubwc {
                if !allow_ubwc_batch
                    || crate::layout::validate_explicit_ubwc4_surface(&rdesc, samples, meta)
                        .is_none()
                {
                    return None;
                }
            } else if !crate::layout::ubwc_eligible(&rdesc, allow_ubwc_batch)
                || crate::layout::validate_ubwc4_surface(&rdesc, samples).is_none()
            {
                return None;
            }
        }
        let is_s8_only = rdesc.pixel_format == PixelFormat::Stencil8 as u16;
        let has_stencil =
            is_s8_only || rdesc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16;
        let depth_needs_io = !is_s8_only
            && (matches!(ds.load_action, LoadAction::Load)
                || matches!(ds.store_action, StoreAction::Store));
        let stencil_needs_io = if has_stencil {
            use native_metal_schema::attachment_flags;
            let (s_load, s_store) = if (rp.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0
            {
                (
                    (rp.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                        & attachment_flags::STENCIL_LOAD_MASK,
                    (rp.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                        & attachment_flags::STENCIL_STORE_MASK,
                )
            } else {
                (ds.load_action as u32, ds.store_action as u32)
            };
            s_load == LoadAction::Load as u32 || s_store == StoreAction::Store as u32
        } else {
            false
        };
        let needs_io = depth_needs_io || stencil_needs_io;
        if has_stencil
            && needs_io
            && (rdesc.layout != ImageLayout::Tiled6_3 as u16
                || crate::layout::validate_tiled63_surface(&rdesc, samples).is_none())
        {
            return None;
        }
        gmem_checks.push(PassGmemAttachment {
            desc: rdesc,
            needs_load: needs_io,
            needs_store: needs_io,
            is_cleared: false,
            is_color: false,
            skip_stencil_plane: false,
            stencil_plane_only: false,
            explicit_ubwc: ds_explicit_ubwc,
        });
    }
    let check_refs: Vec<GmemAttachmentCheck<'_>> =
        gmem_checks.iter().map(PassGmemAttachment::check).collect();
    let res_refs: Vec<&NmResourceDescriptor> = resolve_descs.iter().collect();
    match decide_render_mode_for_pass_mrt_checked_for_chip(
        chip_id,
        &check_refs,
        &res_refs,
        rp.render_width,
        rp.render_height,
        samples,
        allow_gmem_batch,
        has_feedback,
    ) {
        RenderModeDecision::Gmem {
            bin_width,
            bin_height,
            ..
        } if bin_width > 0 && bin_height > 0 => Some((bin_width, bin_height)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn try_merge_gmem_pass_descs(
    d1: &RenderPassDescriptor,
    d2: &RenderPassDescriptor,
    cur_ds_read_only: bool,
    allow_subset_mrt: bool,
    registry: RegistryView<'_>,
    chip_id: u32,
    allow_gmem_batch: bool,
    allow_ubwc_batch: bool,
) -> Option<(
    RenderPassDescriptor,
    u32,
    u32,
    bool,
    Vec<(u64, u64, u64)>,
    Vec<(u64, u64, u64)>,
)> {
    if d1.render_width != d2.render_width
        || d1.render_height != d2.render_height
        || d1.sample_count.max(1) != d2.sample_count.max(1)
    {
        return None;
    }
    if !allow_subset_mrt && d1.color_attachments.len() != d2.color_attachments.len() {
        return None;
    }
    let max_colors = d1.color_attachments.len().max(d2.color_attachments.len());
    if max_colors > 8 {
        return None;
    }

    let empty_att = RenderPassAttachment {
        texture: NmResourceToken {
            id: 0,
            generation: 0,
            kind: 0,
            flags: 0,
        },
        resolve_texture: None,
        load_action: LoadAction::DontCare,
        store_action: StoreAction::DontCare,
        clear_value: [0; 4],
    };
    let tok_range = |tok: NmResourceToken| -> (u64, u64, u64) {
        let (va, end) = registry
            .get_descriptor(tok)
            .map(|d| {
                let v = d.gpu_addr.va;
                (v, v.saturating_add(d.gpu_addr.size_bytes))
            })
            .unwrap_or((0, 0));
        (tok.id, va, end)
    };

    let mut saw_store_to_load = false;
    let mut used_subset_mrt = false;
    let mut d1_only_targets: Vec<(u64, u64, u64)> = Vec::new();
    let mut d2_only_targets: Vec<(u64, u64, u64)> = Vec::new();
    let mut merged_colors = Vec::with_capacity(max_colors);
    for i in 0..max_colors {
        let a1 = d1.color_attachments.get(i).copied().unwrap_or(empty_att);
        let a2 = d2.color_attachments.get(i).copied().unwrap_or(empty_att);
        if a1.texture.id == 0 && a2.texture.id == 0 {
            merged_colors.push(empty_att);
            continue;
        }
        if a1.texture.id != 0 && a2.texture.id != 0 {
            if a1.texture != a2.texture {
                return None;
            }
            // P1 must store (without an intermediate MSAA resolve that might be read externally)
            // and P2 must load the same attachment cleanly (never drop a P2 Clear!).
            if a1.resolve_texture.is_some()
                || a1.store_action != StoreAction::Store
                || a2.load_action != LoadAction::Load
            {
                return None;
            }
            saw_store_to_load = true;
            merged_colors.push(RenderPassAttachment {
                texture: a1.texture,
                resolve_texture: a2.resolve_texture,
                load_action: a1.load_action,
                store_action: a2.store_action,
                clear_value: a1.clear_value,
            });
            continue;
        }
        // v132b: Subset-MRT union fusion.
        // Every PSO bind in pm4-a740 explicitly programs all 8 SP_PS_OUTPUT_REG / RB_MRT_CONTROL
        // slots (with component_enable=0 for inactive slots), so keeping an extra non-aliased
        // color attachment bound across a pass that omits it (and never samples it) is hardware-exact.
        if !allow_subset_mrt {
            return None;
        }
        if a1.texture.id != 0 {
            if a1.resolve_texture.is_some() {
                return None;
            }
            used_subset_mrt = true;
            d1_only_targets.push(tok_range(a1.texture));
            merged_colors.push(a1);
        } else {
            if a2.resolve_texture.is_some() || a2.load_action == LoadAction::Clear {
                return None;
            }
            used_subset_mrt = true;
            d2_only_targets.push(tok_range(a2.texture));
            merged_colors.push(a2);
        }
    }

    // Ensure no two active merged color attachments share a token or overlapping VA range.
    if used_subset_mrt {
        let mut active_ranges: Vec<(u64, u64, u64)> = Vec::with_capacity(merged_colors.len() + 1);
        for a in &merged_colors {
            if a.texture.id != 0 {
                let r = tok_range(a.texture);
                if active_ranges.iter().any(|&(tid, tva, tend)| {
                    r.0 == tid
                        || (r.1 != 0 && r.2 > r.1 && tva != 0 && tend > tva && r.1 < tend && tva < r.2)
                }) {
                    return None;
                }
                active_ranges.push(r);
            }
        }
        if let Some(ds1) = d1.depth_stencil_attachment {
            let r = tok_range(ds1.texture);
            if active_ranges.iter().any(|&(tid, tva, tend)| {
                r.0 == tid
                    || (r.1 != 0 && r.2 > r.1 && tva != 0 && tend > tva && r.1 < tend && tva < r.2)
            }) {
                return None;
            }
        }
    }

    let mut merged_stencil_flags = 0u32;
    let mut merged_stencil_clear = d1.stencil_clear_value;
    let merged_ds = match (d1.depth_stencil_attachment, d2.depth_stencil_attachment) {
        (None, None) => {
            merged_stencil_clear = 0;
            None
        }
        (Some(ds1), Some(ds2)) => {
            if ds1.texture != ds2.texture
                || ds1.resolve_texture.is_some()
                || ds2.resolve_texture.is_some()
            {
                return None;
            }
            if ds1.store_action == StoreAction::Store && ds2.load_action == LoadAction::Load {
                saw_store_to_load = true;
            } else if allow_subset_mrt
                && cur_ds_read_only
                && ds1.store_action == StoreAction::DontCare
                && ds2.load_action == LoadAction::Load
            {
                if ds1.load_action == LoadAction::Load {
                    saw_store_to_load = true;
                }
            } else if !(ds1.store_action == StoreAction::DontCare
                && ds2.load_action == LoadAction::DontCare)
            {
                return None;
            }
            let Ok(ds_desc) = registry.get_descriptor(ds1.texture) else {
                return None;
            };
            if ds_desc.pixel_format == PixelFormat::Stencil8 as u16
                || ds_desc.pixel_format == PixelFormat::Depth32FloatStencil8 as u16
            {
                use native_metal_schema::attachment_flags;
                let (s_load1, s_store1) =
                    if (d1.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                        (
                            (d1.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                                & attachment_flags::STENCIL_LOAD_MASK,
                            (d1.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                                & attachment_flags::STENCIL_STORE_MASK,
                        )
                    } else {
                        (ds1.load_action as u32, ds1.store_action as u32)
                    };
                let (s_load2, s_store2) =
                    if (d2.stencil_flags & attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
                        (
                            (d2.stencil_flags >> attachment_flags::STENCIL_LOAD_SHIFT)
                                & attachment_flags::STENCIL_LOAD_MASK,
                            (d2.stencil_flags >> attachment_flags::STENCIL_STORE_SHIFT)
                                & attachment_flags::STENCIL_STORE_MASK,
                        )
                    } else {
                        (ds2.load_action as u32, ds2.store_action as u32)
                    };
                if s_store1 == StoreAction::Store as u32 && s_load2 == LoadAction::Load as u32 {
                    saw_store_to_load = true;
                } else if allow_subset_mrt
                    && cur_ds_read_only
                    && s_store1 == StoreAction::DontCare as u32
                    && s_load2 == LoadAction::Load as u32
                {
                    if s_load1 == LoadAction::Load as u32 {
                        saw_store_to_load = true;
                    }
                } else if !(s_store1 == StoreAction::DontCare as u32
                    && s_load2 == LoadAction::DontCare as u32)
                {
                    return None;
                }
                merged_stencil_flags = attachment_flags::HAS_STENCIL_ACTIONS
                    | ((s_load1 & attachment_flags::STENCIL_LOAD_MASK)
                        << attachment_flags::STENCIL_LOAD_SHIFT)
                    | ((s_store2 & attachment_flags::STENCIL_STORE_MASK)
                        << attachment_flags::STENCIL_STORE_SHIFT);
            }
            Some(RenderPassAttachment {
                texture: ds1.texture,
                resolve_texture: None,
                load_action: ds1.load_action,
                store_action: ds2.store_action,
                clear_value: ds1.clear_value,
            })
        }
        _ => return None,
    };

    if !saw_store_to_load {
        return None;
    }

    let merged = RenderPassDescriptor {
        color_attachments: merged_colors,
        depth_stencil_attachment: merged_ds,
        render_width: d1.render_width,
        render_height: d1.render_height,
        sample_count: d1.sample_count.max(1),
        render_mode: RenderMode::Gmem,
        stencil_clear_value: merged_stencil_clear,
        stencil_flags: merged_stencil_flags,
    };
    let (bin_w, bin_h) = eval_gmem_eligible_for_fusion(
        &merged,
        registry,
        chip_id,
        allow_gmem_batch,
        allow_ubwc_batch,
        false,
    )?;
    Some((
        merged,
        bin_w,
        bin_h,
        used_subset_mrt,
        d1_only_targets,
        d2_only_targets,
    ))
}

fn pass_has_uav_write(
    ops: &[PlannedOp],
    arenas: &PlanArenas,
    use_resources: Option<&[(NmResourceToken, u32)]>,
) -> bool {
    if let Some(used) = use_resources {
        if used.iter().any(|&(tok, acc)| {
            tok.kind != native_metal_schema::ResourceKind::Heap as u16 && (acc & ACCESS_WRITE) != 0
        }) {
            return true;
        }
    }
    ops.iter().any(|op| match op {
        PlannedOp::SetGraphicsBindless {
            referenced_resources,
            ..
        } => referenced_resources
            .of(&arenas.resource_refs)
            .iter()
            .any(|&(_, acc)| (acc & ACCESS_WRITE) != 0),
        _ => false,
    })
}

fn pass_has_sync_or_non_render_op(ops: &[PlannedOp]) -> bool {
    ops.iter().any(|op| {
        matches!(
            op,
            PlannedOp::FenceSync { .. }
                | PlannedOp::ExplicitBarrier { .. }
                | PlannedOp::SignalEvent { .. }
                | PlannedOp::WaitEvent { .. }
                | PlannedOp::WriteTimestamp { .. }
                | PlannedOp::FenceDep(_)
        )
    })
}

/// `#250.3A`: Seam reset restores viewport 0 only; decline chaining after any pass that
/// programs viewports `1..15` (`SetViewportsScissors` with `len > 1` or `viewport_index != 0`).
fn pass_uses_multi_viewport(ops: &[PlannedOp], arenas: &PlanArenas) -> bool {
    ops.iter().any(|op| match op {
        PlannedOp::SetViewportScissor { viewport_index, .. } => *viewport_index != 0,
        PlannedOp::SetViewportsScissors { entries } => {
            entries.len() > 1
                || entries
                    .of(&arenas.viewports)
                    .iter()
                    .any(|&(_, _, idx, _)| idx != 0)
        }
        _ => false,
    })
}

fn pass_body_references_any_target(
    ops: &[PlannedOp],
    arenas: &PlanArenas,
    fused_pass_ids: &[u32],
    pass_use_resources: &BTreeMap<u32, Vec<(NmResourceToken, u32)>>,
    targets: &[(u64, u64, u64)],
    registry: RegistryView<'_>,
) -> bool {
    if targets.is_empty() {
        return false;
    }
    let matches_target = |tok: NmResourceToken| -> bool {
        let (va, end) = registry
            .get_descriptor(tok)
            .map(|d| {
                let v = d.gpu_addr.va;
                (v, v.saturating_add(d.gpu_addr.size_bytes))
            })
            .unwrap_or((0, 0));
        targets.iter().any(|&(tid, tva, tend)| {
            tok.id == tid
                || (va != 0 && end > va && tva != 0 && tend > tva && va < tend && tva < end)
        })
    };
    for pid in fused_pass_ids {
        if let Some(used) = pass_use_resources.get(pid) {
            if used.iter().any(|&(tok, _)| matches_target(tok)) {
                return true;
            }
        }
    }
    ops.iter().any(|op| match op {
        PlannedOp::SetGraphicsBindless {
            referenced_resources,
            ..
        } => referenced_resources
            .of(&arenas.resource_refs)
            .iter()
            .any(|&(tok, _)| matches_target(tok)),
        PlannedOp::SetShaderUbo { buffer, .. } => buffer.id != 0 && matches_target(*buffer),
        PlannedOp::SetGraphicsConstantsIndirect { buffer, .. } => matches_target(*buffer),
        PlannedOp::SetVertexBuffers { bindings, .. } => bindings
            .of(&arenas.vb_bindings)
            .iter()
            .any(|b| matches_target(b.buffer)),
        PlannedOp::DrawIndexedPrimitives { index_buffer, .. } => matches_target(*index_buffer),
        PlannedOp::DrawPrimitivesIndirect {
            indirect_buffer, ..
        } => matches_target(*indirect_buffer),
        PlannedOp::DrawIndexedPrimitivesIndirect {
            index_buffer,
            indirect_buffer,
            ..
        } => matches_target(*index_buffer) || matches_target(*indirect_buffer),
        _ => false,
    })
}

/// `#250.1`: Conservative upper-bound tile-multiplied IB dword, unique BO, and reloc estimator
/// mirroring `cpp/pm4-a740/src/emitter.cpp`'s exact GMEM word-budget formula and per-opcode
/// `ensure_budget` upper bounds. Because every component is `>=` actual emitted words/BOs/relocs,
/// any fusion accepted here is guaranteed to fit inside `pm4-a740` GMEM without overflowing to
/// Sysmem or failing with `NM_EMIT_ERR_OUT_OF_CAPACITY`.
#[allow(clippy::too_many_arguments)]
fn estimate_fused_gmem_ib_budget(
    desc: &RenderPassDescriptor,
    arenas: &PlanArenas,
    body_ops: &[PlannedOp],
    extra_ops: &[PlannedOp],
    seam_count: u64,
    fused_pass_ids: &[u32],
    pass_use_resources: &BTreeMap<u32, Vec<(NmResourceToken, u32)>>,
    bin_w: u32,
    bin_h: u32,
    bos: &mut crate::FxHashSet<u64>,
) -> (u64, u64, usize, u32) {
    // Fixed emit_gmem_tile_begin (35) + emit_gmem_tile_end_mrt (12) = 47 dwords (+17 headroom).
    let mut tile_ctrl_words: u64 = 64;
    if !bos.is_empty() {
        bos.clear();
    }
    let mut relocs: u32 = 0;

    for att in &desc.color_attachments {
        if att.texture.id == 0 {
            continue;
        }
        bos.insert(att.texture.id);
        relocs = relocs.saturating_add(1);
        if att.load_action != LoadAction::DontCare {
            tile_ctrl_words += 28;
        }
        if matches!(
            att.store_action,
            StoreAction::Store | StoreAction::StoreAndMultisampleResolve
        ) {
            tile_ctrl_words += 28;
        }
        if matches!(
            att.store_action,
            StoreAction::MultisampleResolve | StoreAction::StoreAndMultisampleResolve
        ) {
            tile_ctrl_words += 64;
            if let Some(rt) = att.resolve_texture {
                bos.insert(rt.id);
                relocs = relocs.saturating_add(1);
            }
        }
    }
    if let Some(ds) = desc.depth_stencil_attachment {
        if ds.load_action != LoadAction::DontCare {
            tile_ctrl_words += 28;
        }
        if ds.store_action == StoreAction::Store {
            tile_ctrl_words += 28;
        }
        // Conservative stencil plane allowance (covers D32S8 load+store when both aspects active).
        if (desc.stencil_flags & native_metal_schema::attachment_flags::HAS_STENCIL_ACTIONS) != 0 {
            let s_load = (desc.stencil_flags >> native_metal_schema::attachment_flags::STENCIL_LOAD_SHIFT) & 0x3;
            let s_store = (desc.stencil_flags >> native_metal_schema::attachment_flags::STENCIL_STORE_SHIFT) & 0x3;
            if s_load != LoadAction::DontCare as u32 {
                tile_ctrl_words += 28;
            }
            if s_store == StoreAction::Store as u32 {
                tile_ctrl_words += 28;
            }
        } else {
            tile_ctrl_words += 56;
        }
        bos.insert(ds.texture.id);
        relocs = relocs.saturating_add(1);
    }

    let mut body_words: u64 = seam_count.saturating_mul(116); // emit_metal_default_dynamic_state (63 dwords + headroom)
    let mut reset_ds = false;
    let mut reset_blend = false;
    let mut reset_bias = false;
    let mut reset_prefetch = false;
    let mut any_vp = false;
    let mut vp0_before_first_draw = false;
    let mut seen_first_draw = false;
    let mut account_op = |op: &PlannedOp, in_first_span: bool| {
        match op {
            PlannedOp::BindRenderPipeline { pipeline } => {
                let (vs_id, fs_id, ext2_bos) = match &arenas.render_pipelines[*pipeline as usize] {
                    PlannedRenderPipelineEntry::Inline(idx) => {
                        let rp = &arenas.inline_render_pipelines[*idx as usize];
                        (
                            rp.pso.vs_shader.id,
                            rp.pso.fs_shader.id,
                            rp.ext2_bos.of(&arenas.tokens),
                        )
                    }
                    PlannedRenderPipelineEntry::Cached { prebuilt, .. } => (
                        prebuilt.pso.vs_shader.id,
                        prebuilt.pso.fs_shader.id,
                        prebuilt.ext2_bos.as_slice(),
                    ),
                };
                body_words = body_words.saturating_add(380);
                bos.insert(vs_id);
                bos.insert(fs_id);
                relocs = relocs.saturating_add(2);
                for tok in ext2_bos {
                    if tok.id != 0 {
                        bos.insert(tok.id);
                        relocs = relocs.saturating_add(1);
                    }
                }
            }
            PlannedOp::SetViewportScissor { viewport_index, .. } => {
                body_words = body_words.saturating_add(44);
                any_vp = true;
                if in_first_span && !seen_first_draw && *viewport_index == 0 {
                    vp0_before_first_draw = true;
                }
            }
            PlannedOp::SetViewportsScissors { entries } => {
                body_words = body_words.saturating_add(28u64 * (entries.len() as u64) + 16);
                any_vp = true;
                if in_first_span
                    && !seen_first_draw
                    && entries.of(&arenas.viewports).iter().any(|&(_, _, idx, _)| idx == 0)
                {
                    vp0_before_first_draw = true;
                }
            }
            PlannedOp::SetVertexBuffers { bindings, .. } => {
                body_words = body_words.saturating_add(200);
                for b in bindings.of(&arenas.vb_bindings) {
                    bos.insert(b.buffer.id);
                    relocs = relocs.saturating_add(1);
                }
            }
            PlannedOp::SetDepthStencilState { .. } => {
                body_words = body_words.saturating_add(24);
                reset_ds = true;
            }
            PlannedOp::SetDepthBias { .. } => {
                body_words = body_words.saturating_add(16);
                reset_bias = true;
            }
            PlannedOp::SetVisibilityResult { .. } => {}
            PlannedOp::SetBlendColor { .. } => {
                body_words = body_words.saturating_add(8);
                reset_blend = true;
            }
            PlannedOp::SetGraphicsConstants { bytes, .. } => {
                let vec4s = (bytes.len() as u64 + 15) / 16;
                body_words = body_words.saturating_add(8 + vec4s * 4);
            }
            PlannedOp::SetGraphicsConstantsIndirect { buffer, .. } => {
                body_words = body_words.saturating_add(8);
                bos.insert(buffer.id);
                relocs = relocs.saturating_add(1);
            }
            PlannedOp::SetGraphicsBindless {
                pool,
                referenced_resources,
                ..
            } => {
                body_words = body_words.saturating_add(8);
                bos.insert(pool.id);
                relocs = relocs.saturating_add(1);
                for &(tok, _) in referenced_resources.of(&arenas.resource_refs) {
                    bos.insert(tok.id);
                    relocs = relocs.saturating_add(1);
                }
            }
            PlannedOp::SetShaderUbo { buffer, .. } => {
                body_words = body_words.saturating_add(8);
                if buffer.id != 0 {
                    bos.insert(buffer.id);
                    relocs = relocs.saturating_add(1);
                }
            }
            PlannedOp::SetFsPrefetch { .. } => {
                body_words = body_words.saturating_add(16);
                reset_prefetch = true;
            }
            PlannedOp::DrawPrimitives { .. } => {
                body_words = body_words.saturating_add(24);
                seen_first_draw = true;
            }
            PlannedOp::DrawIndexedPrimitives { index_buffer, .. } => {
                body_words = body_words.saturating_add(32);
                bos.insert(index_buffer.id);
                relocs = relocs.saturating_add(1);
                seen_first_draw = true;
            }
            PlannedOp::DrawPrimitivesIndirect {
                indirect_buffer, ..
            } => {
                body_words = body_words.saturating_add(18);
                bos.insert(indirect_buffer.id);
                relocs = relocs.saturating_add(1);
                seen_first_draw = true;
            }
            PlannedOp::DrawIndexedPrimitivesIndirect {
                index_buffer,
                indirect_buffer,
                ..
            } => {
                body_words = body_words.saturating_add(24);
                bos.insert(index_buffer.id);
                bos.insert(indirect_buffer.id);
                relocs = relocs.saturating_add(2);
                seen_first_draw = true;
            }
            _ => {
                body_words = body_words.saturating_add(16);
            }
        }
    };
    for op in body_ops {
        account_op(op, true);
    }
    for op in extra_ops {
        account_op(op, body_ops.is_empty());
    }
    for pid in fused_pass_ids {
        if let Some(used) = pass_use_resources.get(pid) {
            for &(tok, _) in used {
                bos.insert(tok.id);
            }
        }
    }

    let tile_x = u64::from(desc.render_width.div_ceil(bin_w.max(1)));
    let tile_y = u64::from(desc.render_height.div_ceil(bin_h.max(1)));
    let total_tiles = tile_x.saturating_mul(tile_y);
    let tile_reset_words = (if reset_ds { 12u64 } else { 0 })
        + (if reset_blend { 5u64 } else { 0 })
        + (if reset_bias { 10u64 } else { 0 })
        + (if any_vp && !vp0_before_first_draw { 30u64 } else { 0 })
        + (if reset_prefetch { 2u64 } else { 0 });
    let per_tile = tile_ctrl_words.saturating_add(body_words);
    // 640 (preamble incl. full dynamic reset) + tiles * per_tile + (tiles-1) * tile_reset + 134 (epilogue/restore)
    let total_dwords = 640u64
        .saturating_add(total_tiles.saturating_mul(per_tile))
        .saturating_add(total_tiles.saturating_sub(1).saturating_mul(tile_reset_words))
        .saturating_add(134u64);
    (body_words, total_dwords, bos.len(), relocs)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pass_visibility_for(
    pass_visibility: &[(u32, NmResourceToken, VisibilityResultType)],
    pass_id: u32,
) -> Option<(NmResourceToken, VisibilityResultType)> {
    if pass_visibility.is_empty() {
        return None;
    }
    pass_visibility
        .iter()
        .find(|&&(pid, _, _)| pid == pass_id)
        .map(|&(_, tok, ty)| (tok, ty))
}

#[inline]
fn pass_separate_stencil_for(
    pass_separate_stencil: &[(u32, RenderPassAttachment)],
    pass_id: u32,
) -> Option<RenderPassAttachment> {
    if pass_separate_stencil.is_empty() {
        return None;
    }
    pass_separate_stencil
        .iter()
        .find(|&&(pid, _)| pid == pass_id)
        .map(|&(_, att)| att)
}

#[inline]
fn pass_stencil_resolve_for(
    pass_stencil_resolve: &[(u32, NmResourceToken)],
    pass_id: u32,
) -> Option<NmResourceToken> {
    if pass_stencil_resolve.is_empty() {
        return None;
    }
    pass_stencil_resolve
        .iter()
        .find(|&&(pid, _)| pid == pass_id)
        .map(|&(_, tok)| tok)
}

#[allow(clippy::too_many_arguments)]
fn fuse_legal_intra_cb_gmem_passes(
    ops: &mut Vec<PlannedOp>,
    arenas: &mut PlanArenas,
    registry: RegistryView<'_>,
    chip_id: u32,
    allow_gmem_batch: bool,
    allow_ubwc_batch: bool,
    pass_flags: &[u8],
    pass_ds_read_only: &[bool],
    pass_use_resources: &mut BTreeMap<u32, Vec<(NmResourceToken, u32)>>,
    pass_draw_counts: &mut Vec<u32>,
    pass_visibility: &[(u32, NmResourceToken, VisibilityResultType)],
    pass_separate_stencil: &[(u32, RenderPassAttachment)],
    pass_stencil_resolve: &[(u32, NmResourceToken)],
    max_ib_dwords: u32,
    max_ib_bo_refs: u32,
    max_ib_relocs: u32,
) -> u64 {
    static ALLOW_SUBSET_MRT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let allow_subset_mrt = *ALLOW_SUBSET_MRT.get_or_init(|| {
        !matches!(
            std::env::var("NATIVE_METAL_DISABLE_SUBSET_MRT_FUSION").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    });
    let mut budget_bos: crate::FxHashSet<u64> = crate::FxHashSet::default();
    static LOG_FAST_SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let log_fast_sync = *LOG_FAST_SYNC.get_or_init(|| {
        matches!(
            std::env::var("NATIVE_METAL_LOG_FAST_SYNC").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    });
    static ALLOW_SINGLE_TILE_BOOST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let allow_single_tile_boost = *ALLOW_SINGLE_TILE_BOOST.get_or_init(|| {
        !matches!(
            std::env::var("NATIVE_METAL_DISABLE_SINGLE_TILE_GMEM_OPT").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    });
    // Keep fused GMEM tile-replay bodies strictly within safe op/draw AND tile-multiplied IB budgets.
    // v132b: With subset-MRT fusion enabled, raise soft caps to 1024 ops / 128 draws while
    // `estimate_fused_gmem_ib_budget` enforces exact IB dword/BO/reloc capacity.
    // Single-tile passes (tiles == 1) have 1x IB replay, so allow up to 4096 ops / 512 draws.
    let max_fused_pass_ops: usize = if allow_subset_mrt { 1024 } else { 192 };
    let max_fused_pass_draws: usize = if allow_subset_mrt { 128 } else { 48 };
    let precheck_max_ops: usize = if allow_single_tile_boost { max_fused_pass_ops * 4 } else { max_fused_pass_ops };
    let precheck_max_draws: usize = if allow_single_tile_boost { max_fused_pass_draws * 4 } else { max_fused_pass_draws };

    // Fast attachment-match pre-check: fusion requires an EndPass immediately followed by a
    // described BeginPass targeting the same dimensions, sample_count, and at least one shared
    // color/depth attachment (with non-StoreAction::DontCare/non-LoadAction::Clear compatibility).
    // Skipping immediately when zero adjacent pairs even share a target avoids copying `ops` and
    // calling `eval_gmem_eligible_for_fusion` across 100+ distinct UI passes in WindowServer.
    let pairs_may_fuse = |d1: &RenderPassDescriptor, d2: &RenderPassDescriptor| -> bool {
        if d1.render_width != d2.render_width
            || d1.render_height != d2.render_height
            || d1.sample_count.max(1) != d2.sample_count.max(1)
        {
            return false;
        }
        for a2 in &d2.color_attachments {
            if a2.texture.id != 0
                && d1.color_attachments.iter().any(|a1| a1.texture.id == a2.texture.id)
            {
                return true;
            }
        }
        if let (Some(ds1), Some(ds2)) = (d1.depth_stencil_attachment, d2.depth_stencil_attachment) {
            if ds1.texture.id != 0 && ds1.texture.id == ds2.texture.id {
                return true;
            }
        }
        false
    };
    let mut has_fusable_adjacent = false;
    {
        let mut prev_desc: Option<u32> = None;
        let mut saw_end = false;
        for op in ops.iter() {
            match *op {
                PlannedOp::BeginPass { desc, .. } => {
                    if saw_end {
                        if let (Some(i1), Some(i2)) = (prev_desc, desc) {
                            if pairs_may_fuse(
                                &arenas.pass_descs[i1 as usize],
                                &arenas.pass_descs[i2 as usize],
                            ) {
                                has_fusable_adjacent = true;
                                break;
                            }
                        }
                    }
                    prev_desc = desc;
                    saw_end = false;
                }
                PlannedOp::EndPass { .. } => {
                    saw_end = true;
                }
                _ => {
                    if saw_end {
                        prev_desc = None;
                        saw_end = false;
                    }
                }
            }
        }
    }
    if !has_fusable_adjacent {
        return 0;
    }

    // Rebuild into the plan's spare op list; the old list becomes the spare afterwards.
    let mut out = core::mem::take(&mut arenas.spare_ops);
    out.clear();
    out.reserve(ops.len());
    let orig: &[PlannedOp] = ops;
    let mut fused_pass_ids = core::mem::take(&mut arenas.spare_pass_ids);
    let mut fused_count = 0u64;
    let mut subset_mrt_fused_count = 0u64;
    let mut idx = 0usize;

    while idx < orig.len() {
        let PlannedOp::BeginPass {
            pass_id: pid1,
            unsplittable: unspl1,
            desc: Some(d1_idx),
            array_len: arr1,
        } = orig[idx]
        else {
            out.push(orig[idx]);
            idx += 1;
            continue;
        };
        let d1 = &arenas.pass_descs[d1_idx as usize];

        // Locate matching EndPass for pass 1.
        let mut end1 = idx + 1;
        while end1 < orig.len() {
            if matches!(orig[end1], PlannedOp::EndPass { .. }) {
                break;
            }
            end1 += 1;
        }
        if end1 >= orig.len() {
            out.extend_from_slice(&orig[idx..]);
            break;
        }

        // Fast skip if the immediately following op is not a BeginPass sharing a target with d1.
        let next_may_fuse = matches!(
            orig.get(end1 + 1),
            Some(PlannedOp::BeginPass { desc: Some(d2_idx), .. })
                if pairs_may_fuse(d1, &arenas.pass_descs[*d2_idx as usize])
        );
        if !next_may_fuse {
            out.extend_from_slice(&orig[idx..=end1]);
            idx = end1 + 1;
            continue;
        }

        let fb1 = has_pass_flag(
            pass_flags,
            pid1,
            PASS_FLAG_SELF_FEEDBACK | PASS_FLAG_FB_FETCH_BARRIER,
        );
        let p1_body = &orig[(idx + 1)..end1];
        let p1_has_sync = pass_has_sync_or_non_render_op(p1_body);
        let p1_has_uav_write = pass_has_uav_write(
            p1_body,
            arenas,
            pass_use_resources.get(&pid1).map(|v| v.as_slice()),
        );
        // #250.3A: Seam resets viewport 0 only; never fuse a follow-on pass after multi-viewport P1!
        let p1_multi_vp = pass_uses_multi_viewport(p1_body, arenas);
        if p1_has_sync
            || p1_has_uav_write
            || p1_multi_vp
            || pass_visibility_for(pass_visibility, pid1).is_some()
            || pass_separate_stencil_for(pass_separate_stencil, pid1).is_some()
            || pass_stencil_resolve_for(pass_stencil_resolve, pid1).is_some()
            || eval_gmem_eligible_for_fusion(d1, registry, chip_id, allow_gmem_batch, allow_ubwc_batch, fb1)
                .is_none()
        {
            out.extend_from_slice(&orig[idx..=end1]);
            idx = end1 + 1;
            continue;
        }

        // The fused pass is written straight into `out`: its BeginPass slot is patched once the
        // merged descriptor is known, and `out[body_start..]` is the merged body so far.
        let begin_slot = out.len();
        out.push(orig[idx]);
        let body_start = out.len();
        out.extend_from_slice(p1_body);
        let mut merged_desc: Option<RenderPassDescriptor> = None;
        let mut merged_unspl = unspl1;
        let mut merged_draws = p1_body.iter().filter(|o| is_draw_op(o)).count();
        let mut cur_ds_read_only = pass_ds_read_only.get(pid1 as usize).copied().unwrap_or(false);
        fused_pass_ids.clear();
        fused_pass_ids.push(pid1);
        let mut cur_end = end1;

        // Greedily fuse immediately adjacent legal GMEM passes (P1 + P2 + P3 ...) with ZERO
        // intervening operations between EndPass(a) and BeginPass(b).
        while cur_end + 1 < orig.len() {
            let next_begin = cur_end + 1;
            let PlannedOp::BeginPass {
                pass_id: pid2,
                unsplittable: unspl2,
                desc: Some(d2_idx),
                array_len: arr2,
            } = orig[next_begin]
            else {
                break;
            };
            if arr1 != arr2 {
                break;
            }
            let d2 = &arenas.pass_descs[d2_idx as usize];
            let mut end2 = next_begin + 1;
            while end2 < orig.len() {
                if matches!(orig[end2], PlannedOp::EndPass { .. }) {
                    break;
                }
                end2 += 1;
            }
            if end2 >= orig.len() {
                break;
            }
            let p2_body = &orig[(next_begin + 1)..end2];
            let p2_has_sync = pass_has_sync_or_non_render_op(p2_body);
            // Block BOTH P1 and P2 UAV writes (bindless + useResource/useHeap) for RAW/WAW/WAR safety!
            let p2_has_uav_write = pass_has_uav_write(
                p2_body,
                arenas,
                pass_use_resources.get(&pid2).map(|v| v.as_slice()),
            );
            let p2_multi_vp = pass_uses_multi_viewport(p2_body, arenas);
            let p2_draws = p2_body.iter().filter(|o| is_draw_op(o)).count();
            let fb2 = has_pass_flag(
                pass_flags,
                pid2,
                PASS_FLAG_SELF_FEEDBACK | PASS_FLAG_FB_FETCH_BARRIER,
            );
            // P2 is not checked for GMEM on its own: its Load is replaced by P1's load action in
            // the merged descriptor, which try_merge_gmem_pass_descs checks (e.g. a Load+Store P2 on
            // an unpadded linear target fuses behind a Clear+Store P1).
            let merged_body_len = out.len() - body_start;
            if p2_has_sync
                || p2_has_uav_write
                || fb2
                || pass_visibility_for(pass_visibility, pid2).is_some()
                || pass_separate_stencil_for(pass_separate_stencil, pid2).is_some()
                || pass_stencil_resolve_for(pass_stencil_resolve, pid2).is_some()
                || d2.render_mode != RenderMode::Gmem
                || merged_body_len + 5 + p2_body.len() > precheck_max_ops
                || merged_draws + p2_draws > precheck_max_draws
            {
                break;
            }
            // If P2 introduces MSAA resolve targets, verify earlier fused pass bodies AND their
            // useResource:/useHeap: declarations do NOT read any of P2's resolve targets!
            let p2_resolve_targets: Vec<(u64, u64, u64)> = d2
                .color_attachments
                .iter()
                .filter_map(|a| a.resolve_texture)
                .map(|rt| {
                    let (va, end) = registry
                        .get_descriptor(rt)
                        .map(|d| {
                            let v = d.gpu_addr.va;
                            (v, v.saturating_add(d.gpu_addr.size_bytes))
                        })
                        .unwrap_or((0, 0));
                    (rt.id, va, end)
                })
                .collect();
            if pass_body_references_any_target(
                &out[body_start..],
                arenas,
                &fused_pass_ids,
                pass_use_resources,
                &p2_resolve_targets,
                registry,
            ) {
                break;
            }
            let cur_desc = merged_desc.as_ref().unwrap_or(d1);
            let Some((
                next_merged,
                bin_w,
                bin_h,
                used_subset_mrt,
                d1_only_targets,
                d2_only_targets,
            )) = try_merge_gmem_pass_descs(
                cur_desc,
                d2,
                cur_ds_read_only,
                allow_subset_mrt,
                registry,
                chip_id,
                allow_gmem_batch,
                allow_ubwc_batch,
            )
            else {
                break;
            };
            let merged_tiles = next_merged
                .render_width
                .div_ceil(bin_w.max(1))
                .saturating_mul(next_merged.render_height.div_ceil(bin_h.max(1)));
            let eff_max_ops = if allow_single_tile_boost && merged_tiles <= 1 {
                precheck_max_ops
            } else {
                max_fused_pass_ops
            };
            let eff_max_draws = if allow_single_tile_boost && merged_tiles <= 1 {
                precheck_max_draws
            } else {
                max_fused_pass_draws
            };
            if merged_body_len + 5 + p2_body.len() > eff_max_ops
                || merged_draws + p2_draws > eff_max_draws
            {
                break;
            }
            // v132b hazard guards for subset-MRT union fusion:
            // - Attachments kept active from P1 (omitted in P2) must NOT be referenced by P2.
            // - Attachments newly introduced in P2 (omitted in P1) must NOT be referenced by P1..Pk.
            if !d1_only_targets.is_empty()
                && pass_body_references_any_target(
                    p2_body,
                    arenas,
                    &[pid2],
                    pass_use_resources,
                    &d1_only_targets,
                    registry,
                )
            {
                break;
            }
            if !d2_only_targets.is_empty()
                && pass_body_references_any_target(
                    &out[body_start..],
                    arenas,
                    &fused_pass_ids,
                    pass_use_resources,
                    &d2_only_targets,
                    registry,
                )
            {
                break;
            }

            // #250.1: Enforce conservative tile-multiplied IB dword + BO + reloc upper-bound
            // guard BEFORE accepting fusion so planner fusion NEVER overflows emitter IB limits!
            fused_pass_ids.push(pid2);
            let (cand_body_dw, cand_total_dw, cand_bos, cand_relocs) =
                estimate_fused_gmem_ib_budget(
                    &next_merged,
                    arenas,
                    &out[body_start..],
                    p2_body,
                    1,
                    &fused_pass_ids,
                    pass_use_resources,
                    bin_w,
                    bin_h,
                    &mut budget_bos,
                );
            if cand_body_dw > u64::from(max_ib_dwords.saturating_sub(16))
                || cand_total_dw > u64::from(max_ib_dwords)
                || cand_bos > max_ib_bo_refs as usize
                || cand_relocs > max_ib_relocs
            {
                fused_pass_ids.pop();
                break;
            }

            // Seam state reset: restore exact Metal default render-encoder state before P2's body
            // so zero DepthStencil / BlendColor / DepthBias / CullMode / ClipMode / Viewport0 /
            // FsPrefetch state ever leaks from P1 into P2!
            let w = next_merged.render_width;
            let h = next_merged.render_height;
            out.push(PlannedOp::SetDepthStencilState {
                ds: DepthStencilState::default(),
            });
            out.push(PlannedOp::SetBlendColor {
                rgba: [0.0, 0.0, 0.0, 0.0],
            });
            out.push(PlannedOp::SetDepthBias {
                depth_bias: 0.0,
                slope_scale: 0.0,
                clamp: 0.0,
                depth_clip_clamp: false,
                flags: native_metal_schema::depth_bias_flags::APPLY_CLIP_MODE
                    | native_metal_schema::depth_bias_flags::HAS_CULL_STATE
                    | native_metal_schema::depth_bias_flags::FRONT_CW,
            });
            out.push(PlannedOp::SetViewportScissor {
                viewport: ViewportRect {
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width: w as f32,
                    height: h as f32,
                    znear: 0.0,
                    zfar: 1.0,
                },
                scissor: ScissorRect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                },
                viewport_index: 0,
                flags: 0,
            });
            out.push(PlannedOp::SetFsPrefetch {
                payload: NmFsPrefetchPayload::default(),
            });
            out.extend_from_slice(p2_body);
            // Preserve P2's useResource:/useHeap: declarations on the fused pass (pid1).
            if let Some(p2_used) = pass_use_resources.remove(&pid2) {
                let dst = pass_use_resources.entry(pid1).or_default();
                for (tok, acc) in p2_used {
                    if let Some(existing) = dst.iter_mut().find(|(t, _)| *t == tok) {
                        existing.1 |= acc;
                    } else {
                        dst.push((tok, acc));
                    }
                }
            }
            merged_desc = Some(next_merged);
            merged_unspl = merged_unspl || unspl2;
            merged_draws += p2_draws;
            let n = pass_draw_counts.get(pid2 as usize).copied().unwrap_or(0);
            if n != 0 {
                let idx = pid1 as usize;
                if idx >= pass_draw_counts.len() { pass_draw_counts.resize(idx + 1, 0); }
                pass_draw_counts[idx] = pass_draw_counts[idx].saturating_add(n);
            }
            cur_ds_read_only =
                cur_ds_read_only && pass_ds_read_only.get(pid2 as usize).copied().unwrap_or(false);
            cur_end = end2;
            fused_count += 1;
            if used_subset_mrt {
                subset_mrt_fused_count += 1;
            }
            // #250.3A: If P2 used multi-viewport, stop chaining further passes after P2 so P3
            // cannot inherit dirty viewports 1..15!
            if p2_multi_vp {
                break;
            }
        }

        let desc = match merged_desc {
            Some(m) => {
                let i = arenas.pass_descs.len() as u32;
                arenas.pass_descs.push(m);
                i
            }
            None => d1_idx,
        };
        out[begin_slot] = PlannedOp::BeginPass {
            pass_id: pid1,
            unsplittable: merged_unspl,
            desc: Some(desc),
            array_len: arr1,
        };
        out.push(PlannedOp::EndPass { pass_id: pid1 });
        idx = cur_end + 1;
    }

    if log_fast_sync && fused_count > 0 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static G_TOTAL_FUSED: AtomicU64 = AtomicU64::new(0);
        static G_SUBSET_FUSED: AtomicU64 = AtomicU64::new(0);
        let prev = G_TOTAL_FUSED.fetch_add(fused_count, Ordering::Relaxed);
        let tot = prev + fused_count;
        let sub = G_SUBSET_FUSED.fetch_add(subset_mrt_fused_count, Ordering::Relaxed)
            + subset_mrt_fused_count;
        if prev == 0 || (prev / 200) != (tot / 200) {
            eprintln!(
                "[NM-V2] PassFusion: total_fused={} subset_mrt_fused={} batch_fused={}",
                tot, sub, fused_count
            );
        }
    }

    arenas.spare_pass_ids = fused_pass_ids;
    arenas.spare_ops = core::mem::replace(ops, out);
    fused_count
}

#[derive(Debug, Clone)]
pub struct FrozenBatch {
    pub batch_id: u64,
    pub address_space_generation: u64,
    pub batch_bytes: Vec<u8>,
    pub leases: ResourceLeaseSet,
    pub required_cache_actions: Vec<CacheAction>,
    pub command_count: usize,
    pub telemetry: BatchTelemetryStats,
    pub ubwc_flags_initialized: Vec<u64>,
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

#[derive(Debug)]
pub struct PreparedSubmit {
    batch_id: u64,
    leases: ResourceLeaseSet,
}

impl PreparedSubmit {
    pub fn leases(&self) -> &ResourceLeaseSet {
        &self.leases
    }

    pub fn into_leases(self) -> ResourceLeaseSet {
        self.leases
    }
}

impl BatchLifecycleManager {
    pub fn new(max_inflight: usize) -> Self {
        Self {
            max_inflight,
            inflight: VecDeque::new(),
            discarded_on_reset: 0,
        }
    }

    /// Pre-validate inflight slot capacity and resource lease liveness/ancestors BEFORE kernel
    /// `submit_ibs`, so post-submit tracking can never fail once a live fence is issued.
    pub fn prepare_submit(
        &self,
        registry: &ResourceRegistry,
        frozen: &FrozenBatch,
    ) -> Result<PreparedSubmit, PlanError> {
        if self.inflight.len() >= self.max_inflight {
            return Err(PlanError::InflightLimitExceeded(self.max_inflight));
        }
        let expanded = registry.prepare_leases(&frozen.leases)?;
        Ok(PreparedSubmit {
            batch_id: frozen.batch_id,
            leases: expanded,
        })
    }

    /// R15-3 zero-alloc variant: consumes `leases` in place (expanding any ancestors in place)
    /// so `prepare_submit` allocates zero `FxHashMap`s in steady state.
    pub fn prepare_submit_in_place(
        &self,
        registry: &ResourceRegistry,
        batch_id: u64,
        leases: ResourceLeaseSet,
    ) -> Result<PreparedSubmit, PlanError> {
        let mut ancestors = Vec::new();
        self.prepare_submit_in_place_with_scratch(registry, batch_id, leases, &mut ancestors)
    }

    pub fn prepare_submit_in_place_with_scratch(
        &self,
        registry: &ResourceRegistry,
        batch_id: u64,
        mut leases: ResourceLeaseSet,
        ancestors_scratch: &mut Vec<(NmResourceToken, u32)>,
    ) -> Result<PreparedSubmit, PlanError> {
        if self.inflight.len() >= self.max_inflight {
            return Err(PlanError::InflightLimitExceeded(self.max_inflight));
        }
        registry.prepare_leases_in_place_with_scratch(&mut leases, ancestors_scratch)?;
        Ok(PreparedSubmit { batch_id, leases })
    }

    /// Fused single-pass prepare + pin for the unlocked kernel submit path: validates inflight
    /// capacity, liveness, ancestors, and pins `active_leases += 1` in ONE `registry.resources`
    /// pass (eliminating the separate `pin_prepared_leases` HashMap pass).
    /// Construct a `PreparedSubmit` from leases already validated, expanded, and pinned in Phase 1
    /// (`CommandPlan::prepare_inprocess_and_pin_with_scratch`), avoiding a second `registry.resources` pass.
    pub fn prepare_already_pinned_submit(
        &self,
        batch_id: u64,
        leases: ResourceLeaseSet,
    ) -> Result<PreparedSubmit, (PlanError, ResourceLeaseSet)> {
        if self.inflight.len() >= self.max_inflight {
            return Err((PlanError::InflightLimitExceeded(self.max_inflight), leases));
        }
        Ok(PreparedSubmit { batch_id, leases })
    }

    /// Finalize a batch whose leases were already pinned WITHOUT touching `registry.resources`
    /// `last_use_fences` (v410). Safe on single-queue tunnel submission when callers query
    /// `newest_inflight_fence_for` for active resources with empty `last_use_fences`.
    pub fn commit_pinned_fast(
        &mut self,
        prepared: PreparedSubmit,
        fence: NmFenceToken,
    ) {
        self.inflight.push_back(InflightBatch {
            batch_id: prepared.batch_id,
            fence,
            leases: prepared.leases,
        });
    }

    /// Return the newest in-flight fence value whose lease set references `token_id`.
    pub fn newest_inflight_fence_for(&self, token_id: u64) -> Option<u64> {
        let mut newest: Option<u64> = None;
        for batch in self.inflight.iter().rev() {
            if let Some(cur) = newest {
                if batch.fence.value <= cur {
                    continue;
                }
            }
            if batch.leases.contains_id_any_gen(token_id) {
                newest = Some(batch.fence.value);
            }
        }
        newest
    }

    pub fn prepare_and_pin_submit_in_place_with_scratch(
        &self,
        registry: &mut ResourceRegistry,
        batch_id: u64,
        mut leases: ResourceLeaseSet,
        ancestors_scratch: &mut Vec<(NmResourceToken, u32)>,
    ) -> Result<PreparedSubmit, PlanError> {
        if self.inflight.len() >= self.max_inflight {
            return Err(PlanError::InflightLimitExceeded(self.max_inflight));
        }
        registry.prepare_and_pin_leases_in_place_with_scratch(&mut leases, ancestors_scratch)?;
        Ok(PreparedSubmit { batch_id, leases })
    }

    /// Infallibly bind a pre-validated submission to its kernel fence token.
    pub fn commit_prepared(
        &mut self,
        registry: &mut ResourceRegistry,
        prepared: PreparedSubmit,
        fence: NmFenceToken,
    ) {
        registry.commit_prepared_leases(&prepared.leases, fence);
        self.inflight.push_back(InflightBatch {
            batch_id: prepared.batch_id,
            fence,
            leases: prepared.leases,
        });
    }

    /// Finalize a batch whose leases were already pinned via `ResourceRegistry::pin_prepared_leases`
    /// prior to releasing the device lock around the kernel submit ioctl.
    pub fn commit_pinned(
        &mut self,
        registry: &mut ResourceRegistry,
        prepared: PreparedSubmit,
        fence: NmFenceToken,
    ) {
        registry.finalize_pinned_leases(&prepared.leases, fence);
        self.inflight.push_back(InflightBatch {
            batch_id: prepared.batch_id,
            fence,
            leases: prepared.leases,
        });
    }

    pub fn track_submitted(
        &mut self,
        registry: &mut ResourceRegistry,
        frozen: &FrozenBatch,
        fence: NmFenceToken,
    ) -> Result<(), PlanError> {
        let prepared = self.prepare_submit(registry, frozen)?;
        self.commit_prepared(registry, prepared, fence);
        Ok(())
    }

    /// Completion-driven retirement: releases leases & frees `PendingDestroy` resources.
    pub fn on_gpu_completion(
        &mut self,
        registry: &mut ResourceRegistry,
        completed_fence: NmFenceToken,
    ) -> Vec<NmResourceToken> {
        let mut unused_pool = Vec::new();
        self.on_gpu_completion_recycling(registry, completed_fence, &mut unused_pool, 0)
    }

    /// R15-3 recycling variant: retires completed batches in-place (zero VecDeque alloc) and
    /// returns released `ResourceLeaseSet`s to `lease_pool` for reuse in `checkout_plan`.
    pub fn on_gpu_completion_recycling(
        &mut self,
        registry: &mut ResourceRegistry,
        completed_fence: NmFenceToken,
        lease_pool: &mut Vec<ResourceLeaseSet>,
        max_pool: usize,
    ) -> Vec<NmResourceToken> {
        let mut retired = Vec::new();
        let count = self.inflight.len();
        for _ in 0..count {
            if let Some(mut batch) = self.inflight.pop_front() {
                if batch.fence.is_reached_by(&completed_fence) {
                    let mut freed =
                        registry.release_leases_on_completion(&batch.leases, completed_fence);
                    retired.append(&mut freed);
                    if lease_pool.len() < max_pool && batch.leases.capacity() <= 2048 {
                        batch.leases.clear();
                        lease_pool.push(batch.leases);
                    }
                } else {
                    self.inflight.push_back(batch);
                }
            }
        }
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

#[cfg(test)]
mod deferred_store_action_tests {
    use super::*;
    use crate::layout::{compute_tiled63_layout, required_linear_bytes_per_row_msaa};
    use crate::resource::MemoryLimits;
    use native_metal_schema::{
        attachment_flags, validate_command_batch, visibility_flags, CoherencyMode, NmGpuAddress,
        ResourceKind, ADRENO740_VA_START,
    };

    fn make_tex_desc(
        id: u64,
        va: u64,
        size: u64,
        fmt: PixelFormat,
        layout: ImageLayout,
        w: u32,
        h: u32,
        stride: u32,
    ) -> NmResourceDescriptor {
        let mut vis = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis.capability_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
        NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: 1,
                size_bytes: size,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: vis,
            layout: layout as u16,
            pixel_format: fmt as u16,
            width: w,
            height: h,
            stride_bytes: stride,
        }
    }

    fn extract_begin_pass_payload(batch_bytes: &[u8]) -> NmRenderPassBeginPayload {
        let hdr = validate_command_batch(batch_bytes, 1).expect("valid batch");
        let cmds_off = hdr.commands_offset as usize;
        let rec_size = core::mem::size_of::<NmCommandRecord>();
        for i in 0..hdr.command_count as usize {
            let cmd = unsafe {
                core::ptr::read_unaligned(
                    batch_bytes[cmds_off + i * rec_size..]
                        .as_ptr()
                        .cast::<NmCommandRecord>(),
                )
            };
            if cmd.opcode == CommandOpcode::BeginPass as u16 {
                let off = hdr.payload_offset as usize + cmd.payload_offset as usize;
                return unsafe {
                    core::ptr::read_unaligned(
                        batch_bytes[off..].as_ptr().cast::<NmRenderPassBeginPayload>(),
                    )
                };
            }
        }
        panic!("BeginPass command not found in frozen batch");
    }

    #[test]
    fn deferred_color_store_action_enables_msaa_resolve_and_leases_target() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        // 300x150 4x MSAA linear texture padded to align_up(150, 4) = 152 rows (4864 * 152 = 739328 B).
        let msaa_pitch = required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 300, 4);
        assert_eq!(msaa_pitch, 4864);
        let msaa_size = u64::from(msaa_pitch) * 152;
        let msaa_tok = reg
            .register_resource(
                make_tex_desc(
                    1,
                    ADRENO740_VA_START + 0x10_0000,
                    msaa_size,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    300,
                    150,
                    msaa_pitch,
                ),
                None,
                None,
            )
            .unwrap();

        let res_pitch = required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 300, 1);
        let res_size = u64::from(res_pitch) * 152;
        let res_tok = reg
            .register_resource(
                make_tex_desc(
                    2,
                    ADRENO740_VA_START + 0x30_0000,
                    res_size,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    300,
                    150,
                    res_pitch,
                ),
                None,
                None,
            )
            .unwrap();

        let mut plan = CommandPlan::new(
            1,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );
        // Simulate MTLStoreActionUnknown on Memoryless MSAA (initially DontCare, resolve_texture = None).
        let rp = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: msaa_tok,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::DontCare,
                clear_value: [0; 4],
            }],
            depth_stencil_attachment: None,
            render_width: 300,
            render_height: 150,
            sample_count: 4,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        plan.begin_render_pass_with_desc(rp, true).unwrap();
        // Deferred setColorStoreAction:MTLStoreActionMultisampleResolve atIndex:0
        plan.set_color_store_action(0, StoreAction::MultisampleResolve, Some(res_tok))
            .unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let pl = extract_begin_pass_payload(&frozen.batch_bytes);
        assert_eq!(pl.render_mode, RenderMode::Gmem as u32);
        assert_eq!(pl.colors[0].store_action, StoreAction::MultisampleResolve as u16);
        assert_ne!(pl.colors[0].flags & attachment_flags::HAS_RESOLVE_TARGET, 0);
        // Resolve target must be leased for write in the frozen batch!
        assert!(frozen
            .leases
            .iter()
            .any(|(tok, mask)| tok == res_tok && (mask & ACCESS_WRITE) != 0));
    }

    #[test]
    fn deferred_color_store_action_can_clear_resolve_and_rejects_invalid_args() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();
        let msaa_pitch = required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 64, 4);
        let msaa_tok = reg
            .register_resource(
                make_tex_desc(
                    10,
                    ADRENO740_VA_START + 0x10_0000,
                    u64::from(msaa_pitch) * 64,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    64,
                    64,
                    msaa_pitch,
                ),
                None,
                None,
            )
            .unwrap();
        let res_pitch = required_linear_bytes_per_row_msaa(PixelFormat::Bgra8Unorm as u16, 64, 1);
        let res_tok = reg
            .register_resource(
                make_tex_desc(
                    11,
                    ADRENO740_VA_START + 0x20_0000,
                    u64::from(res_pitch) * 64,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    64,
                    64,
                    res_pitch,
                ),
                None,
                None,
            )
            .unwrap();

        let mut plan = CommandPlan::new(
            2,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );
        // No open pass -> PassNotOpen.
        assert_eq!(
            plan.set_color_store_action(0, StoreAction::DontCare, None),
            Err(PlanError::PassNotOpen)
        );

        let rp = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: msaa_tok,
                resolve_texture: Some(res_tok),
                load_action: LoadAction::Clear,
                store_action: StoreAction::MultisampleResolve,
                clear_value: [0; 4],
            }],
            depth_stencil_attachment: None,
            render_width: 64,
            render_height: 64,
            sample_count: 4,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        plan.begin_render_pass_with_desc(rp, true).unwrap();
        // Out-of-bounds index rejected.
        assert!(plan.set_color_store_action(1, StoreAction::DontCare, None).is_err());
        // Aliasing resolve_texture == color texture rejected.
        assert!(plan
            .set_color_store_action(0, StoreAction::MultisampleResolve, Some(msaa_tok))
            .is_err());
        // Switching MultisampleResolve -> Store clears resolve_texture.
        plan.set_color_store_action(0, StoreAction::Store, None).unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let pl = extract_begin_pass_payload(&frozen.batch_bytes);
        assert_eq!(pl.colors[0].store_action, StoreAction::Store as u16);
        assert_eq!(pl.colors[0].flags & attachment_flags::HAS_RESOLVE_TARGET, 0);
    }

    #[test]
    fn deferred_depth_and_stencil_store_actions_update_independently() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        let ds_tiled = compute_tiled63_layout(64, 64, PixelFormat::Depth32FloatStencil8 as u16, 1, 1)
            .expect("tiled63 layout");
        let ds_tok = reg
            .register_resource(
                make_tex_desc(
                    20,
                    ADRENO740_VA_START + 0x40_0000,
                    ds_tiled.total_bo_bytes,
                    PixelFormat::Depth32FloatStencil8,
                    ImageLayout::Tiled6_3,
                    64,
                    64,
                    ds_tiled.pixel_pitch,
                ),
                None,
                None,
            )
            .unwrap();

        let mut plan = CommandPlan::new(
            3,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );
        let init_stencil_flags = attachment_flags::HAS_STENCIL_ACTIONS
            | ((LoadAction::Clear as u32) << attachment_flags::STENCIL_LOAD_SHIFT)
            | ((StoreAction::DontCare as u32) << attachment_flags::STENCIL_STORE_SHIFT);
        let rp = RenderPassDescriptor {
            color_attachments: Vec::new(),
            depth_stencil_attachment: Some(RenderPassAttachment {
                texture: ds_tok,
                resolve_texture: None,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0x3F80_0000, 0, 0, 0],
            }),
            render_width: 64,
            render_height: 64,
            sample_count: 1,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0xAA,
            stencil_flags: init_stencil_flags,
        };
        plan.begin_render_pass_with_desc(rp, true).unwrap();
        // Reject MultisampleResolve on depth & stencil.
        assert!(plan.set_depth_store_action(StoreAction::MultisampleResolve).is_err());
        assert!(plan.set_stencil_store_action(StoreAction::MultisampleResolve).is_err());
        // Switch depth Store -> DontCare and stencil DontCare -> Store independently.
        plan.set_depth_store_action(StoreAction::DontCare).unwrap();
        plan.set_stencil_store_action(StoreAction::Store).unwrap();
        plan.end_render_pass().unwrap();

        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let pl = extract_begin_pass_payload(&frozen.batch_bytes);
        assert_eq!(pl.depth_stencil.store_action, StoreAction::DontCare as u16);
        assert_ne!(pl.depth_stencil.flags & attachment_flags::HAS_STENCIL_ACTIONS, 0);
        let s_load = (pl.depth_stencil.flags >> attachment_flags::STENCIL_LOAD_SHIFT)
            & attachment_flags::STENCIL_LOAD_MASK;
        let s_store = (pl.depth_stencil.flags >> attachment_flags::STENCIL_STORE_SHIFT)
            & attachment_flags::STENCIL_STORE_MASK;
        assert_eq!(s_load, LoadAction::Clear as u32);
        assert_eq!(s_store, StoreAction::Store as u32);
    }

    #[test]
    fn nm03_layered_fb_fetch_rejected_and_msaa_demoted() {
        use native_metal_schema::{BlendFactor, BlendOp, CullMode};
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut cache = CacheOwnershipTracker::default();

        let make_shader_desc = |id: u64, va: u64| NmResourceDescriptor {
            token: NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::ShaderBinary as u16,
                flags: 0,
            },
            gpu_addr: native_metal_schema::NmGpuAddress {
                va,
                size_bytes: 4096,
                align_bytes: 4096,
                address_space_generation: 1,
                flags: 0,
            },
            visibility: ResourceRegistry::default_visibility_for(
                CoherencyMode::OwnedCoherent,
                false,
            ),
            pixel_format: 0,
            layout: 0,
            width: 4096,
            height: 1,
            stride_bytes: 4096,
        };
        let vs_tok = reg
            .register_resource(make_shader_desc(1, ADRENO740_VA_START + 0x10_0000), None, None)
            .unwrap();
        let fs_tok = reg
            .register_resource(make_shader_desc(2, ADRENO740_VA_START + 0x11_0000), None, None)
            .unwrap();
        let rt_tok = reg
            .register_resource(
                make_tex_desc(
                    3,
                    ADRENO740_VA_START + 0x20_0000,
                    2 * 64 * 256,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    64,
                    64,
                    256,
                ),
                None,
                None,
            )
            .unwrap();

        let pso = RenderPipelineState {
            vs_shader: vs_tok,
            vs_offset: 0,
            vs_constlen_vec4s: 4,
            vs_instrlen: 1,
            vs_full_regs: 4,
            vs_half_regs: 0,
            vs_branchstack: 0,
            vs_flags: 0,
            fs_shader: fs_tok,
            fs_offset: 0,
            fs_constlen_vec4s: 4,
            fs_instrlen: 1,
            fs_full_regs: 4,
            fs_half_regs: 0,
            fs_branchstack: 0,
            fs_flags: 1u32 << 8, // [[color(0)]] framebuffer fetch
            vpc_stride: 4,
            pos_loc: 0,
            psize_loc: 0xFC,
            num_nonpos_var: 0,
            vs_out_count: 1,
            vfd_vertex_regid: 0xFC,
            vfd_instance_regid: 0xFC,
            ps_ij_persp_pixel_regid: 0xFC,
            vs_out_reg: [0; 4],
            vs_vpc_dst: [0; 4],
            cull_mode: CullMode::None,
            front_facing_cw: false,
            sample_count: 1,
            color_write_mask: 0xF,
            blend_enable: false,
            src_rgb_factor: BlendFactor::One,
            dst_rgb_factor: BlendFactor::Zero,
            rgb_blend_op: BlendOp::Add,
            src_alpha_factor: BlendFactor::One,
            dst_alpha_factor: BlendFactor::Zero,
            alpha_blend_op: BlendOp::Add,
            mrt0_format: PixelFormat::Bgra8Unorm as u16,
            ps_output_regid: 0,
            ps_sysval_regs: 0,
        };

        // 1. Layered FB-fetch (array_len = 2) rejected in BOTH GMEM and SYSMEM!
        for mode in [RenderMode::Gmem, RenderMode::Sysmem] {
            let mut plan = CommandPlan::new(
                10,
                BackendKind::XnuAdreno,
                0,
                batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
            );
            let rp = RenderPassDescriptor {
                color_attachments: vec![RenderPassAttachment {
                    texture: rt_tok,
                    resolve_texture: None,
                    load_action: LoadAction::Clear,
                    store_action: StoreAction::Store,
                    clear_value: [0; 4],
                }],
                depth_stencil_attachment: None,
                render_width: 64,
                render_height: 64,
                sample_count: 1,
                render_mode: mode,
                stencil_clear_value: 0,
                stencil_flags: 0,
            };
            plan.begin_render_pass_with_desc_array_len(rp, true, 2).unwrap();
            plan.bind_render_pipeline(pso).unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
            plan.end_render_pass().unwrap();
            assert!(matches!(
                plan.freeze_to_batch(&reg, &mut cache, 1),
                Err(PlanError::Emit(EmitStatus::UnsupportedFeature))
            ));
        }

        // 2. Non-layered MSAA 4x FB-fetch demotes cleanly from GMEM to SYSMEM!
        let msaa_tok = reg
            .register_resource(
                make_tex_desc(
                    4,
                    ADRENO740_VA_START + 0x30_0000,
                    64 * 1024,
                    PixelFormat::Bgra8Unorm,
                    ImageLayout::Linear,
                    64,
                    64,
                    1024,
                ),
                None,
                None,
            )
            .unwrap();
        let mut msaa_pso = pso;
        msaa_pso.sample_count = 4;
        let mut plan = CommandPlan::new(
            11,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );
        let rp = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: msaa_tok,
                resolve_texture: None,
                load_action: LoadAction::Load,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
            }],
            depth_stencil_attachment: None,
            render_width: 64,
            render_height: 64,
            sample_count: 4,
            render_mode: RenderMode::Gmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        plan.begin_render_pass_with_desc(rp, true).unwrap();
        plan.bind_render_pipeline(msaa_pso).unwrap();
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0).unwrap();
        plan.end_render_pass().unwrap();
        let frozen = plan.freeze_to_batch(&reg, &mut cache, 1).unwrap();
        let pl = extract_begin_pass_payload(&frozen.batch_bytes);
        assert_eq!(pl.render_mode, RenderMode::Sysmem as u32);
    }
}

#[cfg(test)]
mod plan_arena_tests {
    use super::*;
    use crate::resource::MemoryLimits;
    use native_metal_schema::{
        visibility_flags, BlendFactor, BlendOp, CoherencyMode, CullMode, NmGpuAddress,
        ResourceKind, VertexFormat, ADRENO740_VA_START,
    };
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    /// Counts heap allocations made by the current thread (tests run on their own threads).
    struct CountingAlloc;
    std::thread_local! {
        static ALLOCS: Cell<u64> = const { Cell::new(0) };
    }
    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            unsafe { System.realloc(p, l, n) }
        }
    }
    #[global_allocator]
    static COUNTING: CountingAlloc = CountingAlloc;

    fn allocs() -> u64 {
        ALLOCS.with(|c| c.get())
    }

    struct Toks {
        rt: NmResourceToken,
        vs: NmResourceToken,
        fs: NmResourceToken,
        vb: NmResourceToken,
        ubo: NmResourceToken,
        pool: NmResourceToken,
        tex: NmResourceToken,
    }

    fn register(reg: &mut ResourceRegistry, id: u64, kind: ResourceKind, size: u64, w: u32, h: u32) -> NmResourceToken {
        let mut vis = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis.capability_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
        let tex = kind == ResourceKind::Texture2D;
        reg.register_resource(
            NmResourceDescriptor {
                token: NmResourceToken { id, generation: 1, kind: kind as u16, flags: 0 },
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + id * 0x10_0000,
                    address_space_generation: 1,
                    size_bytes: size,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: vis,
                layout: ImageLayout::Linear as u16,
                pixel_format: if tex { PixelFormat::Bgra8Unorm as u16 } else { 0 },
                width: w,
                height: h,
                stride_bytes: if tex { w * 4 } else { size as u32 },
            },
            None,
            None,
        )
        .unwrap()
    }

    fn setup() -> (ResourceRegistry, Toks) {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let toks = Toks {
            rt: register(&mut reg, 1, ResourceKind::Texture2D, 256 * 256 * 4, 256, 256),
            vs: register(&mut reg, 2, ResourceKind::ShaderBinary, 4096, 4096, 1),
            fs: register(&mut reg, 3, ResourceKind::ShaderBinary, 4096, 4096, 1),
            vb: register(&mut reg, 4, ResourceKind::Buffer, 65536, 65536, 1),
            ubo: register(&mut reg, 5, ResourceKind::Buffer, 65536, 65536, 1),
            pool: register(&mut reg, 6, ResourceKind::DescriptorPool, 65536, 65536, 1),
            tex: register(&mut reg, 7, ResourceKind::Texture2D, 64 * 64 * 4, 64, 64),
        };
        (reg, toks)
    }

    fn pso(t: &Toks) -> RenderPipelineState {
        RenderPipelineState {
            vs_shader: t.vs,
            vs_offset: 0,
            vs_constlen_vec4s: 4,
            vs_instrlen: 1,
            vs_full_regs: 4,
            vs_half_regs: 0,
            vs_branchstack: 0,
            vs_flags: 0,
            fs_shader: t.fs,
            fs_offset: 0,
            fs_constlen_vec4s: 4,
            fs_instrlen: 1,
            fs_full_regs: 4,
            fs_half_regs: 0,
            fs_branchstack: 0,
            fs_flags: 0,
            vpc_stride: 4,
            pos_loc: 0,
            psize_loc: 0xFC,
            num_nonpos_var: 0,
            vs_out_count: 1,
            vfd_vertex_regid: 0xFC,
            vfd_instance_regid: 0xFC,
            ps_ij_persp_pixel_regid: 0xFC,
            vs_out_reg: [0; 4],
            vs_vpc_dst: [0; 4],
            cull_mode: CullMode::None,
            front_facing_cw: false,
            sample_count: 1,
            color_write_mask: 0xF,
            blend_enable: false,
            src_rgb_factor: BlendFactor::One,
            dst_rgb_factor: BlendFactor::Zero,
            rgb_blend_op: BlendOp::Add,
            src_alpha_factor: BlendFactor::One,
            dst_alpha_factor: BlendFactor::Zero,
            alpha_blend_op: BlendOp::Add,
            mrt0_format: PixelFormat::Bgra8Unorm as u16,
            ps_output_regid: 0,
            ps_sysval_regs: 0,
        }
    }

    /// Two adjacent GMEM passes on one target (a fusion candidate), `draws` draws each, recorded
    /// only through the slice / iterator entry points.
    fn record(plan: &mut CommandPlan, t: &Toks, draws: u32) {
        let pso = pso(t);
        let vb = [VertexBufferBindingSpec { buffer: t.vb, offset: 0, stride: 16, per_instance: false }];
        let attrs = [
            VertexAttributeSpec { buffer_index: 0, offset: 0, format: VertexFormat::Float2, dst_regid: 0 },
            VertexAttributeSpec { buffer_index: 0, offset: 8, format: VertexFormat::Float2, dst_regid: 4 },
        ];
        let refs = [(t.tex, ACCESS_READ), (t.ubo, ACCESS_READ)];
        let consts = [7u8; 64];
        let color = [RenderPassAttachment {
            texture: t.rt,
            resolve_texture: None,
            load_action: LoadAction::Load,
            store_action: StoreAction::Store,
            clear_value: [0; 4],
        }];
        for _pass in 0..2 {
            plan.begin_render_pass_from_parts(&color, None, 256, 256, 1, RenderMode::Gmem, 0, 0, false, 0)
                .unwrap();
            for d in 0..draws {
                if d % 4 == 0 {
                    plan.bind_render_pipeline_sds_slice(pso, None, None, None, &[], 0, 0, 0, None)
                        .unwrap();
                }
                plan.set_viewport_and_scissor(
                    ViewportRect { origin_x: 0.0, origin_y: 0.0, width: 256.0, height: 256.0, znear: 0.0, zfar: 1.0 },
                    ScissorRect { x: (d * 8) % 192, y: 0, width: 64, height: 64 },
                    0,
                )
                .unwrap();
                plan.set_graphics_bindless_at_iter(0, t.pool, u64::from(d % 16) * 4096, 4096, refs.iter().copied())
                    .unwrap();
                plan.set_graphics_constants_slice(0, 0, &consts).unwrap();
                plan.set_graphics_constants_slice(4, 0, &consts[..16]).unwrap();
                plan.set_vertex_buffers_slice(&vb, &[65536], &attrs).unwrap();
                plan.draw_primitives(PrimitiveType::TriangleStrip, d * 4, 4, 1, 0).unwrap();
            }
            plan.end_render_pass().unwrap();
        }
    }

    fn new_plan() -> CommandPlan {
        CommandPlan::new(
            7,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        )
    }

    #[test]
    fn planned_op_is_a_small_copy_record() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<PlannedOp>();
        // Large payloads (pipelines, pass descriptors) live in the plan's arenas.
        assert!(core::mem::size_of::<PlannedOp>() <= 128, "{}", core::mem::size_of::<PlannedOp>());
    }

    #[test]
    fn pooled_plan_records_without_allocating_and_freezes_like_a_fresh_plan() {
        let (reg, t) = setup();

        // 12 draws per pass keeps the fused pass under the fusion op/draw budget.
        let mut fresh = new_plan();
        record(&mut fresh, &t, 12);
        let mut cache = CacheOwnershipTracker::default();
        let expect = fresh.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        assert_eq!(expect.telemetry.gmem_fused_pass_count, 1, "the two passes fuse");

        // Warm a plan, then reuse it: recording the same command buffer allocates nothing and
        // the frozen batch is byte-identical to the fresh plan's.
        let mut pooled = new_plan();
        record(&mut pooled, &t, 12);
        let mut cache = CacheOwnershipTracker::default();
        pooled.freeze_to_batch_inprocess_in_place(&reg, &mut cache, 1).unwrap();
        pooled.reset_for_reuse(7, BackendKind::XnuAdreno, 0, batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING);
        let before = allocs();
        record(&mut pooled, &t, 12);
        let record_allocs = allocs() - before;
        let mut cache = CacheOwnershipTracker::default();
        let got = pooled.freeze_to_batch_inprocess_in_place(&reg, &mut cache, 1).unwrap();
        assert_eq!(got.batch_bytes, expect.batch_bytes);
        assert_eq!(got.leases.len(), expect.leases.len());
        // Only the lease set (a B-tree) allocates while recording, independent of draw count.
        assert!(record_allocs <= 4, "recording 24 draws into a warm plan allocated {record_allocs} times");

        // Freezing allocates a fixed number of buffers, not a number proportional to draws.
        let freeze_allocs = |draws: u32, plan: &mut CommandPlan| {
            plan.reset_for_reuse(7, BackendKind::XnuAdreno, 0, batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING);
            record(plan, &t, draws);
            let mut cache = CacheOwnershipTracker::default();
            let before = allocs();
            let f = plan.freeze_to_batch_inprocess_in_place(&reg, &mut cache, 1).unwrap();
            let n = allocs() - before;
            drop(f);
            n
        };
        let mut warm = new_plan();
        freeze_allocs(12, &mut warm);
        let small = freeze_allocs(2, &mut warm);
        let large = freeze_allocs(12, &mut warm);
        assert_eq!(small, large, "freeze allocations must not grow with draw count");
    }

    #[test]
    fn rolled_back_transaction_drops_its_arena_payloads() {
        let (reg, t) = setup();
        let mut plan = new_plan();
        let color = [RenderPassAttachment {
            texture: t.rt,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: [0; 4],
        }];
        plan.begin_render_pass_from_parts(&color, None, 256, 256, 1, RenderMode::Sysmem, 0, 0, false, 0)
            .unwrap();
        let ops_before = plan.ops.len();
        let mark = plan.arenas.mark();
        let vb = [VertexBufferBindingSpec { buffer: t.vb, offset: 0, stride: 16, per_instance: false }];
        let res: Result<(), PlanError> = plan.run_transactional(|p| {
            p.bind_render_pipeline_sds_slice(pso(&t), None, None, None, &[], 0, 0, 0, None)?;
            p.set_vertex_buffers_slice(&vb, &[], &[])?;
            p.set_graphics_constants_slice(0, 0, &[1u8; 16])?;
            p.set_graphics_bindless_at_iter(0, t.pool, 32, 4096, [(t.tex, ACCESS_READ)])
        });
        assert!(res.is_err(), "misaligned bindless slice must fail the bundle");
        assert_eq!(plan.ops.len(), ops_before);
        let after = plan.arenas.mark();
        assert_eq!(after.render_pipelines, mark.render_pipelines);
        assert_eq!(after.vb_bindings, mark.vb_bindings);
        assert_eq!(after.bytes, mark.bytes);
        assert_eq!(after.resource_refs, mark.resource_refs);
        plan.end_render_pass().unwrap();
        let mut cache = CacheOwnershipTracker::default();
        let frozen = plan.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        assert_eq!(frozen.leases.len(), 1, "only the render target stays leased");
    }
}

#[cfg(test)]
mod occlusion_query_tests {
    use super::*;
    use crate::MemoryLimits;
    use native_metal_schema::{
        visibility_flags, CoherencyMode, NmCommandBatchHeader, NmGpuAddress, ADRENO740_VA_START,
    };

    fn reg_buf(reg: &mut ResourceRegistry, id: u64, size: u64) -> NmResourceToken {
        let mut vis = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis.capability_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
        reg.register_resource(
            NmResourceDescriptor {
                token: NmResourceToken {
                    id,
                    generation: 1,
                    kind: ResourceKind::Buffer as u16,
                    flags: 0,
                },
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + id * 0x10_0000,
                    address_space_generation: 1,
                    size_bytes: size,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: vis,
                layout: ImageLayout::Linear as u16,
                pixel_format: 0,
                width: size as u32,
                height: 1,
                stride_bytes: size as u32,
            },
            None,
            None,
        )
        .unwrap()
    }

    fn reg_rt(reg: &mut ResourceRegistry, id: u64) -> NmResourceToken {
        let mut vis = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis.capability_flags |= visibility_flags::GMEM_APPROVED_BY_BACKEND;
        reg.register_resource(
            NmResourceDescriptor {
                token: NmResourceToken {
                    id,
                    generation: 1,
                    kind: ResourceKind::Texture2D as u16,
                    flags: 0,
                },
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + id * 0x10_0000,
                    address_space_generation: 1,
                    size_bytes: 256 * 256 * 4,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: vis,
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::Bgra8Unorm as u16,
                width: 256,
                height: 256,
                stride_bytes: 256 * 4,
            },
            None,
            None,
        )
        .unwrap()
    }

    fn reg_shader(reg: &mut ResourceRegistry, id: u64) -> NmResourceToken {
        let vis = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        reg.register_resource(
            NmResourceDescriptor {
                token: NmResourceToken {
                    id,
                    generation: 1,
                    kind: ResourceKind::ShaderBinary as u16,
                    flags: 0,
                },
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + id * 0x10_0000,
                    address_space_generation: 1,
                    size_bytes: 4096,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: vis,
                layout: ImageLayout::Linear as u16,
                pixel_format: 0,
                width: 4096,
                height: 1,
                stride_bytes: 4096,
            },
            None,
            None,
        )
        .unwrap()
    }

    fn decode_batch(bytes: &[u8]) -> (&[NmCommandRecord], &[NmRelocEntry]) {
        let hdr = unsafe { &*(bytes.as_ptr().cast::<NmCommandBatchHeader>()) };
        let cmds = unsafe {
            core::slice::from_raw_parts(
                bytes
                    .as_ptr()
                    .add(hdr.commands_offset as usize)
                    .cast::<NmCommandRecord>(),
                hdr.command_count as usize,
            )
        };
        let relocs = unsafe {
            core::slice::from_raw_parts(
                bytes
                    .as_ptr()
                    .add(hdr.relocs_offset as usize)
                    .cast::<NmRelocEntry>(),
                hdr.reloc_count as usize,
            )
        };
        (cmds, relocs)
    }

    #[test]
    fn oq_zero_overhead_when_visibility_buffer_absent() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let rt = reg_rt(&mut reg, 1);
        let color = [RenderPassAttachment {
            texture: rt,
            resolve_texture: None,
            load_action: LoadAction::Load,
            store_action: StoreAction::Store,
            clear_value: [0; 4],
        }];
        let mut plan = CommandPlan::new(
            10,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );
        for _ in 0..2 {
            plan.begin_render_pass_from_parts_with_visibility(
                &color,
                None,
                256,
                256,
                1,
                RenderMode::Gmem,
                0,
                0,
                false,
                0,
                None,
            )
            .unwrap();
            plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
                .unwrap();
            plan.end_render_pass().unwrap();
        }
        assert!(plan.pass_visibility.is_empty());
        assert!(plan.oq_scratch().is_none());
        let mut cache = CacheOwnershipTracker::default();
        let frozen = plan.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        assert_eq!(frozen.telemetry.gmem_fused_pass_count, 1);
        assert_eq!(frozen.leases.len(), 1);
        let (cmds, _) = decode_batch(&frozen.batch_bytes);
        let begins: Vec<_> = cmds
            .iter()
            .filter(|c| c.opcode == CommandOpcode::BeginPass as u16)
            .collect();
        assert_eq!(begins.len(), 1);
        assert_eq!(begins[0].inline_args[2..5], [0, 0, 0]);
        assert!(
            cmds.iter()
                .all(|c| c.opcode != CommandOpcode::SetVisibilityResult as u16)
        );
    }

    #[test]
    fn oq_reset_vs_accumulate_hazards_relocs_and_gmem_fusion_skip() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let rt = reg_rt(&mut reg, 1);
        let vis_buf = reg_buf(&mut reg, 2, 64);
        let cs = reg_shader(&mut reg, 3);
        let out_buf = reg_buf(&mut reg, 4, 64);
        let vis_va = reg.get_live(vis_buf).unwrap().descriptor.gpu_addr.va;

        let color = [RenderPassAttachment {
            texture: rt,
            resolve_texture: None,
            load_action: LoadAction::Load,
            store_action: StoreAction::Store,
            clear_value: [0; 4],
        }];
        let mut plan = CommandPlan::new(
            11,
            BackendKind::XnuAdreno,
            0,
            batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
        );

        // Pass 1: OQ Reset -> Boolean at offset 8 -> Disabled -> Compute read -> Pass 2: OQ Accumulate.
        plan.begin_render_pass_from_parts_with_visibility(
            &color,
            None,
            256,
            256,
            1,
            RenderMode::Gmem,
            0,
            0,
            false,
            0,
            Some((vis_buf, VisibilityResultType::Reset)),
        )
        .unwrap();
        plan.set_visibility_result(VisibilityResultMode::Boolean, 8)
            .unwrap();
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .unwrap();
        plan.set_visibility_result(VisibilityResultMode::Disabled, 0)
            .unwrap();
        plan.end_render_pass().unwrap();

        plan.bind_compute_pipeline(cs, 0, 0, 4, 0, 0);
        plan.dispatch_compute_slice(
            [1, 1, 1],
            [1, 1, 1],
            None,
            &[(vis_buf, ACCESS_READ), (out_buf, ACCESS_WRITE)],
            &[],
        );

        plan.begin_render_pass_from_parts_with_visibility(
            &color,
            None,
            256,
            256,
            1,
            RenderMode::Gmem,
            0,
            0,
            false,
            0,
            Some((vis_buf, VisibilityResultType::Accumulate)),
        )
        .unwrap();
        plan.set_visibility_result(VisibilityResultMode::Counting, 16)
            .unwrap();
        plan.draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .unwrap();
        plan.end_render_pass().unwrap();

        let mut cache = CacheOwnershipTracker::default();
        let frozen = plan.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let (cmds, relocs) = decode_batch(&frozen.batch_bytes);

        let begin_indices: Vec<usize> = cmds
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.opcode == CommandOpcode::BeginPass as u16).then_some(i))
            .collect();
        assert_eq!(begin_indices.len(), 2);

        let b0 = &cmds[begin_indices[0]];
        assert_eq!(b0.inline_args[2] & begin_pass_flags::VISIBILITY_ACCUMULATE, 0);
        assert_eq!(b0.inline_args[3], vis_va);
        assert_eq!(b0.inline_args[4], 64);

        let b1 = &cmds[begin_indices[1]];
        assert_ne!(b1.inline_args[2] & begin_pass_flags::VISIBILITY_ACCUMULATE, 0);
        assert_eq!(b1.inline_args[3], vis_va);
        assert_eq!(b1.inline_args[4], 64);

        // Reloc access_flags on BeginPass: Reset = ACCESS_WRITE only; Accumulate = ACCESS_READ | ACCESS_WRITE.
        let vis_relocs: Vec<_> = relocs
            .iter()
            .filter(|r| {
                r.expected_va == vis_va
                    && (r.command_index == begin_indices[0] as u32
                        || r.command_index == begin_indices[1] as u32)
            })
            .collect();
        assert_eq!(vis_relocs.len(), 2);
        assert_eq!(vis_relocs[0].command_index, begin_indices[0] as u32);
        assert_eq!(vis_relocs[0].access_flags, ACCESS_WRITE);
        assert_eq!(vis_relocs[1].command_index, begin_indices[1] as u32);
        assert_eq!(vis_relocs[1].access_flags, ACCESS_READ | ACCESS_WRITE);

        // Verify SetVisibilityResult inline_args.
        let vis_cmds: Vec<_> = cmds
            .iter()
            .filter(|c| c.opcode == CommandOpcode::SetVisibilityResult as u16)
            .collect();
        assert_eq!(vis_cmds.len(), 3);
        assert_eq!(vis_cmds[0].inline_args[..2], [VisibilityResultMode::Boolean as u64, 8]);
        assert_eq!(vis_cmds[1].inline_args[..2], [VisibilityResultMode::Disabled as u64, 0]);
        assert_eq!(vis_cmds[2].inline_args[..2], [VisibilityResultMode::Counting as u64, 16]);

        // Compute read after Reset must emit COLOR_OUTPUT -> COMPUTE barrier with FLUSH + INVALIDATE.
        let cs_idx = cmds
            .iter()
            .position(|c| c.opcode == CommandOpcode::DispatchCompute as u16)
            .unwrap();
        let cs_bar = cmds[begin_indices[0]..cs_idx]
            .iter()
            .find(|c| c.opcode == CommandOpcode::Barrier as u16)
            .expect("expected COLOR_OUTPUT -> COMPUTE barrier before compute read of vis_buf");
        assert_ne!(cs_bar.inline_args[0] as u32 & stage_mask::COLOR_OUTPUT, 0);
        assert_ne!(cs_bar.inline_args[1] as u32 & stage_mask::COMPUTE, 0);
        assert_ne!(cs_bar.flags & command_flags::REQUIRES_CACHE_FLUSH, 0);
        assert_ne!(cs_bar.flags & command_flags::REQUIRES_CACHE_INVALIDATE, 0);

        // Adjacent OQ passes (non-OQ + OQ, and OQ + OQ) must NEVER fuse!
        for pair in [
            (None, Some((vis_buf, VisibilityResultType::Reset))),
            (
                Some((vis_buf, VisibilityResultType::Reset)),
                Some((vis_buf, VisibilityResultType::Accumulate)),
            ),
        ] {
            let mut fplan = CommandPlan::new(
                12,
                BackendKind::XnuAdreno,
                0,
                batch_flags::RELEASE_NO_SAMPLING | batch_flags::ALLOW_GMEM_BINNING,
            );
            for vis_opt in [pair.0, pair.1] {
                fplan
                    .begin_render_pass_from_parts_with_visibility(
                        &color,
                        None,
                        256,
                        256,
                        1,
                        RenderMode::Gmem,
                        0,
                        0,
                        false,
                        0,
                        vis_opt,
                    )
                    .unwrap();
                fplan
                    .draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
                    .unwrap();
                fplan.end_render_pass().unwrap();
            }
            let mut fcache = CacheOwnershipTracker::default();
            let ffrozen = fplan.freeze_to_batch_inprocess(&reg, &mut fcache, 1).unwrap();
            assert_eq!(ffrozen.telemetry.gmem_fused_pass_count, 0);
        }
    }

    #[test]
    fn oq_validation_bounds_and_aliases_pass_attachment() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let rt = reg_rt(&mut reg, 1);
        let vis_buf = reg_buf(&mut reg, 2, 32);
        let color = [RenderPassAttachment {
            texture: rt,
            resolve_texture: None,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_value: [0; 4],
        }];

        // Misaligned offset rejected at record time.
        let mut bad_align = CommandPlan::new(20, BackendKind::XnuAdreno, 0, 0);
        bad_align
            .begin_render_pass_from_parts_with_visibility(
                &color,
                None,
                256,
                256,
                1,
                RenderMode::Sysmem,
                0,
                0,
                false,
                0,
                Some((vis_buf, VisibilityResultType::Reset)),
            )
            .unwrap();
        assert!(bad_align
            .set_visibility_result(VisibilityResultMode::Boolean, 4)
            .is_err());

        // Out-of-bounds offset + 8 > 32 rejected at prepare time.
        let mut bad_oob = CommandPlan::new(21, BackendKind::XnuAdreno, 0, 0);
        bad_oob
            .begin_render_pass_from_parts_with_visibility(
                &color,
                None,
                256,
                256,
                1,
                RenderMode::Sysmem,
                0,
                0,
                false,
                0,
                Some((vis_buf, VisibilityResultType::Reset)),
            )
            .unwrap();
        bad_oob
            .set_visibility_result(VisibilityResultMode::Counting, 32)
            .unwrap();
        bad_oob.end_render_pass().unwrap();
        let mut cache = CacheOwnershipTracker::default();
        assert!(bad_oob.freeze_to_batch_inprocess(&reg, &mut cache, 1).is_err());

        // In-pass reference (e.g. UBO/bindless) aliasing vis_buf must NOT hoist away
        // BeginPass's BLIT -> COLOR_OUTPUT pre-pass barrier.
        let mut alias_plan = CommandPlan::new(22, BackendKind::XnuAdreno, 0, 0);
        alias_plan.blit_fill_buffer(vis_buf, 0, 32, 0);
        alias_plan
            .begin_render_pass_from_parts_with_visibility(
                &color,
                None,
                256,
                256,
                1,
                RenderMode::Sysmem,
                0,
                0,
                false,
                0,
                Some((vis_buf, VisibilityResultType::Accumulate)),
            )
            .unwrap();
        alias_plan.set_shader_ubo(0, 0, vis_buf, 0, 32).unwrap();
        alias_plan
            .set_visibility_result(VisibilityResultMode::Boolean, 0)
            .unwrap();
        alias_plan
            .draw_primitives(PrimitiveType::TriangleList, 0, 3, 1, 0)
            .unwrap();
        alias_plan.end_render_pass().unwrap();
        let frozen = alias_plan
            .freeze_to_batch_inprocess(&reg, &mut cache, 1)
            .unwrap();
        let (cmds, _) = decode_batch(&frozen.batch_bytes);
        let b_idx = cmds
            .iter()
            .position(|c| c.opcode == CommandOpcode::BeginPass as u16)
            .unwrap();
        let has_pre_bar = cmds[..b_idx].iter().any(|c| {
            c.opcode == CommandOpcode::Barrier as u16
                && (c.inline_args[0] as u32 & stage_mask::BLIT) != 0
                && (c.inline_args[1] as u32 & stage_mask::COLOR_OUTPUT) != 0
                && (c.flags & command_flags::REQUIRES_CACHE_INVALIDATE) != 0
        });
        assert!(
            has_pre_bar,
            "BLIT -> COLOR_OUTPUT barrier with invalidate must fire for Accumulate"
        );
    }

    #[test]
    fn compute_bindless_writes_follow_descriptor_lifetime() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let pool = reg_buf(&mut reg, 10, 4096);
        let args = reg_buf(&mut reg, 11, 4096);
        let tex = reg_rt(&mut reg, 12);
        let dispatch = |p: &mut CommandPlan| p.dispatch_compute([1; 3], [1; 3], None, vec![], vec![]);
        let bind = |p: &mut CommandPlan, slot| {
            p.set_compute_bindless_at(slot, pool, 64, 64, vec![(tex, ACCESS_WRITE)]).unwrap();
        };
        for flags in [0, batch_flags::SKIP_RELOC_TABLES] {
            let new_plan = || CommandPlan::new(1, BackendKind::XnuAdreno, 0, flags);
            let mut p = new_plan();
            bind(&mut p, 0);
            p.set_compute_bindless(2, pool).unwrap();
            p.set_compute_bindless(3, pool).unwrap();
            dispatch(&mut p);
            p.dispatch_compute_indirect(args, 0, [1; 3], 0xfc, None, vec![], vec![]).unwrap();
            dispatch(&mut p);

            // Replacing one table preserves other slots. Empty and buffer-only tables clear it.
            bind(&mut p, 7);
            p.set_compute_bindless(0, pool).unwrap();
            dispatch(&mut p);
            p.set_compute_bindless_with_refs(7, pool, vec![(args, ACCESS_WRITE)]).unwrap();
            dispatch(&mut p);
            bind(&mut p, 0);
            p.set_compute_bindless(0, pool).unwrap();
            dispatch(&mut p);
            bind(&mut p, 0);
            p.dispatch_compute([1; 3], [1; 3], Some(pool), vec![], vec![]);
            dispatch(&mut p);

            bind(&mut p, 0);
            p.set_compute_concurrent(false);
            dispatch(&mut p);
            p.set_compute_concurrent(true);
            bind(&mut p, 0);
            dispatch(&mut p);
            p.set_compute_concurrent(false);
            dispatch(&mut p);
            bind(&mut p, 0);
            p.begin_render_pass(false).unwrap();
            p.end_render_pass().unwrap();
            dispatch(&mut p);
            bind(&mut p, 0);
            let mut next = new_plan();
            dispatch(&mut next);
            p.append_from(&mut next).unwrap();

            let prepared = p.prepare_inprocess(&reg, &mut CacheOwnershipTracker::default(), 1).unwrap();
            let image = command_flags::CS_WRITES_IMAGE;
            let writes: Vec<_> = prepared.commands().iter()
                .filter(|c| c.opcode == CommandOpcode::DispatchCompute as u16 ||
                            c.opcode == CommandOpcode::DispatchComputeIndirect as u16)
                .map(|c| c.flags & (image | command_flags::CS_WRITES_UBWC))
                .collect();
            assert_eq!(writes, [image, image, image, image, 0, 0, 0, 0, 0, image, 0, 0, 0]);
        }
    }

    #[test]
    fn compute_image_writes_survive_relocation_elision() {
        for flags in [0, batch_flags::SKIP_RELOC_TABLES] {
            let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
            let buf = reg_buf(&mut reg, 10, 4096);
            let ind = reg_buf(&mut reg, 11, 4096);
            let tex = reg_rt(&mut reg, 12);
            let mut plan = CommandPlan::new(77, BackendKind::XnuAdreno, 0, flags);
            plan.dispatch_compute([1; 3], [1; 3], None,
                                  vec![(buf, ACCESS_WRITE), (tex, ACCESS_READ)], vec![]);
            plan.dispatch_compute([1; 3], [1; 3], None, vec![(tex, ACCESS_WRITE)], vec![]);
            plan.dispatch_compute_indirect(ind, 0, [1; 3], 0, None,
                                           vec![(tex, ACCESS_WRITE)], vec![]).unwrap();
            plan.use_resource(tex, ACCESS_WRITE | USE_RESOURCE_STAGE_COMPUTE);
            plan.dispatch_compute([1; 3], [1; 3], None, vec![], vec![]);
            let mut cache = CacheOwnershipTracker::default();
            let frozen = plan.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
            let (cmds, _) = decode_batch(&frozen.batch_bytes);
            let image = command_flags::CS_WRITES_IMAGE;
            let writes: Vec<_> = cmds.iter()
                .filter(|c| c.opcode == CommandOpcode::DispatchCompute as u16 ||
                            c.opcode == CommandOpcode::DispatchComputeIndirect as u16)
                .map(|c| c.flags & (image | command_flags::CS_WRITES_UBWC))
                .collect();
            assert_eq!(writes, [0, image, image, image]);
        }
    }

    #[test]
    fn cd88bs_use_resource_sp_stages_cs_tex_barrier_and_indirect_clean_only() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let buf = reg_buf(&mut reg, 10, 4096);
        let ind = reg_buf(&mut reg, 11, 4096);
        let cs_pso = reg_buf(&mut reg, 12, 4096);

        let mut plan = CommandPlan::new(77, BackendKind::XnuAdreno, 0, 0);
        // 1. Write buf via UseResource, then read buf via UseResource -> SP stages (NOT ALL_COMMANDS).
        plan.use_resource(buf, ACCESS_READ | ACCESS_WRITE);
        plan.use_resource(buf, ACCESS_READ);
        // 2. Explicit compute texture-scope memory barrier -> [COMPUTE, COMPUTE, 1|2|128].
        plan.explicit_barrier_scoped_ex(true, true, false, false, true);
        // 3. Write ind via UseResource, then DispatchComputeIndirect -> TOP_OF_PIPE + bit 6 (64u).
        plan.use_resource(ind, ACCESS_WRITE);
        plan.bind_compute_pipeline(cs_pso, 0, 8, 8, 1, 1);
        plan.dispatch_compute_indirect(ind, 0, [8, 8, 1], 0, None, Vec::new(), Vec::new())
            .unwrap();

        let mut cache = CacheOwnershipTracker::default();
        let frozen = plan.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let (cmds, _) = decode_batch(&frozen.batch_bytes);

        let sp_stages = stage_mask::COMPUTE | stage_mask::VERTEX | stage_mask::FRAGMENT;
        let has_use_sp_bar = cmds.iter().any(|c| {
            c.opcode == CommandOpcode::Barrier as u16
                && c.inline_args[0] as u32 == sp_stages
                && c.inline_args[1] as u32 == sp_stages
                && c.inline_args[2] == 4
        });
        assert!(has_use_sp_bar, "UseResource RAW must use SP stages without ALL_COMMANDS");

        let has_cs_tex_mb = cmds.iter().any(|c| {
            c.opcode == CommandOpcode::Barrier as u16
                && c.inline_args[0] as u32 == stage_mask::COMPUTE
                && c.inline_args[1] as u32 == stage_mask::COMPUTE
                && c.inline_args[2] == (1 | 2 | 128)
        });
        assert!(has_cs_tex_mb, "cs_tex_scope ExplicitBarrier must emit [COMPUTE, COMPUTE, 1|2|128]");

        let has_ind_clean = cmds.iter().any(|c| {
            c.opcode == CommandOpcode::Barrier as u16
                && c.inline_args[1] as u32 == stage_mask::TOP_OF_PIPE
                && (c.inline_args[2] & 64) != 0
        });
        assert!(has_ind_clean, "DispatchComputeIndirect must tag TOP_OF_PIPE + INDIRECT_READ (64u)");

        // 4. Verify merge_barrier_res_hints preserves bit 7 (128u) and clears bit 6 (64u) on non-indirect merge.
        assert_eq!(merge_barrier_res_hints(4 | 64, 4), 4);
        assert_eq!(merge_barrier_res_hints(4, 4 | 64), 4);
        assert_eq!(merge_barrier_res_hints(4 | 64, 4 | 64), 4 | 64);
        assert_eq!(merge_barrier_res_hints(1 | 2 | 128, 4), 1 | 2 | 128);
        assert_eq!(merge_barrier_res_hints(1 | 32, 1 | 2 | 128), 1 | 2 | 128);
    }

    #[test]
    fn cd88bu_empty_plan_scoped_fence_and_render_barrier() {
        let reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut empty = CommandPlan::new(88, BackendKind::XnuAdreno, 0, 0);
        assert!(empty.is_empty());

        empty.fence_sync_scoped(true, stage_mask::COMPUTE, stage_mask::COMPUTE, 1 | 2 | 128);
        assert!(!empty.is_empty());
        empty.fence_sync_scoped(false, stage_mask::COMPUTE, stage_mask::COMPUTE, 1 | 2 | 128);
        empty.explicit_barrier_stages(true, true, stage_mask::VERTEX, stage_mask::FRAGMENT, 4);

        let mut cache = CacheOwnershipTracker::default();
        let frozen = empty.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let (cmds, _) = decode_batch(&frozen.batch_bytes);

        let packed_cs = u64::from(stage_mask::COMPUTE) | (u64::from(stage_mask::COMPUTE) << 32);
        assert!(cmds.iter().any(|c| {
            c.opcode == CommandOpcode::SignalFence as u16
                && c.inline_args[0] == 0
                && c.inline_args[1] == packed_cs
                && c.inline_args[2] == (1 | 2 | 128)
        }));
        assert!(cmds.iter().any(|c| {
            c.opcode == CommandOpcode::WaitFence as u16
                && c.inline_args[0] == 0
                && c.inline_args[1] == packed_cs
                && c.inline_args[2] == (1 | 2 | 128)
        }));
        assert!(cmds.iter().any(|c| {
            c.opcode == CommandOpcode::Barrier as u16
                && c.inline_args[0] as u32 == stage_mask::VERTEX
                && c.inline_args[1] as u32 == stage_mask::FRAGMENT
                && c.inline_args[2] == 4
        }));
    }

    #[test]
    fn v417_lazy_gpu_ubwc_flag_init_for_aliased_heap_textures() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let u128 = crate::layout::compute_ubwc4_layout(
            128,
            128,
            PixelFormat::Bgra8Unorm as u16,
            1,
            1,
            1,
        )
        .unwrap();
        let u_odd = crate::layout::compute_ubwc4_layout(
            130,
            103,
            PixelFormat::Bgra8Unorm as u16,
            1,
            1,
            1,
        )
        .unwrap();
        let heap_tok = NmResourceToken {
            id: 500,
            generation: 1,
            kind: ResourceKind::Heap as u16,
            flags: 0,
        };
        let mut vis = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis.capability_flags |=
            visibility_flags::UBWC_APPROVED_BY_BACKEND | visibility_flags::GMEM_APPROVED_BY_BACKEND;
        let heap_desc = NmResourceDescriptor {
            token: heap_tok,
            gpu_addr: NmGpuAddress {
                va: ADRENO740_VA_START + 0x200_0000,
                address_space_generation: 1,
                size_bytes: 1024 * 1024,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: vis,
            pixel_format: 0,
            layout: ImageLayout::Linear as u16,
            width: 0,
            height: 0,
            stride_bytes: 0,
        };
        reg.register_resource(heap_desc, None, None).unwrap();

        let mk_sub = |reg: &mut ResourceRegistry, id: u64, w: u32, h: u32, u: crate::layout::Ubwc4Layout| {
            let tok = NmResourceToken {
                id,
                generation: 1,
                kind: ResourceKind::Texture2D as u16,
                flags: 0,
            };
            reg.create_heap_subresource(
                heap_tok,
                tok,
                0,
                u.total_bo_bytes,
                4096,
                ImageLayout::Ubwc4,
                PixelFormat::Bgra8Unorm as u16,
                w,
                h,
                u.pixel_pitch,
            )
            .unwrap();
            tok
        };

        // Case 1: Partial-rect render pass (96x103 inside 128x128) on uninitialized aliased UBWC_4
        // must emit BOTH BlitFillBuffer(0xFFFFFFFF) AND BlitClearTexture(0) before BeginPass.
        let t_partial = mk_sub(&mut reg, 501, 128, 128, u128);
        let mut p1 = CommandPlan::new(
            901,
            BackendKind::XnuAdreno,
            0,
            batch_flags::ALLOW_UBWC | batch_flags::ALLOW_GMEM_BINNING,
        );
        let rp1 = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: t_partial,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
                resolve_texture: None,
            }],
            depth_stencil_attachment: None,
            render_width: 96,
            render_height: 103,
            sample_count: 1,
            render_mode: RenderMode::Sysmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        p1.begin_render_pass_with_desc(rp1, true).unwrap();
        p1.end_render_pass().unwrap();
        let mut cache = CacheOwnershipTracker::default();
        let f1 = p1.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let (cmds1, _) = decode_batch(&f1.batch_bytes);
        let fill_pos = cmds1.iter().position(|c| {
            c.opcode == CommandOpcode::BlitFillBuffer as u16
                && c.inline_args[1] == u128.flag_total_bytes
                && c.inline_args[2] == u64::from(crate::layout::ADRENO740_UBWC_UNCOMPRESSED_U32)
        });
        let clr_pos = cmds1
            .iter()
            .position(|c| c.opcode == CommandOpcode::BlitClearTexture as u16);
        let rp_pos = cmds1
            .iter()
            .position(|c| c.opcode == CommandOpcode::BeginPass as u16);
        assert!(fill_pos.is_some() && clr_pos.is_some() && rp_pos.is_some());
        assert!(fill_pos.unwrap() < clr_pos.unwrap() && clr_pos.unwrap() < rp_pos.unwrap());
        assert_eq!(f1.ubwc_flags_initialized, vec![t_partial.id]);
        reg.clear_needs_ubwc_flag_init(t_partial.id);

        // Case 2: Full-surface block-aligned Clear (128x128) takes the 0-extra-command fast path.
        let t_full = mk_sub(&mut reg, 502, 128, 128, u128);
        let mut p2 = CommandPlan::new(
            902,
            BackendKind::XnuAdreno,
            0,
            batch_flags::ALLOW_UBWC | batch_flags::ALLOW_GMEM_BINNING,
        );
        let rp2 = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: t_full,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
                resolve_texture: None,
            }],
            depth_stencil_attachment: None,
            render_width: 128,
            render_height: 128,
            sample_count: 1,
            render_mode: RenderMode::Sysmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        p2.begin_render_pass_with_desc(rp2, true).unwrap();
        p2.end_render_pass().unwrap();
        let f2 = p2.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let (cmds2, _) = decode_batch(&f2.batch_bytes);
        assert!(!cmds2.iter().any(|c| {
            c.opcode == CommandOpcode::BlitFillBuffer as u16
                || c.opcode == CommandOpcode::BlitClearTexture as u16
        }));
        assert_eq!(f2.ubwc_flags_initialized, vec![t_full.id]);
        reg.clear_needs_ubwc_flag_init(t_full.id);

        // Case 3: Odd-sized (130x103, non-16x4-aligned) full-surface Clear emits BlitFillBuffer(0xFF)
        // for edge UBWC blocks without redundant BlitClearTexture.
        let t_odd = mk_sub(&mut reg, 503, 130, 103, u_odd);
        let mut p3 = CommandPlan::new(
            903,
            BackendKind::XnuAdreno,
            0,
            batch_flags::ALLOW_UBWC | batch_flags::ALLOW_GMEM_BINNING,
        );
        let rp3 = RenderPassDescriptor {
            color_attachments: vec![RenderPassAttachment {
                texture: t_odd,
                load_action: LoadAction::Clear,
                store_action: StoreAction::Store,
                clear_value: [0; 4],
                resolve_texture: None,
            }],
            depth_stencil_attachment: None,
            render_width: 130,
            render_height: 103,
            sample_count: 1,
            render_mode: RenderMode::Sysmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        };
        p3.begin_render_pass_with_desc(rp3, true).unwrap();
        p3.end_render_pass().unwrap();
        let f3 = p3.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let (cmds3, _) = decode_batch(&f3.batch_bytes);
        assert!(cmds3.iter().any(|c| {
            c.opcode == CommandOpcode::BlitFillBuffer as u16
                && c.inline_args[1] == u_odd.flag_total_bytes
                && c.inline_args[2] == u64::from(crate::layout::ADRENO740_UBWC_UNCOMPRESSED_U32)
        }));
        assert!(!cmds3
            .iter()
            .any(|c| c.opcode == CommandOpcode::BlitClearTexture as u16));
        assert_eq!(f3.ubwc_flags_initialized, vec![t_odd.id]);
    }
}
