// SPDX-License-Identifier: BSD-2-Clause-Patent
use core::mem::{align_of, offset_of, size_of};

use crate::crc32_update;
use crate::fence::NmFenceDependency;
use crate::resource::{BackendKind, NmResourceDescriptor};

pub const NM_COMMAND_BATCH_MAGIC: u32 = 0x4E4D_4342; // "NMCB"
pub const NM_COMMAND_BATCH_ABI_MAJOR: u16 = 1;
pub const NM_COMMAND_BATCH_ABI_MINOR: u16 = 2;
pub const NM_COMMAND_BATCH_MAX_BYTES: u32 = 256 * 1024 * 1024;
pub const NM_COMMAND_BATCH_MAX_COMMANDS: u32 = 1_048_576;
pub const NM_COMMAND_BATCH_MAX_RESOURCES: u32 = 65_536;
pub const NM_COMMAND_BATCH_MAX_RELOCS: u32 = 1_048_576;
pub const NM_COMMAND_BATCH_MAX_FENCES: u32 = 4_096;
pub const NM_MAX_IB_SEGMENTS_PER_SUBMIT: u32 = 128;

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandOpcode {
    Nop = 0,
    BeginPass = 1,
    EndPass = 2,
    BindComputePipeline = 10,
    DispatchCompute = 11,
    DispatchComputeIndirect = 12,
    SetComputeBindless = 13,
    BlitFillBuffer = 20,
    BlitCopyBuffer = 21,
    BlitCopyBufferToTexture = 22,
    BlitCopyTextureToBuffer = 23,
    BlitCopyTexture = 24,
    BlitClearTexture = 25,
    BlitGenerateMipmaps = 26,
    Barrier = 30,
    WriteTimestamp = 31,
    WaitFence = 32,
    SignalFence = 33,
    DrawPrimitives = 40,
    DrawIndexedPrimitives = 41,
    BindRenderPipeline = 42,
    SetViewportScissor = 43,
    SetVertexBuffers = 44,
    SetDepthStencilState = 45,
    SetBlendColor = 46,
    SetGraphicsConstants = 47,
    SetGraphicsBindless = 48,
    SetShaderUbo = 49,
    PresentScanout = 50,
    SetFsPrefetch = 51,
    DrawPrimitivesIndirect = 52,
    DrawIndexedPrimitivesIndirect = 53,
    SetDepthBias = 54,
    SetVisibilityResult = 55,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisibilityResultMode {
    Disabled = 0,
    Boolean = 1,
    Counting = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisibilityResultType {
    Reset = 0,
    Accumulate = 1,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoadAction {
    DontCare = 0,
    Load = 1,
    Clear = 2,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StoreAction {
    DontCare = 0,
    Store = 1,
    MultisampleResolve = 2,
    StoreAndMultisampleResolve = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderMode {
    Sysmem = 0,
    Gmem = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimitiveType {
    PointList = 0,
    LineList = 1,
    LineStrip = 2,
    TriangleList = 3,
    TriangleStrip = 4,
    LineLoop = 5,
    TriangleFan = 6,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CullMode {
    None = 0,
    Front = 1,
    Back = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareFunc {
    Never = 0,
    Less = 1,
    Equal = 2,
    LessEqual = 3,
    Greater = 4,
    NotEqual = 5,
    GreaterEqual = 6,
    Always = 7,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexType {
    UInt16 = 0,
    UInt32 = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    None = 0,
    Float = 1,
    Float2 = 2,
    Float3 = 3,
    Float4 = 4,
    UChar4Norm = 5,
    Half2 = 6,
    Half4 = 7,
    UInt = 8,
    UInt4 = 9,
    UChar = 10,
    UCharNorm = 11,
    UChar2 = 12,
    UChar2Norm = 13,
    UChar3 = 14,
    UChar3Norm = 15,
    UChar4 = 16,
    Char = 17,
    CharNorm = 18,
    Char2 = 19,
    Char2Norm = 20,
    Char3 = 21,
    Char3Norm = 22,
    Char4 = 23,
    Char4Norm = 24,
    UShort = 25,
    UShortNorm = 26,
    UShort2 = 27,
    UShort2Norm = 28,
    UShort3 = 29,
    UShort3Norm = 30,
    UShort4 = 31,
    UShort4Norm = 32,
    Short = 33,
    ShortNorm = 34,
    Short2 = 35,
    Short2Norm = 36,
    Short3 = 37,
    Short3Norm = 38,
    Short4 = 39,
    Short4Norm = 40,
    Half = 41,
    Half3 = 42,
    Int = 43,
    Int2 = 44,
    Int3 = 45,
    Int4 = 46,
    UInt2 = 47,
    UInt3 = 48,
    UChar4NormBgra = 49,
    UInt1010102Norm = 50,
    Int1010102Norm = 51,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero = 0,
    One = 1,
    SrcColor = 2,
    OneMinusSrcColor = 3,
    SrcAlpha = 4,
    OneMinusSrcAlpha = 5,
    DstColor = 6,
    OneMinusDstColor = 7,
    DstAlpha = 8,
    OneMinusDstAlpha = 9,
    SrcAlphaSaturated = 10,
    BlendColor = 11,
    OneMinusBlendColor = 12,
    BlendAlpha = 13,
    OneMinusBlendAlpha = 14,
    Src1Color = 15,
    OneMinusSrc1Color = 16,
    Src1Alpha = 17,
    OneMinusSrc1Alpha = 18,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendOp {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
}

pub mod command_flags {
    pub const IN_UNSPLITTABLE_PASS: u16 = 1 << 0;
    pub const SAFE_SPLIT_POINT: u16 = 1 << 1;
    pub const REQUIRES_CACHE_FLUSH: u16 = 1 << 2;
    pub const REQUIRES_CACHE_INVALIDATE: u16 = 1 << 3;
    pub const HAS_UAV_WRITE: u16 = 1 << 4;
    pub const CS_WRITES_UBWC: u16 = 1 << 5;
    pub const CS_WRITES_IMAGE: u16 = 1 << 6;
    pub const BLIT_ROTATE_SHIFT: u16 = 8;
    pub const BLIT_ROTATE_MASK: u16 = 3 << 8;
}

pub mod batch_flags {
    pub const RELEASE_NO_SAMPLING: u32 = 1 << 0;
    pub const DIAG_TRACE_ENABLED: u32 = 1 << 1;
    pub const ALLOW_GMEM_BINNING: u32 = 1 << 2;
    pub const ALLOW_UBWC: u32 = 1 << 3;
    pub const SKIP_RELOC_TABLES: u32 = 1 << 4;
    pub const HAS_LARGE_PASS: u32 = 1 << 5;
}

/// Bit definitions for `NmRenderPassAttachmentDesc::flags` (combined `Depth32FloatStencil8` stencil actions
/// and Phase 3 Layer 5 trailing MSAA resolve target descriptor).
pub mod attachment_flags {
    pub const STENCIL_LOAD_SHIFT: u32 = 0;
    pub const STENCIL_LOAD_MASK: u32 = 0x3;
    pub const STENCIL_STORE_SHIFT: u32 = 2;
    pub const STENCIL_STORE_MASK: u32 = 0x3;
    pub const HAS_STENCIL_ACTIONS: u32 = 1 << 4;
    pub const HAS_RESOLVE_TARGET: u32 = 1 << 5;
    pub const HAS_SEPARATE_STENCIL: u32 = 1 << 6;
    pub const HAS_UBWC_SLICE: u32 = 1 << 7;
    pub const HAS_EXPLICIT_UBWC: u32 = 1 << 8;
    pub const EXPLICIT_UBWC_PITCH_SHIFT: u32 = 9;
    pub const EXPLICIT_UBWC_PITCH_MASK: u32 = 0x7F;
    pub const EXPLICIT_UBWC_LAYSZ_SHIFT: u32 = 16;
    pub const EXPLICIT_UBWC_LAYSZ_MASK: u32 = 0xFFFF;
}

/// High bits of `NmRenderPassBeginPayload::stencil_clear_value` (bits 0..7 = 8-bit clear value)
/// explicitly flagging trailing depth/stencil MSAA resolve targets after `resolve_colors` + `sep_stencil`.
pub mod rp_stencil_flags {
    pub const STENCIL_CLEAR_VALUE_MASK: u32 = 0xFF;
    pub const HAS_DEPTH_RESOLVE: u32 = 1 << 8;
    pub const HAS_STENCIL_RESOLVE: u32 = 1 << 9;
}

/// Inline flag bits for `CommandOpcode::SetDepthBias` (`inline_args[2]`).
pub mod depth_bias_flags {
    pub const POLY_OFFSET_EN: u32 = 1 << 0;
    pub const APPLY_CLIP_MODE: u32 = 1 << 1;
    pub const HAS_CULL_STATE: u32 = 1 << 2;
    pub const CULL_SHIFT: u32 = 3;
    pub const CULL_MASK: u32 = 0x3;
    pub const FRONT_CW: u32 = 1 << 5;
    pub const DEPTH_CLIP_NEG1_TO_1: u32 = 1 << 6;
    pub const VP_XFORM_DISABLE: u32 = 1 << 7;
}

/// Flag bits for `NmViewportScissorPayload::flags`.
pub mod viewport_flags {
    pub const DEPTH_CLIP_NEG1_TO_1: u32 = 1 << 0;
}

/// Inline flag bits for `CommandOpcode::BeginPass` (`inline_args[2]`).
pub mod begin_pass_flags {
    pub const RASTER_ORDER_FEEDBACK: u64 = 1 << 0;
    pub const VISIBILITY_ACCUMULATE: u64 = 1 << 1;
    pub const HAS_UAV_WRITES: u64 = 1 << 2;
}

/// Flag bits for `NmRenderPipelineLinkageExtPayload.flags` (P0-1 full 3D linkage & FS sysvals).
pub mod linkage_flags {
    pub const HAS_VARMASK: u32 = 1 << 0;
    pub const FRAG_FACE: u32 = 1 << 1;
    pub const SAMPLE_SHADING: u32 = 1 << 2;
    pub const POST_DEPTH_COVERAGE: u32 = 1 << 3;
    pub const NEED_PIXLOD: u32 = 1 << 4;
    pub const NEED_FULL_QUAD: u32 = 1 << 5;
    pub const DUAL_SRC_BLEND: u32 = 1 << 6;
    pub const FORCE_LATE_Z: u32 = 1 << 7;
    pub const PREFETCH_END_OF_QUAD: u32 = 1 << 8;
    pub const FS_HAS_KILL: u32 = 1 << 9;
}

/// Flag bits for `NmRenderPipelineExt2Payload.ext2_flags` (PVT_MEM, clip/cull, VS driver params, MSAA alpha).
pub mod ext2_flags {
    pub const VS_PVT_PER_WAVE: u32 = 1 << 0;
    pub const FS_PVT_PER_WAVE: u32 = 1 << 1;
    pub const HAS_PSIZE: u32 = 1 << 2;
    pub const ALPHA_TO_COVERAGE: u32 = 1 << 3;
    pub const ALPHA_TO_ONE: u32 = 1 << 4;
    pub const RASTER_DISCARD: u32 = 1 << 5;
    pub const LOGIC_OP_ENABLE: u32 = 1 << 6;
    pub const DEPTH_CLIP_NEG1_TO_1: u32 = 1 << 7;
    pub const LOGIC_OP_SHIFT: u32 = 8;
    pub const LOGIC_OP_MASK: u32 = 0xFu32 << LOGIC_OP_SHIFT;
}

pub mod ib_segment_flags {
    pub const REQUIRES_STATE_RESTORE: u32 = 1 << 0;
    pub const HAS_PRE_BARRIER: u32 = 1 << 1;
    pub const HAS_POST_BARRIER: u32 = 1 << 2;
    pub const CONTAINS_COMPUTE: u32 = 1 << 3;
    pub const CONTAINS_BLIT: u32 = 1 << 4;
    pub const CONTAINS_RENDER_PASS: u32 = 1 << 5;
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmitStatus {
    Ok = 0,
    InvalidArgument = -1,
    InvalidMagic = -2,
    UnsupportedAbiVersion = -3,
    BoundsOverflow = -4,
    ChecksumMismatch = -5,
    AddressSpaceGenMismatch = -6,
    UnsplittablePass = -7,
    SegmentLimitExceeded = -8,
    InvalidCommandOpcode = -9,
    InvalidAlignment = -10,
    OutOfCapacity = -11,
    UnsupportedFeature = -12,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmCommandBatchHeader {
    pub magic: u32,
    pub abi_major: u16,
    pub abi_minor: u16,
    pub total_bytes: u32,
    pub header_bytes: u32,
    pub feature_bits: u64,
    pub backend_kind: u32,
    pub flags: u32,
    pub address_space_generation: u64,
    pub batch_id: u64,
    pub command_count: u32,
    pub resource_count: u32,
    pub reloc_count: u32,
    pub fence_count: u32,
    pub commands_offset: u32,
    pub commands_bytes: u32,
    pub resources_offset: u32,
    pub resources_bytes: u32,
    pub relocs_offset: u32,
    pub relocs_bytes: u32,
    pub fences_offset: u32,
    pub fences_bytes: u32,
    pub payload_offset: u32,
    pub payload_bytes: u32,
    pub checksum: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmCommandRecord {
    pub opcode: u16,
    pub flags: u16,
    pub pass_id: u32,
    pub resource_start: u32,
    pub resource_count: u32,
    pub payload_offset: u32,
    pub payload_bytes: u32,
    pub inline_args: [u64; 5],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRelocEntry {
    pub command_index: u32,
    pub resource_index: u32,
    pub offset_in_resource: u64,
    pub expected_va: u64,
    pub access_flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmIbSegmentDesc {
    pub ib_index: u32,
    pub word_offset: u32,
    pub word_count: u32,
    pub bo_ref_start: u32,
    pub bo_ref_count: u32,
    pub reloc_start: u32,
    pub reloc_count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPassAttachmentDesc {
    pub va: u64,
    pub size_bytes: u64,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub array_pitch_bytes: u32,
    pub pixel_format: u16,
    pub layout: u16,
    pub load_action: u16,
    pub store_action: u16,
    pub clear_value: [u32; 4],
    pub sample_count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPassBeginPayload {
    pub color_count: u32,
    pub has_depth_stencil: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub sample_count: u32,
    pub render_mode: u32,
    pub stencil_clear_value: u32,
    pub reserved: u32,
    pub colors: [NmRenderPassAttachmentDesc; 8],
    pub depth_stencil: NmRenderPassAttachmentDesc,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPipelinePayload {
    pub vs_va: u64,
    pub vs_constlen_vec4s: u32,
    pub vs_instrlen: u32,
    pub vs_full_regs: u32,
    pub vs_half_regs: u32,
    pub vs_branchstack: u32,
    pub vs_flags: u32,
    pub fs_va: u64,
    pub fs_constlen_vec4s: u32,
    pub fs_instrlen: u32,
    pub fs_full_regs: u32,
    pub fs_half_regs: u32,
    pub fs_branchstack: u32,
    pub fs_flags: u32,
    pub vpc_stride: u32,
    pub pos_loc: u32,
    pub psize_loc: u32,
    pub num_nonpos_var: u32,
    pub vs_out_count: u32,
    pub vfd_vertex_regid: u32,
    pub vfd_instance_regid: u32,
    pub ps_ij_persp_pixel_regid: u32,
    pub vs_out_reg: [u32; 4],
    pub vs_vpc_dst: [u32; 4],
    pub cull_mode: u32,
    pub front_facing_cw: u32,
    pub fill_mode: u32,
    pub sample_count: u32,
    pub color_write_mask: u32,
    pub blend_enable: u32,
    pub src_rgb_factor: u32,
    pub dst_rgb_factor: u32,
    pub rgb_blend_op: u32,
    pub src_alpha_factor: u32,
    pub dst_alpha_factor: u32,
    pub alpha_blend_op: u32,
    pub mrt0_format: u32,
    pub ps_output_regid: u32,
    pub ps_sysval_regs: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct NmViewportScissorPayload {
    pub origin_x: f32,
    pub origin_y: f32,
    pub width: f32,
    pub height: f32,
    pub znear: f32,
    pub zfar: f32,
    pub scissor_x: u32,
    pub scissor_y: u32,
    pub scissor_w: u32,
    pub scissor_h: u32,
    pub viewport_index: u32,
    pub viewport_count: u32,
    pub guardband_horz: u32,
    pub guardband_vert: u32,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmVertexBufferBinding {
    pub va: u64,
    pub size_bytes: u64,
    pub stride: u32,
    pub step_function: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmVertexAttributeDesc {
    pub buffer_index: u32,
    pub offset: u32,
    pub vertex_format: u32,
    pub dst_regid: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmVertexInputPayload {
    pub binding_count: u32,
    pub attr_count: u32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub bindings: [NmVertexBufferBinding; 16],
    pub attrs: [NmVertexAttributeDesc; 16],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmDepthStencilPayload {
    pub depth_test_enable: u32,
    pub depth_write_enable: u32,
    pub depth_compare_func: u32,
    pub stencil_enable: u32,
    pub stencil_front_word: u32,
    pub stencil_back_word: u32,
    pub stencil_read_write_mask: u32,
    pub stencil_ref: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmFsPrefetchCmd {
    pub samp_bindless_id: u16,
    pub tex_bindless_id: u16,
    pub src: u8,
    pub samp_id: u8,
    pub tex_id: u8,
    pub dst: u8,
    pub wrmask: u8,
    pub half_precision: u8,
    pub bindless: u8,
    pub cmd: u8,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmFsPrefetchPayload {
    pub count: u32,
    pub ij_write_disable: u32,
    pub end_of_quad: u32,
    pub reserved: u32,
    pub cmds: [NmFsPrefetchCmd; 4],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPipelineMrtState {
    pub pixel_format: u16,
    pub color_write_mask: u8,
    pub blend_enable: u8,
    pub src_rgb_factor: u8,
    pub dst_rgb_factor: u8,
    pub rgb_blend_op: u8,
    pub src_alpha_factor: u8,
    pub dst_alpha_factor: u8,
    pub alpha_blend_op: u8,
    pub ps_output_regid: u8,
    pub ps_output_half: u8,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPipelineMrtExtPayload {
    pub mrt_count: u32,
    pub fs_depth_regid: u32,
    pub fs_smask_regid: u32,
    pub flags: u32,
    pub mrts: [NmRenderPipelineMrtState; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPipelineLinkageExtPayload {
    pub flags: u32,
    pub sp_out_reg_count: u32,
    pub sp_vpc_dst_count: u32,
    pub layer_loc: u32,
    pub viewport_loc: u32,
    pub primid_loc: u32,
    pub viewid_loc: u32,
    pub fs_fragcoord_compmask: u32,
    pub fs_face_regid: u32,
    pub fs_sample_id_regid: u32,
    pub fs_sample_mask_in_regid: u32,
    pub fs_coord_xy_regid: u32,
    pub fs_coord_zw_regid: u32,
    pub fs_stencilref_regid: u32,
    pub fs_ij_regid: [u32; 7],
    pub reserved: u32,
    pub vs_out_reg: [u32; 16],
    pub vs_vpc_dst: [u32; 8],
    pub vpc_interp_mode: [u32; 8],
    pub vpc_ps_repl_mode: [u32; 8],
    pub varmask: [u32; 4],
}

impl Default for NmRenderPipelineLinkageExtPayload {
    fn default() -> Self {
        Self {
            flags: 0,
            sp_out_reg_count: 0,
            sp_vpc_dst_count: 0,
            layer_loc: 0xFF,
            viewport_loc: 0xFF,
            primid_loc: 0xFF,
            viewid_loc: 0xFF,
            fs_fragcoord_compmask: 0,
            fs_face_regid: 0xFC,
            fs_sample_id_regid: 0xFC,
            fs_sample_mask_in_regid: 0xFC,
            fs_coord_xy_regid: 0xFC,
            fs_coord_zw_regid: 0xFC,
            fs_stencilref_regid: 0xFC,
            fs_ij_regid: [0xFC; 7],
            reserved: 0,
            vs_out_reg: [0; 16],
            vs_vpc_dst: [0; 8],
            vpc_interp_mode: [0; 8],
            vpc_ps_repl_mode: [0; 8],
            varmask: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPipelineExt2Payload {
    pub vs_pvtmem_va: u64,
    pub fs_pvtmem_va: u64,
    pub vs_pvtmem_size_per_item: u32,
    pub vs_pvtmem_total_size: u32,
    pub fs_pvtmem_size_per_item: u32,
    pub fs_pvtmem_total_size: u32,
    pub vs_driver_param_offset_vec4: u32,
    pub vs_driver_param_dwords: u32,
    pub clip_mask: u32,
    pub clip_dist_03_loc: u32,
    pub clip_dist_47_loc: u32,
    pub ext2_flags: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmRenderPipelineBinningExtPayload {
    pub binning_sds_va: u64,
    pub binning_sds_dwords: u32,
    pub binning_vs_dp_offset: u32,
    pub binning_vs_dp_dwords: u32,
    pub binning_vfd_attr_count: u32,
    pub binning_vfd_dst_regid: [u16; 16],
}

impl Default for NmRenderPipelineBinningExtPayload {
    fn default() -> Self {
        Self {
            binning_sds_va: 0,
            binning_sds_dwords: 0,
            binning_vs_dp_offset: 0,
            binning_vs_dp_dwords: 0,
            binning_vfd_attr_count: 0,
            binning_vfd_dst_regid: [0x00FC; 16],
        }
    }
}

impl Default for NmRenderPipelineExt2Payload {
    fn default() -> Self {
        Self {
            vs_pvtmem_va: 0,
            fs_pvtmem_va: 0,
            vs_pvtmem_size_per_item: 0,
            vs_pvtmem_total_size: 0,
            fs_pvtmem_size_per_item: 0,
            fs_pvtmem_total_size: 0,
            vs_driver_param_offset_vec4: 0,
            vs_driver_param_dwords: 0,
            clip_mask: 0,
            clip_dist_03_loc: 0xFF,
            clip_dist_47_loc: 0xFF,
            ext2_flags: 0,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmMipmapGenPayload {
    pub base_va: u64,
    pub total_size_bytes: u64,
    pub width0: u32,
    pub height0: u32,
    pub pitch0: u32,
    pub layer_size_bytes: u32,
    pub pixel_format: u16,
    pub layout: u16,
    pub mip_levels: u16,
    pub array_layers: u16,
    pub pitchalign_shift: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NmBufferTextureCopyPayload {
    pub buf_va: u64,
    pub tex_va: u64,
    pub tex_size_bytes: u64,
    pub buf_bytes_per_row: u32,
    pub tex_bytes_per_row: u32,
    pub tex_width: u32,
    pub tex_height: u32,
    pub origin_x: u32,
    pub origin_y: u32,
    pub copy_width: u32,
    pub copy_height: u32,
    pub pixel_format: u16,
    pub tex_layout: u16,
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<NmCommandBatchHeader>() == 112);
    assert!(align_of::<NmCommandBatchHeader>() == 8);
    assert!(offset_of!(NmCommandBatchHeader, magic) == 0);
    assert!(offset_of!(NmCommandBatchHeader, abi_major) == 4);
    assert!(offset_of!(NmCommandBatchHeader, abi_minor) == 6);
    assert!(offset_of!(NmCommandBatchHeader, total_bytes) == 8);
    assert!(offset_of!(NmCommandBatchHeader, header_bytes) == 12);
    assert!(offset_of!(NmCommandBatchHeader, feature_bits) == 16);
    assert!(offset_of!(NmCommandBatchHeader, backend_kind) == 24);
    assert!(offset_of!(NmCommandBatchHeader, flags) == 28);
    assert!(offset_of!(NmCommandBatchHeader, address_space_generation) == 32);
    assert!(offset_of!(NmCommandBatchHeader, batch_id) == 40);
    assert!(offset_of!(NmCommandBatchHeader, command_count) == 48);
    assert!(offset_of!(NmCommandBatchHeader, resource_count) == 52);
    assert!(offset_of!(NmCommandBatchHeader, reloc_count) == 56);
    assert!(offset_of!(NmCommandBatchHeader, fence_count) == 60);
    assert!(offset_of!(NmCommandBatchHeader, commands_offset) == 64);
    assert!(offset_of!(NmCommandBatchHeader, commands_bytes) == 68);
    assert!(offset_of!(NmCommandBatchHeader, resources_offset) == 72);
    assert!(offset_of!(NmCommandBatchHeader, resources_bytes) == 76);
    assert!(offset_of!(NmCommandBatchHeader, relocs_offset) == 80);
    assert!(offset_of!(NmCommandBatchHeader, relocs_bytes) == 84);
    assert!(offset_of!(NmCommandBatchHeader, fences_offset) == 88);
    assert!(offset_of!(NmCommandBatchHeader, fences_bytes) == 92);
    assert!(offset_of!(NmCommandBatchHeader, payload_offset) == 96);
    assert!(offset_of!(NmCommandBatchHeader, payload_bytes) == 100);
    assert!(offset_of!(NmCommandBatchHeader, checksum) == 104);
    assert!(offset_of!(NmCommandBatchHeader, reserved) == 108);

    assert!(size_of::<NmCommandRecord>() == 64);
    assert!(align_of::<NmCommandRecord>() == 8);
    assert!(offset_of!(NmCommandRecord, opcode) == 0);
    assert!(offset_of!(NmCommandRecord, flags) == 2);
    assert!(offset_of!(NmCommandRecord, pass_id) == 4);
    assert!(offset_of!(NmCommandRecord, resource_start) == 8);
    assert!(offset_of!(NmCommandRecord, resource_count) == 12);
    assert!(offset_of!(NmCommandRecord, payload_offset) == 16);
    assert!(offset_of!(NmCommandRecord, payload_bytes) == 20);
    assert!(offset_of!(NmCommandRecord, inline_args) == 24);

    assert!(size_of::<NmRelocEntry>() == 32);
    assert!(align_of::<NmRelocEntry>() == 8);
    assert!(offset_of!(NmRelocEntry, command_index) == 0);
    assert!(offset_of!(NmRelocEntry, resource_index) == 4);
    assert!(offset_of!(NmRelocEntry, offset_in_resource) == 8);
    assert!(offset_of!(NmRelocEntry, expected_va) == 16);
    assert!(offset_of!(NmRelocEntry, access_flags) == 24);
    assert!(offset_of!(NmRelocEntry, reserved) == 28);

    assert!(size_of::<NmIbSegmentDesc>() == 32);
    assert!(align_of::<NmIbSegmentDesc>() == 4);
    assert!(offset_of!(NmIbSegmentDesc, ib_index) == 0);
    assert!(offset_of!(NmIbSegmentDesc, word_offset) == 4);
    assert!(offset_of!(NmIbSegmentDesc, word_count) == 8);
    assert!(offset_of!(NmIbSegmentDesc, bo_ref_start) == 12);
    assert!(offset_of!(NmIbSegmentDesc, bo_ref_count) == 16);
    assert!(offset_of!(NmIbSegmentDesc, reloc_start) == 20);
    assert!(offset_of!(NmIbSegmentDesc, reloc_count) == 24);
    assert!(offset_of!(NmIbSegmentDesc, flags) == 28);

    assert!(size_of::<NmRenderPassAttachmentDesc>() == 64 && align_of::<NmRenderPassAttachmentDesc>() == 8);
    assert!(size_of::<NmRenderPassBeginPayload>() == 608 && align_of::<NmRenderPassBeginPayload>() == 8);
    assert!(size_of::<NmRenderPipelinePayload>() == 192 && align_of::<NmRenderPipelinePayload>() == 8);
    assert!(size_of::<NmViewportScissorPayload>() == 64 && align_of::<NmViewportScissorPayload>() == 4);
    assert!(size_of::<NmVertexBufferBinding>() == 24 && align_of::<NmVertexBufferBinding>() == 8);
    assert!(size_of::<NmVertexAttributeDesc>() == 16 && align_of::<NmVertexAttributeDesc>() == 4);
    assert!(size_of::<NmVertexInputPayload>() == 656 && align_of::<NmVertexInputPayload>() == 8);
    assert!(size_of::<NmDepthStencilPayload>() == 32 && align_of::<NmDepthStencilPayload>() == 4);
    assert!(size_of::<NmFsPrefetchCmd>() == 16 && align_of::<NmFsPrefetchCmd>() == 4);
    assert!(size_of::<NmFsPrefetchPayload>() == 80 && align_of::<NmFsPrefetchPayload>() == 4);
    assert!(size_of::<NmRenderPipelineMrtState>() == 16 && align_of::<NmRenderPipelineMrtState>() == 4);
    assert!(size_of::<NmRenderPipelineMrtExtPayload>() == 144 && align_of::<NmRenderPipelineMrtExtPayload>() == 4);
    assert!(
        size_of::<NmRenderPipelineLinkageExtPayload>() == 264
            && align_of::<NmRenderPipelineLinkageExtPayload>() == 4
    );
    assert!(offset_of!(NmRenderPipelineLinkageExtPayload, fs_ij_regid) == 56);
    assert!(offset_of!(NmRenderPipelineLinkageExtPayload, vs_out_reg) == 88);
    assert!(offset_of!(NmRenderPipelineLinkageExtPayload, vs_vpc_dst) == 152);
    assert!(offset_of!(NmRenderPipelineLinkageExtPayload, vpc_interp_mode) == 184);
    assert!(offset_of!(NmRenderPipelineLinkageExtPayload, vpc_ps_repl_mode) == 216);
    assert!(offset_of!(NmRenderPipelineLinkageExtPayload, varmask) == 248);
    assert!(size_of::<NmRenderPipelineExt2Payload>() == 64 && align_of::<NmRenderPipelineExt2Payload>() == 8);
    assert!(offset_of!(NmRenderPipelineExt2Payload, vs_pvtmem_size_per_item) == 16);
    assert!(offset_of!(NmRenderPipelineExt2Payload, vs_driver_param_offset_vec4) == 32);
    assert!(offset_of!(NmRenderPipelineExt2Payload, clip_mask) == 40);
    assert!(offset_of!(NmRenderPipelineExt2Payload, ext2_flags) == 52);
    assert!(
        size_of::<NmRenderPipelineBinningExtPayload>() == 56
            && align_of::<NmRenderPipelineBinningExtPayload>() == 8
    );
    assert!(offset_of!(NmRenderPipelineBinningExtPayload, binning_sds_va) == 0);
    assert!(offset_of!(NmRenderPipelineBinningExtPayload, binning_sds_dwords) == 8);
    assert!(offset_of!(NmRenderPipelineBinningExtPayload, binning_vs_dp_offset) == 12);
    assert!(offset_of!(NmRenderPipelineBinningExtPayload, binning_vs_dp_dwords) == 16);
    assert!(offset_of!(NmRenderPipelineBinningExtPayload, binning_vfd_attr_count) == 20);
    assert!(offset_of!(NmRenderPipelineBinningExtPayload, binning_vfd_dst_regid) == 24);
    assert!(size_of::<NmMipmapGenPayload>() == 48 && align_of::<NmMipmapGenPayload>() == 8);
    assert!(size_of::<NmBufferTextureCopyPayload>() == 64 && align_of::<NmBufferTextureCopyPayload>() == 8);
};

fn align_up(v: usize, align: usize) -> Result<usize, EmitStatus> {
    let rem = v % align;
    if rem == 0 {
        Ok(v)
    } else {
        v.checked_add(align - rem).ok_or(EmitStatus::BoundsOverflow)
    }
}

fn compute_batch_checksum(bytes: &[u8]) -> u32 {
    let csum_off = offset_of!(NmCommandBatchHeader, checksum);
    let zeros = [0u8; 4];
    let crc = crc32_update(0, &bytes[..csum_off]);
    let crc = crc32_update(crc, &zeros);
    crc32_update(crc, &bytes[csum_off + 4..])
}

fn push_struct_bytes<T: Copy>(out: &mut Vec<u8>, value: &T) {
    // SAFETY: All schema types are #[repr(C)] with zero implicit padding verified by const asserts.
    let raw = unsafe { core::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
    out.extend_from_slice(raw);
}

fn read_struct_copy<T: Copy>(bytes: &[u8], offset: usize) -> Result<T, EmitStatus> {
    let end = offset.checked_add(size_of::<T>()).ok_or(EmitStatus::BoundsOverflow)?;
    if end > bytes.len() {
        return Err(EmitStatus::BoundsOverflow);
    }
    let mut uninit = core::mem::MaybeUninit::<T>::uninit();
    // SAFETY: Checked bounds, copy_nonoverlapping handles arbitrary alignment cleanly.
    unsafe {
        core::ptr::copy_nonoverlapping(
            bytes.as_ptr().add(offset),
            uninit.as_mut_ptr().cast::<u8>(),
            size_of::<T>(),
        );
        Ok(uninit.assume_init())
    }
}

/// Internal serializer shared by `serialize_command_batch` and `serialize_command_batch_inprocess`.
#[allow(clippy::too_many_arguments)]
fn serialize_command_batch_opts_into(
    backend_kind: BackendKind,
    feature_bits: u64,
    flags: u32,
    address_space_generation: u64,
    batch_id: u64,
    commands: &[NmCommandRecord],
    resources: &[NmResourceDescriptor],
    relocs: &[NmRelocEntry],
    fences: &[NmFenceDependency],
    payload: &[u8],
    verify_checksum: bool,
    out: &mut Vec<u8>,
) -> Result<(), EmitStatus> {
    if backend_kind == BackendKind::Invalid {
        return Err(EmitStatus::InvalidArgument);
    }
    if commands.len() > NM_COMMAND_BATCH_MAX_COMMANDS as usize
        || resources.len() > NM_COMMAND_BATCH_MAX_RESOURCES as usize
        || relocs.len() > NM_COMMAND_BATCH_MAX_RELOCS as usize
        || fences.len() > NM_COMMAND_BATCH_MAX_FENCES as usize
    {
        return Err(EmitStatus::BoundsOverflow);
    }

    let header_bytes = size_of::<NmCommandBatchHeader>();
    let commands_offset = align_up(header_bytes, 8)?;
    let commands_bytes = commands
        .len()
        .checked_mul(size_of::<NmCommandRecord>())
        .ok_or(EmitStatus::BoundsOverflow)?;

    let resources_offset = align_up(
        commands_offset.checked_add(commands_bytes).ok_or(EmitStatus::BoundsOverflow)?,
        8,
    )?;
    let resources_bytes = resources
        .len()
        .checked_mul(size_of::<NmResourceDescriptor>())
        .ok_or(EmitStatus::BoundsOverflow)?;

    let relocs_offset = align_up(
        resources_offset.checked_add(resources_bytes).ok_or(EmitStatus::BoundsOverflow)?,
        8,
    )?;
    let relocs_bytes = relocs
        .len()
        .checked_mul(size_of::<NmRelocEntry>())
        .ok_or(EmitStatus::BoundsOverflow)?;

    let fences_offset = align_up(
        relocs_offset.checked_add(relocs_bytes).ok_or(EmitStatus::BoundsOverflow)?,
        8,
    )?;
    let fences_bytes = fences
        .len()
        .checked_mul(size_of::<NmFenceDependency>())
        .ok_or(EmitStatus::BoundsOverflow)?;

    let payload_offset = align_up(
        fences_offset.checked_add(fences_bytes).ok_or(EmitStatus::BoundsOverflow)?,
        4,
    )?;
    let payload_bytes = payload.len();

    let total_bytes = payload_offset
        .checked_add(payload_bytes)
        .ok_or(EmitStatus::BoundsOverflow)?;
    if total_bytes > NM_COMMAND_BATCH_MAX_BYTES as usize {
        return Err(EmitStatus::BoundsOverflow);
    }

    let hdr = NmCommandBatchHeader {
        magic: NM_COMMAND_BATCH_MAGIC,
        abi_major: NM_COMMAND_BATCH_ABI_MAJOR,
        abi_minor: NM_COMMAND_BATCH_ABI_MINOR,
        total_bytes: u32::try_from(total_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        header_bytes: u32::try_from(header_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        feature_bits,
        backend_kind: backend_kind as u32,
        flags,
        address_space_generation,
        batch_id,
        command_count: u32::try_from(commands.len()).map_err(|_| EmitStatus::BoundsOverflow)?,
        resource_count: u32::try_from(resources.len()).map_err(|_| EmitStatus::BoundsOverflow)?,
        reloc_count: u32::try_from(relocs.len()).map_err(|_| EmitStatus::BoundsOverflow)?,
        fence_count: u32::try_from(fences.len()).map_err(|_| EmitStatus::BoundsOverflow)?,
        commands_offset: u32::try_from(commands_offset).map_err(|_| EmitStatus::BoundsOverflow)?,
        commands_bytes: u32::try_from(commands_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        resources_offset: u32::try_from(resources_offset).map_err(|_| EmitStatus::BoundsOverflow)?,
        resources_bytes: u32::try_from(resources_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        relocs_offset: u32::try_from(relocs_offset).map_err(|_| EmitStatus::BoundsOverflow)?,
        relocs_bytes: u32::try_from(relocs_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        fences_offset: u32::try_from(fences_offset).map_err(|_| EmitStatus::BoundsOverflow)?,
        fences_bytes: u32::try_from(fences_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        payload_offset: u32::try_from(payload_offset).map_err(|_| EmitStatus::BoundsOverflow)?,
        payload_bytes: u32::try_from(payload_bytes).map_err(|_| EmitStatus::BoundsOverflow)?,
        checksum: 0,
        reserved: 0,
    };

    out.clear();
    if out.capacity() < total_bytes {
        out.reserve(total_bytes - out.len());
    }
    push_struct_bytes(out, &hdr);
    out.resize(commands_offset, 0);
    if !commands.is_empty() {
        // SAFETY: NmCommandRecord is #[repr(C)] POD with no padding-dependent invariants.
        let bytes = unsafe {
            core::slice::from_raw_parts(commands.as_ptr().cast::<u8>(), commands_bytes)
        };
        out.extend_from_slice(bytes);
    }
    out.resize(resources_offset, 0);
    if !resources.is_empty() {
        let bytes = unsafe {
            core::slice::from_raw_parts(resources.as_ptr().cast::<u8>(), resources_bytes)
        };
        out.extend_from_slice(bytes);
    }
    out.resize(relocs_offset, 0);
    if !relocs.is_empty() {
        let bytes = unsafe {
            core::slice::from_raw_parts(relocs.as_ptr().cast::<u8>(), relocs_bytes)
        };
        out.extend_from_slice(bytes);
    }
    out.resize(fences_offset, 0);
    if !fences.is_empty() {
        let bytes = unsafe {
            core::slice::from_raw_parts(fences.as_ptr().cast::<u8>(), fences_bytes)
        };
        out.extend_from_slice(bytes);
    }
    out.resize(payload_offset, 0);
    out.extend_from_slice(payload);

    if verify_checksum {
        let crc = compute_batch_checksum(out);
        let csum_off = offset_of!(NmCommandBatchHeader, checksum);
        out[csum_off..csum_off + 4].copy_from_slice(&crc.to_le_bytes());
        validate_command_batch_opts(out, address_space_generation, true)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn serialize_command_batch_opts(
    backend_kind: BackendKind,
    feature_bits: u64,
    flags: u32,
    address_space_generation: u64,
    batch_id: u64,
    commands: &[NmCommandRecord],
    resources: &[NmResourceDescriptor],
    relocs: &[NmRelocEntry],
    fences: &[NmFenceDependency],
    payload: &[u8],
    verify_checksum: bool,
) -> Result<Vec<u8>, EmitStatus> {
    let mut out = Vec::new();
    serialize_command_batch_opts_into(
        backend_kind,
        feature_bits,
        flags,
        address_space_generation,
        batch_id,
        commands,
        resources,
        relocs,
        fences,
        payload,
        verify_checksum,
        &mut out,
    )?;
    Ok(out)
}

/// Serialize and strictly validate (including CRC32 re-verification) an immutable `CommandBatch`.
#[allow(clippy::too_many_arguments)]
pub fn serialize_command_batch(
    backend_kind: BackendKind,
    feature_bits: u64,
    flags: u32,
    address_space_generation: u64,
    batch_id: u64,
    commands: &[NmCommandRecord],
    resources: &[NmResourceDescriptor],
    relocs: &[NmRelocEntry],
    fences: &[NmFenceDependency],
    payload: &[u8],
) -> Result<Vec<u8>, EmitStatus> {
    serialize_command_batch_opts(
        backend_kind,
        feature_bits,
        flags,
        address_space_generation,
        batch_id,
        commands,
        resources,
        relocs,
        fences,
        payload,
        true,
    )
}

/// Serialize a wire-valid `CommandBatch` (writing the real CRC32) for immediate in-process
/// emission, running all structural/bounds/generation/reloc/fence checks while avoiding the
/// redundant second CRC32 scan immediately after computing the checksum.
#[allow(clippy::too_many_arguments)]
pub fn serialize_command_batch_inprocess(
    backend_kind: BackendKind,
    feature_bits: u64,
    flags: u32,
    address_space_generation: u64,
    batch_id: u64,
    commands: &[NmCommandRecord],
    resources: &[NmResourceDescriptor],
    relocs: &[NmRelocEntry],
    fences: &[NmFenceDependency],
    payload: &[u8],
) -> Result<Vec<u8>, EmitStatus> {
    serialize_command_batch_opts(
        backend_kind,
        feature_bits,
        flags,
        address_space_generation,
        batch_id,
        commands,
        resources,
        relocs,
        fences,
        payload,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn serialize_command_batch_inprocess_into(
    backend_kind: BackendKind,
    feature_bits: u64,
    flags: u32,
    address_space_generation: u64,
    batch_id: u64,
    commands: &[NmCommandRecord],
    resources: &[NmResourceDescriptor],
    relocs: &[NmRelocEntry],
    fences: &[NmFenceDependency],
    payload: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), EmitStatus> {
    serialize_command_batch_opts_into(
        backend_kind,
        feature_bits,
        flags,
        address_space_generation,
        batch_id,
        commands,
        resources,
        relocs,
        fences,
        payload,
        false,
        out,
    )
}

fn range_valid(offset: u32, bytes: u32, header_bytes: u32, total_bytes: u32, align: u32) -> bool {
    if bytes == 0 {
        return offset <= total_bytes;
    }
    if offset < header_bytes {
        return false;
    }
    if align > 1 && (offset % align) != 0 {
        return false;
    }
    u64::from(offset)
        .checked_add(u64::from(bytes))
        .is_some_and(|end| end <= u64::from(total_bytes))
}

/// Overflow-safe validation matching `nm_command_batch_validate` in C byte-for-byte.
pub fn validate_command_batch(
    bytes: &[u8],
    expected_as_generation: u64,
) -> Result<NmCommandBatchHeader, EmitStatus> {
    validate_command_batch_opts(bytes, expected_as_generation, true)
}

/// Internal overflow-safe validation shared by strict wire validation (`verify_checksum = true`)
/// and freshly-serialized in-process validation (`verify_checksum = false`).
/// All magic/ABI/bounds/overflow/alignment/overlap/generation/resource/command/reloc/fence checks
/// always execute regardless of `verify_checksum`.
fn validate_command_batch_opts(
    bytes: &[u8],
    expected_as_generation: u64,
    verify_checksum: bool,
) -> Result<NmCommandBatchHeader, EmitStatus> {
    if bytes.len() < size_of::<NmCommandBatchHeader>() {
        return Err(EmitStatus::BoundsOverflow);
    }
    let hdr: NmCommandBatchHeader = read_struct_copy(bytes, 0)?;
    if hdr.magic != NM_COMMAND_BATCH_MAGIC {
        return Err(EmitStatus::InvalidMagic);
    }
    if hdr.abi_major != NM_COMMAND_BATCH_ABI_MAJOR || hdr.abi_minor > NM_COMMAND_BATCH_ABI_MINOR {
        return Err(EmitStatus::UnsupportedAbiVersion);
    }
    if hdr.header_bytes as usize != size_of::<NmCommandBatchHeader>()
        || hdr.total_bytes < hdr.header_bytes
        || hdr.total_bytes > NM_COMMAND_BATCH_MAX_BYTES
        || hdr.total_bytes as usize != bytes.len()
    {
        return Err(EmitStatus::BoundsOverflow);
    }
    if hdr.reserved != 0 || BackendKind::from_u32(hdr.backend_kind).is_none() {
        return Err(EmitStatus::InvalidArgument);
    }
    if expected_as_generation != 0 && hdr.address_space_generation != expected_as_generation {
        return Err(EmitStatus::AddressSpaceGenMismatch);
    }
    if hdr.command_count > NM_COMMAND_BATCH_MAX_COMMANDS
        || hdr.resource_count > NM_COMMAND_BATCH_MAX_RESOURCES
        || hdr.reloc_count > NM_COMMAND_BATCH_MAX_RELOCS
        || hdr.fence_count > NM_COMMAND_BATCH_MAX_FENCES
    {
        return Err(EmitStatus::BoundsOverflow);
    }

    if u64::from(hdr.command_count) * (size_of::<NmCommandRecord>() as u64) != u64::from(hdr.commands_bytes)
        || u64::from(hdr.resource_count) * (size_of::<NmResourceDescriptor>() as u64) != u64::from(hdr.resources_bytes)
        || u64::from(hdr.reloc_count) * (size_of::<NmRelocEntry>() as u64) != u64::from(hdr.relocs_bytes)
        || u64::from(hdr.fence_count) * (size_of::<NmFenceDependency>() as u64) != u64::from(hdr.fences_bytes)
    {
        return Err(EmitStatus::BoundsOverflow);
    }

    if !range_valid(hdr.commands_offset, hdr.commands_bytes, hdr.header_bytes, hdr.total_bytes, 8)
        || !range_valid(hdr.resources_offset, hdr.resources_bytes, hdr.header_bytes, hdr.total_bytes, 8)
        || !range_valid(hdr.relocs_offset, hdr.relocs_bytes, hdr.header_bytes, hdr.total_bytes, 8)
        || !range_valid(hdr.fences_offset, hdr.fences_bytes, hdr.header_bytes, hdr.total_bytes, 8)
        || !range_valid(hdr.payload_offset, hdr.payload_bytes, hdr.header_bytes, hdr.total_bytes, 4)
    {
        return Err(EmitStatus::BoundsOverflow);
    }

    // Reject overlapping non-empty table ranges.
    let spans: [(u64, u64); 5] = [
        (u64::from(hdr.commands_offset), u64::from(hdr.commands_offset) + u64::from(hdr.commands_bytes)),
        (u64::from(hdr.resources_offset), u64::from(hdr.resources_offset) + u64::from(hdr.resources_bytes)),
        (u64::from(hdr.relocs_offset), u64::from(hdr.relocs_offset) + u64::from(hdr.relocs_bytes)),
        (u64::from(hdr.fences_offset), u64::from(hdr.fences_offset) + u64::from(hdr.fences_bytes)),
        (u64::from(hdr.payload_offset), u64::from(hdr.payload_offset) + u64::from(hdr.payload_bytes)),
    ];
    for i in 0..5 {
        if spans[i].0 == spans[i].1 {
            continue;
        }
        for j in (i + 1)..5 {
            if spans[j].0 == spans[j].1 {
                continue;
            }
            if spans[i].0 < spans[j].1 && spans[j].0 < spans[i].1 {
                return Err(EmitStatus::BoundsOverflow);
            }
        }
    }

    if verify_checksum && compute_batch_checksum(bytes) != hdr.checksum {
        return Err(EmitStatus::ChecksumMismatch);
    }

    for i in 0..hdr.resource_count as usize {
        let off = hdr.resources_offset as usize + i * size_of::<NmResourceDescriptor>();
        let desc: NmResourceDescriptor = read_struct_copy(bytes, off)?;
        if desc.token.id == 0 {
            return Err(EmitStatus::InvalidArgument);
        }
        if desc.gpu_addr.va.checked_add(desc.gpu_addr.size_bytes).is_none() {
            return Err(EmitStatus::BoundsOverflow);
        }
        if desc.gpu_addr.address_space_generation != hdr.address_space_generation {
            return Err(EmitStatus::AddressSpaceGenMismatch);
        }
    }

    for i in 0..hdr.command_count as usize {
        let off = hdr.commands_offset as usize + i * size_of::<NmCommandRecord>();
        let cmd: NmCommandRecord = read_struct_copy(bytes, off)?;
        let res_end = u64::from(cmd.resource_start) + u64::from(cmd.resource_count);
        if res_end > u64::from(hdr.resource_count) {
            return Err(EmitStatus::BoundsOverflow);
        }
        let pay_end = u64::from(cmd.payload_offset) + u64::from(cmd.payload_bytes);
        if pay_end > u64::from(hdr.payload_bytes) {
            return Err(EmitStatus::BoundsOverflow);
        }
    }

    for i in 0..hdr.reloc_count as usize {
        let off = hdr.relocs_offset as usize + i * size_of::<NmRelocEntry>();
        let reloc: NmRelocEntry = read_struct_copy(bytes, off)?;
        if reloc.command_index >= hdr.command_count || reloc.resource_index >= hdr.resource_count {
            return Err(EmitStatus::BoundsOverflow);
        }
        let desc_off = hdr.resources_offset as usize
            + (reloc.resource_index as usize) * size_of::<NmResourceDescriptor>();
        let desc: NmResourceDescriptor = read_struct_copy(bytes, desc_off)?;
        if reloc.offset_in_resource > desc.gpu_addr.size_bytes {
            return Err(EmitStatus::BoundsOverflow);
        }
        let va = desc
            .gpu_addr
            .va
            .checked_add(reloc.offset_in_resource)
            .ok_or(EmitStatus::BoundsOverflow)?;
        if va != reloc.expected_va {
            return Err(EmitStatus::InvalidArgument);
        }
    }

    for i in 0..hdr.fence_count as usize {
        let off = hdr.fences_offset as usize + i * size_of::<NmFenceDependency>();
        let fence: NmFenceDependency = read_struct_copy(bytes, off)?;
        if fence.token.backend_kind != hdr.backend_kind {
            return Err(EmitStatus::InvalidArgument);
        }
        if fence.op_kind < crate::fence::FenceOpKind::Wait as u32
            || fence.op_kind > crate::fence::FenceOpKind::EventWait as u32
        {
            return Err(EmitStatus::InvalidArgument);
        }
    }

    Ok(hdr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fence::{stage_mask, FenceOpKind, NmFenceToken};
    use crate::resource::{
        CoherencyMode, ImageLayout, NmGpuAddress, NmResourceToken, NmVisibilityContract,
        PixelFormat, ResourceKind, ADRENO740_VA_START,
    };

    fn sample_resource(as_gen: u64) -> NmResourceDescriptor {
        NmResourceDescriptor {
            token: NmResourceToken {
                id: 42,
                generation: 1,
                kind: ResourceKind::Buffer as u16,
                flags: 0,
            },
            gpu_addr: NmGpuAddress {
                va: ADRENO740_VA_START,
                address_space_generation: as_gen,
                size_bytes: 4096,
                align_bytes: 4096,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 3,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: 4096,
            height: 1,
            stride_bytes: 4096,
        }
    }

    #[test]
    fn roundtrip_and_corruption_detection() {
        let res = [sample_resource(7)];
        let cmd = [NmCommandRecord {
            opcode: CommandOpcode::BlitFillBuffer as u16,
            flags: command_flags::SAFE_SPLIT_POINT,
            pass_id: 0,
            resource_start: 0,
            resource_count: 1,
            payload_offset: 0,
            payload_bytes: 4,
            inline_args: [0, 4096, 0xDEAD_BEEF, 0, 0],
        }];
        let rel = [NmRelocEntry {
            command_index: 0,
            resource_index: 0,
            offset_in_resource: 0,
            expected_va: ADRENO740_VA_START,
            access_flags: 2,
            reserved: 0,
        }];
        let fence = [NmFenceDependency {
            token: NmFenceToken::new(BackendKind::LinuxMsm as u32, 1, 7, 100),
            op_kind: FenceOpKind::Signal as u32,
            stage_mask: stage_mask::BLIT,
        }];

        let mut blob = serialize_command_batch(
            BackendKind::LinuxMsm,
            0x1,
            batch_flags::RELEASE_NO_SAMPLING,
            7,
            1,
            &cmd,
            &res,
            &rel,
            &fence,
            &[1, 2, 3, 4],
        )
        .expect("valid batch");

        assert_eq!(validate_command_batch(&blob, 7).unwrap().batch_id, 1);
        assert_eq!(
            validate_command_batch(&blob, 8),
            Err(EmitStatus::AddressSpaceGenMismatch)
        );

        // Corrupt a payload byte -> CRC mismatch
        let last = blob.len() - 1;
        blob[last] ^= 0xFF;
        assert_eq!(
            validate_command_batch(&blob, 7),
            Err(EmitStatus::ChecksumMismatch)
        );
    }

    #[test]
    fn rejects_stale_resource_generation() {
        let bad_res = [sample_resource(6)]; // mismatches batch generation 7
        let err = serialize_command_batch(
            BackendKind::XnuAdreno,
            0,
            0,
            7,
            2,
            &[],
            &bad_res,
            &[],
            &[],
            &[],
        );
        assert_eq!(err, Err(EmitStatus::AddressSpaceGenMismatch));
    }
}
