//! Phase 3 Layer 1: Platform-agnostic Metal 3D RenderPass, RenderPipelineState,
//! DepthStencilState, Viewport/Scissor, and VertexInput descriptors.

use native_metal_schema::{
    BlendFactor, BlendOp, CompareFunc, CullMode, LoadAction, NmDepthStencilPayload,
    NmRenderPipelineMrtExtPayload, NmRenderPipelineMrtState, NmRenderPipelinePayload,
    NmResourceToken, NmViewportScissorPayload, RenderMode, StoreAction, VertexFormat,
};

#[derive(Debug, Clone, Copy)]
pub struct RenderPassAttachment {
    pub texture: NmResourceToken,
    pub resolve_texture: Option<NmResourceToken>,
    pub load_action: LoadAction,
    pub store_action: StoreAction,
    pub clear_value: [u32; 4],
}

#[derive(Debug, Clone)]
pub struct RenderPassDescriptor {
    pub color_attachments: Vec<RenderPassAttachment>,
    pub depth_stencil_attachment: Option<RenderPassAttachment>,
    pub render_width: u32,
    pub render_height: u32,
    pub sample_count: u32,
    pub render_mode: RenderMode,
    pub stencil_clear_value: u32,
    /// Optional `attachment_flags::*` encoding explicit stencil load/store actions for
    /// combined `Depth32FloatStencil8` attachments (0 = inherit depth load/store actions).
    pub stencil_flags: u32,
}

impl RenderPassDescriptor {
    pub fn sysmem_single_color(
        color_tex: NmResourceToken,
        width: u32,
        height: u32,
        load_action: LoadAction,
        clear_rgba_u32: [u32; 4],
    ) -> Self {
        Self {
            color_attachments: vec![RenderPassAttachment {
                texture: color_tex,
                resolve_texture: None,
                load_action,
                store_action: StoreAction::Store,
                clear_value: clear_rgba_u32,
            }],
            depth_stencil_attachment: None,
            render_width: width,
            render_height: height,
            sample_count: 1,
            render_mode: RenderMode::Sysmem,
            stencil_clear_value: 0,
            stencil_flags: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RenderPipelineState {
    pub vs_shader: NmResourceToken,
    pub vs_offset: u64,
    pub vs_constlen_vec4s: u32,
    pub vs_instrlen: u32,
    pub vs_full_regs: u32,
    pub vs_half_regs: u32,
    pub vs_branchstack: u32,
    pub vs_flags: u32,
    pub fs_shader: NmResourceToken,
    pub fs_offset: u64,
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
    pub cull_mode: CullMode,
    pub front_facing_cw: bool,
    pub sample_count: u32,
    pub color_write_mask: u32,
    pub blend_enable: bool,
    pub src_rgb_factor: BlendFactor,
    pub dst_rgb_factor: BlendFactor,
    pub rgb_blend_op: BlendOp,
    pub src_alpha_factor: BlendFactor,
    pub dst_alpha_factor: BlendFactor,
    pub alpha_blend_op: BlendOp,
    pub mrt0_format: u16,
    pub ps_output_regid: u32,
    pub ps_sysval_regs: u32,
}

impl RenderPipelineState {
    pub fn to_payload(&self, vs_va: u64, fs_va: u64) -> NmRenderPipelinePayload {
        NmRenderPipelinePayload {
            vs_va,
            vs_constlen_vec4s: self.vs_constlen_vec4s,
            vs_instrlen: self.vs_instrlen.max(1),
            vs_full_regs: self.vs_full_regs,
            vs_half_regs: self.vs_half_regs,
            vs_branchstack: self.vs_branchstack,
            vs_flags: self.vs_flags,
            fs_va,
            fs_constlen_vec4s: self.fs_constlen_vec4s,
            fs_instrlen: self.fs_instrlen.max(1),
            fs_full_regs: self.fs_full_regs,
            fs_half_regs: self.fs_half_regs,
            fs_branchstack: self.fs_branchstack,
            fs_flags: self.fs_flags,
            vpc_stride: self.vpc_stride.max(4),
            pos_loc: self.pos_loc,
            psize_loc: self.psize_loc,
            num_nonpos_var: self.num_nonpos_var,
            vs_out_count: self.vs_out_count.max(1),
            vfd_vertex_regid: self.vfd_vertex_regid,
            vfd_instance_regid: self.vfd_instance_regid,
            ps_ij_persp_pixel_regid: self.ps_ij_persp_pixel_regid,
            vs_out_reg: self.vs_out_reg,
            vs_vpc_dst: self.vs_vpc_dst,
            cull_mode: self.cull_mode as u32,
            front_facing_cw: u32::from(self.front_facing_cw),
            fill_mode: 0,
            sample_count: self.sample_count.max(1),
            color_write_mask: self.color_write_mask & 0xF,
            blend_enable: u32::from(self.blend_enable),
            src_rgb_factor: self.src_rgb_factor as u32,
            dst_rgb_factor: self.dst_rgb_factor as u32,
            rgb_blend_op: self.rgb_blend_op as u32,
            src_alpha_factor: self.src_alpha_factor as u32,
            dst_alpha_factor: self.dst_alpha_factor as u32,
            alpha_blend_op: self.alpha_blend_op as u32,
            mrt0_format: u32::from(self.mrt0_format),
            ps_output_regid: self.ps_output_regid,
            ps_sysval_regs: self.ps_sysval_regs,
            reserved: 0,
        }
    }
}

/// Phase 3 Layer 7: Per-MRT render pipeline attachment & blend state (MRT 0..7).
#[derive(Debug, Clone, Copy)]
pub struct RenderPipelineMrtState {
    pub pixel_format: u16,
    pub color_write_mask: u8,
    pub blend_enable: bool,
    pub src_rgb_factor: BlendFactor,
    pub dst_rgb_factor: BlendFactor,
    pub rgb_blend_op: BlendOp,
    pub src_alpha_factor: BlendFactor,
    pub dst_alpha_factor: BlendFactor,
    pub alpha_blend_op: BlendOp,
    pub ps_output_regid: u8,
    pub ps_output_half: bool,
}

impl Default for RenderPipelineMrtState {
    fn default() -> Self {
        Self {
            pixel_format: 0,
            color_write_mask: 0xF,
            blend_enable: false,
            src_rgb_factor: BlendFactor::One,
            dst_rgb_factor: BlendFactor::Zero,
            rgb_blend_op: BlendOp::Add,
            src_alpha_factor: BlendFactor::One,
            dst_alpha_factor: BlendFactor::Zero,
            alpha_blend_op: BlendOp::Add,
            ps_output_regid: 0xFC,
            ps_output_half: false,
        }
    }
}

/// Phase 3 Layer 7: Multi-MRT (1..8) extension state for `RenderPipelineState`.
#[derive(Debug, Clone, Copy)]
pub struct RenderPipelineMrtExt {
    pub mrt_count: u32,
    pub fs_depth_regid: u32,
    pub fs_smask_regid: u32,
    pub flags: u32,
    pub mrts: [RenderPipelineMrtState; 8],
}

impl Default for RenderPipelineMrtExt {
    fn default() -> Self {
        Self {
            mrt_count: 0,
            fs_depth_regid: 0xFC,
            fs_smask_regid: 0xFC,
            flags: 0,
            mrts: [RenderPipelineMrtState::default(); 8],
        }
    }
}

impl RenderPipelineMrtExt {
    pub fn to_payload(&self) -> NmRenderPipelineMrtExtPayload {
        let mut mrts = [NmRenderPipelineMrtState::default(); 8];
        for (i, m) in self.mrts.iter().enumerate() {
            mrts[i] = NmRenderPipelineMrtState {
                pixel_format: m.pixel_format,
                color_write_mask: m.color_write_mask & 0xF,
                blend_enable: u8::from(m.blend_enable),
                src_rgb_factor: m.src_rgb_factor as u8,
                dst_rgb_factor: m.dst_rgb_factor as u8,
                rgb_blend_op: m.rgb_blend_op as u8,
                src_alpha_factor: m.src_alpha_factor as u8,
                dst_alpha_factor: m.dst_alpha_factor as u8,
                alpha_blend_op: m.alpha_blend_op as u8,
                ps_output_regid: m.ps_output_regid,
                ps_output_half: u8::from(m.ps_output_half),
                reserved: 0,
            };
        }
        NmRenderPipelineMrtExtPayload {
            mrt_count: self.mrt_count.min(8),
            fs_depth_regid: self.fs_depth_regid,
            fs_smask_regid: self.fs_smask_regid,
            flags: self.flags,
            mrts,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ViewportRect {
    pub origin_x: f32,
    pub origin_y: f32,
    pub width: f32,
    pub height: f32,
    pub znear: f32,
    pub zfar: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ScissorRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ViewportRect {
    pub fn to_payload(self, scissor: ScissorRect, viewport_index: u32) -> NmViewportScissorPayload {
        NmViewportScissorPayload {
            origin_x: self.origin_x,
            origin_y: self.origin_y,
            width: self.width,
            height: self.height,
            znear: self.znear,
            zfar: self.zfar,
            scissor_x: scissor.x,
            scissor_y: scissor.y,
            scissor_w: scissor.width,
            scissor_h: scissor.height,
            viewport_index,
            viewport_count: 1,
            guardband_horz: 446,
            guardband_vert: 446,
            flags: 0,
            reserved: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VertexBufferBindingSpec {
    pub buffer: NmResourceToken,
    pub offset: u64,
    pub stride: u32,
    pub per_instance: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct VertexAttributeSpec {
    pub buffer_index: u32,
    pub offset: u32,
    pub format: VertexFormat,
    pub dst_regid: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct DepthStencilState {
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_func: CompareFunc,
    pub stencil_enable: bool,
    pub stencil_front_word: u32,
    pub stencil_back_word: u32,
    pub stencil_read_mask: u8,
    pub stencil_back_read_mask: u8,
    pub stencil_write_mask: u8,
    pub stencil_back_write_mask: u8,
    pub stencil_ref: u8,
    pub stencil_back_ref: u8,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        Self {
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_func: CompareFunc::Always,
            stencil_enable: false,
            stencil_front_word: 0,
            stencil_back_word: 0,
            stencil_read_mask: 0xFF,
            stencil_back_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            stencil_back_write_mask: 0xFF,
            stencil_ref: 0,
            stencil_back_ref: 0,
        }
    }
}

impl DepthStencilState {
    pub fn to_payload(self) -> NmDepthStencilPayload {
        let rm = u32::from(self.stencil_read_mask);
        let brm = u32::from(self.stencil_back_read_mask);
        let wm = u32::from(self.stencil_write_mask);
        let bwm = u32::from(self.stencil_back_write_mask);
        let rf = u32::from(self.stencil_ref);
        let brf = u32::from(self.stencil_back_ref);
        NmDepthStencilPayload {
            depth_test_enable: u32::from(self.depth_test_enable),
            depth_write_enable: u32::from(self.depth_write_enable),
            depth_compare_func: self.depth_compare_func as u32,
            stencil_enable: u32::from(self.stencil_enable),
            stencil_front_word: self.stencil_front_word,
            stencil_back_word: self.stencil_back_word,
            stencil_read_write_mask: rm | (brm << 8) | (wm << 16) | (bwm << 24),
            stencil_ref: rf | (brf << 8),
        }
    }
}
