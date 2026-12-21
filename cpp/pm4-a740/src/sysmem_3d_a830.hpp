// SPDX-License-Identifier: BSD-2-Clause-Patent
// Internal Adreno 830 (Gen8 / 0x44050001) Sysmem 3D Graphics PM4 Emitter (Phase 3).
// Cross-checked against Mesa 6faf5977d56f (tu_cmd_buffer.cc, tu_pipeline.cc, tu_shader.cc,
// tu_clear_blit.cc, tu_query_pool.cc, a6xx.xml). Zero shared mutable state with A740/A750.
#pragma once

#include "gen8_ib_writer.hpp"

#include <cstdint>

namespace nm::pm4::a830 {

// Emit A830 Sysmem direct-render pass begin (1..8 MRTs, Linear/TILE6_3 color, TILE6_3
// Depth16/Depth32F/Stencil8/D32S8 + separate stencil, MSAA 1x/2x/4x).
// Rejects GMEM and UBWC surfaces with NM_EMIT_ERR_UNSUPPORTED_FEATURE until Phase 4.
NmEmitStatus emit_sysmem_render_pass_begin_mrt(
    Gen8IbWriter &writer, const NmRenderPassBeginPayload &pl,
    const NmRenderPassAttachmentDesc *resolve_colors = nullptr,
    uint32_t resolve_mask = 0u,
    bool raster_order_feedback = false,
    const NmRenderPassAttachmentDesc *sep_stencil = nullptr);

NmEmitStatus emit_sysmem_render_pass_end(Gen8IbWriter &writer);

NmEmitStatus emit_sysmem_msaa_resolve(Gen8IbWriter &writer,
                                      const NmRenderPassAttachmentDesc &src_msaa,
                                      const NmRenderPassAttachmentDesc &dst_1x,
                                      uint32_t render_w, uint32_t render_h,
                                      uint32_t sample_count);

// Full, immutable-only (prebaked PSO SDS), and dynamic-only A830 graphics pipeline state.
NmEmitStatus emit_render_pipeline_state(Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
                                        const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
                                        const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
                                        const NmRenderPipelineExt2Payload *ext2 = nullptr);

NmEmitStatus emit_render_pipeline_state_immutable(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);

NmEmitStatus emit_render_pipeline_state_dynamic(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);

// VS-only A830 graphics pipeline state for HW VSC BINNING_PASS (FS disabled, fs_state=false).
NmEmitStatus emit_render_pipeline_state_binning_vs_only(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);

NmEmitStatus emit_render_pipeline_state_binning_immutable(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);

NmEmitStatus emit_render_pipeline_state_binning_dynamic(
    Gen8IbWriter &writer, const NmRenderPipelinePayload &pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext = nullptr,
    const NmRenderPipelineLinkageExtPayload *link_ext = nullptr,
    const NmRenderPipelineExt2Payload *ext2 = nullptr);

// Compute A8XX PC_VS_INPUT_CNTL.SIDEBAND_CNT from VS system-value VFD register IDs.
uint32_t compute_vs_sideband_cnt(const NmRenderPipelinePayload &pl);

NmEmitStatus emit_viewports_scissors_state(Gen8IbWriter &writer,
                                           const NmViewportScissorPayload *pls,
                                           uint32_t count,
                                           uint32_t max_rt_w = 0u,
                                           uint32_t max_rt_h = 0u);

NmEmitStatus emit_vertex_input_state(Gen8IbWriter &writer, const NmVertexInputPayload &pl,
                                     uint32_t vs_sideband_cnt);

NmEmitStatus emit_vertex_input_buffers_only(Gen8IbWriter &writer, const NmVertexInputPayload &pl);

NmEmitStatus emit_depth_stencil_state(Gen8IbWriter &writer, const NmDepthStencilPayload &pl);

NmEmitStatus emit_depth_bias_state(Gen8IbWriter &writer, float depth_bias, float slope_scale,
                                   float clamp, uint32_t depth_clip_clamp, uint32_t flags,
                                   uint32_t fallback_cull_mode = NM_CULL_NONE,
                                   bool fallback_front_cw = true);

NmEmitStatus emit_blend_color_state(Gen8IbWriter &writer, float r, float g, float b, float a);

NmEmitStatus emit_metal_default_dynamic_state(Gen8IbWriter &writer, uint32_t render_w,
                                              uint32_t render_h,
                                              uint32_t reset_mask = NM_DYN_RESET_ALL);

NmEmitStatus emit_graphics_constants(Gen8IbWriter &writer, uint32_t stage, uint32_t dst_off_vec4s,
                                     const uint8_t *data, uint32_t byte_len);

NmEmitStatus emit_graphics_constants_indirect(Gen8IbWriter &writer, uint32_t stage,
                                              uint32_t dst_off_vec4s, uint64_t src_va,
                                              uint32_t num_vec4s);

NmEmitStatus emit_graphics_bindless(Gen8IbWriter &writer, uint32_t slot, uint64_t bindless_va,
                                    bool emit_invalidate = true);

NmEmitStatus emit_graphics_bindless_invalidate(Gen8IbWriter &writer);

NmEmitStatus emit_shader_ubo_state(Gen8IbWriter &writer, uint32_t stage, uint32_t ubo_idx,
                                   uint64_t va, uint64_t size_bytes);

NmEmitStatus emit_fs_prefetch_state(Gen8IbWriter &writer, const NmFsPrefetchPayload &pl);

NmEmitStatus emit_draw_primitives(Gen8IbWriter &writer, uint32_t prim_type, uint32_t vertex_start,
                                  uint32_t vertex_count, uint32_t instance_count,
                                  uint32_t base_instance, uint32_t vs_dp_offset_vec4 = 0u,
                                  uint32_t vs_dp_dwords = 0u, bool emit_prim_restart = true,
                                  bool emit_vfd_idx_off = true, bool emit_vfd_inst_off = true,
                                  bool emit_vs_dp = true);

NmEmitStatus emit_draw_indexed_primitives(Gen8IbWriter &writer, uint32_t prim_type,
                                          uint64_t idx_va, uint32_t index_type,
                                          uint32_t index_count, uint32_t instance_count,
                                          int32_t vertex_offset, uint32_t base_instance,
                                          uint64_t idx_bytes,
                                          uint32_t vs_dp_offset_vec4 = 0u,
                                          uint32_t vs_dp_dwords = 0u,
                                          bool prim_restart_enable = true,
                                          bool has_custom_restart_index = false,
                                          uint32_t custom_restart_index = 0u,
                                          bool emit_prim_restart = true,
                                          bool emit_vfd_idx_off = true,
                                          bool emit_vfd_inst_off = true,
                                          bool emit_vs_dp = true);

NmEmitStatus emit_draw_primitives_indirect(Gen8IbWriter &writer, uint32_t prim_type,
                                           uint64_t indirect_va, uint32_t draw_count,
                                           uint32_t stride, uint32_t vs_dp_dst_off = 0u,
                                           bool emit_wfm = true, bool emit_prim_restart = true);

NmEmitStatus emit_draw_indexed_primitives_indirect(
    Gen8IbWriter &writer, uint32_t prim_type, uint64_t idx_va, uint32_t index_type,
    uint32_t max_indices, uint64_t indirect_va, uint32_t draw_count, uint32_t stride,
    uint32_t vs_dp_dst_off = 0u, bool prim_restart_enable = true,
    bool has_custom_restart_index = false, uint32_t custom_restart_index = 0u,
    bool emit_wfm = true, bool emit_prim_restart = true);

NmEmitStatus emit_oq_init(Gen8IbWriter &writer, uint64_t oq_scratch_va, uint32_t slot_count,
                          bool wait_mem_writes = true);
NmEmitStatus emit_oq_begin(Gen8IbWriter &writer, uint64_t slot_va, bool need_wfi = false);
NmEmitStatus emit_oq_end(Gen8IbWriter &writer, uint64_t slot_va);
NmEmitStatus emit_oq_epilogue(Gen8IbWriter &writer, uint64_t oq_scratch_va, uint64_t vis_buf_va,
                              bool vis_accumulate, const NmOqSlotDesc *slots, uint32_t slot_count);

} // namespace nm::pm4::a830
