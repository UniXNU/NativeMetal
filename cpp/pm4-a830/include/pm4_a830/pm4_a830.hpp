// SPDX-License-Identifier: MIT
// Adreno 830 (0x44050000, Gen8 a8xx_gen1) PM4 Emitter Scaffolding.
// Uses Mesa 85fda3b36405 <A8XX> C++ pack builders exclusively — zero hand-rolled bitfields.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a830/descriptors_a830.h"
#include "pm4_a830/mesa_a830_regs.hpp"

namespace nm::pm4_a830 {

// Adreno 830 (a8xx_gen1, 12 MiB GMEM, 6 CCUs, 3 slices) GMEM/CCU/VPC layout
// matching Mesa 85fda3b36405 `fd6_gmem_cache.h` (`fd6_calc_gmem_cache_offsets`).
struct A830GmemCacheConfig {
    uint32_t vpc_bv_pos_buf_size;
    uint32_t vpc_bv_pos_buf_offset;
    uint32_t vpc_attr_buf_size;
    uint32_t vpc_attr_buf_offset;
    uint32_t vpc_pos_buf_size;
    uint32_t vpc_pos_buf_offset;
    uint32_t color_ccu_offset;
    uint32_t depth_ccu_offset;
    enum a6xx_ccu_cache_size color_cache_fraction;
    enum a6xx_ccu_cache_size depth_cache_fraction;
    uint32_t usable_gmem_bytes;
};

A830GmemCacheConfig compute_a830_gmem_cache_config(bool gmem_mode);

struct A830ComputePipelineDesc {
    uint64_t shader_va = 0;
    uint32_t instrlen_blocks = 1;
    uint32_t constlen_vec4s = 8;
    uint32_t full_regs = 4;      // = ir3 info.max_reg + 1
    uint32_t half_regs = 0;      // = ir3 info.max_half_reg + 1
    uint32_t branchstack = 2;    // = ir3_shader_branchstack_hw()
    uint32_t shared_size_bytes = 0;
    bool     early_preamble = false;
    bool     bindless_tex = true;
    bool     bindless_samp = true;
    bool     bindless_uav = true;   // ir3 variant->bindless_ibo
    bool     bindless_ubo = true;
    uint32_t nuav = 1;              // ir3_shader_num_uavs(v)
    uint32_t ntex = 0;              // v->num_samp
    uint32_t nsamp = 0;             // v->num_samp
    uint32_t local_id_regid = 0xFC; // ir3_find_sysval_regid(LOCAL_INVOCATION_ID)
    uint32_t wgid_constid = 0xFC;   // ir3_find_sysval_regid(WORKGROUP_ID)
    // Mesa tu6_emit_cs_config: tile height depends on local_size[1]
    // (1 -> 17, %2 -> 9, %4 -> 5, %8 -> 3); width is always 4.
    uint32_t wgtile_height = 17;
    bool     push_consts_shared_preamble = false; // SP_CS_CONST_CONFIG.read_imm_shared_consts
    bool     round_robin_mode = false;            // SP_CS_CNTL_0.computerrmodeen
    bool     merged_regs = true;                  // ir3 v->mergedregs (gen >= 7)
    uint64_t pvtmem_va = 0;
    uint32_t pvtmem_per_fiber_bytes = 0;
    bool     pvtmem_per_wave = true;
    uint32_t fibers_per_sp = 128u * 2u * 16u; // a830 fibers_per_sp from freedreno_devices.py
};

struct A830A2dSurfaceDesc {
    uint64_t gpu_va = 0;
    uint64_t flag_va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride_bytes = 0;
    uint32_t flag_pitch = 0;
    uint32_t flag_array_pitch = 0;
    uint16_t pixel_format = NM_FMT_BGRA8_UNORM;
    uint16_t layout = NM_LAYOUT_LINEAR;
};

struct A830RenderTargetDesc {
    uint64_t gpu_va = 0;
    uint64_t flag_va = 0;
    uint32_t gmem_offset = 0;
    uint32_t stride_bytes = 0;
    uint32_t flag_pitch = 0;
    uint32_t flag_array_pitch = 0;
    uint16_t pixel_format = NM_FMT_BGRA8_UNORM;
    uint16_t layout = NM_LAYOUT_LINEAR;
    uint32_t sample_count = 1;
    bool     blend_enable = false;
    uint32_t write_mask = 0xFu;
};

struct A830Pipeline3dDesc {
    uint64_t vs_va = 0;
    uint32_t vs_instrlen = 1;
    uint32_t vs_constlen = 8;
    uint32_t vs_full_regs = 4;
    uint32_t vs_branchstack = 0;
    uint32_t vs_attr_in = 1;
    uint32_t vs_sideband_cnt = 0; // vertex_id + instance_id + view_id count
    uint32_t vs_out_count = 1;
    uint32_t stride_in_vpc = 4;

    uint64_t ps_va = 0;
    uint32_t ps_instrlen = 1;
    uint32_t ps_constlen = 4;
    uint32_t ps_full_regs = 4;
    uint32_t ps_half_regs = 0;
    uint32_t ps_branchstack = 0;
    uint32_t ps_total_in = 0;
    bool     ps_need_pixlod = false;
    bool     ps_need_full_quad = false;
    bool     ps_early_preamble = false;
    uint32_t mrt_count = 1;
    bool     depth_test_enable = false;
    bool     depth_write_enable = false;
    enum adreno_compare_func depth_func = FUNC_LESS;
    bool     cull_back = false;
    bool     front_cw = true;
};

class A830IbBuilder {
public:
    explicit A830IbBuilder(uint32_t max_dwords = 65536u);

    [[nodiscard]] const std::vector<uint32_t> &words() const { return words_; }
    [[nodiscard]] uint32_t word_count() const { return static_cast<uint32_t>(words_.size()); }
    void clear() { words_.clear(); }

    // Low-level packet primitives (bounds-checked)
    NmEmitStatus emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count);
    NmEmitStatus emit_reg32(struct fd_reg_pair reg);
    NmEmitStatus emit_reg64(struct fd_reg_pair reg_lo, uint64_t value = 0);
    NmEmitStatus emit_pkt7(enum adreno_pm4_type3_packets opcode, const uint32_t *payload, uint32_t count);
    NmEmitStatus emit_context_reg_bunch(const std::vector<std::pair<uint32_t, uint32_t>> &reg_vals);
    NmEmitStatus emit_wfi();

    // Gen8 mandatory IB1 preamble + static 3D init (`a8xx_base_raw_magic_regs`)
    NmEmitStatus emit_ib1_preamble();

    // Gen8 markers, barriers, bindless invalidation, WFI-guarded RMW, and timestamp
    NmEmitStatus emit_set_marker(enum a6xx_marker mode, bool uses_gmem = false);
    NmEmitStatus emit_bindless_invalidate(bool cs, bool gfx);
    NmEmitStatus emit_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu);
    NmEmitStatus emit_reg_rmw_wfi(uint32_t dst_reg, uint32_t and_mask, uint32_t add_val);
    NmEmitStatus emit_timestamp_write(uint64_t dst_va);

    // Gen8 Compute pipeline, bindless base, direct & indirect dispatch
    NmEmitStatus emit_compute_pipeline(const A830ComputePipelineDesc &desc);
    NmEmitStatus emit_compute_bindless_base(uint32_t slot, uint64_t desc_table_va);
    NmEmitStatus emit_compute_dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                       uint32_t local_x, uint32_t local_y, uint32_t local_z);
    NmEmitStatus emit_compute_dispatch_indirect(uint64_t indirect_va,
                                                uint32_t local_x, uint32_t local_y, uint32_t local_z);

    // Gen8 Blit / Copy / A2D Clear & Texture Copy
    NmEmitStatus emit_copy_buffer(uint64_t src_va, uint64_t dst_va, uint32_t byte_len);
    NmEmitStatus emit_fill_buffer_u32(uint64_t dst_va, uint32_t value, uint32_t dword_count);
    NmEmitStatus emit_a2d_clear(const A830A2dSurfaceDesc &dst, const uint32_t clear_dw[4]);
    NmEmitStatus emit_a2d_copy(const A830A2dSurfaceDesc &src, const A830A2dSurfaceDesc &dst);

    // Gen8 3D Sysmem & 12 MiB GMEM / 6-CCU / 3-Slice / VPC / Pipeline / Draw
    NmEmitStatus emit_ccu_and_vpc_config(bool gmem_mode);
    NmEmitStatus emit_bin_geometry(uint32_t bin_w, uint32_t bin_h, bool gmem_mode,
                                   uint32_t mrt_mask, bool has_depth, bool has_stencil);
    NmEmitStatus emit_sysmem_pass_begin(uint32_t width, uint32_t height,
                                        const A830RenderTargetDesc *rts, uint32_t rt_count);
    NmEmitStatus emit_sysmem_pass_end();
    NmEmitStatus emit_gmem_tile_pass(uint32_t width, uint32_t height,
                                     uint32_t bin_w, uint32_t bin_h,
                                     const A830RenderTargetDesc &rt0,
                                     uint32_t clear_rgba_unorm8[4]);
    NmEmitStatus emit_3d_pipeline(const A830Pipeline3dDesc &desc,
                                  const A830RenderTargetDesc *rts, uint32_t rt_count);
    NmEmitStatus emit_graphics_bindless_base(uint32_t slot, uint64_t desc_table_va);
    NmEmitStatus emit_viewport_scissor(uint32_t vp_idx, float x, float y, float w, float h,
                                       float zmin, float zmax,
                                       uint32_t sc_x, uint32_t sc_y, uint32_t sc_w, uint32_t sc_h);
    NmEmitStatus emit_draw_direct(enum pc_di_primtype prim, uint32_t vertex_count,
                                  uint32_t instance_count);
    NmEmitStatus emit_draw_indexed(enum pc_di_primtype prim, uint64_t index_va,
                                   enum a4xx_index_size index_size, uint32_t index_count,
                                   uint32_t instance_count, uint32_t max_indices);
    // Gen8 indirect draw splitting (`((1 << 20) - 1) * 4` fetch size limit per turnip-r35b).
    NmEmitStatus emit_draw_indirect(enum pc_di_primtype prim, uint64_t indirect_va,
                                    uint32_t draw_count, uint32_t stride_bytes,
                                    uint32_t vs_params_dst_off = 0);

private:
    NmEmitStatus push_word(uint32_t w);
    uint32_t max_dwords_;
    std::vector<uint32_t> words_;
};

// Serialize one or more A830 IB word streams to a standard Mesa `.rd` file (`RD_CHIP_ID = 0x44050000`)
// for packet-by-packet verification with `cffdump`.
NmEmitStatus serialize_a830_ibs_to_rd(const std::vector<std::vector<uint32_t>> &ibs,
                                      uint64_t base_ib_va,
                                      std::vector<uint8_t> &rd_out);

NmEmitStatus write_a830_rd_file(const std::vector<std::vector<uint32_t>> &ibs,
                                uint64_t base_ib_va,
                                const char *out_path);

} // namespace nm::pm4_a830
