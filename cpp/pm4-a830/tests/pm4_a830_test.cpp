// SPDX-License-Identifier: MIT
// Adreno 830 (0x44050000, Gen8 a8xx_gen1) ASan/UBSan host unit tests for:
//   1. Gen8 64B Bindless Descriptors (SSBO NUM_ELEMENTS, UBO, Linear/Tiled/UBWC5/GMEM textures,
//      Multi-plane YCbCr 420v/P010, Typed Texture Buffer, A8XX_TEX_SAMP_0..3)
//   2. 12 MiB GMEM / 6-CCU / 3-Slice / VPC cache config exact offsets
//   3. Real A830 PM4 command streams exported to `.rd` (`RD_CHIP_ID = 0x44050000`):
//      - compute_blit_a830.rd (IB1 preamble, QCTDD10982019 2x pvtmem compute, indirect dispatch,
//        WFI+RMW, timestamp 0x08e7, buffer copy/fill, UBWC5 A2D clear & decompress copy)
//      - graphics_3d_a830.rd  (Sysmem 3D + GMEM 3D 12MiB tile pass, SP_MRT_BLEND_CNTL, RB_PS_CNTL,
//        GRAS_RAST_CNTL, GRAS_SU_STEREO_CNTL, PC_VS_INPUT_CNTL, RB_VIEWPORT_ZCLAMP,
//        O_DEPTH_01_CLAMP_EN, zeroed SP_{HS,DS,GS}_BASE, Gen8 indirect draw splitting)

#include "pm4_a830/descriptors_a830.h"
#include "pm4_a830/pm4_a830.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

} // namespace

int main(int argc, char **argv) {
    const std::string rd_compute_blit = (argc > 1) ? argv[1] : "";
    const std::string rd_3d = (argc > 2) ? argv[2] : "";

    // 1. A830 12 MiB GMEM / 6-CCU / 3-Slice / VPC offset verification (exact Mesa fd6_gmem_cache.h)
    {
        const auto sys = nm::pm4_a830::compute_a830_gmem_cache_config(false);
        CHECK(sys.vpc_bv_pos_buf_offset == 0x00BD0000u, "sysmem vpc_bv_pos_buf_offset mismatch");
        CHECK(sys.vpc_attr_buf_offset == 0x00B10000u, "sysmem vpc_attr_buf_offset mismatch");
        CHECK(sys.vpc_pos_buf_offset == 0x00AB0000u, "sysmem vpc_pos_buf_offset mismatch");
        CHECK(sys.color_ccu_offset == 0x009F0000u, "sysmem color_ccu_offset mismatch");
        CHECK(sys.depth_ccu_offset == 0x00870000u, "sysmem depth_ccu_offset mismatch");

        const auto gmem = nm::pm4_a830::compute_a830_gmem_cache_config(true);
        CHECK(gmem.vpc_bv_pos_buf_offset == 0x00BD0000u, "gmem vpc_bv_pos_buf_offset mismatch");
        CHECK(gmem.vpc_attr_buf_offset == 0x00B88000u, "gmem vpc_attr_buf_offset mismatch");
        CHECK(gmem.vpc_pos_buf_offset == 0x00B64000u, "gmem vpc_pos_buf_offset mismatch");
        CHECK(gmem.color_ccu_offset == 0x00B4C000u, "gmem color_ccu_offset mismatch");
        CHECK(gmem.depth_ccu_offset == 0x009CC000u, "gmem depth_ccu_offset mismatch");
        CHECK(gmem.usable_gmem_bytes == 0x009CC000u, "gmem usable bytes (~10.03 MiB) mismatch");
    }

    // 2. Gen8 64B Bindless Descriptor unit tests
    {
        uint32_t dw[16]{};

        // 2a. SSBO buffer descriptor (NUM_ELEMENTS in dw2, FMT6_16_UINT in dw3, DESC_BUFFER in dw1)
        CHECK(nm_a830_pack_buffer_descriptor(0x20001001ULL, 256u, dw) == NM_EMIT_ERR_INVALID_ALIGNMENT,
              "odd VA must fail buffer alignment");
        CHECK(nm_a830_pack_buffer_descriptor(0x20001000ULL, 1024u, dw) == NM_EMIT_OK,
              "SSBO buffer descriptor pack failed");
        CHECK(dw[0] == 0x20001000u, "SSBO dw0 base_lo mismatch");
        CHECK((dw[1] & A8XX_TEX_MEMOBJ_1_TYPE__MASK) == A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER),
              "SSBO dw1 TYPE must be A6XX_TEX_BUFFER");
        CHECK(dw[2] == 512u, "SSBO dw2 NUM_ELEMENTS must be 512 (1024B / 2B)");
        CHECK((dw[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) == A8XX_TEX_MEMOBJ_3_FMT(FMT6_16_UINT),
              "SSBO dw3 FMT must be FMT6_16_UINT");

        // 2b. UBO descriptor
        CHECK(nm_a830_pack_ubo_descriptor(0x20002008ULL, 64u, dw) == NM_EMIT_ERR_INVALID_ALIGNMENT,
              "non-16B VA must fail UBO alignment");
        CHECK(nm_a830_pack_ubo_descriptor(0x20002000ULL, 256u, dw) == NM_EMIT_OK,
              "UBO pack failed");
        CHECK(dw[0] == 0x20002000u && (dw[1] & 0x7FFFu << 17) != 0u, "UBO dw0/dw1 size mismatch");

        // 2c. Single-plane LINEAR BGRA8 texture (verify 64B base align + TEX_LINE_OFFSET in BITS!)
        NmA830TextureDescParams tp{};
        tp.gpu_va = 0x20100020ULL; // 32B aligned -> MUST fail Gen8 64B requirement!
        tp.width = 1904u;
        tp.height = 3040u;
        tp.stride_bytes = 7616u;
        tp.pixel_format = NM_FMT_BGRA8_UNORM;
        tp.layout = NM_LAYOUT_LINEAR;
        tp.tex_type = NM_A830_TEX_2D;
        CHECK(nm_a830_pack_texture_descriptor(&tp, dw) == NM_EMIT_ERR_INVALID_ALIGNMENT,
              "32B-aligned texture VA must be rejected on A830 (64B required)");

        tp.gpu_va = 0x20100000ULL;
        CHECK(nm_a830_pack_texture_descriptor(&tp, dw) == NM_EMIT_OK,
              "LINEAR BGRA8 texture pack failed");
        CHECK(dw[0] == 0x20100000u, "LINEAR dw0 BASE_LO mismatch");
        CHECK((dw[2] & A8XX_TEX_MEMOBJ_2_WIDTH__MASK) == A8XX_TEX_MEMOBJ_2_WIDTH(1904u), "dw2 width mismatch");
        CHECK((dw[3] & A8XX_TEX_MEMOBJ_3_SWAP__MASK) == A8XX_TEX_MEMOBJ_3_SWAP(WXYZ), "LINEAR BGRA8 swap must be WXYZ");
        CHECK((dw[6] & A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK) == (7616u * 8u),
              "A8XX TEX_LINE_OFFSET must be pitch_bytes * 8 (in BITS!)");

        // 2d. UBWC 5.0 texture (verify FLAG, FLAG_LO/HI, FLAG_BUFFER_PITCH, forced WZYX swap!)
        NmA830Ubwc5Layout ubwc{};
        CHECK(nm_a830_compute_ubwc5_layout(1904u, 3040u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &ubwc) == NM_EMIT_OK,
              "UBWC 5.0 layout calc failed");
        CHECK(ubwc.block_width == 16u && ubwc.block_height == 4u && ubwc.pixel_pitch == 7680u,
              "UBWC 5.0 4bpp block/pitch geometry mismatch");
        CHECK(ubwc.pixel_offset == ubwc.flag_total_bytes && (ubwc.pixel_offset & 0xFFFULL) == 0ULL,
              "UBWC 5.0 pixel_offset must be 4 KiB aligned after flag plane");

        NmA830TextureDescParams up{};
        up.gpu_va = 0x21000000ULL;
        up.width = 1904u;
        up.height = 3040u;
        up.stride_bytes = ubwc.pixel_pitch;
        up.pixel_format = NM_FMT_BGRA8_UNORM;
        up.layout = NM_LAYOUT_UBWC_4;
        up.tex_type = NM_A830_TEX_2D;
        up.is_mutable = 1u;
        CHECK(nm_a830_pack_texture_descriptor(&up, dw) == NM_EMIT_OK, "UBWC 5.0 texture pack failed");
        CHECK((dw[3] & A8XX_TEX_MEMOBJ_3_SWAP__MASK) == A8XX_TEX_MEMOBJ_3_SWAP(WZYX),
              "UBWC 5.0 TILE6_3 must force WZYX swap");
        CHECK((dw[4] & A8XX_TEX_MEMOBJ_4_FLAG) != 0u, "UBWC 5.0 dw4 must set FLAG");
        CHECK((dw[5] & A8XX_TEX_MEMOBJ_5_MUTABLEEN) != 0u, "UBWC 5.0 dw5 must set MUTABLEEN");
        CHECK(dw[0] == static_cast<uint32_t>((0x21000000ULL + ubwc.pixel_offset) & 0xFFFFFFFFULL),
              "UBWC 5.0 dw0 pixel VA mismatch");
        CHECK((dw[4] & A8XX_TEX_MEMOBJ_4_FLAG_LO__MASK) == 0x21000000u, "UBWC 5.0 dw4 flag VA mismatch");

        // 2e. Multi-plane YCbCr 420v (BASE_Y, BASE_U, UV_PITCH, TILE_ALL cleared!)
        NmA830TextureDescParams yp{};
        yp.gpu_va = 0x22000000ULL;
        yp.plane1_gpu_va = 0x22200000ULL;
        yp.width = 1920u;
        yp.height = 1080u;
        yp.stride_bytes = 1920u;
        yp.plane1_stride_bytes = 1920u;
        yp.pixel_format = NM_FMT_YCBCR_420V;
        yp.layout = NM_LAYOUT_LINEAR;
        yp.tex_type = NM_A830_TEX_2D;
        yp.chroma_midpoint_x = 1u;
        yp.chroma_midpoint_y = 1u;
        CHECK(nm_a830_pack_texture_descriptor(&yp, dw) == NM_EMIT_OK, "YCbCr 420v pack failed");
        CHECK(dw[0] == 0x22000000u, "YCbCr BASE_Y mismatch");
        CHECK((dw[4] & A8XX_TEX_MEMOBJ_4_TILE_ALL) == 0u, "YCbCr must clear TILE_ALL");
        CHECK((dw[4] & A8XX_TEX_MEMOBJ_4_BASE_U_LO__MASK) == 0x22200000u, "YCbCr BASE_U mismatch");
        CHECK((dw[9] & A8XX_TEX_MEMOBJ_9_UV_PITCH__MASK) == A8XX_TEX_MEMOBJ_9_UV_PITCH(1920u),
              "YCbCr UV_PITCH mismatch");

        // 2f. GMEM TILE6_2 texture read (raw gmem_offset = 0 allowed!)
        NmA830TextureDescParams gp{};
        gp.gpu_va = 0ULL;
        gp.width = 96u;
        gp.height = 32u;
        gp.stride_bytes = 384u;
        gp.pixel_format = NM_FMT_RGBA8_UNORM;
        gp.layout = NM_LAYOUT_GMEM;
        gp.tex_type = NM_A830_TEX_2D;
        gp.is_gmem_tile_read = 1u;
        CHECK(nm_a830_pack_texture_descriptor(&gp, dw) == NM_EMIT_OK, "GMEM TILE6_2 read pack failed");
        CHECK(dw[0] == 0u && (dw[4] & A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK) == A8XX_TEX_MEMOBJ_4_TILE_MODE(TILE6_2),
              "GMEM TILE6_2 raw offset=0 mismatch");

        // 2g. A8XX Sampler descriptor
        NmA830SamplerDescParams sp{};
        sp.min_filter = NM_A830_FILTER_LINEAR;
        sp.mag_filter = NM_A830_FILTER_LINEAR;
        sp.mip_filter = NM_A830_MIP_LINEAR;
        sp.max_anisotropy = 4u;
        sp.addr_s = NM_A830_ADDR_CLAMP_TO_EDGE;
        sp.addr_t = NM_A830_ADDR_REPEAT;
        sp.addr_r = NM_A830_ADDR_MIRROR_REPEAT;
        sp.compare_enable = 1u;
        sp.compare_func = NM_COMPARE_LESS_EQUAL;
        sp.border_color = NM_A830_BORDER_OPAQUE_WHITE;
        sp.lod_min_clamp = 0.0f;
        sp.lod_max_clamp = 8.0f;
        CHECK(nm_a830_pack_sampler_descriptor(&sp, dw) == NM_EMIT_OK, "A8XX sampler pack failed");
        CHECK((dw[0] & A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) != 0u, "A8XX sampler mipfilter bit mismatch");
        CHECK((dw[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOREN) != 0u, "A8XX sampler fastborder bit mismatch");
        CHECK(dw[3] == 0u, "A8XX sampler dw3 must be 0");
    }

    // 3. Emit real A830 Compute + Blit PM4 stream -> compute_blit_a830.rd
    {
        nm::pm4_a830::A830IbBuilder ib;
        CHECK(ib.emit_ib1_preamble() == NM_EMIT_OK, "IB1 preamble failed");

        nm::pm4_a830::A830ComputePipelineDesc cs{};
        cs.shader_va = 0x20010000ULL;
        cs.instrlen_blocks = 3u;
        cs.constlen_vec4s = 8u;
        cs.full_regs = 4u;
        cs.half_regs = 2u;
        cs.branchstack = 2u;
        cs.shared_size_bytes = 4096u;
        cs.early_preamble = true;
        cs.local_id_regid = 0u;
        cs.wgid_constid = 0xC0u;
        cs.pvtmem_va = 0x20080000ULL;
        cs.pvtmem_per_fiber_bytes = 512u;
        cs.pvtmem_per_wave = true;
        CHECK(ib.emit_compute_pipeline(cs) == NM_EMIT_OK, "emit_compute_pipeline failed");
        CHECK(ib.emit_compute_bindless_base(0u, 0x20020000ULL) == NM_EMIT_OK, "emit_compute_bindless_base failed");
        CHECK(ib.emit_compute_dispatch(16u, 8u, 1u, 64u, 1u, 1u) == NM_EMIT_OK, "emit_compute_dispatch failed");
        CHECK(ib.emit_barrier(true, true, false) == NM_EMIT_OK, "compute barrier failed");
        CHECK(ib.emit_compute_dispatch_indirect(0x20030000ULL, 64u, 1u, 1u) == NM_EMIT_OK,
              "emit_compute_dispatch_indirect failed");
        CHECK(ib.emit_reg_rmw_wfi(CP_SCRATCH_PIPE_REG(A8XX, 0).reg, 0xFFFFFFFFu, 1u) == NM_EMIT_OK,
              "emit_reg_rmw_wfi failed");
        CHECK(ib.emit_timestamp_write(0x20040000ULL) == NM_EMIT_OK, "emit_timestamp_write failed");
        CHECK(ib.emit_copy_buffer(0x20050000ULL, 0x20060000ULL, 16u) == NM_EMIT_OK, "emit_copy_buffer failed");
        CHECK(ib.emit_fill_buffer_u32(0x20061000ULL, 0x11223344u, 4u) == NM_EMIT_OK, "emit_fill_buffer_u32 failed");

        NmA830Ubwc5Layout ubwc{};
        CHECK(nm_a830_compute_ubwc5_layout(256u, 256u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &ubwc) == NM_EMIT_OK,
              "UBWC 5.0 256x256 layout failed");
        nm::pm4_a830::A830A2dSurfaceDesc ubwc_surf{};
        ubwc_surf.gpu_va = 0x21000000ULL + ubwc.pixel_offset;
        ubwc_surf.flag_va = 0x21000000ULL;
        ubwc_surf.width = 256u;
        ubwc_surf.height = 256u;
        ubwc_surf.stride_bytes = ubwc.pixel_pitch;
        ubwc_surf.flag_pitch = ubwc.flag_pitch;
        ubwc_surf.flag_array_pitch = ubwc.flag_layer_size;
        ubwc_surf.pixel_format = NM_FMT_BGRA8_UNORM;
        ubwc_surf.layout = NM_LAYOUT_UBWC_4;

        nm::pm4_a830::A830A2dSurfaceDesc lin_surf{};
        lin_surf.gpu_va = 0x22000000ULL;
        lin_surf.width = 256u;
        lin_surf.height = 256u;
        lin_surf.stride_bytes = 1024u;
        lin_surf.pixel_format = NM_FMT_BGRA8_UNORM;
        lin_surf.layout = NM_LAYOUT_LINEAR;

        const uint32_t clear_dw[4] = {0x20u, 0x40u, 0x80u, 0xFFu};
        CHECK(ib.emit_a2d_clear(ubwc_surf, clear_dw) == NM_EMIT_OK, "emit_a2d_clear UBWC5 failed");
        CHECK(ib.emit_barrier(true, true, true) == NM_EMIT_OK, "post-clear barrier failed");
        CHECK(ib.emit_a2d_copy(ubwc_surf, lin_surf) == NM_EMIT_OK, "emit_a2d_copy UBWC5->LINEAR failed");
        CHECK(ib.emit_barrier(true, true, true) == NM_EMIT_OK, "final barrier failed");

        CHECK(ib.word_count() > 100u, "compute+blit IB unexpectedly small");
        if (!rd_compute_blit.empty()) {
            CHECK(nm::pm4_a830::write_a830_rd_file({ib.words()}, 0x30000000ULL, rd_compute_blit.c_str()) == NM_EMIT_OK,
                  "write compute_blit_a830.rd failed");
        }
        std::printf("[PM4-A830] compute+blit IB: %u dwords\n", ib.word_count());
    }

    // 4. Emit real A830 Sysmem 3D + GMEM 12MiB 3D + Indirect Split PM4 stream -> graphics_3d_a830.rd
    {
        nm::pm4_a830::A830IbBuilder ib;
        CHECK(ib.emit_ib1_preamble() == NM_EMIT_OK, "3D IB1 preamble failed");

        nm::pm4_a830::A830RenderTargetDesc rt0{};
        rt0.gpu_va = 0x23000000ULL;
        rt0.gmem_offset = 0u;
        rt0.stride_bytes = 7616u;
        rt0.pixel_format = NM_FMT_BGRA8_UNORM;
        rt0.layout = NM_LAYOUT_LINEAR;
        rt0.sample_count = 1u;
        rt0.blend_enable = true;
        rt0.write_mask = 0xFu;

        CHECK(ib.emit_sysmem_pass_begin(1904u, 3040u, &rt0, 1u) == NM_EMIT_OK, "emit_sysmem_pass_begin failed");

        nm::pm4_a830::A830Pipeline3dDesc pipe{};
        pipe.vs_va = 0x20100000ULL;
        pipe.vs_instrlen = 2u;
        pipe.vs_constlen = 8u;
        pipe.vs_full_regs = 6u;
        pipe.vs_attr_in = 3u;
        pipe.vs_sideband_cnt = 2u;
        pipe.stride_in_vpc = 13u;
        pipe.ps_va = 0x20110000ULL;
        pipe.ps_instrlen = 2u;
        pipe.ps_constlen = 4u;
        pipe.ps_full_regs = 4u;
        pipe.ps_half_regs = 2u;
        pipe.ps_total_in = 9u;
        pipe.ps_need_pixlod = true;
        pipe.ps_need_full_quad = true;
        pipe.ps_early_preamble = true;
        pipe.mrt_count = 1u;
        pipe.depth_test_enable = true;
        pipe.depth_write_enable = true;
        pipe.depth_func = FUNC_LEQUAL;
        pipe.cull_back = true;
        pipe.front_cw = true;

        CHECK(ib.emit_3d_pipeline(pipe, &rt0, 1u) == NM_EMIT_OK, "emit_3d_pipeline failed");
        CHECK(ib.emit_graphics_bindless_base(0u, 0x20020000ULL) == NM_EMIT_OK, "emit_graphics_bindless_base(0) failed");
        CHECK(ib.emit_graphics_bindless_base(1u, 0x20024000ULL) == NM_EMIT_OK, "emit_graphics_bindless_base(1) failed");
        CHECK(ib.emit_viewport_scissor(0u, 0.0f, 0.0f, 1904.0f, 3040.0f, 0.0f, 1.0f, 0u, 0u, 1904u, 3040u) == NM_EMIT_OK,
              "emit_viewport_scissor failed");
        CHECK(ib.emit_draw_direct(DI_PT_TRILIST, 36u, 1u) == NM_EMIT_OK, "emit_draw_direct failed");
        CHECK(ib.emit_draw_indexed(DI_PT_TRILIST, 0x20200000ULL, INDEX4_SIZE_16_BIT, 60u, 1u, 60u) == NM_EMIT_OK,
              "emit_draw_indexed failed");

        // Exercise Gen8 indirect draw splitting: stride=64B, draw_count=70000 => 4,480,000B > ((1<<20)-1)*4 (4,194,300B)
        // Must emit TWO CP_DRAW_INDIRECT_MULTI packets (65535 + 4465 draws)!
        CHECK(ib.emit_draw_indirect(DI_PT_TRILIST, 0x20300000ULL, 70000u, 64u, 0u) == NM_EMIT_OK,
              "emit_draw_indirect split failed");
        CHECK(ib.emit_sysmem_pass_end() == NM_EMIT_OK, "emit_sysmem_pass_end failed");

        // Now emit a 12 MiB GMEM tile pass (960x512 aligned to 96x32)
        uint32_t gmem_clear[4] = {0x10u, 0x20u, 0x30u, 0xFFu};
        CHECK(ib.emit_gmem_tile_pass(1904u, 3040u, 960u, 512u, rt0, gmem_clear) == NM_EMIT_OK,
              "emit_gmem_tile_pass failed");

        CHECK(ib.word_count() > 200u, "3D IB unexpectedly small");
        if (!rd_3d.empty()) {
            CHECK(nm::pm4_a830::write_a830_rd_file({ib.words()}, 0x31000000ULL, rd_3d.c_str()) == NM_EMIT_OK,
                  "write graphics_3d_a830.rd failed");
        }
        std::printf("[PM4-A830] graphics 3D (sysmem+gmem+split) IB: %u dwords\n", ib.word_count());
    }

    std::printf("PASS: pm4_a830_test (%d/%d checks green)\n", g_checks, g_checks);
    return 0;
}
