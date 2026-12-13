// SPDX-License-Identifier: MIT
// NM0: gen8 descriptors through cffdump. Packs A8XX texture / sampler / buffer descriptors with Elden's
// pm4-a830 packers (descriptors_a830.cpp, the a8xx_descriptors.xml layout shared by A830 and A840),
// loads them bindful via CP_LOAD_STATE6_FRAG (SS6_DIRECT, SB6_FS_TEX) and writes a Mesa .rd with
// RD_CHIP_ID 0x44050a31, so cffdump decodes every word with its A8XX_TEX_MEMOBJ / A8XX_TEX_SAMP domain.
// Covers the YCbCr (420v 2-plane, P010) and UBWC (flag buffer) descriptor paths and linear / SSBO.
// usage: a8xx_desc_rd_test <out.rd>

#include <cstdio>
#include <cstring>
#include <vector>

#include "native_metal/resource_contract.h"
#include "pm4_a830/descriptors_a830.h"
#include "pm4_a830/mesa_a830_regs.hpp"

namespace {

#define CHECK(c, m) do { if (!(c)) { std::fprintf(stderr, "FAIL: %s\n", m); return 1; } } while (0)

void sec(std::vector<uint8_t> &out, uint32_t type, const void *data, uint32_t size) {
    const uint32_t hdr[2] = {type, size};
    const size_t off = out.size();
    out.resize(off + sizeof(hdr) + size);
    std::memcpy(out.data() + off, hdr, sizeof(hdr));
    if (size) std::memcpy(out.data() + off + sizeof(hdr), data, size);
}

void load_state6(std::vector<uint32_t> &ib, enum a6xx_state_type type, const std::vector<uint32_t> &payload,
                 uint32_t num_unit) {
    ib.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(CP_LOAD_STATE6_FRAG), static_cast<uint16_t>(3u + payload.size())));
    ib.push_back(CP_LOAD_STATE6_0_DST_OFF(0) | CP_LOAD_STATE6_0_STATE_TYPE(type) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) | CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
                 CP_LOAD_STATE6_0_NUM_UNIT(num_unit));
    ib.push_back(0u);
    ib.push_back(0u);
    ib.insert(ib.end(), payload.begin(), payload.end());
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <out.rd>\n", argv[0]);
        return 2;
    }
    std::vector<uint32_t> tex;     // 16 dwords per texture
    uint32_t d[16];

    // 1. Linear BGRA8 texture.
    NmA830TextureDescParams lin{};
    lin.gpu_va = 0x1'2000'0000ULL; lin.width = 640; lin.height = 480; lin.depth_or_layers = 1;
    lin.stride_bytes = 2560; lin.mip_levels = 1; lin.sample_count = 1;
    lin.pixel_format = NM_FMT_BGRA8_UNORM; lin.layout = NM_LAYOUT_LINEAR; lin.tex_type = NM_A830_TEX_2D;
    CHECK(nm_a830_pack_texture_descriptor(&lin, d) == NM_EMIT_OK, "linear pack");
    tex.insert(tex.end(), d, d + 16);

    // 2. UBWC BGRA8 texture (flag buffer + pixel plane after it).
    NmA830Ubwc5Layout ub{};
    CHECK(nm_a830_compute_ubwc5_layout(1024, 768, NM_FMT_BGRA8_UNORM, 1, 1, 1, &ub) == NM_EMIT_OK, "ubwc layout");
    NmA830TextureDescParams ubt = lin;
    ubt.gpu_va = 0x1'2100'0000ULL + ub.pixel_offset; ubt.width = 1024; ubt.height = 768;
    ubt.stride_bytes = ub.pixel_pitch; ubt.layout = NM_LAYOUT_UBWC_4;
    CHECK(nm_a830_pack_texture_descriptor(&ubt, d) == NM_EMIT_OK, "ubwc pack");
    tex.insert(tex.end(), d, d + 16);

    // 3. YCbCr 420v (2-plane NV12-style) texture.
    NmA830TextureDescParams yv{};
    yv.gpu_va = 0x1'2200'0000ULL; yv.plane1_gpu_va = 0x1'2220'0000ULL; yv.width = 1920; yv.height = 1080;
    yv.depth_or_layers = 1; yv.stride_bytes = 1920; yv.plane1_stride_bytes = 1920; yv.mip_levels = 1;
    yv.sample_count = 1; yv.pixel_format = NM_FMT_YCBCR_420V; yv.layout = NM_LAYOUT_LINEAR;
    yv.chroma_midpoint_x = 1; yv.chroma_midpoint_y = 1; yv.tex_type = NM_A830_TEX_2D;
    CHECK(nm_a830_pack_texture_descriptor(&yv, d) == NM_EMIT_OK, "ycbcr 420v pack");
    tex.insert(tex.end(), d, d + 16);

    // 4. SSBO buffer descriptor.
    CHECK(nm_a830_pack_buffer_descriptor(0x1'2300'0000ULL, 65536, d) == NM_EMIT_OK, "buffer pack");
    tex.insert(tex.end(), d, d + 16);

    // Samplers: linear clamp + YCbCr chroma-linear; bindful SS6_DIRECT wants 4 dwords per unit.
    std::vector<uint32_t> samp;
    NmA830SamplerDescParams sp{};
    sp.min_filter = 1; sp.mag_filter = 1; sp.mip_filter = NM_A830_MIP_LINEAR; sp.max_anisotropy = 1;
    sp.addr_s = sp.addr_t = sp.addr_r = NM_A830_ADDR_CLAMP_TO_EDGE; sp.lod_max_clamp = 15.0f;
    CHECK(nm_a830_pack_sampler_descriptor(&sp, d) == NM_EMIT_OK, "sampler pack");
    samp.insert(samp.end(), d, d + 4);
    sp.chroma_linear = 1;
    CHECK(nm_a830_pack_sampler_descriptor(&sp, d) == NM_EMIT_OK, "ycbcr sampler pack");
    samp.insert(samp.end(), d, d + 4);

    std::vector<uint32_t> ib;
    load_state6(ib, ST6_SHADER, samp, 2);     // ST6_SHADER on a TEX block = samplers
    load_state6(ib, ST6_CONSTANTS, tex, 4);   // ST6_CONSTANTS on a TEX block = texture descriptors
    ib.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(CP_NOP), 0));

    std::vector<uint8_t> rd;
    const uint64_t chip = NM_ADRENO840_CHIP_ID;
    sec(rd, 14, &chip, sizeof(chip));                                   // RD_CHIP_ID
    const char tag[] = "NativeMetal-a8xx-descriptors";
    sec(rd, 2, tag, sizeof(tag));                                       // RD_CMD
    const uint64_t va = 0x1'0500'0000ULL;
    const uint32_t bytes = static_cast<uint32_t>(ib.size() * 4u);
    const uint32_t ga[3] = {static_cast<uint32_t>(va), bytes, static_cast<uint32_t>(va >> 32)};
    sec(rd, 3, ga, sizeof(ga));                                         // RD_GPUADDR
    sec(rd, 12, ib.data(), bytes);                                      // RD_BUFFER_CONTENTS
    const uint32_t cs[3] = {static_cast<uint32_t>(va), static_cast<uint32_t>(ib.size()),
                            static_cast<uint32_t>(va >> 32)};
    sec(rd, 6, cs, sizeof(cs));                                         // RD_CMDSTREAM_ADDR
    FILE *fp = std::fopen(argv[1], "wb");
    CHECK(fp != nullptr, "open out");
    CHECK(std::fwrite(rd.data(), 1, rd.size(), fp) == rd.size(), "write");
    std::fclose(fp);
    std::printf("PASS: 4 A8XX texture + 2 sampler descriptors (linear, UBWC, YCbCr 420v, SSBO) -> %s\n", argv[1]);
    return 0;
}
