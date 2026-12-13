// SPDX-License-Identifier: MIT
// M3b: the per-chip descriptor routing (pm4_a8xx/descriptors_a8xx.h).
//  1. A7XX chips: nm_chip_pack_* == nm_a740_pack_* word for word (the A7XX front end is unchanged).
//  2. Gen8: the A8XX texture encoding of the A740 packer's descriptor equals Elden's pm4-a830 packer
//     (an independent A8XX implementation) on the cases both cover; the known, documented differences
//     are asserted field by field (Mesa fd6_view.cc is the reference for each of them).
//  3. Gen8 samplers / UBOs / SSBOs are the pm4-a830 packers; a UBWC texture carries the A8XX flag fields.
//  4. Every gen8 descriptor goes into a Mesa .rd (RD_CHIP_ID 0x44050a31) for cffdump.
// usage: a8xx_desc_route_test <out.rd>

#include <cstdio>
#include <cstring>
#include <vector>

#include "native_metal/resource_contract.h"
#include "pm4_a740/ubwc_a740.h"
#include "pm4_a8xx/descriptors_a8xx.h"
#include "pm4_a830/descriptors_a830.h"
#include "pm4_a830/mesa_a830_regs.hpp"

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                   \
    do {                                                \
        if (!(c)) {                                     \
            std::fprintf(stderr, "FAIL: " __VA_ARGS__); \
            std::fprintf(stderr, "\n");                 \
            ++g_fail;                                   \
        }                                               \
    } while (0)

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

NmA830TextureDescParams to_a830(const NmA740TextureDescParams &p) {
    NmA830TextureDescParams q{};
    q.gpu_va = p.gpu_va;
    q.plane1_gpu_va = p.plane1_gpu_va;
    q.width = p.width;
    q.height = p.height;
    q.depth_or_layers = p.depth_or_layers;
    q.stride_bytes = p.stride_bytes;
    q.plane1_stride_bytes = p.plane1_stride_bytes;
    q.array_pitch_bytes = p.array_pitch_bytes;
    q.mip_levels = p.mip_levels;
    q.sample_count = p.sample_count;
    q.pixel_format = p.pixel_format;
    q.layout = p.layout;
    q.tex_type = p.tex_type;
    q.chroma_midpoint_x = p.chroma_midpoint_x;
    q.chroma_midpoint_y = p.chroma_midpoint_y;
    return q;
}

NmA740TextureDescParams tex2d(uint16_t fmt, uint32_t w, uint32_t h, uint32_t cpp, uint64_t va) {
    NmA740TextureDescParams p{};
    p.gpu_va = va;
    p.width = w;
    p.height = h;
    p.depth_or_layers = 1;
    p.stride_bytes = ((w * cpp) + 63u) & ~63u;
    p.mip_levels = 1;
    p.sample_count = 1;
    p.pixel_format = fmt;
    p.layout = NM_LAYOUT_LINEAR;
    p.tex_type = NM_A740_TEX_2D;
    return p;
}

void tiled(NmA740TextureDescParams &p, uint32_t layers) {
    NmA740Tiled63Layout t{};
    if (nm_a740_compute_tiled63_layout(p.width, p.height, p.pixel_format, p.sample_count ? p.sample_count : 1u,
                                       layers, &t) == NM_EMIT_OK) {
        p.layout = NM_LAYOUT_TILED_6_3;
        p.stride_bytes = t.pixel_pitch;
        p.array_pitch_bytes = t.layer_size;
    } else {
        CHECK(false, "tiled63 layout for fmt %u", p.pixel_format);
    }
}

struct Case {
    const char *name;
    NmA740TextureDescParams p;
    const uint8_t *swz;
    float min_lod;
    int mesa_min_line_offset;  // >= 0: known A830-packer difference in MIN_LINE_OFFSET, Mesa's value
};

void print_words(const char *tag, const uint32_t *d) {
    std::fprintf(stderr, "  %s:", tag);
    for (int i = 0; i < 10; ++i) std::fprintf(stderr, " %08x", d[i]);
    std::fprintf(stderr, "\n");
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <out.rd>\n", argv[0]);
        return 2;
    }
    std::vector<uint32_t> rd_tex, rd_samp;
    uint32_t a[16], b[16], c[16];

    // ---- 1. A7XX routing is the pm4-a740 packers, word for word ----
    {
        const uint32_t a7[] = {NM_ADRENO740_CHIP_ID, NM_ADRENO750_CHIP_ID, 0u};
        for (uint32_t chip : a7) {
            CHECK(!nm_chip_is_gen8(chip), "chip %08x must not be gen8", chip);
            NmA740TextureDescParams p = tex2d(NM_FMT_BGRA8_UNORM, 300, 200, 4, 0x1'0010'0000ULL);
            const uint8_t sw[4] = {NM_A740_SWIZ_BLUE, NM_A740_SWIZ_GREEN, NM_A740_SWIZ_RED, NM_A740_SWIZ_ONE};
            CHECK(nm_chip_pack_texture_descriptor_ex(chip, &p, sw, 1.5f, a) == NM_EMIT_OK &&
                  nm_a740_pack_texture_descriptor_ex(&p, sw, 1.5f, b) == NM_EMIT_OK && !std::memcmp(a, b, 64),
                  "A7XX texture route");
            CHECK(nm_chip_pack_texture_descriptor(chip, &p, a) == NM_EMIT_OK &&
                  nm_a740_pack_texture_descriptor(&p, b) == NM_EMIT_OK && !std::memcmp(a, b, 64), "A7XX texture route 2");
            NmA740SamplerDescParams sp{};
            sp.min_filter = sp.mag_filter = NM_A740_FILTER_LINEAR; sp.mip_filter = NM_A740_MIP_LINEAR;
            sp.max_anisotropy = 4; sp.addr_s = NM_A740_ADDR_CLAMP_TO_BORDER; sp.border_color = NM_A740_BORDER_OPAQUE_WHITE;
            sp.lod_max_clamp = 8.0f;
            CHECK(nm_chip_pack_sampler_descriptor(chip, &sp, a) == NM_EMIT_OK &&
                  nm_a740_pack_sampler_descriptor(&sp, b) == NM_EMIT_OK && !std::memcmp(a, b, 64), "A7XX sampler route");
            CHECK(nm_chip_pack_ubo_descriptor(chip, 0x1'0020'0010ULL, 4096, a) == NM_EMIT_OK &&
                  nm_a740_pack_ubo_descriptor(0x1'0020'0010ULL, 4096, b) == NM_EMIT_OK && !std::memcmp(a, b, 64),
                  "A7XX ubo route");
            CHECK(nm_chip_pack_buffer_descriptor(chip, 0x1'0030'0004ULL, 1001, a) == NM_EMIT_OK &&
                  nm_a740_pack_buffer_descriptor(0x1'0030'0004ULL, 1001, b) == NM_EMIT_OK && !std::memcmp(a, b, 64),
                  "A7XX buffer route");
        }
        CHECK(nm_chip_is_gen8(NM_ADRENO840_CHIP_ID) && nm_chip_is_gen8(NM_ADRENO830_CHIP_ID) &&
              nm_chip_is_gen8(NM_ADRENO830_CHIP_ID_KGSL) && !nm_chip_is_gen8(0x44050a21u) &&
              !nm_chip_is_gen8(0x44050a01u), "gen8 id set");
    }

    // ---- 2. A8XX textures: translated A740 descriptor vs the pm4-a830 packer ----
    const uint8_t swz_bgr1[4] = {NM_A740_SWIZ_BLUE, NM_A740_SWIZ_GREEN, NM_A740_SWIZ_RED, NM_A740_SWIZ_ONE};
    const uint8_t swz_r001[4] = {NM_A740_SWIZ_RED, NM_A740_SWIZ_ZERO, NM_A740_SWIZ_ZERO, NM_A740_SWIZ_ONE};
    std::vector<Case> cases;
    auto add = [&](const char *n, NmA740TextureDescParams p, const uint8_t *s = nullptr, float lod = 0.0f,
                   int mlo = -1) {
        Case k{};
        k.name = n; k.p = p; k.swz = s; k.min_lod = lod; k.mesa_min_line_offset = mlo;
        cases.push_back(k);
    };
    add("linear BGRA8 640x480", tex2d(NM_FMT_BGRA8_UNORM, 640, 480, 4, 0x1'2000'0000ULL));
    add("linear RGBA8 sRGB swizzled, min_lod 2.5", tex2d(NM_FMT_RGBA8_UNORM_SRGB, 33, 17, 4, 0x1'2000'1000ULL), swz_bgr1, 2.5f);
    add("linear R8 (default .w=1)", tex2d(NM_FMT_R8_UNORM, 100, 7, 1, 0x1'2000'2000ULL));
    add("linear R8 r001", tex2d(NM_FMT_R8_UNORM, 100, 7, 1, 0x1'2000'2000ULL), swz_r001);
    add("linear RG16F", tex2d(NM_FMT_RG16_FLOAT, 64, 64, 4, 0x1'2000'4000ULL));
    add("linear RGBA32F", tex2d(NM_FMT_RGBA32_FLOAT, 16, 16, 16, 0x1'2000'8000ULL));
    add("linear RGB10A2", tex2d(NM_FMT_RGB10A2_UNORM, 128, 2, 4, 0x1'2001'0000ULL));
    {
        NmA740TextureDescParams p = tex2d(NM_FMT_RGBA16_FLOAT, 64, 32, 8, 0x1'2002'0000ULL);
        p.tex_type = NM_A740_TEX_2D_ARRAY; p.depth_or_layers = 6; p.array_pitch_bytes = 64u * 8u * 32u;
        add("linear RGBA16F 2D array x6", p);
        p.tex_type = NM_A740_TEX_CUBE;
        add("linear RGBA16F cube", p);
    }
    {
        NmA740TextureDescParams p = tex2d(NM_FMT_BGRA8_UNORM, 256, 256, 4, 0x1'2010'0000ULL);
        tiled(p, 1);
        add("TILE6_3 BGRA8 256x256", p);
        NmA740TextureDescParams d = tex2d(NM_FMT_DEPTH32_FLOAT, 64, 64, 4, 0x1'2020'0000ULL);
        tiled(d, 1);
        add("TILE6_3 D32F 64x64 (TILE_ALL)", d);
        // (d) TILE6_3 MIN_LINE_OFFSET = fdl6_tile_alignment pitchalign (cpp * samples shift; 2 for 16-bit,
        //     1 for 8-bit / R8G8; Mesa fd6_layout.c) - the A830 packer uses its UBWC 5 block pitch instead.
        NmA740TextureDescParams d16 = tex2d(NM_FMT_DEPTH16_UNORM, 40, 30, 2, 0x1'2030'0000ULL);
        tiled(d16, 1);
        add("TILE6_3 D16 40x30", d16, nullptr, 0.0f, 2);
        NmA740TextureDescParams ms = tex2d(NM_FMT_BGRA8_UNORM, 64, 64, 4, 0x1'2040'0000ULL);
        ms.sample_count = 4; ms.tex_type = NM_A740_TEX_2D_MS;
        tiled(ms, 1);
        add("TILE6_3 BGRA8 4x MSAA", ms, nullptr, 0.0f, 4);
        NmA740TextureDescParams r8 = tex2d(NM_FMT_R8_UNORM, 64, 64, 1, 0x1'2050'0000ULL);
        tiled(r8, 1);
        add("TILE6_3 R8 64x64", r8, nullptr, 0.0f, 1);
    }

    int compared = 0;
    for (const Case &k : cases) {
        const NmEmitStatus s8 = nm_chip_pack_texture_descriptor_ex(NM_ADRENO840_CHIP_ID, &k.p, k.swz, k.min_lod, a);
        const NmA830TextureDescParams q = to_a830(k.p);
        const NmEmitStatus s3 = nm_a830_pack_texture_descriptor_ex(&q, k.swz, k.min_lod, b);
        CHECK(s8 == NM_EMIT_OK, "%s: gen8 pack status %d", k.name, (int)s8);
        CHECK(s3 == NM_EMIT_OK, "%s: a830 pack status %d", k.name, (int)s3);
        if (s8 != NM_EMIT_OK || s3 != NM_EMIT_OK) continue;
        ++compared;
        if (k.mesa_min_line_offset >= 0) {
            const uint32_t mlo = (a[6] & A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK) >> A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__SHIFT;
            CHECK(mlo == static_cast<uint32_t>(k.mesa_min_line_offset), "%s: MIN_LINE_OFFSET %u, Mesa %d", k.name, mlo,
                  k.mesa_min_line_offset);
            a[6] &= ~A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK;
            b[6] &= ~A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK;
            if (std::memcmp(a, b, 64) != 0) {
                CHECK(false, "%s: differs from the pm4-a830 packer beyond MIN_LINE_OFFSET", k.name);
                print_words("route", a);
                print_words("a830 ", b);
            }
            a[6] |= A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET(mlo);
        } else if (std::memcmp(a, b, 64) != 0) {
            CHECK(false, "%s: A8XX encoding differs from the pm4-a830 packer", k.name);
            print_words("route", a);
            print_words("a830 ", b);
        }
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }

    // Known differences (Mesa fd6_view.cc CHIP >= A8XX is the reference):
    //  (a) 3D textures: MIN_ARRAY_SLIZE_OFFSET = last mip's slice size (the A830 packer leaves it 0).
    {
        NmA740TextureDescParams p = tex2d(NM_FMT_RGBA8_UNORM, 32, 32, 4, 0x1'3000'0000ULL);
        p.tex_type = NM_A740_TEX_3D; p.depth_or_layers = 8; p.mip_levels = 3; p.array_pitch_bytes = 4096u;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "3D pack");
        CHECK(nm_a740_pack_texture_descriptor(&p, c) == NM_EMIT_OK, "3D a740 pack");
        CHECK(((a[7] & A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET__MASK) >> A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET__SHIFT) ==
                  ((c[3] & A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ__MASK) >> A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ__SHIFT),
              "3D MIN_ARRAY_SLIZE_OFFSET carries MIN_LAYERSZ");
        CHECK(((a[1] & A8XX_TEX_MEMOBJ_1_DEPTH__MASK) >> A8XX_TEX_MEMOBJ_1_DEPTH__SHIFT) == 8u, "3D depth");
        CHECK(((a[1] & A8XX_TEX_MEMOBJ_1_TYPE__MASK) >> A8XX_TEX_MEMOBJ_1_TYPE__SHIFT) == A6XX_TEX_3D, "3D type");
        CHECK(((a[6] & A8XX_TEX_MEMOBJ_6_MIPLVLS__MASK) >> A8XX_TEX_MEMOBJ_6_MIPLVLS__SHIFT) == 2u, "3D mips");
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }
    //  (b) mipmapped linear 2D arrays: the array pitch is the whole mip chain's layer size (fdl6 layout),
    //      the A830 packer uses stride * height.
    {
        NmA740TextureDescParams p = tex2d(NM_FMT_BGRA8_UNORM, 64, 64, 4, 0x1'3100'0000ULL);
        p.tex_type = NM_A740_TEX_2D_ARRAY; p.depth_or_layers = 3; p.mip_levels = 7;
        NmA740LinearMipLayout ml{};
        CHECK(nm_a740_compute_linear_mip_layout(64, 64, NM_FMT_BGRA8_UNORM, 7, 3, &ml) == NM_EMIT_OK, "mip layout");
        p.array_pitch_bytes = ml.layer_size_bytes;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "mip array pack");
        CHECK(((a[7] & A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__MASK) << 12u) == ml.layer_size_bytes,
              "mip array ARRAY_SLICE_OFFSET = layer size %u", ml.layer_size_bytes);
        CHECK(((a[6] & A8XX_TEX_MEMOBJ_6_MIPLVLS__MASK) >> A8XX_TEX_MEMOBJ_6_MIPLVLS__SHIFT) == 6u, "mip array mips");
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }
    //  (c) YCbCr 2-plane: Mesa writes UV_OFFSET 0.25 for a midpoint chroma location (the A830 packer 0.5)
    //      and keeps SAMPLES; everything else matches.
    {
        NmA740TextureDescParams p{};
        p.gpu_va = 0x1'2200'0000ULL; p.plane1_gpu_va = 0x1'2220'0000ULL; p.width = 1920; p.height = 1080;
        p.depth_or_layers = 1; p.stride_bytes = 1920; p.plane1_stride_bytes = 1920; p.mip_levels = 1;
        p.sample_count = 1; p.pixel_format = NM_FMT_YCBCR_420V; p.layout = NM_LAYOUT_LINEAR;
        p.chroma_midpoint_x = 1; p.chroma_midpoint_y = 1; p.tex_type = NM_A740_TEX_2D;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "ycbcr pack");
        const NmA830TextureDescParams q = to_a830(p);
        CHECK(nm_a830_pack_texture_descriptor(&q, b) == NM_EMIT_OK, "ycbcr a830 pack");
        CHECK(a[7] == (A8XX_TEX_MEMOBJ_7_UV_OFFSET_H(0.25f) | A8XX_TEX_MEMOBJ_7_UV_OFFSET_V(0.25f)), "ycbcr uv offset");
        for (int i = 0; i < 16; ++i) {
            if (i == 7) continue;
            if (a[i] != b[i]) {
                CHECK(false, "ycbcr word %d %08x vs a830 %08x", i, a[i], b[i]);
            }
        }
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }

    // ---- typed texture buffer (exact element VA) and BC (A830 packer has no BC formats) ----
    {
        NmA740TextureDescParams p = tex2d(NM_FMT_RGBA8_UNORM, 1000, 1, 4, 0x1'4000'0044ULL);
        p.tex_type = NM_A740_TEX_BUFFER;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "texbuf pack");
        const NmA830TextureDescParams q = to_a830(p);
        CHECK(nm_a830_pack_texture_descriptor(&q, b) == NM_EMIT_OK, "texbuf a830 pack");
        CHECK(!std::memcmp(a, b, 64), "texbuf equals a830");
        if (std::memcmp(a, b, 64)) { print_words("route", a); print_words("a830 ", b); }
        rd_tex.insert(rd_tex.end(), a, a + 16);
        NmA740TextureDescParams bc = tex2d(NM_FMT_BC1_RGBA, 64, 64, 2, 0x1'4100'0000ULL);
        bc.stride_bytes = 128;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &bc, a) == NM_EMIT_OK, "BC1 pack");
        CHECK(nm_a740_pack_texture_descriptor(&bc, c) == NM_EMIT_OK, "BC1 a740 pack");
        CHECK(((a[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) >> A8XX_TEX_MEMOBJ_3_FMT__SHIFT) ==
                  ((c[0] & A6XX_TEX_MEMOBJ_0_FMT__MASK) >> A6XX_TEX_MEMOBJ_0_FMT__SHIFT), "BC1 format");
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }

    // ---- UBWC on gen8 (flag fields of Mesa fd6_view.cc, CHIP >= A8XX); GMEM read patch ----
    {
        const struct { uint16_t fmt; uint32_t w, h; } ub[] = {
            {NM_FMT_BGRA8_UNORM, 256, 256}, {NM_FMT_BGRA8_UNORM, 3392, 2400}, {NM_FMT_RGBA8_UNORM, 1000, 600},
            {NM_FMT_RGBA16_FLOAT, 1024, 768}, {NM_FMT_RGB10A2_UNORM, 640, 360},
        };
        for (const auto &k : ub) {
            NmA740Ubwc4Layout u{};
            if (nm_a740_compute_ubwc4_layout(k.w, k.h, k.fmt, 1, 1, 1, &u) != NM_EMIT_OK) {
                CHECK(false, "UBWC layout fmt %u %ux%u", k.fmt, k.w, k.h);
                continue;
            }
            NmA740TextureDescParams p = tex2d(k.fmt, k.w, k.h, u.cpp, 0x1'5000'0000ULL);
            p.layout = NM_LAYOUT_UBWC_4;
            p.stride_bytes = u.pixel_pitch;
            p.array_pitch_bytes = u.pixel_layer_size;
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "UBWC pack fmt %u", k.fmt);
            const uint64_t base = (static_cast<uint64_t>(a[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) << 32u) | a[0];
            const uint64_t flag_va = (static_cast<uint64_t>((a[5] & A8XX_TEX_MEMOBJ_5_FLAG_HI__MASK) >>
                                                            A8XX_TEX_MEMOBJ_5_FLAG_HI__SHIFT) << 32u) |
                                     (a[4] & A8XX_TEX_MEMOBJ_4_FLAG_LO__MASK);
            CHECK((a[4] & A8XX_TEX_MEMOBJ_4_FLAG) != 0u, "UBWC FLAG fmt %u", k.fmt);
            CHECK((a[4] & A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK) >> A8XX_TEX_MEMOBJ_4_TILE_MODE__SHIFT == TILE6_3,
                  "UBWC TILE6_3 fmt %u", k.fmt);
            CHECK(flag_va == p.gpu_va, "UBWC flag address %llx", static_cast<unsigned long long>(flag_va));
            CHECK(base == p.gpu_va + u.pixel_offset, "UBWC pixel address %llx", static_cast<unsigned long long>(base));
            CHECK(((a[5] & A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__MASK) >> A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__SHIFT) ==
                      (u.flag_pitch >> 6u), "UBWC flag pitch %u", u.flag_pitch);
            CHECK(((a[8] & A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH__MASK) >> A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH__SHIFT) ==
                      (u.flag_layer_size >> 12u), "UBWC flag layer size %u", u.flag_layer_size);
            CHECK(((a[8] & A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW__MASK) >> A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGW__SHIFT) ==
                      u.flag_logw &&
                  ((a[8] & A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH__MASK) >> A8XX_TEX_MEMOBJ_8_FLAG_BUFFER_LOGH__SHIFT) ==
                      u.flag_logh, "UBWC flag logw / logh");
            CHECK((a[6] & A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK) == u.pixel_pitch * 8u, "UBWC line offset");
            // Elden's pm4-a830 packer, an independent A8XX implementation, on the same surface.
            const NmA830TextureDescParams q = to_a830(p);
            CHECK(nm_a830_pack_texture_descriptor(&q, b) == NM_EMIT_OK, "UBWC a830 pack fmt %u", k.fmt);
            // MIN_LINE_OFFSET is Mesa's fdl6 pitchalign (log2 of the bytes per pixel on a UBWC surface); the A830
            // packer has 2 for every format (the known difference of the cases above).
            const uint32_t mlo = (a[6] & A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK) >> A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__SHIFT;
            CHECK((1u << mlo) == u.cpp, "UBWC MIN_LINE_OFFSET %u for %u bytes per pixel", mlo, u.cpp);
            b[6] = (b[6] & ~A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK) | (a[6] & A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK);
            CHECK(!std::memcmp(a, b, 64), "UBWC fmt %u %ux%u equals a830", k.fmt, k.w, k.h);
            if (std::memcmp(a, b, 64)) { print_words("route", a); print_words("a830 ", b); }
            rd_tex.insert(rd_tex.end(), a, a + 16);
        }
        // Two-plane YCbCr stays linear: a UBWC one is refused.
        NmA740TextureDescParams y{};
        y.gpu_va = 0x1'2200'0000ULL; y.plane1_gpu_va = 0x1'2220'0000ULL; y.width = 1920; y.height = 1080;
        y.depth_or_layers = 1; y.stride_bytes = 1920; y.plane1_stride_bytes = 1920; y.mip_levels = 1;
        y.sample_count = 1; y.pixel_format = NM_FMT_YCBCR_420V; y.layout = NM_LAYOUT_UBWC_4; y.tex_type = NM_A740_TEX_2D;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &y, a) != NM_EMIT_OK, "UBWC YCbCr refused");
        NmA740TextureDescParams g = tex2d(NM_FMT_BGRA8_UNORM, 300, 200, 4, NM_ADRENO740_GMEM_BASE + 0x40000u);
        g.stride_bytes = 96u * 4u;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &g, a) == NM_EMIT_OK, "gmem pack");
        nm_a8xx_texture_descriptor_patch_gmem_read(a, 0x40000u, 96u * 4u);
        CHECK(a[0] == 0x40000u && (a[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) == 0u, "gmem raw offset");
        CHECK((a[4] & A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK) == TILE6_2, "gmem TILE6_2");
        CHECK((a[6] & A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK) == 96u * 4u * 8u, "gmem line offset");
        CHECK((a[6] & A8XX_TEX_MEMOBJ_6_MIN_LINE_OFFSET__MASK) == 0u, "gmem min line offset");
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }

    // ---- Batch 1 gen8 formats: D24S8/X24S8, ASTC (LDR/sRGB/HDR), ETC2/EAC, BGR10_XR ----
    // (the pm4-a830 packer has no block-compressed or D24S8 formats; compare route vs a740 fields
    // and the Turnip fd6 hw formats directly, as for BC above.)
    {
        auto fmt8 = [](const uint32_t d[16]) -> uint32_t {
            return (d[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) >> A8XX_TEX_MEMOBJ_3_FMT__SHIFT;
        };
        // Depth24Stencil8: packed plane descriptor + X24 stencil-aspect view swizzle.
        {
            NmA740TextureDescParams p = tex2d(NM_FMT_DEPTH24_STENCIL8, 256, 256, 4, 0x1'6000'0000ULL);
            tiled(p, 1);
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "D24S8 pack");
            CHECK(fmt8(a) == static_cast<uint32_t>(FMT6_Z24_UNORM_S8_UINT), "D24S8 hw fmt %u", fmt8(a));
            rd_tex.insert(rd_tex.end(), a, a + 16);
            NmA740TextureDescParams v = tex2d(NM_FMT_X24S8_UINT, 256, 256, 4, 0x1'6100'0000ULL);
            tiled(v, 1);
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &v, a) == NM_EMIT_OK, "X24S8 view pack");
            CHECK(fmt8(a) == static_cast<uint32_t>(FMT6_Z24_UINT_S8_UINT), "X24S8 hw fmt %u", fmt8(a));
            const uint32_t sx = (a[3] & A8XX_TEX_MEMOBJ_3_SWIZ_X__MASK) >> A8XX_TEX_MEMOBJ_3_SWIZ_X__SHIFT;
            const uint32_t sy = (a[3] & A8XX_TEX_MEMOBJ_3_SWIZ_Y__MASK) >> A8XX_TEX_MEMOBJ_3_SWIZ_Y__SHIFT;
            CHECK(sx == static_cast<uint32_t>(A8XX_SWIZ_Y) && sy == static_cast<uint32_t>(A8XX_SWIZ_ZERO),
                  "X24S8 swizzle (Y,0): %u,%u", sx, sy);
            rd_tex.insert(rd_tex.end(), a, a + 16);
        }
        // UBWC eligibility gates for the depth formats (NM_A840_UBWC_DEPTH scope).
        {
            NmA740Ubwc4Layout u{};
            CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_DEPTH32_FLOAT, 1, 1, 1, &u) == NM_EMIT_OK,
                  "D32F UBWC layout");
            CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_DEPTH16_UNORM, 1, 1, 1, &u) == NM_EMIT_OK,
                  "D16 UBWC layout");
            CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_DEPTH24_STENCIL8, 1, 1, 1, &u) != NM_EMIT_OK,
                  "D24S8 stays non-UBWC in Batch 1");
            CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_DEPTH32_FLOAT_STENCIL8, 1, 1, 1, &u) != NM_EMIT_OK,
                  "D32FS8 never UBWC");
            NmA740Tiled63Layout t{};
            CHECK(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_DEPTH24_STENCIL8, 1, 1, &t) == NM_EMIT_OK &&
                      t.cpp == 4u,
                  "D24S8 tiled63 cpp");
        }
        // ASTC: all 14 block sizes x LDR, plus one sRGB (SRGB bit) and one HDR case.
        {
            const struct { uint16_t fmt; uint32_t bw, bh; enum a6xx_format hw; } astc[] = {
                {NM_FMT_ASTC_4x4_LDR, 4, 4, FMT6_ASTC_4x4},     {NM_FMT_ASTC_5x4_LDR, 5, 4, FMT6_ASTC_5x4},
                {NM_FMT_ASTC_5x5_LDR, 5, 5, FMT6_ASTC_5x5},     {NM_FMT_ASTC_6x5_LDR, 6, 5, FMT6_ASTC_6x5},
                {NM_FMT_ASTC_6x6_LDR, 6, 6, FMT6_ASTC_6x6},     {NM_FMT_ASTC_8x5_LDR, 8, 5, FMT6_ASTC_8x5},
                {NM_FMT_ASTC_8x6_LDR, 8, 6, FMT6_ASTC_8x6},     {NM_FMT_ASTC_8x8_LDR, 8, 8, FMT6_ASTC_8x8},
                {NM_FMT_ASTC_10x5_LDR, 10, 5, FMT6_ASTC_10x5},  {NM_FMT_ASTC_10x6_LDR, 10, 6, FMT6_ASTC_10x6},
                {NM_FMT_ASTC_10x8_LDR, 10, 8, FMT6_ASTC_10x8},  {NM_FMT_ASTC_10x10_LDR, 10, 10, FMT6_ASTC_10x10},
                {NM_FMT_ASTC_12x10_LDR, 12, 10, FMT6_ASTC_12x10}, {NM_FMT_ASTC_12x12_LDR, 12, 12, FMT6_ASTC_12x12},
            };
            for (const auto &k : astc) {
                NmA740TextureDescParams p = tex2d(k.fmt, 64, 64, 4, 0x1'6200'0000ULL);
                p.stride_bytes = (((64u + k.bw - 1u) / k.bw) * 16u + 63u) & ~63u;
                CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK,
                      "ASTC %ux%u pack", k.bw, k.bh);
                CHECK(fmt8(a) == static_cast<uint32_t>(k.hw), "ASTC %ux%u hw fmt %u", k.bw, k.bh, fmt8(a));
                CHECK((a[4] & A8XX_TEX_MEMOBJ_4_SRGB) == 0u, "ASTC LDR %ux%u not sRGB", k.bw, k.bh);
                rd_tex.insert(rd_tex.end(), a, a + 16);
            }
            NmA740TextureDescParams p = tex2d(NM_FMT_ASTC_12x12_SRGB, 64, 64, 4, 0x1'6300'0000ULL);
            p.stride_bytes = (((64u + 11u) / 12u) * 16u + 63u) & ~63u;
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "ASTC sRGB pack");
            CHECK(fmt8(a) == static_cast<uint32_t>(FMT6_ASTC_12x12) && (a[4] & A8XX_TEX_MEMOBJ_4_SRGB) != 0u,
                  "ASTC sRGB fmt+bit");
            rd_tex.insert(rd_tex.end(), a, a + 16);
            p = tex2d(NM_FMT_ASTC_4x4_HDR, 64, 64, 4, 0x1'6400'0000ULL);
            p.stride_bytes = (((64u + 3u) / 4u) * 16u + 63u) & ~63u;
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "ASTC HDR pack");
            CHECK(fmt8(a) == static_cast<uint32_t>(FMT6_ASTC_4x4) && (a[4] & A8XX_TEX_MEMOBJ_4_SRGB) == 0u,
                  "ASTC HDR fmt, no sRGB bit");
            rd_tex.insert(rd_tex.end(), a, a + 16);
        }
        // ETC2 / EAC: all ten formats.
        {
            const struct { uint16_t fmt; uint32_t bpb; enum a6xx_format hw; bool srgb; } etc[] = {
                {NM_FMT_EAC_R11_UNORM, 8, FMT6_ETC2_R11_UNORM, false},
                {NM_FMT_EAC_R11_SNORM, 8, FMT6_ETC2_R11_SNORM, false},
                {NM_FMT_ETC2_RGB8, 8, FMT6_ETC2_RGB8, false},
                {NM_FMT_ETC2_RGB8_SRGB, 8, FMT6_ETC2_RGB8, true},
                {NM_FMT_ETC2_RGB8A1, 8, FMT6_ETC2_RGB8A1, false},
                {NM_FMT_ETC2_RGB8A1_SRGB, 8, FMT6_ETC2_RGB8A1, true},
                {NM_FMT_EAC_RG11_UNORM, 16, FMT6_ETC2_RG11_UNORM, false},
                {NM_FMT_EAC_RG11_SNORM, 16, FMT6_ETC2_RG11_SNORM, false},
                {NM_FMT_EAC_RGBA8, 16, FMT6_ETC2_RGBA8, false},
                {NM_FMT_EAC_RGBA8_SRGB, 16, FMT6_ETC2_RGBA8, true},
            };
            for (const auto &k : etc) {
                NmA740TextureDescParams p = tex2d(k.fmt, 64, 64, 4, 0x1'6500'0000ULL);
                p.stride_bytes = (((64u + 3u) / 4u) * k.bpb + 63u) & ~63u;
                CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK,
                      "ETC2 fmt %u pack", k.fmt);
                CHECK(fmt8(a) == static_cast<uint32_t>(k.hw), "ETC2 fmt %u hw %u", k.fmt, fmt8(a));
                CHECK(((a[4] & A8XX_TEX_MEMOBJ_4_SRGB) != 0u) == k.srgb, "ETC2 fmt %u srgb bit", k.fmt);
                rd_tex.insert(rd_tex.end(), a, a + 16);
            }
        }
        // BGR10_XR: same hw format/swap as BGR10A2, sRGB variant sets the SRGB bit.
        {
            NmA740TextureDescParams p = tex2d(NM_FMT_BGR10_XR_UNORM, 128, 64, 4, 0x1'6600'0000ULL);
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "BGR10_XR pack");
            CHECK(fmt8(a) == static_cast<uint32_t>(FMT6_10_10_10_2_UNORM), "BGR10_XR hw fmt %u", fmt8(a));
            CHECK(((a[3] & A8XX_TEX_MEMOBJ_3_SWAP__MASK) >> A8XX_TEX_MEMOBJ_3_SWAP__SHIFT) ==
                      static_cast<uint32_t>(WXYZ),
                  "BGR10_XR swap WXYZ");
            rd_tex.insert(rd_tex.end(), a, a + 16);
            p = tex2d(NM_FMT_BGR10_XR_SRGB, 128, 64, 4, 0x1'6700'0000ULL);
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "BGR10_XR sRGB pack");
            CHECK(fmt8(a) == static_cast<uint32_t>(FMT6_10_10_10_2_UNORM) &&
                      (a[4] & A8XX_TEX_MEMOBJ_4_SRGB) != 0u,
                  "BGR10_XR sRGB fmt+bit");
            rd_tex.insert(rd_tex.end(), a, a + 16);
        }
        if (!g_fail) {
            std::printf("PASS: batch1 D24S8/X24S8 + ASTC LDR/sRGB/HDR + ETC2/EAC + BGR10_XR descriptors (gen8 route)\n");
        }
    }

    // ---- Batch 2 (iceland NMF2): 8x MSAA ----
    {
        NmA740Ubwc4Layout u{};
        // 8x MSAA layouts (NM_A840_MSAA8): Mesa fd6_layout.c blocksize table at cpp 32 / the
        // <=2cpp@8 special case {4,2}; 128bpp formats stay unsupported at the layout layer.
        CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_BGRA8_UNORM, 8, 1, 1, &u) == NM_EMIT_OK &&
                  u.cpp == 32u && u.block_width == 4u && u.block_height == 2u && u.pixel_pitch == 8192u &&
                  u.pixel_layer_size == 2097152u && u.flag_layer_size == 8192u &&
                  u.flag_pitch_reg_val == 0x00008001u,
              "UBWC 8x BGRA8 cpp=%u bw=%u bh=%u pitch=%u pix=%u flag=%u reg=%x", u.cpp, u.block_width,
              u.block_height, u.pixel_pitch, u.pixel_layer_size, u.flag_layer_size, u.flag_pitch_reg_val);
        CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_RG8_UNORM, 8, 1, 1, &u) == NM_EMIT_OK &&
                  u.cpp == 16u && u.block_width == 4u && u.block_height == 2u && u.pixel_pitch == 4096u &&
                  u.total_bo_bytes == 1056768u,
              "UBWC 8x RG8 bw=%u bh=%u pitch=%u total=%llu", u.block_width, u.block_height, u.pixel_pitch,
              static_cast<unsigned long long>(u.total_bo_bytes));
        CHECK(nm_a740_compute_ubwc4_layout(256, 256, NM_FMT_RGBA16_FLOAT, 8, 1, 1, &u) != NM_EMIT_OK,
              "UBWC 8x RGBA16F (cpp 64) unsupported");
        NmA740Tiled63Layout t{};
        CHECK(nm_a740_compute_tiled63_layout(256, 256, NM_FMT_BGRA8_UNORM, 8, 1, &t) == NM_EMIT_OK &&
                  t.cpp == 32u,
              "tiled63 8x BGRA8 cpp=%u", t.cpp);
        // An 8x descriptor packs MSAA_EIGHT in the SAMPLES field on the gen8 route.
        {
            NmA740TextureDescParams p = tex2d(NM_FMT_BGRA8_UNORM, 256, 256, 32, 0x1'6900'0000ULL);
            p.sample_count = 8;
            tiled(p, 1);
            CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "MSAA8 pack");
            CHECK(((a[2] & A8XX_TEX_MEMOBJ_2_SAMPLES__MASK) >> A8XX_TEX_MEMOBJ_2_SAMPLES__SHIFT) ==
                      static_cast<uint32_t>(MSAA_EIGHT),
                  "MSAA8 samples field %u",
                  (a[2] & A8XX_TEX_MEMOBJ_2_SAMPLES__MASK) >> A8XX_TEX_MEMOBJ_2_SAMPLES__SHIFT);
            rd_tex.insert(rd_tex.end(), a, a + 16);
        }
        if (!g_fail) {
            std::printf("PASS: batch2 8x MSAA layouts/descriptor (gen8 route)\n");
        }
    }

    // ---- Batch 3 (iceland NMF3): P010 (extended 10-bit YUV) + custom border colour ----
    {
        // P010 two-plane descriptor on the gen8 route: FMT6_P010 with the plane-1 (RG16) base
        // and pitch carried into the A8XX words (the IOSurface 'x420'/'xf20' path).
        NmA740TextureDescParams p{};
        p.gpu_va = 0x1'7000'0000ULL; p.plane1_gpu_va = 0x1'7100'0000ULL; p.width = 1920; p.height = 1080;
        p.depth_or_layers = 1; p.stride_bytes = 3840; p.plane1_stride_bytes = 3840; p.mip_levels = 1;
        p.sample_count = 1; p.pixel_format = NM_FMT_YCBCR_P010; p.layout = NM_LAYOUT_LINEAR;
        p.chroma_midpoint_x = 1; p.chroma_midpoint_y = 1; p.tex_type = NM_A740_TEX_2D;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "P010 pack");
        CHECK(((a[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) >> A8XX_TEX_MEMOBJ_3_FMT__SHIFT) ==
                  static_cast<uint32_t>(FMT6_P010),
              "P010 hw fmt");
        CHECK((a[4] & A8XX_TEX_MEMOBJ_4_BASE_U_LO__MASK) ==
                  static_cast<uint32_t>(p.plane1_gpu_va & 0xFFFFFFFFULL),
              "P010 plane1 base lo");
        CHECK(((a[9] & A8XX_TEX_MEMOBJ_9_UV_PITCH__MASK) >> A8XX_TEX_MEMOBJ_9_UV_PITCH__SHIFT) ==
                  (p.plane1_stride_bytes >> 6u),
              "P010 UV pitch");
        rd_tex.insert(rd_tex.end(), a, a + 16);
        // 420F is the same two-plane shape as 420V (full range differs only in colour semantics).
        p.pixel_format = NM_FMT_YCBCR_420F; p.stride_bytes = 1920; p.plane1_stride_bytes = 1920;
        CHECK(nm_chip_pack_texture_descriptor(NM_ADRENO840_CHIP_ID, &p, a) == NM_EMIT_OK, "420F pack");
        CHECK(((a[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) >> A8XX_TEX_MEMOBJ_3_FMT__SHIFT) ==
                  static_cast<uint32_t>(FMT6_R8_G8B8_2PLANE_420_UNORM),
              "420F hw fmt");
        rd_tex.insert(rd_tex.end(), a, a + 16);

        // Custom border colour: gen8 writes BCOLOR = slot + 6 with the fast path off; without
        // border_custom the word is the fast colour exactly as before.
        NmA740SamplerDescParams sp{};
        sp.min_filter = sp.mag_filter = NM_A740_FILTER_LINEAR; sp.mip_filter = NM_A740_MIP_LINEAR;
        sp.max_anisotropy = 1; sp.addr_s = NM_A740_ADDR_CLAMP_TO_BORDER;
        sp.border_color = NM_A740_BORDER_OPAQUE_WHITE; sp.lod_max_clamp = 8.0f;
        CHECK(nm_chip_pack_sampler_descriptor(NM_ADRENO840_CHIP_ID, &sp, a) == NM_EMIT_OK, "border builtin pack");
        CHECK((a[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOREN) != 0u, "border builtin fast on");
        const uint32_t builtin_word2 = a[2];
        sp.border_custom = 1u; sp.border_index = 3u;
        sp.border_rgba[0] = 1.0f; sp.border_rgba[1] = 0.5f; sp.border_rgba[2] = 0.25f; sp.border_rgba[3] = 1.0f;
        CHECK(nm_chip_pack_sampler_descriptor(NM_ADRENO840_CHIP_ID, &sp, a) == NM_EMIT_OK, "border custom pack");
        CHECK(((a[2] & A8XX_TEX_SAMP_2_BCOLOR__MASK) >> A8XX_TEX_SAMP_2_BCOLOR__SHIFT) == 9u,
              "border BCOLOR slot+6: %u",
              (a[2] & A8XX_TEX_SAMP_2_BCOLOR__MASK) >> A8XX_TEX_SAMP_2_BCOLOR__SHIFT);
        CHECK((a[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOREN) == 0u, "border custom fast off");
        rd_samp.insert(rd_samp.end(), a, a + 4);
        // A7XX ignores the custom fields: identical words with and without them.
        uint32_t a7a[16], a7b[16];
        CHECK(nm_chip_pack_sampler_descriptor(NM_ADRENO740_CHIP_ID, &sp, a7a) == NM_EMIT_OK, "border a7xx pack");
        sp.border_custom = 0u;
        CHECK(nm_chip_pack_sampler_descriptor(NM_ADRENO740_CHIP_ID, &sp, a7b) == NM_EMIT_OK, "border a7xx pack2");
        CHECK(!std::memcmp(a7a, a7b, 64), "border a7xx ignores custom fields");
        (void)builtin_word2;
        // Border entry packing (Turnip bcolor_entry): fp32 verbatim, ui8 and fp16 spot checks.
        uint32_t entry[32];
        const float rgba[4] = {1.0f, 0.5f, 0.25f, 1.0f};
        CHECK(nm_a8xx_pack_border_color_entry(rgba, entry) == NM_EMIT_OK, "border entry pack");
        CHECK(entry[0] == 0x3F800000u && entry[1] == 0x3F000000u && entry[2] == 0x3E800000u &&
                  entry[3] == 0x3F800000u,
              "border entry fp32");
        CHECK(entry[12] == 0xFF4080FFu, "border entry ui8 %08x", entry[12]);
        CHECK(entry[8] == 0x38003C00u, "border entry fp16 %08x", entry[8]);
        CHECK(entry[14] == 0x500803FFu, "border entry rgb10a2 %08x", entry[14]);
        CHECK(entry[15] == 0x00FFFFFFu, "border entry z24 %08x", entry[15]);
        if (!g_fail) {
            std::printf("PASS: batch3 P010/420F descriptors + custom border colour (gen8 route)\n");
        }
    }

    // ---- 3. samplers / UBO / SSBO are the pm4-a830 packers ----
    {
        NmA740SamplerDescParams sp{};
        sp.min_filter = sp.mag_filter = NM_A740_FILTER_LINEAR; sp.mip_filter = NM_A740_MIP_LINEAR;
        sp.max_anisotropy = 8; sp.addr_s = NM_A740_ADDR_REPEAT; sp.addr_t = NM_A740_ADDR_MIRROR_REPEAT;
        sp.addr_r = NM_A740_ADDR_CLAMP_TO_BORDER; sp.border_color = NM_A740_BORDER_OPAQUE_WHITE;
        sp.compare_enable = 1; sp.compare_func = NM_COMPARE_LESS_EQUAL; sp.lod_min_clamp = 0.5f;
        sp.lod_max_clamp = 9.0f; sp.lod_bias = -1.25f;
        NmA830SamplerDescParams sq{};
        std::memcpy(&sq, &sp, sizeof(sq));
        static_assert(sizeof(NmA830SamplerDescParams) == sizeof(NmA740SamplerDescParams), "sampler params");
        CHECK(nm_chip_pack_sampler_descriptor(NM_ADRENO840_CHIP_ID, &sp, a) == NM_EMIT_OK &&
              nm_a830_pack_sampler_descriptor(&sq, b) == NM_EMIT_OK && !std::memcmp(a, b, 64), "gen8 sampler");
        CHECK((a[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOREN) != 0u &&
              ((a[2] & A8XX_TEX_SAMP_2_FASTBORDERCOLOR__MASK) >> A8XX_TEX_SAMP_2_FASTBORDERCOLOR__SHIFT) ==
                  A6XX_BORDER_COLOR_1_1_1_1, "gen8 fast border colour (opaque white)");
        rd_samp.insert(rd_samp.end(), a, a + 4);
        sp.mip_filter = NM_A740_MIP_NONE; sp.border_color = NM_A740_BORDER_OPAQUE_BLACK; sp.max_anisotropy = 1;
        CHECK(nm_chip_pack_sampler_descriptor(NM_ADRENO840_CHIP_ID, &sp, a) == NM_EMIT_OK, "gen8 sampler 2");
        rd_samp.insert(rd_samp.end(), a, a + 4);
        CHECK(nm_chip_pack_ubo_descriptor(NM_ADRENO840_CHIP_ID, 0x1'0020'0010ULL, 4096, a) == NM_EMIT_OK &&
              nm_a830_pack_ubo_descriptor(0x1'0020'0010ULL, 4096, b) == NM_EMIT_OK && !std::memcmp(a, b, 64), "gen8 ubo");
        CHECK(nm_chip_pack_buffer_descriptor(NM_ADRENO840_CHIP_ID, 0x1'0030'0004ULL, 1001, a) == NM_EMIT_OK &&
              nm_a830_pack_buffer_descriptor(0x1'0030'0004ULL, 1001, b) == NM_EMIT_OK && !std::memcmp(a, b, 64),
              "gen8 buffer");
        rd_tex.insert(rd_tex.end(), a, a + 16);
    }

    // ---- 4. .rd for cffdump ----
    std::vector<uint32_t> ib;
    load_state6(ib, ST6_SHADER, rd_samp, static_cast<uint32_t>(rd_samp.size() / 4u));
    load_state6(ib, ST6_CONSTANTS, rd_tex, static_cast<uint32_t>(rd_tex.size() / 16u));
    ib.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(CP_NOP), 0));
    std::vector<uint8_t> rd;
    const uint64_t chip = NM_ADRENO840_CHIP_ID;
    sec(rd, 14, &chip, sizeof(chip));
    const char tag[] = "NativeMetal-a8xx-descriptor-route";
    sec(rd, 2, tag, sizeof(tag));
    const uint64_t va = 0x1'0500'0000ULL;
    const uint32_t bytes = static_cast<uint32_t>(ib.size() * 4u);
    const uint32_t ga[3] = {static_cast<uint32_t>(va), bytes, static_cast<uint32_t>(va >> 32)};
    sec(rd, 3, ga, sizeof(ga));
    sec(rd, 12, ib.data(), bytes);
    const uint32_t cs[3] = {static_cast<uint32_t>(va), static_cast<uint32_t>(ib.size()), static_cast<uint32_t>(va >> 32)};
    sec(rd, 6, cs, sizeof(cs));
    FILE *fp = std::fopen(argv[1], "wb");
    CHECK(fp != nullptr, "open out");
    if (fp) {
        CHECK(std::fwrite(rd.data(), 1, rd.size(), fp) == rd.size(), "write");
        std::fclose(fp);
    }
    if (g_fail) {
        std::fprintf(stderr, "a8xx_desc_route_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: A7XX routing identical; %d A8XX textures equal the pm4-a830 packer; 3D / mip array / YCbCr / "
                "texbuf / BC / GMEM / UBWC checks; %zu texture + %zu sampler descriptors -> %s\n",
                compared, rd_tex.size() / 16u, rd_samp.size() / 4u, argv[1]);
    return 0;
}
