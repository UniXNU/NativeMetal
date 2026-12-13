// SPDX-License-Identifier: MIT
// WSNM 0015: host test of render-pipeline register limits on the live A840 route (and the A740 instance).
//
// A fragment shader with deep flow control gets SP_PS_CNTL_0.BRANCHSTACK = 64 from ir3 (align(MIN2(bs, 64), 2),
// Mesa ir3_shader_branchstack_hw); the field is 7 bits. The emitter used to refuse anything above 63, so every
// command buffer that bound such a pipeline failed with NM_EMIT_ERR_INVALID_ARGUMENT (-1): in a sysmem pass on the
// bind itself, in a GMEM pass while the pass body was recorded (logged on BEGIN_PASS). The pipeline below has the
// shape of the one seen on the device (VS 20 / FS 100 const vec4s, FS 48 full regs, 7 VS outputs, 22 varying
// components, stride 27, half-precision MRT0, fragcoord xy), in passes shaped like the failing ones (3392x2400
// sysmem LOAD and 3392x219 GMEM CLEAR, BGRA8 linear, stride 13568).
//
// Checks, for the A8XX instance (chip 0x44050a31) and the A7XX instance (0x43050a01), live config:
//   1. branchstack 64: sysmem and GMEM batches emit, and the pipeline draw state (SDS) compiles;
//   2. branchstack 66: refused with -1, and take_last_failure names the check, its value and limit
//      ("sysmem_3d.cpp:N,fs_branchstack=66>64") and the BIND command index, also in the GMEM pass
//      (where the outer loop stands on BEGIN_PASS).
//
// usage: a8xx_pipe_limits_test

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a8xx/pm4_a8xx_cabi.h"

// Defined by the A7XX instance (emitter.cpp); pm4_a740_cabi.h does not declare it.
extern "C" const char *nm_pm4_a740_last_error_detail(void);

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

constexpr uint64_t kAsGen = 7;
constexpr uint32_t kW = 3392, kH = 2400, kStride = kW * 4u;

NmResourceDescriptor make_res(uint64_t id, uint16_t kind, uint64_t va, uint64_t size, uint16_t fmt = NM_FMT_NONE,
                              uint32_t w = 0, uint32_t h = 0, uint32_t stride = 0) {
    NmResourceDescriptor d{};
    d.token.id = id;
    d.token.generation = 1;
    d.token.kind = kind;
    d.gpu_addr.va = va;
    d.gpu_addr.address_space_generation = kAsGen;
    d.gpu_addr.size_bytes = size;
    d.gpu_addr.align_bytes = 4096;
    d.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    d.visibility.cpu_access_mask = 3;
    d.visibility.gpu_access_mask = 3;
    d.layout = NM_LAYOUT_LINEAR;
    d.pixel_format = fmt;
    d.width = w;
    d.height = h;
    d.stride_bytes = stride;
    return d;
}

std::vector<uint8_t> build_batch(const std::vector<NmCommandRecord> &cmds, const std::vector<NmResourceDescriptor> &ress,
                                 const std::vector<NmRelocEntry> &rels, const std::vector<uint8_t> &payload) {
    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = kAsGen;
    hdr.batch_id = 15;
    hdr.command_count = static_cast<uint32_t>(cmds.size());
    hdr.resource_count = static_cast<uint32_t>(ress.size());
    hdr.reloc_count = static_cast<uint32_t>(rels.size());
    uint32_t off = sizeof(NmCommandBatchHeader);
    hdr.commands_offset = off;
    hdr.commands_bytes = hdr.command_count * static_cast<uint32_t>(sizeof(NmCommandRecord));
    off += hdr.commands_bytes;
    hdr.resources_offset = off;
    hdr.resources_bytes = hdr.resource_count * static_cast<uint32_t>(sizeof(NmResourceDescriptor));
    off += hdr.resources_bytes;
    hdr.relocs_offset = off;
    hdr.relocs_bytes = hdr.reloc_count * static_cast<uint32_t>(sizeof(NmRelocEntry));
    off += hdr.relocs_bytes;
    hdr.fences_offset = off;
    hdr.fences_bytes = 0;
    hdr.payload_offset = off;
    hdr.payload_bytes = static_cast<uint32_t>(payload.size());
    off += hdr.payload_bytes;
    hdr.total_bytes = off;
    std::vector<uint8_t> out(off, 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
    if (!rels.empty()) std::memcpy(out.data() + hdr.relocs_offset, rels.data(), hdr.relocs_bytes);
    if (!payload.empty()) std::memcpy(out.data() + hdr.payload_offset, payload.data(), hdr.payload_bytes);
    const uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}

struct Pipe {
    NmRenderPipelinePayload pl{};
    NmRenderPipelineMrtExtPayload mrt{};
    NmRenderPipelineLinkageExtPayload link{};
    NmRenderPipelineExt2Payload ext2{};
};

// The device pipeline's shape (host compile of the pair with NativeMetal's flags; see the file comment).
Pipe deep_fs_pipe(uint64_t vs_va, uint64_t fs_va, uint32_t fs_branchstack) {
    Pipe p;
    auto &pl = p.pl;
    pl.vs_va = vs_va;
    pl.vs_constlen_vec4s = 20;
    pl.vs_instrlen = 19;
    pl.vs_full_regs = 15;
    pl.vs_branchstack = 2;
    pl.fs_va = fs_va;
    pl.fs_constlen_vec4s = 100;
    pl.fs_instrlen = 2618;
    pl.fs_full_regs = 48;
    pl.fs_branchstack = fs_branchstack;
    pl.vpc_stride = 27;
    pl.pos_loc = 22;
    pl.psize_loc = 26;
    pl.num_nonpos_var = 22;
    pl.vs_out_count = 7;
    pl.vfd_vertex_regid = 0;
    pl.vfd_instance_regid = 0xFC;
    pl.ps_ij_persp_pixel_regid = 0;
    const uint32_t out_reg[4] = {0x03240322u, 0x03330331u, 0x0f2d0f35u, 0x00000104u};
    const uint32_t vpc_dst[2] = {0x0c080400u, 0x001a1610u};
    for (int i = 0; i < 4; ++i) pl.vs_out_reg[i] = out_reg[i];
    pl.vs_vpc_dst[0] = vpc_dst[0];
    pl.vs_vpc_dst[1] = vpc_dst[1];
    pl.cull_mode = NM_CULL_NONE;
    pl.front_facing_cw = 1;
    pl.sample_count = 1;
    pl.color_write_mask = 0xF;
    pl.blend_enable = 1;
    pl.src_rgb_factor = NM_BLEND_ONE;
    pl.dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pl.rgb_blend_op = NM_BLEND_OP_ADD;
    pl.src_alpha_factor = NM_BLEND_ONE;
    pl.dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    pl.alpha_blend_op = NM_BLEND_OP_ADD;
    pl.mrt0_format = NM_FMT_BGRA8_UNORM;
    pl.ps_output_regid = 0x21;
    pl.ps_sysval_regs = 6;
    pl.fs_flags = (1u << 2); // half-precision MRT0 output

    p.mrt.mrt_count = 1;
    p.mrt.fs_depth_regid = 0xFC;
    p.mrt.fs_smask_regid = 0xFC;
    for (auto &m : p.mrt.mrts) m.ps_output_regid = 0xFC;
    p.mrt.mrts[0].pixel_format = NM_FMT_BGRA8_UNORM;
    p.mrt.mrts[0].color_write_mask = 0xF;
    p.mrt.mrts[0].blend_enable = 1;
    p.mrt.mrts[0].src_rgb_factor = NM_BLEND_ONE;
    p.mrt.mrts[0].dst_rgb_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    p.mrt.mrts[0].rgb_blend_op = NM_BLEND_OP_ADD;
    p.mrt.mrts[0].src_alpha_factor = NM_BLEND_ONE;
    p.mrt.mrts[0].dst_alpha_factor = NM_BLEND_ONE_MINUS_SRC_ALPHA;
    p.mrt.mrts[0].alpha_blend_op = NM_BLEND_OP_ADD;
    p.mrt.mrts[0].ps_output_regid = 0x21;
    p.mrt.mrts[0].ps_output_half = 1;

    auto &lk = p.link;
    lk.flags = NM_LINK_FLAG_HAS_VARMASK;
    lk.sp_out_reg_count = 4;
    lk.sp_vpc_dst_count = 2;
    lk.layer_loc = lk.viewport_loc = lk.primid_loc = lk.viewid_loc = 255;
    lk.fs_fragcoord_compmask = 0x3;
    lk.fs_face_regid = lk.fs_sample_id_regid = lk.fs_sample_mask_in_regid = 0xFC;
    lk.fs_coord_xy_regid = 0x2;
    lk.fs_coord_zw_regid = 0x4;
    lk.fs_stencilref_regid = 0xFC;
    for (auto &r : lk.fs_ij_regid) r = 0xFC;
    lk.fs_ij_regid[0] = 0;
    for (int i = 0; i < 4; ++i) lk.vs_out_reg[i] = out_reg[i];
    lk.vs_vpc_dst[0] = vpc_dst[0];
    lk.vs_vpc_dst[1] = vpc_dst[1];
    lk.vpc_ps_repl_mode[1] = 0x00000900u; // point coord
    lk.varmask[0] = 0x003f3333u;

    p.ext2.clip_dist_03_loc = 255;
    p.ext2.clip_dist_47_loc = 255;
    p.ext2.ext2_flags = NM_EXT2_FLAG_HAS_PSIZE;
    return p;
}

struct Case {
    const char *name;
    uint32_t mode;      // NmRenderMode
    uint32_t height;
    uint32_t load;      // NmLoadAction
};

// BEGIN_PASS, BIND_RENDER_PIPELINE, SET_VIEWPORT_SCISSOR, DRAW (triangle strip, 4 vertices), END_PASS.
std::vector<uint8_t> make_batch(const Case &k, const Pipe &p, uint32_t *bind_ci) {
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_TEXTURE_2D, 0x0000000110000000ULL, static_cast<uint64_t>(kStride) * kH,
                 NM_FMT_BGRA8_UNORM, kW, kH, kStride),
        make_res(2, NM_RES_SHADER_BINARY, 0x0000000118000000ULL, 4096),
        make_res(3, NM_RES_SHADER_BINARY, 0x0000000118100000ULL, 2618u * 128u),
    };
    std::vector<uint8_t> payload;
    auto push = [&](const void *v, size_t n) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(payload.size());
        payload.resize(off + n);
        std::memcpy(payload.data() + off, v, n);
        return off;
    };
    NmRenderPassBeginPayload rp{};
    rp.render_mode = k.mode;
    rp.color_count = 1;
    rp.sample_count = 1;
    rp.render_width = kW;
    rp.render_height = k.height;
    rp.colors[0].va = ress[0].gpu_addr.va;
    rp.colors[0].size_bytes = ress[0].gpu_addr.size_bytes;
    rp.colors[0].width = kW;
    rp.colors[0].height = kH;
    rp.colors[0].stride_bytes = kStride;
    rp.colors[0].array_pitch_bytes = static_cast<uint64_t>(kStride) * kH;
    rp.colors[0].pixel_format = NM_FMT_BGRA8_UNORM;
    rp.colors[0].layout = NM_LAYOUT_LINEAR;
    rp.colors[0].load_action = k.load;
    rp.colors[0].store_action = NM_STORE_ACTION_STORE;
    const uint32_t rp_off = push(&rp, sizeof(rp));
    const uint32_t pipe_off = push(&p.pl, sizeof(p.pl));
    push(&p.mrt, sizeof(p.mrt));
    push(&p.link, sizeof(p.link));
    push(&p.ext2, sizeof(p.ext2));
    const uint32_t pipe_bytes = static_cast<uint32_t>(payload.size()) - pipe_off;
    NmViewportScissorPayload vp{};
    vp.width = static_cast<float>(kW);
    vp.height = static_cast<float>(k.height);
    vp.zfar = 1.0f;
    vp.scissor_w = kW;
    vp.scissor_h = k.height;
    vp.viewport_count = 1;
    vp.guardband_horz = 511;
    vp.guardband_vert = 511;
    const uint32_t vp_off = push(&vp, sizeof(vp));

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BEGIN_PASS;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 0;
        c.resource_count = 1;
        c.payload_offset = rp_off;
        c.payload_bytes = sizeof(rp);
        c.inline_args[0] = 1;
        c.inline_args[1] = 1;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 2, 0});
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_RENDER_PIPELINE;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.resource_start = 1;
        c.resource_count = 2;
        c.payload_offset = pipe_off;
        c.payload_bytes = pipe_bytes;
        *bind_ci = static_cast<uint32_t>(cmds.size());
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{*bind_ci, 1, 0, ress[1].gpu_addr.va, 4, 0});
        rels.push_back(NmRelocEntry{*bind_ci, 2, 0, ress[2].gpu_addr.va, 4, 0});
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_SET_VIEWPORT_SCISSOR;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.payload_offset = vp_off;
        c.payload_bytes = sizeof(vp);
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DRAW_PRIMITIVES;
        c.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        c.pass_id = 1;
        c.inline_args[0] = NM_PRIM_TRIANGLE_STRIP;
        c.inline_args[1] = 0ULL | (4ULL << 32);
        c.inline_args[2] = 1ULL;
        cmds.push_back(c);
    }
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_END_PASS;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.pass_id = 1;
        c.inline_args[0] = 1;
        cmds.push_back(c);
    }
    return build_batch(cmds, ress, rels, payload);
}

NmPm4EmitConfig live_cfg(uint32_t chip) {
    NmPm4EmitConfig cfg{};
    cfg.max_dwords_per_ib = 1000000u; // rust/native-metal-v2-ffi DESKTOP_MAX_*
    cfg.max_bo_refs_per_ib = 65536u;
    cfg.max_relocs_per_ib = 1048576u;
    cfg.max_segments = 128u;
    cfg.chip_id = chip;
    cfg.flags = NM_PM4_EMIT_FLAG_GMEM_IB2 | NM_PM4_EMIT_FLAG_NO_RELOC_TABLES;
    return cfg;
}

void run_chip(uint32_t chip, bool gen8) {
    auto emit = [&](const std::vector<uint8_t> &b) -> NmEmitStatus {
        const NmPm4EmitConfig cfg = live_cfg(chip);
        NmPm4SegmentedResult r{};
        const NmEmitStatus st = gen8 ? nm_pm4_a8xx_emit_batch_inprocess_borrowed(b.data(), b.size(), kAsGen, &cfg, &r)
                                     : nm_pm4_a740_emit_batch_inprocess_borrowed(b.data(), b.size(), kAsGen, &cfg, &r);
        if (gen8) nm_pm4_a8xx_release_borrowed(); else nm_pm4_a740_release_borrowed();
        return st;
    };
    auto take = [&](std::string *site, uint32_t *ci, uint32_t *op) -> int {
        char buf[96] = {};
        const int got = gen8 ? nm_pm4_a8xx_take_last_failure(buf, sizeof(buf), ci, op)
                             : nm_pm4_a740_take_last_failure(buf, sizeof(buf), ci, op);
        *site = buf;
        return got;
    };
    const char *tag = gen8 ? "A8XX" : "A7XX";
    const Case cases[] = {
        {"sysmem 3392x2400 load", NM_RENDER_MODE_SYSMEM, kH, NM_LOAD_ACTION_LOAD},
        {"sysmem 3392x2400 clear", NM_RENDER_MODE_SYSMEM, kH, NM_LOAD_ACTION_CLEAR},
        {"gmem 3392x219 clear", NM_RENDER_MODE_GMEM, 219u, NM_LOAD_ACTION_CLEAR},
    };
    for (const auto &k : cases) {
        uint32_t bind_ci = 0;
        // 1. ir3's largest branchstack (64) binds.
        {
            const auto b = make_batch(k, deep_fs_pipe(0x0000000118000000ULL, 0x0000000118100000ULL, 64u), &bind_ci);
            const NmEmitStatus st = emit(b);
            CHECK(st == NM_EMIT_OK, "%s %s: branchstack 64 rc=%d [%s]", tag, k.name, static_cast<int>(st),
                  gen8 ? nm_pm4_a8xx_last_error_detail() : nm_pm4_a740_last_error_detail());
            std::printf("%s %-24s branchstack 64: rc=%d\n", tag, k.name, static_cast<int>(st));
        }
        // 2. Past the limit: refused, and the refusal names its check, value, limit and the BIND command.
        {
            const auto b = make_batch(k, deep_fs_pipe(0x0000000118000000ULL, 0x0000000118100000ULL, 66u), &bind_ci);
            const NmEmitStatus st = emit(b);
            std::string site;
            uint32_t ci = 0, op = 0;
            const int got = take(&site, &ci, &op);
            CHECK(st == NM_EMIT_ERR_INVALID_ARGUMENT, "%s %s: branchstack 66 rc=%d", tag, k.name, static_cast<int>(st));
            CHECK(got == 1 && site.rfind("sysmem_3d.cpp:", 0) == 0 &&
                      site.find(",fs_branchstack=66>64") != std::string::npos,
                  "%s %s: site '%s'", tag, k.name, site.c_str());
            CHECK(ci == bind_ci && op == NM_CMD_BIND_RENDER_PIPELINE, "%s %s: failure ci=%u op=%u (want %u/%u)", tag,
                  k.name, ci, op, bind_ci, static_cast<unsigned>(NM_CMD_BIND_RENDER_PIPELINE));
            std::printf("%s %-24s branchstack 66: rc=%d site=%s ci=%u op=%u\n", tag, k.name, static_cast<int>(st),
                        site.c_str(), ci, op);
        }
    }
    // 3. The pipeline draw state (SDS, compiled once per pipeline at creation) accepts 64 too.
    {
        const Pipe p = deep_fs_pipe(0x0000000118000000ULL, 0x0000000118100000ULL, 64u);
        uint32_t words[512];
        uint32_t n = 0;
        const NmEmitStatus st =
            gen8 ? nm_pm4_a8xx_compile_pso_draw_state(&p.pl, &p.mrt, &p.link, &p.ext2, words, 512u, &n)
                 : nm_pm4_a740_compile_pso_draw_state(&p.pl, &p.mrt, &p.link, &p.ext2, words, 512u, &n);
        CHECK(st == NM_EMIT_OK && n > 0u, "%s SDS compile rc=%d words=%u", tag, static_cast<int>(st), n);
        std::printf("%s SDS compile branchstack 64: rc=%d words=%u\n", tag, static_cast<int>(st), n);
    }
}

} // namespace

int main() {
    run_chip(0x44050a31u, true);  // Adreno 840 (A8XX instance, the live route)
    run_chip(0x43050a01u, false); // Adreno 740 (A7XX instance)
    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: branchstack 64 binds in sysmem and GMEM passes and compiles to SDS on A840 and A740; "
                "66 is refused with the check, value and BIND command named\n");
    return 0;
}
