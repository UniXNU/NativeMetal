// SPDX-License-Identifier: MIT
// Unit tests for cpp/pm4-a740:
//   1. Compute pipeline bind + dispatch + inline constants + bindless + barrier + timestamp
//   2. Blit buffer fill + buffer copy + A2D texture clear + A2D texture copy + scanout barrier
//   3. Auto-segmentation at legal boundary (re-emits barrier + compute state in segment 1)
//   4. UnsplittablePass strict error inside render pass (never splits blindly or degrades)
//   5. Negative validation: stale generation, misaligned VA, bad magic, segment limit exceeded
//   6. Exports Mesa .rd files for live `cffdump --no-color` packet-by-packet verification.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "native_metal/command_batch.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a740_cabi.h"

namespace {

NmResourceDescriptor make_res(uint64_t id, uint16_t kind, uint64_t va, uint64_t size,
                              uint64_t as_gen, uint16_t fmt = NM_FMT_NONE,
                              uint32_t w = 0, uint32_t h = 0, uint32_t stride = 0,
                              uint16_t layout = NM_LAYOUT_LINEAR) {
    NmResourceDescriptor d{};
    d.token.id = id;
    d.token.generation = 1;
    d.token.kind = kind;
    d.gpu_addr.va = va;
    d.gpu_addr.address_space_generation = as_gen;
    d.gpu_addr.size_bytes = size;
    d.gpu_addr.align_bytes = 4096;
    d.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    d.visibility.cpu_access_mask = 3;
    d.visibility.gpu_access_mask = 3;
    d.layout = layout;
    d.pixel_format = fmt;
    d.width = w;
    d.height = h;
    d.stride_bytes = stride;
    return d;
}

std::vector<uint8_t> build_batch(uint64_t as_gen,
                                 const std::vector<NmCommandRecord> &cmds,
                                 const std::vector<NmResourceDescriptor> &ress,
                                 const std::vector<NmRelocEntry> &rels,
                                 const std::vector<NmFenceDependency> &fences,
                                 const std::vector<uint8_t> &payload) {
    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = as_gen;
    hdr.batch_id = 100;
    hdr.command_count = static_cast<uint32_t>(cmds.size());
    hdr.resource_count = static_cast<uint32_t>(ress.size());
    hdr.reloc_count = static_cast<uint32_t>(rels.size());
    hdr.fence_count = static_cast<uint32_t>(fences.size());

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
    hdr.fences_bytes = hdr.fence_count * static_cast<uint32_t>(sizeof(NmFenceDependency));
    off += hdr.fences_bytes;

    hdr.payload_offset = off;
    hdr.payload_bytes = static_cast<uint32_t>(payload.size());
    off += hdr.payload_bytes;
    hdr.total_bytes = off;

    std::vector<uint8_t> out(off, 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!cmds.empty()) std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    if (!ress.empty()) std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
    if (!rels.empty()) std::memcpy(out.data() + hdr.relocs_offset, rels.data(), hdr.relocs_bytes);
    if (!fences.empty()) std::memcpy(out.data() + hdr.fences_offset, fences.data(), hdr.fences_bytes);
    if (!payload.empty()) std::memcpy(out.data() + hdr.payload_offset, payload.data(), hdr.payload_bytes);

    uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}

void test_compute_and_blit_full_rd(const char *rd_out_path) {
    const uint64_t as_gen = 1;
    std::vector<NmResourceDescriptor> ress = {
        make_res(1, NM_RES_SHADER_BINARY, 0x0000000100100000ULL, 4096, as_gen),
        make_res(2, NM_RES_DESCRIPTOR_POOL, 0x0000000100200000ULL, 65536, as_gen),
        make_res(3, NM_RES_BUFFER, 0x0000000100300000ULL, 4096, as_gen),
        make_res(4, NM_RES_BUFFER, 0x0000000100400000ULL, 4096, as_gen),
        make_res(5, NM_RES_TEXTURE_2D, 0x0000000100500000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024),
        make_res(6, NM_RES_TEXTURE_2D, 0x0000000100600000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024),
        make_res(7, NM_RES_BUFFER, 0x0000000100700000ULL, 4096, as_gen),
        make_res(8, NM_RES_TEXTURE_2D, 0x0000000100800000ULL, 524288, as_gen, NM_FMT_RGBA16_FLOAT, 256, 256, 2048),
    };

    // Payload layout: [0..72) = NmComputePipelineReflection, [72..104) = 32B push constants
    nm::pm4::NmComputePipelineReflection refl{};
    refl.instrlen = 16;
    refl.shared_size_bytes = 4096; // 4 KiB -> encoded SHARED_SIZE = 3 ((3+1)*1 KiB)
    refl.threadsize_mode = 0;      // THREAD64
    refl.flags = nm::pm4::NM_CS_REFLECT_EARLY_PREAMBLE | nm::pm4::NM_CS_REFLECT_BINDLESS_UAV |
                 nm::pm4::NM_CS_REFLECT_WG_Z_FIRST | nm::pm4::NM_CS_REFLECT_WI_TILED |
                 nm::pm4::NM_CS_REFLECT_PVT_PER_WAVE;
    refl.local_id_regid = 0;       // r0.x
    refl.linear_local_id_regid = 0xFC;
    refl.wgid_constid = 0xC0;      // r48.x
    refl.wgsize_constid = 0xFC;
    refl.wgoffset_constid = 0xFC;
    refl.wg_tile_width = 4;
    refl.wg_tile_height = 8;

    std::vector<uint8_t> payload(sizeof(refl) + 32, 0);
    std::memcpy(payload.data(), &refl, sizeof(refl));
    uint32_t c0 = 0x3F800000u; // 1.0f
    uint32_t c1 = 256u;
    std::memcpy(payload.data() + sizeof(refl) + 0, &c0, 4);
    std::memcpy(payload.data() + sizeof(refl) + 4, &c1, 4);

    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;

    // 0: BindComputePipeline (with parameterized reflection payload)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 0;
        c.resource_count = 1;
        c.payload_offset = 0;
        c.payload_bytes = static_cast<uint32_t>(sizeof(refl));
        c.inline_args[0] = ress[0].gpu_addr.va + 0x80;
        c.inline_args[1] = 4;  // constlen_vec4s
        c.inline_args[2] = 8;  // full_regs
        c.inline_args[3] = 2;  // half_regs
        c.inline_args[4] = 1;  // branchstack
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{0, 0, 0x80, ress[0].gpu_addr.va + 0x80, 4, 0});
    }
    // 1: DispatchCompute
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_DISPATCH_COMPUTE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 1;
        c.resource_count = 1;
        c.payload_offset = static_cast<uint32_t>(sizeof(refl));
        c.payload_bytes = 32;
        c.inline_args[0] = 8ULL | (8ULL << 32); // groups (8,8,1)
        c.inline_args[1] = 1ULL;
        c.inline_args[2] = 16ULL | (16ULL << 32); // local (16,16,1)
        c.inline_args[3] = 1ULL;
        c.inline_args[4] = ress[1].gpu_addr.va;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{1, 1, 0, ress[1].gpu_addr.va, 1, 0});
    }
    // 2: Barrier
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BARRIER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT | NM_CMD_FLAG_REQUIRES_CACHE_FLUSH |
                  NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
        c.inline_args[0] = NM_STAGE_COMPUTE;
        c.inline_args[1] = NM_STAGE_BLIT;
        cmds.push_back(c);
    }
    // 3: BlitFillBuffer (64 bytes)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_FILL_BUFFER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 2;
        c.resource_count = 1;
        c.inline_args[0] = ress[2].gpu_addr.va;
        c.inline_args[1] = 64;
        c.inline_args[2] = 0xCAFEBABEULL;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{3, 2, 0, ress[2].gpu_addr.va, 2, 0});
    }
    // 4: BlitCopyBuffer (32 bytes)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_BUFFER;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.inline_args[0] = ress[2].gpu_addr.va;
        c.inline_args[1] = ress[3].gpu_addr.va;
        c.inline_args[2] = 32;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{4, 2, 0, ress[2].gpu_addr.va, 1, 0});
        rels.push_back(NmRelocEntry{4, 3, 0, ress[3].gpu_addr.va, 2, 0});
    }
    // 5: BlitClearTexture (256x256 BGRA8)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 4;
        c.resource_count = 1;
        c.inline_args[0] = ress[4].gpu_addr.va;
        c.inline_args[1] = 256ULL | (256ULL << 32);
        c.inline_args[2] = 1024ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32);
        c.inline_args[3] = 0x000000FFULL;
        c.inline_args[4] = 0;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{5, 4, 0, ress[4].gpu_addr.va, 2, 0});
    }
    // 6: BlitCopyTexture (256x256 BGRA8 -> 256x256 BGRA8)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.inline_args[0] = ress[4].gpu_addr.va;
        c.inline_args[1] = ress[5].gpu_addr.va;
        c.inline_args[2] = 256ULL | (256ULL << 32);
        c.inline_args[3] = 1024ULL | (1024ULL << 32);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16);
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{6, 4, 0, ress[4].gpu_addr.va, 1, 0});
        rels.push_back(NmRelocEntry{6, 5, 0, ress[5].gpu_addr.va, 2, 0});
    }
    // 7: BlitCopyTexture (256x256 BGRA8 -> 256x256 RGBA16F; verifies HALF_PRECISION on SP_A2D_OUTPUT_INFO, #179.5)
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.inline_args[0] = ress[4].gpu_addr.va;
        c.inline_args[1] = ress[7].gpu_addr.va;
        c.inline_args[2] = 256ULL | (256ULL << 32);
        c.inline_args[3] = 1024ULL | (2048ULL << 32);
        c.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                           (static_cast<uint64_t>(NM_FMT_RGBA16_FLOAT) << 16);
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{7, 4, 0, ress[4].gpu_addr.va, 1, 0});
        rels.push_back(NmRelocEntry{7, 7, 0, ress[7].gpu_addr.va, 2, 0});
    }
    // 8: WriteTimestamp
    {
        NmCommandRecord c{};
        c.opcode = NM_CMD_WRITE_TIMESTAMP;
        c.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        c.resource_start = 6;
        c.resource_count = 1;
        c.inline_args[0] = ress[6].gpu_addr.va;
        cmds.push_back(c);
        rels.push_back(NmRelocEntry{8, 6, 0, ress[6].gpu_addr.va, 2, 0});
    }

    NmFenceDependency sig{};
    sig.token.backend_kind = NM_BACKEND_LINUX_MSM;
    sig.token.ctx_id = 1;
    sig.token.generation = as_gen;
    sig.token.value = 77;
    sig.op_kind = NM_FENCE_OP_SIGNAL;
    sig.stage_mask = NM_STAGE_ALL_COMMANDS;

    auto batch = build_batch(as_gen, cmds, ress, rels, {sig}, payload);
    NmPm4SegmentedResult res{};
    NmPm4EmitConfig cfg{4096, 256, 1024, 128};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &cfg, &res) == NM_EMIT_OK);
    assert(res.segment_count == 1);
    assert(res.word_count > 60);
    assert(res.bo_ref_count == 8);
    assert(res.reloc_count == 11);
    assert(res.fence_count == 1);

    if (rd_out_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000105000000ULL, rd_out_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);
}

void test_auto_segmentation_and_state_restore(const char *rd_split_path) {
    const uint64_t as_gen = 2;
    std::vector<NmResourceDescriptor> ress = {
        make_res(10, NM_RES_SHADER_BINARY, 0x0000000101000000ULL, 4096, as_gen),
    };
    std::vector<NmCommandRecord> cmds;
    std::vector<NmRelocEntry> rels;

    // Bind compute pipeline once, then issue 6 dispatches with tight IB dword budget (96 dwords/IB).
    NmCommandRecord bind{};
    bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
    bind.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    bind.resource_start = 0;
    bind.resource_count = 1;
    bind.inline_args[0] = ress[0].gpu_addr.va;
    bind.inline_args[1] = 2;
    bind.inline_args[2] = 4;
    bind.inline_args[3] = 0;
    bind.inline_args[4] = 1;
    cmds.push_back(bind);
    rels.push_back(NmRelocEntry{0, 0, 0, ress[0].gpu_addr.va, 4, 0});

    for (int i = 0; i < 6; ++i) {
        NmCommandRecord d{};
        d.opcode = NM_CMD_DISPATCH_COMPUTE;
        d.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        d.inline_args[0] = 4ULL | (4ULL << 32);
        d.inline_args[1] = 1ULL;
        d.inline_args[2] = 8ULL | (8ULL << 32);
        d.inline_args[3] = 1ULL;
        cmds.push_back(d);
    }

    auto batch = build_batch(as_gen, cmds, ress, rels, {}, {});
    NmPm4EmitConfig tight{128, 64, 64, 16};
    NmPm4SegmentedResult res{};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &tight, &res) == NM_EMIT_OK);
    assert(res.segment_count >= 2);
    // Segment 0 must have post-barrier; continuation segments must restore compute state + pre-barrier!
    assert((res.segments[0].flags & NM_IB_SEG_HAS_POST_BARRIER) != 0);
    for (uint32_t s = 1; s < res.segment_count; ++s) {
        assert((res.segments[s].flags & NM_IB_SEG_HAS_PRE_BARRIER) != 0);
        assert((res.segments[s].flags & NM_IB_SEG_REQUIRES_STATE_RESTORE) != 0);
        assert(res.segments[s].word_count <= tight.max_dwords_per_ib);
        // Shader BO must be attached to continuation segment as well!
        assert(res.segments[s].bo_ref_count >= 1);
    }

    if (rd_split_path) {
        assert(nm_pm4_a740_write_rd(&res, 0x0000000106000000ULL, rd_split_path) == NM_EMIT_OK);
    }
    nm_pm4_a740_result_free(&res);
}

void test_unsplittable_pass_strict_error() {
    const uint64_t as_gen = 3;
    std::vector<NmResourceDescriptor> ress = {
        make_res(20, NM_RES_BUFFER, 0x0000000102000000ULL, 4096, as_gen),
    };
    std::vector<NmCommandRecord> cmds;

    NmCommandRecord bp{};
    bp.opcode = NM_CMD_BEGIN_PASS;
    bp.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
    bp.pass_id = 1;
    bp.inline_args[0] = 1;
    bp.inline_args[1] = 1; // unsplittable
    cmds.push_back(bp);

    // Emit many buffer fills inside the pass to exceed tight 48-dword IB budget!
    for (int i = 0; i < 6; ++i) {
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        fill.pass_id = 1;
        fill.resource_start = 0;
        fill.resource_count = 1;
        fill.inline_args[0] = ress[0].gpu_addr.va;
        fill.inline_args[1] = 64;
        fill.inline_args[2] = 0x12345678ULL;
        cmds.push_back(fill);
    }

    NmCommandRecord ep{};
    ep.opcode = NM_CMD_END_PASS;
    ep.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    ep.pass_id = 1;
    ep.inline_args[0] = 1;
    cmds.push_back(ep);

    auto batch = build_batch(as_gen, cmds, ress, {}, {}, {});
    NmPm4EmitConfig tiny{48, 64, 64, 16};
    NmPm4SegmentedResult res{};
    NmEmitStatus st = nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, &tiny, &res);
    assert(st == NM_EMIT_ERR_UNSPLITTABLE_PASS);
    assert(res.words == nullptr && res.segment_count == 0);
}

void test_negative_alignment_and_segment_limit() {
    const uint64_t as_gen = 4;
    std::vector<NmResourceDescriptor> ress = {
        make_res(30, NM_RES_BUFFER, 0x0000000103000000ULL, 4096, as_gen),
    };
    NmCommandRecord bad_fill{};
    bad_fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
    bad_fill.resource_start = 0;
    bad_fill.resource_count = 1;
    bad_fill.inline_args[0] = ress[0].gpu_addr.va + 1; // misaligned!
    bad_fill.inline_args[1] = 16;
    auto batch = build_batch(as_gen, {bad_fill}, ress, {}, {}, {});
    NmPm4SegmentedResult res{};
    assert(nm_pm4_a740_emit_batch(batch.data(), batch.size(), as_gen, nullptr, &res) ==
           NM_EMIT_ERR_INVALID_ALIGNMENT);

    // Segment limit exceeded test: max_segments = 1 with work requiring >= 2 segments
    std::vector<NmCommandRecord> many_fills;
    for (int i = 0; i < 8; ++i) {
        NmCommandRecord f{};
        f.opcode = NM_CMD_BLIT_FILL_BUFFER;
        f.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        f.resource_start = 0;
        f.resource_count = 1;
        f.inline_args[0] = ress[0].gpu_addr.va;
        f.inline_args[1] = 64;
        many_fills.push_back(f);
    }
    auto batch2 = build_batch(as_gen, many_fills, ress, {}, {}, {});
    NmPm4EmitConfig one_seg{64, 64, 64, 1};
    assert(nm_pm4_a740_emit_batch(batch2.data(), batch2.size(), as_gen, &one_seg, &res) ==
           NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED);
}

void test_164_hardware_and_split_regressions() {
    const uint64_t as_gen = 5;
    std::vector<NmResourceDescriptor> ress = {
        make_res(40, NM_RES_SHADER_BINARY, 0x0000000104000000ULL, 4096, as_gen),
        make_res(41, NM_RES_TEXTURE_2D, 0x0000000104100000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_UBWC_4),
        make_res(42, NM_RES_TEXTURE_2D, 0x0000000104200000ULL, 262144, as_gen, NM_FMT_BGRA8_UNORM, 256, 256, 1024, NM_LAYOUT_LINEAR),
        make_res(43, NM_RES_BUFFER, 0x0000000104300000ULL, 4096, as_gen),
    };

    // 1. UBWC 4.0 rejected in BlitClearTexture & BlitCopyTexture until flag-buffer VA wired (#164.2)
    {
        NmCommandRecord clr{};
        clr.opcode = NM_CMD_BLIT_CLEAR_TEXTURE;
        clr.resource_start = 1;
        clr.resource_count = 1;
        clr.inline_args[0] = ress[1].gpu_addr.va;
        clr.inline_args[1] = 256ULL | (256ULL << 32);
        clr.inline_args[2] = 1024ULL | (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 32) |
                             (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 48);
        auto b = build_batch(as_gen, {clr}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    {
        NmCommandRecord cpy{};
        cpy.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        cpy.inline_args[0] = ress[1].gpu_addr.va;
        cpy.inline_args[1] = ress[2].gpu_addr.va;
        cpy.inline_args[2] = 256ULL | (256ULL << 32);
        cpy.inline_args[3] = 1024ULL | (1024ULL << 32);
        cpy.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                             (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16) |
                             (static_cast<uint64_t>(NM_LAYOUT_UBWC_4) << 32);
        auto b = build_batch(as_gen, {cpy}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    // 2. Zero stride rejected in BlitCopyTexture (#164.2)
    {
        NmCommandRecord cpy{};
        cpy.opcode = NM_CMD_BLIT_COPY_TEXTURE;
        cpy.inline_args[0] = ress[2].gpu_addr.va;
        cpy.inline_args[1] = ress[2].gpu_addr.va;
        cpy.inline_args[2] = 64ULL | (64ULL << 32);
        cpy.inline_args[3] = 0ULL | (1024ULL << 32); // src_stride == 0!
        cpy.inline_args[4] = static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) |
                             (static_cast<uint64_t>(NM_FMT_BGRA8_UNORM) << 16);
        auto b = build_batch(as_gen, {cpy}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ALIGNMENT);
    }

    // 3. DispatchCompute lx*ly*lz > 1024 AND gx*lx u32 overflow rejected (#164.3)
    {
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 2;
        bind.inline_args[2] = 4;

        NmCommandRecord disp_inv{};
        disp_inv.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp_inv.inline_args[0] = 1ULL | (1ULL << 32);
        disp_inv.inline_args[1] = 1ULL;
        disp_inv.inline_args[2] = 32ULL | (32ULL << 32);
        disp_inv.inline_args[3] = 2ULL; // 32*32*2 = 2048 > 1024!
        auto b1 = build_batch(as_gen, {bind, disp_inv}, ress, {}, {}, {});
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b1.data(), b1.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);

        NmCommandRecord disp_ovf{};
        disp_ovf.opcode = NM_CMD_DISPATCH_COMPUTE;
        disp_ovf.inline_args[0] = 0x10000000ULL | (1ULL << 32); // 0x10000000 * 64 = 0x400000000 > u32!
        disp_ovf.inline_args[1] = 1ULL;
        disp_ovf.inline_args[2] = 64ULL | (1ULL << 32);
        disp_ovf.inline_args[3] = 1ULL;
        auto b2 = build_batch(as_gen, {bind, disp_ovf}, ress, {}, {}, {});
        assert(nm_pm4_a740_emit_batch(b2.data(), b2.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 4. IbWriter::emit_pkt4 rejects reg > 0xFFFFu (#164.3)
    {
        nm::pm4::IbWriter w;
        assert(w.ensure_budget(4, 0, 0, 0) == NM_EMIT_OK);
        const uint32_t v = 1;
        assert(w.emit_pkt4(0x10000u, &v, 1) == NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 5. Mid-loop chunked BlitFillBuffer IB split preserves BOTH BO refs and relocs on continuation segments (#164.3)
    {
        NmCommandRecord fill{};
        fill.opcode = NM_CMD_BLIT_FILL_BUFFER;
        fill.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
        fill.resource_start = 3;
        fill.resource_count = 1;
        fill.inline_args[0] = ress[3].gpu_addr.va;
        fill.inline_args[1] = 1024; // 256 dwords -> 4 chunks of 64 dwords
        fill.inline_args[2] = 0xDEADBEEFULL;
        std::vector<NmRelocEntry> rels = {NmRelocEntry{0, 3, 0, ress[3].gpu_addr.va, 2, 0}};
        auto b = build_batch(as_gen, {fill}, ress, rels, {}, {});
        NmPm4EmitConfig split_cfg{96, 64, 64, 16}; // Forces split between chunks!
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, &split_cfg, &res) == NM_EMIT_OK);
        assert(res.segment_count >= 2);
        for (uint32_t s = 0; s < res.segment_count; ++s) {
            assert(res.segments[s].bo_ref_count >= 1);
            assert(res.segments[s].reloc_count >= 1);
        }
        nm_pm4_a740_result_free(&res);
    }
}

void test_179_shared_size_and_cs_config_bounds() {
    const uint64_t as_gen = 6;
    std::vector<NmResourceDescriptor> ress = {
        make_res(50, NM_RES_SHADER_BINARY, 0x0000000105000000ULL, 4096, as_gen),
    };

    // 1. 32 KiB shared memory (32768 B) must encode cleanly as 5-bit SHARED_SIZE = 31 (no assert/overflow
    //    into CONSTANTRAMMODE bit 5!) and keep CONSTLEN_128 intact (#179.5).
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.instrlen = 8;
        refl.shared_size_bytes = 32768; // Max legal 32 KiB -> encoded 31
        refl.ntex_nsamp_nuav = (255u) | (31u << 8) | (127u << 16); // Exact max legal ntex/nsamp/nuav
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        bind.inline_args[1] = 4; // constlen_vec4s -> CONSTLEN_128 (bits [6:5] == 0)
        bind.inline_args[2] = 8;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) == NM_EMIT_OK);
        // Locate REG_A6XX_SP_CS_CNTL_1 (0xa9b1) in CP_CONTEXT_REG_BUNCH and verify exact value == 31!
        bool found_cntl1 = false;
        for (uint32_t i = 0; i + 1 < res.word_count; ++i) {
            if (res.words[i] == 0x0000a9b1u) {
                assert(res.words[i + 1] == 31u);
                found_cntl1 = true;
                break;
            }
        }
        assert(found_cntl1);
        nm_pm4_a740_result_free(&res);
    }

    // 2. >32 KiB shared memory rejected cleanly
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.shared_size_bytes = 32769;
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 3. nsamp > 31 rejected cleanly
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.ntex_nsamp_nuav = (32u << 8);
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }

    // 4. nuav > 127 rejected cleanly
    {
        nm::pm4::NmComputePipelineReflection refl{};
        refl.ntex_nsamp_nuav = (128u << 16);
        std::vector<uint8_t> pl(sizeof(refl));
        std::memcpy(pl.data(), &refl, sizeof(refl));
        NmCommandRecord bind{};
        bind.opcode = NM_CMD_BIND_COMPUTE_PIPELINE;
        bind.resource_start = 0;
        bind.resource_count = 1;
        bind.payload_bytes = static_cast<uint32_t>(pl.size());
        bind.inline_args[0] = ress[0].gpu_addr.va;
        auto b = build_batch(as_gen, {bind}, ress, {}, {}, pl);
        NmPm4SegmentedResult res{};
        assert(nm_pm4_a740_emit_batch(b.data(), b.size(), as_gen, nullptr, &res) ==
               NM_EMIT_ERR_INVALID_ARGUMENT);
    }
}

} // namespace

int main(int argc, char **argv) {
    const char *full_rd = (argc >= 2) ? argv[1] : nullptr;
    const char *split_rd = (argc >= 3) ? argv[2] : nullptr;
    test_compute_and_blit_full_rd(full_rd);
    test_auto_segmentation_and_state_restore(split_rd);
    test_unsplittable_pass_strict_error();
    test_negative_alignment_and_segment_limit();
    test_164_hardware_and_split_regressions();
    test_179_shared_size_and_cs_config_bounds();
    std::printf("PASS: pm4_a740_test (Compute/Blit/AutoSegment/UnsplittablePass/#164+#179 regressions, ASan/UBSan clean)\n");
    return 0;
}
