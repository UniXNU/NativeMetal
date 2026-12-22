// SPDX-License-Identifier: BSD-2-Clause-Patent
// Cross-language layout, bounds, integer-overflow, generation, and CRC32 tests
// for Contracts 1-5 (compiled with -Wall -Wextra -Werror -fsanitize=address,undefined).

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "native_metal/rpc_protocol.h"

static void test_crc32_vector() {
    const char *msg = "123456789";
    uint32_t crc = nm_crc32_update(0, reinterpret_cast<const uint8_t *>(msg), 9);
    assert(crc == UINT32_C(0xCBF43926));
}

static std::vector<uint8_t> build_valid_batch(uint64_t as_gen) {
    NmResourceDescriptor res{};
    res.token.id = 42;
    res.token.generation = 1;
    res.token.kind = NM_RES_BUFFER;
    res.gpu_addr.va = NM_ADRENO740_VA_START;
    res.gpu_addr.address_space_generation = as_gen;
    res.gpu_addr.size_bytes = 4096;
    res.gpu_addr.align_bytes = 4096;
    res.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    res.visibility.cpu_access_mask = 3;
    res.visibility.gpu_access_mask = 3;
    res.layout = NM_LAYOUT_LINEAR;
    res.pixel_format = NM_FMT_NONE;
    res.width = 4096;
    res.height = 1;
    res.stride_bytes = 4096;

    NmCommandRecord cmd{};
    cmd.opcode = NM_CMD_BLIT_FILL_BUFFER;
    cmd.flags = NM_CMD_FLAG_SAFE_SPLIT_POINT;
    cmd.pass_id = 0;
    cmd.resource_start = 0;
    cmd.resource_count = 1;
    cmd.payload_offset = 0;
    cmd.payload_bytes = 4;
    cmd.inline_args[0] = 0;
    cmd.inline_args[1] = 4096;
    cmd.inline_args[2] = 0xDEADBEEFULL;

    NmRelocEntry rel{};
    rel.command_index = 0;
    rel.resource_index = 0;
    rel.offset_in_resource = 0;
    rel.expected_va = NM_ADRENO740_VA_START;
    rel.access_flags = 2;

    NmFenceDependency fence{};
    fence.token.backend_kind = NM_BACKEND_LINUX_MSM;
    fence.token.ctx_id = 1;
    fence.token.generation = as_gen;
    fence.token.value = 100;
    fence.op_kind = NM_FENCE_OP_SIGNAL;
    fence.stage_mask = NM_STAGE_BLIT;

    const uint8_t payload[4] = {1, 2, 3, 4};

    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 0x1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = as_gen;
    hdr.batch_id = 1;
    hdr.command_count = 1;
    hdr.resource_count = 1;
    hdr.reloc_count = 1;
    hdr.fence_count = 1;

    uint32_t off = sizeof(NmCommandBatchHeader);
    hdr.commands_offset = off;
    hdr.commands_bytes = sizeof(NmCommandRecord);
    off += hdr.commands_bytes;

    hdr.resources_offset = off;
    hdr.resources_bytes = sizeof(NmResourceDescriptor);
    off += hdr.resources_bytes;

    hdr.relocs_offset = off;
    hdr.relocs_bytes = sizeof(NmRelocEntry);
    off += hdr.relocs_bytes;

    hdr.fences_offset = off;
    hdr.fences_bytes = sizeof(NmFenceDependency);
    off += hdr.fences_bytes;

    hdr.payload_offset = off;
    hdr.payload_bytes = sizeof(payload);
    off += hdr.payload_bytes;

    hdr.total_bytes = off;

    std::vector<uint8_t> buf(hdr.total_bytes, 0);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + hdr.commands_offset, &cmd, sizeof(cmd));
    std::memcpy(buf.data() + hdr.resources_offset, &res, sizeof(res));
    std::memcpy(buf.data() + hdr.relocs_offset, &rel, sizeof(rel));
    std::memcpy(buf.data() + hdr.fences_offset, &fence, sizeof(fence));
    std::memcpy(buf.data() + hdr.payload_offset, payload, sizeof(payload));

    hdr.checksum = nm_command_batch_compute_checksum(buf.data(), buf.size());
    std::memcpy(buf.data() + offsetof(NmCommandBatchHeader, checksum), &hdr.checksum, sizeof(hdr.checksum));
    return buf;
}

static void test_command_batch_validation() {
    auto valid = build_valid_batch(7);
    assert(nm_command_batch_validate(valid.data(), valid.size(), 7) == NM_EMIT_OK);

    // Wrong address space generation
    assert(nm_command_batch_validate(valid.data(), valid.size(), 8) == NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH);

    // Truncated buffer
    assert(nm_command_batch_validate(valid.data(), valid.size() - 1, 7) == NM_EMIT_ERR_BOUNDS_OVERFLOW);

    // Bad magic
    auto bad_magic = valid;
    bad_magic[0] ^= 0xFF;
    assert(nm_command_batch_validate(bad_magic.data(), bad_magic.size(), 7) == NM_EMIT_ERR_INVALID_MAGIC);

    // Unsupported ABI major
    auto bad_abi = valid;
    uint16_t abi = 99;
    std::memcpy(bad_abi.data() + offsetof(NmCommandBatchHeader, abi_major), &abi, sizeof(abi));
    assert(nm_command_batch_validate(bad_abi.data(), bad_abi.size(), 7) == NM_EMIT_ERR_UNSUPPORTED_ABI_VERSION);

    // Checksum mismatch
    auto bad_crc = valid;
    bad_crc.back() ^= 0x01;
    assert(nm_command_batch_validate(bad_crc.data(), bad_crc.size(), 7) == NM_EMIT_ERR_CHECKSUM_MISMATCH);

    // Integer overflow in offset + bytes (u32 wraparound)
    auto overflow = valid;
    uint32_t huge_off = UINT32_C(0xFFFFFFF0);
    std::memcpy(overflow.data() + offsetof(NmCommandBatchHeader, commands_offset), &huge_off, sizeof(huge_off));
    assert(nm_command_batch_validate(overflow.data(), overflow.size(), 7) == NM_EMIT_ERR_BOUNDS_OVERFLOW);

    // Stale resource address_space_generation inside valid outer header
    auto stale_res = valid;
    NmCommandBatchHeader hdr{};
    std::memcpy(&hdr, stale_res.data(), sizeof(hdr));
    uint64_t stale_gen = 6;
    std::memcpy(stale_res.data() + hdr.resources_offset + offsetof(NmResourceDescriptor, gpu_addr) +
                    offsetof(NmGpuAddress, address_space_generation),
                &stale_gen, sizeof(stale_gen));
    uint32_t new_crc = nm_command_batch_compute_checksum(stale_res.data(), stale_res.size());
    std::memcpy(stale_res.data() + offsetof(NmCommandBatchHeader, checksum), &new_crc, sizeof(new_crc));
    assert(nm_command_batch_validate(stale_res.data(), stale_res.size(), 7) == NM_EMIT_ERR_ADDRESS_SPACE_GEN_MISMATCH);

    // Regression (#151): u64 VA + offset wraparound must be rejected with NM_EMIT_ERR_BOUNDS_OVERFLOW
    auto va_wrap = valid;
    uint64_t wrap_va = UINT64_MAX - 15;
    uint64_t wrap_size = 64;
    uint64_t wrap_off = 32;
    uint64_t wrap_exp = 16;
    std::memcpy(va_wrap.data() + hdr.resources_offset + offsetof(NmResourceDescriptor, gpu_addr) +
                    offsetof(NmGpuAddress, va),
                &wrap_va, sizeof(wrap_va));
    std::memcpy(va_wrap.data() + hdr.resources_offset + offsetof(NmResourceDescriptor, gpu_addr) +
                    offsetof(NmGpuAddress, size_bytes),
                &wrap_size, sizeof(wrap_size));
    std::memcpy(va_wrap.data() + hdr.relocs_offset + offsetof(NmRelocEntry, offset_in_resource),
                &wrap_off, sizeof(wrap_off));
    std::memcpy(va_wrap.data() + hdr.relocs_offset + offsetof(NmRelocEntry, expected_va),
                &wrap_exp, sizeof(wrap_exp));
    new_crc = nm_command_batch_compute_checksum(va_wrap.data(), va_wrap.size());
    std::memcpy(va_wrap.data() + offsetof(NmCommandBatchHeader, checksum), &new_crc, sizeof(new_crc));
    assert(nm_command_batch_validate(va_wrap.data(), va_wrap.size(), 7) == NM_EMIT_ERR_BOUNDS_OVERFLOW);

    // Regression (#151): overlapping table byte ranges must be rejected
    auto overlap = valid;
    uint32_t bad_reloc_off = hdr.resources_offset;
    std::memcpy(overlap.data() + offsetof(NmCommandBatchHeader, relocs_offset),
                &bad_reloc_off, sizeof(bad_reloc_off));
    new_crc = nm_command_batch_compute_checksum(overlap.data(), overlap.size());
    std::memcpy(overlap.data() + offsetof(NmCommandBatchHeader, checksum), &new_crc, sizeof(new_crc));
    assert(nm_command_batch_validate(overlap.data(), overlap.size(), 7) == NM_EMIT_ERR_BOUNDS_OVERFLOW);

    // Regression (#151): fence backend_kind mismatch must be rejected
    auto bad_fence = valid;
    uint32_t wrong_backend = NM_BACKEND_XNU_ADRENO;
    std::memcpy(bad_fence.data() + hdr.fences_offset + offsetof(NmFenceDependency, token) +
                    offsetof(NmFenceToken, backend_kind),
                &wrong_backend, sizeof(wrong_backend));
    new_crc = nm_command_batch_compute_checksum(bad_fence.data(), bad_fence.size());
    std::memcpy(bad_fence.data() + offsetof(NmCommandBatchHeader, checksum), &new_crc, sizeof(new_crc));
    assert(nm_command_batch_validate(bad_fence.data(), bad_fence.size(), 7) == NM_EMIT_ERR_INVALID_ARGUMENT);
}

static void test_rpc_frame_validation() {
    const uint8_t payload[] = {'s', 'h', 'e', 'n', 'g', '-', 'a', '7', '4', '0'};
    NmRpcFrameHeader hdr{};
    hdr.magic = NM_RPC_MAGIC;
    hdr.protocol_version = NM_RPC_PROTOCOL_VERSION;
    hdr.message_type = NM_RPC_MSG_HELLO;
    hdr.request_id = 99;
    hdr.session_id = 1;
    hdr.payload_length = sizeof(payload);
    hdr.flags = NM_RPC_FLAG_IS_RESPONSE;
    hdr.crc32 = nm_rpc_compute_crc32(&hdr, payload, sizeof(payload));

    std::vector<uint8_t> frame(sizeof(hdr) + sizeof(payload));
    std::memcpy(frame.data(), &hdr, sizeof(hdr));
    std::memcpy(frame.data() + sizeof(hdr), payload, sizeof(payload));

    assert(nm_rpc_validate_frame(frame.data(), frame.size()) == NM_RPC_ERR_OK);

    // Corrupt payload -> CRC mismatch
    auto bad_crc = frame;
    bad_crc.back() ^= 1;
    assert(nm_rpc_validate_frame(bad_crc.data(), bad_crc.size()) == NM_RPC_ERR_CRC_MISMATCH);

    // Oversized length field -> frame too large
    auto bad_len = frame;
    uint32_t huge_len = UINT32_C(0xFFFFFFFF);
    std::memcpy(bad_len.data() + offsetof(NmRpcFrameHeader, payload_length), &huge_len, sizeof(huge_len));
    assert(nm_rpc_validate_frame(bad_len.data(), bad_len.size()) == NM_RPC_ERR_FRAME_TOO_LARGE);
}

static void test_abi_v1_1_3d_layouts() {
    static_assert(sizeof(NmRenderPassAttachmentDesc) == 64, "NmRenderPassAttachmentDesc == 64B");
    static_assert(sizeof(NmRenderPassBeginPayload) == 608, "NmRenderPassBeginPayload == 608B");
    static_assert(sizeof(NmRenderPipelinePayload) == 192, "NmRenderPipelinePayload == 192B");
    static_assert(sizeof(NmViewportScissorPayload) == 64, "NmViewportScissorPayload == 64B");
    static_assert(sizeof(NmVertexBufferBinding) == 24, "NmVertexBufferBinding == 24B");
    static_assert(sizeof(NmVertexAttributeDesc) == 16, "NmVertexAttributeDesc == 16B");
    static_assert(sizeof(NmVertexInputPayload) == 656, "NmVertexInputPayload == 656B");
    static_assert(sizeof(NmDepthStencilPayload) == 32, "NmDepthStencilPayload == 32B");
    static_assert(sizeof(NmFsPrefetchCmd) == 16, "NmFsPrefetchCmd == 16B");
    static_assert(sizeof(NmFsPrefetchPayload) == 80, "NmFsPrefetchPayload == 80B");
    static_assert(sizeof(NmRenderPipelineMrtState) == 16, "NmRenderPipelineMrtState == 16B");
    static_assert(sizeof(NmRenderPipelineMrtExtPayload) == 144, "NmRenderPipelineMrtExtPayload == 144B");
    static_assert(sizeof(NmRenderPipelineBinningExtPayload) == 56, "NmRenderPipelineBinningExtPayload == 56B");
    static_assert(alignof(NmRenderPipelineBinningExtPayload) == 8, "NmRenderPipelineBinningExtPayload align == 8");
    static_assert(offsetof(NmRenderPipelineBinningExtPayload, binning_sds_va) == 0, "binning.binning_sds_va == 0");
    static_assert(offsetof(NmRenderPipelineBinningExtPayload, binning_sds_dwords) == 8, "binning.binning_sds_dwords == 8");
    static_assert(offsetof(NmRenderPipelineBinningExtPayload, binning_vs_dp_offset) == 12, "binning.binning_vs_dp_offset == 12");
    static_assert(offsetof(NmRenderPipelineBinningExtPayload, binning_vs_dp_dwords) == 16, "binning.binning_vs_dp_dwords == 16");
    static_assert(offsetof(NmRenderPipelineBinningExtPayload, binning_vfd_attr_count) == 20, "binning.binning_vfd_attr_count == 20");
    static_assert(offsetof(NmRenderPipelineBinningExtPayload, binning_vfd_dst_regid) == 24, "binning.binning_vfd_dst_regid == 24");
    static_assert(sizeof(NmMipmapGenPayload) == 48, "NmMipmapGenPayload == 48B");
    static_assert(sizeof(NmBufferTextureCopyPayload) == 64, "NmBufferTextureCopyPayload == 64B");
    static_assert(NM_FMT_R8_UNORM_SRGB == 11, "NM_FMT_R8_UNORM_SRGB == 11");
    static_assert(NM_FMT_RG8_UNORM_SRGB == 31, "NM_FMT_RG8_UNORM_SRGB == 31");
    static_assert(NM_FMT_BC1_RGBA == 130, "NM_FMT_BC1_RGBA == 130");
    static_assert(NM_FMT_BC1_RGBA_SRGB == 131, "NM_FMT_BC1_RGBA_SRGB == 131");
    static_assert(NM_FMT_BC2_RGBA == 132, "NM_FMT_BC2_RGBA == 132");
    static_assert(NM_FMT_BC2_RGBA_SRGB == 133, "NM_FMT_BC2_RGBA_SRGB == 133");
    static_assert(NM_FMT_BC3_RGBA == 134, "NM_FMT_BC3_RGBA == 134");
    static_assert(NM_FMT_BC3_RGBA_SRGB == 135, "NM_FMT_BC3_RGBA_SRGB == 135");
    static_assert(NM_FMT_BC4_R_UNORM == 140, "NM_FMT_BC4_R_UNORM == 140");
    static_assert(NM_FMT_BC4_R_SNORM == 141, "NM_FMT_BC4_R_SNORM == 141");
    static_assert(NM_FMT_BC5_RG_UNORM == 142, "NM_FMT_BC5_RG_UNORM == 142");
    static_assert(NM_FMT_BC5_RG_SNORM == 143, "NM_FMT_BC5_RG_SNORM == 143");
    static_assert(NM_FMT_BC6H_RGB_FLOAT == 150, "NM_FMT_BC6H_RGB_FLOAT == 150");
    static_assert(NM_FMT_BC6H_RGB_UFLOAT == 151, "NM_FMT_BC6H_RGB_UFLOAT == 151");
    static_assert(NM_FMT_BC7_RGBA_UNORM == 152, "NM_FMT_BC7_RGBA_UNORM == 152");
    static_assert(NM_FMT_BC7_RGBA_UNORM_SRGB == 153, "NM_FMT_BC7_RGBA_UNORM_SRGB == 153");

    // Verify backward compatibility with ABI v1.0 batches (abi_minor = 0 <= 1)
    auto v10 = build_valid_batch(7);
    uint16_t minor0 = 0;
    std::memcpy(v10.data() + offsetof(NmCommandBatchHeader, abi_minor), &minor0, sizeof(minor0));
    uint32_t crc = nm_command_batch_compute_checksum(v10.data(), v10.size());
    std::memcpy(v10.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    assert(nm_command_batch_validate(v10.data(), v10.size(), 7) == NM_EMIT_OK);

    // Reject future unknown ABI minor (abi_minor = 99 > 1)
    auto vfuture = build_valid_batch(7);
    uint16_t minor99 = 99;
    std::memcpy(vfuture.data() + offsetof(NmCommandBatchHeader, abi_minor), &minor99, sizeof(minor99));
    crc = nm_command_batch_compute_checksum(vfuture.data(), vfuture.size());
    std::memcpy(vfuture.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    assert(nm_command_batch_validate(vfuture.data(), vfuture.size(), 7) == NM_EMIT_ERR_UNSUPPORTED_ABI_VERSION);
}

static void test_gpu_profiles() {
    static_assert(sizeof(NmGpuProfile) == 112, "NmGpuProfile == 112B");
    static_assert(alignof(NmGpuProfile) == 8, "NmGpuProfile align == 8");

    const NmGpuProfile *p740 = nm_gpu_profile_for_chip(NM_ADRENO740_CHIP_ID);
    const NmGpuProfile *p750 = nm_gpu_profile_for_chip(NM_ADRENO750_CHIP_ID);
    const NmGpuProfile *p830 = nm_gpu_profile_for_chip(NM_ADRENO830_CHIP_ID);
    assert(p740 != nullptr && p750 != nullptr && p830 != nullptr);
    assert(nm_gpu_profile_for_chip(0xDEADBEEFu) == nullptr);
    assert(nm_gpu_profile_for_chip_or_default(0u) == p740);

    assert(p740->gpu_gen == NM_GPU_GEN_A7XX);
    assert(p740->gmem_base == NM_ADRENO740_GMEM_BASE);
    assert(p740->gmem_total_bytes == NM_ADRENO740_GMEM_BYTES);
    assert(p740->gmem_usable_bytes == NM_ADRENO740_GMEM_USABLE_BYTES);
    assert(p740->ubwc_version == 4u && p740->highest_bank_bit == 16u);
    assert(p740->ubwc_swizzle == 6u && p740->macrotile_mode == 1u);
    assert(nm_is_known_adreno_chip(NM_ADRENO740_CHIP_ID) == 1);
    assert(nm_is_supported_adreno_chip(NM_ADRENO740_CHIP_ID) == 1);

    assert(p750->gpu_gen == NM_GPU_GEN_A7XX);
    assert(p750->gmem_usable_bytes == NM_ADRENO750_GMEM_USABLE_BYTES);
    assert(p750->lrz_active_slots == 8u && p750->lrz_scratch_bytes == 12u * 1024u * 1024u);
    assert(nm_gpu_profile_has_feature(p750, NM_GPU_FEAT_CONCURRENT_BINNING) == 1);
    assert(nm_is_supported_adreno_chip(NM_ADRENO750_CHIP_ID) == 1);

    assert(p830->chip_id == NM_ADRENO830_CHIP_ID);
    assert(p830->gpu_gen == NM_GPU_GEN_A8XX);
    assert(p830->gmem_base == UINT64_C(0x0000000004000000));
    assert(p830->gmem_total_bytes == UINT32_C(0x00C00000));
    assert(p830->gmem_usable_bytes == UINT32_C(0x009CC000));
    assert(p830->num_ccu == 6u && p830->num_slices == 3u);
    assert(p830->tile_align_w == 96u && p830->tile_align_h == 32u);
    assert(p830->tile_max_w == 16416u && p830->tile_max_h == 16384u);
    assert(p830->ubwc_version == 5u && p830->highest_bank_bit == 16u);
    assert(p830->ubwc_swizzle == 6u && p830->macrotile_mode == 1u);
    assert(p830->min_access_length == 32u);
    assert(p830->scanout_width == 3392u && p830->scanout_height == 2400u);
    assert(p830->scanout_refresh_hz == 120u && p830->scanout_row_align == 64u);
    assert(nm_gpu_profile_has_feature(p830, NM_GPU_FEAT_EARLY_PREAMBLE_DEFAULT) == 1);
    assert(nm_gpu_profile_has_feature(p830, NM_GPU_FEAT_PREAMBLE_CONSTS_DEFAULT) == 1);
    assert(nm_gpu_profile_has_feature(p830, NM_GPU_FEAT_DUAL_WAVE_DISPATCH) == 1);
    assert(nm_gpu_profile_has_feature(p830, NM_GPU_FEAT_PVTMEM_DOUBLE_PER_WAVE) == 1);
    assert(nm_gpu_profile_has_feature(p830, NM_GPU_FEAT_SCANOUT_UBWC_DIRECT) == 1);
    /* Contract 7 (Phase 6): A830 AIR->IR3, Compute/Blit, Sysmem 3D, 12 MiB GMEM binning,
     * UBWC 5.0 direct surfaces, XNU submit, and DPU 12.0 UBWC 5.0 scanout are enabled
     * (runtime-gated on Sm8750Gpu QUERY bits 11:10). */
    assert(nm_is_known_adreno_chip(NM_ADRENO830_CHIP_ID) == 1);
    assert(nm_is_supported_adreno_chip(NM_ADRENO830_CHIP_ID) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_PROFILE_KNOWN) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_AIR_IR3) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_PM4_COMPUTE_BLIT) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_XNU_SUBMIT) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_PM4_EMIT) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_GMEM_PLAN) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_UBWC_DIRECT) == 1);
    assert(nm_gpu_profile_supports(p830, NM_GPU_SUPPORT_EXECUTION_READY) == 1);
}

int main() {
    test_crc32_vector();
    test_command_batch_validation();
    test_abi_v1_1_3d_layouts();
    test_rpc_frame_validation();
    test_gpu_profiles();
    std::printf("PASS: C++ schema_layout_test (Contracts 1-5 + ABI v1.1 3D + GPU Profiles, ASan/UBSan clean)\n");
    return 0;
}
