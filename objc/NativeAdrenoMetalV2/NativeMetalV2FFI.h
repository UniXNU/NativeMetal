/* SPDX-License-Identifier: MIT */
/* Coarse-grained C FFI header shared between objc/NativeAdrenoMetalV2 and rust/native-metal-v2-ffi. */
#ifndef NATIVE_METAL_V2_FFI_H
#define NATIVE_METAL_V2_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NmV2Device NmV2Device;
typedef struct NmV2CommandBatch NmV2CommandBatch;

enum {
    NM_V2_OK              =  0,
    NM_V2_ERR_INVALID_ARG = -1,
    NM_V2_ERR_BACKEND     = -2,
    NM_V2_ERR_PLAN        = -3,
    NM_V2_ERR_EMIT        = -4,
    NM_V2_ERR_UNSUPPORTED = -5,
    NM_V2_ERR_FAULT       = -6,
    NM_V2_ERR_PANIC       = -99,
};

typedef struct NmV2DeviceInfo {
    uint32_t chip_id;
    uint32_t gmem_bytes;
    uint32_t gpu_core_count;
    uint32_t owned_coherent;
    uint64_t va_start;
    uint64_t va_size;
    uint64_t max_bo_bytes;
    uint64_t address_space_generation;
} NmV2DeviceInfo;

typedef struct NmV2ResourceInfo {
    uint64_t token_id;
    uint32_t token_generation;
    uint16_t token_kind;
    uint16_t token_flags;
    uint64_t gpu_va;
    uint64_t size_bytes;
    void *cpu_ptr;
    uint32_t coherency_mode;
    uint32_t stride_bytes;
} NmV2ResourceInfo;

typedef struct NmV2MemoryStats {
    uint64_t allocated_bytes;
    uint64_t resident_bytes;
    uint64_t inflight_bytes;
    uint64_t reclaimable_bytes;
    uint64_t retired_count;
    uint32_t active_resources;
    uint32_t inflight_batches;
} NmV2MemoryStats;

int32_t nm_v2_device_create(uint32_t accelerator_port, NmV2Device **out_dev);
void nm_v2_device_destroy(NmV2Device *dev);
int32_t nm_v2_device_get_info(NmV2Device *dev, NmV2DeviceInfo *out_info);
int32_t nm_v2_device_memory_stats(NmV2Device *dev, NmV2MemoryStats *out_stats);
int32_t nm_v2_device_set_priority(NmV2Device *dev, uint32_t foreground, uint32_t background);

int32_t nm_v2_resource_alloc(NmV2Device *dev, uint16_t kind, uint64_t size_bytes,
                             uint32_t align_bytes, uint16_t pixel_format, uint32_t width,
                             uint32_t height, uint32_t stride_bytes, uint64_t host_import_addr,
                             NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_create_view(NmV2Device *dev,
                                   uint64_t parent_id, uint32_t parent_gen,
                                   uint16_t parent_kind, uint16_t parent_flags,
                                   uint16_t view_kind, uint64_t byte_offset,
                                   uint64_t view_size_bytes, uint16_t pixel_format,
                                   uint32_t width, uint32_t height, uint32_t stride_bytes,
                                   NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_destroy(NmV2Device *dev, uint64_t token_id, uint32_t token_generation,
                               uint16_t token_kind, uint16_t token_flags);
int32_t nm_v2_resource_mark_cpu_written(NmV2Device *dev, uint64_t token_id,
                                        uint32_t token_generation, uint16_t token_kind,
                                        uint16_t token_flags);
int32_t nm_v2_resource_prepare_cpu_read(NmV2Device *dev, uint64_t token_id,
                                        uint32_t token_generation, uint16_t token_kind,
                                        uint16_t token_flags);

int32_t nm_v2_batch_create(NmV2Device *dev, NmV2CommandBatch **out_batch);
void nm_v2_batch_destroy(NmV2CommandBatch *batch);

int32_t nm_v2_batch_blit_fill_buffer(NmV2CommandBatch *batch, uint64_t dst_id, uint32_t dst_gen,
                                     uint16_t dst_kind, uint16_t dst_flags, uint64_t dst_offset,
                                     uint64_t size_bytes, uint32_t fill_dword);
int32_t nm_v2_batch_blit_copy_buffer(NmV2CommandBatch *batch, uint64_t src_id, uint32_t src_gen,
                                     uint16_t src_kind, uint16_t src_flags, uint64_t src_offset,
                                     uint64_t dst_id, uint32_t dst_gen, uint16_t dst_kind,
                                     uint16_t dst_flags, uint64_t dst_offset, uint64_t size_bytes);
int32_t nm_v2_batch_blit_copy_texture(NmV2CommandBatch *batch, uint64_t src_id, uint32_t src_gen,
                                      uint16_t src_kind, uint16_t src_flags, uint64_t dst_id,
                                      uint32_t dst_gen, uint16_t dst_kind, uint16_t dst_flags,
                                      uint32_t width, uint32_t height);
int32_t nm_v2_batch_bind_compute_pipeline(NmV2CommandBatch *batch, uint64_t shader_id,
                                          uint32_t shader_gen, uint16_t shader_kind,
                                          uint16_t shader_flags, uint64_t shader_offset,
                                          uint32_t constlen_vec4s, uint32_t full_regs,
                                          uint32_t half_regs, uint32_t branchstack);
int32_t nm_v2_batch_dispatch_compute(NmV2CommandBatch *batch, uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t lx, uint32_t ly, uint32_t lz,
                                     const uint64_t *bound_token_ids,
                                     const uint32_t *bound_token_gens,
                                     const uint16_t *bound_token_kinds,
                                     const uint64_t *bound_offsets,
                                     const uint32_t *bound_slots,
                                     uint32_t bound_count,
                                     const uint8_t *push_consts,
                                     uint32_t push_const_bytes);

int32_t nm_v2_batch_commit(NmV2Device *dev, NmV2CommandBatch *batch, uint64_t *out_fence_value);
int32_t nm_v2_wait_fence(NmV2Device *dev, uint64_t fence_value, uint64_t timeout_ns);

uint32_t nm_v2_required_linear_bytes_per_row(uint16_t pixel_format, uint32_t width);
uint32_t nm_v2_bytes_per_pixel(uint16_t pixel_format);
uint16_t nm_v2_map_mtl_pixel_format(uint64_t mtl_fmt);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_V2_FFI_H */
