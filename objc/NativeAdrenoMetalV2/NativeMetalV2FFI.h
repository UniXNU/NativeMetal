/* SPDX-License-Identifier: BSD-2-Clause-Patent */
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
    NM_V2_ERR_FAULT             = -6,
    NM_V2_ERR_TIMEOUT           = -10,
    NM_V2_ERR_NO_RESOURCES      = -11,
    NM_V2_ERR_DISPLAY_CANCELLED = -12,
    NM_V2_ERR_PANIC             = -99,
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

typedef struct NmV2ImportSeed {
    uint64_t token_id;
    uint32_t seed;
    uint32_t reserved;
} NmV2ImportSeed;

typedef struct NmV2TelemetrySnapshot {
    uint64_t gmem_pass_count;
    uint64_t sysmem_pass_count;
    uint64_t ubwc_alloc_count;
    uint64_t linear_alloc_count;
    uint64_t tiled_alloc_count;
    uint64_t ubwc_pass_count;
    uint64_t cache_clean_calls;
    uint64_t cache_clean_bytes;
    uint64_t cache_invalidate_calls;
    uint64_t cache_invalidate_bytes;
    uint64_t submit_count;
    uint64_t completed_count;
    uint64_t last_submit_ns;
    uint64_t last_complete_ns;
    uint64_t allocated_bytes;
    uint64_t resident_bytes;
    uint64_t inflight_bytes;
    uint64_t gmem_fused_pass_count;
    uint32_t active_resources;
    uint32_t inflight_batches;
} NmV2TelemetrySnapshot;

int32_t nm_v2_device_create(uint32_t accelerator_port, NmV2Device **out_dev);
// Exclusive shutdown. Only success consumes dev and proves mappings are gone.
// After a close failure isolate dev and its host storage. Only close may be retried.
int32_t nm_v2_device_destroy_checked(NmV2Device *dev);
void nm_v2_device_destroy(NmV2Device *dev);
uint32_t nm_v2_device_copy_last_error(NmV2Device *dev, char *buf, uint32_t buf_len);
int32_t nm_v2_device_get_info(NmV2Device *dev, NmV2DeviceInfo *out_info);
int32_t nm_v2_device_memory_stats(NmV2Device *dev, NmV2MemoryStats *out_stats);
int32_t nm_v2_device_get_telemetry(NmV2Device *dev, NmV2TelemetrySnapshot *out_snap);
int32_t nm_v2_device_reset_telemetry(NmV2Device *dev);
int32_t nm_v2_resource_wait_idle(NmV2Device *, uint64_t, uint32_t, uint16_t, uint16_t, uint64_t);
uint32_t nm_v2_batch_import_roots(NmV2Device *, const NmV2CommandBatch *, uint64_t *, uint32_t);
int32_t nm_v2_device_wait_idle(NmV2Device *dev, uint64_t timeout_ns);
int32_t nm_v2_device_set_priority(NmV2Device *dev, uint32_t foreground, uint32_t background);
int32_t nm_v2_device_purge_pools(NmV2Device *dev);
int32_t nm_v2_device_sweep_idle_pools(NmV2Device *dev, uint64_t max_idle_ms, uint64_t *out_next_retry_ms);
int32_t nm_v2_device_fence_state(NmV2Device *dev, uint64_t *out_submitted, uint64_t *out_completed);
uint32_t nm_v2_device_status_flags(NmV2Device *dev);
int32_t nm_v2_device_trim_on_pressure(NmV2Device *dev, uint32_t *out_under_pressure);
int32_t nm_v2_device_dpu_ubwc_scanout_mode(NmV2Device *dev);
/* The UBWC companion a producer in another process paired with a surface, for its consumer (kernel methods 22 and 23). out_layout:
 * pixel offset, pixel pitch, flag pitch. */
int32_t nm_v2_device_supports_companion_map(NmV2Device *dev);
int32_t nm_v2_map_ubwc_companion(NmV2Device *dev, uint64_t surface, uint64_t *out_address, uint64_t *out_bytes, uint32_t *out_layout);
int32_t nm_v2_unmap_ubwc_companion(NmV2Device *dev, uint64_t address);
int32_t nm_v2_device_supports_ubwc_companion_state(NmV2Device *dev);

int32_t nm_v2_resource_alloc(NmV2Device *dev, uint16_t kind, uint64_t size_bytes,
                             uint32_t align_bytes, uint16_t pixel_format, uint32_t width,
                             uint32_t height, uint32_t stride_bytes, uint64_t host_import_addr,
                             NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_alloc_with_layout(NmV2Device *dev, uint16_t kind, uint64_t size_bytes,
                                         uint32_t align_bytes, uint16_t pixel_format,
                                         uint16_t layout, uint32_t width, uint32_t height,
                                         uint32_t stride_bytes, uint64_t host_import_addr,
                                         NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_alloc_ex(NmV2Device *dev, uint16_t kind, uint64_t size_bytes,
                                uint32_t align_bytes, uint16_t pixel_format,
                                uint16_t layout, uint32_t width, uint32_t height,
                                uint32_t stride_bytes, uint64_t host_import_addr,
                                uint32_t gpu_access_mask,
                                uint32_t *out_gpu_access_mask,
                                NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_alloc_memoryless(NmV2Device *dev, uint16_t pixel_format,
                                        uint16_t layout, uint32_t width, uint32_t height,
                                        uint32_t sample_count, NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_set_sample_count(NmV2Device *dev, uint64_t token_id, uint32_t sample_count);
int32_t nm_v2_resource_set_ubwc_explicit(NmV2Device *dev, uint64_t token_id,
                                         uint64_t pixel_va, uint64_t flag_va,
                                         uint32_t flag_pitch, uint32_t flag_layer_size);
int32_t nm_v2_resource_create_view(NmV2Device *dev,
                                   uint64_t parent_id, uint32_t parent_gen,
                                   uint16_t parent_kind, uint16_t parent_flags,
                                   uint16_t view_kind, uint64_t byte_offset,
                                   uint64_t view_size_bytes, uint16_t pixel_format,
                                   uint32_t width, uint32_t height, uint32_t stride_bytes,
                                   NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_create_view_with_layout(NmV2Device *dev,
                                               uint64_t parent_id, uint32_t parent_gen,
                                               uint16_t parent_kind, uint16_t parent_flags,
                                               uint16_t view_kind, uint16_t view_layout,
                                               uint64_t byte_offset, uint64_t view_size_bytes,
                                               uint16_t pixel_format, uint32_t width,
                                               uint32_t height, uint32_t stride_bytes,
                                               NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_alloc_in_heap(NmV2Device *dev,
                                     uint64_t heap_id, uint32_t heap_gen,
                                     uint16_t heap_kind, uint16_t heap_flags,
                                     uint16_t res_kind, uint64_t byte_offset,
                                     uint64_t size_bytes, uint32_t align_bytes,
                                     uint16_t pixel_format, uint16_t layout,
                                     uint32_t width, uint32_t height, uint32_t stride_bytes,
                                     NmV2ResourceInfo *out_res);
int32_t nm_v2_resource_make_aliasable(NmV2Device *dev, uint64_t token_id, uint32_t token_generation,
                                      uint16_t token_kind, uint16_t token_flags);
int32_t nm_v2_resource_is_aliasable(NmV2Device *dev, uint64_t token_id, uint32_t token_generation,
                                    uint16_t token_kind, uint16_t token_flags,
                                    uint32_t *out_aliasable);
enum {
    NM_V2_DESTROY_FREED   = 0,
    NM_V2_DESTROY_PENDING = 1,
    NM_V2_DESTROY_FAILED  = 2,
};

int32_t nm_v2_resource_destroy(NmV2Device *dev, uint64_t token_id, uint32_t token_generation,
                               uint16_t token_kind, uint16_t token_flags);
int32_t nm_v2_resource_destroy_ex(NmV2Device *dev, uint64_t token_id, uint32_t token_generation,
                                  uint16_t token_kind, uint16_t token_flags,
                                  uint32_t *out_status);
int32_t nm_v2_link_scanout_address(NmV2Device *dev, uint64_t address,
                                   uint64_t comp_id, uint32_t comp_gen,
                                   uint16_t comp_kind, uint16_t comp_flags,
                                   uint32_t pixel_offset, uint32_t pixel_pitch,
                                   uint32_t flag_pitch, uint32_t total_bytes);
typedef struct NmV2VideoUbwcInfo {
    uint64_t comp_id;
    uint64_t generation;
    uint32_t format;          /* 1 = NV12_UBWC, 2 = TP10_UBWC */
    uint32_t width;
    uint32_t height;
    uint32_t total_bytes;
    uint32_t y_meta_size;     /* == y_pixel_offset */
    uint32_t y_stride;
    uint32_t y_meta_stride;
    uint32_t y_plane_size;
    uint32_t uv_meta_offset;
    uint32_t uv_pixel_offset;
    uint32_t uv_stride;
    uint32_t uv_meta_stride;
    uint32_t color_matrix;    /* 0=unspecified, 1=BT.601, 2=BT.2020, 3=BT.709 */
    uint32_t full_range;      /* 0=limited, 1=full */
    uint32_t transfer;        /* 0=SDR, 1=PQ, 2=HLG, 3=Linear */
    uint32_t reserved;
} NmV2VideoUbwcInfo;

int32_t nm_v2_query_video_ubwc(NmV2Device *dev, uint64_t anchor_id, uint32_t anchor_gen,
                               uint16_t anchor_kind, uint16_t anchor_flags,
                               NmV2VideoUbwcInfo *out_info);
int32_t nm_v2_import_video_ubwc(NmV2Device *dev, uint64_t anchor_id, uint32_t anchor_gen,
                                uint16_t anchor_kind, uint16_t anchor_flags,
                                uint64_t expected_comp_id,
                                NmV2ResourceInfo *out_res,
                                NmV2VideoUbwcInfo *out_info);
int32_t nm_v2_query_ubwc_companion_address(NmV2Device *dev, uint64_t address,
                                           uint64_t comp_id, uint32_t comp_gen,
                                           uint16_t comp_kind, uint16_t comp_flags,
                                           uint32_t pixel_offset, uint32_t pixel_pitch,
                                           uint32_t flag_pitch, uint32_t total_bytes);
int32_t nm_v2_device_has_quarantined_raw_bos(NmV2Device *dev);
int32_t nm_v2_resource_pair_ubwc_companion(NmV2Device *dev,
                                           uint64_t ios_id, uint32_t ios_gen,
                                           uint16_t ios_kind, uint16_t ios_flags,
                                           uint64_t comp_id, uint32_t comp_gen,
                                           uint16_t comp_kind, uint16_t comp_flags,
                                           uint32_t pixel_offset, uint32_t pixel_pitch,
                                           uint32_t flag_pitch, uint32_t total_bytes);
int32_t nm_v2_resource_pair_ubwc_companion_pending(NmV2Device *dev,
                                                   uint64_t ios_id, uint32_t ios_gen,
                                                   uint16_t ios_kind, uint16_t ios_flags,
                                                   uint64_t comp_id, uint32_t comp_gen,
                                                   uint16_t comp_kind, uint16_t comp_flags,
                                                   uint32_t pixel_offset, uint32_t pixel_pitch,
                                                   uint32_t flag_pitch, uint32_t total_bytes,
                                                   uint64_t ubwc_gen);
int32_t nm_v2_resource_commit_ubwc_companion(NmV2Device *dev,
                                             uint64_t ios_id, uint32_t ios_gen,
                                             uint16_t ios_kind, uint16_t ios_flags,
                                             uint64_t ubwc_gen);
int32_t nm_v2_resource_invalidate_ubwc_companion(NmV2Device *dev,
                                                 uint64_t ios_id, uint32_t ios_gen,
                                                 uint16_t ios_kind, uint16_t ios_flags,
                                                 uint64_t ubwc_gen);
int32_t nm_v2_resource_unpair_ubwc_anchor(NmV2Device *dev,
                                          uint64_t ios_id, uint32_t ios_gen,
                                          uint16_t ios_kind, uint16_t ios_flags);
int32_t nm_v2_unpair_ubwc_anchor_address(NmV2Device *dev, uint64_t address);
int32_t nm_v2_resource_set_iosurface_id(NmV2Device *dev,
                                        uint64_t ios_id, uint32_t ios_gen,
                                        uint16_t ios_kind, uint16_t ios_flags,
                                        uint32_t iosurface_id);
int32_t nm_v2_resource_mark_cpu_written(NmV2Device *dev, uint64_t token_id,
                                        uint32_t token_generation, uint16_t token_kind,
                                        uint16_t token_flags);
int32_t nm_v2_resources_mark_cpu_written_batch(NmV2Device *dev, const NmV2ResourceInfo *infos,
                                               size_t count);
int32_t nm_v2_resource_mark_cpu_written_range(NmV2Device *dev, uint64_t token_id,
                                              uint32_t token_generation, uint16_t token_kind,
                                              uint16_t token_flags,
                                              uint64_t byte_offset, uint64_t byte_len);
int32_t nm_v2_resource_prepare_cpu_read(NmV2Device *dev, uint64_t token_id,
                                        uint32_t token_generation, uint16_t token_kind,
                                        uint16_t token_flags);
int32_t nm_v2_resource_is_gpu_dirty(NmV2Device *dev, uint64_t token_id,
                                    uint32_t token_generation, uint16_t token_kind,
                                    uint16_t token_flags);
int32_t nm_v2_resource_is_self_gpu_dirty(NmV2Device *dev, uint64_t token_id,
                                         uint32_t token_generation, uint16_t token_kind,
                                         uint16_t token_flags);
int32_t nm_v2_batch_prepend_copy_buffer(NmV2CommandBatch *batch,
                                        uint64_t src_id, uint32_t src_gen,
                                        uint16_t src_kind, uint16_t src_flags,
                                        uint64_t src_offset,
                                        uint64_t dst_id, uint32_t dst_gen,
                                        uint16_t dst_kind, uint16_t dst_flags,
                                        uint64_t dst_offset,
                                        uint64_t size_bytes);
int32_t nm_v2_batch_has_write_to(NmV2Device *dev, NmV2CommandBatch *batch, uint64_t token_id);
int32_t nm_v2_batch_has_write_to_any_exact(NmV2Device *dev, NmV2CommandBatch *batch,
                                           const uint64_t *token_ids, uint32_t count);
int32_t nm_v2_token_never_gpu_written(NmV2Device *dev, uint64_t token_id);
int32_t nm_v2_tokens_never_gpu_written_exact(NmV2Device *dev, const uint64_t *token_ids,
                                             uint32_t count);
int32_t nm_v2_batch_snapshot_write_root_bloom(NmV2Device *dev, NmV2CommandBatch *batch,
                                              uint64_t *out_bloom8);

int32_t nm_v2_batch_create(NmV2Device *dev, NmV2CommandBatch **out_batch);
void nm_v2_batch_destroy(NmV2CommandBatch *batch);
uint32_t nm_v2_batch_op_count(const NmV2CommandBatch *batch);
int32_t nm_v2_batch_merge_from(NmV2CommandBatch *dst, NmV2CommandBatch *src);

int32_t nm_v2_batch_blit_fill_buffer(NmV2CommandBatch *batch, uint64_t dst_id, uint32_t dst_gen,
                                     uint16_t dst_kind, uint16_t dst_flags, uint64_t dst_offset,
                                     uint64_t size_bytes, uint32_t fill_dword);
int32_t nm_v2_batch_blit_copy_buffer(NmV2CommandBatch *batch, uint64_t src_id, uint32_t src_gen,
                                     uint16_t src_kind, uint16_t src_flags, uint64_t src_offset,
                                     uint64_t dst_id, uint32_t dst_gen, uint16_t dst_kind,
                                     uint16_t dst_flags, uint64_t dst_offset, uint64_t size_bytes);
int32_t nm_v2_batch_blit_copy_buffer_before_active_pass(
    NmV2CommandBatch *batch, uint64_t src_id, uint32_t src_gen, uint16_t src_kind,
    uint16_t src_flags, uint64_t src_offset, uint64_t dst_id, uint32_t dst_gen, uint16_t dst_kind,
    uint16_t dst_flags, uint64_t dst_offset, uint64_t size_bytes);
int32_t nm_v2_batch_blit_copy_texture(NmV2CommandBatch *batch, uint64_t src_id, uint32_t src_gen,
                                      uint16_t src_kind, uint16_t src_flags, uint64_t dst_id,
                                      uint32_t dst_gen, uint16_t dst_kind, uint16_t dst_flags,
                                      uint32_t width, uint32_t height);
int32_t nm_v2_batch_blit_copy_texture_rotated(NmV2CommandBatch *batch, uint64_t src_id,
                                              uint32_t src_gen, uint16_t src_kind,
                                              uint16_t src_flags, uint64_t dst_id, uint32_t dst_gen,
                                              uint16_t dst_kind, uint16_t dst_flags, uint32_t width,
                                              uint32_t height, uint32_t rot_mode);
int32_t nm_v2_batch_blit_copy_texture_rect(
    NmV2CommandBatch *batch,
    uint64_t src_id, uint32_t src_gen, uint16_t src_kind, uint16_t src_flags,
    uint64_t src_byte_offset, uint32_t src_width, uint32_t src_height, uint32_t src_stride,
    uint32_t src_x, uint32_t src_y,
    uint64_t dst_id, uint32_t dst_gen, uint16_t dst_kind, uint16_t dst_flags,
    uint64_t dst_byte_offset, uint32_t dst_width, uint32_t dst_height, uint32_t dst_stride,
    uint32_t dst_x, uint32_t dst_y,
    uint32_t copy_width, uint32_t copy_height);
int32_t nm_v2_batch_bind_compute_pipeline(NmV2CommandBatch *batch, uint64_t shader_id,
                                          uint32_t shader_gen, uint16_t shader_kind,
                                          uint16_t shader_flags, uint64_t shader_offset,
                                          uint32_t constlen_vec4s, uint32_t full_regs,
                                          uint32_t half_regs, uint32_t branchstack);
int32_t nm_v2_batch_bind_compute_pipeline_ex(NmV2CommandBatch *batch, uint64_t shader_id,
                                             uint32_t shader_gen, uint16_t shader_kind,
                                             uint16_t shader_flags, uint64_t shader_offset,
                                             uint32_t constlen_vec4s, uint32_t full_regs,
                                             uint32_t half_regs, uint32_t branchstack,
                                             uint32_t instrlen, uint32_t shared_size_bytes,
                                             uint32_t threadsize_mode, uint32_t reflect_flags,
                                             uint32_t local_id_regid, uint32_t wgid_constid,
                                             uint32_t wgsize_constid, uint32_t wgoffset_constid);
int32_t nm_v2_batch_bind_compute_pipeline_ex2(NmV2CommandBatch *batch, uint64_t shader_id,
                                              uint32_t shader_gen, uint16_t shader_kind,
                                              uint16_t shader_flags, uint64_t shader_offset,
                                              uint32_t constlen_vec4s, uint32_t full_regs,
                                              uint32_t half_regs, uint32_t branchstack,
                                              uint32_t instrlen, uint32_t shared_size_bytes,
                                              uint32_t threadsize_mode, uint32_t reflect_flags,
                                              uint32_t local_id_regid, uint32_t wgid_constid,
                                              uint32_t wgsize_constid, uint32_t wgoffset_constid,
                                              uint64_t pvt_id, uint32_t pvt_gen,
                                              uint16_t pvt_kind, uint16_t pvt_flags,
                                              uint32_t pvtmem_size_per_item,
                                              uint32_t pvtmem_total_size,
                                              uint32_t pvtmem_stack_offset,
                                              uint32_t pvtmem_per_wave);
int32_t nm_v2_batch_set_compute_bindless(NmV2CommandBatch *batch, uint32_t slot,
                                         uint64_t pool_id, uint32_t pool_gen,
                                         uint16_t pool_kind, uint16_t pool_flags);
int32_t nm_v2_batch_set_compute_bindless_ex(NmV2CommandBatch *batch, uint32_t slot,
                                            uint64_t pool_id, uint32_t pool_gen,
                                            uint16_t pool_kind, uint16_t pool_flags,
                                            const uint64_t *ref_ids, const uint32_t *ref_gens,
                                            const uint16_t *ref_kinds, const uint16_t *ref_flags,
                                            const uint8_t *ref_is_write, uint32_t ref_count);
int32_t nm_v2_batch_set_compute_bindless_at(NmV2CommandBatch *batch, uint32_t slot,
                                            uint64_t pool_id, uint32_t pool_gen,
                                            uint16_t pool_kind, uint16_t pool_flags,
                                            uint64_t pool_offset, uint64_t pool_slice_bytes,
                                            const uint64_t *ref_ids, const uint32_t *ref_gens,
                                            const uint16_t *ref_kinds, const uint16_t *ref_flags,
                                            const uint8_t *ref_is_write, uint32_t ref_count);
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
int32_t nm_v2_batch_dispatch_compute_ex(NmV2CommandBatch *batch, uint32_t gx, uint32_t gy, uint32_t gz,
                                        uint32_t lx, uint32_t ly, uint32_t lz,
                                        const uint64_t *bound_token_ids,
                                        const uint32_t *bound_token_gens,
                                        const uint16_t *bound_token_kinds,
                                        const uint64_t *bound_offsets,
                                        const uint32_t *bound_slots,
                                        const uint8_t *bound_is_write,
                                        uint32_t bound_count,
                                        const uint8_t *push_consts,
                                        uint32_t push_const_bytes);
int32_t nm_v2_batch_dispatch_compute_unaligned_ex(NmV2CommandBatch *batch, uint32_t gx, uint32_t gy, uint32_t gz,
                                                  uint32_t lx, uint32_t ly, uint32_t lz,
                                                  uint32_t last_lx, uint32_t last_ly, uint32_t last_lz,
                                                  const uint64_t *bound_token_ids,
                                                  const uint32_t *bound_token_gens,
                                                  const uint16_t *bound_token_kinds,
                                                  const uint64_t *bound_offsets,
                                                  const uint32_t *bound_slots,
                                                  const uint8_t *bound_is_write,
                                                  uint32_t bound_count,
                                                  const uint8_t *push_consts,
                                                  uint32_t push_const_bytes);

typedef struct NmV2RenderAttachmentDesc {
    uint64_t token_id;
    uint32_t token_generation;
    uint16_t token_kind;
    uint16_t token_flags;
    uint32_t load_action;
    uint32_t store_action;
    uint32_t clear_value[4];
} NmV2RenderAttachmentDesc;

#define NM_V2_STENCIL_LOAD_SHIFT       0u
#define NM_V2_STENCIL_LOAD_MASK        0x3u
#define NM_V2_STENCIL_STORE_SHIFT      2u
#define NM_V2_STENCIL_STORE_MASK       0x3u
#define NM_V2_STENCIL_FLAG_HAS_ACTIONS      (1u << 4)
#define NM_V2_STENCIL_FLAG_SEPARATE_STENCIL (1u << 6)

typedef struct NmV2RenderPassDesc {
    NmV2RenderAttachmentDesc colors[8];
    NmV2RenderAttachmentDesc depth_stencil;
    uint32_t color_count;
    uint32_t has_depth_stencil;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t sample_count;
    uint32_t render_mode;
    uint32_t stencil_clear_value;
    uint32_t stencil_flags;
} NmV2RenderPassDesc;

typedef struct NmV2RenderPipelineDesc {
    uint64_t vs_token_id;
    uint32_t vs_token_generation;
    uint16_t vs_token_kind;
    uint16_t vs_token_flags;
    uint64_t vs_offset;
    uint32_t vs_constlen_vec4s;
    uint32_t vs_instrlen;
    uint32_t vs_full_regs;
    uint32_t vs_half_regs;
    uint32_t vs_branchstack;
    uint32_t vs_flags;
    uint64_t fs_token_id;
    uint32_t fs_token_generation;
    uint16_t fs_token_kind;
    uint16_t fs_token_flags;
    uint64_t fs_offset;
    uint32_t fs_constlen_vec4s;
    uint32_t fs_instrlen;
    uint32_t fs_full_regs;
    uint32_t fs_half_regs;
    uint32_t fs_branchstack;
    uint32_t fs_flags;
    uint32_t vpc_stride;
    uint32_t pos_loc;
    uint32_t psize_loc;
    uint32_t num_nonpos_var;
    uint32_t vs_out_count;
    uint32_t vfd_vertex_regid;
    uint32_t vfd_instance_regid;
    uint32_t ps_ij_persp_pixel_regid;
    uint32_t vs_out_reg[4];
    uint32_t vs_vpc_dst[4];
    uint32_t cull_mode;
    uint32_t front_facing_cw;
    uint32_t sample_count;
    uint32_t color_write_mask;
    uint32_t blend_enable;
    uint32_t src_rgb_factor;
    uint32_t dst_rgb_factor;
    uint32_t rgb_blend_op;
    uint32_t src_alpha_factor;
    uint32_t dst_alpha_factor;
    uint32_t alpha_blend_op;
    uint32_t mrt0_format;
    uint32_t ps_output_regid;
    uint32_t ps_sysval_regs;
} NmV2RenderPipelineDesc;

typedef struct NmV2VertexBindingDesc {
    uint64_t token_id;
    uint32_t token_generation;
    uint16_t token_kind;
    uint16_t token_flags;
    uint64_t offset;
    uint32_t stride;
    uint32_t per_instance;
} NmV2VertexBindingDesc;

typedef struct NmV2VertexAttrDesc {
    uint32_t buffer_index;
    uint32_t offset;
    uint32_t vertex_format;
    uint32_t dst_regid; /* register [7:0], compmask [11:8], float input [12] */
} NmV2VertexAttrDesc;

typedef struct NmV2ViewportScissorEntry {
    float origin_x;
    float origin_y;
    float width;
    float height;
    float znear;
    float zfar;
    uint32_t scissor_x;
    uint32_t scissor_y;
    uint32_t scissor_w;
    uint32_t scissor_h;
    uint32_t viewport_index;
    uint32_t flags;
} NmV2ViewportScissorEntry;

#define NM_V2_VIEWPORT_DEPTH_CLIP_NEG1_TO_1    (1u << 0)
#define NM_V2_DEPTH_BIAS_DEPTH_CLIP_NEG1_TO_1  (1u << 6)
#define NM_V2_DEPTH_BIAS_VP_XFORM_DISABLE      (1u << 7)

int32_t nm_v2_batch_begin_render_pass(NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc);
int32_t nm_v2_batch_begin_render_pass_ex(NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc,
                                         const NmV2RenderAttachmentDesc *resolve_color0);
int32_t nm_v2_batch_set_color_store_action(NmV2CommandBatch *batch, uint32_t color_index,
                                           uint32_t store_action,
                                           const NmV2RenderAttachmentDesc *resolve_desc);
int32_t nm_v2_batch_set_depth_store_action(NmV2CommandBatch *batch, uint32_t store_action);
int32_t nm_v2_batch_set_depth_store_action_ex(NmV2CommandBatch *batch, uint32_t store_action,
                                              const NmV2RenderAttachmentDesc *resolve_desc);
int32_t nm_v2_batch_set_stencil_store_action(NmV2CommandBatch *batch, uint32_t store_action);
int32_t nm_v2_batch_set_stencil_store_action_ex(NmV2CommandBatch *batch, uint32_t store_action,
                                                const NmV2RenderAttachmentDesc *resolve_desc);
int32_t nm_v2_batch_end_render_pass(NmV2CommandBatch *batch);
int32_t nm_v2_batch_bind_render_pipeline(NmV2CommandBatch *batch, const NmV2RenderPipelineDesc *desc);
int32_t nm_v2_batch_set_viewport_scissor(NmV2CommandBatch *batch, float origin_x, float origin_y,
                                         float width, float height, float znear, float zfar,
                                         uint32_t scissor_x, uint32_t scissor_y,
                                         uint32_t scissor_w, uint32_t scissor_h,
                                         uint32_t viewport_index);
int32_t nm_v2_batch_set_viewports_scissors(NmV2CommandBatch *batch,
                                           const NmV2ViewportScissorEntry *entries,
                                           uint32_t count);
int32_t nm_v2_batch_present_drawable(NmV2CommandBatch *batch, uint64_t target_id,
                                     uint32_t target_gen, uint16_t target_kind,
                                     uint16_t target_flags);
int32_t nm_v2_batch_set_vertex_buffers(NmV2CommandBatch *batch,
                                       const NmV2VertexBindingDesc *bindings, uint32_t binding_count,
                                       const NmV2VertexAttrDesc *attrs, uint32_t attr_count);
int32_t nm_v2_batch_set_vertex_buffers_ex(NmV2CommandBatch *batch,
                                          const NmV2VertexBindingDesc *bindings,
                                          const uint64_t *binding_sizes, uint32_t binding_count,
                                          const NmV2VertexAttrDesc *attrs, uint32_t attr_count);
int32_t nm_v2_batch_set_depth_stencil(NmV2CommandBatch *batch, uint32_t depth_test_enable,
                                      uint32_t depth_write_enable, uint32_t depth_compare_func,
                                      uint32_t stencil_enable, uint8_t stencil_read_mask,
                                      uint8_t stencil_write_mask, uint8_t stencil_ref);
int32_t nm_v2_batch_set_depth_stencil_ex(NmV2CommandBatch *batch, uint32_t depth_test_enable,
                                         uint32_t depth_write_enable, uint32_t depth_compare_func,
                                         uint32_t stencil_enable, uint32_t stencil_front_word,
                                         uint32_t stencil_back_word, uint8_t front_read_mask,
                                         uint8_t back_read_mask, uint8_t front_write_mask,
                                         uint8_t back_write_mask, uint8_t front_ref,
                                         uint8_t back_ref);
int32_t nm_v2_batch_set_blend_color(NmV2CommandBatch *batch, float r, float g, float b, float a);
int32_t nm_v2_batch_set_graphics_constants(NmV2CommandBatch *batch, uint32_t stage,
                                           uint32_t dst_off_vec4s, const uint8_t *data,
                                           uint32_t byte_len);
int32_t nm_v2_batch_set_graphics_constants_indirect(NmV2CommandBatch *batch, uint32_t stage,
                                                    uint32_t dst_off_vec4s,
                                                    uint64_t buf_id, uint32_t buf_gen,
                                                    uint16_t buf_kind, uint16_t buf_flags,
                                                    uint64_t offset, uint32_t num_vec4s);
int32_t nm_v2_batch_set_graphics_bindless(NmV2CommandBatch *batch, uint32_t slot,
                                          uint64_t pool_id, uint32_t pool_gen,
                                          uint16_t pool_kind, uint16_t pool_flags);
int32_t nm_v2_batch_set_graphics_bindless_pair(NmV2CommandBatch *batch,
                                               uint32_t slot0, uint64_t pool0_id, uint32_t pool0_gen,
                                               uint16_t pool0_kind, uint16_t pool0_flags,
                                               uint32_t slot1, uint64_t pool1_id, uint32_t pool1_gen,
                                               uint16_t pool1_kind, uint16_t pool1_flags);
int32_t nm_v2_batch_set_graphics_bindless_ex(NmV2CommandBatch *batch, uint32_t slot,
                                             uint64_t pool_id, uint32_t pool_gen,
                                             uint16_t pool_kind, uint16_t pool_flags,
                                             const uint64_t *ref_ids, const uint32_t *ref_gens,
                                             const uint16_t *ref_kinds, const uint16_t *ref_flags,
                                             const uint8_t *ref_is_write, uint32_t ref_count);
int32_t nm_v2_batch_set_graphics_bindless_at(NmV2CommandBatch *batch, uint32_t slot,
                                             uint64_t pool_id, uint32_t pool_gen,
                                             uint16_t pool_kind, uint16_t pool_flags,
                                             uint64_t pool_offset, uint64_t pool_slice_bytes,
                                             const uint64_t *ref_ids, const uint32_t *ref_gens,
                                             const uint16_t *ref_kinds, const uint16_t *ref_flags,
                                             const uint8_t *ref_is_write, uint32_t ref_count);
int32_t nm_v2_batch_set_shader_ubo(NmV2CommandBatch *batch, uint32_t stage, uint32_t ubo_idx,
                                   uint64_t buf_id, uint32_t buf_gen, uint16_t buf_kind,
                                   uint16_t buf_flags, uint64_t offset, uint64_t size_bytes);

typedef struct NmV2FsPrefetchCmdDesc {
    uint16_t samp_bindless_id;
    uint16_t tex_bindless_id;
    uint8_t src;
    uint8_t samp_id;
    uint8_t tex_id;
    uint8_t dst;
    uint8_t wrmask;
    uint8_t half_precision;
    uint8_t bindless;
    uint8_t cmd;
    uint32_t reserved;
} NmV2FsPrefetchCmdDesc;

typedef struct NmV2FsPrefetchDesc {
    uint32_t count;
    uint32_t ij_write_disable;
    uint32_t end_of_quad;
    uint32_t reserved;
    NmV2FsPrefetchCmdDesc cmds[4];
} NmV2FsPrefetchDesc;

int32_t nm_v2_batch_set_fs_prefetch(NmV2CommandBatch *batch, const NmV2FsPrefetchDesc *desc);
int32_t nm_v2_pipeline_cache_key_digest(const char *compiler_rev, uint32_t shader_abi,
                                        const uint8_t shader_hash[32],
                                        const uint8_t fc_hash[32],
                                        const uint16_t *attachment_formats,
                                        uint32_t attachment_format_count,
                                        uint32_t sample_count,
                                        const uint8_t resource_layout_hash[32],
                                        const uint8_t specialization_hash[32],
                                        uint64_t driver_feature_bits,
                                        uint32_t missing_linked_function_count,
                                        uint8_t out_digest[16]);
int32_t nm_v2_pipeline_cache_key_digest_ex(const char *compiler_rev, uint32_t shader_abi,
                                           const uint8_t shader_hash[32],
                                           const uint8_t fc_hash[32],
                                           const uint16_t *attachment_formats,
                                           uint32_t attachment_format_count,
                                           uint32_t sample_count,
                                           const uint8_t *linked_hashes_32,
                                           uint32_t linked_hash_count,
                                           const uint8_t resource_layout_hash[32],
                                           const uint8_t specialization_hash[32],
                                           uint64_t driver_feature_bits,
                                           uint32_t missing_linked_function_count,
                                           uint8_t out_digest[16]);
int32_t nm_v2_batch_draw_primitives(NmV2CommandBatch *batch, uint32_t prim_type,
                                    uint32_t vertex_start, uint32_t vertex_count,
                                    uint32_t instance_count, uint32_t base_instance);
#define NM_PRIM_RESTART_FLAG_DISABLE      (1u << 0)
#define NM_PRIM_RESTART_FLAG_CUSTOM_INDEX (1u << 1)

int32_t nm_v2_batch_draw_indexed_primitives(NmV2CommandBatch *batch, uint32_t prim_type,
                                            uint64_t idx_id, uint32_t idx_gen, uint16_t idx_kind,
                                            uint16_t idx_flags, uint64_t idx_offset,
                                            uint32_t index_type, uint32_t index_count,
                                            uint32_t instance_count, int32_t vertex_offset,
                                            uint32_t base_instance);
int32_t nm_v2_batch_draw_indexed_primitives_ex(NmV2CommandBatch *batch, uint32_t prim_type,
                                               uint64_t idx_id, uint32_t idx_gen, uint16_t idx_kind,
                                               uint16_t idx_flags, uint64_t idx_offset,
                                               uint32_t index_type, uint32_t index_count,
                                               uint32_t instance_count, int32_t vertex_offset,
                                               uint32_t base_instance,
                                               uint32_t prim_restart_flags,
                                               uint32_t prim_restart_index);

/* Phase 3 Layer 6 + Layer 7: Indirect Draw/Compute, Linear Mipmap Layout/Gen,
 * Heap Residency (`useResource`/`useHeap`), Events/Fences, and Multi-MRT (1..8). */
typedef struct NmV2LinearMipLayout {
    uint32_t width0;
    uint32_t height0;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t cpp;
    uint32_t pitchalign_shift;
    uint32_t level_offset[15];
    uint32_t level_pitch[15];
    uint32_t level_size[15];
    uint32_t layer_size_bytes;
    uint64_t total_bo_bytes;
} NmV2LinearMipLayout;

typedef struct NmV2RenderPipelineMrtState {
    uint16_t pixel_format;
    uint8_t color_write_mask;
    uint8_t blend_enable;
    uint8_t src_rgb_factor;
    uint8_t dst_rgb_factor;
    uint8_t rgb_blend_op;
    uint8_t src_alpha_factor;
    uint8_t dst_alpha_factor;
    uint8_t alpha_blend_op;
    uint8_t ps_output_regid;
    uint8_t ps_output_half;
    uint32_t reserved;
} NmV2RenderPipelineMrtState;

typedef struct NmV2RenderPipelineMrtExt {
    uint32_t mrt_count;
    uint32_t fs_depth_regid;
    uint32_t fs_smask_regid;
    uint32_t flags;
    NmV2RenderPipelineMrtState mrts[8];
} NmV2RenderPipelineMrtExt;

/* P0-1: Full 32-output VS->VPC->FS linkage + A740 FS sysval extension (264 bytes, 0 padding). */
typedef struct NmV2RenderPipelineLinkageExt {
    uint32_t flags;
    uint32_t sp_out_reg_count;
    uint32_t sp_vpc_dst_count;
    uint32_t layer_loc;
    uint32_t viewport_loc;
    uint32_t primid_loc;
    uint32_t viewid_loc;
    uint32_t fs_fragcoord_compmask;
    uint32_t fs_face_regid;
    uint32_t fs_sample_id_regid;
    uint32_t fs_sample_mask_in_regid;
    uint32_t fs_coord_xy_regid;
    uint32_t fs_coord_zw_regid;
    uint32_t fs_stencilref_regid;
    uint32_t fs_ij_regid[7];
    uint32_t reserved;
    uint32_t vs_out_reg[16];
    uint32_t vs_vpc_dst[8];
    uint32_t vpc_interp_mode[8];
    uint32_t vpc_ps_repl_mode[8];
    uint32_t varmask[4];
} NmV2RenderPipelineLinkageExt;

int32_t nm_v2_compute_linear_mip_layout(uint32_t width0, uint32_t height0, uint16_t pixel_format,
                                        uint32_t mip_levels, uint32_t array_layers,
                                        NmV2LinearMipLayout *out_layout);
int32_t nm_v2_compute_tiled63_mip_layout(uint32_t width0, uint32_t height0, uint16_t pixel_format,
                                         uint32_t mip_levels, uint32_t array_layers,
                                         NmV2LinearMipLayout *out_layout);
typedef struct NmV2UseResourceItem {
    uint64_t token_id;
    uint32_t token_gen;
    uint16_t token_kind;
    uint16_t token_flags;
    uint32_t usage_flags;
    uint32_t reserved;
} NmV2UseResourceItem;

int32_t nm_v2_batch_use_resource(NmV2CommandBatch *batch, uint64_t res_id, uint32_t res_gen,
                                 uint16_t res_kind, uint16_t res_flags, uint32_t is_write);
int32_t nm_v2_batch_use_resources_batch(NmV2CommandBatch *batch,
                                        const NmV2UseResourceItem *items,
                                        uint32_t count);
int32_t nm_v2_batch_set_compute_concurrent(NmV2CommandBatch *batch, uint32_t concurrent);
int32_t nm_v2_batch_dispatch_compute_indirect(NmV2CommandBatch *batch,
                                              uint64_t ind_id, uint32_t ind_gen,
                                              uint16_t ind_kind, uint16_t ind_flags,
                                              uint64_t ind_offset,
                                              uint32_t lx, uint32_t ly, uint32_t lz,
                                              uint32_t num_wg_constid,
                                              const uint64_t *bound_token_ids,
                                              const uint32_t *bound_token_gens,
                                              const uint16_t *bound_token_kinds,
                                              const uint64_t *bound_offsets,
                                              const uint32_t *bound_slots,
                                              uint32_t bound_count,
                                              const uint8_t *push_consts,
                                              uint32_t push_const_bytes);
int32_t nm_v2_batch_draw_primitives_indirect(NmV2CommandBatch *batch, uint32_t prim_type,
                                             uint64_t ind_id, uint32_t ind_gen,
                                             uint16_t ind_kind, uint16_t ind_flags,
                                             uint64_t ind_offset, uint32_t draw_count,
                                             uint32_t stride);
int32_t nm_v2_batch_draw_indexed_primitives_indirect(NmV2CommandBatch *batch, uint32_t prim_type,
                                                     uint64_t idx_id, uint32_t idx_gen,
                                                     uint16_t idx_kind, uint16_t idx_flags,
                                                     uint64_t idx_offset, uint32_t index_type,
                                                     uint64_t ind_id, uint32_t ind_gen,
                                                     uint16_t ind_kind, uint16_t ind_flags,
                                                     uint64_t ind_offset, uint32_t draw_count,
                                                     uint32_t stride);
int32_t nm_v2_batch_draw_indexed_primitives_indirect_ex(NmV2CommandBatch *batch, uint32_t prim_type,
                                                        uint64_t idx_id, uint32_t idx_gen,
                                                        uint16_t idx_kind, uint16_t idx_flags,
                                                        uint64_t idx_offset, uint32_t index_type,
                                                        uint64_t ind_id, uint32_t ind_gen,
                                                        uint16_t ind_kind, uint16_t ind_flags,
                                                        uint64_t ind_offset, uint32_t draw_count,
                                                        uint32_t stride,
                                                        uint32_t prim_restart_flags,
                                                        uint32_t prim_restart_index);
int32_t nm_v2_batch_blit_generate_mipmaps(NmV2CommandBatch *batch, uint64_t tex_id,
                                          uint32_t tex_gen, uint16_t tex_kind, uint16_t tex_flags,
                                          uint32_t mip_levels, uint32_t array_layers);
int32_t nm_v2_batch_signal_event(NmV2CommandBatch *batch, uint64_t ev_id, uint32_t ev_gen,
                                 uint16_t ev_kind, uint16_t ev_flags, uint64_t ev_offset,
                                 uint64_t value);
/* Write the GPU CP_ALWAYS_ON_COUNTER (64-bit, 19.2 MHz) to dst + dst_offset (8-byte aligned). */
int32_t nm_v2_batch_write_timestamp(NmV2CommandBatch *batch, uint64_t dst_id, uint32_t dst_gen,
                                    uint16_t dst_kind, uint16_t dst_flags, uint64_t dst_offset);
int32_t nm_v2_batch_wait_event(NmV2CommandBatch *batch, uint64_t ev_id, uint32_t ev_gen,
                               uint16_t ev_kind, uint16_t ev_flags, uint64_t ev_offset,
                               uint64_t value, uint32_t gpu_poll);
/* Stage masks matching schema/include/native_metal/fence_contract.h (NmStageMask). */
#define NM_V2_STAGE_TOP_OF_PIPE   (1u << 0)
#define NM_V2_STAGE_VERTEX        (1u << 1)
#define NM_V2_STAGE_FRAGMENT      (1u << 2)
#define NM_V2_STAGE_COMPUTE       (1u << 3)
#define NM_V2_STAGE_BLIT          (1u << 4)
#define NM_V2_STAGE_COLOR_OUTPUT  (1u << 5)
#define NM_V2_STAGE_DEPTH_STENCIL (1u << 6)
#define NM_V2_STAGE_HOST          (1u << 7)
#define NM_V2_STAGE_ALL_COMMANDS  0xFFu

int32_t nm_v2_batch_fence_sync(NmV2CommandBatch *batch, uint32_t is_signal);
int32_t nm_v2_batch_fence_sync_scoped(NmV2CommandBatch *batch, uint32_t is_signal,
                                      uint32_t src_stages, uint32_t dst_stages,
                                      uint32_t res_hints);
int32_t nm_v2_batch_begin_render_pass_mrt(NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc,
                                          const NmV2RenderAttachmentDesc *resolves_8,
                                          uint32_t resolve_mask);
int32_t nm_v2_batch_bind_render_pipeline_mrt(NmV2CommandBatch *batch,
                                             const NmV2RenderPipelineDesc *desc,
                                             const NmV2RenderPipelineMrtExt *mrt_ext);
int32_t nm_v2_batch_bind_render_pipeline_full(NmV2CommandBatch *batch,
                                              const NmV2RenderPipelineDesc *desc,
                                              const NmV2RenderPipelineMrtExt *mrt_ext,
                                              const NmV2RenderPipelineLinkageExt *linkage_ext);

/* Astra Pass A/C2/D additive extensions: VS/FS PVT_MEM, VS driver params, clip distances,
 * alpha-to-coverage/one, rasterizer discard, fill mode, indirect CS scratch, array RT, barrier. */
#define NM_V2_RP_EXT2_VS_PVT_PER_WAVE    (1u << 0)
#define NM_V2_RP_EXT2_FS_PVT_PER_WAVE    (1u << 1)
#define NM_V2_RP_EXT2_HAS_PSIZE          (1u << 2)
#define NM_V2_RP_EXT2_ALPHA_TO_COVERAGE  (1u << 3)
#define NM_V2_RP_EXT2_ALPHA_TO_ONE       (1u << 4)
#define NM_V2_RP_EXT2_RASTER_DISCARD     (1u << 5)
#define NM_V2_RP_EXT2_LOGIC_OP_ENABLE    (1u << 6)
#define NM_V2_RP_EXT2_DEPTH_CLIP_NEG1_TO_1 (1u << 7)
#define NM_V2_RP_EXT2_LOGIC_OP_SHIFT     8u
#define NM_V2_RP_EXT2_LOGIC_OP_MASK      (0xFu << NM_V2_RP_EXT2_LOGIC_OP_SHIFT)

typedef struct NmV2RenderPipelineExt2 {
    uint64_t vs_pvtmem_va;
    uint64_t fs_pvtmem_va;
    uint32_t vs_pvtmem_size_per_item;
    uint32_t vs_pvtmem_total_size;
    uint32_t fs_pvtmem_size_per_item;
    uint32_t fs_pvtmem_total_size;
    uint32_t vs_driver_param_offset_vec4;
    uint32_t vs_driver_param_dwords;
    uint32_t clip_mask;
    uint32_t clip_dist_03_loc;
    uint32_t clip_dist_47_loc;
    uint32_t ext2_flags;
    uint32_t reserved0;
    uint32_t reserved1;
} NmV2RenderPipelineExt2;

typedef struct NmV2VisibilityPassDesc {
    uint64_t buffer_id;
    uint32_t buffer_gen;
    uint16_t buffer_kind;
    uint16_t buffer_flags;
    uint32_t visibility_result_type; /* NmVisibilityResultType: 0=Reset, 1=Accumulate */
    uint32_t reserved;
    uint64_t scratch_id;
    uint32_t scratch_gen;
    uint16_t scratch_kind;
    uint16_t scratch_flags;
    uint64_t scratch_va;
    uint32_t scratch_bytes;
    uint32_t scratch_reserved;
} NmV2VisibilityPassDesc;

int32_t nm_v2_batch_begin_render_pass_mrt_ex(NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc,
                                             const NmV2RenderAttachmentDesc *resolves_8,
                                             uint32_t resolve_mask,
                                             uint32_t render_array_length);
int32_t nm_v2_batch_begin_render_pass_mrt_with_visibility(
    NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc,
    const NmV2RenderAttachmentDesc *resolves_8, uint32_t resolve_mask,
    uint32_t render_array_length, const NmV2VisibilityPassDesc *visibility);
int32_t nm_v2_batch_begin_render_pass_mrt_full(
    NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc,
    const NmV2RenderAttachmentDesc *resolves_8, uint32_t resolve_mask,
    const NmV2RenderAttachmentDesc *separate_stencil,
    uint32_t render_array_length, const NmV2VisibilityPassDesc *visibility);
int32_t nm_v2_batch_begin_render_pass_mrt_full_v2(
    NmV2CommandBatch *batch, const NmV2RenderPassDesc *desc,
    const NmV2RenderAttachmentDesc *resolves_8, uint32_t resolve_mask,
    const NmV2RenderAttachmentDesc *separate_stencil,
    const NmV2RenderAttachmentDesc *depth_resolve,
    const NmV2RenderAttachmentDesc *stencil_resolve,
    uint32_t render_array_length, const NmV2VisibilityPassDesc *visibility);
int32_t nm_v2_batch_set_visibility_result(NmV2CommandBatch *batch, uint32_t mode, uint64_t offset);
int32_t nm_v2_batch_bind_render_pipeline_full_ext2(NmV2CommandBatch *batch,
                                                   const NmV2RenderPipelineDesc *desc,
                                                   const NmV2RenderPipelineMrtExt *mrt_ext,
                                                   const NmV2RenderPipelineLinkageExt *linkage_ext,
                                                   const NmV2RenderPipelineExt2 *ext2,
                                                   uint64_t vs_pvt_id, uint32_t vs_pvt_gen,
                                                   uint16_t vs_pvt_kind, uint16_t vs_pvt_flags,
                                                   uint64_t fs_pvt_id, uint32_t fs_pvt_gen,
                                                   uint16_t fs_pvt_kind, uint16_t fs_pvt_flags,
                                                   uint32_t fill_mode);
int32_t nm_v2_batch_bind_render_pipeline_full_ext2_sds(NmV2CommandBatch *batch,
                                                       const NmV2RenderPipelineDesc *desc,
                                                       const NmV2RenderPipelineMrtExt *mrt_ext,
                                                       const NmV2RenderPipelineLinkageExt *linkage_ext,
                                                       const NmV2RenderPipelineExt2 *ext2,
                                                       uint64_t vs_pvt_id, uint32_t vs_pvt_gen,
                                                       uint16_t vs_pvt_kind, uint16_t vs_pvt_flags,
                                                       uint64_t fs_pvt_id, uint32_t fs_pvt_gen,
                                                       uint16_t fs_pvt_kind, uint16_t fs_pvt_flags,
                                                       uint32_t fill_mode,
                                                       uint64_t sds_va, uint32_t sds_dwords,
                                                       uint64_t sds_bo_id, uint32_t sds_bo_gen,
                                                       uint16_t sds_bo_kind, uint16_t sds_bo_flags);

/* nm04a: Re-init UBWC 4.0 flag plane (0x1F uncompressed) on pooled UBWC texture reuse. */
int32_t nm_v2_resource_reset_ubwc_flags(NmV2Device *dev,
                                        uint64_t token_id, uint32_t token_gen,
                                        uint16_t token_kind, uint16_t token_flags,
                                        uint32_t width, uint32_t height,
                                        uint16_t pixel_format, uint32_t sample_count,
                                        uint32_t stride_bytes);

/* Arm lazy GPU zero-init for recycled NO_CPU_MAP/Private non-UBWC pooled textures (0-cmd on full Clear/Blit). */
int32_t nm_v2_resource_mark_needs_zero_init(NmV2Device *dev,
                                            uint64_t token_id, uint32_t token_gen,
                                            uint16_t token_kind, uint16_t token_flags,
                                            uint32_t single_surface);

/* nm04a: Single-lock batched draw-state + draw FFI call. */
#define NM_V2_DRAW_BUNDLE_BIND_PIPELINE    (1u << 0)
#define NM_V2_DRAW_BUNDLE_FS_PREFETCH      (1u << 1)
#define NM_V2_DRAW_BUNDLE_VIEWPORTS        (1u << 2)
#define NM_V2_DRAW_BUNDLE_BLEND_COLOR      (1u << 3)
#define NM_V2_DRAW_BUNDLE_DEPTH_BIAS       (1u << 4)
#define NM_V2_DRAW_BUNDLE_DEPTH_STENCIL    (1u << 5)
#define NM_V2_DRAW_BUNDLE_BINDLESS_0       (1u << 6)
#define NM_V2_DRAW_BUNDLE_BINDLESS_1       (1u << 7)
#define NM_V2_DRAW_BUNDLE_VS_UBO           (1u << 8)
#define NM_V2_DRAW_BUNDLE_FS_UBO           (1u << 9)
#define NM_V2_DRAW_BUNDLE_VS_CONSTS        (1u << 10)
#define NM_V2_DRAW_BUNDLE_FS_CONSTS        (1u << 11)
#define NM_V2_DRAW_BUNDLE_VERTEX_BUFFERS   (1u << 12)
#define NM_V2_DRAW_BUNDLE_FB_FETCH_BARRIER (1u << 13)
#define NM_V2_DRAW_BUNDLE_DRAW_DIRECT         (1u << 14)
#define NM_V2_DRAW_BUNDLE_DRAW_INDEXED        (1u << 15)
#define NM_V2_DRAW_BUNDLE_VS_CONSTS_INDIRECT  (1u << 16)
#define NM_V2_DRAW_BUNDLE_FS_CONSTS_INDIRECT  (1u << 17)

typedef struct NmV2ShaderUboBinding {
    uint32_t stage;      /* 0 = VS, 4 = FS */
    uint32_t ubo_idx;    /* 0..15 */
    uint64_t buf_id;     /* 0 = null or deferred commit-time patch */
    uint32_t buf_gen;
    uint16_t buf_kind;
    uint16_t buf_flags;
    uint64_t offset;
    uint64_t size_bytes;
    uint32_t patch_id;   /* 0 = immediate, >0 = commit-time patch slot ID */
    uint32_t _pad;
} NmV2ShaderUboBinding;

typedef struct NmV2ShaderUboPatch {
    uint32_t patch_id;
    uint32_t buf_gen;
    uint64_t buf_id;
    uint16_t buf_kind;
    uint16_t buf_flags;
    uint32_t _pad;
    uint64_t offset;
    uint64_t size_bytes;
} NmV2ShaderUboPatch;

typedef struct NmV2BindlessBundleSlot {
    uint32_t slot;
    uint32_t ref_count;
    uint64_t pool_id;
    uint32_t pool_gen;
    uint16_t pool_kind;
    uint16_t pool_flags;
    uint64_t pool_offset;
    uint64_t pool_slice_bytes;
    const uint64_t *ref_ids;
    const uint32_t *ref_gens;
    const uint16_t *ref_kinds;
    const uint16_t *ref_flags;
    const uint8_t *ref_is_write;
} NmV2BindlessBundleSlot;

typedef struct NmV2CachedRenderPipeline NmV2CachedRenderPipeline;

typedef struct NmV2DrawBundle {
    uint32_t flags;
    uint32_t fill_mode;
    const NmV2RenderPipelineDesc *pipe_desc;
    const NmV2RenderPipelineMrtExt *mrt_ext;
    const NmV2RenderPipelineLinkageExt *linkage_ext;
    const NmV2RenderPipelineExt2 *ext2;
    uint64_t vs_pvt_id;
    uint32_t vs_pvt_gen;
    uint16_t vs_pvt_kind;
    uint16_t vs_pvt_flags;
    uint64_t fs_pvt_id;
    uint32_t fs_pvt_gen;
    uint16_t fs_pvt_kind;
    uint16_t fs_pvt_flags;
    uint64_t sds_va;
    uint32_t sds_dwords;
    uint32_t bin_sds_dwords;
    uint64_t sds_bo_id;
    uint32_t sds_bo_gen;
    uint16_t sds_bo_kind;
    uint16_t sds_bo_flags;
    const NmV2FsPrefetchDesc *fs_prefetch;
    const NmV2ViewportScissorEntry *viewports;
    uint32_t viewport_count;
    uint32_t depth_clip_clamp;
    float depth_bias;
    float depth_slope_scale;
    float depth_bias_clamp;
    uint32_t depth_bias_flags;
    float blend_color[4];
    uint32_t depth_test_enable;
    uint32_t depth_write_enable;
    uint32_t depth_compare_func;
    uint32_t stencil_enable;
    uint32_t stencil_front_word;
    uint32_t stencil_back_word;
    uint8_t stencil_front_read_mask;
    uint8_t stencil_back_read_mask;
    uint8_t stencil_front_write_mask;
    uint8_t stencil_back_write_mask;
    uint8_t stencil_front_ref;
    uint8_t stencil_back_ref;
    uint8_t _pad_ds[2];
    NmV2BindlessBundleSlot bindless[2];
    uint32_t vs_ubo_idx;
    uint32_t fs_ubo_idx;
    uint64_t vs_ubo_id;
    uint32_t vs_ubo_gen;
    uint16_t vs_ubo_kind;
    uint16_t vs_ubo_flags;
    uint64_t vs_ubo_offset;
    uint64_t vs_ubo_size;
    uint64_t fs_ubo_id;
    uint32_t fs_ubo_gen;
    uint16_t fs_ubo_kind;
    uint16_t fs_ubo_flags;
    uint64_t fs_ubo_offset;
    uint64_t fs_ubo_size;
    uint32_t vs_consts_dst_off_vec4s;
    uint32_t vs_consts_byte_len;
    const uint8_t *vs_consts_data;
    uint32_t fs_consts_dst_off_vec4s;
    uint32_t fs_consts_byte_len;
    const uint8_t *fs_consts_data;
    const NmV2VertexBindingDesc *vertex_bindings;
    const uint64_t *vertex_binding_sizes;
    const NmV2VertexAttrDesc *vertex_attrs;
    uint32_t vertex_binding_count;
    uint32_t vertex_attr_count;
    uint32_t draw_prim_type;
    uint32_t draw_vertex_start;
    uint32_t draw_count;
    uint32_t draw_instance_count;
    uint32_t draw_base_instance;
    int32_t draw_vertex_offset;
    uint32_t draw_index_type;
    uint64_t draw_idx_id;
    uint32_t draw_idx_gen;
    uint16_t draw_idx_kind;
    uint16_t draw_idx_flags;
    uint64_t draw_idx_offset;
    uint32_t draw_prim_restart_flags;
    uint32_t draw_prim_restart_index;
    uint64_t vs_consts_bo_id;
    uint32_t vs_consts_bo_gen;
    uint16_t vs_consts_bo_kind;
    uint16_t vs_consts_bo_flags;
    uint64_t vs_consts_bo_offset;
    uint32_t vs_consts_num_vec4s;
    uint32_t _pad_vs_consts_ind;
    uint64_t fs_consts_bo_id;
    uint32_t fs_consts_bo_gen;
    uint16_t fs_consts_bo_kind;
    uint16_t fs_consts_bo_flags;
    uint64_t fs_consts_bo_offset;
    uint32_t fs_consts_num_vec4s;
    uint32_t _pad_fs_consts_ind;
    /* Optional position-only VSC binning VS override */
    uint64_t binning_sds_va;
    uint32_t binning_sds_dwords;
    uint32_t binning_vs_dp_offset;
    uint32_t binning_vs_dp_dwords;
    uint32_t binning_vfd_attr_count;
    const uint16_t *binning_vfd_dst_regid;
    uint64_t binning_vs_id;
    uint32_t binning_vs_gen;
    uint16_t binning_vs_kind;
    uint16_t binning_vs_flags;
    uint64_t binning_sds_bo_id;
    uint32_t binning_sds_bo_gen;
    uint16_t binning_sds_bo_kind;
    uint16_t binning_sds_bo_flags;
    /* Direct non-bindless ST6_UBO bindings (VS/FS 0..13) */
    const NmV2ShaderUboBinding *extra_ubos;
    uint32_t extra_ubo_count;
    uint32_t _pad_extra_ubos;
    /* v448: Optional pre-built immutable Rust PSO handle */
    const NmV2CachedRenderPipeline *cached_pso;
    uint32_t cached_cull_mode;
    uint32_t cached_front_facing_cw;
} NmV2DrawBundle;

NmV2CachedRenderPipeline *nm_v2_cached_render_pipeline_create(const NmV2DrawBundle *template_bnd);
void nm_v2_cached_render_pipeline_destroy(NmV2CachedRenderPipeline *pso);

int32_t nm_v2_batch_patch_shader_ubos(NmV2CommandBatch *batch,
                                      const NmV2ShaderUboPatch *patches,
                                      uint32_t patch_count);

int32_t nm_v2_resource_try_retire_for_reuse(NmV2Device *dev,
                                            uint64_t token_id, uint32_t token_gen,
                                            uint16_t token_kind, uint16_t token_flags,
                                            uint32_t *out_reusable);
int32_t nm_v2_resource_redescribe_for_reuse(NmV2Device *dev,
                                            uint64_t token_id, uint32_t token_gen,
                                            uint16_t token_kind, uint16_t token_flags,
                                            uint64_t min_size_bytes, uint16_t layout,
                                            uint16_t pixel_format, uint32_t width,
                                            uint32_t height, uint32_t stride_bytes,
                                            uint32_t sample_count);
int32_t nm_v2_resources_try_retire_for_reuse_batch(NmV2Device *dev,
                                                   const uint64_t *token_ids,
                                                   const uint32_t *token_gens,
                                                   const uint16_t *token_kinds,
                                                   const uint16_t *token_flags,
                                                   uint32_t count,
                                                   uint32_t *out_reusable);
int32_t nm_v2_compile_pso_draw_state(NmV2Device *dev,
                                     const NmV2RenderPipelineDesc *desc,
                                     const NmV2RenderPipelineMrtExt *mrt_ext,
                                     const NmV2RenderPipelineLinkageExt *linkage_ext,
                                     const NmV2RenderPipelineExt2 *ext2,
                                     uint32_t *out_dwords,
                                     uint32_t max_dwords,
                                     uint32_t *out_written_dwords);
int32_t nm_v2_compile_pso_draw_state_binning(NmV2Device *dev,
                                             const NmV2RenderPipelineDesc *desc,
                                             const NmV2RenderPipelineMrtExt *mrt_ext,
                                             const NmV2RenderPipelineLinkageExt *linkage_ext,
                                             const NmV2RenderPipelineExt2 *ext2,
                                             uint32_t *out_dwords,
                                             uint32_t max_dwords,
                                             uint32_t *out_written_dwords);
enum {
    NM_V2_COMPUTE_BUNDLE_BINDLESS          = 1u << 0,
    NM_V2_COMPUTE_BUNDLE_CONSTS_UBO        = 1u << 1,
    NM_V2_COMPUTE_BUNDLE_IMM_CONSTS        = 1u << 2,
    NM_V2_COMPUTE_BUNDLE_DP_CONSTS         = 1u << 3,
    NM_V2_COMPUTE_BUNDLE_DISPATCH          = 1u << 4,
    NM_V2_COMPUTE_BUNDLE_DISPATCH_INDIRECT = 1u << 5,
    NM_V2_COMPUTE_BUNDLE_TIER2             = 1u << 6,
};

typedef struct NmV2ComputeBundle {
    uint32_t flags;
    uint32_t bl_slot;
    uint64_t bl_pool_id;
    uint32_t bl_pool_gen;
    uint16_t bl_pool_kind;
    uint16_t bl_pool_flags;
    uint64_t bl_offset;
    uint64_t bl_slice_bytes;
    const uint64_t *bl_ref_ids;
    const uint32_t *bl_ref_gens;
    const uint16_t *bl_ref_kinds;
    const uint16_t *bl_ref_flags;
    const uint8_t *bl_ref_writes;
    uint32_t bl_ref_count;
    uint32_t ubo_idx;
    uint64_t ubo_id;
    uint32_t ubo_gen;
    uint16_t ubo_kind;
    uint16_t ubo_flags;
    uint64_t ubo_offset;
    uint64_t ubo_size;
    uint32_t imm_dst_off_vec4s;
    uint32_t imm_byte_len;
    const uint8_t *imm_data;
    uint32_t dp_dst_off_vec4s;
    uint32_t dp_byte_len;
    const uint8_t *dp_data;
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;
    uint32_t lx;
    uint32_t ly;
    uint32_t lz;
    uint32_t last_lx;
    uint32_t last_ly;
    uint32_t last_lz;
    const uint64_t *bound_ids;
    const uint32_t *bound_gens;
    const uint16_t *bound_kinds;
    const uint64_t *bound_offsets;
    const uint32_t *bound_slots;
    const uint8_t *bound_is_write;
    uint32_t bound_count;
    uint32_t push_const_bytes;
    const uint8_t *push_consts;
    /* P1: Optional Indirect Compute Dispatch + Tier-2 bindless heap binding */
    uint64_t ind_id;
    uint32_t ind_gen;
    uint16_t ind_kind;
    uint16_t ind_flags;
    uint64_t ind_offset;
    uint32_t ind_num_wg_constid;
    uint32_t _pad_ind;
    uint64_t scratch_id;
    uint32_t scratch_gen;
    uint16_t scratch_kind;
    uint16_t scratch_flags;
    uint64_t scratch_offset;
    uint64_t tier2_tex_id;
    uint32_t tier2_tex_gen;
    uint16_t tier2_tex_kind;
    uint16_t tier2_tex_flags;
    uint64_t tier2_smp_id;
    uint32_t tier2_smp_gen;
    uint16_t tier2_smp_kind;
    uint16_t tier2_smp_flags;
} NmV2ComputeBundle;

int32_t nm_v2_batch_commit_compute_bundle(
    NmV2CommandBatch *batch,
    const NmV2ComputeBundle *bundle);

typedef struct NmV2DrawIndexedItem {
    uint32_t primitive_type;
    uint32_t index_count;
    uint32_t index_type;
    uint32_t instance_count;
    int32_t base_vertex;
    uint32_t base_instance;
    uint32_t prim_restart_flags;
    uint32_t prim_restart_index;
    uint64_t index_buffer_offset;
    uint64_t index_token_id;
    uint32_t index_token_gen;
    uint16_t index_token_kind;
    uint16_t index_token_flags;
} NmV2DrawIndexedItem;

int32_t nm_v2_batch_draw_indexed_multi(
    NmV2CommandBatch *batch,
    const NmV2DrawIndexedItem *items,
    uint32_t count);
int32_t nm_v2_batch_draw_indexed_multi_ubo(
    NmV2CommandBatch *batch,
    const NmV2DrawIndexedItem *items,
    uint32_t count,
    const NmV2ShaderUboBinding *vertex_buffer,
    const uint64_t *offsets);

int32_t nm_v2_batch_commit_draw_bundle(NmV2CommandBatch *batch, const NmV2DrawBundle *bundle);
int32_t nm_v2_batch_dispatch_compute_indirect_ex(NmV2CommandBatch *batch,
                                                 uint64_t ind_id, uint32_t ind_gen,
                                                 uint16_t ind_kind, uint16_t ind_flags,
                                                 uint64_t ind_offset,
                                                 uint32_t lx, uint32_t ly, uint32_t lz,
                                                 uint32_t num_wg_constid,
                                                 const uint64_t *bound_token_ids,
                                                 const uint32_t *bound_token_gens,
                                                 const uint16_t *bound_token_kinds,
                                                 const uint64_t *bound_offsets,
                                                 const uint32_t *bound_slots,
                                                 uint32_t bound_count,
                                                 const uint8_t *push_consts,
                                                 uint32_t push_const_bytes,
                                                 uint64_t scratch_id, uint32_t scratch_gen,
                                                 uint16_t scratch_kind, uint16_t scratch_flags,
                                                 uint64_t scratch_offset);
int32_t nm_v2_batch_dispatch_compute_indirect_ex2(NmV2CommandBatch *batch,
                                                  uint64_t ind_id, uint32_t ind_gen,
                                                  uint16_t ind_kind, uint16_t ind_flags,
                                                  uint64_t ind_offset,
                                                  uint32_t lx, uint32_t ly, uint32_t lz,
                                                  uint32_t num_wg_constid,
                                                  const uint64_t *bound_token_ids,
                                                  const uint32_t *bound_token_gens,
                                                  const uint16_t *bound_token_kinds,
                                                  const uint64_t *bound_offsets,
                                                  const uint32_t *bound_slots,
                                                  const uint8_t *bound_is_write,
                                                  uint32_t bound_count,
                                                  const uint8_t *push_consts,
                                                  uint32_t push_const_bytes,
                                                  uint64_t scratch_id, uint32_t scratch_gen,
                                                  uint16_t scratch_kind, uint16_t scratch_flags,
                                                  uint64_t scratch_offset);
int32_t nm_v2_batch_barrier(NmV2CommandBatch *batch, uint32_t flush_cache,
                            uint32_t invalidate_cache);
int32_t nm_v2_batch_barrier_scoped(NmV2CommandBatch *batch, uint32_t flush_cache,
                                   uint32_t invalidate_cache, uint32_t src_stages,
                                   uint32_t dst_stages, uint32_t res_hints);

/* Phase 3 Layer 8A: Depth Bias / Depth Clip Mode + Buffer <-> Texture Blit Copies. */
int32_t nm_v2_batch_set_depth_bias(NmV2CommandBatch *batch, float depth_bias, float slope_scale,
                                   float clamp, uint32_t depth_clip_clamp, uint32_t flags);
int32_t nm_v2_batch_blit_copy_buffer_to_texture(NmV2CommandBatch *batch,
                                                uint64_t src_id, uint32_t src_gen,
                                                uint16_t src_kind, uint16_t src_flags,
                                                uint64_t src_offset, uint32_t src_bpr,
                                                uint64_t dst_id, uint32_t dst_gen,
                                                uint16_t dst_kind, uint16_t dst_flags,
                                                uint64_t dst_tex_byte_offset,
                                                uint32_t dst_tex_w, uint32_t dst_tex_h,
                                                uint32_t dst_tex_stride,
                                                uint32_t origin_x, uint32_t origin_y,
                                                uint32_t copy_w, uint32_t copy_h);
int32_t nm_v2_batch_blit_copy_texture_to_buffer(NmV2CommandBatch *batch,
                                                uint64_t src_id, uint32_t src_gen,
                                                uint16_t src_kind, uint16_t src_flags,
                                                uint64_t src_tex_byte_offset,
                                                uint32_t src_tex_w, uint32_t src_tex_h,
                                                uint32_t src_tex_stride,
                                                uint32_t origin_x, uint32_t origin_y,
                                                uint32_t copy_w, uint32_t copy_h,
                                                uint64_t dst_id, uint32_t dst_gen,
                                                uint16_t dst_kind, uint16_t dst_flags,
                                                uint64_t dst_offset, uint32_t dst_bpr);

int32_t nm_v2_batch_commit(NmV2Device *dev, NmV2CommandBatch *batch, uint64_t *out_fence_value);
int32_t nm_v2_batch_commit_with_seeds(NmV2Device *dev, NmV2CommandBatch *batch,
                                      const NmV2ImportSeed *import_seeds,
                                      uint32_t import_seed_count,
                                      uint64_t *out_fence_value);
int32_t nm_v2_wait_fence(NmV2Device *dev, uint64_t fence_value, uint64_t timeout_ns);

uint32_t nm_v2_required_linear_bytes_per_row(uint16_t pixel_format, uint32_t width);
uint32_t nm_v2_required_linear_bytes_per_row_msaa(uint16_t pixel_format, uint32_t width,
                                                  uint32_t sample_count);
uint32_t nm_v2_bytes_per_pixel(uint16_t pixel_format);
uint32_t nm_v2_format_block_info(uint16_t pixel_format,
                                 uint32_t *out_block_w,
                                 uint32_t *out_block_h,
                                 uint32_t *out_bytes_per_block);
uint32_t nm_v2_is_bc_format(uint16_t pixel_format);
uint32_t nm_v2_block_size_bytes(uint16_t pixel_format);
uint32_t nm_v2_block_width(uint16_t pixel_format);
uint32_t nm_v2_block_height(uint16_t pixel_format);
uint16_t nm_v2_map_mtl_pixel_format(uint64_t mtl_fmt);

#if defined(NM_V2_HOST_TEST)
void nm_v2_test_set_close_failures(NmV2Device *dev, uint32_t failures);
int32_t nm_v2_host_test_set_dpu_ubwc_mode(NmV2Device *dev, uint32_t mode);
int32_t nm_v2_host_test_ubwc_mock_stats(NmV2Device *dev,
                                        uint32_t *out_paired_count,
                                        uint32_t *out_unpair_count,
                                        uint64_t *out_last_unpair_handle);
int32_t nm_v2_host_test_ubwc_inject_no_resources(NmV2Device *dev, uint32_t count);
int32_t nm_v2_host_test_ubwc_set_ubw0_unsupported(NmV2Device *dev, uint32_t unsupported);
uint64_t nm_v2_host_test_resource_kernel_handle(NmV2Device *dev, uint64_t token_id);
#endif

#ifdef __cplusplus
}
#endif

#if defined(NM_V2_INLINE_FORMAT_HELPERS) && NM_V2_INLINE_FORMAT_HELPERS
/* Bit-exact static-inline mirrors of rust/metal-plan/src/layout.rs &
 * rust/native-metal-v2-ffi/src/lib.rs format helpers (eliminates 114+ stateless FFI calls). */
static inline uint16_t nm_v2_inline_map_mtl_pixel_format(uint64_t mtl_fmt) {
    switch (mtl_fmt) {
        case 1:
        case 10: case 11: case 12: case 13: case 14:
        case 20: case 22: case 23: case 24: case 25:
        case 30: case 31: case 32: case 33: case 34:
        case 40: case 41: case 42: case 43:
        case 53: case 54: case 55:
        case 60: case 62: case 63: case 64: case 65:
        case 70: case 71: case 72: case 73: case 74:
        case 80: case 81:
        case 90: case 91: case 92: case 93: case 94:
        case 103: case 104: case 105:
        case 110: case 112: case 113: case 114: case 115:
        case 123: case 124: case 125:
        case 130: case 131: case 132: case 133: case 134: case 135:
        case 140: case 141: case 142: case 143:
        case 150: case 151: case 152: case 153:
        case 170: case 172: case 174: case 176: case 178: case 179:
        case 180: case 181: case 182: case 183:
        case 186: case 187: case 188: case 189: case 190:
        case 192: case 193: case 194: case 195: case 196: case 197: case 198: case 199: case 200:
        case 204: case 205: case 206: case 207: case 208:
        case 210: case 211: case 212: case 213: case 214: case 215: case 216: case 217: case 218:
        case 222: case 223: case 224: case 225: case 226:
        case 228: case 229: case 230: case 231: case 232: case 233: case 234: case 235: case 236:
        case 240: case 241:
        case 250: case 252: case 253: case 260:
            return (uint16_t)mtl_fmt;
        case 300: return 70;
        case 301: return 71;
        case 302: return 72;
        case 303: return 73;
        case 304: return 74;
        case 313: return 113;
        case 314: return 114;
        case 315: return 115;
        case 323: return 123;
        case 324: return 124;
        case 325: return 125;
        case 540: case 541: case 542: return 70;  /* two-plane attachments: the precision used on tile */
        case 543: case 544: case 545: return 115;
        case 546: case 547: case 548: return 115;
        case 576: case 588: return 20;  /* R10Unorm_X6, R10Unorm_PACKED: R16Unorm texels */
        case 578: case 589: return 60;  /* RG10Unorm_X12, RG10Unorm_PACKED: RG16Unorm texels */
        default: return 0;
    }
}

static inline uint32_t nm_v2_inline_bytes_per_pixel(uint16_t pixel_format) {
    switch (pixel_format) {
        case 1:
        case 10: case 11: case 12: case 13: case 14:
        case 253:
            return 1u;
        case 20: case 22: case 23: case 24: case 25:
        case 30: case 31: case 32: case 33: case 34:
        case 40: case 41: case 42: case 43:
        case 240: case 241: case 250:
            return 2u;
        case 53: case 54: case 55:
        case 60: case 62: case 63: case 64: case 65:
        case 70: case 71: case 72: case 73: case 74:
        case 80: case 81:
        case 90: case 91: case 92: case 93: case 94:
        case 252:
            return 4u;
        case 103: case 104: case 105:
        case 110: case 112: case 113: case 114: case 115:
        case 260:
            return 8u;
        case 123: case 124: case 125:
            return 16u;
        default:
            return 0u;
    }
}

static inline uint32_t nm_v2_inline_format_block_info(uint16_t pixel_format,
                                                      uint32_t *out_block_w,
                                                      uint32_t *out_block_h,
                                                      uint32_t *out_bytes_per_block) {
    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    switch (pixel_format) {
        case 130: case 131: case 140: case 141:
        case 170: case 172: case 180: case 181: case 182: case 183:
            bw = 4u; bh = 4u; bpb = 8u; break;
        case 132: case 133: case 134: case 135:
        case 142: case 143: case 150: case 151: case 152: case 153:
        case 174: case 176: case 178: case 179:
        case 186: case 204: case 222:
            bw = 4u; bh = 4u; bpb = 16u; break;
        case 187: case 205: case 223: bw = 5u;  bh = 4u;  bpb = 16u; break;
        case 188: case 206: case 224: bw = 5u;  bh = 5u;  bpb = 16u; break;
        case 189: case 207: case 225: bw = 6u;  bh = 5u;  bpb = 16u; break;
        case 190: case 208: case 226: bw = 6u;  bh = 6u;  bpb = 16u; break;
        case 192: case 210: case 228: bw = 8u;  bh = 5u;  bpb = 16u; break;
        case 193: case 211: case 229: bw = 8u;  bh = 6u;  bpb = 16u; break;
        case 194: case 212: case 230: bw = 8u;  bh = 8u;  bpb = 16u; break;
        case 195: case 213: case 231: bw = 10u; bh = 5u;  bpb = 16u; break;
        case 196: case 214: case 232: bw = 10u; bh = 6u;  bpb = 16u; break;
        case 197: case 215: case 233: bw = 10u; bh = 8u;  bpb = 16u; break;
        case 198: case 216: case 234: bw = 10u; bh = 10u; bpb = 16u; break;
        case 199: case 217: case 235: bw = 12u; bh = 10u; bpb = 16u; break;
        case 200: case 218: case 236: bw = 12u; bh = 12u; bpb = 16u; break;
        default: {
            uint32_t bpp = nm_v2_inline_bytes_per_pixel(pixel_format);
            if (bpp > 0u) { bw = 1u; bh = 1u; bpb = bpp; }
            break;
        }
    }
    if (out_block_w) *out_block_w = bw;
    if (out_block_h) *out_block_h = bh;
    if (out_bytes_per_block) *out_bytes_per_block = bpb;
    return bpb > 0u ? 1u : 0u;
}

static inline uint32_t nm_v2_inline_is_bc_format(uint16_t pixel_format) {
    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    nm_v2_inline_format_block_info(pixel_format, &bw, &bh, &bpb);
    return (bpb > 0u && (bw > 1u || bh > 1u)) ? 1u : 0u;
}

static inline uint32_t nm_v2_inline_block_width(uint16_t pixel_format) {
    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    nm_v2_inline_format_block_info(pixel_format, &bw, &bh, &bpb);
    return bpb > 0u ? bw : 1u;
}

static inline uint32_t nm_v2_inline_block_height(uint16_t pixel_format) {
    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    nm_v2_inline_format_block_info(pixel_format, &bw, &bh, &bpb);
    return bpb > 0u ? bh : 1u;
}

static inline uint32_t nm_v2_inline_block_size_bytes(uint16_t pixel_format) {
    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    nm_v2_inline_format_block_info(pixel_format, &bw, &bh, &bpb);
    return bpb;
}

static inline uint32_t nm_v2_inline_required_linear_bytes_per_row_msaa(uint16_t pixel_format,
                                                                       uint32_t width,
                                                                       uint32_t sample_count) {
    uint32_t samples = (sample_count == 0u) ? 1u : sample_count;
    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    nm_v2_inline_format_block_info(pixel_format, &bw, &bh, &bpb);
    if (bpb > 0u && (bw > 1u || bh > 1u)) {
        if (samples > 1u) return 0u;
        uint32_t w = (width == 0u) ? 1u : width;
        uint32_t blocks_x = (uint32_t)(((uint64_t)w + (uint64_t)bw - 1ULL) / (uint64_t)bw);
        uint64_t raw64 = (uint64_t)blocks_x * (uint64_t)bpb;
        uint32_t raw = (raw64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)raw64;
        uint32_t rem = raw & 63u;
        if (rem == 0u) return raw;
        uint32_t add = 64u - rem;
        return (raw > UINT32_MAX - add) ? UINT32_MAX : (raw + add);
    }
    uint32_t bpp = nm_v2_inline_bytes_per_pixel(pixel_format);
    uint32_t bpp_eff = (bpp == 0u) ? 1u : bpp;
    uint32_t align;
    if (samples > 1u) {
        uint64_t ma64 = 16ULL * (uint64_t)bpp_eff * (uint64_t)samples;
        uint32_t ma = (ma64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)ma64;
        align = (ma > 64u) ? ma : 64u;
    } else {
        align = (bpp >= 8u) ? 512u : 256u;
    }
    uint32_t w = (width == 0u) ? 1u : width;
    uint64_t raw64 = (uint64_t)w * (uint64_t)bpp_eff * (uint64_t)samples;
    uint32_t raw = (raw64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)raw64;
    uint32_t rem = raw % align;
    if (rem == 0u) return raw;
    uint32_t add = align - rem;
    return (raw > UINT32_MAX - add) ? UINT32_MAX : (raw + add);
}

static inline uint32_t nm_v2_inline_required_linear_bytes_per_row(uint16_t pixel_format,
                                                                  uint32_t width) {
    return nm_v2_inline_required_linear_bytes_per_row_msaa(pixel_format, width, 1u);
}

#define nm_v2_map_mtl_pixel_format             nm_v2_inline_map_mtl_pixel_format
#define nm_v2_bytes_per_pixel                  nm_v2_inline_bytes_per_pixel
#define nm_v2_format_block_info                nm_v2_inline_format_block_info
#define nm_v2_is_bc_format                     nm_v2_inline_is_bc_format
#define nm_v2_block_width                      nm_v2_inline_block_width
#define nm_v2_block_height                     nm_v2_inline_block_height
#define nm_v2_block_size_bytes                 nm_v2_inline_block_size_bytes
#define nm_v2_required_linear_bytes_per_row_msaa nm_v2_inline_required_linear_bytes_per_row_msaa
#define nm_v2_required_linear_bytes_per_row    nm_v2_inline_required_linear_bytes_per_row
#endif /* NM_V2_INLINE_FORMAT_HELPERS */

#endif /* NATIVE_METAL_V2_FFI_H */
